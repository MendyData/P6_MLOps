"""Tests de la provenance des runs : commit, code modifié, versions.

Exécution depuis la racine du projet : uv run pytest tests/test_tracking.py
"""

import subprocess
from pathlib import Path

import nbformat
import pandas as pd
import pytest

from src.tracking import (
    CODE_MODIFIED_TAG,
    COMMITTED_NOTEBOOK_STATE,
    NOTEBOOK_COMMITTED_TAG,
    NOTEBOOK_SHA_TAG,
    PROCESSOR_TAG,
    SYSTEM_TAG,
    TRACKED_CODE_PATHS,
    UNKNOWN,
    NotebookVersionMismatchError,
    RunProvenance,
)


def git(repo: Path, *args: str) -> str:
    """Exécute une commande git dans le dépôt de test."""
    command = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args]
    return subprocess.run(command, cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Dépôt git minimal avec un fichier de code et un notebook commités."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "module.py").write_text("VALEUR = 1\n", encoding="utf-8")
    (tmp_path / "notebooks").mkdir()
    (tmp_path / "notebooks" / "nb.ipynb").write_text("{}", encoding="utf-8")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "initial")
    return tmp_path


def test_commit_et_code_propre(repo: Path) -> None:
    """Le commit est celui du dépôt ; sans modification, le code est déclaré propre."""
    provenance = RunProvenance.collect(repo)
    assert provenance.git_commit == git(repo, "rev-parse", "HEAD")
    assert provenance.tags()["code_non_commite"] == "false"


def test_modification_du_code_detectee(repo: Path) -> None:
    """Un fichier de src/ modifié sans commit est signalé : le run n'est pas reproductible."""
    (repo / "src" / "module.py").write_text("VALEUR = 2\n", encoding="utf-8")
    assert RunProvenance.collect(repo).code_modified is True


def test_execution_des_notebooks_ignoree(repo: Path) -> None:
    """Un notebook modifié par sa propre exécution ne rend pas le code « non commité »."""
    (repo / "notebooks" / "nb.ipynb").write_text('{"cells": []}', encoding="utf-8")
    assert RunProvenance.collect(repo).code_modified is False


def test_hors_depot_git(tmp_path: Path) -> None:
    """Hors dépôt, la provenance le dit au lieu d'échouer."""
    provenance = RunProvenance.collect(tmp_path)
    assert provenance.git_commit == "inconnu"
    assert provenance.tags()["code_non_commite"] == "inconnu"


def test_versions_des_bibliotheques() -> None:
    """Les versions qui déterminent les résultats sont présentes dans les tags."""
    tags = RunProvenance.collect().tags()
    for name in ("python", "mlflow", "scikit-learn", "lightgbm"):
        assert tags[f"version_{name}"] != "inconnu"


def test_statut_git_illisible_donne_etat_inconnu(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Si « git status » échoue, l'état est inconnu : jamais déclaré propre par défaut."""
    original = RunProvenance._git

    def failing_status(repo_dir: Path, *args: str) -> str | None:
        return None if args[0] == "status" else original(repo_dir, *args)

    monkeypatch.setattr(RunProvenance, "_git", staticmethod(failing_status))
    provenance = RunProvenance.collect(repo)
    assert provenance.code_modified is None
    assert provenance.tags()["code_non_commite"] == "inconnu"


def test_empreinte_du_notebook_ignore_les_sorties(tmp_path: Path) -> None:
    """L'empreinte change avec le code, pas avec les sorties produites par l'exécution."""
    import nbformat

    path = tmp_path / "nb.ipynb"
    cell = nbformat.v4.new_code_cell("x = 1")
    nbformat.write(nbformat.v4.new_notebook(cells=[cell]), path)
    reference = RunProvenance.notebook_fingerprint(path)

    cell.outputs = [nbformat.v4.new_output("stream", name="stdout", text="1")]
    nbformat.write(nbformat.v4.new_notebook(cells=[cell]), path)
    assert RunProvenance.notebook_fingerprint(path) == reference

    nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("x = 2")]), path)
    assert RunProvenance.notebook_fingerprint(path) != reference


@pytest.mark.parametrize(("code_modified", "expected"), [(True, "true"), (False, "false"), (None, UNKNOWN)])
def test_tag_de_code_modifie(code_modified: bool | None, expected: str) -> None:
    """Le tag de provenance porte le nom et les valeurs lus par la garde de promotion."""
    provenance = RunProvenance(git_commit="abc", code_modified=code_modified)
    assert provenance.tags()[CODE_MODIFIED_TAG] == expected


def test_modification_des_tests_detectee(repo: Path) -> None:
    """Choix prudent : un test modifié sans commit marque aussi le code comme modifié."""
    assert "tests" in TRACKED_CODE_PATHS
    (repo / "tests").mkdir()
    (repo / "tests" / "test_a.py").write_text("x = 1\n", encoding="utf-8")
    assert RunProvenance.collect(repo).code_modified is True


def write_notebook(path: Path, code: str) -> Path:
    """Notebook d'une seule cellule de code, écrit sur le disque."""
    nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(code)]), path)
    return path


def test_run_du_notebook_courant_accepte(tmp_path: Path) -> None:
    """Un run dont l'empreinte est celle du notebook actuel est accepté."""
    notebook = write_notebook(tmp_path / "03.ipynb", "x = 1")
    RunProvenance.require_same_notebook(RunProvenance.notebook_fingerprint(notebook), notebook)


def test_run_d_une_autre_version_du_notebook_refuse(tmp_path: Path) -> None:
    """Le notebook a changé depuis le run : le modèle ne correspond plus au code publié."""
    notebook = write_notebook(tmp_path / "03.ipynb", "x = 1")
    run_sha = RunProvenance.notebook_fingerprint(notebook)
    write_notebook(notebook, "x = 2")
    with pytest.raises(NotebookVersionMismatchError, match=r"Réexécuter 03\.ipynb") as refused:
        RunProvenance.require_same_notebook(run_sha, notebook)
    assert "autre version" in str(refused.value)
    assert run_sha in str(refused.value)
    assert RunProvenance.notebook_fingerprint(notebook) in str(refused.value)


@pytest.mark.parametrize("run_sha", [None, float("nan"), pd.NA, ""], ids=["absent", "nan", "na", "vide"])
def test_run_sans_empreinte_refuse(tmp_path: Path, run_sha: object) -> None:
    """Tag absent (None, NaN ou pd.NA dans search_runs) ou vide : provenance non attestée."""
    notebook = write_notebook(tmp_path / "03.ipynb", "x = 1")
    with pytest.raises(NotebookVersionMismatchError, match="ne porte pas d'empreinte"):
        RunProvenance.require_same_notebook(run_sha, notebook)


def test_run_d_empreinte_inconnue_refuse(tmp_path: Path) -> None:
    """Une empreinte quelconque, différente de celle du notebook actuel, est refusée."""
    notebook = write_notebook(tmp_path / "03.ipynb", "x = 1")
    with pytest.raises(NotebookVersionMismatchError, match="autre version"):
        RunProvenance.require_same_notebook("inconnu", notebook)


def test_refus_de_provenance_est_une_erreur_d_execution() -> None:
    """L'exception dédiée reste une RuntimeError : elle arrête le notebook comme les autres refus."""
    assert issubclass(NotebookVersionMismatchError, RuntimeError)


# --- Système et processeur ------------------------------------------------------


def test_systeme_et_processeur_dans_les_tags() -> None:
    """LightGBM déterministe ne garantit l'identité des résultats que sur le même système."""
    tags = RunProvenance.collect().tags()
    assert tags[SYSTEM_TAG] != UNKNOWN
    assert tags[PROCESSOR_TAG] != UNKNOWN


def test_systeme_inconnu_par_defaut() -> None:
    """Une provenance construite sans système ni processeur le dit, au lieu de les inventer."""
    tags = RunProvenance(git_commit="abc", code_modified=False).tags()
    assert tags[SYSTEM_TAG] == UNKNOWN and tags[PROCESSOR_TAG] == UNKNOWN


# --- Notebook commité ----------------------------------------------------------


@pytest.fixture
def notebook_repo(tmp_path: Path) -> Path:
    """Dépôt git dont le notebook commité contient une seule cellule de code « x = 1 »."""
    (tmp_path / "notebooks").mkdir()
    write_notebook(tmp_path / "notebooks" / "03.ipynb", "x = 1")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "initial")
    return tmp_path


def test_notebook_identique_au_commit(notebook_repo: Path) -> None:
    """Code du notebook identique à celui du commit : tag « true » et empreinte du notebook."""
    notebook = notebook_repo / "notebooks" / "03.ipynb"
    tags = RunProvenance.notebook_tags(notebook, notebook_repo)
    assert tags == {
        NOTEBOOK_SHA_TAG: RunProvenance.notebook_fingerprint(notebook),
        NOTEBOOK_COMMITTED_TAG: COMMITTED_NOTEBOOK_STATE,
    }
    assert COMMITTED_NOTEBOOK_STATE == "true"


def test_notebook_aux_sorties_seules_modifiees_reste_commite(notebook_repo: Path) -> None:
    """L'exécution ajoute des sorties : le code, seul comparé, reste celui du commit."""
    notebook = notebook_repo / "notebooks" / "03.ipynb"
    cell = nbformat.v4.new_code_cell("x = 1")
    cell.outputs = [nbformat.v4.new_output("stream", name="stdout", text="1")]
    nbformat.write(nbformat.v4.new_notebook(cells=[cell]), notebook)
    assert RunProvenance.notebook_tags(notebook, notebook_repo)[NOTEBOOK_COMMITTED_TAG] == "true"


def test_notebook_au_code_modifie_non_commite(notebook_repo: Path) -> None:
    """Une cellule de code modifiée sans commit : le commit enregistré ne reproduit pas le run."""
    notebook = write_notebook(notebook_repo / "notebooks" / "03.ipynb", "x = 2")
    assert RunProvenance.notebook_tags(notebook, notebook_repo)[NOTEBOOK_COMMITTED_TAG] == "false"


def test_notebook_absent_du_commit_non_commite(notebook_repo: Path) -> None:
    """Un notebook jamais commité n'est pas attesté par le commit : « false »."""
    notebook = write_notebook(notebook_repo / "notebooks" / "04.ipynb", "y = 1")
    assert RunProvenance.notebook_tags(notebook, notebook_repo)[NOTEBOOK_COMMITTED_TAG] == "false"


def test_notebook_hors_depot_etat_inconnu(tmp_path: Path) -> None:
    """Hors dépôt git, l'état est inconnu : jamais déclaré commité par défaut."""
    notebook = write_notebook(tmp_path / "03.ipynb", "x = 1")
    tags = RunProvenance.notebook_tags(notebook, tmp_path)
    assert tags[NOTEBOOK_COMMITTED_TAG] == UNKNOWN
    assert tags[NOTEBOOK_SHA_TAG] == RunProvenance.notebook_fingerprint(notebook)


def test_notebook_hors_du_dossier_du_depot_etat_inconnu(
    notebook_repo: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Un notebook situé hors du dossier du dépôt ne peut pas être comparé à un commit."""
    outside = write_notebook(tmp_path_factory.mktemp("ailleurs") / "03.ipynb", "x = 1")
    assert RunProvenance.notebook_tags(outside, notebook_repo)[NOTEBOOK_COMMITTED_TAG] == UNKNOWN


def test_notebook_commite_illisible_etat_inconnu(notebook_repo: Path) -> None:
    """Version commitée qui n'est pas un notebook valide : état inconnu, pas d'erreur."""
    (notebook_repo / "notebooks" / "03.ipynb").write_text("pas du JSON", encoding="utf-8")
    git(notebook_repo, "commit", "-q", "-am", "notebook illisible")
    notebook = write_notebook(notebook_repo / "notebooks" / "03.ipynb", "x = 1")
    assert RunProvenance.notebook_tags(notebook, notebook_repo)[NOTEBOOK_COMMITTED_TAG] == UNKNOWN
