"""Tests de la provenance des runs : commit, code modifié, versions.

Exécution depuis la racine du projet : uv run pytest tests/test_tracking.py
"""

import re
import subprocess
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import nbformat
import pytest

from src.tracking import (
    CODE_MODIFIED_TAG,
    NOTEBOOK_COMMITTED_TAG,
    NOTEBOOK_SHA_TAG,
    PROCESSOR_TAG,
    SYSTEM_TAG,
    UNKNOWN,
    NotebookVersionMismatchError,
    ProvenanceChangedError,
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
    assert provenance.tags()[CODE_MODIFIED_TAG] == "false"


@pytest.mark.parametrize(
    ("relative_path", "content", "modified"),
    [
        pytest.param("src/module.py", "VALEUR = 2\n", True, id="code_modifie"),
        # Choix prudent : un test modifié sans commit marque aussi le code comme modifié
        pytest.param("tests/test_a.py", "x = 1\n", True, id="test_ajoute"),
        # Un notebook modifié par sa propre exécution ne rend pas le code « non commité »
        pytest.param("notebooks/nb.ipynb", '{"cells": []}', False, id="notebook_execute"),
    ],
)
def test_modification_non_commitee(repo: Path, relative_path: str, content: str, modified: bool) -> None:
    """Code ou tests modifiés sans commit : le run n'est pas reproductible ; notebooks exclus."""
    target = repo / relative_path
    target.parent.mkdir(exist_ok=True)
    target.write_text(content, encoding="utf-8")
    assert RunProvenance.collect(repo).code_modified is modified


def modify_code(repo: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Code suivi modifié sans commit : le tag code_non_commite passe à « true »."""
    (repo / "src" / "module.py").write_text("VALEUR = 2\n", encoding="utf-8")
    return f"{CODE_MODIFIED_TAG} : 'false' -> 'true'"


def commit_change(repo: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Nouveau commit : le code reste propre, mais le commit enregistré n'est plus celui du run."""
    before = git(repo, "rev-parse", "HEAD")
    (repo / "notes.txt").write_text("note\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "note")
    return f"git_commit : '{before}' -> '{git(repo, 'rev-parse', 'HEAD')}'"


def library_change(repo: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Autre version d'une bibliothèque suivie (uv sync ou installation pendant l'exécution)."""
    installed = version("lightgbm")
    monkeypatch.setattr("src.tracking.version", lambda name: "0.0.0" if name == "lightgbm" else version(name))
    return f"version_lightgbm : '{installed}' -> '0.0.0'"


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(modify_code, id="code_modifie"),
        pytest.param(commit_change, id="nouveau_commit"),
        pytest.param(library_change, id="version_de_bibliotheque"),
    ],
)
def test_provenance_modifiee_pendant_l_execution_refusee(
    repo: Path, monkeypatch: pytest.MonkeyPatch, change: Callable[[Path, pytest.MonkeyPatch], str]
) -> None:
    """Changement entre le début du run et la journalisation du modèle : refus qui nomme le tag.

    Les tags propres à l'exécution (nom du run, empreinte du notebook) ne sont pas comparés.
    """
    recorded = {**RunProvenance.collect(repo).tags(), "execution": "execution_test"}
    RunProvenance.require_unchanged(recorded, repo)  # rien n'a changé : aucune erreur
    expected = change(repo, monkeypatch)
    with pytest.raises(ProvenanceChangedError, match=re.escape(expected)):
        RunProvenance.require_unchanged(recorded, repo)


def test_hors_depot_git(tmp_path: Path) -> None:
    """Hors dépôt, la provenance le dit au lieu d'échouer."""
    provenance = RunProvenance.collect(tmp_path)
    assert provenance.git_commit == UNKNOWN
    assert provenance.tags()[CODE_MODIFIED_TAG] == UNKNOWN


def test_versions_systeme_et_processeur_dans_les_tags() -> None:
    """Versions des bibliothèques, système et processeur : LightGBM déterministe ne garantit
    l'identité des résultats qu'avec les mêmes versions, le même système et le même processeur."""
    tags = RunProvenance.collect().tags()
    for name in ("python", "mlflow", "scikit-learn", "lightgbm"):
        assert tags[f"version_{name}"] != UNKNOWN
    assert tags[SYSTEM_TAG] != UNKNOWN and tags[PROCESSOR_TAG] != UNKNOWN


def test_statut_git_illisible_donne_etat_inconnu(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Si « git status » échoue, l'état est inconnu : jamais déclaré propre par défaut."""
    original = RunProvenance._git

    def failing_status(repo_dir: Path, *args: str) -> str | None:
        return None if args[0] == "status" else original(repo_dir, *args)

    monkeypatch.setattr(RunProvenance, "_git", staticmethod(failing_status))
    provenance = RunProvenance.collect(repo)
    assert provenance.code_modified is None
    assert provenance.tags()[CODE_MODIFIED_TAG] == UNKNOWN


def test_empreinte_du_notebook_ignore_les_sorties(tmp_path: Path) -> None:
    """L'empreinte change avec le code, pas avec les sorties produites par l'exécution."""
    path = tmp_path / "nb.ipynb"
    cell = nbformat.v4.new_code_cell("x = 1")
    nbformat.write(nbformat.v4.new_notebook(cells=[cell]), path)
    reference = RunProvenance.notebook_fingerprint(path)

    cell.outputs = [nbformat.v4.new_output("stream", name="stdout", text="1")]
    nbformat.write(nbformat.v4.new_notebook(cells=[cell]), path)
    assert RunProvenance.notebook_fingerprint(path) == reference

    nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("x = 2")]), path)
    assert RunProvenance.notebook_fingerprint(path) != reference


def write_notebook(path: Path, code: str) -> Path:
    """Notebook d'une seule cellule de code, écrit sur le disque."""
    nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(code)]), path)
    return path


def test_run_rapproche_du_notebook_courant(tmp_path: Path) -> None:
    """Run du notebook actuel accepté ; le notebook change : le modèle ne correspond plus au code."""
    notebook = write_notebook(tmp_path / "03.ipynb", "x = 1")
    run_sha = RunProvenance.notebook_fingerprint(notebook)
    RunProvenance.require_same_notebook(run_sha, notebook)

    write_notebook(notebook, "x = 2")
    with pytest.raises(NotebookVersionMismatchError, match=r"Réexécuter 03\.ipynb") as refused:
        RunProvenance.require_same_notebook(run_sha, notebook)
    assert "autre version" in str(refused.value)
    assert run_sha in str(refused.value)
    assert RunProvenance.notebook_fingerprint(notebook) in str(refused.value)


@pytest.mark.parametrize("run_sha", [float("nan"), ""], ids=["tag_absent_nan", "vide"])
def test_run_sans_empreinte_refuse(tmp_path: Path, run_sha: object) -> None:
    """Tag absent (NaN dans search_runs) ou vide : provenance non attestée, run refusé."""
    notebook = write_notebook(tmp_path / "03.ipynb", "x = 1")
    with pytest.raises(NotebookVersionMismatchError, match="ne porte pas d'empreinte"):
        RunProvenance.require_same_notebook(run_sha, notebook)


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


def test_notebook_compare_au_commit_sur_son_code(notebook_repo: Path) -> None:
    """Code identique au commit : « true », même avec des sorties ; code modifié : « false »."""
    notebook = notebook_repo / "notebooks" / "03.ipynb"
    tags = RunProvenance.notebook_tags(notebook, notebook_repo)
    assert tags == {
        NOTEBOOK_SHA_TAG: RunProvenance.notebook_fingerprint(notebook),
        NOTEBOOK_COMMITTED_TAG: "true",
    }

    cell = nbformat.v4.new_code_cell("x = 1")
    cell.outputs = [nbformat.v4.new_output("stream", name="stdout", text="1")]
    nbformat.write(nbformat.v4.new_notebook(cells=[cell]), notebook)
    assert RunProvenance.notebook_tags(notebook, notebook_repo)[NOTEBOOK_COMMITTED_TAG] == "true"

    write_notebook(notebook, "x = 2")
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
