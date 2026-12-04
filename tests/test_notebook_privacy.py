"""Tests du retrait des sorties à données individuelles.

Exécution depuis la racine du projet : uv run pytest tests/test_notebook_privacy.py
"""

from pathlib import Path

import nbformat
import pytest

from src.notebook_privacy import PRIVATE_TAG, REDACTION_NOTE, NotebookPrivacy, main


def code_cell(text: str, tags: list[str] | None = None) -> dict:
    """Cellule de code exécutée dont la sortie est le texte donné."""
    cell = nbformat.v4.new_code_cell("x", execution_count=1)
    cell.outputs = [nbformat.v4.new_output("stream", name="stdout", text=text)]
    if tags:
        cell.metadata["tags"] = tags
    return cell


TOP_INCOMES = (
    "        SK_ID_CURR  TARGET  AMT_INCOME_TOTAL\n"
    "10196       114967       1  117,000,000.0000\n"
)
INDEXED_BY_CLIENT = "            revenu_brut\nSK_ID_CURR             \n114967      117000000.0\n"
AGGREGATE = (
    "Clients distincts (SK_ID_CURR) : 246,008\n"
    "                              nb_manquants  taux_manquant\n"
    "COMMONAREA_MEDI                     171811         0.6984\n"
)


@pytest.mark.parametrize("text", [TOP_INCOMES, INDEXED_BY_CLIENT, "Client 131838 | probabilité 0.095"])
def test_lignes_de_clients_detectees(text: str) -> None:
    """Identifiant client sur une ligne de tableau, en index, ou nommé : sortie à retirer."""
    assert NotebookPrivacy.shows_individual_data(code_cell(text))


@pytest.mark.parametrize(
    "text",
    [AGGREGATE, "SK_ID_CURR\n  135000.0 mean\n", "SK_ID_CURR  nunique\n307,511 lignes\n"],
)
def test_agregats_conserves(text: str) -> None:
    """Comptages, moyennes ou milliers dans la plage des identifiants : pas des clients."""
    assert not NotebookPrivacy.shows_individual_data(code_cell(text))


def test_cellule_taguee_retiree_meme_sans_identifiant() -> None:
    """Le tag couvre les sorties non détectables, par exemple un graphique d'un client."""
    assert NotebookPrivacy.shows_individual_data(code_cell("graphique", tags=[PRIVATE_TAG]))


def test_retrait_sans_modifier_l_original_et_idempotent() -> None:
    """Copie nettoyée, original intact ; un second passage ne trouve plus rien."""
    notebook = nbformat.v4.new_notebook(cells=[code_cell(AGGREGATE), code_cell(TOP_INCOMES)])
    redacted, positions = NotebookPrivacy.redact(notebook)
    assert positions == [1]
    assert NotebookPrivacy.output_text(redacted["cells"][1]["outputs"][0]) == REDACTION_NOTE
    assert redacted["cells"][0]["outputs"] == notebook["cells"][0]["outputs"]
    assert "114967" in NotebookPrivacy.output_text(notebook["cells"][1]["outputs"][0])
    assert NotebookPrivacy.redact(redacted)[1] == []


def test_ligne_de_commande(tmp_path: Path) -> None:
    """--check échoue tant qu'il reste des données ; --redact les retire du fichier."""
    path = tmp_path / "nb.ipynb"
    nbformat.write(nbformat.v4.new_notebook(cells=[code_cell(TOP_INCOMES)]), path)
    assert main(["--check", str(path)]) == 1
    assert main(["--redact", str(path)]) == 0
    assert main(["--check", str(path)]) == 0
    assert "114967" not in path.read_text(encoding="utf-8")


def test_chemins_du_dossier_personnel_remplaces() -> None:
    """Le compte Windows et l'arborescence locale ne sont pas publiés ; le reste est gardé."""
    warning = "C:\\Users\\Prenom Nom\\Desktop\\P6\\.venv\\Lib\\site.py:12: UserWarning: attention\n"
    notebook = nbformat.v4.new_notebook(cells=[code_cell(warning)])
    assert NotebookPrivacy.cells_with_local_paths(notebook) == [0]
    redacted, positions = NotebookPrivacy.redact(notebook)
    text = NotebookPrivacy.output_text(redacted["cells"][0]["outputs"][0])
    assert positions == [0]
    assert "Prenom Nom" not in text and text.startswith("~\\Desktop") and "UserWarning" in text
    assert NotebookPrivacy.cells_with_local_paths(redacted) == []
