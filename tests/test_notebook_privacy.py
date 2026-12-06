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


TOP_INCOMES = "        SK_ID_CURR  TARGET  AMT_INCOME_TOTAL\n10196       114967       1  117,000,000.0000\n"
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


def notebook_with(output: dict) -> dict:
    """Notebook d'une seule cellule de code exécutée portant la sortie donnée."""
    cell = nbformat.v4.new_code_cell("x", execution_count=1)
    cell.outputs = [output]
    return nbformat.v4.new_notebook(cells=[cell])


def error_output(evalue: str, traceback: list[str]) -> dict:
    """Sortie d'erreur Jupyter (exception levée par la cellule)."""
    return nbformat.v4.new_output("error", ename="FileNotFoundError", evalue=evalue, traceback=traceback)


TRACEBACK_WITH_PATH = [
    "\x1b[1;31mFileNotFoundError\x1b[0m                         Traceback (most recent call last)",
    "File \x1b[1;32mC:\\Users\\Bob\\proj\\a.py:3\x1b[0m\n",
]


def test_trace_d_erreur_avec_chemin_detectee_et_nettoyee() -> None:
    """Une sortie « error » est lue : chemins du traceback et de evalue détectés puis remplacés."""
    output = error_output("[Errno 2] C:\\Users\\Bob\\proj\\data.csv", TRACEBACK_WITH_PATH)
    notebook = notebook_with(output)
    assert NotebookPrivacy.cells_with_local_paths(notebook) == [0]
    redacted, positions = NotebookPrivacy.redact(notebook)
    cleaned = redacted["cells"][0]["outputs"][0]
    assert positions == [0]
    assert "Bob" not in cleaned["evalue"] and "Bob" not in "".join(cleaned["traceback"])
    assert cleaned["evalue"].endswith("~\\proj\\data.csv")
    assert NotebookPrivacy.cells_with_local_paths(redacted) == []


def test_trace_d_erreur_avec_client_retiree() -> None:
    """Un identifiant client dans le message d'erreur déclenche le retrait de la sortie."""
    notebook = notebook_with(error_output("Client 131838 introuvable", ["KeyError: 131838"]))
    assert NotebookPrivacy.individual_cells(notebook) == [0]
    redacted, _ = NotebookPrivacy.redact(notebook)
    assert NotebookPrivacy.output_text(redacted["cells"][0]["outputs"][0]) == REDACTION_NOTE


def test_ligne_de_commande_sur_trace_d_erreur(tmp_path: Path) -> None:
    """--check échoue sur un chemin local dans une trace ; --redact l'efface du fichier."""
    path = tmp_path / "nb.ipynb"
    nbformat.write(nbformat.from_dict(notebook_with(error_output("échec", TRACEBACK_WITH_PATH))), path)
    assert main(["--check", str(path)]) == 1
    assert main(["--redact", str(path)]) == 0
    assert main(["--check", str(path)]) == 0
    assert "Bob" not in path.read_text(encoding="utf-8")


def display_output(data: dict) -> dict:
    """Sortie riche (display_data) portant les représentations MIME données."""
    return nbformat.v4.new_output("display_data", data=data)


@pytest.mark.parametrize(
    "data",
    [
        {"text/markdown": "Fichier : C:\\Users\\Bob\\proj\\x.md"},
        {"application/json": {"chemin": "C:\\Users\\Bob\\proj", "liste": ["/home/bob/run"]}},
    ],
)
def test_sorties_markdown_et_json_nettoyees(data: dict) -> None:
    """Les représentations Markdown et JSON sont inspectées et nettoyées des chemins locaux."""
    notebook = notebook_with(display_output(data))
    assert NotebookPrivacy.cells_with_local_paths(notebook) == [0]
    redacted, positions = NotebookPrivacy.redact(notebook)
    cleaned = str(redacted["cells"][0]["outputs"][0]["data"])
    assert positions == [0]
    assert "Bob" not in cleaned and "bob" not in cleaned
    assert NotebookPrivacy.cells_with_local_paths(redacted) == []


@pytest.mark.parametrize(
    "data",
    [{"text/markdown": "**Client 131838** : refusé"}, {"application/json": {"titre": "Client 131838"}}],
)
def test_sorties_markdown_et_json_avec_client_detectees(data: dict) -> None:
    """Un client nommé dans une sortie Markdown ou JSON est détecté."""
    assert NotebookPrivacy.individual_cells(notebook_with(display_output(data))) == [0]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("/home/bob/proj/a.py:3: avertissement\n", "~/proj/a.py:3: avertissement\n"),
        ("/Users/alice/proj/a.py\n", "~/proj/a.py\n"),
        ("/c/Users/Windows 11/proj/a.py\n", "~/proj/a.py\n"),
        ("'C:\\\\Users\\\\Bob\\\\x'\n", "'~\\\\x'\n"),
        ("D:/Users/Bob/x\n", "~/x\n"),
    ],
)
def test_autres_formes_de_dossier_personnel(text: str, expected: str) -> None:
    """Linux, macOS, Git Bash, repr Python (barres doublées) et barres obliques : remplacés."""
    redacted, positions = NotebookPrivacy.redact(nbformat.v4.new_notebook(cells=[code_cell(text)]))
    assert positions == [0]
    assert NotebookPrivacy.output_text(redacted["cells"][0]["outputs"][0]) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Le dossier /home est partagé\n",
        "chemin /home/ seul\n",
        "voir /Users\n",
        "https://example.org/home/page\n",
        "data/home/fichier.csv\n",
    ],
)
def test_faux_positifs_de_dossier_personnel(text: str) -> None:
    """/home ou /Users sans nom de compte, ou au milieu d'une URL : rien n'est remplacé."""
    notebook = nbformat.v4.new_notebook(cells=[code_cell(text)])
    assert NotebookPrivacy.cells_with_local_paths(notebook) == []
    assert NotebookPrivacy.redact(notebook)[1] == []


def test_ecriture_atomique_sans_fichier_temporaire(tmp_path: Path) -> None:
    """--redact remplace le fichier sans laisser de fichier temporaire dans le dossier."""
    path = tmp_path / "nb.ipynb"
    nbformat.write(nbformat.v4.new_notebook(cells=[code_cell(TOP_INCOMES)]), path)
    assert main(["--redact", str(path)]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["nb.ipynb"]


def test_ecriture_interrompue_laisse_l_original_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Si le remplacement échoue, l'original est inchangé et le temporaire est supprimé."""
    path = tmp_path / "nb.ipynb"
    nbformat.write(nbformat.v4.new_notebook(cells=[code_cell(TOP_INCOMES)]), path)
    original = path.read_bytes()

    def failing_replace(src: object, dst: object) -> None:
        """Simule une erreur disque au moment du remplacement."""
        raise OSError("disque plein")

    monkeypatch.setattr("src.notebook_privacy.os.replace", failing_replace)
    with pytest.raises(OSError, match="disque plein"):
        main(["--redact", str(path)])
    assert path.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ["nb.ipynb"]
