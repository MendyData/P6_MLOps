"""Tests du retrait des sorties à données individuelles.

Exécution depuis la racine du projet : uv run pytest tests/test_notebook_privacy.py
"""

import time
from pathlib import Path

import nbformat
import pytest

from notebook_privacy import PRIVATE_TAG, REDACTION_NOTE, NotebookPrivacy, PrivacyCli

# Durée maximale d'analyse d'une longue sortie : large marge pour une machine de CI lente
# (quelques dixièmes de seconde en temps linéaire, plusieurs dizaines en temps quadratique)
LINEAR_TIME_LIMIT_SECONDS = 5.0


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


@pytest.mark.parametrize(
    "text",
    [
        # Ligne d'un DataFrame affichée en Series : entiers, ou flottants si colonnes mixtes
        "SK_ID_CURR    114967\nTARGET             1\nName: 10196, dtype: int64\n",
        "TARGET                1.0\nSK_ID_CURR       114967.0\nName: 10196, dtype: float64\n",
        # DataFrame d'une ligne transposé
        "                  10196\nTARGET              1.0\nSK_ID_CURR     114967.0\n",
        # dict (to_dict), avec ou sans scalaire NumPy 2, et tuple nommé (itertuples)
        "{'SK_ID_CURR': 114967, 'TARGET': 1}\n",
        "{'TARGET': 1.0, 'SK_ID_CURR': 114967.0, 'AMT': 117000000.0}\n",
        "{'SK_ID_CURR': np.int64(114967), 'TARGET': np.int64(1)}\n",
        "Pandas(Index=10196, TARGET=1, SK_ID_CURR=114967, AMT=117000000.0)\n",
        # Identifiant hors de la première colonne d'un tableau
        "       TARGET  SK_ID_CURR          AMT\n10196       1      114967  117000000.0\n",
        # Plusieurs clients transposés (df.head(2).T) ; colonne seule (df["SK_ID_CURR"].head())
        "                        0              1\nSK_ID_CURR  114967.000000  200001.000000\n"
        "TARGET           1.000000       1.000000\n",
        "0    114967\n1    200001\nName: SK_ID_CURR, dtype: int64\n",
        # Transposé tronqué (df.head(10).T, largeur de 80 caractères)
        "                        0              1  ...              8              9\n"
        "SK_ID_CURR  268576.000000  282339.000000  ...  188790.000000  211092.000000\n",
        # Dict et JSON orientés par colonne (to_dict(), to_json())
        "{'SK_ID_CURR': {0: 268576, 1: 282339}, 'TARGET': {0: 0, 1: 0}}\n",
        '{"SK_ID_CURR":{"0":268576,"1":282339},"TARGET":{"0":0,"1":0}}\n',
        # Identifiant stocké en texte ; export CSV (to_csv) ; client nommé, autres écritures
        "{'SK_ID_CURR': '114967', 'TARGET': 1}\n",
        "SK_ID_CURR,TARGET,AMT\r\n114967,1,94267.12825072718\r\n",
        "Client 131838, probabilité 0.095\n",
        "Client : 131838 refusé\n",
        "client n°131838\n",
    ],
)
def test_autres_formes_de_lignes_de_clients_detectees(text: str) -> None:
    """Series sur une ligne, dict, tuple nommé, colonne quelconque, virgule : sortie à retirer."""
    assert NotebookPrivacy.shows_individual_data(code_cell(text))


def test_client_dans_une_sortie_json_detecte() -> None:
    """Un enregistrement client sérialisé en JSON (clé "SK_ID_CURR") est détecté."""
    output = display_output({"application/json": {"SK_ID_CURR": 114967, "TARGET": 1}})
    assert NotebookPrivacy.individual_cells(notebook_with(output)) == [0]


@pytest.mark.parametrize(
    "text",
    [
        # Valeur dans la plage des identifiants, mais sous une autre colonne que SK_ID_CURR
        "            SK_ID_CURR  DAYS_EMPLOYED\nanomalie         55374         365243\n",
        # Moyenne ou montant décimal à côté de la clé : pas un identifiant
        "SK_ID_CURR    278180.5\nTARGET           0.08\ndtype: float64\n",
        "{'SK_ID_CURR': 135000.5}\n",
        # Clé citée dans une phrase, comptage avec séparateur de milliers
        "Clé ['SK_ID_CURR'] : 246,008 valeurs\n",
        # Sorties d'exploration courantes sur la table d'entraînement (246 008 lignes) : le
        # comptage tombe dans la plage des identifiants, mais n'est pas un client
        " #   Column      Non-Null Count   Dtype  \n---  ------      --------------   -----  \n"
        " 0   SK_ID_CURR  246008 non-null  int64  \n 1   TARGET      246008 non-null  int64  \n",
        "          SK_ID_CURR\ncount  246008.000000\nmean   223005.500000\nmin    100002.000000\n"
        "max    346009.000000\n",
        "               count           mean  ...            75%            max\n"
        "SK_ID_CURR  246008.0  223005.500000  ...  284507.250000  346009.000000\n"
        "TARGET      246008.0       0.499858  ...       1.000000       1.000000\n",
    ],
    ids=["autre_colonne", "moyenne", "decimal", "milliers", "info", "describe", "describe_T"],
)
def test_agregats_proches_d_une_ligne_de_client_conserves(text: str) -> None:
    """Valeurs d'une autre colonne, décimales, milliers, info() ou describe() : pas des clients."""
    assert not NotebookPrivacy.shows_individual_data(code_cell(text))


@pytest.mark.parametrize(
    "text",
    [
        "SK_ID_CURR    307511\nTARGET 2\ndtype: int64\n",
        "TARGET\n0    226257\n1     19751\nName: SK_ID_CURR, dtype: int64\n",
    ],
    ids=["nunique", "nunique_par_classe"],
)
def test_statistique_de_la_colonne_identifiant_retiree_par_prudence(text: str) -> None:
    """Un comptage de la colonne SK_ID_CURR qui tombe dans la plage des identifiants est retiré.

    Faux positif assumé : rien ne distingue « SK_ID_CURR    307511 » d'un nunique de celui d'une
    ligne de client, ni un nunique par classe d'une Series d'identifiants. Le filet tranche du
    côté de la prudence ; le projet affiche ses comptages de clients avec un séparateur de
    milliers (« 246,008 »), que le filet ne vise pas.
    """
    assert NotebookPrivacy.shows_individual_data(code_cell(text))


def test_longue_sortie_analysee_en_temps_lineaire() -> None:
    """Une longue sortie qui répète la clé est analysée en temps linéaire (CI jamais bloquée).

    Témoin d'un parcours quadratique : 20 000 lignes d'en-têtes sans identifiant, puis une seule
    ligne qui répète 40 000 fois la clé, prenaient plusieurs dizaines de secondes.
    """
    text = "SK_ID_CURR  \n 1\n" * 20_000 + "SK_ID_CURR " * 40_000 + "\n"
    start = time.perf_counter()
    assert not NotebookPrivacy.shows_individual_data(code_cell(text))
    assert time.perf_counter() - start < LINEAR_TIME_LIMIT_SECONDS


def test_en_tetes_a_positions_multiples_analyses_en_temps_lineaire() -> None:
    """Des en-têtes à des positions toutes différentes, puis des lignes : coût toujours linéaire.

    Témoin d'un coût en nombre de lignes x nombre de positions d'en-tête : une ligne qui répète
    8 000 fois la clé, suivie de 8 000 lignes courtes, prenait près de 40 secondes.
    """
    text = "SK_ID_CURR " * 8_000 + "\n" + "x 1\n" * 8_000
    start = time.perf_counter()
    assert not NotebookPrivacy.shows_individual_data(code_cell(text))
    assert time.perf_counter() - start < LINEAR_TIME_LIMIT_SECONDS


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
    assert PrivacyCli.main(["--check", str(path)]) == 1
    assert PrivacyCli.main(["--redact", str(path)]) == 0
    assert PrivacyCli.main(["--check", str(path)]) == 0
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
    assert PrivacyCli.main(["--check", str(path)]) == 1
    assert PrivacyCli.main(["--redact", str(path)]) == 0
    assert PrivacyCli.main(["--check", str(path)]) == 0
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
        # Minuscules (os.path.normcase) ; WSL vu de Linux (/mnt) et vu de Windows (\\wsl$)
        ("c:\\users\\bob\\proj\\a.py\n", "~\\proj\\a.py\n"),
        ("C:/USERS/Bob/x\n", "~/x\n"),
        ("/mnt/c/Users/Bob/proj/a.py\n", "~/proj/a.py\n"),
        ("/mnt/d/Users/Prenom Nom/x\n", "~/x\n"),
        ("\\\\wsl$\\Ubuntu\\home\\bob\\proj\n", "~\\proj\n"),
        ("\\\\wsl.localhost\\Ubuntu-24.04\\home\\bob\\proj\n", "~\\proj\n"),
    ],
)
def test_autres_formes_de_dossier_personnel(text: str, expected: str) -> None:
    """Linux, macOS, Git Bash, WSL, minuscules, repr Python et barres obliques : remplacés."""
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
        "/mnt/data/fichier.csv\n",
        # Chemin d'API : la casse de « Users » n'est ignorée qu'après une lettre de lecteur
        "GET /v/users/42 HTTP/1.1\n",
        "voir /mnt/c/Users\n",
        "\\\\wsl$\\Ubuntu\\home\n",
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
    assert PrivacyCli.main(["--redact", str(path)]) == 0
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

    monkeypatch.setattr("notebook_privacy.os.replace", failing_replace)
    with pytest.raises(OSError, match="disque plein"):
        PrivacyCli.main(["--redact", str(path)])
    assert path.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ["nb.ipynb"]
