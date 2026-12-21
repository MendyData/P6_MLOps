"""Tests du retrait des sorties à données individuelles et des chemins du poste.

Exécution depuis la racine du projet : uv run pytest tests/test_notebook_privacy.py
"""

import os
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


def notebook_with(output: dict) -> dict:
    """Notebook d'une seule cellule de code exécutée portant la sortie donnée."""
    cell = nbformat.v4.new_code_cell("x", execution_count=1)
    cell.outputs = [output]
    return nbformat.v4.new_notebook(cells=[cell])


def display_output(data: dict) -> dict:
    """Sortie riche (display_data) portant les représentations MIME données."""
    return nbformat.v4.new_output("display_data", data=data)


def error_output(evalue: str, traceback: list[str]) -> dict:
    """Sortie d'erreur Jupyter (exception levée par la cellule)."""
    return nbformat.v4.new_output("error", ename="FileNotFoundError", evalue=evalue, traceback=traceback)


TOP_INCOMES = "        SK_ID_CURR  TARGET  AMT_INCOME_TOTAL\n43210       123456       1  250,000,000.0000\n"
AGGREGATE = (
    "Clients distincts (SK_ID_CURR) : 246,008\n"
    "                              nb_manquants  taux_manquant\n"
    "COMMONAREA_MEDI                     171811         0.6984\n"
)
TRACEBACK_WITH_PATH = [
    "\x1b[1;31mFileNotFoundError\x1b[0m                         Traceback (most recent call last)",
    "File \x1b[1;32mC:\\Users\\Bob\\proj\\a.py:3\x1b[0m\n",
]


# --- Détection des clients individuels ---------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(TOP_INCOMES, id="tableau_head"),
        pytest.param(
            "            revenu_brut\nSK_ID_CURR             \n123456      250000000.0\n", id="index_client"
        ),
        # Ligne d'un DataFrame affichée en Series (df.iloc[0])
        pytest.param(
            "SK_ID_CURR    123456\nTARGET             1\nName: 43210, dtype: int64\n", id="ligne_iloc"
        ),
        # Identifiant hors de la première colonne : aligné à droite sous son en-tête
        pytest.param(
            "       TARGET  SK_ID_CURR          AMT\n43210       1      123456  250000000.0\n",
            id="colonne_quelconque",
        ),
        # Clients transposés et tronqués (df.head(10).T, largeur de 80 caractères)
        pytest.param(
            "                        0              1  ...              8              9\n"
            "SK_ID_CURR  312345.000000  323456.000000  ...  198765.000000  223344.000000\n",
            id="transpose_tronque",
        ),
        # Colonne seule (df["SK_ID_CURR"].head())
        pytest.param("0    123456\n1    234567\nName: SK_ID_CURR, dtype: int64\n", id="colonne_seule"),
        pytest.param("{'SK_ID_CURR': 123456, 'TARGET': 1}\n", id="dict_d_une_ligne"),
        pytest.param("{'SK_ID_CURR': {0: 312345, 1: 323456}, 'TARGET': {0: 0, 1: 0}}\n", id="to_dict"),
        pytest.param('{"SK_ID_CURR":{"0":312345,"1":323456},"TARGET":{"0":0,"1":0}}\n', id="to_json"),
        pytest.param("Pandas(Index=43210, TARGET=1, SK_ID_CURR=123456, AMT=250000000.0)\n", id="itertuples"),
        # to_csv sous Windows : fins de ligne CRLF
        pytest.param("SK_ID_CURR,TARGET,AMT\r\n123456,1,87654.32109876543\r\n", id="to_csv_windows"),
        # Format d'affichage des notebooks du projet
        pytest.param("Client 145678 | probabilité 0.095", id="client_nomme"),
        # Faux positif assumé : un nunique de SK_ID_CURR dans la plage des identifiants ne se
        # distingue pas d'une ligne de client ; le projet affiche ses comptages avec séparateur
        pytest.param("SK_ID_CURR    307511\nTARGET 2\ndtype: int64\n", id="nunique_retire_par_prudence"),
    ],
)
def test_sortie_montrant_un_client_detectee(text: str) -> None:
    """Formes produites par pandas et par les notebooks : la sortie est à retirer."""
    assert NotebookPrivacy.shows_individual_data(code_cell(text))


@pytest.mark.parametrize(
    "output",
    [
        pytest.param(
            display_output({"application/json": {"SK_ID_CURR": 123456, "TARGET": 1}}), id="sortie_json"
        ),
        pytest.param(error_output("Client 145678 introuvable", ["KeyError: 145678"]), id="trace_d_erreur"),
    ],
)
def test_client_dans_une_sortie_riche_ou_une_erreur_retire(output: dict) -> None:
    """Sorties JSON et traces d'erreur sont lues : le client détecté est remplacé par la note."""
    notebook = notebook_with(output)
    assert NotebookPrivacy.individual_cells(notebook) == [0]
    redacted, _ = NotebookPrivacy.redact(notebook)
    assert NotebookPrivacy.output_text(redacted["cells"][0]["outputs"][0]) == REDACTION_NOTE


def test_cellule_taguee_retiree_meme_sans_identifiant() -> None:
    """Le tag couvre les sorties non détectables, par exemple un graphique d'un client."""
    assert NotebookPrivacy.shows_individual_data(code_cell("graphique", tags=[PRIVATE_TAG]))


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(AGGREGATE, id="comptage_avec_milliers"),
        # Valeur dans la plage des identifiants, mais sous une autre colonne que SK_ID_CURR
        pytest.param(
            "            SK_ID_CURR  DAYS_EMPLOYED\nanomalie         55374         365243\n",
            id="autre_colonne",
        ),
        # Moyenne décimale à côté de la clé : pas un identifiant
        pytest.param("SK_ID_CURR    278180.5\nTARGET           0.08\ndtype: float64\n", id="moyenne"),
        # Exploration de la table d'entraînement (246 008 lignes) : comptages dans la plage
        pytest.param(
            " #   Column      Non-Null Count   Dtype  \n---  ------      --------------   -----  \n"
            " 0   SK_ID_CURR  246008 non-null  int64  \n 1   TARGET      246008 non-null  int64  \n",
            id="info",
        ),
        pytest.param(
            "          SK_ID_CURR\ncount  246008.000000\nmean   223005.500000\nmin    100002.000000\n"
            "max    346009.000000\n",
            id="describe",
        ),
        pytest.param(
            "               count           mean  ...            75%            max\n"
            "SK_ID_CURR  246008.0  223005.500000  ...  284507.250000  346009.000000\n"
            "TARGET      246008.0       0.499858  ...       1.000000       1.000000\n",
            id="describe_transpose",
        ),
    ],
)
def test_agregats_conserves(text: str) -> None:
    """Comptages, valeurs d'une autre colonne, moyennes, info() et describe() : pas des clients."""
    assert not NotebookPrivacy.shows_individual_data(code_cell(text))


@pytest.mark.parametrize(
    "text",
    [
        # Une ligne qui répète 40 000 fois la clé après 20 000 en-têtes : relecture quadratique
        pytest.param("SK_ID_CURR  \n 1\n" * 20_000 + "SK_ID_CURR " * 40_000 + "\n", id="cle_repetee"),
        # 8 000 en-têtes à des positions différentes, puis 8 000 lignes : coût lignes x positions
        pytest.param("SK_ID_CURR " * 8_000 + "\n" + "x 1\n" * 8_000, id="en_tetes_multiples"),
    ],
)
def test_longue_sortie_analysee_en_temps_lineaire(text: str) -> None:
    """Une longue sortie est analysée en temps linéaire : la CI n'est jamais bloquée."""
    start = time.perf_counter()
    assert not NotebookPrivacy.shows_individual_data(code_cell(text))
    assert time.perf_counter() - start < LINEAR_TIME_LIMIT_SECONDS


def test_retrait_sans_modifier_l_original_et_idempotent() -> None:
    """Copie nettoyée, original intact ; un second passage ne trouve plus rien."""
    notebook = nbformat.v4.new_notebook(cells=[code_cell(AGGREGATE), code_cell(TOP_INCOMES)])
    redacted, positions = NotebookPrivacy.redact(notebook)
    assert positions == [1]
    assert NotebookPrivacy.output_text(redacted["cells"][1]["outputs"][0]) == REDACTION_NOTE
    assert redacted["cells"][0]["outputs"] == notebook["cells"][0]["outputs"]
    assert "123456" in NotebookPrivacy.output_text(notebook["cells"][1]["outputs"][0])
    assert NotebookPrivacy.redact(redacted)[1] == []


# --- Chemins du dossier personnel ------------------------------------------------------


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


@pytest.mark.parametrize(
    "output",
    [
        pytest.param(
            error_output("[Errno 2] C:\\Users\\Bob\\proj\\data.csv", TRACEBACK_WITH_PATH), id="trace_d_erreur"
        ),
        pytest.param(
            display_output({"text/markdown": "Fichier : C:\\Users\\Bob\\proj\\x.md"}), id="markdown"
        ),
        pytest.param(
            display_output(
                {"application/json": {"chemin": "C:\\Users\\Bob\\proj", "liste": ["/home/bob/run"]}}
            ),
            id="json",
        ),
    ],
)
def test_chemins_nettoyes_dans_les_traces_et_les_sorties_riches(output: dict) -> None:
    """Message et trace d'erreur, représentations Markdown et JSON : chemins détectés puis remplacés."""
    notebook = notebook_with(output)
    assert NotebookPrivacy.cells_with_local_paths(notebook) == [0]
    redacted, positions = NotebookPrivacy.redact(notebook)
    assert positions == [0]
    assert "bob" not in str(redacted["cells"][0]["outputs"][0]).lower()
    assert NotebookPrivacy.cells_with_local_paths(redacted) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("/home/bob/proj/a.py:3: avertissement\n", "~/proj/a.py:3: avertissement\n", id="linux"),
        pytest.param("/c/Users/Windows 11/proj/a.py\n", "~/proj/a.py\n", id="git_bash"),
        pytest.param("'C:\\\\Users\\\\Bob\\\\x'\n", "'~\\\\x'\n", id="repr_python"),
        pytest.param("D:/Users/Bob/x\n", "~/x\n", id="barres_obliques"),
        pytest.param("c:\\users\\bob\\proj\\a.py\n", "~\\proj\\a.py\n", id="normcase"),
        pytest.param("/mnt/c/Users/Bob/proj/a.py\n", "~/proj/a.py\n", id="wsl_depuis_linux"),
        pytest.param("\\\\wsl$\\Ubuntu\\home\\bob\\proj\n", "~\\proj\n", id="wsl_depuis_windows"),
    ],
)
def test_autres_formes_de_dossier_personnel(text: str, expected: str) -> None:
    """Linux, Git Bash, WSL, repr Python, barres obliques et minuscules : remplacés par « ~ »."""
    redacted, positions = NotebookPrivacy.redact(nbformat.v4.new_notebook(cells=[code_cell(text)]))
    assert positions == [0]
    assert NotebookPrivacy.output_text(redacted["cells"][0]["outputs"][0]) == expected


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("Le dossier /home est partagé\n", id="sans_compte"),
        pytest.param("https://example.org/home/page\n", id="url"),
        # La casse de « Users » n'est ignorée qu'après une lettre de lecteur
        pytest.param("GET /v/users/42 HTTP/1.1\n", id="chemin_d_api"),
    ],
)
def test_faux_positifs_de_dossier_personnel(text: str) -> None:
    """/home sans nom de compte, URL, chemin d'API : rien n'est remplacé."""
    notebook = nbformat.v4.new_notebook(cells=[code_cell(text)])
    assert NotebookPrivacy.cells_with_local_paths(notebook) == []
    assert NotebookPrivacy.redact(notebook)[1] == []


# --- Ligne de commande et écriture atomique -----------------------------------------------


def test_ligne_de_commande(tmp_path: Path) -> None:
    """--check échoue tant qu'il reste des données ; --redact les retire sans fichier temporaire."""
    path = tmp_path / "nb.ipynb"
    nbformat.write(nbformat.v4.new_notebook(cells=[code_cell(TOP_INCOMES)]), path)
    assert PrivacyCli.main(["--check", str(path)]) == 1
    assert PrivacyCli.main(["--redact", str(path)]) == 0
    assert PrivacyCli.main(["--check", str(path)]) == 0
    assert "123456" not in path.read_text(encoding="utf-8")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["nb.ipynb"]


@pytest.mark.parametrize(
    ("output", "expected_code"),
    [pytest.param(TOP_INCOMES, 1, id="fuite_trouvee"), pytest.param(AGGREGATE, 0, id="sans_fuite")],
)
def test_controle_n_ecrit_rien(tmp_path: Path, output: str, expected_code: int) -> None:
    """--check ne modifie ni le contenu ni la date de modification, qu'il trouve une fuite ou non.

    La date est d'abord reculée d'un jour : une réécriture, même d'un contenu identique, la
    remettrait à l'heure courante, quelle que soit la résolution du système de fichiers.
    """
    path = tmp_path / "nb.ipynb"
    nbformat.write(nbformat.v4.new_notebook(cells=[code_cell(output)]), path)
    one_day_ago_ns = time.time_ns() - 86_400 * 10**9
    os.utime(path, ns=(one_day_ago_ns, one_day_ago_ns))
    original = path.read_bytes()
    assert PrivacyCli.main(["--check", str(path)]) == expected_code
    assert path.read_bytes() == original
    assert path.stat().st_mtime_ns == one_day_ago_ns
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
