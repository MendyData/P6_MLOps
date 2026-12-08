"""Retrait des sorties de notebooks qui affichent des données de clients individuels.

Le jeu Home Credit (Kaggle) ne doit pas être redistribué : les notebooks publiés sur GitHub
gardent leurs sorties agrégées (taux, distributions, graphiques, métriques), qui assurent la
traçabilité, mais pas les lignes de clients individuels.

Les chemins du poste (C:\\Users\\<compte>\\..., /c/Users/<compte>, /mnt/c/Users/<compte>,
\\\\wsl$\\<distribution>\\home\\<compte>, /home/<compte>, /Users/<compte>) présents dans les
avertissements, les traces d'erreur et les sorties riches (HTML, Markdown, JSON) sont aussi
remplacés par « ~ » : ils révèleraient le compte et l'arborescence locale.

Une cellule est concernée si :
- elle porte le tag ``donnees-individuelles`` (explication d'un client, valeurs extrêmes) ;
- ou sa sortie montre un identifiant client (SK_ID_CURR) : filet de sécurité pour une cellule
  non taguée. Formes reconnues : ligne de tableau (identifiant en index ou dans la colonne
  SK_ID_CURR, où qu'elle soit), Series d'une ligne de client ou clients transposés (même
  tronqués), Series de la colonne SK_ID_CURR, dict et JSON (y compris orientés par colonne),
  tuple nommé, CSV (identifiant en première colonne), « Client <identifiant> ».

Le filet tranche du côté de la prudence : une statistique de la colonne SK_ID_CURR qui tombe
dans la plage des identifiants (nunique égal à 307511, globalement ou par classe) est retirée
comme une ligne de client, car rien ne les distingue dans le texte. Les sorties d'exploration
courantes (info(), describe(), comptages avec séparateur de milliers) ne sont pas visées.
Limites : une colonne d'identifiants passée en float64 dans un tableau (« 114967.0 »), un CSV
dont l'identifiant n'est pas en première colonne, le JSON orienté « split » (colonnes et
valeurs dans deux listes séparées) et les sorties que le texte ne trahit pas (graphique,
tableau stylé en HTML seul) relèvent du tag.

Outil de publication, hors du code d'exécution du projet (src/) : il ne sert ni à entraîner
ni à servir le modèle, seulement à contrôler les notebooks avant un commit (et dans la CI).

Usage, depuis la racine du projet :

    uv run python scripts/notebook_privacy.py --check notebooks/*.ipynb    # échoue s'il reste des données
    uv run python scripts/notebook_privacy.py --redact notebooks/*.ipynb   # retire ces sorties, en place
"""

import argparse
import copy
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import nbformat

PRIVATE_TAG = "donnees-individuelles"
REDACTION_NOTE = (
    "[Sortie retirée de la version publiée : elle affiche des données de clients individuels "
    "du jeu Kaggle Home Credit, dont la redistribution est interdite. Exécuter le notebook "
    "localement pour la voir.]\n"
)
# Plage des identifiants SK_ID_CURR du jeu (100002 à 456255)
CLIENT_ID = r"(?:1\d{5}|[23]\d{5}|4[0-5]\d{4})"
# Fin d'identifiant : ni chiffre, ni partie décimale (évite 135000.5). Une virgule termine
# l'identifiant (« Client 131838, refusé », séparateur CSV) : un groupe de milliers (307,511)
# ne suit jamais six chiffres, il ne peut donc pas être pris pour un identifiant.
ID_END = r"(?!\d|\.\d)"
# Identifiant en index d'un tableau, sur l'une des deux lignes qui suivent l'en-tête. Le groupe
# atomique s'arrête à la dernière clé de la ligne : sans lui, une ligne qui répète la clé serait
# relue jusqu'au bout pour chaque occurrence (temps quadratique).
ROW_WITH_CLIENT_ID = re.compile(
    r"(?m)^(?>[^\n]*SK_ID_CURR)[^\n]*\n(?:[^\n]*\n)?\s*(?:\d+\s+)?" + CLIENT_ID + ID_END
)
# Client nommé : « Client 131838 », « Client : 131838 », « client n°131838 »
NAMED_CLIENT = re.compile(r"[Cc]lient(?:[ \t]*(?::|n°|#)[ \t]*|\s+)" + CLIENT_ID + ID_END)
# Valeur associée à la clé : dict et JSON (« 'SK_ID_CURR': 114967 », valeur éventuellement
# entre guillemets), y compris orientés par colonne (to_dict(), to_json() : « 'SK_ID_CURR':
# {0: 114967 », « "SK_ID_CURR":{"0":114967 »), tuple nommé (« SK_ID_CURR=114967 »), scalaire
# NumPy 2 (« np.int64(114967) »). Une valeur passée en float64 s'écrit « 114967.0 » : la partie
# décimale nulle est acceptée.
KEYED_CLIENT_ID = re.compile(
    r"\bSK_ID_CURR['\"]?[ \t]*[:=][ \t]*(?:\{[ \t]*(?:\d+|['\"][^'\"\n]{0,64}['\"])[ \t]*:[ \t]*)?"
    r"['\"]?(?:np\.\w+\()?" + CLIENT_ID + r"(?:\.0+)?" + ID_END
)
# Ligne d'étiquette SK_ID_CURR suivie uniquement d'identifiants, et de « ... » si pandas tronque
# les colonnes : Series d'une ligne de client (df.iloc[0]), clients transposés (df.head(10).T).
# Une ligne de describe().T (« SK_ID_CURR  246008.0  223005.500000 ... ») ou de info()
# (« 0   SK_ID_CURR  246008 non-null ») n'en est pas.
CLIENT_ID_OR_ELLIPSIS = r"(?:" + CLIENT_ID + r"(?:\.0+)?|\.\.\.)"
SERIES_OF_CLIENT_IDS = re.compile(
    r"(?m)^[ \t]*SK_ID_CURR(?=(?:[ \t]+\.\.\.)*[ \t]+" + CLIENT_ID + r")"
    r"(?:[ \t]+" + CLIENT_ID_OR_ELLIPSIS + r")+[ \t]*$"
)
# En-tête de colonne d'un tableau texte : SK_ID_CURR isolé entre deux blancs
COLUMN_HEADER = re.compile(r"(?<!\S)SK_ID_CURR(?!\S)")
# Identifiant entier isolé d'une ligne de tableau (suivi d'un blanc ou de la fin de ligne). Une
# valeur décimale n'est pas retenue, même « 135000.0 » : dans un tableau, rien ne distingue une
# moyenne ronde d'un identifiant d'une colonne passée en float64 (NaN après une jointure),
# limite assumée de cette forme.
TABLE_CLIENT_ID = re.compile(r"(?<!\S)" + CLIENT_ID + r"(?!\S)")
# Ligne d'une Series : une étiquette d'index puis un identifiant seul
INDEXED_CLIENT_ID = re.compile(r"[ \t]*\S+[ \t]+" + CLIENT_ID + r"(?:\.0+)?[ \t]*$")
# Pied d'une Series extraite de la colonne SK_ID_CURR (df["SK_ID_CURR"].head())
CLIENT_ID_SERIES_FOOTER = re.compile(r"Name: SK_ID_CURR, ")
# Notebook ou cellule au format JSON de nbformat
NotebookDict = dict[str, Any]
# Représentations textuelles d'une sortie riche inspectées et nettoyées
TEXT_KINDS = ("text/plain", "text/html", "text/markdown")
JSON_KIND = "application/json"

# Dossier personnel du poste, remplacé par « ~ » :
# - Windows : X:\Users\<compte>, séparateurs \, \\ (repr Python d'un chemin) ou / ;
# - Git Bash : /x/Users/<compte> ; WSL : /mnt/x/Users/<compte> ; le compte Windows peut
#   contenir des espaces. Après une lettre de lecteur (X:), la casse de « Users » est ignorée
#   (os.path.normcase écrit c:\users\...) ; pas dans les formes POSIX, où /v/users/42 serait
#   un chemin d'API ;
# - dossier personnel d'une distribution WSL vu de Windows : \\wsl$\<distribution>\home\<compte>
#   ou \\wsl.localhost\... ;
# - Linux et macOS : /home/<compte> et /Users/<compte>, compte sans espace.
# Les formes POSIX exigent un nom de compte et un début de chemin (pas de lettre, de point,
# de deux-points, de tiret ni de barre juste avant) : « /home » seul ou une URL ne sont pas visés.
WINDOWS_SEP = r"(?:\\{1,2}|/)"
WINDOWS_ACCOUNT = r"[^\\/\n\"']+"
POSIX_ACCOUNT = r"[^\s\\/\"']+"
POSIX_START = r"(?<![\w.:/-])"
USER_HOME = re.compile(
    rf"[A-Za-z]:{WINDOWS_SEP}(?i:users){WINDOWS_SEP}{WINDOWS_ACCOUNT}"
    rf"|{POSIX_START}/(?:mnt/)?[A-Za-z]/Users/{WINDOWS_ACCOUNT}"
    rf"|\\{{2,4}}wsl(?:\$|\.localhost){WINDOWS_SEP}{WINDOWS_ACCOUNT}{WINDOWS_SEP}home{WINDOWS_SEP}{POSIX_ACCOUNT}"
    rf"|{POSIX_START}/(?:home|Users)/{POSIX_ACCOUNT}"
)


class NotebookPrivacy:
    """Détection et retrait des sorties à données individuelles d'un notebook."""

    @staticmethod
    def output_text(output: NotebookDict) -> str:
        """Texte d'une sortie : flux, texte brut, HTML, Markdown, JSON ou trace d'erreur.

        Le JSON est sérialisé (barres obliques inverses doublées, couvertes par ``USER_HOME``) ;
        une erreur fournit son message (``evalue``) puis les lignes de sa trace.
        """
        if "text" in output:
            return "".join(output["text"])
        data = output.get("data", {})
        parts = ["".join(data.get(kind, "")) for kind in TEXT_KINDS]
        if JSON_KIND in data:
            parts.append(json.dumps(data[JSON_KIND], ensure_ascii=False, indent=1))
        if output.get("output_type") == "error":
            parts.append(output.get("evalue", ""))
            parts.append("\n".join(output.get("traceback", [])))
        return "\n".join(part for part in parts if part)

    @classmethod
    def is_redacted(cls, cell: NotebookDict) -> bool:
        """Vrai si les sorties de la cellule se réduisent déjà à la note de retrait."""
        outputs = cell.get("outputs", [])
        return len(outputs) == 1 and cls.output_text(outputs[0]) == REDACTION_NOTE

    @classmethod
    def shows_individual_data(cls, cell: NotebookDict) -> bool:
        """Vrai si la cellule affiche, ou est déclarée afficher, des données individuelles."""
        if cell.get("cell_type") != "code" or not cell.get("outputs") or cls.is_redacted(cell):
            return False
        if PRIVATE_TAG in cell.get("metadata", {}).get("tags", []):
            return True
        text = "\n".join(cls.output_text(output) for output in cell["outputs"])
        patterns = (ROW_WITH_CLIENT_ID, NAMED_CLIENT, KEYED_CLIENT_ID, SERIES_OF_CLIENT_IDS)
        return any(pattern.search(text) for pattern in patterns) or cls._client_id_in_block(text)

    @staticmethod
    def _client_id_in_block(text: str) -> bool:
        """Vrai si un bloc de tableau texte montre un identifiant client.

        Un bloc va jusqu'à la première ligne vide. Deux formes, lues en un seul passage :
        - colonne SK_ID_CURR d'un DataFrame, quelle que soit sa position. pandas aligne à
          droite l'en-tête et les valeurs d'une colonne : l'identifiant d'une ligne finit à la
          même position que l'en-tête. Seule cette position compte, pour ne pas prendre la
          valeur d'une autre colonne (DAYS_EMPLOYED = 365243) pour un identifiant ;
        - Series de la colonne SK_ID_CURR (df["SK_ID_CURR"].head()) : des lignes « étiquette
          identifiant », puis le pied « Name: SK_ID_CURR, ».
        Chaque ligne est lue une fois, et ses identifiants comparés aux fins d'en-tête par un
        ensemble : le coût reste linéaire, quel que soit le nombre d'en-têtes.
        """
        header_ends: set[int] = set()
        indexed_id_seen = False
        for line in text.splitlines():
            if not line.strip():
                header_ends.clear()
                indexed_id_seen = False
                continue
            if header_ends and any(found.end() in header_ends for found in TABLE_CLIENT_ID.finditer(line)):
                return True
            if indexed_id_seen and CLIENT_ID_SERIES_FOOTER.match(line):
                return True
            indexed_id_seen = indexed_id_seen or INDEXED_CLIENT_ID.match(line) is not None
            header_ends.update(header.end() for header in COLUMN_HEADER.finditer(line))
        return False

    @classmethod
    def cells_with_local_paths(cls, notebook: NotebookDict) -> list[int]:
        """Positions des cellules dont une sortie contient un chemin du dossier personnel."""
        return [
            i
            for i, cell in enumerate(notebook["cells"])
            if cell.get("cell_type") == "code"
            and any(USER_HOME.search(cls.output_text(output)) for output in cell.get("outputs", []))
        ]

    @classmethod
    def _strip_json(cls, value: Any) -> Any:
        """Copie d'une valeur JSON dont chaque chaîne (clés comprises) est nettoyée du dossier personnel."""
        if isinstance(value, str):
            return USER_HOME.sub("~", value)
        if isinstance(value, dict):
            return {cls._strip_json(key): cls._strip_json(item) for key, item in value.items()}
        if isinstance(value, list):
            return [cls._strip_json(item) for item in value]
        return value

    @classmethod
    def _strip_local_paths(cls, cell: NotebookDict) -> None:
        """Remplace, dans toutes les sorties de la cellule, le dossier personnel par « ~ ».

        Appelée sur la copie produite par ``redact`` : la cellule d'origine n'est pas modifiée.
        """
        for output in cell.get("outputs", []):
            if "text" in output:
                output["text"] = USER_HOME.sub("~", "".join(output["text"]))
            data = output.get("data", {})
            for kind in TEXT_KINDS:
                if kind in data:
                    data[kind] = USER_HOME.sub("~", "".join(data[kind]))
            if JSON_KIND in data:
                data[JSON_KIND] = cls._strip_json(data[JSON_KIND])
            if "evalue" in output:
                output["evalue"] = USER_HOME.sub("~", output["evalue"])
            if "traceback" in output:
                output["traceback"] = [USER_HOME.sub("~", line) for line in output["traceback"]]

    @classmethod
    def individual_cells(cls, notebook: NotebookDict) -> list[int]:
        """Positions des cellules dont les sorties sont à retirer."""
        return [i for i, cell in enumerate(notebook["cells"]) if cls.shows_individual_data(cell)]

    @classmethod
    def redact(cls, notebook: NotebookDict) -> tuple[NotebookDict, list[int]]:
        """Renvoie une copie publiable du notebook et les positions des cellules modifiées.

        Les sorties à données individuelles sont remplacées par une note ; les chemins du
        dossier personnel sont remplacés par « ~ » dans toutes les sorties.
        """
        redacted = copy.deepcopy(notebook)
        positions = sorted(set(cls.individual_cells(redacted)) | set(cls.cells_with_local_paths(redacted)))
        for i in cls.individual_cells(redacted):
            redacted["cells"][i]["outputs"] = [
                nbformat.v4.new_output("stream", name="stdout", text=REDACTION_NOTE)
            ]
        for cell in redacted["cells"]:
            if cell.get("cell_type") == "code":
                cls._strip_local_paths(cell)
        return redacted, positions


class PrivacyCli:
    """Interface en ligne de commande : contrôle (--check) ou retrait (--redact), écriture atomique."""

    @staticmethod
    def _write(path: Path, notebook: NotebookDict) -> None:
        """Écrit le notebook en conservant ses fins de ligne d'origine, de façon atomique.

        Le contenu est écrit dans un fichier temporaire du même dossier (même volume), puis
        substitué à l'original par ``os.replace`` : une interruption ne laisse jamais un notebook
        tronqué. En cas d'erreur, le temporaire est supprimé et l'exception propagée.
        """
        crlf = b"\r\n" in path.read_bytes()[:4000]
        text = nbformat.writes(nbformat.from_dict(notebook))
        if not text.endswith("\n"):
            text += "\n"
        content = (text.replace("\n", "\r\n") if crlf else text).encode("utf-8")
        descriptor, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(content)
            os.replace(temporary, path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    @staticmethod
    def main(argv: list[str] | None = None) -> int:
        """Contrôle (--check) ou retrait (--redact) sur une liste de notebooks."""
        parser = argparse.ArgumentParser(prog="python scripts/notebook_privacy.py", description=__doc__)
        mode = parser.add_mutually_exclusive_group(required=True)
        mode.add_argument("--check", action="store_true", help="échoue si des données individuelles restent")
        mode.add_argument("--redact", action="store_true", help="retire ces sorties, en place")
        parser.add_argument("paths", nargs="+", type=Path)
        args = parser.parse_args(argv)

        found = False
        for path in args.paths:
            notebook = nbformat.read(path, as_version=4)
            if args.check:
                positions = sorted(
                    set(NotebookPrivacy.individual_cells(notebook))
                    | set(NotebookPrivacy.cells_with_local_paths(notebook))
                )
            else:
                redacted, positions = NotebookPrivacy.redact(notebook)
                if positions:
                    PrivacyCli._write(path, redacted)
            if positions:
                found = True
                action = "à retirer" if args.check else "retirées"
                print(f"{path} : sorties {action}, cellules {positions}")
        return 1 if args.check and found else 0


if __name__ == "__main__":
    sys.exit(PrivacyCli.main())
