"""Retrait des sorties de notebooks qui affichent des données de clients individuels.

Le jeu Home Credit (Kaggle) ne doit pas être redistribué : les notebooks publiés sur GitHub
gardent leurs sorties agrégées (taux, distributions, graphiques, métriques), qui assurent la
traçabilité, mais pas les lignes de clients individuels.

Les chemins du poste (C:\\Users\\<compte>\\...) présents dans les avertissements sont aussi
remplacés par « ~ » : ils révèleraient le compte Windows et l'arborescence locale.

Une cellule est concernée si :
- elle porte le tag ``donnees-individuelles`` (explication d'un client, valeurs extrêmes) ;
- ou sa sortie montre un identifiant client (SK_ID_CURR) sur une ligne de tableau, ou
  « Client <identifiant> » : filet de sécurité pour une cellule non taguée.

Usage, depuis la racine du projet :

    python -m src.notebook_privacy --check notebooks/*.ipynb    # échoue s'il reste des données
    python -m src.notebook_privacy --redact notebooks/*.ipynb   # retire ces sorties, en place
"""

import argparse
import copy
import re
import sys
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
# Fin d'identifiant : ni chiffre, ni décimale, ni séparateur de milliers (évite 135000.0, 307 511)
ID_END = r"(?![\d.,])"
ROW_WITH_CLIENT_ID = re.compile(r"SK_ID_CURR[^\n]*\n(?:[^\n]*\n)?\s*(?:\d+\s+)?" + CLIENT_ID + ID_END)
NAMED_CLIENT = re.compile(r"[Cc]lient\s+" + CLIENT_ID + ID_END)
# Dossier personnel Windows, séparateurs \\ ou /
# Notebook ou cellule au format JSON de nbformat
NotebookDict = dict[str, Any]

USER_HOME = re.compile(r"[A-Za-z]:[\\/]Users[\\/][^\\/\n\"']+")


class NotebookPrivacy:
    """Détection et retrait des sorties à données individuelles d'un notebook."""

    @staticmethod
    def output_text(output: NotebookDict) -> str:
        """Texte d'une sortie : flux, texte brut ou tableau HTML."""
        if "text" in output:
            return "".join(output["text"])
        data = output.get("data", {})
        return "".join("".join(data.get(kind, "")) for kind in ("text/plain", "text/html"))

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
        return bool(ROW_WITH_CLIENT_ID.search(text) or NAMED_CLIENT.search(text))

    @classmethod
    def cells_with_local_paths(cls, notebook: NotebookDict) -> list[int]:
        """Positions des cellules dont une sortie contient un chemin du dossier personnel."""
        return [
            i
            for i, cell in enumerate(notebook["cells"])
            if cell.get("cell_type") == "code"
            and any(USER_HOME.search(cls.output_text(output)) for output in cell.get("outputs", []))
        ]

    @staticmethod
    def _strip_local_paths(cell: NotebookDict) -> None:
        """Remplace, dans les sorties texte de la cellule, le dossier personnel par « ~ »."""
        for output in cell.get("outputs", []):
            if "text" in output:
                output["text"] = USER_HOME.sub("~", "".join(output["text"]))
            for kind in ("text/plain", "text/html"):
                if kind in output.get("data", {}):
                    output["data"][kind] = USER_HOME.sub("~", "".join(output["data"][kind]))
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


def _write(path: Path, notebook: NotebookDict) -> None:
    """Écrit le notebook en conservant ses fins de ligne d'origine."""
    crlf = b"\r\n" in path.read_bytes()[:4000]
    text = nbformat.writes(nbformat.from_dict(notebook))
    if not text.endswith("\n"):
        text += "\n"
    path.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    """Contrôle (--check) ou retrait (--redact) sur une liste de notebooks."""
    parser = argparse.ArgumentParser(prog="python -m src.notebook_privacy", description=__doc__)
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
                _write(path, redacted)
        if positions:
            found = True
            action = "à retirer" if args.check else "retirées"
            print(f"{path} : sorties {action}, cellules {positions}")
    return 1 if args.check and found else 0


if __name__ == "__main__":
    sys.exit(main())
