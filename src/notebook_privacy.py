"""Retrait des sorties de notebooks qui affichent des données de clients individuels.

Le jeu Home Credit (Kaggle) ne doit pas être redistribué : les notebooks publiés sur GitHub
gardent leurs sorties agrégées (taux, distributions, graphiques, métriques), qui assurent la
traçabilité, mais pas les lignes de clients individuels.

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

import nbformat

PRIVATE_TAG = "donnees-individuelles"
REDACTION_NOTE = (
    "[Sortie retirée de la version publiée : elle affiche des données de clients individuels "
    "du jeu Kaggle Home Credit, dont la redistribution est interdite. Exécuter le notebook "
    "localement pour la voir.]\n"
)
# Plage des identifiants SK_ID_CURR du jeu (100002 à 456255)
CLIENT_ID = r"(?:1\d{5}|[23]\d{5}|4[0-5]\d{4})"
ROW_WITH_CLIENT_ID = re.compile(r"SK_ID_CURR[^\n]*\n(?:[^\n]*\n)?\s*(?:\d+\s+)?" + CLIENT_ID + r"\b")
NAMED_CLIENT = re.compile(r"[Cc]lient\s+" + CLIENT_ID + r"\b")


class NotebookPrivacy:
    """Détection et retrait des sorties à données individuelles d'un notebook."""

    @staticmethod
    def output_text(output: dict) -> str:
        """Texte d'une sortie : flux, texte brut ou tableau HTML."""
        if "text" in output:
            return "".join(output["text"])
        data = output.get("data", {})
        return "".join("".join(data.get(kind, "")) for kind in ("text/plain", "text/html"))

    @classmethod
    def is_redacted(cls, cell: dict) -> bool:
        """Vrai si les sorties de la cellule se réduisent déjà à la note de retrait."""
        outputs = cell.get("outputs", [])
        return len(outputs) == 1 and cls.output_text(outputs[0]) == REDACTION_NOTE

    @classmethod
    def shows_individual_data(cls, cell: dict) -> bool:
        """Vrai si la cellule affiche, ou est déclarée afficher, des données individuelles."""
        if cell.get("cell_type") != "code" or not cell.get("outputs") or cls.is_redacted(cell):
            return False
        if PRIVATE_TAG in cell.get("metadata", {}).get("tags", []):
            return True
        text = "\n".join(cls.output_text(output) for output in cell["outputs"])
        return bool(ROW_WITH_CLIENT_ID.search(text) or NAMED_CLIENT.search(text))

    @classmethod
    def individual_cells(cls, notebook: dict) -> list[int]:
        """Positions des cellules dont les sorties sont à retirer."""
        return [i for i, cell in enumerate(notebook["cells"]) if cls.shows_individual_data(cell)]

    @classmethod
    def redact(cls, notebook: dict) -> tuple[dict, list[int]]:
        """Renvoie une copie du notebook sans ces sorties, et les positions retirées."""
        redacted = copy.deepcopy(notebook)
        positions = cls.individual_cells(redacted)
        for i in positions:
            redacted["cells"][i]["outputs"] = [
                nbformat.v4.new_output("stream", name="stdout", text=REDACTION_NOTE)
            ]
        return redacted, positions


def _write(path: Path, notebook: dict) -> None:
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
            positions = NotebookPrivacy.individual_cells(notebook)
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
