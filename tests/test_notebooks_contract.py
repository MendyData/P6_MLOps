"""Contrat méthodologique des notebooks : le holdout reste protégé.

Contrôle statique du code des cellules (les sorties ne sont pas lues). C'est une
heuristique : elle détecte une utilisation du jeu d'évaluation avant que le modèle et le
seuil soient figés, mais ne remplace pas la revue du protocole.
"""

import re
from pathlib import Path

import nbformat
import pytest

from src.config import PROJ_ROOT

NOTEBOOK = PROJ_ROOT / "notebooks" / "03_modelisation.ipynb"
# Noms qui désignent le jeu d'évaluation final (holdout, ou substitut en mode de contrôle)
EVALUATION_ACCESS = re.compile(r"DATA\.evaluation\b|\bholdout\b|\by_holdout\b")


def _code_cells(path: Path) -> list[str]:
    """Code de chaque cellule, commentaires retirés (ils peuvent citer le holdout sans l'utiliser)."""
    cells = nbformat.read(path, as_version=4).cells
    return [
        "\n".join(line.split("#", 1)[0] for line in cell.source.splitlines())
        for cell in cells
        if cell.cell_type == "code"
    ]


def _first_cell(cells: list[str], pattern: str) -> int:
    """Position de la première cellule qui contient le motif."""
    for position, code in enumerate(cells):
        if re.search(pattern, code, flags=re.MULTILINE):
            return position
    pytest.fail(f"Motif introuvable dans le notebook : {pattern}")


@pytest.mark.skipif(not NOTEBOOK.exists(), reason="notebook 03 absent")
def test_holdout_utilise_seulement_apres_le_choix_du_modele_et_du_seuil() -> None:
    """Le jeu d'évaluation n'apparaît qu'après la fixation des hyperparamètres et du seuil."""
    cells = _code_cells(NOTEBOOK)
    params_fixed = _first_cell(cells, r"^\s*BEST_PARAMS\s*=")
    threshold_fixed = _first_cell(cells, r"^\s*THRESHOLD\s*[,:=]")
    first_access = next(i for i, code in enumerate(cells) if EVALUATION_ACCESS.search(code))
    assert first_access > max(params_fixed, threshold_fixed), (
        f"Jeu d'évaluation utilisé cellule {first_access}, avant la fixation des "
        f"hyperparamètres ({params_fixed}) ou du seuil ({threshold_fixed})"
    )


@pytest.mark.skipif(not NOTEBOOK.exists(), reason="notebook 03 absent")
def test_seuil_choisi_sur_les_predictions_out_of_fold() -> None:
    """Le seuil final vient de best_threshold appliqué aux prédictions OOF, jamais au holdout."""
    cells = _code_cells(NOTEBOOK)
    threshold_cell = cells[_first_cell(cells, r"^\s*THRESHOLD\s*[,:=]")]
    oof_choice = r"THRESHOLD\s*,.*=\s*best_threshold\(\s*y\s*,\s*\w+\.oof"
    assert re.search(oof_choice, threshold_cell), threshold_cell
