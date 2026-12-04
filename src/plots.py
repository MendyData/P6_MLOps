"""Graphiques d'explicabilité SHAP, séparés des calculs (src/explain.py).

Chaque méthode renvoie une figure matplotlib, que le notebook affiche ou enregistre dans
MLflow : aucun calcul SHAP n'est refait ici.
"""

import matplotlib.pyplot as plt
import shap
from matplotlib.figure import Figure

from src.explain import GlobalExplanation, LocalExplanation


class ShapPlots:
    """Figures SHAP globales (nuage par variable) et locales (cascade d'une demande)."""

    @staticmethod
    def beeswarm(explanation: GlobalExplanation, title: str, max_display: int = 20) -> Figure:
        """Contribution de chaque variable au score, pour toutes les demandes expliquées."""
        shap.plots.beeswarm(explanation.to_shap(), max_display=max_display, show=False)
        figure = plt.gcf()
        figure.set_size_inches(10, 8)
        figure.suptitle(title)
        return figure

    @staticmethod
    def waterfall(explanation: LocalExplanation, title: str, max_display: int = 12) -> Figure:
        """Passage du score moyen au score de la demande, variable par variable."""
        shap.plots.waterfall(explanation.to_shap(), max_display=max_display, show=False)
        figure = plt.gcf()
        figure.suptitle(title)
        return figure
