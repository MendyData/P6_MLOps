"""Graphiques d'explicabilité SHAP, séparés des calculs (src/explain.py).

Chaque méthode crée sa propre figure matplotlib avant de dessiner (aucune réutilisation de la
figure courante de pyplot) et la renvoie : le notebook l'affiche ou l'enregistre dans MLflow.
L'appelant est responsable de la fermer (plt.close(fig)) une fois utilisée, sinon pyplot la
garde en mémoire. Aucun calcul SHAP n'est refait ici.
"""

import matplotlib.pyplot as plt
import shap
from matplotlib.figure import Figure

from src.explain import GlobalExplanation, LocalExplanation

# Tailles des figures (pouces) : nuage global et cascade locale
BEESWARM_SIZE = (10.0, 8.0)
WATERFALL_SIZE = (10.0, 6.0)


class ShapPlots:
    """Figures SHAP globales (nuage par variable) et locales (cascade d'une demande)."""

    @staticmethod
    def beeswarm(explanation: GlobalExplanation, title: str, max_display: int = 20) -> Figure:
        """Contribution de chaque variable au score, pour toutes les demandes expliquées.

        Renvoie une nouvelle figure, que l'appelant ferme avec plt.close(fig).
        """
        figure = plt.figure(figsize=BEESWARM_SIZE)
        shap.plots.beeswarm(explanation.to_shap(), max_display=max_display, show=False)
        figure.set_size_inches(*BEESWARM_SIZE)  # SHAP redimensionne la figure courante
        figure.suptitle(title)
        return figure

    @staticmethod
    def waterfall(explanation: LocalExplanation, title: str, max_display: int = 12) -> Figure:
        """Passage du score moyen au score de la demande, variable par variable.

        Renvoie une nouvelle figure, que l'appelant ferme avec plt.close(fig).
        """
        figure = plt.figure(figsize=WATERFALL_SIZE)
        shap.plots.waterfall(explanation.to_shap(), max_display=max_display, show=False)
        figure.suptitle(title)
        return figure
