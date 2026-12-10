"""Stabilité des populations scorées : indice de stabilité de population (PSI).

Le PSI compare la répartition d'une variable (ou d'un score) entre une population de
référence et une population courante, classe par classe :

    PSI = somme((part courante - part référence) x ln(part courante / part référence))

Les classes sont définies sur la référence : déciles pour une variable numérique, modalités
sinon ; les valeurs manquantes forment une classe à part. Seuils usuels en risque de crédit :
moins de 0,1 stable, de 0,1 à 0,25 à surveiller, plus de 0,25 écart important.

Utilisations : le notebook 01 mesure le décalage de chaque variable entre application_train et
application_test ; le notebook 04 mesure celui des scores du modèle entre le holdout et
application_test. Calculé en production sur des lots datés successifs, le même indicateur
suit la dérive.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Nombre de classes d'une variable numérique : déciles de la population de référence
DEFAULT_BINS = 10
# Ajouté à la part de chaque classe : évite ln(0) pour une classe absente d'une population
SHARE_FLOOR = 1e-4
# Seuils usuels de lecture du PSI en risque de crédit
STABLE_MAX = 0.1
MONITOR_MAX = 0.25
# Classe des valeurs manquantes
MISSING_LABEL = "Manquant"


@dataclass(frozen=True)
class PopulationStability:
    """Indice de stabilité de population (PSI) entre une population de référence et une courante."""

    bins: int = DEFAULT_BINS

    def _classes(self, reference: pd.Series, current: pd.Series) -> tuple[pd.Series, pd.Series]:
        """Classe de chaque valeur, définie sur la référence (déciles si numérique)."""
        if pd.api.types.is_numeric_dtype(reference) and reference.nunique() > self.bins:
            # Bornes = déciles intérieurs (sans doublon) encadrés par -inf et +inf. Remplacer le
            # minimum par -inf, au lieu d'ajouter -inf, fusionnerait la première classe avec la
            # suivante quand une valeur est très fréquente (par exemple 0 pour 70 % des demandes).
            quantiles = np.nanquantile(reference, np.linspace(0, 1, self.bins + 1))
            edges = [-np.inf, *np.unique(quantiles[1:-1]).tolist(), np.inf]
            return pd.cut(reference, edges), pd.cut(current, edges)
        return reference, current

    @staticmethod
    def _shares(classes: pd.Series) -> pd.Series:
        """Part de chaque classe, les valeurs manquantes regroupées dans la classe « Manquant »."""
        categories = classes.astype("object").astype("category")
        if categories.isna().any():
            categories = categories.cat.add_categories(MISSING_LABEL).fillna(MISSING_LABEL)
        return categories.value_counts(normalize=True)

    def table(self, reference: pd.Series, current: pd.Series) -> pd.DataFrame:
        """Part de chaque classe dans les deux populations et contribution de la classe au PSI.

        Lève ValueError si une population est vide ou entièrement manquante : sans valeur
        observée, les déciles et les parts n'ont pas de sens (un PSI calculé sur la seule
        classe « Manquant » ne décrirait aucune dérive de la variable).
        """
        for name, population in (("référence", reference), ("courante", current)):
            if population.notna().sum() == 0:
                raise ValueError(
                    f"population {name} vide ou entièrement manquante ({len(population)} valeur(s)) : "
                    "PSI indéfini"
                )
        reference_classes, current_classes = self._classes(reference, current)
        reference_share, current_share = self._shares(reference_classes).align(
            self._shares(current_classes), fill_value=0
        )
        reference_share, current_share = reference_share + SHARE_FLOOR, current_share + SHARE_FLOOR
        contribution = (current_share - reference_share) * np.log(current_share / reference_share)
        return pd.DataFrame(
            {"part_reference": reference_share, "part_courante": current_share, "contribution": contribution}
        )

    def index(self, reference: pd.Series, current: pd.Series) -> float:
        """PSI de la population courante par rapport à la référence."""
        return float(self.table(reference, current)["contribution"].sum())

    @staticmethod
    def level(psi: float) -> str:
        """Lecture usuelle d'un PSI : stable, à surveiller ou écart important."""
        if psi <= STABLE_MAX:
            return "stable"
        if psi <= MONITOR_MAX:
            return "à surveiller"
        return "écart important"
