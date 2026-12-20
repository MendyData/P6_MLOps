"""Modèle de scoring servi : pipeline de prédiction + seuil de décision.

Le pipeline scikit-learn (prétraitement + classifieur) donne une probabilité. Le seuil de
décision, choisi sur les prédictions out-of-fold, fait partie du modèle : il est enregistré
avec lui et appliqué à chaque prédiction, pour que le serving et le notebook prennent
exactement la même décision.

Entrée attendue : un DataFrame des variables préparées par `src.features` (une ligne par
demande) qui contient au moins les variables retenues à l'entraînement (`feature_names`) ;
les colonnes supplémentaires sont ignorées.
Sortie : un DataFrame avec, pour chaque demande,
- probability : probabilité estimée de difficultés de paiement (TARGET = 1) ;
- prediction  : 1 si probability >= threshold, sinon 0 ;
- threshold   : seuil appliqué.

Requêtes refusées (ValueError explicite qui nomme la variable) : variable attendue absente ;
dans une variable entière à l'entraînement, valeur manquante, non numérique, non entière ou
hors de l'étendue de son type ; valeur infinie dans une variable numérique ; valeur
inconvertible vers le type d'entraînement. Une valeur infinie n'existe pas dans les données
préparées (les ratios sont protégés contre la division par zéro) : la confier aux arbres la
rangerait silencieusement avec les valeurs extrêmes. Une valeur non entière ou hors étendue
serait tronquée ou bouclée sans erreur par la conversion entière (1,5 -> 1, 300 -> 44 en int8).
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from mlflow.pyfunc.model import PythonModel, PythonModelContext
from pandas.errors import IntCastingNaNError
from sklearn.pipeline import Pipeline


class CreditScoringModel(PythonModel):
    """Enveloppe MLflow : pipeline entraîné + seuil + variables attendues et leurs types."""

    def __init__(self, pipeline: Pipeline, threshold: float, feature_dtypes: pd.Series) -> None:
        """Associe le pipeline entraîné, le seuil retenu et le schéma des variables.

        Args:
            pipeline: pipeline scikit-learn ajusté (prétraitement + classifieur).
            threshold: seuil de décision choisi sur les prédictions out-of-fold.
            feature_dtypes: types des variables d'entraînement (`X_train.dtypes`), dans l'ordre.
        """
        self.pipeline = pipeline
        self.threshold = float(threshold)
        # Types des variables à l'entraînement, dans l'ordre (ex. float64, int64, str)
        self.feature_dtypes = {str(name): str(dtype) for name, dtype in feature_dtypes.items()}
        self.feature_names = list(self.feature_dtypes)

    def predict(
        self,
        context: PythonModelContext | None,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Probabilité, classe au seuil et seuil appliqué, pour chaque demande reçue."""
        # Colonnes remises dans l'ordre de l'entraînement ; une colonne absente lève une erreur
        missing = set(self.feature_names) - {str(column) for column in model_input.columns}
        if missing:
            raise ValueError(f"Variables manquantes dans la requête : {sorted(missing)}")
        X = self._to_training_dtypes(model_input[self.feature_names])

        probability = self.pipeline.predict_proba(X)[:, 1]
        return pd.DataFrame(
            {
                "probability": probability,
                "prediction": (probability >= self.threshold).astype(np.int64),
                "threshold": self.threshold,
            },
            index=model_input.index,
        )

    def _to_training_dtypes(self, features: pd.DataFrame) -> pd.DataFrame:
        """Remet les variables aux types de l'entraînement et refuse les valeurs inexploitables.

        Une valeur qualitative absente peut arriver en None (colonne object, appel direct du
        modèle), que l'imputation ne reconnaît pas comme manquante. Convertie en type str,
        elle devient NaN comme à l'entraînement. Ce comportement est propre à pandas >= 3
        (le projet épingle pandas>=3.1.2) : pandas 2 produisait la chaîne "None", traitée
        comme une modalité inconnue, ce qui fausserait le score sans erreur.
        Par le serveur de scoring MLflow, la signature type déjà la colonne en chaîne avec NaN.
        """
        for column, dtype in self.feature_dtypes.items():
            if pd.api.types.is_integer_dtype(dtype):
                self._check_integer_values(column, features[column], np.dtype(dtype))
        try:
            X = features.astype(self.feature_dtypes)
        except (IntCastingNaNError, OverflowError, TypeError, ValueError) as error:
            raise self._conversion_error(features) from error
        numeric = X.select_dtypes(include="number")
        infinite = [str(column) for column in numeric.columns if np.isinf(numeric[column]).any()]
        if infinite:
            raise ValueError(f"valeur infinie dans une variable numérique : {', '.join(infinite)}")
        return X

    @staticmethod
    def _check_integer_values(column: str, values: pd.Series, dtype: np.dtype) -> None:
        """Refuse, avant la conversion, une valeur qu'un type entier ne représente pas exactement.

        La conversion entière ne signale ni la troncature (1,5 -> 1) ni le bouclage hors de
        l'étendue du type (300 -> 44 en int8), et lève une OverflowError anonyme pour l'infini
        dans une colonne object : chaque cas est refusé ici en nommant la variable.
        """
        if values.isna().any():
            raise ValueError(f"valeur manquante dans une variable entière : {column}")
        # Une date ou une durée deviendrait un nombre de nanosecondes, un complexe n'est pas
        # ordonné : aucun n'est une valeur entière
        temporal = pd.api.types.is_datetime64_any_dtype(values) or pd.api.types.is_timedelta64_dtype(values)
        numbers = pd.to_numeric(values, errors="coerce")
        if temporal or numbers.isna().any() or pd.api.types.is_complex_dtype(numbers):
            raise ValueError(f"valeur non numérique dans une variable entière : {column}")
        if pd.api.types.is_float_dtype(numbers):
            if np.isinf(numbers).any():
                raise ValueError(f"valeur infinie dans une variable numérique : {column}")
            if (numbers != np.floor(numbers)).any():
                raise ValueError(f"valeur non entière dans une variable entière : {column}")
        if CreditScoringModel._outside_integer_range(values, numbers, np.iinfo(dtype)).any():
            raise ValueError(f"valeur hors de l'étendue du type {dtype} : {column}")

    @staticmethod
    def _outside_integer_range(values: pd.Series, numbers: pd.Series, limits: np.iinfo) -> pd.Series:
        """Indique, valeur par valeur, celles qui sortent de l'étendue exacte du type entier.

        En float64, la borne haute 2^63 - 1 s'arrondit à 2^63 : comparer avec `limits.max`
        laisserait passer 2^63, que la conversion boucle ensuite en -2^63. La comparaison se
        fait donc avec la borne haute exclue `max + 1`, puissance de deux exacte en float64.
        """
        if not pd.api.types.is_float_dtype(numbers):
            # Colonne entière : numpy compare exactement avec des bornes hors du type de la colonne
            return (numbers < limits.min) | (numbers > limits.max)
        outside = (numbers < float(limits.min)) | (numbers >= float(limits.max + 1))
        if values.dtype == object:
            # to_numeric passe en float64 les entiers Python hors de int64 et uint64 ; l'arrondi
            # peut ramener une valeur hors étendue sur une borne (-2^63 - 1 -> -2^63). Ces entiers
            # sont comparés exactement, un par un (seulement dans ce cas, plus coûteux)
            exact = values.map(lambda value: isinstance(value, int) and not limits.min <= value <= limits.max)
            outside = outside | exact.astype(bool)
        return outside

    def _conversion_error(self, features: pd.DataFrame) -> ValueError:
        """Erreur lisible qui nomme la première variable dont la conversion de type échoue."""
        for column, dtype in self.feature_dtypes.items():
            try:
                # Même conversion que l'appel groupé, limitée à une colonne
                features[[column]].astype({column: dtype})
            except (IntCastingNaNError, OverflowError, TypeError, ValueError):
                return ValueError(f"conversion impossible vers le type {dtype} : {column}")
        return ValueError("conversion impossible vers les types de l'entraînement")


# eq=False : l'égalité générée comparerait des DataFrame, ce qui lève « truth value ambiguous »
@dataclass(frozen=True, eq=False)
class SyntheticRequest:
    """Demande fictive représentative du train, sans aucune donnée de client réel.

    Valeur typique de chaque variable : médiane (hors valeurs manquantes) pour une variable
    numérique, arrondie à l'entier le plus proche pour une variable entière (moitié vers
    l'entier pair, numpy.rint) ; modalité la plus fréquente pour une variable qualitative (en
    cas d'égalité, la première dans l'ordre alphabétique, pour un résultat reproductible).
    Les types sont ceux de l'entraînement et l'index (0) ne reprend aucun identifiant de demande.

    Elle sert d'exemple d'entrée enregistré avec le modèle (``input_example``) et de requête de
    démonstration du serving : publier une demande réelle exposerait les données d'un client.
    Une combinaison de valeurs médianes n'est pas un client réaliste : l'exemple montre le
    format attendu, pas un cas métier.
    """

    frame: pd.DataFrame  # une ligne, colonnes et types des variables d'entraînement

    @classmethod
    def from_training(cls, features: pd.DataFrame) -> "SyntheticRequest":
        """Construit la demande à partir des variables d'entraînement (``X_train``)."""
        if features.shape[1] == 0:
            raise ValueError("variables d'entraînement vides : aucune variable pour construire l'exemple")
        if len(features) == 0:
            raise ValueError("variables d'entraînement vides : aucune demande pour construire l'exemple")
        empty = [str(column) for column in features.columns if features[column].isna().all()]
        if empty:
            raise ValueError(
                f"variable sans aucune valeur observée, pas de valeur typique : {', '.join(empty)}"
            )
        values = {column: [cls._typical_value(features[column])] for column in features.columns}
        return cls(frame=pd.DataFrame(values, columns=features.columns).astype(features.dtypes.to_dict()))

    @staticmethod
    def _typical_value(values: pd.Series) -> object:
        """Médiane (arrondie si la variable est entière) ou modalité la plus fréquente."""
        if pd.api.types.is_bool_dtype(values) or not pd.api.types.is_numeric_dtype(values):
            # mode() ignore les valeurs manquantes et renvoie les modalités triées
            return values.mode().iloc[0]
        median = float(values.median())
        return np.rint(median) if pd.api.types.is_integer_dtype(values) else median
