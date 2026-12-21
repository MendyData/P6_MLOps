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
dans une variable entière à l'entraînement, valeur manquante, ou valeur non entière ou hors de
l'étendue de son type ; valeur infinie dans une variable numérique ; conversion impossible vers
le type d'entraînement (texte non numérique ; date, durée ou nombre complexe pour une variable
entière). Une valeur infinie n'existe pas dans les données préparées (les ratios sont protégés
contre la division par zéro) : la confier aux arbres la rangerait silencieusement avec les
valeurs extrêmes. Une valeur non entière ou hors étendue serait tronquée ou bouclée sans erreur
par la conversion entière (1,5 -> 1, 300 -> 44 en int8).

Chargé par MLflow, le modèle ne reçoit une requête qu'après sa signature : un DataFrame y est
contrôlé plus strictement (2.0 y est refusé pour une variable int64), et une requête JSON du
serveur de scoring y est convertie aux types de la signature, si bien qu'une valeur non entière
d'une variable int64 arrive déjà tronquée (1,5 devient 1) et n'est plus détectable ici.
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
        converted = {}
        for column, dtype in self.feature_dtypes.items():
            values = features[column]
            integer = pd.api.types.is_integer_dtype(dtype)
            if integer and values.isna().any():
                raise ValueError(f"valeur manquante dans une variable entière : {column}")
            try:
                # Une date, une durée (en nanosecondes) ou un complexe (partie réelle) deviendrait
                # un entier sans erreur : ce n'est pas une valeur entière
                if integer and values.dtype.kind in "mMc":
                    raise TypeError(f"type {values.dtype} non convertible en entier")
                converted[column] = values.astype(pd.api.types.pandas_dtype(dtype))
            except (IntCastingNaNError, OverflowError, TypeError, ValueError) as error:
                raise ValueError(f"conversion impossible vers le type {dtype} : {column}") from error
            # La conversion entière tronque (1,5 -> 1) et boucle hors de l'étendue du type
            # (300 -> 44 en int8) sans erreur : la valeur convertie doit égaler la valeur reçue
            if integer and not converted[column].eq(pd.to_numeric(values, errors="coerce")).all():
                raise ValueError(f"valeur non entière ou hors de l'étendue du type {dtype} : {column}")
        X = pd.DataFrame(converted, index=features.index)
        numeric = X.select_dtypes(include="number")
        infinite = [str(column) for column in numeric.columns if np.isinf(numeric[column]).any()]
        if infinite:
            raise ValueError(f"valeur infinie dans une variable numérique : {', '.join(infinite)}")
        return X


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
