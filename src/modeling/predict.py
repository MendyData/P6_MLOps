"""Modèle de scoring servi : pipeline de prédiction + seuil de décision.

Le pipeline scikit-learn (prétraitement + classifieur) donne une probabilité. Le seuil de
décision, choisi sur les prédictions out-of-fold, fait partie du modèle : il est enregistré
avec lui et appliqué à chaque prédiction, pour que le serving et le notebook prennent
exactement la même décision.

Entrée attendue : un DataFrame des variables préparées par `src.features` (une ligne par
demande, mêmes colonnes que `data/processed/train.parquet` sans TARGET).
Sortie : un DataFrame avec, pour chaque demande,
- probability : probabilité estimée de difficultés de paiement (TARGET = 1) ;
- prediction  : 1 si probability >= threshold, sinon 0 ;
- threshold   : seuil appliqué.

Requêtes refusées (ValueError explicite) : variable attendue absente, valeur manquante dans
une variable entière à l'entraînement, valeur infinie dans une variable numérique. Une valeur
infinie n'existe pas dans les données préparées (les ratios sont protégés contre la division
par zéro) : la confier aux arbres la rangerait silencieusement avec les valeurs extrêmes.
"""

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
        try:
            X = features.astype(self.feature_dtypes)
        except (IntCastingNaNError, TypeError, ValueError) as error:
            raise self._conversion_error(features) from error
        numeric = X.select_dtypes(include="number")
        infinite = [str(column) for column in numeric.columns if np.isinf(numeric[column]).any()]
        if infinite:
            raise ValueError(f"valeur infinie dans une variable numérique : {', '.join(infinite)}")
        return X

    def _conversion_error(self, features: pd.DataFrame) -> ValueError:
        """Erreur lisible qui nomme la variable dont la conversion de type a échoué."""
        for column, dtype in self.feature_dtypes.items():
            if not pd.api.types.is_integer_dtype(dtype):
                continue
            values = features[column]
            if values.isna().any():
                return ValueError(f"valeur manquante dans une variable entière : {column}")
            numeric_values = pd.to_numeric(values, errors="coerce")
            if np.isinf(numeric_values).any():
                return ValueError(f"valeur infinie dans une variable numérique : {column}")
        return ValueError("conversion impossible vers les types de l'entraînement")
