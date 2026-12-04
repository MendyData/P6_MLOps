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
"""

from typing import Any

import numpy as np
import pandas as pd
from mlflow.pyfunc.model import PythonModel, PythonModelContext
from sklearn.pipeline import Pipeline


class CreditScoringModel(PythonModel):
    """Enveloppe MLflow : pipeline entraîné + seuil + variables attendues et leurs types."""

    def __init__(self, pipeline: Pipeline, threshold: float, feature_dtypes: pd.Series) -> None:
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
        # Remise aux types de l'entraînement. Indispensable au serving : une valeur qualitative
        # absente arrive du JSON en None (colonne object), que l'imputation ne reconnaît pas
        # comme manquante ; convertie en type str, elle devient NaN comme à l'entraînement.
        X = model_input[self.feature_names].astype(self.feature_dtypes)

        probability = self.pipeline.predict_proba(X)[:, 1]
        return pd.DataFrame(
            {
                "probability": probability,
                "prediction": (probability >= self.threshold).astype(np.int64),
                "threshold": self.threshold,
            },
            index=model_input.index,
        )
