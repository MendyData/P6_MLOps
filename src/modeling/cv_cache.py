"""Cache disque des validations croisées du notebook 03.

Une validation croisée complète coûte de quelques minutes à près de deux heures (recherche
d'hyperparamètres). Son résultat ne dépend que de ce qui entre dans la clé ci-dessous : il
peut donc être relu à l'identique lors d'une nouvelle exécution du notebook.

Clé du cache (empreinte SHA-256 de l'ensemble) :
- le pipeline non ajusté, avec tous ses hyperparamètres ;
- les données X et y, et les plis ;
- les options de la validation (rééchantillonnage, échantillon de l'AUC d'entraînement) ;
- le code source de src/modeling/train.py ;
- les versions de scikit-learn, LightGBM, numpy et pandas.

Toute modification de l'un de ces éléments produit une nouvelle clé : un résultat périmé ne
peut pas être relu. Effacer le dossier du cache force un recalcul complet.
"""

import hashlib
import inspect
import os
from dataclasses import replace
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from src.config import CV_CACHE_DIR
from src.modeling import train
from src.modeling.train import CVResult, cross_validate_oof

DEFAULT_TRAIN_AUC_SAMPLE = 50_000  # même valeur par défaut que cross_validate_oof


class CrossValidationCache:
    """Validation croisée out-of-fold avec relecture des résultats déjà calculés."""

    def __init__(self, directory: Path = CV_CACHE_DIR) -> None:
        """Mémorise le dossier du cache ; il est créé au premier enregistrement."""
        self._directory = directory

    def cross_validate(
        self,
        pipeline: Pipeline,
        X: pd.DataFrame,
        y: pd.Series,
        folds: list[tuple[np.ndarray, np.ndarray]],
        resample: bool = False,
        train_auc_sample: int = DEFAULT_TRAIN_AUC_SAMPLE,
    ) -> CVResult:
        """Relit le résultat s'il existe pour cette clé, sinon le calcule puis l'enregistre."""
        path = self._directory / f"{self.key(pipeline, X, y, folds, resample, train_auc_sample)}.joblib"
        cached = self._read(path)
        if cached is not None:
            return replace(cached, from_cache=True)
        result = cross_validate_oof(pipeline, X, y, folds, resample=resample, train_auc_sample=train_auc_sample)
        self._write(path, result)
        return result

    @staticmethod
    def key(
        pipeline: Pipeline,
        X: pd.DataFrame,
        y: pd.Series,
        folds: list[tuple[np.ndarray, np.ndarray]],
        resample: bool,
        train_auc_sample: int,
    ) -> str:
        """Empreinte de tout ce qui détermine le résultat de la validation croisée."""
        parts = [
            joblib.hash(clone(pipeline)),
            joblib.hash(X),
            joblib.hash(y),
            joblib.hash(folds),
            repr((resample, train_auc_sample)),
            hashlib.sha256(inspect.getsource(train).encode("utf-8")).hexdigest(),
            repr((sklearn.__version__, lightgbm.__version__, np.__version__, pd.__version__)),
        ]
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:32]

    @staticmethod
    def _read(path: Path) -> CVResult | None:
        """Résultat enregistré, ou None s'il est absent ou illisible (arrêt pendant l'écriture)."""
        if not path.exists():
            return None
        try:
            result = joblib.load(path)
        except Exception:  # noqa: BLE001  fichier tronqué ou corrompu : il sera recalculé
            return None
        return result if isinstance(result, CVResult) else None

    def _write(self, path: Path, result: CVResult) -> None:
        """Enregistre le résultat ; l'écriture passe par un fichier temporaire puis un renommage."""
        self._directory.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        joblib.dump(result, temporary)
        os.replace(temporary, path)
