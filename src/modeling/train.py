"""Entraînement et évaluation : coût métier, seuil de décision, validation croisée.

Toutes les comparaisons de modèles du notebook 03 passent par ce module, pour garantir
les mêmes plis, les mêmes métriques et la même règle de décision.

Règle de décision : prédire 1 (refus) si P(TARGET = 1) >= seuil.
"""

import re
import time
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import COST_FN, COST_FP, RANDOM_STATE

# Seuils étudiés : pas de 0,005 entre 0 et 1
THRESHOLDS = np.round(np.arange(0.005, 1.0, 0.005), 3)


# ---------------------------------------------------------------------------
# Coût métier et seuil
# ---------------------------------------------------------------------------
def business_cost(y_true, y_pred, cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> dict:
    """Coût métier à partir de la matrice de confusion.

    Coût total = cost_fn x FN + cost_fp x FP ; coût moyen = coût total / nombre d'observations.
    FN : client en difficulté (TARGET = 1) prédit 0 ; FP : bon client (TARGET = 0) prédit 1.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = cost_fn * fn + cost_fp * fp
    return {
        "cost_total": float(total),
        "cost_mean": float(total / len(y_true)),
        "fn": int(fn),
        "fp": int(fp),
        "tn": int(tn),
        "tp": int(tp),
    }


def cost_curve(
    y_true, proba, thresholds=THRESHOLDS, cost_fn: float = COST_FN, cost_fp: float = COST_FP
) -> pd.DataFrame:
    """Coût métier pour chaque seuil (FN et FP comptés directement, sans boucle sur sklearn)."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    pos, neg = proba[y_true == 1], proba[y_true == 0]
    # Pour un seuil t : FN = positifs avec p < t ; FP = négatifs avec p >= t
    fn = np.searchsorted(np.sort(pos), thresholds, side="left")
    fp = len(neg) - np.searchsorted(np.sort(neg), thresholds, side="left")
    total = cost_fn * fn + cost_fp * fp
    return pd.DataFrame(
        {"threshold": thresholds, "fn": fn, "fp": fp, "cost_total": total, "cost_mean": total / len(y_true)}
    )


def best_threshold(y_true, proba, cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> tuple[float, float]:
    """Seuil qui minimise le coût métier, et le coût moyen correspondant."""
    curve = cost_curve(y_true, proba, cost_fn=cost_fn, cost_fp=cost_fp)
    best = curve.loc[curve["cost_total"].idxmin()]
    return float(best["threshold"]), float(best["cost_mean"])


def trivial_policy_cost(y_true, cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> float:
    """Coût moyen de la meilleure politique sans modèle : tout accepter ou tout refuser.

    Tout accepter coûte cost_fn par demande en défaut ; tout refuser, cost_fp par bonne
    demande. Un modèle utile doit faire mieux que le moins coûteux des deux.
    """
    default_rate = float(np.mean(y_true))
    return min(cost_fn * default_rate, cost_fp * (1 - default_rate))


def evaluate(y_true, proba, threshold: float, cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> dict:
    """Toutes les métriques du projet pour des probabilités et un seuil donnés.

    - classement : roc_auc, pr_auc (average precision) ;
    - qualité des probabilités : brier, log_loss ;
    - décision au seuil : accuracy, precision, recall, f1, matrice de confusion ;
    - coût métier total et moyen.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    y_pred = (proba >= threshold).astype(int)
    metrics = {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "log_loss": log_loss(y_true, np.clip(proba, 1e-15, 1 - 1e-15)),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "threshold": threshold,
    }
    metrics.update(business_cost(y_true, y_pred, cost_fn, cost_fp))
    return metrics


# ---------------------------------------------------------------------------
# Prétraitement
# ---------------------------------------------------------------------------
def _one_hot_name(feature: str, category) -> str:
    """Nom de colonne one-hot sans caractère spécial (refusés par LightGBM).

    Exemple : NAME_TYPE_SUITE = "Spouse, partner" -> NAME_TYPE_SUITE_Spouse_partner
    """
    return f"{feature}_" + re.sub(r"[^0-9A-Za-z]+", "_", str(category)).strip("_")


def make_preprocessor(scale: bool, min_frequency: int = 100) -> ColumnTransformer:
    """Prétraitement appris sur les données d'entraînement uniquement (dans le pipeline).

    - variables numériques : imputation par la médiane avec indicateurs de valeur manquante,
      puis standardisation, si `scale` (modèles linéaires) ; laissées telles quelles sinon
      (les modèles à arbres utilisés gèrent les NaN nativement) ;
    - variables qualitatives : valeur manquante = modalité « Manquant », encodage one-hot,
      modalités de moins de `min_frequency` demandes regroupées (fiche 6.2 du notebook 01),
      modalité inconnue en production rattachée au groupe des modalités rares.
    """
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="Manquant"),
        OneHotEncoder(
            min_frequency=min_frequency,
            handle_unknown="infrequent_if_exist",
            sparse_output=False,
            feature_name_combiner=_one_hot_name,
        ),
    )
    if scale:
        numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    else:
        numeric = "passthrough"
    preprocessor = ColumnTransformer(
        [
            ("num", numeric, make_column_selector(dtype_include="number")),
            ("cat", categorical, make_column_selector(dtype_exclude="number")),
        ],
        verbose_feature_names_out=False,
    )
    return preprocessor.set_output(transform="pandas")


# ---------------------------------------------------------------------------
# Entraînement d'un pipeline, avec arrêt anticipé pour LightGBM
# ---------------------------------------------------------------------------
def fit_pipeline(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, early_stopping_rounds: int = 200
) -> Pipeline:
    """Entraîne le pipeline. Pour LightGBM, arrêt anticipé sur 10 % des données d'entraînement.

    L'échantillon d'arrêt anticipé est tiré dans les données d'entraînement reçues (donc
    dans le pli d'entraînement en validation croisée) : le pli de validation n'intervient
    jamais dans l'apprentissage, y compris pour fixer le nombre d'arbres.
    """
    model = pipeline[-1]
    if not isinstance(model, lgb.LGBMClassifier):
        return pipeline.fit(X, y)

    X_fit, X_stop, y_fit, y_stop = train_test_split(
        X, y, test_size=0.1, stratify=y, random_state=RANDOM_STATE
    )
    preprocessing = pipeline[:-1].fit(X_fit, y_fit)
    model.fit(
        preprocessing.transform(X_fit),
        y_fit,
        eval_X=preprocessing.transform(X_stop),
        eval_y=y_stop,
        eval_metric="auc",
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )
    return pipeline


def undersample(
    X: pd.DataFrame, y: pd.Series, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.Series]:
    """Sous-échantillonnage aléatoire de la classe majoritaire jusqu'à l'équilibre 1:1.

    À n'appeler que sur des données d'entraînement (pli d'entraînement), jamais sur la validation.
    """
    rng = np.random.default_rng(random_state)
    pos = np.flatnonzero(y.to_numpy() == 1)
    neg = rng.choice(np.flatnonzero(y.to_numpy() == 0), size=len(pos), replace=False)
    keep = np.sort(np.concatenate([pos, neg]))
    return X.iloc[keep], y.iloc[keep]


# ---------------------------------------------------------------------------
# Validation croisée avec prédictions out-of-fold
# ---------------------------------------------------------------------------
def make_folds(y: pd.Series, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Plis stratifiés fixés une fois pour toutes : toutes les expériences utilisent les mêmes."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    return list(skf.split(np.zeros(len(y)), y))


@dataclass
class CVResult:
    """Résultats d'une validation croisée."""

    oof: np.ndarray  # probabilité out-of-fold de chaque demande du train
    fold_auc: list = field(default_factory=list)  # AUC de validation par pli
    fold_train_auc: list = field(default_factory=list)  # AUC sur le pli d'entraînement (sur-apprentissage)
    best_iterations: list = field(default_factory=list)  # nombre d'arbres retenu (LightGBM)
    fit_seconds: float = 0.0
    from_cache: bool = False  # vrai si le résultat est relu dans le cache (src/modeling/cv_cache.py)

    def summary(self, y) -> dict:
        """AUC moyenne et écart-type par pli, seuil optimal et métriques OOF à ce seuil."""
        threshold, _ = best_threshold(y, self.oof)
        metrics = evaluate(y, self.oof, threshold)
        metrics.update(
            {
                "cv_auc_mean": float(np.mean(self.fold_auc)),
                "cv_auc_std": float(np.std(self.fold_auc)),
                "train_auc_mean": float(np.mean(self.fold_train_auc)),
                "fit_seconds": self.fit_seconds,
            }
        )
        if self.best_iterations:
            metrics["best_iteration_mean"] = float(np.mean(self.best_iterations))
        return metrics


def cross_validate_oof(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    folds,
    resample: bool = False,
    train_auc_sample: int = 50_000,
) -> CVResult:
    """Validation croisée : un pipeline neuf par pli, prédictions out-of-fold.

    - `resample` : sous-échantillonnage appliqué au seul pli d'entraînement ;
    - AUC d'entraînement mesurée sur un échantillon du pli d'entraînement (coût de calcul),
      pour comparer à l'AUC de validation (sur-apprentissage).
    """
    result = CVResult(oof=np.full(len(y), np.nan))
    start = time.perf_counter()
    for train_idx, valid_idx in folds:
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        if resample:
            X_tr, y_tr = undersample(X_tr, y_tr)
        fitted = fit_pipeline(clone(pipeline), X_tr, y_tr)

        result.oof[valid_idx] = fitted.predict_proba(X.iloc[valid_idx])[:, 1]
        result.fold_auc.append(roc_auc_score(y.iloc[valid_idx], result.oof[valid_idx]))

        sample = X_tr.sample(min(train_auc_sample, len(X_tr)), random_state=RANDOM_STATE)
        result.fold_train_auc.append(
            roc_auc_score(y_tr.loc[sample.index], fitted.predict_proba(sample)[:, 1])
        )
        if isinstance(fitted[-1], lgb.LGBMClassifier):
            result.best_iterations.append(fitted[-1].best_iteration_)
    result.fit_seconds = time.perf_counter() - start
    return result
