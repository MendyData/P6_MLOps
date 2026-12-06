"""Entraînement et évaluation : coût métier, seuil de décision, validation croisée.

Toutes les comparaisons de modèles du notebook 03 passent par ce module, pour garantir
les mêmes plis, les mêmes métriques et la même règle de décision.

Règle de décision : prédire 1 (refus) si P(TARGET = 1) >= seuil.
"""

import re
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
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
from src.fingerprint import CodeFingerprint

# Empreinte du code de ce module, calculée une fois à son chargement (clé du cache de
# validation croisée) : elle décrit le code exécuté, même si le fichier est modifié ensuite
CODE_FINGERPRINT = CodeFingerprint.of_module(sys.modules[__name__])

# Seuils étudiés : pas de 0,005 entre 0 et 1
THRESHOLDS = np.round(np.arange(0.005, 1.0, 0.005), 3)
# Lecture seule : valeur par défaut partagée par tous les appels de cost_curve
THRESHOLDS.setflags(write=False)

# Taille de l'échantillon du pli d'entraînement pour l'AUC d'entraînement (coût de calcul),
# partagée avec le cache de validation croisée (src/modeling/cv_cache.py)
DEFAULT_TRAIN_AUC_SAMPLE = 50_000

# Colonnes interdites comme variables : la cible (fuite directe) et l'identifiant client
FORBIDDEN_FEATURES = ("TARGET", "SK_ID_CURR")

# Arrêt anticipé de LightGBM (ADR-0005). L'AUC décide seule : LightGBM évalue aussi la logloss,
# métrique par défaut de l'objectif binaire, et sans first_metric_only la première des deux
# métriques à stagner arrêtait l'entraînement et fixait le nombre d'arbres.
EARLY_STOPPING_METRIC = "auc"
# Patience : nombre d'arbres sans amélioration de l'AUC avant l'arrêt
EARLY_STOPPING_ROUNDS = 200
# Part des données d'entraînement réservée à l'arrêt anticipé (tirage stratifié)
EARLY_STOPPING_FRACTION = 0.1

# Étiquettes (0/1) ou probabilités : tableau numpy, série pandas ou liste
Vector = npt.ArrayLike
# Plis de validation croisée : couples (indices d'entraînement, indices de validation)
Folds = Iterable[tuple[npt.NDArray[np.int_], npt.NDArray[np.int_]]]


# ---------------------------------------------------------------------------
# Contrôle des entrées
# ---------------------------------------------------------------------------
def _validated_probabilities(proba: Vector) -> npt.NDArray[np.float64]:
    """Probabilités sous forme de tableau, après contrôle : ni NaN, ni valeur hors de [0, 1].

    Une probabilité NaN n'est ni inférieure ni supérieure au seuil : un défaut NaN ne serait
    jamais compté en FN et le coût, donc le seuil choisi, serait faux sans alerte.
    """
    scores = np.asarray(proba, dtype=np.float64)
    if np.isnan(scores).any():
        raise ValueError(f"{int(np.isnan(scores).sum())} probabilité(s) manquante(s) (NaN)")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError(
            f"Valeurs de probabilité hors de [0, 1] : min = {scores.min()}, max = {scores.max()}"
        )
    return scores


def _require_both_classes(labels: npt.NDArray[np.generic]) -> None:
    """Refuse un jeu qui ne contient qu'une seule classe (que des défauts ou aucun défaut).

    AUC et log loss y sont indéfinies, et le seuil « optimal » y est dégénéré (0 ou 1).
    """
    present = np.unique(labels)
    if len(present) < 2:
        raise ValueError(
            f"Le jeu ne contient qu'une seule classe ({present.tolist()}) : "
            "les deux classes (défaut et non-défaut) sont nécessaires"
        )


# ---------------------------------------------------------------------------
# Coût métier et seuil
# ---------------------------------------------------------------------------
def business_cost(
    y_true: Vector, y_pred: Vector, cost_fn: float = COST_FN, cost_fp: float = COST_FP
) -> dict[str, float | int]:
    """Coût métier à partir de la matrice de confusion.

    Coût total = cost_fn x FN + cost_fp x FP ; coût moyen = coût total / nombre d'observations.
    FN : client en difficulté (TARGET = 1) prédit 0 ; FP : bon client (TARGET = 0) prédit 1.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = cost_fn * fn + cost_fp * fp
    return {
        "cost_total": float(total),
        "cost_mean": float(total / np.size(y_true)),
        "fn": int(fn),
        "fp": int(fp),
        "tn": int(tn),
        "tp": int(tp),
    }


def cost_curve(
    y_true: Vector,
    proba: Vector,
    thresholds: npt.NDArray[np.float64] = THRESHOLDS,
    cost_fn: float = COST_FN,
    cost_fp: float = COST_FP,
) -> pd.DataFrame:
    """Coût métier pour chaque seuil (FN et FP comptés directement, sans boucle sur sklearn).

    Lève ValueError si une probabilité est NaN ou hors de [0, 1].
    """
    labels = np.asarray(y_true)
    scores = _validated_probabilities(proba)
    pos, neg = scores[labels == 1], scores[labels == 0]
    # Pour un seuil t : FN = positifs avec p < t ; FP = négatifs avec p >= t
    fn = np.searchsorted(np.sort(pos), thresholds, side="left")
    fp = len(neg) - np.searchsorted(np.sort(neg), thresholds, side="left")
    total = cost_fn * fn + cost_fp * fp
    return pd.DataFrame(
        {"threshold": thresholds, "fn": fn, "fp": fp, "cost_total": total, "cost_mean": total / len(labels)}
    )


def best_threshold(
    y_true: Vector, proba: Vector, cost_fn: float = COST_FN, cost_fp: float = COST_FP
) -> tuple[float, float]:
    """Seuil qui minimise le coût métier, et le coût moyen correspondant.

    Lève ValueError si le jeu ne contient qu'une seule classe ou si une probabilité est
    invalide (NaN ou hors de [0, 1]).
    """
    _require_both_classes(np.asarray(y_true))
    curve = cost_curve(y_true, proba, cost_fn=cost_fn, cost_fp=cost_fp)
    # Premier seuil de coût minimal (position, et non étiquette, pour un typage exact)
    best = curve.iloc[int(np.argmin(curve["cost_total"].to_numpy()))]
    return float(best["threshold"]), float(best["cost_mean"])


def trivial_policy_cost(y_true: Vector, cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> float:
    """Coût moyen de la meilleure politique sans modèle : tout accepter ou tout refuser.

    Tout accepter coûte cost_fn par demande en défaut ; tout refuser, cost_fp par bonne
    demande. Un modèle utile doit faire mieux que le moins coûteux des deux.
    """
    default_rate = float(np.mean(np.asarray(y_true, dtype=float)))
    return min(cost_fn * default_rate, cost_fp * (1 - default_rate))


def evaluate(
    y_true: Vector, proba: Vector, threshold: float, cost_fn: float = COST_FN, cost_fp: float = COST_FP
) -> dict[str, float | int]:
    """Toutes les métriques du projet pour des probabilités et un seuil donnés.

    - classement : roc_auc, pr_auc (average precision) ;
    - qualité des probabilités : brier, log_loss ;
    - décision au seuil : accuracy, precision, recall, f1, matrice de confusion ;
    - coût métier total et moyen.

    Lève ValueError si le jeu ne contient qu'une seule classe ou si une probabilité est
    invalide (NaN ou hors de [0, 1]).
    """
    labels = np.asarray(y_true)
    _require_both_classes(labels)
    scores = _validated_probabilities(proba)
    y_pred = (scores >= threshold).astype(int)
    metrics: dict[str, float | int] = {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(average_precision_score(labels, scores)),
        "brier": float(brier_score_loss(labels, scores)),
        "log_loss": float(log_loss(labels, np.clip(scores, 1e-15, 1 - 1e-15))),
        "accuracy": float(accuracy_score(labels, y_pred)),
        "precision": float(precision_score(labels, y_pred, zero_division=0)),
        "recall": float(recall_score(labels, y_pred, zero_division=0)),
        "f1": float(f1_score(labels, y_pred, zero_division=0)),
        "threshold": float(threshold),
    }
    metrics.update(business_cost(labels, y_pred, cost_fn, cost_fp))
    return metrics


# ---------------------------------------------------------------------------
# Prétraitement
# ---------------------------------------------------------------------------
def _one_hot_name(feature: str, category: object) -> str:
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
        numeric: Pipeline | str = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
        )
    else:
        numeric = "passthrough"
    preprocessor = ColumnTransformer(
        [
            ("num", numeric, make_column_selector(dtype_include="number")),
            ("cat", categorical, make_column_selector(dtype_exclude="number")),
        ],
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


# ---------------------------------------------------------------------------
# Entraînement d'un pipeline, avec arrêt anticipé pour LightGBM
# ---------------------------------------------------------------------------
def early_stopping_params() -> dict[str, str | int | float]:
    """Réglages de l'arrêt anticipé de LightGBM, à enregistrer avec chaque run LightGBM."""
    return {
        "early_stopping_metric": EARLY_STOPPING_METRIC,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "early_stopping_fraction": EARLY_STOPPING_FRACTION,
    }


def fit_pipeline(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS,
) -> Pipeline:
    """Entraîne le pipeline. Pour LightGBM, arrêt anticipé sur l'AUC seule.

    L'échantillon d'arrêt anticipé (EARLY_STOPPING_FRACTION) est tiré dans les données
    d'entraînement reçues (donc dans le pli d'entraînement en validation croisée) : le pli de
    validation n'intervient jamais dans l'apprentissage, y compris pour fixer le nombre d'arbres.
    """
    leaked = [column for column in FORBIDDEN_FEATURES if column in X.columns]
    if leaked:
        raise ValueError(f"Colonnes interdites parmi les variables d'entraînement : {leaked}")
    model = pipeline[-1]
    if not isinstance(model, lgb.LGBMClassifier):
        return pipeline.fit(X, y)

    X_fit, X_stop, y_fit, y_stop = train_test_split(
        X, y, test_size=EARLY_STOPPING_FRACTION, stratify=y, random_state=RANDOM_STATE
    )
    preprocessing = pipeline[:-1].fit(X_fit, y_fit)
    # eval_metric passe avant la métrique par défaut (logloss) : first_metric_only suit l'AUC
    model.fit(
        preprocessing.transform(X_fit),
        y_fit,
        eval_X=preprocessing.transform(X_stop),
        eval_y=y_stop,
        eval_metric=EARLY_STOPPING_METRIC,
        callbacks=[lgb.early_stopping(early_stopping_rounds, first_metric_only=True, verbose=False)],
    )
    _require_stopping_metric(model)
    return pipeline


def _require_stopping_metric(model: lgb.LGBMClassifier) -> None:
    """Vérifie que l'arrêt anticipé a suivi EARLY_STOPPING_METRIC, première métrique évaluée.

    LightGBM ne réinsère pas une métrique déjà présente dans le paramètre metric du modèle :
    avec metric=["binary_logloss", "auc"], first_metric_only suivrait la logloss sans erreur,
    et le nombre d'arbres ne correspondrait plus au critère enregistré dans MLflow. L'ordre réel
    n'est connu qu'après l'entraînement (evals_result_) : le contrôle a lieu à ce moment.
    """
    first_metric = next(iter(next(iter(model.evals_result_.values()))))
    if first_metric != EARLY_STOPPING_METRIC:
        raise ValueError(
            f"L'arrêt anticipé a suivi « {first_metric} » au lieu de « {EARLY_STOPPING_METRIC} » : "
            f"retirer le paramètre metric du modèle ou y placer « {EARLY_STOPPING_METRIC} » en premier."
        )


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
def make_folds(y: pd.Series, n_splits: int = 5) -> list[tuple[npt.NDArray[np.int_], npt.NDArray[np.int_]]]:
    """Plis stratifiés fixés une fois pour toutes : toutes les expériences utilisent les mêmes."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    return list(skf.split(np.zeros(len(y)), y))


@dataclass
class CVResult:
    """Résultats d'une validation croisée."""

    oof: npt.NDArray[np.float64]  # probabilité out-of-fold de chaque demande du train
    fold_auc: list[float] = field(default_factory=list)  # AUC de validation par pli
    # AUC sur le pli d'entraînement, pour mesurer le sur-apprentissage
    fold_train_auc: list[float] = field(default_factory=list)
    best_iterations: list[int] = field(default_factory=list)  # nombre d'arbres retenu (LightGBM)
    fit_seconds: float = 0.0
    from_cache: bool = False  # vrai si le résultat est relu dans le cache (src/modeling/cv_cache.py)

    def summary(self, y: Vector) -> dict[str, float | int]:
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
    folds: Folds,
    resample: bool = False,
    train_auc_sample: int = DEFAULT_TRAIN_AUC_SAMPLE,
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
        result.fold_auc.append(float(roc_auc_score(y.iloc[valid_idx], result.oof[valid_idx])))

        # Échantillon tiré par position (et non par étiquette d'index, ambiguë si l'index est
        # dupliqué) ; même générateur et même graine que DataFrame.sample, donc même tirage
        positions = np.random.RandomState(RANDOM_STATE).choice(
            len(X_tr), size=min(train_auc_sample, len(X_tr)), replace=False
        )
        result.fold_train_auc.append(
            float(roc_auc_score(y_tr.iloc[positions], fitted.predict_proba(X_tr.iloc[positions])[:, 1]))
        )
        if isinstance(fitted[-1], lgb.LGBMClassifier):
            result.best_iterations.append(int(fitted[-1].best_iteration_))
    # Des plis qui ne couvrent pas toutes les demandes laisseraient des NaN : le seuil choisi
    # ensuite sur ces prédictions serait faux sans alerte
    missing = int(np.isnan(result.oof).sum())
    if missing:
        raise ValueError(
            f"{missing} demande(s) sans prédiction out-of-fold : les plis de validation "
            "doivent couvrir toutes les lignes"
        )
    result.fit_seconds = time.perf_counter() - start
    return result
