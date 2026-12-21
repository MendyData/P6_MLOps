"""Entraînement et évaluation : coût métier, seuil de décision, validation croisée.

Toutes les comparaisons de modèles du notebook 03 passent par ce module, pour garantir
les mêmes plis, les mêmes métriques et la même règle de décision.

Règle de décision : prédire 1 (refus) si P(TARGET = 1) >= seuil.

Classes :
- BusinessCost : coût métier, courbe de coût, seuil optimal, politique sans modèle ;
- ScoreEvaluator : toutes les métriques du projet à un seuil donné ;
- CohortReport : mesures par type de contrat, genre et tranche d'âge ;
- Preprocessing : prétraitement appris dans le pipeline, noms des colonnes one-hot ;
- PipelineFitting : entraînement d'un pipeline, arrêt anticipé de LightGBM ;
- CrossValidation : plis, sous-échantillonnage, validation croisée out-of-fold, erreur-type ;
- CVResult et PairedComparison : résultats d'une validation croisée, comparaison appariée.
"""

import re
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

# Seuils étudiés : pas de 0,005 entre 0 et 1
THRESHOLDS = np.round(np.arange(0.005, 1.0, 0.005), 3)
# Lecture seule : valeur par défaut partagée par tous les appels de BusinessCost.curve
THRESHOLDS.setflags(write=False)

# Taille de l'échantillon du pli d'entraînement pour l'AUC d'entraînement (coût de calcul)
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

# Rapport par cohorte (CohortReport) : variable source de chaque dimension
AGE_COLUMN = "DAYS_BIRTH"
COHORT_COLUMNS = {"type_contrat": "NAME_CONTRACT_TYPE", "genre": "CODE_GENDER", "tranche_age": AGE_COLUMN}
# Tranches d'âge : bornes basses en années (la dernière tranche est ouverte) et libellés
AGE_BAND_EDGES = (30, 40, 50, 60)
AGE_BAND_LABELS = ("moins de 30 ans", "30 à 39 ans", "40 à 49 ans", "50 à 59 ans", "60 ans et plus")
DAYS_PER_YEAR = 365.25
# Cohorte des valeurs manquantes (genre XNA rendu manquant par la préparation, âge absent)
UNKNOWN_COHORT = "inconnu"
# Effectif minimal d'une cohorte pour calculer son AUC : en dessous, avec environ 8 % de défauts,
# moins d'une dizaine de défauts rendrait l'AUC trop instable pour être lue
MIN_COHORT_AUC_SIZE = 100

# Étiquettes (0/1) ou probabilités : tableau numpy, série pandas ou liste
Vector = npt.ArrayLike
# Plis de validation croisée : couples (indices d'entraînement, indices de validation)
Folds = Iterable[tuple[npt.NDArray[np.int_], npt.NDArray[np.int_]]]


# ---------------------------------------------------------------------------
# Coût métier et seuil
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BusinessCost:
    """Coût métier asymétrique des erreurs de décision.

    cost_fn : coût d'un client en difficulté accepté (FN, perte en capital) ;
    cost_fp : coût d'un bon client refusé (FP, marge perdue). Valeurs par défaut : COST_FN et
    COST_FP de la configuration (variables d'environnement, 10 et 1).

    Les contrôles d'entrée (validated_probabilities, validated_binary, require_same_length,
    require_both_classes) sont publics : ScoreEvaluator et CohortReport les réutilisent, ce qui
    garde une seule définition de ce qu'est une entrée valide.
    """

    cost_fn: float = COST_FN
    cost_fp: float = COST_FP

    @staticmethod
    def validated_binary(values: Vector, name: str = "étiquettes") -> npt.NDArray[np.int64]:
        """Étiquettes ou décisions sous forme d'entiers 0/1, après contrôle des valeurs.

        Entiers, flottants (0.0, 1.0) et booléens sont acceptés. Une autre valeur (2, -1, NaN)
        ne serait comptée ni en FN ni en FP : le coût, donc le seuil choisi, serait faux sans
        alerte. ``name`` nomme la donnée dans le message d'erreur.
        """
        array = np.asarray(values)
        invalid = ~np.isin(array, (0, 1))
        if invalid.any():
            examples = pd.unique(pd.Series(array[invalid].ravel()))[:5].tolist()
            raise ValueError(
                f"{name} hors de {{0, 1}} : {int(invalid.sum())} valeur(s), par exemple {examples}"
            )
        return array.astype(np.int64)

    @staticmethod
    def require_same_length(**arrays: npt.NDArray[np.generic]) -> None:
        """Refuse des tableaux de longueurs différentes : ils doivent décrire les mêmes demandes."""
        lengths = {name: len(array) for name, array in arrays.items()}
        if len(set(lengths.values())) > 1:
            raise ValueError(f"longueurs différentes : {lengths}")

    @staticmethod
    def validated_probabilities(proba: Vector) -> npt.NDArray[np.float64]:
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

    @staticmethod
    def require_both_classes(labels: npt.NDArray[np.generic]) -> None:
        """Refuse un jeu qui ne contient qu'une seule classe (que des défauts ou aucun défaut).

        AUC et log loss y sont indéfinies, et le seuil « optimal » y est dégénéré (0 ou 1).
        """
        present = np.unique(labels)
        if len(present) < 2:
            raise ValueError(
                f"Le jeu ne contient qu'une seule classe ({present.tolist()}) : "
                "les deux classes (défaut et non-défaut) sont nécessaires"
            )

    def compute(self, y_true: Vector, y_pred: Vector) -> dict[str, float | int]:
        """Coût métier et matrice de confusion.

        Coût total = cost_fn x FN + cost_fp x FP, obtenu comme somme des coûts par demande
        (``per_application_costs``) ; coût moyen = coût total / nombre d'observations. Avec des
        coûts entiers, comme ceux du projet, cette somme est exacte : identique au bit près au
        produit par les effectifs que calcule ``curve``. Avec des coûts non entiers, que la
        configuration accepte (COST_FN, COST_FP), elle peut en différer dans les derniers bits.
        FN : client en difficulté (TARGET = 1) prédit 0 ; FP : bon client (TARGET = 0) prédit 1.
        Une étiquette hors de {0, 1} ne serait comptée ni en FN ni en FP mais resterait au
        dénominateur : elle est refusée, comme des longueurs différentes.
        """
        labels = self.validated_binary(y_true, "étiquettes")
        decisions = self.validated_binary(y_pred, "décisions")
        self.require_same_length(etiquettes=labels, decisions=decisions)
        tn, fp, fn, tp = confusion_matrix(labels, decisions, labels=[0, 1]).ravel()
        total = self.per_application_costs(labels, decisions).sum()
        return {
            "cost_total": float(total),
            "cost_mean": float(total / len(labels)),
            "fn": int(fn),
            "fp": int(fp),
            "tn": int(tn),
            "tp": int(tp),
        }

    def per_application_costs(self, y_true: Vector, y_pred: Vector) -> npt.NDArray[np.float64]:
        """Coût de chaque demande : cost_fn pour un FN, cost_fp pour un FP, 0 sinon.

        ``compute`` en fait la somme, et leur moyenne est son coût moyen ; leur dispersion mesure
        le bruit de ce coût moyen (voir ``cost_std``).
        """
        labels = self.validated_binary(y_true, "étiquettes")
        decisions = self.validated_binary(y_pred, "décisions")
        self.require_same_length(etiquettes=labels, decisions=decisions)
        costs: npt.NDArray[np.float64] = np.zeros(len(labels), dtype=np.float64)
        costs[(labels == 1) & (decisions == 0)] = self.cost_fn  # FN : défaut accepté
        costs[(labels == 0) & (decisions == 1)] = self.cost_fp  # FP : bon client refusé
        return costs

    def cost_std(self, y_true: Vector, y_pred: Vector) -> float:
        """Écart-type corrigé (ddof = 1) du coût par demande.

        Il fixe l'erreur-type d'un coût moyen sur n demandes (écart-type / racine(n)) et donc
        la tolérance de la garde de promotion sur l'écart OOF / évaluation (ADR-0009).
        """
        costs = self.per_application_costs(y_true, y_pred)
        if len(costs) < 2:
            raise ValueError(f"écart-type du coût indéfini : au moins deux demandes attendues ({len(costs)})")
        return float(np.std(costs, ddof=1))

    def curve(
        self, y_true: Vector, proba: Vector, thresholds: npt.NDArray[np.float64] = THRESHOLDS
    ) -> pd.DataFrame:
        """Coût métier pour chaque seuil (FN et FP comptés directement, sans boucle sur sklearn).

        Lève ValueError si une étiquette est hors de {0, 1}, si une probabilité est NaN ou hors
        de [0, 1], ou si étiquettes et probabilités n'ont pas la même longueur.
        """
        labels = self.validated_binary(y_true, "étiquettes")
        scores = self.validated_probabilities(proba)
        self.require_same_length(etiquettes=labels, probabilites=scores)
        pos, neg = scores[labels == 1], scores[labels == 0]
        # Pour un seuil t : FN = positifs avec p < t ; FP = négatifs avec p >= t
        fn = np.searchsorted(np.sort(pos), thresholds, side="left")
        fp = len(neg) - np.searchsorted(np.sort(neg), thresholds, side="left")
        total = self.cost_fn * fn + self.cost_fp * fp
        return pd.DataFrame(
            {
                "threshold": thresholds,
                "fn": fn,
                "fp": fp,
                "cost_total": total,
                "cost_mean": total / len(labels),
            }
        )

    def best_threshold(self, y_true: Vector, proba: Vector) -> tuple[float, float]:
        """Seuil qui minimise le coût métier, et le coût moyen correspondant.

        Lève ValueError si le jeu ne contient qu'une seule classe ou si une probabilité est
        invalide (NaN ou hors de [0, 1]).
        """
        self.require_both_classes(np.asarray(y_true))
        curve = self.curve(y_true, proba)
        # Premier seuil de coût minimal (position, et non étiquette, pour un typage exact)
        best = curve.iloc[int(np.argmin(curve["cost_total"].to_numpy()))]
        return float(best["threshold"]), float(best["cost_mean"])

    def trivial_policy_cost(self, y_true: Vector) -> float:
        """Coût moyen de la meilleure politique sans modèle : tout accepter ou tout refuser.

        Tout accepter coûte cost_fn par demande en défaut ; tout refuser, cost_fp par bonne
        demande. Un modèle utile doit faire mieux que le moins coûteux des deux.
        """
        default_rate = float(np.mean(np.asarray(y_true, dtype=float)))
        return min(self.cost_fn * default_rate, self.cost_fp * (1 - default_rate))


@dataclass(frozen=True)
class ScoreEvaluator:
    """Toutes les métriques du projet pour des probabilités et un seuil donnés."""

    business_cost: BusinessCost = field(default_factory=BusinessCost)

    def evaluate(self, y_true: Vector, proba: Vector, threshold: float) -> dict[str, float | int]:
        """Métriques de classement, de probabilité, de décision et de coût au seuil donné.

        - classement : roc_auc, pr_auc (average precision) ;
        - qualité des probabilités : brier, log_loss ;
        - décision au seuil : accuracy, precision, recall, f1, matrice de confusion ;
        - lecture métier de la décision : refusal_rate (part des demandes refusées) et
          accepted_default_rate (taux de difficultés parmi les demandes acceptées, NaN si aucune
          demande n'est acceptée) ;
        - coût métier total et moyen.

        Lève ValueError si une étiquette est hors de {0, 1}, si le jeu ne contient qu'une seule
        classe, si une probabilité est invalide (NaN ou hors de [0, 1]) ou si étiquettes et
        probabilités n'ont pas la même longueur.
        """
        labels = BusinessCost.validated_binary(y_true, "étiquettes")
        BusinessCost.require_both_classes(labels)
        scores = BusinessCost.validated_probabilities(proba)
        BusinessCost.require_same_length(etiquettes=labels, probabilites=scores)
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
            "refusal_rate": float(np.mean(y_pred)),
            "accepted_default_rate": self._accepted_default_rate(labels, y_pred),
        }
        metrics.update(self.business_cost.compute(labels, y_pred))
        return metrics

    @staticmethod
    def _accepted_default_rate(labels: npt.NDArray[np.generic], y_pred: npt.NDArray[np.int_]) -> float:
        """Taux de difficultés de paiement parmi les demandes acceptées (prédites 0).

        C'est le risque que porte réellement le portefeuille accordé. NaN si toutes les demandes
        sont refusées : le taux n'est alors pas défini (et non nul).
        """
        accepted = y_pred == 0
        if not accepted.any():
            return float("nan")
        return float(np.mean(labels[accepted]))


@dataclass(frozen=True)
class CohortReport:
    """Mesures du modèle par cohorte : type de contrat, genre et tranche d'âge.

    Le genre est une variable du modèle (ADR-0011) : ce rapport met en regard, cohorte par
    cohorte, les décisions du modèle et les défauts réels, pour repérer les écarts à expliquer.
    Pour chaque cohorte : effectif, taux de défaut réel, ROC-AUC (si les deux classes sont
    présentes et l'effectif atteint ``min_auc_size``, sinon NaN), coût moyen, taux de refus,
    taux de défaut parmi les demandes acceptées, rappel et précision (NaN quand ils ne sont
    pas définis, jamais zéro). Une valeur manquante de la variable de cohorte est rangée dans
    la cohorte « inconnu ».

    Lecture : un écart entre cohortes décrit le comportement du modèle, il ne prouve ni une
    discrimination ni son absence ; les petites cohortes ont des mesures très bruitées.
    """

    business_cost: BusinessCost = field(default_factory=BusinessCost)
    min_auc_size: int = MIN_COHORT_AUC_SIZE

    def __post_init__(self) -> None:
        """Refuse un effectif minimal qui ne permet pas de calculer une AUC."""
        if self.min_auc_size < 2:
            raise ValueError(f"min_auc_size invalide : {self.min_auc_size} (au moins 2 demandes attendues)")

    @staticmethod
    def age_band(days_birth: pd.Series) -> pd.Series:
        """Tranche d'âge de chaque demande ; âge = -DAYS_BIRTH / 365,25 (jours avant la demande).

        DAYS_BIRTH positif ou nul (âge négatif ou nul) est une donnée invalide : ValueError,
        plutôt qu'un classement silencieux dans « moins de 30 ans ».
        """
        invalid = int((days_birth >= 0).sum())  # NaN : comparaison fausse, rangé dans « inconnu »
        if invalid:
            raise ValueError(f"{AGE_COLUMN} positif ou nul pour {invalid} demande(s) : âge invalide")
        age = -days_birth.astype(np.float64) / DAYS_PER_YEAR
        edges = [-np.inf, *AGE_BAND_EDGES, np.inf]
        # right=False : 30,0 ans exactement appartient à « 30 à 39 ans »
        bands = pd.cut(age, bins=edges, right=False, labels=list(AGE_BAND_LABELS))
        return bands.astype(object).where(bands.notna(), UNKNOWN_COHORT)

    def table(self, features: pd.DataFrame, y_true: Vector, proba: Vector, threshold: float) -> pd.DataFrame:
        """Une ligne par cohorte, indexée par (dimension, cohorte), au seuil de décision donné.

        ``y_true`` et ``proba`` peuvent être des tableaux (même ordre que ``features``) ou des
        Series : une Series doit alors porter exactement l'index de ``features``, sinon les
        cohortes mélangeraient les demandes sans alerte.
        """
        missing = [column for column in COHORT_COLUMNS.values() if column not in features.columns]
        if missing:
            raise ValueError(f"variables de cohorte absentes : {missing}")
        if len(features) == 0:
            raise ValueError("aucune demande : pas de cohorte à mesurer")
        for name, values in (("étiquettes", y_true), ("probabilités", proba)):
            if isinstance(values, pd.Series) and not values.index.equals(features.index):
                raise ValueError(f"index des {name} différent de celui des variables : demandes non alignées")
        labels = BusinessCost.validated_binary(y_true, "étiquettes")
        scores = BusinessCost.validated_probabilities(proba)
        BusinessCost.require_same_length(
            variables=features.index.to_numpy(), etiquettes=labels, probabilites=scores
        )
        decisions = (scores >= threshold).astype(np.int64)
        rows = []
        for dimension, (cohorts, order) in self._cohorts(features).items():
            for cohort in order:
                mask = cohorts == cohort
                if mask.any():
                    rows.append(
                        {
                            "dimension": dimension,
                            "cohorte": cohort,
                            **self._metrics(labels[mask], scores[mask], decisions[mask]),
                        }
                    )
        return pd.DataFrame(rows).set_index(["dimension", "cohorte"])

    @classmethod
    def _cohorts(cls, features: pd.DataFrame) -> dict[str, tuple[npt.NDArray[np.object_], list[str]]]:
        """Cohorte de chaque demande par dimension, et ordre d'affichage des cohortes."""
        result = {}
        for dimension, column in COHORT_COLUMNS.items():
            if column == AGE_COLUMN:
                cohorts = cls.age_band(features[column]).to_numpy()
                known = list(AGE_BAND_LABELS)
            else:
                values = features[column]
                cohorts = values.astype(object).where(values.notna(), UNKNOWN_COHORT).astype(str).to_numpy()
                known = sorted(set(cohorts) - {UNKNOWN_COHORT})
            result[dimension] = (cohorts, [*known, UNKNOWN_COHORT])
        return result

    def _metrics(
        self, labels: npt.NDArray[np.int64], scores: npt.NDArray[np.float64], decisions: npt.NDArray[np.int64]
    ) -> dict[str, float | int]:
        """Mesures d'une cohorte (voir la docstring de la classe)."""
        defaults, refusals = labels == 1, decisions == 1
        true_positives = int((defaults & refusals).sum())
        both_classes = len(np.unique(labels)) == 2
        return {
            "effectif": len(labels),
            "taux_defaut": float(defaults.mean()),
            "roc_auc": (
                float(roc_auc_score(labels, scores))
                if both_classes and len(labels) >= self.min_auc_size
                else float("nan")
            ),
            "cout_moyen": float(self.business_cost.per_application_costs(labels, decisions).mean()),
            "taux_refus": float(refusals.mean()),
            "taux_defaut_acceptes": float(defaults[~refusals].mean()) if (~refusals).any() else float("nan"),
            "rappel": true_positives / int(defaults.sum()) if defaults.any() else float("nan"),
            "precision": true_positives / int(refusals.sum()) if refusals.any() else float("nan"),
        }


# ---------------------------------------------------------------------------
# Prétraitement
# ---------------------------------------------------------------------------
class Preprocessing:
    """Prétraitement appris sur les données d'entraînement uniquement (dans le pipeline)."""

    @staticmethod
    def one_hot_name(feature: str, category: object) -> str:
        """Nom de colonne one-hot sans caractère spécial (refusés par LightGBM).

        Exemple : NAME_TYPE_SUITE = "Spouse, partner" -> NAME_TYPE_SUITE_Spouse_partner
        """
        return f"{feature}_" + re.sub(r"[^0-9A-Za-z]+", "_", str(category)).strip("_")

    @staticmethod
    def make(scale: bool, min_frequency: int = 100) -> ColumnTransformer:
        """Prétraitement à placer en tête de pipeline.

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
                feature_name_combiner=Preprocessing.one_hot_name,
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


# Seule fonction gardée au niveau du module (ADR-0010) : les modèles enregistrés avant le
# regroupement en classes, dont la version 4, ont sérialisé ce nom ; sans lui, leur rechargement
# (retour arrière vers l'une de ces versions) échouerait.
_one_hot_name = Preprocessing.one_hot_name


# ---------------------------------------------------------------------------
# Entraînement d'un pipeline, avec arrêt anticipé pour LightGBM
# ---------------------------------------------------------------------------
class PipelineFitting:
    """Entraînement d'un pipeline, sans fuite : arrêt anticipé tiré dans les données reçues."""

    @staticmethod
    def early_stopping_params() -> dict[str, str | int | float]:
        """Réglages de l'arrêt anticipé de LightGBM, à enregistrer avec chaque run LightGBM."""
        return {
            "early_stopping_metric": EARLY_STOPPING_METRIC,
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "early_stopping_fraction": EARLY_STOPPING_FRACTION,
        }

    @staticmethod
    def fit(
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
        PipelineFitting._require_stopping_metric(model)
        return pipeline

    @staticmethod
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


# ---------------------------------------------------------------------------
# Validation croisée avec prédictions out-of-fold
# ---------------------------------------------------------------------------
@dataclass(eq=False)  # champs tableaux : égalité générée ambiguë, donc désactivée
class CVResult:
    """Résultats d'une validation croisée, avec les coûts métier qui servent à la juger."""

    oof: npt.NDArray[np.float64]  # probabilité out-of-fold de chaque demande du train
    fold_auc: list[float] = field(default_factory=list)  # AUC de validation par pli
    # AUC sur le pli d'entraînement, pour mesurer le sur-apprentissage
    fold_train_auc: list[float] = field(default_factory=list)
    best_iterations: list[int] = field(default_factory=list)  # nombre d'arbres retenu (LightGBM)
    # Positions des demandes de chaque pli de validation : comparaisons appariées pli par pli
    valid_indices: list[npt.NDArray[np.int_]] = field(default_factory=list)
    # Durée de toute la validation croisée, en secondes : entraînements, prédictions et AUC
    # d'entraînement de chaque pli, et non le seul temps d'entraînement
    fit_seconds: float = 0.0
    # Coûts FN et FP du seuil optimal et des coûts par pli
    business_cost: BusinessCost = field(default_factory=BusinessCost)

    def fold_costs(self, y: Vector, threshold: float | None = None) -> npt.NDArray[np.float64]:
        """Coût moyen de chaque pli de validation, au seuil qui minimise le coût OOF global.

        Le seuil est celui que ce modèle appliquerait : chaque variante est jugée à son optimum.
        Limite : le pli évalué participe au choix de ce seuil commun, dont l'incertitude touche
        tous les plis de la même façon ; la dispersion entre plis ne la voit pas et sous-estime
        donc un peu l'incertitude du coût. Elle suffit pour comparer des variantes entre elles.
        ``threshold`` : ce seuil, s'il est déjà calculé sur ces étiquettes (summary), pour ne pas
        parcourir deux fois la courbe de coût ; sans lui, il est recalculé.
        """
        labels = self._labels(y)
        if threshold is None:
            threshold, _ = self.business_cost.best_threshold(labels, self.oof)
        costs = [
            self.business_cost.compute(labels[idx], (self.oof[idx] >= threshold).astype(int))["cost_mean"]
            for idx in self.valid_indices
        ]
        return np.asarray(costs, dtype=np.float64)

    def summary(self, y: Vector) -> dict[str, float | int]:
        """AUC moyenne et écart-type par pli, seuil optimal et métriques OOF à ce seuil.

        Les écarts-types entre plis sont corrigés (ddof = 1), comme l'erreur-type ; cv_cost_se,
        erreur-type du coût moyen entre plis, mesure le bruit de l'estimation OOF.
        """
        labels = self._labels(y)
        threshold, _ = self.business_cost.best_threshold(labels, self.oof)
        metrics = ScoreEvaluator(self.business_cost).evaluate(labels, self.oof, threshold)
        fold_costs = self.fold_costs(labels, threshold)
        metrics.update(
            {
                "cv_auc_mean": float(np.mean(self.fold_auc)),
                "cv_auc_std": float(np.std(self.fold_auc, ddof=1)),
                "cv_cost_std": float(np.std(fold_costs, ddof=1)),
                "cv_cost_se": CrossValidation.standard_error(fold_costs),
                "train_auc_mean": float(np.mean(self.fold_train_auc)),
                "fit_seconds": self.fit_seconds,
            }
        )
        if self.best_iterations:
            metrics["best_iteration_mean"] = float(np.mean(self.best_iterations))
        return metrics

    def _labels(self, y: Vector) -> npt.NDArray[np.generic]:
        """Étiquettes du train, refusées si elles ne correspondent pas aux probabilités OOF.

        Des étiquettes d'un autre jeu (holdout, sous-échantillon) donneraient des coûts par pli
        calculés sur de mauvaises positions, sans erreur visible.
        """
        labels = np.asarray(y)
        BusinessCost.require_same_length(etiquettes=labels, probabilites_oof=self.oof)
        return labels


class CrossValidation:
    """Validation croisée stratifiée : mêmes plis pour toutes les expériences, pipeline neuf par pli."""

    @staticmethod
    def make_folds(
        y: pd.Series, n_splits: int = 5
    ) -> list[tuple[npt.NDArray[np.int_], npt.NDArray[np.int_]]]:
        """Plis stratifiés fixés une fois pour toutes : toutes les expériences utilisent les mêmes."""
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        return list(skf.split(np.zeros(len(y)), y))

    @staticmethod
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

    @staticmethod
    def standard_error(values: npt.ArrayLike) -> float:
        """Erreur-type de la moyenne : écart-type corrigé (ddof = 1) divisé par racine de n."""
        sample = np.asarray(values, dtype=np.float64)
        if len(sample) < 2:
            raise ValueError("Une erreur-type demande au moins deux plis")
        return float(np.std(sample, ddof=1) / np.sqrt(len(sample)))

    @staticmethod
    def out_of_fold(
        pipeline: Pipeline,
        X: pd.DataFrame,
        y: pd.Series,
        folds: Folds,
        resample: bool = False,
        train_auc_sample: int = DEFAULT_TRAIN_AUC_SAMPLE,
        business_cost: BusinessCost | None = None,
    ) -> CVResult:
        """Validation croisée : un pipeline neuf par pli, prédictions out-of-fold.

        - `resample` : sous-échantillonnage appliqué au seul pli d'entraînement ;
        - AUC d'entraînement mesurée sur un échantillon du pli d'entraînement (coût de calcul),
          pour comparer à l'AUC de validation (sur-apprentissage) ;
        - `business_cost` : coûts qui jugeront le résultat (par défaut, ceux de la configuration).
        """
        result = CVResult(
            oof=np.full(len(y), np.nan),
            business_cost=BusinessCost() if business_cost is None else business_cost,
        )
        start = time.perf_counter()
        for train_idx, valid_idx in folds:
            X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
            if resample:
                X_tr, y_tr = CrossValidation.undersample(X_tr, y_tr)
            fitted = PipelineFitting.fit(clone(pipeline), X_tr, y_tr)

            result.oof[valid_idx] = fitted.predict_proba(X.iloc[valid_idx])[:, 1]
            result.valid_indices.append(np.asarray(valid_idx))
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


@dataclass(frozen=True, eq=False)  # champs tableaux : égalité générée ambiguë, donc désactivée
class PairedComparison:
    """Écarts pli par pli entre une variante et une référence validées sur les mêmes plis.

    Les deux modèles voient exactement les mêmes demandes à chaque pli : l'écart par pli élimine
    la difficulté propre à chaque pli, et la dispersion de ces écarts mesure le bruit.

    Règle de décision (« règle de l'erreur-type », Hastie, Tibshirani et Friedman, The Elements
    of Statistical Learning, section 7.10) : un écart moyen inférieur à une erreur-type n'est
    pas distingué du hasard, et l'on retient alors la variante la plus simple.

    C'est une heuristique de parcimonie, pas un test statistique : avec 5 plis dont les jeux
    d'entraînement se recouvrent, l'erreur-type est imprécise et plutôt sous-estimée, et
    plusieurs variantes testées contre la même référence multiplient les chances d'un écart
    favorable par hasard.
    """

    delta_auc: npt.NDArray[np.float64]  # AUC de la variante moins AUC de la référence, par pli
    delta_cost: npt.NDArray[np.float64]  # coût moyen de la variante moins celui de la référence

    @classmethod
    def between(cls, reference: CVResult, variant: CVResult, y: Vector) -> "PairedComparison":
        """Écarts de la variante par rapport à la référence ; refuse des plis ou des coûts différents."""
        same_folds = len(reference.valid_indices) == len(variant.valid_indices) and all(
            np.array_equal(ref, var)
            for ref, var in zip(reference.valid_indices, variant.valid_indices, strict=True)
        )
        if not same_folds or not reference.valid_indices:
            raise ValueError(
                "Comparaison appariée impossible : les validations croisées n'ont pas les mêmes plis"
            )
        if reference.business_cost != variant.business_cost:
            raise ValueError(
                "Comparaison appariée impossible : les validations croisées n'ont pas les mêmes "
                f"coûts métier ({reference.business_cost} et {variant.business_cost})"
            )
        return cls(
            delta_auc=np.asarray(variant.fold_auc) - np.asarray(reference.fold_auc),
            delta_cost=variant.fold_costs(y) - reference.fold_costs(y),
        )

    @property
    def auc_mean(self) -> float:
        """Écart moyen d'AUC (négatif : la variante classe moins bien)."""
        return float(np.mean(self.delta_auc))

    @property
    def auc_se(self) -> float:
        """Erreur-type de l'écart d'AUC."""
        return CrossValidation.standard_error(self.delta_auc)

    @property
    def cost_mean(self) -> float:
        """Écart moyen de coût (positif : la variante coûte plus cher)."""
        return float(np.mean(self.delta_cost))

    @property
    def cost_se(self) -> float:
        """Erreur-type de l'écart de coût."""
        return CrossValidation.standard_error(self.delta_cost)

    def within_noise(self) -> bool:
        """Vrai si la variante ne dégrade ni l'AUC ni le coût de plus d'une erreur-type."""
        return self.auc_mean >= -self.auc_se and self.cost_mean <= self.cost_se
