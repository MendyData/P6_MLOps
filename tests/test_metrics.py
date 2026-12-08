"""Tests des métriques d'évaluation : chaque valeur comparée à un calcul fait à la main.

Ces tests vérifient la justesse des calculs, pas un niveau de performance : aucun seuil de
qualité de modèle n'est imposé ici.
"""

import warnings

import numpy as np
import pytest

from src.config import COST_FN, COST_FP
from src.modeling.train import BusinessCost, ScoreEvaluator

# 6 demandes : 2 en défaut (TARGET = 1), 4 sans difficulté
Y_TRUE = np.array([1, 1, 0, 0, 0, 0])
PROBA = np.array([0.9, 0.3, 0.6, 0.2, 0.1, 0.4])
THRESHOLD = 0.5
# Au seuil 0,5 : prédits 1 = {0,9 ; 0,6} -> TP = 1, FN = 1 (0,3), FP = 1 (0,6), TN = 3


def test_couts_par_defaut_fn_10_fp_1() -> None:
    """Hypothèse métier du projet : un FN coûte 10, un FP coûte 1 (valeurs figées par conftest.py)."""
    assert (COST_FN, COST_FP) == (10.0, 1.0)
    assert (BusinessCost().cost_fn, BusinessCost().cost_fp) == (COST_FN, COST_FP)


def test_evaluate_matrice_de_confusion_et_cout() -> None:
    """FN, FP, TN, TP et coût = 10 x FN + 1 x FP, total et moyen."""
    metrics = ScoreEvaluator(BusinessCost(cost_fn=10, cost_fp=1)).evaluate(Y_TRUE, PROBA, THRESHOLD)
    assert (metrics["tp"], metrics["fn"], metrics["fp"], metrics["tn"]) == (1, 1, 1, 3)
    assert metrics["cost_total"] == 11.0
    assert metrics["cost_mean"] == pytest.approx(11 / 6)


def test_evaluate_couts_non_par_defaut() -> None:
    """Coûts FN = 5 et FP = 2 transmis : coût = 5 x FN + 2 x FP exactement (1 FN, 1 FP -> 7)."""
    metrics = ScoreEvaluator(BusinessCost(cost_fn=5, cost_fp=2)).evaluate(Y_TRUE, PROBA, THRESHOLD)
    assert metrics["cost_total"] == 5 * metrics["fn"] + 2 * metrics["fp"] == 7.0
    assert metrics["cost_mean"] == pytest.approx(7 / 6)


def test_evaluate_metriques_de_decision() -> None:
    """Précision, rappel, F1 et accuracy au seuil, calculés à la main."""
    metrics = ScoreEvaluator().evaluate(Y_TRUE, PROBA, THRESHOLD)
    assert metrics["precision"] == pytest.approx(1 / 2)  # TP / (TP + FP)
    assert metrics["recall"] == pytest.approx(1 / 2)  # TP / (TP + FN)
    assert metrics["f1"] == pytest.approx(1 / 2)
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["threshold"] == THRESHOLD


def test_evaluate_lecture_metier_de_la_decision() -> None:
    """Taux de refus et taux de difficultés parmi les demandes acceptées, calculés à la main."""
    metrics = ScoreEvaluator().evaluate(Y_TRUE, PROBA, THRESHOLD)
    # Refusées (p >= 0,5) : 0,9 et 0,6 -> 2 / 6 ; acceptées : 0,3 (défaut), 0,2, 0,1, 0,4 -> 1 / 4
    assert metrics["refusal_rate"] == pytest.approx(2 / 6)
    assert metrics["accepted_default_rate"] == pytest.approx(1 / 4)


def test_evaluate_taux_de_defaut_des_acceptes_indefini_si_tout_est_refuse() -> None:
    """Seuil nul : toutes les demandes sont refusées, le taux des acceptées n'est pas défini."""
    metrics = ScoreEvaluator().evaluate(Y_TRUE, PROBA, threshold=0.0)
    assert metrics["refusal_rate"] == 1.0
    assert np.isnan(metrics["accepted_default_rate"])


def test_evaluate_metriques_de_classement_et_probabilites() -> None:
    """ROC-AUC (paires bien ordonnées), PR-AUC et score de Brier, calculés à la main."""
    metrics = ScoreEvaluator().evaluate(Y_TRUE, PROBA, THRESHOLD)
    # 8 paires (défaut, non-défaut) : 0,9 bat les 4 ; 0,3 bat 0,2 et 0,1 -> 6 / 8
    assert metrics["roc_auc"] == pytest.approx(6 / 8)
    # Précision moyenne : rang 1 (0,9) précision 1 ; rang 4 (0,3) précision 2/4 -> (1 + 0,5) / 2
    assert metrics["pr_auc"] == pytest.approx(0.75)
    assert metrics["brier"] == pytest.approx(np.mean((PROBA - Y_TRUE) ** 2))
    assert 0.0 < metrics["log_loss"] < np.inf


def test_seuil_inclusif() -> None:
    """Probabilité égale au seuil : la demande est classée 1 (refus), conformément à la règle."""
    metrics = ScoreEvaluator().evaluate(np.array([1, 0]), np.array([0.5, 0.2]), threshold=0.5)
    assert (metrics["tp"], metrics["fn"]) == (1, 0)


def test_meilleur_seuil_minimise_le_cout_sur_une_grille() -> None:
    """Le seuil retenu a un coût inférieur ou égal à celui de tout autre seuil de la grille."""
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 2, 300)
    proba = np.clip(y_true * 0.3 + rng.random(300) * 0.7, 0, 1)
    threshold, cost_mean = BusinessCost().best_threshold(y_true, proba)
    for other in np.linspace(0.05, 0.95, 19):
        assert cost_mean <= BusinessCost().compute(y_true, (proba >= other).astype(int))["cost_mean"] + 1e-12
    assert cost_mean == pytest.approx(
        BusinessCost().compute(y_true, (proba >= threshold).astype(int))["cost_mean"]
    )


def test_politique_triviale_avec_les_couts_du_projet() -> None:
    """Taux de défaut 8 % : tout accepter coûte 0,8, tout refuser 0,92 -> référence 0,8."""
    y_true = np.array([1] * 8 + [0] * 92)
    assert BusinessCost().trivial_policy_cost(y_true) == pytest.approx(0.8)


# Probabilités invalides : NaN (prédiction manquante) ou valeur hors de [0, 1]
INVALID_PROBA = [
    pytest.param(np.array([np.nan, 0.3, 0.6, 0.2]), id="nan"),
    pytest.param(np.array([1.2, 0.3, 0.6, 0.2]), id="superieure_a_1"),
    pytest.param(np.array([0.9, -0.1, 0.6, 0.2]), id="negative"),
]
Y_INVALID = np.array([1, 1, 0, 0])


@pytest.mark.parametrize("proba", INVALID_PROBA)
def test_cost_curve_refuse_les_probabilites_invalides(proba: np.ndarray) -> None:
    """Un positif NaN ne serait jamais compté en FN : le coût serait faux sans alerte."""
    with pytest.raises(ValueError, match="probabilit"):
        BusinessCost().curve(Y_INVALID, proba)


@pytest.mark.parametrize("proba", INVALID_PROBA)
def test_best_threshold_refuse_les_probabilites_invalides(proba: np.ndarray) -> None:
    """Le seuil choisi sur des probabilités invalides serait faux : erreur explicite."""
    with pytest.raises(ValueError, match="probabilit"):
        BusinessCost().best_threshold(Y_INVALID, proba)


@pytest.mark.parametrize("proba", INVALID_PROBA)
def test_evaluate_refuse_les_probabilites_invalides(proba: np.ndarray) -> None:
    """Métriques calculées sur des probabilités invalides : erreur explicite."""
    with pytest.raises(ValueError, match="probabilit"):
        ScoreEvaluator().evaluate(Y_INVALID, proba, THRESHOLD)


@pytest.mark.parametrize("label", [0, 1])
def test_evaluate_refuse_une_seule_classe(label: int) -> None:
    """Jeu sans défaut (ou sans non-défaut) : AUC et log loss indéfinies, erreur lisible."""
    with pytest.raises(ValueError, match="une seule classe"):
        ScoreEvaluator().evaluate(np.full(4, label), np.array([0.9, 0.3, 0.6, 0.2]), THRESHOLD)


@pytest.mark.parametrize("label", [0, 1])
def test_best_threshold_refuse_une_seule_classe(label: int) -> None:
    """Sans les deux classes, le seuil optimal est dégénéré (0 ou 1) : erreur lisible."""
    with pytest.raises(ValueError, match="une seule classe"):
        BusinessCost().best_threshold(np.full(4, label), np.array([0.9, 0.3, 0.6, 0.2]))


def test_evaluate_sans_prediction_positive_ne_previent_pas() -> None:
    """Aucune demande prédite 1 : précision, rappel et F1 valent 0, sans avertissement sklearn."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        metrics = ScoreEvaluator().evaluate(Y_TRUE, PROBA, threshold=0.95)
    assert (metrics["precision"], metrics["recall"], metrics["f1"]) == (0.0, 0.0, 0.0)
