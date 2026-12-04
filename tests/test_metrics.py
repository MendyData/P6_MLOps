"""Tests des métriques d'évaluation : chaque valeur comparée à un calcul fait à la main.

Ces tests vérifient la justesse des calculs, pas un niveau de performance : aucun seuil de
qualité de modèle n'est imposé ici.
"""

import inspect

import numpy as np
import pytest

from src.config import COST_FN, COST_FP
from src.modeling.train import best_threshold, business_cost, evaluate, trivial_policy_cost

# 6 demandes : 2 en défaut (TARGET = 1), 4 sans difficulté
Y_TRUE = np.array([1, 1, 0, 0, 0, 0])
PROBA = np.array([0.9, 0.3, 0.6, 0.2, 0.1, 0.4])
THRESHOLD = 0.5
# Au seuil 0,5 : prédits 1 = {0,9 ; 0,6} -> TP = 1, FN = 1 (0,3), FP = 1 (0,6), TN = 3


def test_couts_par_defaut_fn_10_fp_1() -> None:
    """Hypothèse métier du projet : un FN coûte 10, un FP coûte 1 (sans variable d'environnement)."""
    assert (COST_FN, COST_FP) == (10.0, 1.0)
    defaults = inspect.signature(business_cost).parameters
    assert (defaults["cost_fn"].default, defaults["cost_fp"].default) == (COST_FN, COST_FP)


def test_evaluate_matrice_de_confusion_et_cout() -> None:
    """FN, FP, TN, TP et coût = 10 x FN + 1 x FP, total et moyen."""
    metrics = evaluate(Y_TRUE, PROBA, THRESHOLD, cost_fn=10, cost_fp=1)
    assert (metrics["tp"], metrics["fn"], metrics["fp"], metrics["tn"]) == (1, 1, 1, 3)
    assert metrics["cost_total"] == 11.0
    assert metrics["cost_mean"] == pytest.approx(11 / 6)


def test_evaluate_metriques_de_decision() -> None:
    """Précision, rappel, F1 et accuracy au seuil, calculés à la main."""
    metrics = evaluate(Y_TRUE, PROBA, THRESHOLD)
    assert metrics["precision"] == pytest.approx(1 / 2)  # TP / (TP + FP)
    assert metrics["recall"] == pytest.approx(1 / 2)  # TP / (TP + FN)
    assert metrics["f1"] == pytest.approx(1 / 2)
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["threshold"] == THRESHOLD


def test_evaluate_metriques_de_classement_et_probabilites() -> None:
    """ROC-AUC (paires bien ordonnées), PR-AUC et score de Brier, calculés à la main."""
    metrics = evaluate(Y_TRUE, PROBA, THRESHOLD)
    # 8 paires (défaut, non-défaut) : 0,9 bat les 4 ; 0,3 bat 0,2 et 0,1 -> 6 / 8
    assert metrics["roc_auc"] == pytest.approx(6 / 8)
    # Précision moyenne : rang 1 (0,9) précision 1 ; rang 4 (0,3) précision 2/4 -> (1 + 0,5) / 2
    assert metrics["pr_auc"] == pytest.approx(0.75)
    assert metrics["brier"] == pytest.approx(np.mean((PROBA - Y_TRUE) ** 2))
    assert 0.0 < metrics["log_loss"] < np.inf


def test_seuil_inclusif() -> None:
    """Probabilité égale au seuil : la demande est classée 1 (refus), conformément à la règle."""
    metrics = evaluate(np.array([1, 0]), np.array([0.5, 0.2]), threshold=0.5)
    assert (metrics["tp"], metrics["fn"]) == (1, 0)


def test_meilleur_seuil_minimise_le_cout_sur_une_grille() -> None:
    """Le seuil retenu a un coût inférieur ou égal à celui de tout autre seuil de la grille."""
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 2, 300)
    proba = np.clip(y_true * 0.3 + rng.random(300) * 0.7, 0, 1)
    threshold, cost_mean = best_threshold(y_true, proba)
    for other in np.linspace(0.05, 0.95, 19):
        assert cost_mean <= business_cost(y_true, (proba >= other).astype(int))["cost_mean"] + 1e-12
    assert cost_mean == pytest.approx(business_cost(y_true, (proba >= threshold).astype(int))["cost_mean"])


def test_politique_triviale_avec_les_couts_du_projet() -> None:
    """Taux de défaut 8 % : tout accepter coûte 0,8, tout refuser 0,92 -> référence 0,8."""
    y_true = np.array([1] * 8 + [0] * 92)
    assert trivial_policy_cost(y_true) == pytest.approx(0.8)
