"""Tests de fonctionnement : coût métier, choix du seuil et enveloppe du modèle servi.

Exécution depuis la racine du projet : uv run pytest
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.modeling.predict import CreditScoringModel
from src.modeling.train import (
    THRESHOLDS,
    best_threshold,
    business_cost,
    cost_curve,
    make_preprocessor,
    trivial_policy_cost,
)


def test_business_cost_counts_fn_and_fp():
    # 1 FN (vrai 1 prédit 0) et 2 FP (vrais 0 prédits 1) -> 10 x 1 + 1 x 2 = 12
    y_true = [1, 1, 0, 0, 0]
    y_pred = [0, 1, 1, 1, 0]
    cost = business_cost(y_true, y_pred, cost_fn=10, cost_fp=1)
    assert (cost["fn"], cost["fp"]) == (1, 2)
    assert cost["cost_total"] == 12
    assert cost["cost_mean"] == pytest.approx(12 / 5)


def test_cost_curve_matches_business_cost():
    # La version vectorisée doit donner le même coût que la matrice de confusion
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 500)
    proba = rng.random(500)
    curve = cost_curve(y_true, proba, thresholds=np.array([0.2, 0.5, 0.8]))
    for _, row in curve.iterrows():
        expected = business_cost(y_true, (proba >= row["threshold"]).astype(int))
        assert row["cost_total"] == expected["cost_total"]


def test_cost_curve_with_non_default_costs_matches_business_cost():
    # Coûts différents de 10 et 1 : la courbe vectorisée doit suivre les coûts transmis
    rng = np.random.default_rng(2)
    y_true = rng.integers(0, 2, 300)
    proba = rng.random(300)
    curve = cost_curve(y_true, proba, cost_fn=3, cost_fp=2)
    for _, row in curve.iterrows():
        expected = business_cost(y_true, (proba >= row["threshold"]).astype(int), cost_fn=3, cost_fp=2)
        assert row["cost_total"] == expected["cost_total"]
        assert row["cost_total"] == 3 * expected["fn"] + 2 * expected["fp"]


def test_cost_curve_matches_business_cost_with_ties_on_full_grid():
    # Probabilités arrondies à 2 décimales : beaucoup sont exactement égales à un seuil de la
    # grille ; la règle « 1 si p >= seuil » doit être appliquée de la même façon des deux côtés
    rng = np.random.default_rng(3)
    y_true = rng.integers(0, 2, 1_000)
    proba = np.round(rng.random(1_000), 2)
    curve = cost_curve(y_true, proba)
    assert np.isin(proba, THRESHOLDS).mean() > 0.9  # ex aequo effectivement présents
    for _, row in curve.iterrows():
        expected = business_cost(y_true, (proba >= row["threshold"]).astype(int))
        assert (row["fn"], row["fp"], row["cost_total"]) == (
            expected["fn"],
            expected["fp"],
            expected["cost_total"],
        )


def test_thresholds_grid_is_read_only():
    # Valeur par défaut partagée par tous les appels : une écriture la modifierait partout
    with pytest.raises(ValueError, match="read-only"):
        THRESHOLDS[0] = 0.9


def test_cost_curve_probability_equal_to_threshold_is_refused():
    # Deux probabilités 0,5 : au seuil 0,5 les deux sont refusées (1 FP),
    # au seuil 0,505 les deux sont acceptées (1 FN)
    curve = cost_curve(np.array([1, 0]), np.array([0.5, 0.5]), thresholds=np.array([0.5, 0.505]))
    assert curve[["fn", "fp"]].to_numpy().tolist() == [[0, 1], [1, 0]]


def test_best_threshold_follows_cost_ratio():
    # Plus un faux négatif coûte cher, plus le seuil optimal est bas.
    # Défauts à 0,3 et 0,8 ; non-défauts à 0,1, 0,4, 0,5 et 0,6.
    # FN à 2 : refuser seulement 0,8 (seuil 0,605) coûte 1 FN x 2 = 2, contre 3 FP = 3 pour
    # refuser aussi 0,3 (seuil 0,105). FN à 20 : le seuil 0,105 (3 FP = 3) bat 1 FN = 20.
    y_true = np.array([1, 1, 0, 0, 0, 0])
    proba = np.array([0.3, 0.8, 0.1, 0.4, 0.5, 0.6])
    low_cost_threshold, _ = best_threshold(y_true, proba, cost_fn=2, cost_fp=1)
    high_cost_threshold, _ = best_threshold(y_true, proba, cost_fn=20, cost_fp=1)
    assert high_cost_threshold < low_cost_threshold
    assert (high_cost_threshold, low_cost_threshold) == pytest.approx((0.105, 0.605))


@pytest.fixture
def scoring_model():
    X = pd.DataFrame(
        {"AMT_CREDIT": [1.0, 2.0, 3.0, 4.0], "NAME_CONTRACT_TYPE": ["Cash", "Cash", "Rev", np.nan]}
    )
    y = pd.Series([0, 1, 0, 1])
    pipeline = Pipeline(
        [
            ("pre", make_preprocessor(scale=False, min_frequency=1)),
            ("model", DummyClassifier(strategy="prior")),
        ]
    ).fit(X, y)
    return CreditScoringModel(pipeline, threshold=0.5, feature_dtypes=X.dtypes), X


def test_model_applies_threshold(scoring_model):
    model, X = scoring_model
    output = model.predict(None, X)
    assert list(output.columns) == ["probability", "prediction", "threshold"]
    assert (output["prediction"] == (output["probability"] >= 0.5).astype(int)).all()


def test_model_reorders_columns_and_rejects_missing(scoring_model):
    model, X = scoring_model
    pd.testing.assert_frame_equal(model.predict(None, X[X.columns[::-1]]), model.predict(None, X))
    with pytest.raises(ValueError, match="Variables manquantes"):
        model.predict(None, X.drop(columns="AMT_CREDIT"))


def test_model_treats_none_as_missing(scoring_model):
    # Une requête JSON d'un seul client arrive avec None dans une variable qualitative vide :
    # le score doit être celui d'une valeur manquante (NaN), comme à l'entraînement.
    model, X = scoring_model
    row_nan = X.iloc[[3]]
    row_none = row_nan.astype(object).where(row_nan.notna(), None)
    assert row_none["NAME_CONTRACT_TYPE"].iloc[0] is None
    pd.testing.assert_frame_equal(model.predict(None, row_none), model.predict(None, row_nan))
    encoded_nan = model.pipeline[:-1].transform(row_nan.astype(model.feature_dtypes))
    encoded_none = model.pipeline[:-1].transform(row_none.astype(model.feature_dtypes))
    pd.testing.assert_frame_equal(encoded_none, encoded_nan)


def test_trivial_policy_cost_is_cheapest_of_accept_all_and_refuse_all():
    # 8 % de défauts, FN = 10, FP = 1 : tout accepter coûte 0,8, tout refuser 0,92
    y = np.array([1] * 8 + [0] * 92)
    assert trivial_policy_cost(y, cost_fn=10, cost_fp=1) == pytest.approx(0.8)
    # Défauts majoritaires : tout refuser devient la politique la moins coûteuse
    assert trivial_policy_cost(np.array([1] * 60 + [0] * 40), cost_fn=10, cost_fp=1) == pytest.approx(0.4)
