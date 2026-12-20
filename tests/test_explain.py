"""Tests de l'explicabilité SHAP sur un modèle miniature et des données synthétiques.

Aucun calcul sur les données réelles : la CI reste rapide et n'utilise aucune donnée Kaggle.
"""

from collections.abc import Iterator
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from matplotlib.figure import Figure
from sklearn.pipeline import Pipeline

from src.explain import ExplanationInconsistentError, LocalExplanation, ShapExplainer
from src.modeling.train import PipelineFitting, Preprocessing
from src.plots import ShapPlots

# Nombre maximal d'arbres du pipeline à arrêt anticipé : l'arrêt doit intervenir avant
MAX_TREES = 300


@pytest.fixture(autouse=True)
def close_figures() -> Iterator[None]:
    """Ferme toutes les figures matplotlib après chaque test (pas d'accumulation en mémoire)."""
    yield
    plt.close("all")


@pytest.fixture
def early_stopped_pipeline(credit_data: tuple[pd.DataFrame, pd.Series]) -> Pipeline:
    """Pipeline ajusté comme dans le projet : fit_pipeline, avec arrêt anticipé de LightGBM."""
    X, y = credit_data
    pipeline = Pipeline(
        [
            ("pre", Preprocessing.make(scale=False, min_frequency=1)),
            ("model", LGBMClassifier(n_estimators=MAX_TREES, num_leaves=7, random_state=0, verbose=-1)),
        ]
    )
    return PipelineFitting.fit(pipeline, X, y, early_stopping_rounds=5)


def _shift_values(monkeypatch: pytest.MonkeyPatch, shift: float) -> None:
    """Décale toutes les valeurs SHAP calculées : l'additivité n'est plus respectée."""
    original = ShapExplainer._shap_values

    def shifted(self: ShapExplainer, encoded: pd.DataFrame) -> tuple[Any, Any]:
        values, base = original(self, encoded)
        return values + shift, base

    monkeypatch.setattr(ShapExplainer, "_shap_values", shifted)


def test_dimensions_coherentes(lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]) -> None:
    """Une valeur SHAP par demande et par variable encodée ; importance décroissante et complète."""
    X, _ = credit_data
    explanation = ShapExplainer(lgbm_pipeline).global_explanation(X.head(50))
    encoded = lgbm_pipeline[:-1].transform(X.head(50))
    assert explanation.values.shape == encoded.shape
    assert explanation.importance.is_monotonic_decreasing
    assert set(explanation.importance.index) == set(encoded.columns)
    assert (explanation.importance >= 0).all()


def test_additivite_avec_arret_anticipe(
    early_stopped_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Valeur de base + somme des SHAP = score brut du modèle, pour chaque demande.

    Pipeline ajusté comme dans le projet : avec arrêt anticipé, SHAP explique les best_iteration_
    arbres réellement utilisés.
    """
    X, _ = credit_data
    model = early_stopped_pipeline[-1]
    assert 0 < model.best_iteration_ < MAX_TREES
    explainer = ShapExplainer(early_stopped_pipeline)
    explanation = explainer.global_explanation(X.head(50))
    raw = model.predict_proba(early_stopped_pipeline[:-1].transform(X.head(50)), raw_score=True)
    np.testing.assert_allclose(explanation.base_value + explanation.values.sum(axis=1), raw, atol=1e-6)
    local = explainer.local_explanation(X.iloc[[5]], threshold=0.4)
    assert local.probability == pytest.approx(early_stopped_pipeline.predict_proba(X.iloc[[5]])[0, 1])


@pytest.mark.parametrize(
    "explain_sample",
    [
        pytest.param(lambda explainer, X: explainer.global_explanation(X.head(30)), id="globale"),
        pytest.param(
            lambda explainer, X: explainer.local_explanation(X.iloc[[3]], threshold=0.4), id="locale"
        ),
    ],
)
def test_explication_incoherente_avec_le_modele_refusee(
    monkeypatch: pytest.MonkeyPatch,
    lgbm_pipeline: Pipeline,
    credit_data: tuple[pd.DataFrame, pd.Series],
    explain_sample,
) -> None:
    """Des valeurs SHAP qui ne redonnent pas le score du modèle lèvent l'exception dédiée."""
    X, _ = credit_data
    _shift_values(monkeypatch, 0.5)
    with pytest.raises(ExplanationInconsistentError, match="incohérente"):
        explain_sample(ShapExplainer(lgbm_pipeline), X)


def test_explication_locale_coherente_avec_la_decision(
    lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Probabilité identique à celle du pipeline, classe conforme au seuil, sens des contributions."""
    X, _ = credit_data
    row = X.iloc[[3]]
    local = ShapExplainer(lgbm_pipeline).local_explanation(row, threshold=0.4)
    assert local.probability == pytest.approx(lgbm_pipeline.predict_proba(row)[0, 1])
    assert local.prediction == int(local.probability >= 0.4)
    top = local.top(2)
    contributions = local.contributions["contribution_shap"]
    # « augmente le risque » : les deux plus fortes contributions ; « diminue » : les deux plus faibles
    up = top.loc[top["sens"] == "augmente le risque", "contribution_shap"].tolist()
    down = top.loc[top["sens"] == "diminue le risque", "contribution_shap"].tolist()
    assert up == sorted(contributions, reverse=True)[:2]
    assert down == sorted(contributions)[:2]
    assert len(top) == 4


def test_prediction_au_seuil_exact() -> None:
    """Règle >= : une probabilité égale au seuil donne la classe 1 (refus)."""
    contributions = pd.DataFrame({"valeur": [1.0], "contribution_shap": [0.1]}, index=["x"])
    local = LocalExplanation(probability=0.4, threshold=0.4, base_value=0.0, contributions=contributions)
    assert local.prediction == 1


def test_explication_locale_refuse_plusieurs_demandes(
    lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Une explication locale porte sur exactement une demande."""
    X, _ = credit_data
    with pytest.raises(ValueError, match="une seule demande"):
        ShapExplainer(lgbm_pipeline).local_explanation(X.head(2), threshold=0.5)


def test_graphiques_figures_distinctes(
    lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Graphiques global et local produits sans recalcul SHAP, chacun dans sa propre figure :
    aucun réemploi de la figure courante de pyplot."""
    X, _ = credit_data
    explainer = ShapExplainer(lgbm_pipeline)
    sample = explainer.global_explanation(X.head(30))
    first, second = ShapPlots.beeswarm(sample, "a"), ShapPlots.beeswarm(sample, "b")
    assert first is not second
    local = explainer.local_explanation(X.iloc[[0]], 0.5)
    third, fourth = ShapPlots.waterfall(local, "c"), ShapPlots.waterfall(local, "d")
    assert third is not fourth
    # SHAP dessine dans la figure créée, sans en ouvrir d'autres
    assert all(isinstance(figure, Figure) and figure.axes for figure in (first, second, third, fourth))
    assert len(plt.get_fignums()) == 4
