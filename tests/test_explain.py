"""Tests de l'explicabilité SHAP sur un modèle miniature et des données synthétiques.

Aucun calcul sur les données réelles : la CI reste rapide et n'utilise aucune donnée Kaggle.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from sklearn.pipeline import Pipeline

from src.explain import ShapExplainer
from src.plots import ShapPlots


def test_dimensions_coherentes(lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]) -> None:
    """Une valeur SHAP par demande et par variable encodée ; une importance par variable."""
    X, _ = credit_data
    explanation = ShapExplainer(lgbm_pipeline, cache_dir=None).global_explanation(X.head(50))
    encoded = lgbm_pipeline[:-1].transform(X.head(50))
    assert explanation.values.shape == encoded.shape
    assert list(explanation.importance.index) == sorted(
        encoded.columns, key=lambda c: -explanation.importance[c]
    )
    assert (explanation.importance >= 0).all()


def test_additivite_globale(lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]) -> None:
    """Valeur de base + somme des SHAP = score brut du modèle, pour chaque demande."""
    X, _ = credit_data
    explanation = ShapExplainer(lgbm_pipeline, cache_dir=None).global_explanation(X.head(50))
    raw = lgbm_pipeline[-1].predict_proba(lgbm_pipeline[:-1].transform(X.head(50)), raw_score=True)
    np.testing.assert_allclose(explanation.base_value + explanation.values.sum(axis=1), raw, atol=1e-6)


def test_explication_locale_coherente_avec_la_decision(
    lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Probabilité identique à celle du pipeline, classe conforme au seuil, sens des contributions."""
    X, _ = credit_data
    row = X.iloc[[3]]
    local = ShapExplainer(lgbm_pipeline, cache_dir=None).local_explanation(row, threshold=0.4)
    assert local.probability == pytest.approx(lgbm_pipeline.predict_proba(row)[0, 1])
    assert local.prediction == int(local.probability >= 0.4)
    top = local.top(2)
    # Les variables « augmente le risque » sont les deux plus fortes contributions positives
    up = top.loc[top["sens"] == "augmente le risque", "contribution_shap"].tolist()
    assert up == sorted(local.contributions["contribution_shap"], reverse=True)[:2]
    assert len(top) == 4


def test_explication_locale_refuse_plusieurs_demandes(
    lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Une explication locale porte sur exactement une demande."""
    X, _ = credit_data
    with pytest.raises(ValueError, match="une seule demande"):
        ShapExplainer(lgbm_pipeline, cache_dir=None).local_explanation(X.head(2), threshold=0.5)


def test_explainer_reutilise(lgbm_pipeline: Pipeline) -> None:
    """Le TreeExplainer est construit une fois puis réutilisé."""
    explainer = ShapExplainer(lgbm_pipeline, cache_dir=None)
    assert explainer.explainer is explainer.explainer


def test_cache_relu_puis_invalide(
    tmp_path: Path, lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Second calcul relu à l'identique ; d'autres données donnent une autre clé (recalcul)."""
    X, _ = credit_data
    explainer = ShapExplainer(lgbm_pipeline, cache_dir=tmp_path)
    first = explainer.global_explanation(X.head(40))
    second = ShapExplainer(lgbm_pipeline, cache_dir=tmp_path).global_explanation(X.head(40))
    assert not first.from_cache and second.from_cache
    np.testing.assert_array_equal(first.values, second.values)
    # Données relues avec leurs colonnes et leur index (identifiants des demandes)
    pd.testing.assert_frame_equal(first.data, second.data, check_dtype=False)
    assert explainer.cache_key(X.head(40)) != explainer.cache_key(X.head(41))
    assert len(list(tmp_path.glob("shap_*.npz"))) == 1


def test_cache_corrompu_recalcule(
    tmp_path: Path, lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Un fichier de cache illisible est ignoré : les valeurs sont recalculées."""
    X, _ = credit_data
    explainer = ShapExplainer(lgbm_pipeline, cache_dir=tmp_path)
    tmp_path.joinpath(f"shap_{explainer.cache_key(X.head(30))}.npz").write_bytes(b"corrompu")
    assert not explainer.global_explanation(X.head(30)).from_cache


def test_graphiques(lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]) -> None:
    """Les graphiques global et local sont produits sans recalcul SHAP."""
    X, _ = credit_data
    explainer = ShapExplainer(lgbm_pipeline, cache_dir=None)
    assert isinstance(ShapPlots.beeswarm(explainer.global_explanation(X.head(30)), "global"), Figure)
    assert isinstance(ShapPlots.waterfall(explainer.local_explanation(X.iloc[[0]], 0.5), "local"), Figure)
