"""Tests de l'explicabilité SHAP sur un modèle miniature et des données synthétiques.

Aucun calcul sur les données réelles : la CI reste rapide et n'utilise aucune donnée Kaggle.
"""

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import shap
from lightgbm import LGBMClassifier
from matplotlib.figure import Figure
from sklearn.pipeline import Pipeline

from src import explain, fingerprint
from src.explain import ExplanationInconsistentError, GlobalExplanation, LocalExplanation, ShapExplainer
from src.modeling.train import fit_pipeline, make_preprocessor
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
            ("pre", make_preprocessor(scale=False, min_frequency=1)),
            ("model", LGBMClassifier(n_estimators=MAX_TREES, num_leaves=7, random_state=0, verbose=-1)),
        ]
    )
    return fit_pipeline(pipeline, X, y, early_stopping_rounds=5)


def _shift_values(monkeypatch: pytest.MonkeyPatch, shift: float) -> None:
    """Décale toutes les valeurs SHAP calculées : l'additivité n'est plus respectée."""
    original = ShapExplainer._shap_values

    def shifted(self: ShapExplainer, encoded: pd.DataFrame) -> tuple[Any, Any]:
        values, base = original(self, encoded)
        return values + shift, base

    monkeypatch.setattr(ShapExplainer, "_shap_values", shifted)


def _cache_file(tmp_path: Path, explainer: ShapExplainer, X: pd.DataFrame) -> Path:
    """Chemin du fichier de cache des valeurs SHAP de X."""
    return tmp_path / f"shap_{explainer.cache_key(X)}.npz"


def test_dimensions_coherentes(lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]) -> None:
    """Une valeur SHAP par demande et par variable encodée ; importance décroissante et complète."""
    X, _ = credit_data
    explanation = ShapExplainer(lgbm_pipeline, cache_dir=None).global_explanation(X.head(50))
    encoded = lgbm_pipeline[:-1].transform(X.head(50))
    assert explanation.values.shape == encoded.shape
    assert explanation.importance.is_monotonic_decreasing
    assert set(explanation.importance.index) == set(encoded.columns)
    assert (explanation.importance >= 0).all()


def test_additivite_globale(lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]) -> None:
    """Valeur de base + somme des SHAP = score brut du modèle, pour chaque demande."""
    X, _ = credit_data
    explanation = ShapExplainer(lgbm_pipeline, cache_dir=None).global_explanation(X.head(50))
    raw = lgbm_pipeline[-1].predict_proba(lgbm_pipeline[:-1].transform(X.head(50)), raw_score=True)
    np.testing.assert_allclose(explanation.base_value + explanation.values.sum(axis=1), raw, atol=1e-6)


def test_additivite_avec_arret_anticipe(
    early_stopped_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Avec arrêt anticipé, SHAP explique les best_iteration_ arbres réellement utilisés."""
    X, _ = credit_data
    model = early_stopped_pipeline[-1]
    assert 0 < model.best_iteration_ < MAX_TREES
    explainer = ShapExplainer(early_stopped_pipeline, cache_dir=None)
    explanation = explainer.global_explanation(X.head(50))
    raw = model.predict_proba(early_stopped_pipeline[:-1].transform(X.head(50)), raw_score=True)
    np.testing.assert_allclose(explanation.base_value + explanation.values.sum(axis=1), raw, atol=1e-6)
    local = explainer.local_explanation(X.iloc[[5]], threshold=0.4)
    assert local.probability == pytest.approx(early_stopped_pipeline.predict_proba(X.iloc[[5]])[0, 1])


def test_additivite_globale_controlee(
    monkeypatch: pytest.MonkeyPatch, lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Des valeurs SHAP globales incohérentes avec le modèle lèvent l'exception dédiée."""
    X, _ = credit_data
    _shift_values(monkeypatch, 0.5)
    with pytest.raises(ExplanationInconsistentError, match="incohérente"):
        ShapExplainer(lgbm_pipeline, cache_dir=None).global_explanation(X.head(30))


def test_additivite_controlee_a_la_relecture_du_cache(
    tmp_path: Path, lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Un cache dont les valeurs ne correspondent plus au modèle est rejeté par le contrôle."""
    X, _ = credit_data
    explainer = ShapExplainer(lgbm_pipeline, cache_dir=tmp_path)
    explainer.global_explanation(X.head(30))
    path = _cache_file(tmp_path, explainer, X.head(30))
    with np.load(path, allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    arrays["values"] = arrays["values"] + 1.0
    with path.open("wb") as stream:
        np.savez(stream, **arrays)
    with pytest.raises(ExplanationInconsistentError):
        ShapExplainer(lgbm_pipeline, cache_dir=tmp_path).global_explanation(X.head(30))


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
    contributions = local.contributions["contribution_shap"]
    # « augmente le risque » : les deux plus fortes contributions ; « diminue » : les deux plus faibles
    up = top.loc[top["sens"] == "augmente le risque", "contribution_shap"].tolist()
    down = top.loc[top["sens"] == "diminue le risque", "contribution_shap"].tolist()
    assert up == sorted(contributions, reverse=True)[:2]
    assert down == sorted(contributions)[:2]
    assert len(top) == 4


def test_explication_locale_incoherente(
    monkeypatch: pytest.MonkeyPatch, lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Des contributions qui ne redonnent pas la probabilité du modèle lèvent l'exception dédiée."""
    X, _ = credit_data
    _shift_values(monkeypatch, 0.5)
    with pytest.raises(ExplanationInconsistentError, match="incohérente"):
        ShapExplainer(lgbm_pipeline, cache_dir=None).local_explanation(X.iloc[[3]], threshold=0.4)


def test_exception_dediee_est_une_erreur_d_execution() -> None:
    """L'incohérence SHAP/modèle n'est pas une AssertionError (désactivable avec python -O)."""
    assert issubclass(ExplanationInconsistentError, RuntimeError)
    assert not issubclass(ExplanationInconsistentError, AssertionError)


def test_prediction_au_seuil_exact() -> None:
    """Règle >= : une probabilité égale au seuil donne la classe 1 (refus)."""
    contributions = pd.DataFrame({"valeur": [1.0], "contribution_shap": [0.1]}, index=["x"])
    local = LocalExplanation(probability=0.4, threshold=0.4, base_value=0.0, contributions=contributions)
    assert local.prediction == 1


def test_explications_comparables_sans_erreur(
    lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Les dataclasses à tableaux n'ont pas d'égalité ambiguë : comparaison par identité."""
    X, _ = credit_data
    explainer = ShapExplainer(lgbm_pipeline, cache_dir=None)
    first = explainer.global_explanation(X.head(20))
    second = explainer.global_explanation(X.head(20))
    assert first == first
    assert first != second
    local = explainer.local_explanation(X.iloc[[0]], 0.5)
    assert local != explainer.local_explanation(X.iloc[[0]], 0.5)


def test_explication_locale_refuse_plusieurs_demandes(
    lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Une explication locale porte sur exactement une demande."""
    X, _ = credit_data
    with pytest.raises(ValueError, match="une seule demande"):
        ShapExplainer(lgbm_pipeline, cache_dir=None).local_explanation(X.head(2), threshold=0.5)


def test_explainer_reutilise(
    monkeypatch: pytest.MonkeyPatch, lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Le TreeExplainer est construit une seule fois pour plusieurs explications."""
    X, _ = credit_data
    calls: list[object] = []
    original = shap.TreeExplainer

    def counting(model: object) -> shap.TreeExplainer:
        calls.append(model)
        return original(model)

    monkeypatch.setattr(explain.shap, "TreeExplainer", counting)
    explainer = ShapExplainer(lgbm_pipeline, cache_dir=None)
    explainer.global_explanation(X.head(20))
    explainer.local_explanation(X.iloc[[0]], 0.5)
    explainer.local_explanation(X.iloc[[1]], 0.5)
    assert len(calls) == 1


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


def test_cle_du_code_importe_pas_du_fichier_modifie_ensuite(
    lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series], monkeypatch: pytest.MonkeyPatch
) -> None:
    """La clé décrit le code de src/explain.py chargé en mémoire, pas le fichier relu ensuite.

    La modification du fichier pendant l'exécution est simulée en remplaçant la lecture du
    code source : la clé ne change pas, et l'empreinte figée est celle du fichier importé.
    """
    X, _ = credit_data
    explainer = ShapExplainer(lgbm_pipeline)
    before = explainer.cache_key(X.head(30))
    monkeypatch.setattr(fingerprint.inspect, "getsource", lambda module: "code_modifie = 1\n")
    assert explainer.cache_key(X.head(30)) == before
    imported_source = Path(explain.__file__).read_text(encoding="utf-8")
    assert fingerprint.CodeFingerprint.of_source(imported_source) == explain.CODE_FINGERPRINT


def test_cache_invalide_quand_le_modele_change(
    tmp_path: Path,
    lgbm_pipeline: Pipeline,
    early_stopped_pipeline: Pipeline,
    credit_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Mêmes données, autre pipeline ajusté : autre clé, valeurs recalculées pour ce modèle."""
    X, _ = credit_data
    first = ShapExplainer(lgbm_pipeline, cache_dir=tmp_path)
    other = ShapExplainer(early_stopped_pipeline, cache_dir=tmp_path)
    assert first.cache_key(X.head(30)) != other.cache_key(X.head(30))
    first.global_explanation(X.head(30))
    assert not other.global_explanation(X.head(30)).from_cache
    assert len(list(tmp_path.glob("shap_*.npz"))) == 2


def test_cache_avec_index_non_numerique(
    tmp_path: Path, lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Un index de chaînes est relu sans pickle : le second appel provient bien du cache."""
    X, _ = credit_data
    sample = X.head(30).set_axis([f"demande_{i}" for i in range(30)], axis="index")
    ShapExplainer(lgbm_pipeline, cache_dir=tmp_path).global_explanation(sample)
    second = ShapExplainer(lgbm_pipeline, cache_dir=tmp_path).global_explanation(sample)
    assert second.from_cache
    assert list(second.data.index) == list(sample.index)


def test_cache_corrompu_recalcule(
    tmp_path: Path, lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Un fichier de cache illisible est ignoré : les valeurs sont recalculées."""
    X, _ = credit_data
    explainer = ShapExplainer(lgbm_pipeline, cache_dir=tmp_path)
    _cache_file(tmp_path, explainer, X.head(30)).write_bytes(b"corrompu")
    assert not explainer.global_explanation(X.head(30)).from_cache


def test_cache_tronque_recalcule(
    tmp_path: Path, lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Une archive .npz réellement tronquée de moitié est ignorée : les valeurs sont recalculées."""
    X, _ = credit_data
    explainer = ShapExplainer(lgbm_pipeline, cache_dir=tmp_path)
    expected = explainer.global_explanation(X.head(30))
    path = _cache_file(tmp_path, explainer, X.head(30))
    content = path.read_bytes()
    path.write_bytes(content[: len(content) // 2])
    result = ShapExplainer(lgbm_pipeline, cache_dir=tmp_path).global_explanation(X.head(30))
    assert not result.from_cache
    np.testing.assert_array_equal(result.values, expected.values)


def test_ecriture_impossible_conserve_le_resultat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lgbm_pipeline: Pipeline,
    credit_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Un cache verrouillé (os.replace refusé) ne fait pas perdre les valeurs calculées."""
    X, _ = credit_data

    def refuse(source: object, destination: object) -> None:
        raise PermissionError(13, "Accès refusé")

    monkeypatch.setattr(os, "replace", refuse)
    result = ShapExplainer(lgbm_pipeline, cache_dir=tmp_path).global_explanation(X.head(30))
    assert isinstance(result, GlobalExplanation)
    assert result.values.shape[0] == 30
    assert not list(tmp_path.glob("shap_*"))  # ni cache ni fichier temporaire résiduel


def test_graphiques(lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]) -> None:
    """Les graphiques global et local sont produits sans recalcul SHAP."""
    X, _ = credit_data
    explainer = ShapExplainer(lgbm_pipeline, cache_dir=None)
    assert isinstance(ShapPlots.beeswarm(explainer.global_explanation(X.head(30)), "global"), Figure)
    assert isinstance(ShapPlots.waterfall(explainer.local_explanation(X.iloc[[0]], 0.5), "local"), Figure)


def test_graphiques_figures_distinctes(
    lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Chaque appel crée sa propre figure : aucun réemploi de la figure courante de pyplot."""
    X, _ = credit_data
    explainer = ShapExplainer(lgbm_pipeline, cache_dir=None)
    sample = explainer.global_explanation(X.head(30))
    first, second = ShapPlots.beeswarm(sample, "a"), ShapPlots.beeswarm(sample, "b")
    assert first is not second
    local = explainer.local_explanation(X.iloc[[0]], 0.5)
    third, fourth = ShapPlots.waterfall(local, "c"), ShapPlots.waterfall(local, "d")
    assert third is not fourth
    # SHAP dessine dans la figure créée, sans en ouvrir d'autres
    assert all(figure.axes for figure in (first, second, third, fourth))
    assert len(plt.get_fignums()) == 4
