"""Tests anti-fuite de la validation croisée : rééchantillonnage et ajustement par pli.

Exécution depuis la racine du projet : uv run pytest tests/test_training.py
"""

import inspect

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.modeling import cv_cache, train
from src.modeling.train import (
    FORBIDDEN_FEATURES,
    cross_validate_oof,
    fit_pipeline,
    make_folds,
    make_preprocessor,
    undersample,
)


@pytest.fixture
def data() -> tuple[pd.DataFrame, pd.Series]:
    """600 demandes, 10 % de défauts, index non contigu comme après la séparation du holdout."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(600, 3)), columns=["a", "b", "c"], index=np.arange(1000, 1600))
    y = pd.Series((np.arange(600) % 10 == 0).astype(int), index=X.index)
    return X, y


def pipeline() -> Pipeline:
    """Régression logistique minimale."""
    return Pipeline([("pre", make_preprocessor(scale=True)), ("model", LogisticRegression())])


def test_undersample_equilibre_sans_doublon(data) -> None:
    """Sous-échantillonnage 1:1, tous les défauts gardés, aucune ligne dupliquée."""
    X, y = data
    X_res, y_res = undersample(X, y)
    assert y_res.sum() == y.sum() == len(y_res) / 2
    assert X_res.index.is_unique and X_res.index.isin(X.index).all()


def test_aucune_ligne_de_validation_dans_l_apprentissage(data, monkeypatch: pytest.MonkeyPatch) -> None:
    """Chaque pipeline est ajusté sur son seul pli d'entraînement, rééchantillonné ou non."""
    X, y = data
    folds = make_folds(y, n_splits=3)
    seen: list[pd.Index] = []
    original = train.fit_pipeline

    def spy(pipe, X_fit, y_fit, *args, **kwargs):
        seen.append(X_fit.index)
        return original(pipe, X_fit, y_fit, *args, **kwargs)

    monkeypatch.setattr(train, "fit_pipeline", spy)
    cross_validate_oof(pipeline(), X, y, folds, resample=True)
    assert len(seen) == len(folds)
    for fitted_on, (train_idx, valid_idx) in zip(seen, folds, strict=True):
        assert fitted_on.isin(X.index[train_idx]).all()
        assert not fitted_on.isin(X.index[valid_idx]).any()


def test_chaque_demande_a_une_prediction_out_of_fold(data) -> None:
    """Les plis couvrent tout le jeu : une probabilité OOF par demande, une AUC par pli."""
    X, y = data
    folds = make_folds(y, n_splits=3)
    result = cross_validate_oof(pipeline(), X, y, folds)
    assert not np.isnan(result.oof).any()
    assert ((result.oof >= 0) & (result.oof <= 1)).all()
    assert len(result.fold_auc) == len(result.fold_train_auc) == 3
    assert not result.from_cache


def test_validation_croisee_reproductible(credit_data: tuple[pd.DataFrame, pd.Series]) -> None:
    """Mêmes données, mêmes plis, même pipeline : prédictions out-of-fold identiques (LightGBM)."""
    from lightgbm import LGBMClassifier

    X, y = credit_data
    folds = make_folds(y, n_splits=3)
    model = Pipeline(
        [
            ("pre", make_preprocessor(scale=False, min_frequency=1)),
            ("model", LGBMClassifier(n_estimators=30, random_state=0, verbose=-1)),
        ]
    )
    first = cross_validate_oof(model, X, y, folds, resample=True, train_auc_sample=100)
    second = cross_validate_oof(model, X, y, folds, resample=True, train_auc_sample=100)
    np.testing.assert_array_equal(first.oof, second.oof)
    assert first.fold_auc == second.fold_auc and first.best_iterations == second.best_iterations


@pytest.mark.parametrize("resample", [False, True])
def test_arret_anticipe_lightgbm_sans_ligne_de_validation(
    credit_data: tuple[pd.DataFrame, pd.Series], monkeypatch: pytest.MonkeyPatch, resample: bool
) -> None:
    """LightGBM : lignes d'ajustement et d'arrêt anticipé tirées du seul pli d'entraînement.

    Le nombre d'arbres est fixé sur eval_X : une ligne du pli de validation dans eval_X
    serait une fuite, même si elle ne sert jamais à ajuster les arbres.
    """
    from lightgbm import LGBMClassifier

    X, y = credit_data
    # Index non contigu, comme après la séparation du holdout : seule l'étiquette fait foi
    X = X.set_axis(np.arange(5000, 5000 + len(X)))
    y = y.set_axis(X.index)
    folds = make_folds(y, n_splits=3)
    calls: list[tuple[pd.Index, pd.Index]] = []
    original_fit = LGBMClassifier.fit

    def spy(self, X_fit, y_fit, *args, **kwargs):
        calls.append((X_fit.index, kwargs["eval_X"].index))
        return original_fit(self, X_fit, y_fit, *args, **kwargs)

    monkeypatch.setattr(LGBMClassifier, "fit", spy)
    model = Pipeline(
        [
            ("pre", make_preprocessor(scale=False, min_frequency=1)),
            ("model", LGBMClassifier(n_estimators=30, random_state=0, verbose=-1)),
        ]
    )
    result = cross_validate_oof(model, X, y, folds, resample=resample, train_auc_sample=100)

    assert len(calls) == len(folds)
    for (fit_index, stop_index), (train_idx, valid_idx) in zip(calls, folds, strict=True):
        assert len(fit_index) > 0 and len(stop_index) > 0
        assert fit_index.isin(X.index[train_idx]).all()
        assert stop_index.isin(X.index[train_idx]).all()
        assert not fit_index.isin(X.index[valid_idx]).any()
        assert not stop_index.isin(X.index[valid_idx]).any()
        assert not fit_index.isin(stop_index).any()  # arrêt anticipé hors données d'ajustement
    assert len(result.best_iterations) == len(folds)


def test_plis_stratifies_respectent_le_desequilibre(data) -> None:
    """Chaque pli de validation garde le taux de défaut global (10 %) à une demande près."""
    _, y = data
    for _, valid_idx in make_folds(y, n_splits=5):
        assert abs(y.iloc[valid_idx].sum() - 0.1 * len(valid_idx)) <= 1


@pytest.mark.parametrize("column", FORBIDDEN_FEATURES)
def test_entrainement_refuse_la_cible_et_l_identifiant(data, column: str) -> None:
    """TARGET ou SK_ID_CURR parmi les variables : l'entraînement s'arrête (fuite ou identifiant)."""
    X, y = data
    with pytest.raises(ValueError, match="interdites"):
        fit_pipeline(pipeline(), X.assign(**{column: y}), y)


def test_taille_d_echantillon_auc_entrainement_definie_une_seule_fois() -> None:
    """Le cache et la validation croisée partagent la même constante, sans valeur recopiée."""
    assert cv_cache.DEFAULT_TRAIN_AUC_SAMPLE is train.DEFAULT_TRAIN_AUC_SAMPLE
    for function in (cross_validate_oof, cv_cache.CrossValidationCache.cross_validate):
        default = inspect.signature(function).parameters["train_auc_sample"].default
        assert default is train.DEFAULT_TRAIN_AUC_SAMPLE


def test_auc_entrainement_avec_index_duplique(data) -> None:
    """Index dupliqué : l'échantillon de l'AUC d'entraînement est tiré par position, pas par étiquette.

    Un alignement par étiquette renverrait plusieurs cibles par ligne échantillonnée.
    """
    X, y = data
    duplicated = np.repeat(np.arange(len(X) // 2), 2)
    X_dup, y_dup = X.set_axis(duplicated), y.set_axis(duplicated)
    folds = make_folds(y_dup, n_splits=3)
    result = cross_validate_oof(pipeline(), X_dup, y_dup, folds, train_auc_sample=100)
    reference = cross_validate_oof(pipeline(), X, y, folds, train_auc_sample=100)
    # Même tirage par position : l'index n'a aucune influence sur les résultats
    assert result.fold_train_auc == reference.fold_train_auc
    np.testing.assert_array_equal(result.oof, reference.oof)


def test_plis_incomplets_leve_une_erreur(data) -> None:
    """Des plis qui ne couvrent pas toutes les demandes laissent des OOF NaN : erreur explicite."""
    X, y = data
    folds = make_folds(y, n_splits=3)
    first_train, first_valid = folds[0]
    # Deux demandes retirées du premier pli de validation : elles n'ont plus de prédiction OOF
    incomplete = [(first_train, first_valid[2:]), *folds[1:]]
    with pytest.raises(ValueError, match="out-of-fold"):
        cross_validate_oof(pipeline(), X, y, incomplete)
