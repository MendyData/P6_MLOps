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


def lightgbm_pipeline(**params: object) -> Pipeline:
    """LightGBM déterministe dont le nombre d'arbres est fixé par l'arrêt anticipé."""
    from lightgbm import LGBMClassifier

    base: dict[str, object] = {
        "n_estimators": 3_000,
        "learning_rate": 0.05,
        "random_state": 0,
        "verbose": -1,
        "deterministic": True,
        "force_col_wise": True,
    }
    model = LGBMClassifier(**{**base, **params})
    return Pipeline([("pre", make_preprocessor(scale=False)), ("model", model)])


@pytest.fixture(scope="module")
def logloss_stalls_first() -> tuple[pd.DataFrame, pd.Series]:
    """20 000 demandes, environ 8 % de défauts, sans pondération des classes.

    Sur l'échantillon d'arrêt, la logloss cesse de progresser bien avant l'AUC : avec les deux
    métriques comme critère, c'est elle qui fixerait le nombre d'arbres.
    """
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(20_000, 20)), columns=[f"v{i}" for i in range(20)])
    y = pd.Series((X["v0"] + 0.3 * X["v1"] + rng.normal(size=20_000) > 2.0).astype(int))
    return X, y


def test_arret_anticipe_decide_par_la_seule_auc(logloss_stalls_first) -> None:
    """Le nombre d'arbres retenu est celui de la meilleure AUC, même si la logloss stagne avant."""
    X, y = logloss_stalls_first
    rounds = 50
    model = fit_pipeline(lightgbm_pipeline(), X, y, early_stopping_rounds=rounds)[-1]

    curves = next(iter(model.evals_result_.values()))
    auc, logloss = np.asarray(curves["auc"]), np.asarray(curves["binary_logloss"])
    # first_metric_only suit la première métrique évaluée : elle doit être l'AUC
    assert next(iter(curves)) == train.EARLY_STOPPING_METRIC
    # Scénario discriminant : la meilleure logloss précède la meilleure AUC
    assert np.argmin(logloss) < np.argmax(auc)
    assert model.best_iteration_ == np.argmax(auc) + 1
    # Arrêt déclenché par l'AUC : exactement `rounds` arbres sans amélioration après la meilleure
    assert len(auc) == model.best_iteration_ + rounds


def test_logloss_declaree_dans_le_modele_ne_decide_pas_de_l_arret(logloss_stalls_first) -> None:
    """metric="binary_logloss" dans le modèle : l'AUC reste la première métrique et décide seule."""
    X, y = logloss_stalls_first
    model = fit_pipeline(lightgbm_pipeline(metric="binary_logloss"), X, y, early_stopping_rounds=50)[-1]

    auc = np.asarray(next(iter(model.evals_result_.values()))["auc"])
    assert model.best_iteration_ == np.argmax(auc) + 1


def test_autre_metrique_avant_l_auc_refusee(logloss_stalls_first) -> None:
    """Une métrique placée avant l'AUC dans le modèle prendrait la décision d'arrêt : refus explicite.

    LightGBM ne réinsère pas l'AUC déjà présente dans metric : first_metric_only suivrait alors la
    logloss sans erreur, et le nombre d'arbres ne correspondrait plus au critère enregistré.
    """
    X, y = logloss_stalls_first
    pipeline = lightgbm_pipeline(metric=["binary_logloss", "auc"])
    with pytest.raises(ValueError, match="binary_logloss"):
        fit_pipeline(pipeline, X, y, early_stopping_rounds=50)


def test_reglages_d_arret_journalises_identiques_a_ceux_de_l_entrainement(
    logloss_stalls_first, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Les réglages enregistrés dans MLflow sont ceux que fit_pipeline applique réellement."""
    X, y = logloss_stalls_first
    applied: dict[str, object] = {}
    original_split, original_stopping = train.train_test_split, train.lgb.early_stopping

    def split_spy(*args, **kwargs):
        applied["early_stopping_fraction"] = kwargs["test_size"]
        return original_split(*args, **kwargs)

    def stopping_spy(stopping_rounds: int, **kwargs):
        applied["early_stopping_rounds"] = stopping_rounds
        applied["first_metric_only"] = kwargs.get("first_metric_only", False)
        return original_stopping(stopping_rounds, **kwargs)

    monkeypatch.setattr(train, "train_test_split", split_spy)
    monkeypatch.setattr(train.lgb, "early_stopping", stopping_spy)
    model = fit_pipeline(lightgbm_pipeline(), X, y)[-1]

    assert applied.pop("first_metric_only") is True
    assert train.early_stopping_params() == {
        **applied,
        "early_stopping_metric": next(iter(next(iter(model.evals_result_.values())))),
    }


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
