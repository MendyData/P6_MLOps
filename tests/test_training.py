"""Tests anti-fuite de la validation croisée : rééchantillonnage et ajustement par pli.

Exécution depuis la racine du projet : uv run pytest tests/test_training.py
"""

import pickle
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.modeling import train
from src.modeling.train import (
    FORBIDDEN_FEATURES,
    BusinessCost,
    CrossValidation,
    CVResult,
    PairedComparison,
    PipelineFitting,
    Preprocessing,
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
    return Pipeline([("pre", Preprocessing.make(scale=True)), ("model", LogisticRegression())])


def test_undersample_equilibre_sans_doublon(data) -> None:
    """Sous-échantillonnage 1:1, tous les défauts gardés, aucune ligne dupliquée."""
    X, y = data
    X_res, y_res = CrossValidation.undersample(X, y)
    assert y_res.sum() == y.sum() == len(y_res) / 2
    assert X_res.index.is_unique and X_res.index.isin(X.index).all()


def test_aucune_ligne_de_validation_dans_l_apprentissage(data, monkeypatch: pytest.MonkeyPatch) -> None:
    """Chaque pipeline est ajusté sur son seul pli d'entraînement, rééchantillonné ou non."""
    X, y = data
    folds = CrossValidation.make_folds(y, n_splits=3)
    seen: list[pd.Index] = []
    original = train.PipelineFitting.fit

    def spy(pipe, X_fit, y_fit, *args, **kwargs):
        seen.append(X_fit.index)
        return original(pipe, X_fit, y_fit, *args, **kwargs)

    monkeypatch.setattr(train.PipelineFitting, "fit", staticmethod(spy))
    CrossValidation.out_of_fold(pipeline(), X, y, folds, resample=True)
    assert len(seen) == len(folds)
    for fitted_on, (train_idx, valid_idx) in zip(seen, folds, strict=True):
        assert fitted_on.isin(X.index[train_idx]).all()
        assert not fitted_on.isin(X.index[valid_idx]).any()


def test_chaque_demande_a_une_prediction_out_of_fold(data) -> None:
    """Les plis couvrent tout le jeu : une probabilité OOF par demande, une AUC par pli."""
    X, y = data
    folds = CrossValidation.make_folds(y, n_splits=3)
    result = CrossValidation.out_of_fold(pipeline(), X, y, folds)
    assert not np.isnan(result.oof).any()
    assert ((result.oof >= 0) & (result.oof <= 1)).all()
    assert len(result.fold_auc) == len(result.fold_train_auc) == 3
    # Les positions de validation enregistrées sont celles des plis reçus
    for recorded, (_, valid_idx) in zip(result.valid_indices, folds, strict=True):
        np.testing.assert_array_equal(recorded, valid_idx)


def test_validation_croisee_reproductible(credit_data: tuple[pd.DataFrame, pd.Series]) -> None:
    """Mêmes données, mêmes plis, même pipeline : prédictions out-of-fold identiques (LightGBM)."""
    from lightgbm import LGBMClassifier

    X, y = credit_data
    folds = CrossValidation.make_folds(y, n_splits=3)
    model = Pipeline(
        [
            ("pre", Preprocessing.make(scale=False, min_frequency=1)),
            # deterministic=True : mêmes réglages que le modèle du projet, résultat stable entre
            # machines et nombres de threads, pas seulement entre deux appels successifs
            (
                "model",
                LGBMClassifier(n_estimators=30, random_state=0, deterministic=True, verbose=-1),
            ),
        ]
    )
    first = CrossValidation.out_of_fold(model, X, y, folds, resample=True, train_auc_sample=100)
    second = CrossValidation.out_of_fold(model, X, y, folds, resample=True, train_auc_sample=100)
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
    folds = CrossValidation.make_folds(y, n_splits=3)
    calls: list[tuple[pd.Index, pd.Index]] = []
    original_fit = LGBMClassifier.fit

    def spy(self, X_fit, y_fit, *args, **kwargs):
        calls.append((X_fit.index, kwargs["eval_X"].index))
        return original_fit(self, X_fit, y_fit, *args, **kwargs)

    monkeypatch.setattr(LGBMClassifier, "fit", spy)
    model = Pipeline(
        [
            ("pre", Preprocessing.make(scale=False, min_frequency=1)),
            ("model", LGBMClassifier(n_estimators=30, random_state=0, verbose=-1)),
        ]
    )
    result = CrossValidation.out_of_fold(model, X, y, folds, resample=resample, train_auc_sample=100)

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
    return Pipeline([("pre", Preprocessing.make(scale=False)), ("model", model)])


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
    model = PipelineFitting.fit(lightgbm_pipeline(), X, y, early_stopping_rounds=rounds)[-1]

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
    model = PipelineFitting.fit(lightgbm_pipeline(metric="binary_logloss"), X, y, early_stopping_rounds=50)[
        -1
    ]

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
        PipelineFitting.fit(pipeline, X, y, early_stopping_rounds=50)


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
    model = PipelineFitting.fit(lightgbm_pipeline(), X, y)[-1]

    assert applied.pop("first_metric_only") is True
    assert PipelineFitting.early_stopping_params() == {
        **applied,
        "early_stopping_metric": next(iter(next(iter(model.evals_result_.values())))),
    }


def test_plis_stratifies_respectent_le_desequilibre(data) -> None:
    """Chaque pli de validation garde le taux de défaut global (10 %) à une demande près."""
    _, y = data
    for _, valid_idx in CrossValidation.make_folds(y, n_splits=5):
        assert abs(y.iloc[valid_idx].sum() - 0.1 * len(valid_idx)) <= 1


@pytest.mark.parametrize("column", FORBIDDEN_FEATURES)
def test_entrainement_refuse_la_cible_et_l_identifiant(data, column: str) -> None:
    """TARGET ou SK_ID_CURR parmi les variables : l'entraînement s'arrête (fuite ou identifiant)."""
    X, y = data
    with pytest.raises(ValueError, match="interdites"):
        PipelineFitting.fit(pipeline(), X.assign(**{column: y}), y)


def test_auc_entrainement_avec_index_duplique(data) -> None:
    """Index dupliqué : l'échantillon de l'AUC d'entraînement est tiré par position, pas par étiquette.

    Un alignement par étiquette renverrait plusieurs cibles par ligne échantillonnée.
    """
    X, y = data
    duplicated = np.repeat(np.arange(len(X) // 2), 2)
    X_dup, y_dup = X.set_axis(duplicated), y.set_axis(duplicated)
    folds = CrossValidation.make_folds(y_dup, n_splits=3)
    result = CrossValidation.out_of_fold(pipeline(), X_dup, y_dup, folds, train_auc_sample=100)
    reference = CrossValidation.out_of_fold(pipeline(), X, y, folds, train_auc_sample=100)
    # Même tirage par position : l'index n'a aucune influence sur les résultats
    assert result.fold_train_auc == reference.fold_train_auc
    np.testing.assert_array_equal(result.oof, reference.oof)


def test_plis_incomplets_leve_une_erreur(data) -> None:
    """Des plis qui ne couvrent pas toutes les demandes laissent des OOF NaN : erreur explicite."""
    X, y = data
    folds = CrossValidation.make_folds(y, n_splits=3)
    first_train, first_valid = folds[0]
    # Deux demandes retirées du premier pli de validation : elles n'ont plus de prédiction OOF
    incomplete = [(first_train, first_valid[2:]), *folds[1:]]
    with pytest.raises(ValueError, match="out-of-fold"):
        CrossValidation.out_of_fold(pipeline(), X, y, incomplete)


# --- Résumé d'une validation croisée et comparaison appariée ------------------------------
# 8 demandes, 2 plis de 4 : pli A = positions 0 à 3, pli B = positions 4 à 7
Y_PAIRED = np.array([1, 0, 0, 0, 1, 0, 0, 0])
FOLD_A, FOLD_B = np.arange(0, 4), np.arange(4, 8)


def _cv_result(oof: list[float], fold_auc: list[float]) -> CVResult:
    """Résultat de validation croisée construit à la main sur les deux plis A et B."""
    return CVResult(
        oof=np.asarray(oof, dtype=np.float64),
        fold_auc=fold_auc,
        fold_train_auc=[0.9, 0.9],
        valid_indices=[FOLD_A, FOLD_B],
        fit_seconds=1.5,
    )


def test_couts_par_pli_au_seuil_optimal_global() -> None:
    """Chaque pli est évalué au seuil qui minimise le coût OOF de l'ensemble."""
    # Seuil optimal : 0,305, premier seuil qui refuse les deux défauts (0,6 et 0,7) avec un seul
    # bon client refusé (0,65, inséparable) : coût 1 sur le pli A, 0 sur le pli B
    result = _cv_result([0.6, 0.65, 0.1, 0.2, 0.7, 0.1, 0.2, 0.3], [0.8, 0.9])
    expected = [
        BusinessCost().compute(Y_PAIRED[FOLD_A], np.array([1, 1, 0, 0]))["cost_mean"],
        BusinessCost().compute(Y_PAIRED[FOLD_B], np.array([1, 0, 0, 0]))["cost_mean"],
    ]
    np.testing.assert_allclose(result.fold_costs(Y_PAIRED), expected)


def test_resume_de_la_validation_croisee() -> None:
    """Métriques OOF au seuil optimal, dispersion de l'AUC et du coût entre plis, durée."""
    result = _cv_result([0.6, 0.65, 0.1, 0.2, 0.7, 0.1, 0.2, 0.3], [0.8, 0.9])
    summary = result.summary(Y_PAIRED)
    fold_costs = result.fold_costs(Y_PAIRED)
    assert summary["cv_auc_mean"] == pytest.approx(0.85)
    assert summary["cv_auc_std"] == pytest.approx(np.std([0.8, 0.9], ddof=1))
    assert summary["cv_cost_std"] == pytest.approx(np.std(fold_costs, ddof=1))
    assert summary["cv_cost_se"] == pytest.approx(np.std(fold_costs, ddof=1) / np.sqrt(2))
    assert summary["train_auc_mean"] == pytest.approx(0.9)
    assert summary["fit_seconds"] == 1.5
    assert summary["cost_mean"] == pytest.approx(np.mean(fold_costs))
    assert "best_iteration_mean" not in summary  # aucun modèle LightGBM


def test_resume_avec_nombre_d_arbres_lightgbm() -> None:
    """Le nombre moyen d'arbres retenus par l'arrêt anticipé figure dans le résumé."""
    result = _cv_result([0.6, 0.65, 0.1, 0.2, 0.7, 0.1, 0.2, 0.3], [0.8, 0.9])
    result.best_iterations = [100, 300]
    assert result.summary(Y_PAIRED)["best_iteration_mean"] == 200.0


@pytest.mark.parametrize("length", [7, 9])
def test_resultat_refuse_des_etiquettes_de_longueur_differente(length: int) -> None:
    """Étiquettes d'un autre jeu que les probabilités OOF : erreur explicite, pas de coût faux."""
    result = _cv_result([0.6, 0.65, 0.1, 0.2, 0.7, 0.1, 0.2, 0.3], [0.8, 0.9])
    labels = np.resize(Y_PAIRED, length)
    with pytest.raises(ValueError, match="longueurs"):
        result.fold_costs(labels)
    with pytest.raises(ValueError, match="longueurs"):
        result.summary(labels)


def test_comparaison_appariee_pli_par_pli() -> None:
    """Écarts variante moins référence calculés pli par pli, moyenne et erreur-type."""
    reference = _cv_result([0.6, 0.65, 0.1, 0.2, 0.7, 0.1, 0.2, 0.3], [0.80, 0.90])
    variant = _cv_result([0.6, 0.65, 0.1, 0.2, 0.7, 0.1, 0.2, 0.3], [0.78, 0.86])
    comparison = PairedComparison.between(reference, variant, Y_PAIRED)
    np.testing.assert_allclose(comparison.delta_auc, [-0.02, -0.04])
    assert comparison.auc_mean == pytest.approx(-0.03)
    assert comparison.auc_se == pytest.approx(np.std([-0.02, -0.04], ddof=1) / np.sqrt(2))
    np.testing.assert_allclose(comparison.delta_cost, [0.0, 0.0])


def test_ecart_sous_le_bruit_retient_la_variante_simple() -> None:
    """Perte d'AUC inférieure à une erreur-type, coût inchangé : écart dans le bruit."""
    reference = _cv_result([0.6, 0.65, 0.1, 0.2, 0.7, 0.1, 0.2, 0.3], [0.80, 0.90])
    variant = _cv_result([0.6, 0.65, 0.1, 0.2, 0.7, 0.1, 0.2, 0.3], [0.81, 0.88])
    assert PairedComparison.between(reference, variant, Y_PAIRED).within_noise()


def test_perte_reguliere_au_dela_du_bruit() -> None:
    """Perte d'AUC sur chaque pli, plus grande que sa dispersion : écart réel."""
    reference = _cv_result([0.6, 0.65, 0.1, 0.2, 0.7, 0.1, 0.2, 0.3], [0.80, 0.90])
    variant = _cv_result([0.6, 0.65, 0.1, 0.2, 0.7, 0.1, 0.2, 0.3], [0.78, 0.87])
    assert not PairedComparison.between(reference, variant, Y_PAIRED).within_noise()


def test_hausse_de_cout_au_dela_du_bruit() -> None:
    """Même AUC déclarée, mais la variante sépare moins bien les défauts : coût en hausse par pli."""
    reference = _cv_result([0.6, 0.65, 0.1, 0.2, 0.7, 0.1, 0.2, 0.3], [0.80, 0.90])
    # Défauts noyés parmi les bons clients : les refuser oblige à refuser 2 bons clients par pli
    variant = _cv_result([0.2, 0.55, 0.1, 0.3, 0.2, 0.1, 0.25, 0.3], [0.80, 0.90])
    comparison = PairedComparison.between(reference, variant, Y_PAIRED)
    assert comparison.cost_mean > comparison.cost_se
    assert not comparison.within_noise()


def test_comparaison_refuse_des_plis_differents() -> None:
    """Deux validations croisées sur des plis différents ne se comparent pas pli par pli."""
    reference = _cv_result([0.6, 0.65, 0.1, 0.2, 0.7, 0.1, 0.2, 0.3], [0.80, 0.90])
    other = _cv_result([0.6, 0.65, 0.1, 0.2, 0.7, 0.1, 0.2, 0.3], [0.80, 0.90])
    other.valid_indices = [FOLD_B, FOLD_A]
    with pytest.raises(ValueError, match="mêmes plis"):
        PairedComparison.between(reference, other, Y_PAIRED)


def test_erreur_type_demande_deux_plis() -> None:
    """Un seul pli ne permet aucune mesure de dispersion."""
    with pytest.raises(ValueError, match="deux plis"):
        CrossValidation.standard_error([0.5])


def test_validation_croisee_porte_ses_couts(data) -> None:
    """Le résultat garde les coûts métier de la validation : seuil et coûts par pli en dépendent."""
    X, y = data
    folds = CrossValidation.make_folds(y, n_splits=3)
    cost = BusinessCost(cost_fn=5, cost_fp=2)
    result = CrossValidation.out_of_fold(pipeline(), X, y, folds, business_cost=cost)
    assert result.business_cost == cost
    assert CrossValidation.out_of_fold(pipeline(), X, y, folds).business_cost == BusinessCost()


def test_comparaison_appariee_refuse_des_couts_differents() -> None:
    """Deux validations jugées avec des coûts métier différents ne sont pas comparables."""
    reference = _cv_result([0.6, 0.65, 0.1, 0.2, 0.7, 0.1, 0.2, 0.3], [0.8, 0.9])
    other = replace(reference, business_cost=BusinessCost(cost_fn=5, cost_fp=1))
    with pytest.raises(ValueError, match="coûts métier"):
        PairedComparison.between(reference, other, Y_PAIRED)


def test_alias_du_nom_one_hot_pour_les_modeles_deja_enregistres() -> None:
    """Le modèle de la version 4 a sérialisé src.modeling.train._one_hot_name : l'alias doit rester
    au niveau du module et désigner la même fonction, sinon le retour arrière ne se recharge plus."""
    assert train._one_hot_name is Preprocessing.one_hot_name
    assert pickle.loads(pickle.dumps(Preprocessing.one_hot_name)) is Preprocessing.one_hot_name
    assert train._one_hot_name("NAME_TYPE_SUITE", "Spouse, partner") == "NAME_TYPE_SUITE_Spouse_partner"


def test_ancien_flux_pickle_du_nom_one_hot_rechargeable() -> None:
    """Flux pickle brut tel que l'ont écrit les modèles enregistrés avant le regroupement en classes
    (opcode GLOBAL vers src.modeling.train._one_hot_name) : il se recharge sur la même fonction."""
    legacy_stream = b"csrc.modeling.train\n_one_hot_name\n."
    assert pickle.loads(legacy_stream) is Preprocessing.one_hot_name
