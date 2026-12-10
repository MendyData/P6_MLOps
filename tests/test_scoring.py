"""Tests de fonctionnement : coût métier, choix du seuil et enveloppe du modèle servi.

Exécution depuis la racine du projet : uv run pytest
"""

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.modeling.predict import CreditScoringModel, SyntheticRequest
from src.modeling.train import THRESHOLDS, BusinessCost, Preprocessing


def test_business_cost_counts_fn_and_fp():
    # 1 FN (vrai 1 prédit 0) et 2 FP (vrais 0 prédits 1) -> 10 x 1 + 1 x 2 = 12
    y_true = [1, 1, 0, 0, 0]
    y_pred = [0, 1, 1, 1, 0]
    cost = BusinessCost(cost_fn=10, cost_fp=1).compute(y_true, y_pred)
    assert (cost["fn"], cost["fp"]) == (1, 2)
    assert cost["cost_total"] == 12
    assert cost["cost_mean"] == pytest.approx(12 / 5)


def test_cost_curve_matches_business_cost():
    # La version vectorisée doit donner le même coût que la matrice de confusion
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 500)
    proba = rng.random(500)
    curve = BusinessCost().curve(y_true, proba, thresholds=np.array([0.2, 0.5, 0.8]))
    for _, row in curve.iterrows():
        expected = BusinessCost().compute(y_true, (proba >= row["threshold"]).astype(int))
        assert row["cost_total"] == expected["cost_total"]


def test_cost_curve_with_non_default_costs_matches_business_cost():
    # Coûts différents de 10 et 1 : la courbe vectorisée doit suivre les coûts transmis
    rng = np.random.default_rng(2)
    y_true = rng.integers(0, 2, 300)
    proba = rng.random(300)
    curve = BusinessCost(cost_fn=3, cost_fp=2).curve(y_true, proba)
    for _, row in curve.iterrows():
        expected = BusinessCost(cost_fn=3, cost_fp=2).compute(y_true, (proba >= row["threshold"]).astype(int))
        assert row["cost_total"] == expected["cost_total"]
        assert row["cost_total"] == 3 * expected["fn"] + 2 * expected["fp"]


def test_cost_curve_matches_business_cost_with_ties_on_full_grid():
    # Probabilités arrondies à 2 décimales : beaucoup sont exactement égales à un seuil de la
    # grille ; la règle « 1 si p >= seuil » doit être appliquée de la même façon des deux côtés
    rng = np.random.default_rng(3)
    y_true = rng.integers(0, 2, 1_000)
    proba = np.round(rng.random(1_000), 2)
    curve = BusinessCost().curve(y_true, proba)
    assert np.isin(proba, THRESHOLDS).mean() > 0.9  # ex aequo effectivement présents
    for _, row in curve.iterrows():
        expected = BusinessCost().compute(y_true, (proba >= row["threshold"]).astype(int))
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
    curve = BusinessCost().curve(np.array([1, 0]), np.array([0.5, 0.5]), thresholds=np.array([0.5, 0.505]))
    assert curve[["fn", "fp"]].to_numpy().tolist() == [[0, 1], [1, 0]]


def test_best_threshold_follows_cost_ratio():
    # Plus un faux négatif coûte cher, plus le seuil optimal est bas.
    # Défauts à 0,3 et 0,8 ; non-défauts à 0,1, 0,4, 0,5 et 0,6.
    # FN à 2 : refuser seulement 0,8 (seuil 0,605) coûte 1 FN x 2 = 2, contre 3 FP = 3 pour
    # refuser aussi 0,3 (seuil 0,105). FN à 20 : le seuil 0,105 (3 FP = 3) bat 1 FN = 20.
    y_true = np.array([1, 1, 0, 0, 0, 0])
    proba = np.array([0.3, 0.8, 0.1, 0.4, 0.5, 0.6])
    low_cost_threshold, _ = BusinessCost(cost_fn=2, cost_fp=1).best_threshold(y_true, proba)
    high_cost_threshold, _ = BusinessCost(cost_fn=20, cost_fp=1).best_threshold(y_true, proba)
    assert high_cost_threshold < low_cost_threshold
    assert (high_cost_threshold, low_cost_threshold) == pytest.approx((0.105, 0.605))


@pytest.fixture
def scoring_model():
    """Pipeline de scoring ajusté sur 4 demandes : une variable numérique, une catégorielle."""
    X = pd.DataFrame(
        {"AMT_CREDIT": [1.0, 2.0, 3.0, 4.0], "NAME_CONTRACT_TYPE": ["Cash", "Cash", "Rev", np.nan]}
    )
    y = pd.Series([0, 1, 0, 1])
    pipeline = Pipeline(
        [
            ("pre", Preprocessing.make(scale=False, min_frequency=1)),
            ("model", DummyClassifier(strategy="prior")),
        ]
    ).fit(X, y)
    return CreditScoringModel(pipeline, threshold=0.5, feature_dtypes=X.dtypes), X


def test_model_applies_threshold(scoring_model):
    model, X = scoring_model
    output = model.predict(None, X)
    assert list(output.columns) == ["probability", "prediction", "threshold"]
    assert (output["prediction"] == (output["probability"] >= 0.5).astype(int)).all()
    assert (output["threshold"] == 0.5).all()


def test_model_threshold_separates_refusals_from_approvals():
    """Probabilités croissantes : sous le seuil, crédit accordé (0) ; au-dessus, refusé (1)."""
    X = pd.DataFrame({"AMT_CREDIT": [1.0, 2.0, 3.0, 4.0], "NAME_CONTRACT_TYPE": ["Cash"] * 4})
    y = pd.Series([0, 0, 1, 1])
    pipeline = Pipeline(
        [("pre", Preprocessing.make(scale=True, min_frequency=1)), ("model", LogisticRegression())]
    ).fit(X, y)
    proba = pipeline.predict_proba(X)[:, 1]
    assert np.all(np.diff(proba) > 0)
    threshold = float((proba[0] + proba[1]) / 2)  # entre les deux premières demandes
    output = CreditScoringModel(pipeline, threshold=threshold, feature_dtypes=X.dtypes).predict(None, X)
    np.testing.assert_allclose(output["probability"], proba)
    assert output["prediction"].tolist() == [0, 1, 1, 1]
    assert (output["threshold"] == threshold).all()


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


@pytest.fixture
def integer_model() -> tuple[CreditScoringModel, pd.DataFrame]:
    """Modèle dont une variable est entière à l'entraînement (int64, sans valeur manquante)."""
    X = pd.DataFrame(
        {
            "CNT_CHILDREN": np.array([0, 1, 2, 0], dtype=np.int64),
            "AMT_CREDIT": [1.0, 2.0, 3.0, 4.0],
            "NAME_CONTRACT_TYPE": ["Cash", "Cash", "Rev", "Rev"],
        }
    )
    pipeline = Pipeline(
        [
            ("pre", Preprocessing.make(scale=False, min_frequency=1)),
            ("model", DummyClassifier(strategy="prior")),
        ]
    ).fit(X, pd.Series([0, 1, 0, 1]))
    return CreditScoringModel(pipeline, threshold=0.5, feature_dtypes=X.dtypes), X


@pytest.mark.parametrize(
    "missing",
    [
        pytest.param(np.nan, id="nan-colonne-float"),
        pytest.param(None, id="none-colonne-object"),
    ],
)
def test_model_rejects_missing_value_in_integer_feature(
    integer_model: tuple[CreditScoringModel, pd.DataFrame], missing: float | None
) -> None:
    # Une variable entière à l'entraînement ne peut pas recevoir de valeur manquante :
    # erreur explicite qui nomme la variable, au lieu de l'erreur de conversion de pandas
    model, X = integer_model
    request = X.astype({"CNT_CHILDREN": object})
    request.loc[1, "CNT_CHILDREN"] = missing
    with pytest.raises(ValueError, match="valeur manquante dans une variable entière : CNT_CHILDREN"):
        model.predict(None, request)


@pytest.mark.parametrize("column", ["AMT_CREDIT", "CNT_CHILDREN"])
@pytest.mark.parametrize("infinite", [np.inf, -np.inf])
def test_model_rejects_infinite_value(
    integer_model: tuple[CreditScoringModel, pd.DataFrame], column: str, infinite: float
) -> None:
    # Une valeur infinie n'existe pas dans les données préparées (ratios protégés) : elle est
    # refusée explicitement plutôt que confiée silencieusement aux arbres de décision
    model, X = integer_model
    request = X.astype({column: np.float64})
    request.loc[2, column] = infinite
    with pytest.raises(ValueError, match=f"valeur infinie dans une variable numérique : {column}"):
        model.predict(None, request)


@pytest.mark.parametrize("infinite", [np.inf, -np.inf])
def test_model_rejects_infinite_value_in_object_integer_column(
    integer_model: tuple[CreditScoringModel, pd.DataFrame], infinite: float
) -> None:
    # Appel direct du modèle avec une colonne object : pandas lève une OverflowError à la
    # conversion entière, qui ne nomme pas la variable ; l'erreur doit rester explicite
    model, X = integer_model
    request = X.astype({"CNT_CHILDREN": object})
    request.loc[2, "CNT_CHILDREN"] = infinite
    with pytest.raises(ValueError, match="valeur infinie dans une variable numérique : CNT_CHILDREN"):
        model.predict(None, request)


@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        pytest.param(np.float64, 1.5, id="colonne-float"),
        pytest.param(object, "1.5", id="colonne-object"),
    ],
)
def test_model_rejects_non_integer_value_in_integer_feature(
    integer_model: tuple[CreditScoringModel, pd.DataFrame], dtype: type, value: float | str
) -> None:
    # La conversion entière tronquerait 1,5 en 1 sans erreur : la demande serait scorée sur une
    # autre valeur que celle reçue
    model, X = integer_model
    request = X.astype({"CNT_CHILDREN": dtype})
    request.loc[1, "CNT_CHILDREN"] = value
    with pytest.raises(ValueError, match="valeur non entière dans une variable entière : CNT_CHILDREN"):
        model.predict(None, request)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("deux", id="chaine"),
        pytest.param(complex(1, 1), id="complexe"),
    ],
)
def test_model_rejects_non_numeric_value_in_integer_feature(
    integer_model: tuple[CreditScoringModel, pd.DataFrame], value: str | complex
) -> None:
    model, X = integer_model
    request = X.astype({"CNT_CHILDREN": object})
    request.loc[1, "CNT_CHILDREN"] = value
    with pytest.raises(ValueError, match="valeur non numérique dans une variable entière : CNT_CHILDREN"):
        model.predict(None, request)


def test_model_rejects_dates_in_integer_feature(
    integer_model: tuple[CreditScoringModel, pd.DataFrame],
) -> None:
    # pandas convertirait une date en nombre de nanosecondes : ce n'est pas une valeur entière
    model, X = integer_model
    request = X.assign(CNT_CHILDREN=pd.to_datetime(["2020-01-01"] * len(X)))
    with pytest.raises(ValueError, match="valeur non numérique dans une variable entière : CNT_CHILDREN"):
        model.predict(None, request)


def _model_with_integer_flag(training_dtype: type) -> tuple[CreditScoringModel, pd.DataFrame]:
    """Modèle dont la variable FLAG est entière à l'entraînement, du type demandé."""
    X = pd.DataFrame(
        {
            "FLAG": np.array([0, 1, 0, 1], dtype=training_dtype),
            "NAME_CONTRACT_TYPE": ["Cash", "Cash", "Rev", "Rev"],
        }
    )
    pipeline = Pipeline(
        [
            ("pre", Preprocessing.make(scale=False, min_frequency=1)),
            ("model", DummyClassifier(strategy="prior")),
        ]
    ).fit(X, pd.Series([0, 1, 0, 1]))
    return CreditScoringModel(pipeline, threshold=0.5, feature_dtypes=X.dtypes), X


@pytest.mark.parametrize(
    ("training_dtype", "request_dtype", "value"),
    [
        pytest.param(np.int8, np.float64, 300.0, id="int8-300-deviendrait-44"),
        pytest.param(np.int8, np.float64, 128.0, id="int8-borne-haute-exclue"),
        pytest.param(np.int64, object, 2**70, id="int64-depassement"),
        # Bornes que float64 ne représente pas exactement : 2^63 - 1 s'arrondit à 2^63
        pytest.param(np.int64, np.float64, 2.0**63, id="int64-flottant-2p63"),
        pytest.param(np.int64, object, -(2**63) - 1, id="int64-entier-sous-la-borne"),
        pytest.param(np.uint64, np.float64, 2.0**64, id="uint64-flottant-2p64"),
        pytest.param(np.uint64, object, 2**64, id="uint64-entier-2p64"),
        pytest.param(np.uint8, np.float64, -1.0, id="uint8-negatif"),
    ],
)
def test_model_rejects_value_outside_integer_dtype_range(
    training_dtype: type, request_dtype: type, value: float | int
) -> None:
    # Hors de l'étendue du type d'entraînement, la conversion boucle (300 -> 44 en int8,
    # 2^63 -> -2^63 en int64) ou lève une OverflowError : la valeur est refusée en la nommant
    model, X = _model_with_integer_flag(training_dtype)
    request = X.astype({"FLAG": request_dtype})
    request.loc[0, "FLAG"] = value
    with pytest.raises(ValueError, match=r"valeur hors de l'étendue du type u?int\d+ : FLAG"):
        model.predict(None, request)


@pytest.mark.parametrize(
    ("training_dtype", "request_dtype", "value"),
    [
        pytest.param(np.int8, np.float64, 127.0, id="int8-borne-haute"),
        pytest.param(np.int8, np.float64, -128.0, id="int8-borne-basse"),
        pytest.param(np.int64, np.int64, 2**63 - 1, id="int64-borne-haute"),
        pytest.param(np.int64, object, -(2**63), id="int64-borne-basse-entier-python"),
        pytest.param(np.uint64, np.uint64, 2**64 - 1, id="uint64-borne-haute"),
    ],
)
def test_model_accepts_values_at_integer_dtype_bounds(
    training_dtype: type, request_dtype: type, value: float | int
) -> None:
    # Témoin : les bornes elles-mêmes appartiennent au type et sont acceptées
    model, X = _model_with_integer_flag(training_dtype)
    request = X.astype({"FLAG": request_dtype})
    request.loc[0, "FLAG"] = value
    assert len(model.predict(None, request)) == len(X)


def test_model_accepts_integral_floats_in_integer_feature(
    integer_model: tuple[CreditScoringModel, pd.DataFrame],
) -> None:
    # Témoin : une requête JSON peut transmettre 2.0 pour un entier ; la valeur est exacte et
    # le score est celui de l'entier
    model, X = integer_model
    request = X.astype({"CNT_CHILDREN": np.float64})
    pd.testing.assert_frame_equal(model.predict(None, request), model.predict(None, X))


def test_conversion_error_names_the_variable(
    integer_model: tuple[CreditScoringModel, pd.DataFrame],
) -> None:
    # Variable non entière inconvertible : le message nomme la variable et le type attendu
    model, X = integer_model
    request = X.astype({"AMT_CREDIT": object})
    request.loc[0, "AMT_CREDIT"] = "abc"
    with pytest.raises(ValueError, match="conversion impossible vers le type float64 : AMT_CREDIT"):
        model.predict(None, request)


def test_str_conversion_turns_none_into_nan_with_pandas_3() -> None:
    # Comportement de pandas >= 3 sur lequel repose CreditScoringModel : astype("str") change
    # None en NaN (pandas 2 produisait la chaîne "None", vue comme une modalité inconnue)
    converted = pd.Series([None, "Cash"], dtype=object).astype("str")
    assert converted.isna().tolist() == [True, False]
    assert int(pd.__version__.split(".")[0]) >= 3


def test_model_scores_none_like_nan_with_informative_missing_category() -> None:
    # Modèle réel (LightGBM) entraîné avec des modalités manquantes liées à la cible : la
    # modalité « Manquant » pèse dans le score. None (requête JSON) doit donner le même score
    # que NaN ; sans la remise au type str, None serait une modalité inconnue.
    rng = np.random.default_rng(1)
    n = 300
    y = pd.Series(rng.integers(0, 2, n))
    contract = np.where(rng.random(n) < 0.5, "Cash loans", "Revolving loans").astype(object)
    contract[(y == 1).to_numpy() & (rng.random(n) < 0.7)] = np.nan
    X = pd.DataFrame(
        {"AMT_CREDIT": rng.uniform(0, 1, n), "NAME_CONTRACT_TYPE": pd.Series(contract, dtype="str")}
    )
    pipeline = Pipeline(
        [
            ("pre", Preprocessing.make(scale=False, min_frequency=1)),
            ("model", LGBMClassifier(n_estimators=20, num_leaves=7, random_state=0, verbose=-1)),
        ]
    ).fit(X, y)
    model = CreditScoringModel(pipeline, threshold=0.5, feature_dtypes=X.dtypes)
    row_nan = X[X["NAME_CONTRACT_TYPE"].isna()].head(3)
    row_none = row_nan.astype({"NAME_CONTRACT_TYPE": object})
    row_none.loc[:, "NAME_CONTRACT_TYPE"] = None
    assert row_none["NAME_CONTRACT_TYPE"].map(lambda value: value is None).all()

    pd.testing.assert_frame_equal(model.predict(None, row_none), model.predict(None, row_nan))
    # Garde-fou : le test discrimine bien, None non converti changerait le score
    unconverted = pipeline.predict_proba(row_none)[:, 1]
    assert not np.allclose(unconverted, model.predict(None, row_nan)["probability"])


def test_trivial_policy_cost_is_cheapest_of_accept_all_and_refuse_all():
    # 8 % de défauts, FN = 10, FP = 1 : tout accepter coûte 0,8, tout refuser 0,92
    y = np.array([1] * 8 + [0] * 92)
    assert BusinessCost(cost_fn=10, cost_fp=1).trivial_policy_cost(y) == pytest.approx(0.8)
    # Défauts majoritaires : tout refuser devient la politique la moins coûteuse
    assert BusinessCost(cost_fn=10, cost_fp=1).trivial_policy_cost(
        np.array([1] * 60 + [0] * 40)
    ) == pytest.approx(0.4)


# --- Exemple synthétique : requête représentative du train, sans demande réelle ---------------
# 4 demandes : une variable décimale avec une valeur manquante, deux variables entières, deux
# variables qualitatives (dont une à égalité entre deux modalités)
SYNTHETIC_TRAIN = pd.DataFrame(
    {
        "AMT_CREDIT": [100.0, np.nan, 300.0, 250.0],
        "DAYS_BIRTH": np.array([-10_000, -12_000, -12_003, -20_000], dtype=np.int64),
        "CNT_CHILDREN": np.array([0, 1, 0, 3], dtype=np.int64),
        "NAME_CONTRACT_TYPE": ["Cash loans", None, "Revolving loans", "Cash loans"],
        "CODE_GENDER": ["M", "F", None, None],
    },
    index=pd.Index([11, 12, 13, 14], name="SK_ID_CURR"),
)


def test_exemple_synthetique_une_ligne_aux_colonnes_et_types_du_train() -> None:
    """Une seule demande, mêmes colonnes dans le même ordre et mêmes types que le train."""
    frame = SyntheticRequest.from_training(SYNTHETIC_TRAIN).frame
    assert len(frame) == 1
    assert list(frame.columns) == list(SYNTHETIC_TRAIN.columns)
    pd.testing.assert_series_equal(frame.dtypes, SYNTHETIC_TRAIN.dtypes)


def test_exemple_synthetique_medianes_et_modalites_les_plus_frequentes() -> None:
    """Médiane hors valeurs manquantes, arrondie pour les entiers ; modalité la plus fréquente."""
    row = SyntheticRequest.from_training(SYNTHETIC_TRAIN).frame.iloc[0]
    assert row["AMT_CREDIT"] == pytest.approx(250.0)  # médiane de 100, 250 et 300
    # Médiane -12 001,5 : arrondi au plus proche, moitié vers l'entier pair (numpy.rint)
    assert row["DAYS_BIRTH"] == -12_002
    assert row["CNT_CHILDREN"] == 0
    assert row["NAME_CONTRACT_TYPE"] == "Cash loans"
    # Égalité F / M : la première modalité dans l'ordre alphabétique, résultat reproductible
    assert row["CODE_GENDER"] == "F"


def test_exemple_synthetique_sans_valeur_manquante() -> None:
    """Aucune valeur manquante : l'exemple ne dépend pas de l'imputation."""
    assert SyntheticRequest.from_training(SYNTHETIC_TRAIN).frame.notna().all().all()


def test_exemple_synthetique_n_expose_aucun_identifiant_reel() -> None:
    """Index neutre (0, sans nom) : aucun identifiant de demande, réel ou non, n'est repris."""
    frame = SyntheticRequest.from_training(SYNTHETIC_TRAIN).frame
    assert list(frame.index) == [0]
    assert frame.index.name is None


def test_exemple_synthetique_accepte_par_le_modele(
    scoring_model: tuple[CreditScoringModel, pd.DataFrame],
) -> None:
    """Le modèle servi accepte l'exemple tel quel : probabilité, classe au seuil et seuil."""
    model, X = scoring_model
    output = model.predict(None, SyntheticRequest.from_training(X).frame)
    assert len(output) == 1
    assert 0.0 <= output["probability"].iloc[0] <= 1.0
    assert output["prediction"].iloc[0] in (0, 1)


def test_exemple_synthetique_refuse_un_train_vide() -> None:
    """Aucune demande : pas de valeur typique à calculer, erreur explicite."""
    with pytest.raises(ValueError, match="aucune demande"):
        SyntheticRequest.from_training(SYNTHETIC_TRAIN.iloc[0:0])


def test_exemple_synthetique_refuse_un_train_sans_variable() -> None:
    """Aucune variable : erreur qui le dit (et non « aucune demande »)."""
    with pytest.raises(ValueError, match="aucune variable"):
        SyntheticRequest.from_training(SYNTHETIC_TRAIN[[]])


def test_exemple_synthetique_refuse_une_variable_entierement_manquante() -> None:
    """Variable sans aucune valeur observée : erreur qui nomme la variable."""
    train = SYNTHETIC_TRAIN.assign(EXT_SOURCE_1=np.nan)
    with pytest.raises(ValueError, match="EXT_SOURCE_1"):
        SyntheticRequest.from_training(train)
