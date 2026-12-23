"""Tests de fonctionnement du modèle servi : seuil, contrôles d'entrée et exemple synthétique.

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
from src.modeling.train import Preprocessing


@pytest.fixture
def scoring_model() -> tuple[CreditScoringModel, pd.DataFrame, np.ndarray]:
    """Modèle servi sur 4 demandes de probabilités croissantes, seuil entre les deux premières."""
    X = pd.DataFrame({"AMT_CREDIT": [1.0, 2.0, 3.0, 4.0], "NAME_CONTRACT_TYPE": ["Cash"] * 4})
    pipeline = Pipeline(
        [("pre", Preprocessing.make(scale=True, min_frequency=1)), ("model", LogisticRegression())]
    ).fit(X, pd.Series([0, 0, 1, 1]))
    proba = pipeline.predict_proba(X)[:, 1]
    assert np.all(np.diff(proba) > 0)
    threshold = float((proba[0] + proba[1]) / 2)
    return CreditScoringModel(pipeline, threshold=threshold, feature_dtypes=X.dtypes), X, proba


def test_seuil_separe_les_refus_des_accords(scoring_model) -> None:
    """Sous le seuil, crédit accordé (0) ; au-dessus, refusé (1) ; seuil appliqué renvoyé."""
    model, X, proba = scoring_model
    output = model.predict(None, X)
    assert list(output.columns) == ["probability", "prediction", "threshold"]
    np.testing.assert_allclose(output["probability"], proba)
    assert output["prediction"].tolist() == [0, 1, 1, 1]
    assert (output["threshold"] == model.threshold).all()


def test_probabilite_egale_au_seuil_refusee(scoring_model) -> None:
    """Probabilité égale au seuil : crédit refusé (règle « probabilité >= seuil », ADR-0004).

    Le seuil vaut exactement la probabilité de la deuxième demande : un seuil pris entre deux
    probabilités ne distinguerait pas « >= » de « > ».
    """
    model, X, proba = scoring_model
    at_threshold = CreditScoringModel(model.pipeline, threshold=float(proba[1]), feature_dtypes=X.dtypes)
    output = at_threshold.predict(None, X)
    assert output["probability"].iloc[1] == at_threshold.threshold
    assert output["prediction"].tolist() == [0, 1, 1, 1]


def test_colonnes_remises_dans_l_ordre_et_variable_absente_refusee(scoring_model) -> None:
    """L'ordre des colonnes reçues est sans effet ; une variable attendue absente est refusée."""
    model, X, _ = scoring_model
    pd.testing.assert_frame_equal(model.predict(None, X[X.columns[::-1]]), model.predict(None, X))
    with pytest.raises(ValueError, match="Variables manquantes"):
        model.predict(None, X.drop(columns="AMT_CREDIT"))


def test_none_score_comme_nan_avec_une_modalite_manquante_informative() -> None:
    """None (requête JSON) donne le même score que NaN, comme à l'entraînement.

    Modèle réel (LightGBM) entraîné avec des modalités manquantes liées à la cible : la modalité
    « Manquant » pèse dans le score. Sans la remise au type str (pandas >= 3), None serait une
    modalité inconnue.
    """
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


# --- Contrôles d'entrée : variable entière FLAG du type d'entraînement donné --------------


def _model_with_integer_flag(training_dtype: type) -> tuple[CreditScoringModel, pd.DataFrame]:
    """Modèle dont FLAG est entière à l'entraînement (type donné), AMT_CREDIT décimale."""
    X = pd.DataFrame(
        {
            "FLAG": np.array([0, 1, 0, 1], dtype=training_dtype),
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
    ("training_dtype", "column", "request_dtype", "value", "message"),
    [
        pytest.param(
            np.int64,
            "FLAG",
            np.float64,
            np.nan,
            "valeur manquante dans une variable entière : FLAG",
            id="manquante",
        ),
        # Une valeur infinie n'existe pas dans les données préparées (ratios protégés) ; aucun
        # entier ne la représente
        pytest.param(
            np.int64,
            "FLAG",
            np.float64,
            np.inf,
            "conversion impossible vers le type int64 : FLAG",
            id="infinie_entier",
        ),
        pytest.param(
            np.int64,
            "AMT_CREDIT",
            np.float64,
            -np.inf,
            "valeur infinie dans une variable numérique : AMT_CREDIT",
            id="infinie_decimale",
        ),
        # La conversion entière tronquerait 1,5 en 1 : la demande serait scorée sur une autre valeur
        pytest.param(
            np.int64,
            "FLAG",
            np.float64,
            1.5,
            "valeur non entière ou hors de l'étendue du type int64 : FLAG",
            id="non_entiere",
        ),
        pytest.param(
            np.int64,
            "FLAG",
            object,
            "deux",
            "conversion impossible vers le type int64 : FLAG",
            id="non_numerique",
        ),
        # Une date ou une durée deviendrait un nombre entier sans erreur de conversion
        pytest.param(
            np.int64,
            "FLAG",
            "datetime64[ns]",
            pd.Timestamp("2020-01-01"),
            "conversion impossible vers le type int64 : FLAG",
            id="date",
        ),
        pytest.param(
            np.int64,
            "FLAG",
            "timedelta64[ns]",
            pd.Timedelta(1, "s"),
            "conversion impossible vers le type int64 : FLAG",
            id="duree",
        ),
        # Hors de l'étendue du type, la conversion boucle (300 -> 44 en int8, 2^63 -> -2^63 en int64)
        pytest.param(
            np.int8, "FLAG", np.float64, 300.0, "hors de l'étendue du type int8 : FLAG", id="int8_300"
        ),
        pytest.param(
            np.int64, "FLAG", np.float64, 2.0**63, "hors de l'étendue du type int64 : FLAG", id="int64_2p63"
        ),
        # Entier Python juste sous la borne, que float64 arrondirait sur -2^63
        pytest.param(
            np.int64,
            "FLAG",
            object,
            -(2**63) - 1,
            "conversion impossible vers le type int64 : FLAG",
            id="int64_sous_la_borne",
        ),
        pytest.param(
            np.uint8,
            "FLAG",
            np.float64,
            -1.0,
            "conversion impossible vers le type uint8 : FLAG",
            id="uint8_negatif",
        ),
        pytest.param(
            np.int64,
            "AMT_CREDIT",
            object,
            "abc",
            "conversion impossible vers le type float64 : AMT_CREDIT",
            id="inconvertible",
        ),
    ],
)
def test_requete_inexploitable_refusee_en_nommant_la_variable(
    training_dtype: type, column: str, request_dtype: type, value: object, message: str
) -> None:
    """Valeur manquante, infinie, non entière, non numérique, hors étendue ou inconvertible :
    erreur explicite qui nomme la variable, au lieu d'un score calculé sur une autre valeur."""
    model, X = _model_with_integer_flag(training_dtype)
    request = X.astype({column: request_dtype})
    request.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        model.predict(None, request)


@pytest.mark.parametrize(
    ("training_dtype", "request_dtype", "value"),
    [
        pytest.param(np.int8, np.float64, 127.0, id="int8_borne_haute_en_flottant"),
        pytest.param(np.int64, np.int64, 2**63 - 1, id="int64_borne_haute_en_entier"),
        pytest.param(np.int64, object, -(2**63), id="int64_borne_basse_entier_python"),
        # Une requête JSON peut transmettre 2.0 pour un entier : la valeur est exacte
        pytest.param(np.int64, np.float64, 2.0, id="flottant_entier"),
    ],
)
def test_valeur_entiere_exacte_acceptee(
    training_dtype: type, request_dtype: type, value: float | int
) -> None:
    """Bornes du type et flottants entiers : acceptés, avec le score de l'entier correspondant."""
    model, X = _model_with_integer_flag(training_dtype)
    request = X.astype({"FLAG": request_dtype})
    request.loc[0, "FLAG"] = value
    expected = model.predict(None, request.astype({"FLAG": training_dtype}))
    pd.testing.assert_frame_equal(model.predict(None, request), expected)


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


def test_exemple_synthetique_une_ligne_au_format_du_train_sans_identifiant() -> None:
    """Une demande, colonnes et types du train, sans valeur manquante ni identifiant de demande."""
    frame = SyntheticRequest.from_training(SYNTHETIC_TRAIN).frame
    assert len(frame) == 1
    assert list(frame.columns) == list(SYNTHETIC_TRAIN.columns)
    pd.testing.assert_series_equal(frame.dtypes, SYNTHETIC_TRAIN.dtypes)
    # Aucune valeur manquante : l'exemple ne dépend pas de l'imputation
    assert frame.notna().all().all()
    # Index neutre (0, sans nom) : aucun identifiant de demande, réel ou non, n'est repris
    assert list(frame.index) == [0] and frame.index.name is None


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


def test_exemple_synthetique_accepte_par_le_modele(scoring_model) -> None:
    """Le modèle servi accepte l'exemple tel quel : probabilité, classe au seuil et seuil."""
    model, X, _ = scoring_model
    output = model.predict(None, SyntheticRequest.from_training(X).frame)
    assert len(output) == 1
    assert 0.0 <= output["probability"].iloc[0] <= 1.0
    assert output["prediction"].iloc[0] in (0, 1)


@pytest.mark.parametrize(
    ("train", "message"),
    [
        pytest.param(SYNTHETIC_TRAIN.iloc[0:0], "aucune demande", id="sans_demande"),
        pytest.param(SYNTHETIC_TRAIN[[]], "aucune variable", id="sans_variable"),
        pytest.param(
            SYNTHETIC_TRAIN.assign(EXT_SOURCE_1=np.nan), "EXT_SOURCE_1", id="variable_jamais_observee"
        ),
    ],
)
def test_exemple_synthetique_refuse_un_train_inexploitable(train: pd.DataFrame, message: str) -> None:
    """Train sans demande, sans variable, ou variable sans valeur observée : erreur explicite."""
    with pytest.raises(ValueError, match=message):
        SyntheticRequest.from_training(train)
