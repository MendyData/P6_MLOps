"""Données synthétiques partagées par les tests : jamais de données Kaggle réelles.

Le dossier `raw_dir` imite data/raw/home-credit-default-risk avec quelques demandes :
- train : clients 1, 2 et 3 (TARGET connue) ; test : client 4 (sans TARGET) ;
- historiques à plusieurs lignes par client (pour éprouver les agrégations et jointures) ;
- client 3 sans aucun historique ; client 99 présent dans les historiques mais absent des
  demandes (ses lignes ne doivent créer aucune demande).
"""

import os
from pathlib import Path

# Coûts métier figés avant tout import de src.config : un fichier .env local (COST_FN=5 pour une
# étude de sensibilité, par exemple) ne doit pas changer les résultats attendus des tests, comme
# en intégration continue, où .env n'existe pas. Ce sont les valeurs par défaut du projet.
os.environ["COST_FN"] = "10"
os.environ["COST_FP"] = "1"
# Moteur de rendu sans fenêtre pour matplotlib : Tk (moteur par défaut sous Windows) échoue par
# intermittence (init.tcl introuvable) dans les tests qui tracent des graphiques. setdefault
# laisse prévaloir un choix explicite de l'utilisateur.
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from src.modeling.train import Preprocessing

APPLICATION_COLUMNS = {
    "DAYS_EMPLOYED": [-1000, 365243, -50, -300],
    "CODE_GENDER": ["F", "M", "XNA", "F"],
    "NAME_FAMILY_STATUS": ["Married", "Unknown", "Single", "Married"],
    "AMT_ANNUITY": [10_000.0, 20_000.0, 5_000.0, 8_000.0],
    "AMT_INCOME_TOTAL": [100_000.0, 200_000.0, 50_000.0, 80_000.0],
    "AMT_CREDIT": [200_000.0, 400_000.0, 100_000.0, 150_000.0],
    "AMT_GOODS_PRICE": [180_000.0, 400_000.0, 90_000.0, 150_000.0],
    "CNT_FAM_MEMBERS": [2.0, 1.0, 1.0, 3.0],
    "EXT_SOURCE_1": [0.5, np.nan, np.nan, 0.2],
    "EXT_SOURCE_2": [0.6, 0.4, np.nan, 0.3],
    "EXT_SOURCE_3": [0.7, 0.2, np.nan, 0.4],
}


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    """Dossier de fichiers bruts minimal et cohérent, au format de la compétition Kaggle."""
    application = pd.DataFrame({"SK_ID_CURR": [1, 2, 3, 4], **APPLICATION_COLUMNS})
    application.iloc[:3].assign(TARGET=[0, 1, 0]).to_csv(tmp_path / "application_train.csv", index=False)
    application.iloc[3:].to_csv(tmp_path / "application_test.csv", index=False)

    pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 2, 99],
            "SK_ID_BUREAU": [100, 101, 200, 900],
            "DAYS_CREDIT_UPDATE": [-10, -20, -30, -5],
            "CREDIT_ACTIVE": ["Active", "Closed", "Active", "Active"],
            "CREDIT_TYPE": ["Consumer credit", "Credit card", "Car loan", "Mortgage"],
            "CREDIT_CURRENCY": ["currency 1"] * 4,
            "DAYS_CREDIT": [-400, -900, -100, -50],
            "AMT_CREDIT_SUM": [1000.0, 500.0, 9000.0, 1.0],
            "AMT_CREDIT_SUM_DEBT": [400.0, 0.0, 9000.0, 1.0],
            "AMT_CREDIT_SUM_OVERDUE": [0.0, 0.0, 0.0, 0.0],
            "CREDIT_DAY_OVERDUE": [0, 0, 3, 0],
            "CNT_CREDIT_PROLONG": [0, 1, 0, 0],
        }
    ).to_csv(tmp_path / "bureau.csv", index=False)
    pd.DataFrame(
        {
            "SK_ID_BUREAU": [100, 100, 101, 200, 900],
            "MONTHS_BALANCE": [-2, -1, -5, -1, -1],
            "STATUS": ["0", "1", "C", "0", "0"],
        }
    ).to_csv(tmp_path / "bureau_balance.csv", index=False)
    pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 2, 99],
            "SK_ID_PREV": [10, 11, 20, 990],
            "NAME_CONTRACT_STATUS": ["Approved", "Refused", "Approved", "Approved"],
            "DAYS_DECISION": [-100, -50, -200, -10],
            "CODE_REJECT_REASON": ["XAP", "HC", "XAP", "XAP"],
            "AMT_CREDIT": [5000.0, 0.0, 8000.0, 1.0],
            "AMT_APPLICATION": [5000.0, 7000.0, 10_000.0, 1.0],
            "AMT_ANNUITY": [500.0, np.nan, 900.0, 1.0],
            "CNT_PAYMENT": [12.0, np.nan, 10.0, 1.0],
            "DAYS_FIRST_DUE": [-90, 365243, -190, -5],
        }
    ).to_csv(tmp_path / "previous_application.csv", index=False)
    pd.DataFrame(
        {
            "SK_ID_PREV": [10, 10, 10, 20, 990],
            "SK_ID_CURR": [1, 1, 1, 2, 99],
            "NUM_INSTALMENT_VERSION": [1, 1, 1, 1, 1],
            "NUM_INSTALMENT_NUMBER": [1, 2, 2, 1, 1],
            "DAYS_INSTALMENT": [-60, -30, -30, -100, -5],
            "DAYS_ENTRY_PAYMENT": [-61, -25, -20, np.nan, -5],
            "AMT_INSTALMENT": [500.0, 500.0, 500.0, 900.0, 1.0],
            "AMT_PAYMENT": [500.0, 250.0, 250.0, np.nan, 1.0],
        }
    ).to_csv(tmp_path / "installments_payments.csv", index=False)
    pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 2, 99],
            "SK_ID_PREV": [10, 10, 20, 990],
            "MONTHS_BALANCE": [-2, -1, -1, -1],
            "SK_DPD": [0, 0, 4, 0],
            "CNT_INSTALMENT_FUTURE": [3, 2, 5, 1],
        }
    ).to_csv(tmp_path / "POS_CASH_balance.csv", index=False)
    pd.DataFrame(
        {
            "SK_ID_CURR": [2, 2, 99],
            "MONTHS_BALANCE": [-2, -1, -1],
            "AMT_BALANCE": [100.0, 300.0, 1.0],
            "AMT_CREDIT_LIMIT_ACTUAL": [1000.0, 1000.0, 1.0],
        }
    ).to_csv(tmp_path / "credit_card_balance.csv", index=False)
    return tmp_path


@pytest.fixture
def credit_data() -> tuple[pd.DataFrame, pd.Series]:
    """Petit jeu de scoring synthétique, déséquilibré (environ 20 % de défauts), reproductible."""
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame(
        {
            "EXT_SOURCE_MEAN": rng.uniform(0, 1, n),
            "AMT_CREDIT": rng.uniform(50_000, 500_000, n),
            "DAYS_EMPLOYED": np.where(rng.random(n) < 0.1, np.nan, rng.uniform(-10_000, 0, n)),
            "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n),
        }
    )
    risk = 1.5 - 4 * X["EXT_SOURCE_MEAN"] + rng.normal(0, 1, n)
    y = pd.Series((risk > 0.5).astype("int64"), name="TARGET")
    return X, y


@pytest.fixture
def lgbm_pipeline(credit_data: tuple[pd.DataFrame, pd.Series]) -> Pipeline:
    """Pipeline miniature ajusté : prétraitement du projet + LightGBM de 20 arbres."""
    X, y = credit_data
    pipeline = Pipeline(
        [
            ("pre", Preprocessing.make(scale=False, min_frequency=1)),
            ("model", LGBMClassifier(n_estimators=20, num_leaves=7, random_state=0, verbose=-1)),
        ]
    )
    return pipeline.fit(X, y)
