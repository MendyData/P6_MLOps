"""Tests des agrégations des tables d'historique : une ligne par client, valeurs attendues.

Exécution depuis la racine du projet : uv run pytest tests/test_features.py
"""

import pandas as pd
import pytest

from src.features import bureau_features, credit_card_features, pos_cash_features


def test_pos_cash_une_ligne_par_client() -> None:
    """Mois, retards et échéances restantes au mois le plus récent de chaque prêt."""
    pos = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 1, 2],
            "SK_ID_PREV": [10, 10, 11, 20],
            "MONTHS_BALANCE": [-2, -1, -1, -1],
            "SK_DPD": [0, 5, 0, 0],
            "CNT_INSTALMENT_FUTURE": [6, 5, 3, 1],
        }
    )
    agg = pos_cash_features(pos)
    assert agg.index.is_unique and set(agg.index) == {1, 2}
    assert agg.loc[1, "POS_MONTHS_COUNT"] == 3
    assert agg.loc[1, "POS_LATE_SHARE"] == pytest.approx(1 / 3)
    assert agg.loc[1, "POS_DPD_MAX"] == 5
    # Prêt 10 : 5 échéances restantes au mois -1 ; prêt 11 : 3
    assert agg.loc[1, "POS_REMAINING_INSTALMENTS"] == 8


def test_carte_plafond_nul_sans_ratio() -> None:
    """Un mois à plafond nul n'entre pas dans le taux d'utilisation (ratio non défini)."""
    cards = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1],
            "MONTHS_BALANCE": [-2, -1],
            "AMT_BALANCE": [500.0, 100.0],
            "AMT_CREDIT_LIMIT_ACTUAL": [1000.0, 0.0],
        }
    )
    agg = credit_card_features(cards)
    assert agg.loc[1, "CC_MONTHS_COUNT"] == 2
    assert agg.loc[1, "CC_UTILISATION_MEAN"] == pytest.approx(0.5)
    assert agg.loc[1, "CC_LIMIT_MAX"] == 1000.0


def _bureau(rows: list[tuple]) -> pd.DataFrame:
    """Table bureau minimale."""
    columns = [
        "SK_ID_CURR",
        "SK_ID_BUREAU",
        "DAYS_CREDIT_UPDATE",
        "CREDIT_ACTIVE",
        "CREDIT_TYPE",
        "CREDIT_CURRENCY",
        "DAYS_CREDIT",
        "AMT_CREDIT_SUM",
        "AMT_CREDIT_SUM_DEBT",
        "AMT_CREDIT_SUM_OVERDUE",
        "CREDIT_DAY_OVERDUE",
        "CNT_CREDIT_PROLONG",
    ]
    return pd.DataFrame(rows, columns=columns)


def test_bureau_exclut_les_mises_a_jour_posterieures_a_la_demande() -> None:
    """Un crédit mis à jour après la demande est exclu ; une ligne par client ; pire retard."""
    bureau = _bureau(
        [
            (1, 100, -10, "Active", "Consumer credit", "currency 1", -400, 1000.0, 400.0, 0.0, 0, 0),
            (1, 101, 5, "Active", "Car loan", "currency 1", -100, 9000.0, 9000.0, 0.0, 0, 0),
            (2, 200, -30, "Closed", "Credit card", "currency 1", -900, 500.0, 0.0, 0.0, 0, 1),
        ]
    )
    balance = pd.DataFrame(
        {
            "SK_ID_BUREAU": [100, 100, 101, 200],
            "MONTHS_BALANCE": [-2, -1, -1, -5],
            "STATUS": ["0", "2", "5", "C"],
        }
    )
    agg = bureau_features(bureau, balance)
    assert agg.index.is_unique and set(agg.index) == {1, 2}
    assert agg.loc[1, "BUREAU_COUNT"] == 1  # le crédit 101, postérieur, est exclu
    assert agg.loc[1, "BUREAU_HAS_CAR"] == 0
    assert agg.loc[1, "ACTIVE_DEBT_RATIO"] == pytest.approx(0.4)
    assert agg.loc[1, "BB_WORST_STATUS"] == 2  # le statut 5 du crédit exclu n'est pas repris
    assert agg.loc[2, "ACTIVE_COUNT"] == 0 and agg.loc[2, "CLOSED_COUNT"] == 1
