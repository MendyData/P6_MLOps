"""Tests des agrégations des tables d'historique : une ligne par client, valeurs attendues.

Exécution depuis la racine du projet : uv run pytest tests/test_features.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import (
    _check_request_count,
    application_features,
    build_features,
    bureau_features,
    credit_card_features,
    installments_features,
    pos_cash_features,
    previous_features,
)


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


def test_application_nettoie_les_codes_speciaux_et_calcule_les_ratios(raw_dir: Path) -> None:
    """Code 365243, valeurs « inconnu » déguisées et ratios métier ; une ligne par demande."""
    app = application_features(pd.read_csv(raw_dir / "application_train.csv"))
    assert app.index.is_unique and list(app.index) == [1, 2, 3]
    assert np.isnan(app.loc[2, "DAYS_EMPLOYED"]) and app.loc[2, "DAYS_EMPLOYED_ANOM"] == 1
    assert pd.isna(app.loc[3, "CODE_GENDER"]) and pd.isna(app.loc[2, "NAME_FAMILY_STATUS"])
    assert app.loc[1, "CREDIT_INCOME_RATIO"] == pytest.approx(2.0)
    assert app.loc[1, "EXT_SOURCE_MEAN"] == pytest.approx(0.6)
    assert app.loc[3, "EXT_SOURCE_COUNT"] == 0 and np.isnan(app.loc[3, "EXT_SOURCE_MEAN"])


def test_aucune_variable_construite_a_partir_de_target(raw_dir: Path) -> None:
    """Les variables ne changent pas si TARGET change : aucune ne dépend de la cible."""
    train = pd.read_csv(raw_dir / "application_train.csv")
    flipped = train.assign(TARGET=1 - train["TARGET"])
    original = application_features(train).drop(columns="TARGET")
    pd.testing.assert_frame_equal(original, application_features(flipped).drop(columns="TARGET"))


def test_previous_une_ligne_par_client_et_chronologie(raw_dir: Path) -> None:
    """Parts acceptées et refusées, demande la plus récente, motif du dernier refus."""
    agg = previous_features(pd.read_csv(raw_dir / "previous_application.csv"))
    assert agg.index.is_unique and set(agg.index) == {1, 2, 99}
    assert agg.loc[1, "PREV_COUNT"] == 2
    assert agg.loc[1, "PREV_REFUSED_SHARE"] == pytest.approx(0.5)
    assert agg.loc[1, "PREV_LAST_STATUS"] == "Refused"
    assert agg.loc[1, "PREV_LAST_REJECT_REASON"] == "HC"
    assert agg.loc[1, "PREV_DAYS_DECISION_LAST"] == 50
    assert agg.loc[1, "APPROVED_TOTAL_COST_RATIO"] == pytest.approx(500 * 12 / 5000)


def test_installments_agrege_les_paiements_par_echeance(raw_dir: Path) -> None:
    """Deux paiements partiels d'une même échéance forment une échéance payée en retard."""
    agg = installments_features(pd.read_csv(raw_dir / "installments_payments.csv"))
    assert agg.index.is_unique
    assert agg.loc[1, "INST_COUNT"] == 2  # 2 échéances, pas 3 lignes de paiement
    assert agg.loc[2, "INST_UNPAID_COUNT"] == 1


def test_build_features_une_ligne_par_demande_sans_fuite(raw_dir: Path) -> None:
    """Jointures sans duplication ni perte ; TARGET seulement dans train ; historiques absents à 0."""
    train, test = build_features(raw_dir)
    assert list(train.index) == [1, 2, 3] and list(test.index) == [4]
    assert train.index.is_unique and test.index.is_unique
    assert 99 not in train.index and 99 not in test.index  # historique sans demande ignoré
    assert "TARGET" in train.columns and "TARGET" not in test.columns
    assert train["TARGET"].tolist() == [0, 1, 0]
    # Client 1 : 2 crédits externes, 2 demandes antérieures (une ligne malgré plusieurs historiques)
    assert train.loc[1, "BUREAU_COUNT"] == 2 and train.loc[1, "PREV_COUNT"] == 2
    # Client 3 sans historique : compteurs à 0 plutôt que manquants
    assert train.loc[3, "BUREAU_COUNT"] == 0 and train.loc[3, "PREV_COUNT"] == 0
    assert list(train.drop(columns="TARGET").columns) == list(test.columns)


# ---------------------------------------------------------------------------
# Contrôles de cardinalité : exceptions explicites, maintenues sous python -O
# ---------------------------------------------------------------------------
def test_build_features_refuse_un_doublon_dans_application_train(raw_dir: Path) -> None:
    """Un SK_ID_CURR en double dans train arrête la construction avec un message clair."""
    train = pd.read_csv(raw_dir / "application_train.csv")
    pd.concat([train, train.iloc[[0]]]).to_csv(raw_dir / "application_train.csv", index=False)
    with pytest.raises(ValueError, match=r"SK_ID_CURR en double.*\[1\]"):
        build_features(raw_dir)


def test_build_features_refuse_une_demande_commune_a_train_et_test(raw_dir: Path) -> None:
    """Une demande présente dans train et dans test serait comptée deux fois : refus."""
    test = pd.read_csv(raw_dir / "application_test.csv")
    test.assign(SK_ID_CURR=2).to_csv(raw_dir / "application_test.csv", index=False)
    with pytest.raises(ValueError, match=r"SK_ID_CURR en double.*\[2\]"):
        build_features(raw_dir)


def test_build_features_refuse_une_cible_manquante_dans_train(raw_dir: Path) -> None:
    """Une demande de train sans TARGET basculerait dans test : la séparation est refusée."""
    train = pd.read_csv(raw_dir / "application_train.csv")
    train.assign(TARGET=[0.0, np.nan, 0.0]).to_csv(raw_dir / "application_train.csv", index=False)
    with pytest.raises(ValueError, match="TARGET"):
        build_features(raw_dir)


def test_controle_du_nombre_de_demandes_apres_jointure() -> None:
    """Le contrôle de cardinalité signale l'étape fautive et les effectifs observés."""
    data = pd.DataFrame({"A": [1, 2, 3]})
    _check_request_count(data, expected=3, step="jointure")  # effectif conforme : aucune erreur
    with pytest.raises(ValueError, match=r"jointure.*3 demandes au lieu de 2"):
        _check_request_count(data, expected=2, step="jointure")
