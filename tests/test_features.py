"""Tests des agrégations des tables d'historique : une ligne par client, valeurs attendues.

Exécution depuis la racine du projet : uv run pytest tests/test_features.py
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import HISTORY_TABLES, FeatureBuilder, TableFeatures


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
    agg = TableFeatures.pos_cash(pos)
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
    agg = TableFeatures.credit_card(cards)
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
    agg = TableFeatures.bureau(bureau, balance)
    assert agg.index.is_unique and set(agg.index) == {1, 2}
    assert agg.loc[1, "BUREAU_COUNT"] == 1  # le crédit 101, postérieur, est exclu
    assert agg.loc[1, "BUREAU_HAS_CAR"] == 0
    assert agg.loc[1, "ACTIVE_DEBT_RATIO"] == pytest.approx(0.4)
    assert agg.loc[1, "BB_WORST_STATUS"] == 2  # le statut 5 du crédit exclu n'est pas repris
    assert agg.loc[2, "ACTIVE_COUNT"] == 0 and agg.loc[2, "CLOSED_COUNT"] == 1


def test_bureau_dette_des_credits_clotures_definie_comme_celle_des_actifs() -> None:
    """Dette et part restant due des clôturés : définition des actifs (devise 1, somme, ratio) ;
    NaN sans crédit clôturé ; retard et montant en retard des clôturés toujours absents."""
    balance = pd.DataFrame({"SK_ID_BUREAU": [100], "MONTHS_BALANCE": [-1], "STATUS": ["C"]})

    def aggregates(status: str) -> pd.DataFrame:
        rows = [
            (1, 100, -10, status, "Consumer credit", "currency 1", -400, 1000.0, 250.0, 0.0, 0, 0),
            (1, 101, -10, status, "Credit card", "currency 2", -300, 9000.0, 9000.0, 0.0, 0, 0),
            (2, 200, -30, "Active", "Credit card", "currency 1", -900, 500.0, 100.0, 0.0, 0, 0),
        ]
        return TableFeatures.bureau(_bureau(rows), balance)

    closed, active = aggregates("Closed"), aggregates("Active")
    closed_debt = ["CLOSED_DEBT_SUM", "CLOSED_DEBT_RATIO"]
    active_debt = ["ACTIVE_DEBT_SUM", "ACTIVE_DEBT_RATIO"]
    # Client 1 : seul le crédit en devise 1 entre dans les montants, comme pour les actifs
    assert closed.loc[1, closed_debt].tolist() == pytest.approx([250.0, 0.25])
    assert closed.loc[1, closed_debt].tolist() == active.loc[1, active_debt].tolist()
    # Client 2, sans crédit clôturé : dette inconnue, pas nulle
    assert closed.loc[2, closed_debt].isna().all()
    assert not {"CLOSED_DAY_OVERDUE_MAX", "CLOSED_OVERDUE_SUM"} & set(closed.columns)


def test_bureau_exclut_les_credits_sans_date_de_mise_a_jour_et_le_signale() -> None:
    """Crédit sans date de mise à jour : exclu par prudence, avec un avertissement qui les compte ;
    sans date manquante, le crédit postérieur à la demande est exclu sans avertissement."""
    rows = [
        (1, 100, -10, "Active", "Consumer credit", "currency 1", -400, 1000.0, 400.0, 0.0, 0, 0),
        (1, 101, 5, "Active", "Car loan", "currency 1", -100, 9000.0, 9000.0, 0.0, 0, 0),
        (1, 102, np.nan, "Active", "Mortgage", "currency 1", -50, 5000.0, 5000.0, 0.0, 0, 0),
        (2, 200, -30, "Closed", "Credit card", "currency 1", -900, 500.0, 0.0, 0.0, 0, 1),
    ]
    balance = pd.DataFrame({"SK_ID_BUREAU": [100, 102], "MONTHS_BALANCE": [-1, -1], "STATUS": ["0", "5"]})
    with pytest.warns(UserWarning, match=r"1 crédit\(s\) sans date de mise à jour"):
        agg = TableFeatures.bureau(_bureau(rows), balance)
    assert agg.loc[1, "BUREAU_COUNT"] == 1  # 101 (postérieur) et 102 (sans date) exclus
    assert agg.loc[1, "BUREAU_HAS_MORTGAGE"] == 0
    assert agg.loc[1, "BB_WORST_STATUS"] == 0  # le statut 5 du crédit sans date n'est pas repris
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        agg = TableFeatures.bureau(_bureau([row for row in rows if row[1] != 102]), balance)
    assert agg.loc[1, "BUREAU_COUNT"] == 1


def test_application_nettoie_les_codes_speciaux_et_calcule_les_ratios(raw_dir: Path) -> None:
    """Code 365243, valeurs « inconnu » déguisées et ratios métier ; une ligne par demande.
    Le code 365243 devient une valeur manquante, sans indicateur séparé qui la répéterait."""
    app = TableFeatures.application(pd.read_csv(raw_dir / "application_train.csv"))
    assert app.index.is_unique and list(app.index) == [1, 2, 3]
    assert app["DAYS_EMPLOYED"].isna().tolist() == [False, True, False]
    assert "DAYS_EMPLOYED_ANOM" not in app.columns
    assert pd.isna(app.loc[3, "CODE_GENDER"]) and pd.isna(app.loc[2, "NAME_FAMILY_STATUS"])
    assert app.loc[1, "CREDIT_INCOME_RATIO"] == pytest.approx(2.0)
    assert app.loc[1, "EXT_SOURCE_MEAN"] == pytest.approx(0.6)
    assert app.loc[3, "EXT_SOURCE_COUNT"] == 0 and np.isnan(app.loc[3, "EXT_SOURCE_MEAN"])


def test_aucune_variable_construite_a_partir_de_target(raw_dir: Path) -> None:
    """Les variables ne changent pas si TARGET change : aucune ne dépend de la cible."""
    train = pd.read_csv(raw_dir / "application_train.csv")
    flipped = train.assign(TARGET=1 - train["TARGET"])
    original = TableFeatures.application(train).drop(columns="TARGET")
    pd.testing.assert_frame_equal(original, TableFeatures.application(flipped).drop(columns="TARGET"))


def test_previous_une_ligne_par_client_et_chronologie(raw_dir: Path) -> None:
    """Parts acceptées et refusées, demande la plus récente, motif du dernier refus."""
    agg = TableFeatures.previous(pd.read_csv(raw_dir / "previous_application.csv"))
    assert agg.index.is_unique and set(agg.index) == {1, 2, 99}
    assert agg.loc[1, "PREV_COUNT"] == 2
    assert agg.loc[1, "PREV_REFUSED_SHARE"] == pytest.approx(0.5)
    assert agg.loc[1, "PREV_LAST_STATUS"] == "Refused"
    assert agg.loc[1, "PREV_LAST_REJECT_REASON"] == "HC"
    assert agg.loc[1, "PREV_DAYS_DECISION_LAST"] == 50
    assert agg.loc[1, "APPROVED_TOTAL_COST_RATIO"] == pytest.approx(500 * 12 / 5000)


def test_installments_agrege_les_paiements_par_echeance(raw_dir: Path) -> None:
    """Deux paiements partiels d'une même échéance forment une échéance payée en retard."""
    agg = TableFeatures.installments(pd.read_csv(raw_dir / "installments_payments.csv"))
    assert agg.index.is_unique
    assert agg.loc[1, "INST_COUNT"] == 2  # 2 échéances, pas 3 lignes de paiement
    assert agg.loc[2, "INST_UNPAID_COUNT"] == 1


def test_construction_une_ligne_par_demande_sans_fuite(raw_dir: Path) -> None:
    """Jointures sans duplication ni perte ; TARGET seulement dans train ; historiques absents à 0."""
    train, test = FeatureBuilder(raw_dir).build()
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
def test_construction_refuse_une_demande_commune_a_train_et_test(raw_dir: Path) -> None:
    """Une demande présente dans train et dans test serait comptée deux fois : refus."""
    test = pd.read_csv(raw_dir / "application_test.csv")
    test.assign(SK_ID_CURR=2).to_csv(raw_dir / "application_test.csv", index=False)
    with pytest.raises(ValueError, match=r"SK_ID_CURR en double.*\[2\]"):
        FeatureBuilder(raw_dir).build()


def test_construction_refuse_une_cible_manquante_dans_train(raw_dir: Path) -> None:
    """Une demande de train sans TARGET basculerait dans test : la séparation est refusée."""
    train = pd.read_csv(raw_dir / "application_train.csv")
    train.assign(TARGET=[0.0, np.nan, 0.0]).to_csv(raw_dir / "application_train.csv", index=False)
    with pytest.raises(ValueError, match="TARGET"):
        FeatureBuilder(raw_dir).build()


# ---------------------------------------------------------------------------
# Cas limites des tables d'historique
# ---------------------------------------------------------------------------
# Fichiers d'historique reliés aux demandes par SK_ID_CURR, et famille de variables associée
HISTORY_FILES = {
    "bureau.csv": "BUREAU",
    "previous_application.csv": "PREV",
    "installments_payments.csv": "INST",
    "POS_CASH_balance.csv": "POS",
    "credit_card_balance.csv": "CC",
}


@pytest.mark.parametrize("file_name", list(HISTORY_FILES))
def test_construction_avec_un_historique_vide(raw_dir: Path, file_name: str) -> None:
    """Table d'historique réduite à son en-tête : aucune ligne créée ni perdue, schéma inchangé,
    compteurs à 0. Les lignes de clients sans demande (client 99) sont déjà ignorées par la
    construction de référence."""
    reference_train, reference_test = FeatureBuilder(raw_dir).build()
    pd.read_csv(raw_dir / file_name).iloc[:0].to_csv(raw_dir / file_name, index=False)

    train, test = FeatureBuilder(raw_dir).build()

    assert list(train.index) == [1, 2, 3] and list(test.index) == [4]
    assert list(train.columns) == list(reference_train.columns)
    assert list(test.columns) == list(reference_test.columns)
    family = HISTORY_FILES[file_name]
    data = pd.concat([train.drop(columns="TARGET"), test])
    count_cols = HISTORY_TABLES[family]
    assert (data[count_cols] == 0).all().all()
    assert (data[count_cols].dtypes == "int64").all()
    # Les autres familles ne sont pas affectées
    other = HISTORY_TABLES[next(name for name in HISTORY_TABLES if name != family)]
    pd.testing.assert_frame_equal(train[other], reference_train[other])


def test_construction_client_sans_aucun_historique(raw_dir: Path) -> None:
    """Client 3, absent de toutes les tables d'historique : compteurs et indicateurs de détention
    à 0, parts et ratios manquants (non définis), jamais remplacés par 0. Le premier compteur de
    chaque table suffit à repérer l'absence d'historique : aucun indicateur de présence en double."""
    train, _ = FeatureBuilder(raw_dir).build()
    client = train.loc[3]
    assert not train.columns.str.fullmatch(r"HAS_[A-Z]+_HISTORY").any()
    first_counts = [count_cols[0] for count_cols in HISTORY_TABLES.values()]
    assert (train.loc[2, first_counts] > 0).all()  # client 2, présent dans toutes les tables
    for count_cols in HISTORY_TABLES.values():
        assert (client[count_cols] == 0).all()
    has_cols = [c for c in train.columns if c.startswith("BUREAU_HAS_")]
    assert (client[has_cols] == 0).all()
    shares = ["BUREAU_ACTIVE_SHARE", "PREV_APPROVED_SHARE", "INST_LATE_SHARE", "POS_LATE_SHARE"]
    assert client[[*shares, "CC_UTILISATION_MEAN"]].isna().all()


def test_auc_univariee_garde_le_sens_du_risque_et_compte_les_ex_aequo_pour_moitie() -> None:
    """1 si le risque croît avec la variable, 0 s'il décroît ; même valeur que la formule des
    rangs de Mann-Whitney (ex aequo au rang moyen), sur une variable à nombreux ex aequo."""
    y = pd.Series([0, 0, 1, 1])
    assert TableFeatures.univariate_auc(pd.Series([1.0, 2.0, 3.0, 4.0]), y) == 1.0
    assert TableFeatures.univariate_auc(pd.Series([4.0, 3.0, 2.0, 1.0]), y) == 0.0
    rng = np.random.default_rng(0)
    x = pd.Series(rng.integers(0, 5, 500).astype("float64"))
    y = pd.Series((rng.random(500) < 0.3).astype("int64"))
    ranks, n_bad = x.rank(), int(y.sum())
    mann_whitney = (ranks[y == 1].sum() - n_bad * (n_bad + 1) / 2) / (n_bad * (len(y) - n_bad))
    assert TableFeatures.univariate_auc(x, y) == pytest.approx(mann_whitney)


def test_auc_univariee_ignore_les_manquants_et_vaut_nan_sans_classement_possible() -> None:
    """Seules les lignes renseignées des deux côtés comptent ; NaN pour une variable constante
    ou une seule classe, au lieu d'une erreur ou d'une valeur arbitraire."""
    x = pd.Series([1.0, 2.0, np.nan, 0.0, 9.0])
    y = pd.Series([0.0, 1.0, 0.0, np.nan, 1.0])
    assert TableFeatures.univariate_auc(x, y) == 1.0  # lignes 0, 1 et 4
    assert np.isnan(TableFeatures.univariate_auc(pd.Series([3.0, 3.0, np.nan]), pd.Series([0, 1, 1])))
    assert np.isnan(TableFeatures.univariate_auc(pd.Series([1.0, 2.0, 3.0]), pd.Series([0, 0, 0])))
