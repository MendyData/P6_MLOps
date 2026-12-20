"""Tests du coût métier, du choix du seuil et des métriques d'évaluation.

Chaque valeur est comparée à un calcul fait à la main. Ces tests vérifient la justesse des
calculs, pas un niveau de performance : aucun seuil de qualité de modèle n'est imposé ici.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from src.modeling.train import THRESHOLDS, UNKNOWN_COHORT, BusinessCost, CohortReport, ScoreEvaluator

# 6 demandes : 2 en défaut (TARGET = 1), 4 sans difficulté
Y_TRUE = np.array([1, 1, 0, 0, 0, 0])
PROBA = np.array([0.9, 0.3, 0.6, 0.2, 0.1, 0.4])
THRESHOLD = 0.5
# Au seuil 0,5 : prédits 1 = {0,9 ; 0,6} -> TP = 1, FN = 1 (0,3), FP = 1 (0,6), TN = 3


# --- Coût métier et seuil ----------------------------------------------------------


@pytest.mark.parametrize(
    ("cost", "seed"),
    [
        # Probabilités arrondies à 2 décimales : la plupart tombent exactement sur un seuil de la
        # grille, la règle « 1 si p >= seuil » doit être appliquée de la même façon des deux côtés
        pytest.param(BusinessCost(cost_fn=10, cost_fp=1), 3, id="couts_du_projet_avec_ex_aequo"),
        # Coûts différents de 10 et 1 : la courbe suit les coûts transmis
        pytest.param(BusinessCost(cost_fn=3, cost_fp=2), 2, id="couts_transmis"),
    ],
)
def test_courbe_de_cout_identique_a_la_matrice_de_confusion(cost: BusinessCost, seed: int) -> None:
    """La courbe vectorisée donne, à chaque seuil de la grille, les FN, FP et coûts de compute."""
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, 2, 1_000)
    proba = np.round(rng.random(1_000), 2)
    assert np.isin(proba, THRESHOLDS).mean() > 0.9  # ex aequo effectivement présents
    for _, row in cost.curve(y_true, proba).iterrows():
        expected = cost.compute(y_true, (proba >= row["threshold"]).astype(int))
        assert (row["fn"], row["fp"], row["cost_total"]) == (
            expected["fn"],
            expected["fp"],
            expected["cost_total"],
        )
        assert row["cost_total"] == cost.cost_fn * expected["fn"] + cost.cost_fp * expected["fp"]


def test_meilleur_seuil_suit_le_ratio_des_couts() -> None:
    """Plus un faux négatif coûte cher, plus le seuil optimal est bas.

    Défauts à 0,3 et 0,8 ; non-défauts à 0,1, 0,4, 0,5 et 0,6. FN à 2 : refuser seulement 0,8
    (seuil 0,605) coûte 1 FN x 2 = 2, contre 3 FP = 3 pour refuser aussi 0,3 (seuil 0,105).
    FN à 20 : le seuil 0,105 (3 FP = 3) bat 1 FN = 20.
    """
    y_true = np.array([1, 1, 0, 0, 0, 0])
    proba = np.array([0.3, 0.8, 0.1, 0.4, 0.5, 0.6])
    low_cost_threshold, _ = BusinessCost(cost_fn=2, cost_fp=1).best_threshold(y_true, proba)
    high_cost_threshold, _ = BusinessCost(cost_fn=20, cost_fp=1).best_threshold(y_true, proba)
    assert (high_cost_threshold, low_cost_threshold) == pytest.approx((0.105, 0.605))


def test_meilleur_seuil_minimise_le_cout_sur_une_grille() -> None:
    """Le seuil retenu a un coût inférieur ou égal à celui de tout autre seuil de la grille."""
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 2, 300)
    proba = np.clip(y_true * 0.3 + rng.random(300) * 0.7, 0, 1)
    threshold, cost_mean = BusinessCost().best_threshold(y_true, proba)
    for other in np.linspace(0.05, 0.95, 19):
        assert cost_mean <= BusinessCost().compute(y_true, (proba >= other).astype(int))["cost_mean"] + 1e-12
    assert cost_mean == pytest.approx(
        BusinessCost().compute(y_true, (proba >= threshold).astype(int))["cost_mean"]
    )


def test_politique_triviale_la_moins_couteuse() -> None:
    """Référence sans modèle : le moins coûteux de « tout accepter » et « tout refuser »."""
    cost = BusinessCost(cost_fn=10, cost_fp=1)
    # 8 % de défauts : tout accepter coûte 0,8, tout refuser 0,92
    assert cost.trivial_policy_cost(np.array([1] * 8 + [0] * 92)) == pytest.approx(0.8)
    # Défauts majoritaires : tout refuser devient la politique la moins coûteuse
    assert cost.trivial_policy_cost(np.array([1] * 60 + [0] * 40)) == pytest.approx(0.4)


def test_couts_par_demande_et_ecart_type() -> None:
    """Coût de chaque demande (10 par FN, 1 par FP, 0 sinon) et son écart-type corrigé (ADR-0009)."""
    cost = BusinessCost(cost_fn=10, cost_fp=1)
    y_pred = (PROBA >= THRESHOLD).astype(int)
    costs = cost.per_application_costs(Y_TRUE, y_pred)
    np.testing.assert_array_equal(costs, [0.0, 10.0, 1.0, 0.0, 0.0, 0.0])
    # Leur moyenne est le coût moyen de la matrice de confusion
    assert costs.mean() == cost.compute(Y_TRUE, y_pred)["cost_mean"]
    # Coûts par demande [10, 1, 0, 0] : moyenne 2,75, écart-type racine(70,75 / 3) (ddof = 1)
    assert cost.cost_std([1, 0, 0, 1], [0, 1, 0, 1]) == pytest.approx((70.75 / 3) ** 0.5)


# --- Métriques au seuil -------------------------------------------------------------


def test_evaluation_calculee_a_la_main() -> None:
    """Matrice de confusion, coût, décision, lecture métier, classement et probabilités au seuil 0,5."""
    metrics = ScoreEvaluator(BusinessCost(cost_fn=10, cost_fp=1)).evaluate(Y_TRUE, PROBA, THRESHOLD)
    assert (metrics["tp"], metrics["fn"], metrics["fp"], metrics["tn"]) == (1, 1, 1, 3)
    assert metrics["cost_total"] == 11.0 and metrics["cost_mean"] == pytest.approx(11 / 6)
    assert metrics["precision"] == pytest.approx(1 / 2)  # TP / (TP + FP)
    assert metrics["recall"] == pytest.approx(1 / 2)  # TP / (TP + FN)
    assert metrics["f1"] == pytest.approx(1 / 2)
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["threshold"] == THRESHOLD
    # Refusées (p >= 0,5) : 0,9 et 0,6 -> 2 / 6 ; acceptées : 0,3 (défaut), 0,2, 0,1, 0,4 -> 1 / 4
    assert metrics["refusal_rate"] == pytest.approx(2 / 6)
    assert metrics["accepted_default_rate"] == pytest.approx(1 / 4)
    # 8 paires (défaut, non-défaut) : 0,9 bat les 4 ; 0,3 bat 0,2 et 0,1 -> 6 / 8
    assert metrics["roc_auc"] == pytest.approx(6 / 8)
    # Précision moyenne : rang 1 (0,9) précision 1 ; rang 4 (0,3) précision 2/4 -> (1 + 0,5) / 2
    assert metrics["pr_auc"] == pytest.approx(0.75)
    assert metrics["brier"] == pytest.approx(np.mean((PROBA - Y_TRUE) ** 2))
    assert 0.0 < metrics["log_loss"] < np.inf


def test_evaluation_suit_les_couts_transmis() -> None:
    """Coûts FN = 5 et FP = 2 : coût = 5 x FN + 2 x FP exactement (1 FN, 1 FP -> 7)."""
    metrics = ScoreEvaluator(BusinessCost(cost_fn=5, cost_fp=2)).evaluate(Y_TRUE, PROBA, THRESHOLD)
    assert metrics["cost_total"] == 7.0 and metrics["cost_mean"] == pytest.approx(7 / 6)


def test_seuil_inclusif() -> None:
    """Probabilité égale au seuil : la demande est classée 1 (refus), conformément à la règle."""
    metrics = ScoreEvaluator().evaluate(np.array([1, 0]), np.array([0.5, 0.2]), threshold=0.5)
    assert (metrics["tp"], metrics["fn"]) == (1, 0)


def test_taux_de_defaut_des_acceptes_indefini_si_tout_est_refuse() -> None:
    """Seuil nul : toutes les demandes sont refusées, le taux des acceptées n'est pas défini."""
    metrics = ScoreEvaluator().evaluate(Y_TRUE, PROBA, threshold=0.0)
    assert metrics["refusal_rate"] == 1.0
    assert np.isnan(metrics["accepted_default_rate"])


def test_sans_prediction_positive_aucun_avertissement() -> None:
    """Aucune demande prédite 1 : précision, rappel et F1 valent 0, sans avertissement sklearn."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        metrics = ScoreEvaluator().evaluate(Y_TRUE, PROBA, threshold=0.95)
    assert (metrics["precision"], metrics["recall"], metrics["f1"]) == (0.0, 0.0, 0.0)


# --- Entrées invalides -------------------------------------------------------------

Y_INVALID = np.array([1, 1, 0, 0])
PROBA_VALID = np.array([0.9, 0.3, 0.6, 0.2])


@pytest.mark.parametrize(
    ("function", "arguments", "message"),
    [
        # Une étiquette 2 ne serait comptée ni en FN ni en FP mais resterait au dénominateur
        pytest.param(BusinessCost().compute, ([1, 0, 2], [0, 1, 0]), "étiquettes", id="cout_etiquette_2"),
        pytest.param(BusinessCost().compute, ([1, 0, 0], [0, 1, 0.5]), "décisions", id="cout_decision_0_5"),
        pytest.param(
            BusinessCost().per_application_costs,
            ([1, 0, 0], [0, 1]),
            "longueurs",
            id="couts_longueurs_differentes",
        ),
        pytest.param(
            BusinessCost().cost_std, ([1], [0]), "au moins deux demandes", id="ecart_type_une_demande"
        ),
        pytest.param(
            BusinessCost().curve, ([1, 1, 0, 0, 0, np.nan], PROBA), "étiquettes", id="courbe_etiquette_nan"
        ),
        # Un défaut de probabilité NaN ne serait jamais compté en FN : coût faux sans alerte
        pytest.param(
            BusinessCost().curve, (Y_INVALID, [np.nan, 0.3, 0.6, 0.2]), "manquante", id="courbe_proba_nan"
        ),
        pytest.param(
            BusinessCost().curve,
            (Y_INVALID, [0.9, -0.1, 0.6, 0.2]),
            "hors de \\[0, 1\\]",
            id="courbe_proba_negative",
        ),
        pytest.param(
            BusinessCost().best_threshold,
            (Y_INVALID, [1.2, 0.3, 0.6, 0.2]),
            "hors de \\[0, 1\\]",
            id="seuil_proba_1_2",
        ),
        # Sans les deux classes, le seuil optimal est dégénéré (0 ou 1)
        pytest.param(
            BusinessCost().best_threshold,
            (np.zeros(4), PROBA_VALID),
            "une seule classe",
            id="seuil_une_classe",
        ),
        pytest.param(
            ScoreEvaluator().evaluate,
            (np.ones(4), PROBA_VALID, THRESHOLD),
            "une seule classe",
            id="evaluation_une_classe",
        ),
        pytest.param(
            ScoreEvaluator().evaluate,
            (Y_INVALID, [np.nan, 0.3, 0.6, 0.2], THRESHOLD),
            "manquante",
            id="evaluation_proba_nan",
        ),
        pytest.param(
            ScoreEvaluator().evaluate,
            ([1, 0, 2, 0, 1, 0], PROBA, THRESHOLD),
            "étiquettes",
            id="evaluation_etiquette_2",
        ),
        pytest.param(
            ScoreEvaluator().evaluate,
            (Y_TRUE[:-1], PROBA, THRESHOLD),
            "longueurs",
            id="evaluation_longueurs_differentes",
        ),
    ],
)
def test_entrees_invalides_refusees(function, arguments: tuple, message: str) -> None:
    """Étiquette hors de {0, 1}, probabilité NaN ou hors de [0, 1], une seule classe, longueurs
    différentes : erreur explicite avant tout calcul, au lieu d'un coût ou d'un seuil faux."""
    with pytest.raises(ValueError, match=message):
        function(*arguments)


# --- Rapport par cohorte -----------------------------------------------------------

# 8 demandes : contrat, genre (une valeur manquante) et âge (DAYS_BIRTH en jours, négatif)
COHORT_FEATURES = pd.DataFrame(
    {
        "NAME_CONTRACT_TYPE": ["Cash loans"] * 6 + ["Revolving loans"] * 2,
        "CODE_GENDER": ["F", "F", "M", "M", "F", "M", None, "F"],
        "DAYS_BIRTH": [-9_000, -12_000, -15_000, -18_000, -21_000, -24_000, -10_000, np.nan],
    },
    index=pd.Index([11, 12, 13, 14, 15, 16, 17, 18], name="SK_ID_CURR"),
)
COHORT_Y = np.array([1, 0, 1, 0, 0, 0, 1, 0])
COHORT_PROBA = np.array([0.9, 0.2, 0.05, 0.6, 0.1, 0.3, 0.7, 0.4])
COHORT_THRESHOLD = 0.5


def cohort_table(
    min_auc_size: int = 2, features: pd.DataFrame = COHORT_FEATURES, labels=COHORT_Y
) -> pd.DataFrame:
    """Rapport par cohorte des 8 demandes ci-dessus (coûts 10 / 1)."""
    report = CohortReport(BusinessCost(cost_fn=10, cost_fp=1), min_auc_size=min_auc_size)
    return report.table(features, labels, COHORT_PROBA, COHORT_THRESHOLD)


def test_cohortes_par_contrat_genre_et_tranche_d_age() -> None:
    """Une ligne par cohorte de chaque dimension ; valeurs manquantes rangées dans « inconnu »."""
    table = cohort_table()
    assert list(table.index.names) == ["dimension", "cohorte"]
    assert set(table.loc["type_contrat"].index) == {"Cash loans", "Revolving loans"}
    assert set(table.loc["genre"].index) == {"F", "M", UNKNOWN_COHORT}
    assert set(table.loc["tranche_age"].index) == {
        "moins de 30 ans",
        "30 à 39 ans",
        "40 à 49 ans",
        "50 à 59 ans",
        "60 ans et plus",
        UNKNOWN_COHORT,
    }
    # Chaque dimension couvre toutes les demandes une fois et une seule
    assert (table.groupby(level="dimension")["effectif"].sum() == len(COHORT_FEATURES)).all()


def test_tranches_d_age_calcul_a_la_main() -> None:
    """Âge = -DAYS_BIRTH / 365,25 : -9 000 -> 24,6 ans ; -12 000 -> 32,9 ; -18 000 -> 49,3."""
    bands = CohortReport.age_band(COHORT_FEATURES["DAYS_BIRTH"])
    assert bands.tolist() == [
        "moins de 30 ans",
        "30 à 39 ans",
        "40 à 49 ans",
        "40 à 49 ans",
        "50 à 59 ans",
        "60 ans et plus",
        "moins de 30 ans",
        UNKNOWN_COHORT,
    ]
    # Borne basse incluse : 30,0 ans exactement (-10 957,5 jours) appartient à « 30 à 39 ans »
    bands = CohortReport.age_band(pd.Series([-10_957.5, -10_956.5], name="DAYS_BIRTH"))
    assert bands.tolist() == ["30 à 39 ans", "moins de 30 ans"]


def test_metriques_d_une_cohorte_calcul_a_la_main() -> None:
    """Cohorte « Cash loans » : 6 demandes, 2 défauts ; au seuil 0,5, refus = {0,9 ; 0,6}.

    TP = 1 (0,9), FN = 1 (0,05), FP = 1 (0,6) : coût (10 + 1) / 6 ; 2 refus sur 6 ; parmi les
    4 acceptées, 1 défaut ; rappel 1/2 ; précision 1/2.
    """
    row = cohort_table().loc[("type_contrat", "Cash loans")]
    assert row["effectif"] == 6
    assert row["taux_defaut"] == pytest.approx(2 / 6)
    assert row["cout_moyen"] == pytest.approx(11 / 6)
    assert row["taux_refus"] == pytest.approx(2 / 6)
    assert row["taux_defaut_acceptes"] == pytest.approx(1 / 4)
    assert row["rappel"] == pytest.approx(1 / 2)
    assert row["precision"] == pytest.approx(1 / 2)
    # AUC : 8 paires défaut / non-défaut ; 0,9 dépasse les 4 non-défauts, 0,05 aucun
    assert row["roc_auc"] == pytest.approx(4 / 8)


def test_auc_indefinie_pour_une_seule_classe_ou_un_petit_effectif() -> None:
    """AUC seulement si la cohorte a les deux classes et l'effectif minimal ; sinon NaN."""
    table = cohort_table(min_auc_size=3)
    # « inconnu » (genre) : une seule demande, un seul défaut
    assert np.isnan(table.loc[("genre", UNKNOWN_COHORT), "roc_auc"])
    # « Revolving loans » : deux demandes (1 défaut, 1 non-défaut), sous l'effectif minimal de 3
    assert np.isnan(table.loc[("type_contrat", "Revolving loans"), "roc_auc"])
    assert not np.isnan(table.loc[("type_contrat", "Cash loans"), "roc_auc"])
    # Cohorte assez grande mais sans défaut : NaN, au lieu de l'erreur de sklearn
    features = COHORT_FEATURES.assign(NAME_CONTRACT_TYPE=["Cash loans"] * 4 + ["Revolving loans"] * 4)
    table = cohort_table(features=features, labels=np.array([1, 0, 1, 0, 0, 0, 0, 0]))
    assert np.isnan(table.loc[("type_contrat", "Revolving loans"), "roc_auc"])
    assert not np.isnan(table.loc[("type_contrat", "Cash loans"), "roc_auc"])


def test_taux_indefinis_restent_nan() -> None:
    """Aucun défaut : rappel indéfini ; aucun refus : précision indéfinie (NaN, et non zéro)."""
    # 60 ans et plus : une demande sans défaut (0,3, acceptée)
    row = cohort_table().loc[("tranche_age", "60 ans et plus")]
    assert np.isnan(row["rappel"]) and np.isnan(row["precision"])
    assert row["taux_refus"] == 0 and row["taux_defaut_acceptes"] == 0


def test_cohortes_acceptent_des_series_alignees() -> None:
    """Series indexées comme les variables (cas du notebook 03) : même table qu'avec des tableaux."""
    table = CohortReport(min_auc_size=2).table(
        COHORT_FEATURES,
        pd.Series(COHORT_Y, index=COHORT_FEATURES.index),
        pd.Series(COHORT_PROBA, index=COHORT_FEATURES.index),
        COHORT_THRESHOLD,
    )
    pd.testing.assert_frame_equal(table, cohort_table())


@pytest.mark.parametrize(
    ("call", "message"),
    [
        pytest.param(
            lambda: CohortReport().table(
                COHORT_FEATURES.drop(columns="CODE_GENDER"), COHORT_Y, COHORT_PROBA, 0.5
            ),
            "CODE_GENDER",
            id="variable_absente",
        ),
        pytest.param(
            lambda: CohortReport().table(COHORT_FEATURES, COHORT_Y[:-1], COHORT_PROBA, 0.5),
            "longueurs",
            id="longueurs_differentes",
        ),
        pytest.param(
            lambda: CohortReport().table(COHORT_FEATURES.iloc[0:0], COHORT_Y[:0], COHORT_PROBA[:0], 0.5),
            "aucune demande",
            id="jeu_vide",
        ),
        # Mêmes demandes dans un autre ordre : les cohortes mélangeraient les demandes sans alerte
        pytest.param(
            lambda: CohortReport().table(
                COHORT_FEATURES,
                pd.Series(COHORT_Y, index=COHORT_FEATURES.index),
                pd.Series(COHORT_PROBA, index=COHORT_FEATURES.index).iloc[::-1],
                0.5,
            ),
            "index",
            id="index_non_aligne",
        ),
        # Âge nul ou négatif : donnée invalide, pas « moins de 30 ans »
        pytest.param(
            lambda: CohortReport.age_band(pd.Series([-12_000, 0], name="DAYS_BIRTH")),
            "DAYS_BIRTH",
            id="age_invalide",
        ),
        # Une AUC demande au moins deux demandes
        pytest.param(lambda: CohortReport(min_auc_size=1), "min_auc_size", id="effectif_minimal_invalide"),
    ],
)
def test_cohortes_refusent_les_entrees_invalides(call, message: str) -> None:
    """Variable absente, longueurs ou index différents, jeu vide, âge ou effectif minimal invalide :
    erreur explicite."""
    with pytest.raises(ValueError, match=message):
        call()
