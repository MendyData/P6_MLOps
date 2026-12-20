"""Tests des métriques d'évaluation : chaque valeur comparée à un calcul fait à la main.

Ces tests vérifient la justesse des calculs, pas un niveau de performance : aucun seuil de
qualité de modèle n'est imposé ici.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from src.config import COST_FN, COST_FP
from src.modeling.train import UNKNOWN_COHORT, BusinessCost, CohortReport, ScoreEvaluator

# 6 demandes : 2 en défaut (TARGET = 1), 4 sans difficulté
Y_TRUE = np.array([1, 1, 0, 0, 0, 0])
PROBA = np.array([0.9, 0.3, 0.6, 0.2, 0.1, 0.4])
THRESHOLD = 0.5
# Au seuil 0,5 : prédits 1 = {0,9 ; 0,6} -> TP = 1, FN = 1 (0,3), FP = 1 (0,6), TN = 3


def test_couts_par_defaut_fn_10_fp_1() -> None:
    """Hypothèse métier du projet : un FN coûte 10, un FP coûte 1 (valeurs figées par conftest.py)."""
    assert (COST_FN, COST_FP) == (10.0, 1.0)
    assert (BusinessCost().cost_fn, BusinessCost().cost_fp) == (COST_FN, COST_FP)


def test_evaluate_matrice_de_confusion_et_cout() -> None:
    """FN, FP, TN, TP et coût = 10 x FN + 1 x FP, total et moyen."""
    metrics = ScoreEvaluator(BusinessCost(cost_fn=10, cost_fp=1)).evaluate(Y_TRUE, PROBA, THRESHOLD)
    assert (metrics["tp"], metrics["fn"], metrics["fp"], metrics["tn"]) == (1, 1, 1, 3)
    assert metrics["cost_total"] == 11.0
    assert metrics["cost_mean"] == pytest.approx(11 / 6)


def test_evaluate_couts_non_par_defaut() -> None:
    """Coûts FN = 5 et FP = 2 transmis : coût = 5 x FN + 2 x FP exactement (1 FN, 1 FP -> 7)."""
    metrics = ScoreEvaluator(BusinessCost(cost_fn=5, cost_fp=2)).evaluate(Y_TRUE, PROBA, THRESHOLD)
    assert metrics["cost_total"] == 5 * metrics["fn"] + 2 * metrics["fp"] == 7.0
    assert metrics["cost_mean"] == pytest.approx(7 / 6)


def test_evaluate_metriques_de_decision() -> None:
    """Précision, rappel, F1 et accuracy au seuil, calculés à la main."""
    metrics = ScoreEvaluator().evaluate(Y_TRUE, PROBA, THRESHOLD)
    assert metrics["precision"] == pytest.approx(1 / 2)  # TP / (TP + FP)
    assert metrics["recall"] == pytest.approx(1 / 2)  # TP / (TP + FN)
    assert metrics["f1"] == pytest.approx(1 / 2)
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["threshold"] == THRESHOLD


def test_evaluate_lecture_metier_de_la_decision() -> None:
    """Taux de refus et taux de difficultés parmi les demandes acceptées, calculés à la main."""
    metrics = ScoreEvaluator().evaluate(Y_TRUE, PROBA, THRESHOLD)
    # Refusées (p >= 0,5) : 0,9 et 0,6 -> 2 / 6 ; acceptées : 0,3 (défaut), 0,2, 0,1, 0,4 -> 1 / 4
    assert metrics["refusal_rate"] == pytest.approx(2 / 6)
    assert metrics["accepted_default_rate"] == pytest.approx(1 / 4)


def test_evaluate_taux_de_defaut_des_acceptes_indefini_si_tout_est_refuse() -> None:
    """Seuil nul : toutes les demandes sont refusées, le taux des acceptées n'est pas défini."""
    metrics = ScoreEvaluator().evaluate(Y_TRUE, PROBA, threshold=0.0)
    assert metrics["refusal_rate"] == 1.0
    assert np.isnan(metrics["accepted_default_rate"])


def test_evaluate_metriques_de_classement_et_probabilites() -> None:
    """ROC-AUC (paires bien ordonnées), PR-AUC et score de Brier, calculés à la main."""
    metrics = ScoreEvaluator().evaluate(Y_TRUE, PROBA, THRESHOLD)
    # 8 paires (défaut, non-défaut) : 0,9 bat les 4 ; 0,3 bat 0,2 et 0,1 -> 6 / 8
    assert metrics["roc_auc"] == pytest.approx(6 / 8)
    # Précision moyenne : rang 1 (0,9) précision 1 ; rang 4 (0,3) précision 2/4 -> (1 + 0,5) / 2
    assert metrics["pr_auc"] == pytest.approx(0.75)
    assert metrics["brier"] == pytest.approx(np.mean((PROBA - Y_TRUE) ** 2))
    assert 0.0 < metrics["log_loss"] < np.inf


def test_seuil_inclusif() -> None:
    """Probabilité égale au seuil : la demande est classée 1 (refus), conformément à la règle."""
    metrics = ScoreEvaluator().evaluate(np.array([1, 0]), np.array([0.5, 0.2]), threshold=0.5)
    assert (metrics["tp"], metrics["fn"]) == (1, 0)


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


def test_politique_triviale_avec_les_couts_du_projet() -> None:
    """Taux de défaut 8 % : tout accepter coûte 0,8, tout refuser 0,92 -> référence 0,8."""
    y_true = np.array([1] * 8 + [0] * 92)
    assert BusinessCost().trivial_policy_cost(y_true) == pytest.approx(0.8)


# Probabilités invalides : NaN (prédiction manquante) ou valeur hors de [0, 1]
INVALID_PROBA = [
    pytest.param(np.array([np.nan, 0.3, 0.6, 0.2]), id="nan"),
    pytest.param(np.array([1.2, 0.3, 0.6, 0.2]), id="superieure_a_1"),
    pytest.param(np.array([0.9, -0.1, 0.6, 0.2]), id="negative"),
]
Y_INVALID = np.array([1, 1, 0, 0])


@pytest.mark.parametrize("proba", INVALID_PROBA)
def test_cost_curve_refuse_les_probabilites_invalides(proba: np.ndarray) -> None:
    """Un positif NaN ne serait jamais compté en FN : le coût serait faux sans alerte."""
    with pytest.raises(ValueError, match="probabilit"):
        BusinessCost().curve(Y_INVALID, proba)


@pytest.mark.parametrize("proba", INVALID_PROBA)
def test_best_threshold_refuse_les_probabilites_invalides(proba: np.ndarray) -> None:
    """Le seuil choisi sur des probabilités invalides serait faux : erreur explicite."""
    with pytest.raises(ValueError, match="probabilit"):
        BusinessCost().best_threshold(Y_INVALID, proba)


@pytest.mark.parametrize("proba", INVALID_PROBA)
def test_evaluate_refuse_les_probabilites_invalides(proba: np.ndarray) -> None:
    """Métriques calculées sur des probabilités invalides : erreur explicite."""
    with pytest.raises(ValueError, match="probabilit"):
        ScoreEvaluator().evaluate(Y_INVALID, proba, THRESHOLD)


@pytest.mark.parametrize("label", [0, 1])
def test_evaluate_refuse_une_seule_classe(label: int) -> None:
    """Jeu sans défaut (ou sans non-défaut) : AUC et log loss indéfinies, erreur lisible."""
    with pytest.raises(ValueError, match="une seule classe"):
        ScoreEvaluator().evaluate(np.full(4, label), np.array([0.9, 0.3, 0.6, 0.2]), THRESHOLD)


@pytest.mark.parametrize("label", [0, 1])
def test_best_threshold_refuse_une_seule_classe(label: int) -> None:
    """Sans les deux classes, le seuil optimal est dégénéré (0 ou 1) : erreur lisible."""
    with pytest.raises(ValueError, match="une seule classe"):
        BusinessCost().best_threshold(np.full(4, label), np.array([0.9, 0.3, 0.6, 0.2]))


def test_evaluate_sans_prediction_positive_ne_previent_pas() -> None:
    """Aucune demande prédite 1 : précision, rappel et F1 valent 0, sans avertissement sklearn."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        metrics = ScoreEvaluator().evaluate(Y_TRUE, PROBA, threshold=0.95)
    assert (metrics["precision"], metrics["recall"], metrics["f1"]) == (0.0, 0.0, 0.0)


# --- Coût par demande et sa dispersion (tolérance de la garde, ADR-0009) -------


def test_couts_par_demande_calcul_a_la_main() -> None:
    """Coût de chaque demande : 10 pour un FN, 1 pour un FP, 0 pour une bonne décision."""
    y_pred = (PROBA >= THRESHOLD).astype(int)
    costs = BusinessCost(cost_fn=10, cost_fp=1).per_application_costs(Y_TRUE, y_pred)
    np.testing.assert_array_equal(costs, [0.0, 10.0, 1.0, 0.0, 0.0, 0.0])
    # Leur moyenne est le coût moyen de la matrice de confusion
    assert costs.mean() == BusinessCost(cost_fn=10, cost_fp=1).compute(Y_TRUE, y_pred)["cost_mean"]


def test_ecart_type_du_cout_par_demande() -> None:
    """Écart-type corrigé (ddof = 1) des coûts par demande [10, 1, 0, 0] : racine(70,75 / 3)."""
    cost = BusinessCost(cost_fn=10, cost_fp=1)
    assert cost.cost_std([1, 0, 0, 1], [0, 1, 0, 1]) == pytest.approx((70.75 / 3) ** 0.5)


def test_ecart_type_du_cout_demande_deux_demandes() -> None:
    """Une seule demande : écart-type indéfini, erreur explicite plutôt qu'un NaN."""
    with pytest.raises(ValueError, match="au moins deux demandes"):
        BusinessCost().cost_std([1], [0])


@pytest.mark.parametrize(
    ("y_true", "y_pred", "message"),
    [
        ([1, 0, 2], [0, 1, 0], "étiquettes"),
        ([1, 0, 0], [0, 1, 0.5], "décisions"),
        ([1, 0, 0], [0, 1], "longueurs"),
    ],
    ids=["etiquette_2", "decision_0_5", "longueurs_differentes"],
)
@pytest.mark.parametrize("method", ["compute", "per_application_costs"])
def test_couts_refusent_les_entrees_invalides(y_true, y_pred, message: str, method: str) -> None:
    """Étiquettes ou décisions hors de {0, 1}, longueurs différentes : erreur qui nomme la donnée.

    Sans ce contrôle, compute ne compterait l'étiquette 2 ni en FN ni en FP, mais la garderait
    au dénominateur : coût moyen faux sans alerte.
    """
    with pytest.raises(ValueError, match=message):
        getattr(BusinessCost(), method)(y_true, y_pred)


@pytest.mark.parametrize(
    ("y_true", "proba", "message"),
    [
        ([1, 0, 2, 0, 1, 0], PROBA, "étiquettes"),
        (Y_TRUE[:-1], PROBA, "longueurs"),
    ],
    ids=["etiquette_2", "longueurs_differentes"],
)
def test_evaluate_refuse_les_entrees_invalides(y_true, proba, message: str) -> None:
    """Mêmes contrôles d'entrée que le coût métier, avant tout calcul de métrique."""
    with pytest.raises(ValueError, match=message):
        ScoreEvaluator().evaluate(y_true, proba, THRESHOLD)


# --- Validations de la courbe de coût -------------------------------------------


@pytest.mark.parametrize(
    "labels",
    [[1, 1, 0, 0, 0, 2], [1, 1, 0, 0, 0, -1], [1, 1, 0, 0, 0, np.nan]],
    ids=["deux", "moins_un", "manquante"],
)
def test_cost_curve_refuse_les_etiquettes_hors_de_0_1(labels: list[float]) -> None:
    """Une étiquette 2 ou manquante ne serait comptée ni en FN ni en FP : coût et seuil faux sans alerte."""
    with pytest.raises(ValueError, match="étiquettes"):
        BusinessCost().curve(labels, PROBA)


def test_cost_curve_refuse_des_longueurs_differentes() -> None:
    """Étiquettes et probabilités doivent décrire les mêmes demandes."""
    with pytest.raises(ValueError, match="longueurs"):
        BusinessCost().curve(Y_TRUE, PROBA[:-1])


def test_cost_curve_accepte_des_etiquettes_booleennes_ou_flottantes() -> None:
    """0/1 entiers, flottants ou booléens : même courbe."""
    reference = BusinessCost().curve(Y_TRUE, PROBA)
    pd.testing.assert_frame_equal(BusinessCost().curve(Y_TRUE.astype(float), PROBA), reference)
    pd.testing.assert_frame_equal(BusinessCost().curve(Y_TRUE.astype(bool), PROBA), reference)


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


def cohort_table(min_auc_size: int = 2) -> pd.DataFrame:
    """Rapport par cohorte des 8 demandes ci-dessus (coûts 10 / 1)."""
    report = CohortReport(BusinessCost(cost_fn=10, cost_fp=1), min_auc_size=min_auc_size)
    return report.table(COHORT_FEATURES, COHORT_Y, COHORT_PROBA, COHORT_THRESHOLD)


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


def test_taux_indefinis_restent_nan() -> None:
    """Aucun défaut : rappel indéfini ; aucun refus : précision indéfinie (NaN, et non zéro)."""
    table = cohort_table()
    # 60 ans et plus : une demande sans défaut (0,3, acceptée)
    row = table.loc[("tranche_age", "60 ans et plus")]
    assert np.isnan(row["rappel"]) and np.isnan(row["precision"])
    assert row["taux_refus"] == 0 and row["taux_defaut_acceptes"] == 0


@pytest.mark.parametrize("column", ["NAME_CONTRACT_TYPE", "CODE_GENDER", "DAYS_BIRTH"])
def test_cohortes_refusent_une_variable_absente(column: str) -> None:
    """Variable de cohorte absente : erreur qui la nomme."""
    with pytest.raises(ValueError, match=column):
        CohortReport().table(COHORT_FEATURES.drop(columns=column), COHORT_Y, COHORT_PROBA, 0.5)


def test_cohortes_refusent_des_longueurs_differentes() -> None:
    """Variables, étiquettes et probabilités doivent décrire les mêmes demandes."""
    with pytest.raises(ValueError, match="longueurs"):
        CohortReport().table(COHORT_FEATURES, COHORT_Y[:-1], COHORT_PROBA, 0.5)


def test_cohortes_refusent_un_jeu_vide() -> None:
    """Aucune demande : erreur explicite plutôt qu'une table vide sans index."""
    with pytest.raises(ValueError, match="aucune demande"):
        CohortReport().table(COHORT_FEATURES.iloc[0:0], COHORT_Y[:0], COHORT_PROBA[:0], 0.5)


@pytest.mark.parametrize("argument", ["y_true", "proba"])
def test_cohortes_refusent_un_index_non_aligne(argument: str) -> None:
    """Series indexée autrement que les variables : cohortes fausses sans alerte, donc refusée."""
    values = {
        "y_true": pd.Series(COHORT_Y, index=COHORT_FEATURES.index),
        "proba": pd.Series(COHORT_PROBA, index=COHORT_FEATURES.index),
    }
    values[argument] = values[argument].iloc[::-1]  # mêmes demandes, ordre inversé
    with pytest.raises(ValueError, match="index"):
        CohortReport().table(COHORT_FEATURES, values["y_true"], values["proba"], 0.5)


def test_cohortes_acceptent_des_series_alignees() -> None:
    """Series indexées comme les variables (cas du notebook 03) : même table qu'avec des tableaux."""
    table = CohortReport(min_auc_size=2).table(
        COHORT_FEATURES,
        pd.Series(COHORT_Y, index=COHORT_FEATURES.index),
        pd.Series(COHORT_PROBA, index=COHORT_FEATURES.index),
        COHORT_THRESHOLD,
    )
    pd.testing.assert_frame_equal(table, cohort_table())


def test_tranche_d_age_borne_basse_incluse() -> None:
    """30,0 ans exactement (-10 957,5 jours) appartient à « 30 à 39 ans », un jour de moins non."""
    bands = CohortReport.age_band(pd.Series([-10_957.5, -10_956.5], name="DAYS_BIRTH"))
    assert bands.tolist() == ["30 à 39 ans", "moins de 30 ans"]


def test_auc_indefinie_pour_une_cohorte_sans_defaut() -> None:
    """Cohorte assez grande mais d'une seule classe : AUC NaN, au lieu de l'erreur de sklearn."""
    features = COHORT_FEATURES.assign(NAME_CONTRACT_TYPE=["Cash loans"] * 4 + ["Revolving loans"] * 4)
    labels = np.array([1, 0, 1, 0, 0, 0, 0, 0])  # « Revolving loans » : 4 demandes, aucun défaut
    report = CohortReport(BusinessCost(cost_fn=10, cost_fp=1), min_auc_size=2)
    table = report.table(features, labels, COHORT_PROBA, COHORT_THRESHOLD)
    assert np.isnan(table.loc[("type_contrat", "Revolving loans"), "roc_auc"])
    assert not np.isnan(table.loc[("type_contrat", "Cash loans"), "roc_auc"])


@pytest.mark.parametrize("days_birth", [0, 100])
def test_tranche_d_age_refuse_un_age_invalide(days_birth: int) -> None:
    """DAYS_BIRTH positif ou nul (âge négatif ou nul) : donnée invalide, pas « moins de 30 ans »."""
    with pytest.raises(ValueError, match="DAYS_BIRTH"):
        CohortReport.age_band(pd.Series([-12_000, days_birth], name="DAYS_BIRTH"))


def test_cohortes_refusent_un_effectif_minimal_invalide() -> None:
    """Une AUC demande au moins deux demandes."""
    with pytest.raises(ValueError, match="min_auc_size"):
        CohortReport(min_auc_size=1)
