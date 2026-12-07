"""Tests de l'indice de stabilité de population (PSI) : valeurs comparées à un calcul à la main."""

import numpy as np
import pandas as pd
import pytest

from src.monitoring import MISSING_LABEL, MONITOR_MAX, SHARE_FLOOR, PopulationStability

PSI = PopulationStability()


def hand_psi(reference_shares: list[float], current_shares: list[float]) -> float:
    """PSI calculé à la main à partir des parts de chaque classe."""
    reference = np.array(reference_shares) + SHARE_FLOOR
    current = np.array(current_shares) + SHARE_FLOOR
    return float(((current - reference) * np.log(current / reference)).sum())


def test_populations_identiques_psi_nul() -> None:
    """Deux populations de même répartition ont un PSI nul."""
    reference = pd.Series(np.arange(1_000, dtype=float))
    assert PSI.index(reference, reference.sample(frac=1, random_state=0)) == pytest.approx(0.0)


def test_variable_categorielle_calcul_a_la_main() -> None:
    """Modalités a / b : 50 % / 50 % dans la référence, 80 % / 20 % dans la population courante."""
    reference = pd.Series(["a"] * 50 + ["b"] * 50)
    current = pd.Series(["a"] * 80 + ["b"] * 20)
    assert PSI.index(reference, current) == pytest.approx(hand_psi([0.5, 0.5], [0.8, 0.2]))


def test_variable_numerique_binaire_traitee_par_modalites() -> None:
    """Indicateur 0 / 1 (dix valeurs distinctes ou moins) : une classe par valeur, pas de déciles."""
    reference = pd.Series([0] * 80 + [1] * 20)
    current = pd.Series([0] * 50 + [1] * 50)
    table = PSI.table(reference, current)
    assert table.loc[0, "part_reference"] == pytest.approx(0.8 + SHARE_FLOOR)
    assert PSI.index(reference, current) == pytest.approx(hand_psi([0.8, 0.2], [0.5, 0.5]))


def test_classe_absente_d_une_population() -> None:
    """Une modalité absente de la référence compte, sans division par zéro."""
    reference = pd.Series(["a"] * 100)
    current = pd.Series(["a"] * 90 + ["c"] * 10)
    table = PSI.table(reference, current)
    assert table.loc["c", "part_reference"] == pytest.approx(SHARE_FLOOR)
    assert PSI.index(reference, current) == pytest.approx(hand_psi([1.0, 0.0], [0.9, 0.1]))


def test_valeurs_manquantes_forment_une_classe() -> None:
    """Les valeurs manquantes sont une classe : leur apparition est détectée."""
    reference = pd.Series(np.arange(100, dtype=float))
    current = pd.Series(np.r_[np.arange(70, dtype=float), [np.nan] * 30])
    table = PSI.table(reference, current)
    assert table.loc[MISSING_LABEL, "part_courante"] == pytest.approx(0.3 + SHARE_FLOOR)
    assert PSI.index(reference, current) > MONITOR_MAX


def test_valeur_tres_frequente_garde_sa_propre_classe() -> None:
    """70 % de zéros : la classe ]-inf ; 0] ne contient que les zéros (pas de fusion avec la suivante)."""
    reference = pd.Series(np.r_[np.zeros(700), np.arange(1, 301)])
    first_class = PSI.table(reference, reference).iloc[0]
    assert first_class.name.right == 0
    assert first_class["part_reference"] == pytest.approx(0.7 + SHARE_FLOOR)


def test_decalage_d_une_variable_numerique_detecte() -> None:
    """Une population décalée de la moitié de son étendue dépasse le seuil d'écart important."""
    reference = pd.Series(np.arange(1_000, dtype=float))
    assert PSI.index(reference, reference + 500) > MONITOR_MAX


def test_le_psi_est_la_somme_des_contributions() -> None:
    """Le PSI renvoyé est la somme des contributions du tableau détaillé."""
    rng = np.random.default_rng(0)
    reference, current = pd.Series(rng.normal(size=500)), pd.Series(rng.normal(0.3, 1.2, size=500))
    assert PSI.index(reference, current) == pytest.approx(PSI.table(reference, current)["contribution"].sum())


@pytest.mark.parametrize(
    ("psi", "level"),
    [
        (0.05, "stable"),
        (0.1, "stable"),
        (0.2, "à surveiller"),
        (0.25, "à surveiller"),
        (0.3, "écart important"),
    ],
)
def test_lecture_des_seuils_usuels(psi: float, level: str) -> None:
    """Seuils usuels : 0,1 et 0,25 (bornes incluses dans la classe inférieure)."""
    assert PopulationStability.level(psi) == level
