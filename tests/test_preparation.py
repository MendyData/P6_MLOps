"""Tests de la préparation : séparation du holdout et statut des échéances.

Exécution depuis la racine du projet : uv run pytest
"""

import numpy as np
import pandas as pd

from src.dataset import split_holdout
from src.features import installments_features, instalment_status


def test_split_holdout_is_reproducible_disjoint_and_stratified():
    # 1 000 demandes, 8 % de défauts : même résultat à chaque appel, parties disjointes,
    # taux de défaut conservé dans les deux parties (stratification)
    ids = pd.Series(np.arange(100_000, 101_000))
    target = pd.Series((np.arange(1_000) % 25 < 2).astype(int))
    dev, holdout = split_holdout(ids, target)
    dev_again, holdout_again = split_holdout(ids, target)

    assert np.array_equal(holdout, holdout_again) and np.array_equal(dev, dev_again)
    assert len(np.intersect1d(dev, holdout)) == 0 and len(dev) + len(holdout) == 1_000
    assert len(holdout) == 200
    rate = target.set_axis(ids)
    assert rate[holdout].mean() == rate[dev].mean() == 0.08


def _payments(rows):
    """Table installments_payments minimale : une ligne par paiement."""
    columns = [
        "SK_ID_CURR",
        "SK_ID_PREV",
        "NUM_INSTALMENT_VERSION",
        "NUM_INSTALMENT_NUMBER",
        "DAYS_INSTALMENT",
        "AMT_INSTALMENT",
        "DAYS_ENTRY_PAYMENT",
        "AMT_PAYMENT",
    ]
    return pd.DataFrame(rows, columns=columns)


def test_instalment_status_covers_each_case():
    payments = _payments(
        [
            # échéance 1 : payée en deux fois, à temps ; en flottants, 0.1 + 0.7 < 0.8 (écart d'arrondi)
            (1, 10, 1, 1, -100, 0.8, -105, 0.1),
            (1, 10, 1, 1, -100, 0.8, -101, 0.7),
            # échéance 2 : payée intégralement, en retard
            (1, 10, 1, 2, -70, 50.0, -60, 50.0),
            # échéance 3 : payée à moitié
            (1, 10, 1, 3, -40, 50.0, -40, 25.0),
            # échéance 4 : aucun paiement enregistré
            (1, 10, 1, 4, -10, 50.0, np.nan, np.nan),
            # échéance 5 : due après la demande
            (1, 10, 1, 5, 20, 50.0, np.nan, np.nan),
        ]
    )
    status = instalment_status(payments).sort_values("due_day")["status"].tolist()
    assert status == ["a_temps", "en_retard", "partielle", "sans_paiement", "non_echue"]

    # Agrégats : calculés sur les 4 échéances échues, chacune dans une seule part
    agg = installments_features(payments).loc[1]
    assert agg["INST_COUNT"] == 4
    assert agg["INST_LATE_SHARE"] == agg["INST_PARTIAL_SHARE"] == 0.25
    assert agg["INST_UNPAID_COUNT"] == 1
    assert agg["INST_DAYS_LATE_MAX"] == 10
