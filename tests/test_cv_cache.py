"""Tests du cache des validations croisées.

Les tests utilisent un petit jeu synthétique et un dossier temporaire : aucun cache du
projet n'est lu ni écrit.
Exécution depuis la racine du projet : uv run pytest tests/test_cv_cache.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.modeling import cv_cache
from src.modeling.cv_cache import CrossValidationCache
from src.modeling.train import make_folds, make_preprocessor


@pytest.fixture
def data() -> tuple[pd.DataFrame, pd.Series]:
    """Jeu synthétique déséquilibré : 400 demandes, 3 variables numériques."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, 3)), columns=["a", "b", "c"])
    y = pd.Series((X["a"] + rng.normal(scale=0.5, size=400) > 1.2).astype(int))
    return X, y


def pipeline(c: float = 1.0) -> Pipeline:
    """Régression logistique minimale, construite à neuf à chaque appel."""
    return Pipeline([("pre", make_preprocessor(scale=True)), ("model", LogisticRegression(C=c))])


@pytest.fixture
def counter(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Compte les validations croisées réellement calculées."""
    calls: list[int] = []
    original = cv_cache.cross_validate_oof

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(cv_cache, "cross_validate_oof", counting)
    return calls


def test_second_appel_relu_sans_calcul(tmp_path: Path, data, counter: list[int]) -> None:
    """Même configuration : le résultat est relu à l'identique, sans réentraîner."""
    X, y = data
    folds = make_folds(y, n_splits=3)
    cache = CrossValidationCache(tmp_path)
    first = cache.cross_validate(pipeline(), X, y, folds)
    second = cache.cross_validate(pipeline(), X, y, folds)
    assert len(counter) == 1
    assert not first.from_cache and second.from_cache
    np.testing.assert_array_equal(first.oof, second.oof)
    assert first.fold_auc == second.fold_auc
    assert first.fit_seconds == second.fit_seconds  # durée d'origine conservée


@pytest.mark.parametrize(
    "change",
    ["hyperparametre", "reechantillonnage", "donnees", "plis", "graine"],
)
def test_toute_modification_invalide_le_cache(
    tmp_path: Path, data, counter: list[int], change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hyperparamètre, rééchantillonnage, données, plis ou graine aléatoire : nouveau calcul."""
    X, y = data
    folds = make_folds(y, n_splits=3)
    cache = CrossValidationCache(tmp_path)
    cache.cross_validate(pipeline(), X, y, folds)
    variants = {
        "hyperparametre": lambda: cache.cross_validate(pipeline(c=0.1), X, y, folds),
        "reechantillonnage": lambda: cache.cross_validate(pipeline(), X, y, folds, resample=True),
        "donnees": lambda: cache.cross_validate(pipeline(), X.assign(a=X["a"] * 2), y, folds),
        "plis": lambda: cache.cross_validate(pipeline(), X, y, make_folds(y, n_splits=4)),
        "graine": lambda: (
            monkeypatch.setattr(cv_cache, "RANDOM_STATE", 7),
            cache.cross_validate(pipeline(), X, y, folds),
        )[1],
    }
    result = variants[change]()
    assert len(counter) == 2
    assert not result.from_cache


def test_fichier_corrompu_recalcule(
    tmp_path: Path, data, counter: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    """Un fichier de cache illisible est signalé, ignoré et remplacé, jamais propagé."""
    X, y = data
    folds = make_folds(y, n_splits=3)
    cache = CrossValidationCache(tmp_path)
    cache.cross_validate(pipeline(), X, y, folds)
    for entry in tmp_path.glob("*.joblib"):
        entry.write_bytes(b"corrompu")
    result = cache.cross_validate(pipeline(), X, y, folds)
    assert len(counter) == 2
    assert not result.from_cache
    assert "Cache illisible" in caplog.text
    assert not list(tmp_path.glob("*.tmp"))  # aucun fichier temporaire laissé
