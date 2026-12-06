"""Tests du cache des validations croisées.

Les tests utilisent un petit jeu synthétique et un dossier temporaire : aucun cache du
projet n'est lu ni écrit.
Exécution depuis la racine du projet : uv run pytest tests/test_cv_cache.py
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import cache_io
from src.modeling import cv_cache
from src.modeling.cv_cache import CrossValidationCache
from src.modeling.train import CVResult, Folds, make_folds, make_preprocessor

Data = tuple[pd.DataFrame, pd.Series]


@pytest.fixture
def data() -> Data:
    """Jeu synthétique déséquilibré : 400 demandes, 3 variables numériques."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, 3)), columns=["a", "b", "c"])
    y = pd.Series((X["a"] + rng.normal(scale=0.5, size=400) > 1.2).astype(int))
    return X, y


@pytest.fixture
def folds(data: Data) -> Folds:
    """Trois plis stratifiés sur le jeu synthétique."""
    return make_folds(data[1], n_splits=3)


def pipeline(c: float = 1.0) -> Pipeline:
    """Régression logistique minimale, construite à neuf à chaque appel."""
    return Pipeline([("pre", make_preprocessor(scale=True)), ("model", LogisticRegression(C=c))])


@pytest.fixture
def counter(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Compte les validations croisées réellement calculées."""
    calls: list[int] = []
    original = cv_cache.cross_validate_oof

    def counting(*args: Any, **kwargs: Any) -> CVResult:
        """Délègue au calcul réel en comptant l'appel."""
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(cv_cache, "cross_validate_oof", counting)
    return calls


def refuse_replace(source: object, destination: object) -> NoReturn:
    """Remplace os.replace : simule un fichier verrouillé (antivirus, synchronisation OneDrive)."""
    raise PermissionError(13, "Accès refusé")


def test_second_appel_relu_sans_calcul(tmp_path: Path, data: Data, folds: Folds, counter: list[int]) -> None:
    """Même configuration : le résultat est relu à l'identique, sans réentraîner."""
    X, y = data
    cache = CrossValidationCache(tmp_path)
    first = cache.cross_validate(pipeline(), X, y, folds)
    second = cache.cross_validate(pipeline(), X, y, folds)
    assert len(counter) == 1
    assert not first.from_cache and second.from_cache
    np.testing.assert_array_equal(first.oof, second.oof)
    assert first.fold_auc == second.fold_auc
    assert first.fit_seconds == second.fit_seconds  # durée d'origine conservée


Variant = Callable[[CrossValidationCache, pd.DataFrame, pd.Series, Folds], CVResult]
VARIANTS: dict[str, Variant] = {
    "hyperparametre": lambda cache, X, y, folds: cache.cross_validate(pipeline(c=0.1), X, y, folds),
    "reechantillonnage": lambda cache, X, y, folds: cache.cross_validate(
        pipeline(), X, y, folds, resample=True
    ),
    "donnees": lambda cache, X, y, folds: cache.cross_validate(pipeline(), X.assign(a=X["a"] * 2), y, folds),
    "plis": lambda cache, X, y, folds: cache.cross_validate(pipeline(), X, y, make_folds(y, n_splits=4)),
}


@pytest.mark.parametrize("change", list(VARIANTS))
def test_toute_modification_invalide_le_cache(
    tmp_path: Path, data: Data, folds: Folds, counter: list[int], change: str
) -> None:
    """Hyperparamètre, rééchantillonnage, données ou plis modifiés : nouveau calcul."""
    X, y = data
    cache = CrossValidationCache(tmp_path)
    cache.cross_validate(pipeline(), X, y, folds)
    result = VARIANTS[change](cache, X, y, folds)
    assert len(counter) == 2
    assert not result.from_cache


def test_graine_modifiee_invalide_le_cache(
    tmp_path: Path, data: Data, folds: Folds, counter: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Une autre graine aléatoire (RANDOM_STATE) produit une nouvelle clé : nouveau calcul."""
    X, y = data
    cache = CrossValidationCache(tmp_path)
    cache.cross_validate(pipeline(), X, y, folds)
    monkeypatch.setattr(cv_cache, "RANDOM_STATE", 7)
    result = cache.cross_validate(pipeline(), X, y, folds)
    assert len(counter) == 2
    assert not result.from_cache


def test_code_d_entrainement_modifie_invalide_le_cache(
    tmp_path: Path, data: Data, folds: Folds, counter: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Une autre empreinte de src/modeling/train.py produit une nouvelle clé : nouveau calcul."""
    X, y = data
    cache = CrossValidationCache(tmp_path)
    cache.cross_validate(pipeline(), X, y, folds)
    monkeypatch.setattr(cv_cache.CodeFingerprint, "of_module", lambda module: "code modifié")
    result = cache.cross_validate(pipeline(), X, y, folds)
    assert len(counter) == 2
    assert not result.from_cache


def test_version_de_bibliotheque_modifiee_invalide_le_cache(
    tmp_path: Path, data: Data, folds: Folds, counter: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Une autre version de scikit-learn produit une nouvelle clé : nouveau calcul."""
    X, y = data
    cache = CrossValidationCache(tmp_path)
    cache.cross_validate(pipeline(), X, y, folds)
    monkeypatch.setattr(cv_cache.sklearn, "__version__", "0.0.0")
    result = cache.cross_validate(pipeline(), X, y, folds)
    assert len(counter) == 2
    assert not result.from_cache


def test_fichier_corrompu_recalcule(
    tmp_path: Path, data: Data, folds: Folds, counter: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    """Un fichier de cache illisible est signalé, ignoré et remplacé, jamais propagé."""
    X, y = data
    cache = CrossValidationCache(tmp_path)
    cache.cross_validate(pipeline(), X, y, folds)
    for entry in tmp_path.glob("*.joblib"):
        entry.write_bytes(b"corrompu")
    result = cache.cross_validate(pipeline(), X, y, folds)
    assert len(counter) == 2
    assert not result.from_cache
    assert "Cache illisible" in caplog.text
    assert not list(tmp_path.glob("*.tmp"))  # aucun fichier temporaire laissé


def test_fichier_tronque_recalcule(
    tmp_path: Path, data: Data, folds: Folds, counter: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    """Un vrai cache tronqué de moitié (écriture interrompue, copie partielle) est recalculé."""
    X, y = data
    cache = CrossValidationCache(tmp_path)
    cache.cross_validate(pipeline(), X, y, folds)
    (entry,) = tmp_path.glob("*.joblib")
    content = entry.read_bytes()
    entry.write_bytes(content[: len(content) // 2])
    result = cache.cross_validate(pipeline(), X, y, folds)
    assert len(counter) == 2
    assert not result.from_cache
    assert "Cache illisible" in caplog.text
    # Le cache réécrit est de nouveau lisible : troisième appel relu, sans calcul
    assert cache.cross_validate(pipeline(), X, y, folds).from_cache
    assert len(counter) == 2


def test_echec_d_ecriture_renvoie_le_resultat(
    tmp_path: Path,
    data: Data,
    folds: Folds,
    counter: list[int],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Cache impossible à écrire (fichier verrouillé) : le résultat calculé est renvoyé, sans résidu."""
    X, y = data
    monkeypatch.setattr(cache_io.os, "replace", refuse_replace)
    result = CrossValidationCache(tmp_path).cross_validate(pipeline(), X, y, folds)
    assert len(counter) == 1
    assert not result.from_cache
    assert result.oof.shape == (len(y),)
    assert "Écriture du cache impossible" in caplog.text
    assert not list(tmp_path.glob("*.tmp"))
    assert not list(tmp_path.glob("*.joblib"))
