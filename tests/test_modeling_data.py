"""Tests du jeu d'évaluation : holdout en exécution complète, substitut en mode de contrôle.

Règle testée (docs/adr/0003) : en mode de contrôle, holdout.parquet n'est jamais ouvert ;
le jeu d'évaluation est tiré de la partie développement, disjoint de l'échantillon d'apprentissage.
Résumé de la règle, lisible sans ce document : le holdout est réservé à l'évaluation finale ;
une exécution de contrôle (vérifier que la chaîne fonctionne) ne doit ni le lire ni calculer son
empreinte, afin qu'aucune décision ne soit jamais prise en le regardant.
Exécution depuis la racine du projet : uv run pytest tests/test_modeling_data.py
"""

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import src.dataset
from src.config import QUICK_RUN_TRAIN_FRACTION, RANDOM_STATE
from src.dataset import FileFingerprint, ModelingDataLoader

N_DEV = 5_000


@pytest.fixture
def processed_dir(tmp_path: Path) -> Path:
    """Dossier de données préparées contenant seulement train.parquet (pas de holdout)."""
    rng = np.random.default_rng(0)
    train = pd.DataFrame(
        {"AMT_CREDIT": rng.random(N_DEV), "TARGET": (rng.random(N_DEV) < 0.08).astype(int)},
        index=pd.Index(np.arange(100_000, 100_000 + N_DEV), name="SK_ID_CURR"),
    )
    train.to_parquet(tmp_path / "train.parquet")
    return tmp_path


# Octets qui ne forment pas un fichier Parquet valide : toute lecture échouerait
INVALID_PARQUET_BYTES = b"SENTINELLE : holdout jamais ouvert en mode de controle"


def test_controle_ne_lit_ni_ne_hache_le_holdout(processed_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Holdout présent mais illisible : le mode de contrôle ne l'ouvre pas et n'en calcule pas
    l'empreinte (espions sur la lecture Parquet et l'empreinte) ; le substitut est identifié à
    partir de train.parquet."""
    holdout_path = processed_dir / "holdout.parquet"
    holdout_path.write_bytes(INVALID_PARQUET_BYTES)
    touched: list[Path] = []
    real_read_parquet = pd.read_parquet
    real_fingerprint = src.dataset.FileFingerprint.of

    def spy_read_parquet(path: Path, *args: Any, **kwargs: Any) -> pd.DataFrame:
        """Enregistre le chemin lu puis délègue à la vraie lecture."""
        touched.append(Path(path))
        return real_read_parquet(path, *args, **kwargs)

    def spy_fingerprint(path: Path) -> str:
        """Enregistre le chemin haché puis délègue à la vraie empreinte."""
        touched.append(Path(path))
        return real_fingerprint(path)

    monkeypatch.setattr(src.dataset.pd, "read_parquet", spy_read_parquet)
    monkeypatch.setattr(src.dataset.FileFingerprint, "of", staticmethod(spy_fingerprint))

    data = ModelingDataLoader(processed_dir, quick_run=True).load()

    assert touched, "les espions doivent observer au moins la lecture de train.parquet"
    assert all(path.name != "holdout.parquet" for path in touched)
    assert holdout_path.read_bytes() == INVALID_PARQUET_BYTES
    assert data.evaluation_name == "substitut_controle"
    assert data.evaluation_version == f"{real_fingerprint(processed_dir / 'train.parquet')}-substitut"


def test_substitut_disjoint_stratifie_et_reproductible(processed_dir: Path) -> None:
    """Substitut tiré du développement, disjoint de l'échantillon d'apprentissage, dans le rapport
    holdout / développement (1 pour 4), stratifié et identique d'une exécution à l'autre."""
    full = pd.read_parquet(processed_dir / "train.parquet")
    data = ModelingDataLoader(processed_dir, quick_run=True).load()
    assert data.train.index.intersection(data.evaluation.index).empty
    assert data.evaluation.index.isin(full.index).all()
    # Même échantillon d'apprentissage qu'avant l'introduction du substitut
    pd.testing.assert_frame_equal(
        data.train, full.sample(frac=QUICK_RUN_TRAIN_FRACTION, random_state=RANDOM_STATE)
    )
    assert len(data.evaluation) == round(len(data.train) / 4)
    assert data.evaluation["TARGET"].mean() == pytest.approx(data.train["TARGET"].mean(), abs=0.02)

    again = ModelingDataLoader(processed_dir, quick_run=True).load()
    pd.testing.assert_frame_equal(again.evaluation, data.evaluation)
    assert again.evaluation_version == data.evaluation_version


def test_execution_complete_lit_le_holdout(processed_dir: Path) -> None:
    """Exécution complète : le jeu d'évaluation est le holdout, identifié par son empreinte."""
    holdout = pd.read_parquet(processed_dir / "train.parquet").head(100)
    holdout.index = holdout.index + 1_000_000
    holdout.to_parquet(processed_dir / "holdout.parquet")
    data = ModelingDataLoader(processed_dir, quick_run=False).load()
    assert data.evaluation_name == "holdout"
    assert data.evaluation_version == FileFingerprint.of(processed_dir / "holdout.parquet")
    pd.testing.assert_frame_equal(data.evaluation, holdout)
    assert len(data.train) == N_DEV


def test_execution_complete_sans_holdout_refusee(processed_dir: Path) -> None:
    """Sans holdout.parquet, l'exécution complète s'arrête au lieu d'évaluer sur autre chose."""
    with pytest.raises(FileNotFoundError, match="holdout"):
        ModelingDataLoader(processed_dir, quick_run=False).load()


def test_execution_complete_refuse_des_demandes_communes(processed_dir: Path) -> None:
    """Une demande présente dans train et holdout fausserait l'évaluation finale."""
    pd.read_parquet(processed_dir / "train.parquet").head(10).to_parquet(processed_dir / "holdout.parquet")
    with pytest.raises(ValueError, match="communes"):
        ModelingDataLoader(processed_dir, quick_run=False).load()


def test_empreinte_par_blocs_identique_au_hachage_complet(tmp_path: Path) -> None:
    """Lue par blocs, l'empreinte reste celle du fichier entier : les versions déjà enregistrées
    dans MLflow (data_version) restent comparables."""
    path = tmp_path / "donnees.bin"
    content = bytes(range(256)) * (3 * FileFingerprint.CHUNK_BYTES // 256 + 7)
    path.write_bytes(content)
    assert FileFingerprint.of(path) == hashlib.sha256(content).hexdigest()[:12]
