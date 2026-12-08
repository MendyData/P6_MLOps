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


def test_quick_run_works_without_holdout_file(processed_dir: Path):
    assert not (processed_dir / "holdout.parquet").exists()
    data = ModelingDataLoader(processed_dir, quick_run=True).load()
    assert data.evaluation_name == "substitut_controle"
    assert len(data.train) > 0 and len(data.evaluation) > 0


# Octets qui ne forment pas un fichier Parquet valide : toute lecture échouerait
INVALID_PARQUET_BYTES = b"SENTINELLE : holdout jamais ouvert en mode de controle"


def test_quick_run_never_reads_existing_holdout_file(processed_dir: Path) -> None:
    """Un holdout présent mais illisible ne gêne pas le mode de contrôle : il n'est pas ouvert."""
    holdout_path = processed_dir / "holdout.parquet"
    holdout_path.write_bytes(INVALID_PARQUET_BYTES)

    data = ModelingDataLoader(processed_dir, quick_run=True).load()

    assert data.evaluation_name == "substitut_controle"
    # La version identifie le substitut à partir de train.parquet, jamais du holdout
    assert data.evaluation_version == f"{FileFingerprint.of(processed_dir / 'train.parquet')}-substitut"
    assert holdout_path.read_bytes() == INVALID_PARQUET_BYTES


def test_quick_run_neither_reads_nor_hashes_holdout(
    processed_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Espions sur la lecture Parquet et l'empreinte : aucun appel ne vise holdout.parquet."""
    holdout = pd.read_parquet(processed_dir / "train.parquet").head(100)
    holdout.index = holdout.index + 1_000_000
    holdout.to_parquet(processed_dir / "holdout.parquet")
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

    ModelingDataLoader(processed_dir, quick_run=True).load()

    assert touched, "les espions doivent observer au moins la lecture de train.parquet"
    assert all(path.name != "holdout.parquet" for path in touched)


def test_quick_run_evaluation_is_disjoint_from_training_sample(processed_dir: Path):
    data = ModelingDataLoader(processed_dir, quick_run=True).load()
    assert data.train.index.intersection(data.evaluation.index).empty
    assert data.evaluation.index.isin(pd.read_parquet(processed_dir / "train.parquet").index).all()


def test_quick_run_keeps_historical_training_sample(processed_dir: Path):
    # Comportement constant : même échantillon d'apprentissage qu'avant la garde
    full = pd.read_parquet(processed_dir / "train.parquet")
    data = ModelingDataLoader(processed_dir, quick_run=True).load()
    pd.testing.assert_frame_equal(
        data.train, full.sample(frac=QUICK_RUN_TRAIN_FRACTION, random_state=RANDOM_STATE)
    )


def test_quick_run_evaluation_has_holdout_proportion_and_is_stratified(processed_dir: Path):
    data = ModelingDataLoader(processed_dir, quick_run=True).load()
    # Même rapport qu'entre holdout (20 %) et développement (80 %) : 1 pour 4
    assert len(data.evaluation) == round(len(data.train) / 4)
    assert data.evaluation["TARGET"].mean() == pytest.approx(data.train["TARGET"].mean(), abs=0.02)


def test_quick_run_is_deterministic(processed_dir: Path):
    first = ModelingDataLoader(processed_dir, quick_run=True).load()
    second = ModelingDataLoader(processed_dir, quick_run=True).load()
    pd.testing.assert_frame_equal(first.evaluation, second.evaluation)
    assert first.evaluation_version == second.evaluation_version


def test_full_run_reads_holdout(processed_dir: Path):
    holdout = pd.read_parquet(processed_dir / "train.parquet").head(100)
    holdout.index = holdout.index + 1_000_000
    holdout.to_parquet(processed_dir / "holdout.parquet")
    data = ModelingDataLoader(processed_dir, quick_run=False).load()
    assert data.evaluation_name == "holdout"
    assert data.evaluation_version == FileFingerprint.of(processed_dir / "holdout.parquet")
    pd.testing.assert_frame_equal(data.evaluation, holdout)
    assert len(data.train) == N_DEV


def test_full_run_without_holdout_fails_explicitly(processed_dir: Path):
    with pytest.raises(FileNotFoundError, match="holdout"):
        ModelingDataLoader(processed_dir, quick_run=False).load()


def test_full_run_refuses_overlap_between_train_and_holdout(processed_dir: Path):
    # Une demande présente dans les deux fichiers fausserait l'évaluation finale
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
