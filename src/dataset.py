"""Données : téléchargement, séparation développement / holdout et jeu d'évaluation.

Depuis un notebook :

    from src.dataset import download_data, split_holdout
    path = download_data()
    dev_ids, holdout_ids = split_holdout(app_train["SK_ID_CURR"], app_train["TARGET"])
    data = ModelingDataLoader(PROCESSED_DATA_DIR, quick_run=False).load()

Depuis le terminal, à la racine du projet :

    uv run python -m src.dataset
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
from kagglehub.exceptions import KaggleApiHTTPError
from sklearn.model_selection import train_test_split

from src.config import (
    COMPETITION,
    COMPETITION_DIR,
    HOLDOUT_SIZE,
    QUICK_RUN_TRAIN_FRACTION,
    RANDOM_STATE,
    RAW_DATA_DIR,
    setup_kaggle_auth,
)


def download_data(force: bool = False) -> Path:
    """Télécharge les fichiers de la compétition et les place dans data/raw/.

    Les notebooks et src/features.py lisent les CSV directement dans data/raw/.
    kagglehub refusant d'écrire dans un dossier non vide (data/raw contient .gitkeep),
    le téléchargement se fait dans data/raw/<compétition>/, puis les CSV sont déplacés
    dans data/raw/. Si les fichiers sont déjà présents, rien n'est retéléchargé, sauf
    avec ``force=True``.
    """
    if not force and (RAW_DATA_DIR / "application_train.csv").exists():
        return RAW_DATA_DIR

    setup_kaggle_auth()
    COMPETITION_DIR.mkdir(parents=True, exist_ok=True)
    try:
        path = kagglehub.competition_download(
            COMPETITION,
            output_dir=str(COMPETITION_DIR),
            force_download=force,
        )
    except KaggleApiHTTPError as e:
        if e.response is not None and e.response.status_code == 403:
            raise PermissionError(
                "Kaggle refuse l'accès (403) : acceptez d'abord le règlement de la "
                f"compétition sur https://www.kaggle.com/competitions/{COMPETITION}/rules "
                "(connectée avec le bon compte, téléphone vérifié)."
            ) from None
        raise

    for csv in Path(path).glob("*.csv"):
        csv.replace(RAW_DATA_DIR / csv.name)
    return RAW_DATA_DIR


def split_holdout(ids: pd.Series, target: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Sépare les demandes de application_train en développement (80 %) et holdout (20 %).

    Séparation stratifiée sur TARGET, graine RANDOM_STATE : le résultat ne dépend que des
    identifiants, de la cible et de leur ordre (celui du fichier brut). Le notebook 01
    l'appelle avant toute analyse, le notebook 02 avant tout calcul utilisant la cible :
    les deux voient exactement le même holdout, et aucune décision n'est prise sur lui.

    Renvoie les identifiants SK_ID_CURR (triés) de chaque partie.
    """
    dev_ids, holdout_ids = train_test_split(
        np.asarray(ids), test_size=HOLDOUT_SIZE, stratify=np.asarray(target), random_state=RANDOM_STATE
    )
    return np.sort(dev_ids), np.sort(holdout_ids)


def file_fingerprint(path: Path) -> str:
    """Empreinte SHA-256 (12 premiers caractères) d'un fichier de données."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


@dataclass(frozen=True)
class ModelingData:
    """Données d'une exécution de modélisation, TARGET comprise dans les deux tables.

    evaluation_name vaut « holdout » en exécution complète et « substitut_controle » en
    mode de contrôle ; evaluation_version identifie le jeu d'évaluation dans les runs MLflow.
    """

    train: pd.DataFrame
    evaluation: pd.DataFrame
    evaluation_name: str
    evaluation_version: str


class ModelingDataLoader:
    """Seule source du jeu d'évaluation pour les notebooks 03 et 04 (docs/adr/0003).

    Règle résumée, lisible sans ce document : le holdout est réservé à l'évaluation finale
    du modèle retenu ; une exécution de contrôle, qui vérifie seulement que la chaîne
    fonctionne, ne doit ni le lire ni calculer son empreinte, afin qu'aucun choix (variables,
    hyperparamètres, seuil) ne soit jamais fait en le regardant.

    - Exécution complète : tout train.parquet pour l'apprentissage, holdout.parquet pour
      l'évaluation.
    - Mode de contrôle : un échantillon de train.parquet pour l'apprentissage, et un jeu de
      substitution tiré du reste de la partie développement, stratifié sur TARGET, dans le
      même rapport de taille que holdout et développement. holdout.parquet n'est jamais
      ouvert dans ce mode, empreinte comprise : vérifier la chaîne ne consomme pas le holdout.
    """

    def __init__(
        self,
        processed_dir: Path,
        quick_run: bool,
        train_fraction: float = QUICK_RUN_TRAIN_FRACTION,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.processed_dir = processed_dir
        self.quick_run = quick_run
        self.train_fraction = train_fraction
        self.random_state = random_state

    def load(self) -> ModelingData:
        """Charge les données du mode demandé."""
        train_path = self.processed_dir / "train.parquet"
        development = pd.read_parquet(train_path)
        if self.quick_run:
            return self._quick_run_data(development, file_fingerprint(train_path))
        holdout_path = self.processed_dir / "holdout.parquet"
        if not holdout_path.exists():
            raise FileNotFoundError(f"Fichier du holdout introuvable : {holdout_path}")
        holdout = pd.read_parquet(holdout_path)
        # Contrôle de séparation : aucune demande à la fois en apprentissage et en évaluation
        common = development.index.intersection(holdout.index)
        if not common.empty:
            raise ValueError(
                f"{len(common)} demandes communes à train.parquet et holdout.parquet : "
                "régénérer les données avec le notebook 02"
            )
        return ModelingData(
            train=development,
            evaluation=holdout,
            evaluation_name="holdout",
            evaluation_version=file_fingerprint(holdout_path),
        )

    def _quick_run_data(self, development: pd.DataFrame, train_version: str) -> ModelingData:
        """Échantillon d'apprentissage et jeu de substitution disjoints, tirés du développement."""
        train = development.sample(frac=self.train_fraction, random_state=self.random_state)
        remaining = development.drop(index=train.index)
        evaluation_size = round(len(train) * HOLDOUT_SIZE / (1 - HOLDOUT_SIZE))
        evaluation, _ = train_test_split(
            remaining,
            train_size=evaluation_size,
            stratify=remaining["TARGET"],
            random_state=self.random_state,
        )
        return ModelingData(
            train=train,
            evaluation=evaluation,
            evaluation_name="substitut_controle",
            evaluation_version=f"{train_version}-substitut",
        )


if __name__ == "__main__":
    print(download_data())
