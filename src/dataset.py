"""Données : téléchargement, séparation développement / holdout et jeu d'évaluation.

Depuis un notebook :

    from src.dataset import HoldoutSplitter, KaggleDownloader
    path = KaggleDownloader().download()
    dev_ids, holdout_ids = HoldoutSplitter().split(app_train["SK_ID_CURR"], app_train["TARGET"])
    data = ModelingDataLoader(PROCESSED_DATA_DIR, quick_run=False).load()

Depuis le terminal, à la racine du projet :

    uv run python -m src.dataset
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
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
    PROJECT_ENVIRONMENT,
    QUICK_RUN_TRAIN_FRACTION,
    RANDOM_STATE,
    RAW_DATA_DIR,
)

# Les 9 fichiers de la compétition utilisés par le projet (sample_submission.csv, fourni aussi
# par Kaggle, n'en fait pas partie) : un téléchargement n'est complet que s'ils sont tous présents
EXPECTED_RAW_FILES = (
    "application_train.csv",
    "application_test.csv",
    "bureau.csv",
    "bureau_balance.csv",
    "previous_application.csv",
    "POS_CASH_balance.csv",
    "credit_card_balance.csv",
    "installments_payments.csv",
    "HomeCredit_columns_description.csv",
)


@dataclass(frozen=True)
class KaggleDownloader:
    """Téléchargement des fichiers de la compétition Kaggle dans data/raw/.

    Les dossiers et la fonction d'authentification sont des paramètres : les tests les dirigent
    vers des dossiers temporaires, sans lire aucun identifiant.

    La fonction d'authentification par défaut est liée, dès l'import du module, à
    l'environnement de la session (PROJECT_ENVIRONMENT) ; pour en utiliser un autre, la passer
    explicitement. Elle est exclue de la représentation textuelle : une méthode liée affiche
    son objet, donc ici tout l'environnement et ses secrets.
    """

    raw_dir: Path = RAW_DATA_DIR
    competition_dir: Path = COMPETITION_DIR
    authenticate: Callable[[], None] = field(default=PROJECT_ENVIRONMENT.setup_kaggle_auth, repr=False)

    def download(self, force: bool = False) -> Path:
        """Télécharge les fichiers de la compétition et les place dans data/raw/.

        Les notebooks et src/features.py lisent les CSV directement dans data/raw/.
        kagglehub refusant d'écrire dans un dossier non vide (data/raw contient .gitkeep),
        le téléchargement se fait dans data/raw/<compétition>/, puis les CSV sont déplacés
        dans data/raw/. Si les 9 fichiers attendus (EXPECTED_RAW_FILES) sont déjà présents, rien
        n'est retéléchargé, sauf avec ``force=True`` ; s'il en manque un, le téléchargement est
        relancé. Après le déplacement, un fichier attendu absent lève FileNotFoundError qui
        nomme les fichiers manquants, au lieu d'un échec tardif dans la préparation.

        Arrivé ici, un téléchargement complet est toujours voulu : kagglehub est donc appelé
        avec ``force_download=True``. Sans lui, la relance après un téléchargement incomplet
        échouait : kagglehub refuse un dossier de sortie non vide (FileExistsError), ou, s'il
        y trouve son marqueur de fin, renvoie ce dossier sans rien télécharger alors que les
        CSV en ont déjà été déplacés.
        """
        if not force and not self._missing_files():
            return self.raw_dir

        self.authenticate()
        self.competition_dir.mkdir(parents=True, exist_ok=True)
        try:
            path = kagglehub.competition_download(
                COMPETITION,
                output_dir=str(self.competition_dir),
                force_download=True,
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
            csv.replace(self.raw_dir / csv.name)
        missing = self._missing_files()
        if missing:
            raise FileNotFoundError(
                f"Téléchargement incomplet : {len(missing)} fichier(s) attendu(s) absent(s) de "
                f"{self.raw_dir} : {', '.join(missing)}"
            )
        return self.raw_dir

    def _missing_files(self) -> list[str]:
        """Fichiers attendus absents de data/raw/, dans l'ordre de EXPECTED_RAW_FILES."""
        return [name for name in EXPECTED_RAW_FILES if not (self.raw_dir / name).exists()]


@dataclass(frozen=True)
class HoldoutSplitter:
    """Séparation des demandes de application_train en développement et holdout."""

    test_size: float = HOLDOUT_SIZE
    random_state: int = RANDOM_STATE

    def split(self, ids: pd.Series, target: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """Sépare les demandes en développement (80 %) et holdout (20 %).

        Séparation stratifiée sur TARGET, graine RANDOM_STATE : le résultat ne dépend que des
        identifiants, de la cible et de leur ordre (celui du fichier brut). Le notebook 01
        l'appelle avant toute analyse, le notebook 02 avant tout calcul utilisant la cible :
        les deux voient exactement le même holdout, et aucune décision n'est prise sur lui.

        Renvoie les identifiants SK_ID_CURR (triés) de chaque partie.
        """
        dev_ids, holdout_ids = train_test_split(
            np.asarray(ids),
            test_size=self.test_size,
            stratify=np.asarray(target),
            random_state=self.random_state,
        )
        return np.sort(dev_ids), np.sort(holdout_ids)

    def is_development_part(self, ids: pd.Series, target: pd.Series, development_target: pd.Series) -> bool:
        """Vrai si development_target est exactement la partie développement de ce découpage.

        Mêmes demandes dans le même ordre (index égal aux identifiants de développement de
        split) et même cible : les plis de validation croisée, qui ne dépendent que de la cible
        et de son ordre, sont alors les mêmes. Le notebook 04 s'en sert avant de comparer une
        version entraînée sur une nouvelle version des données au champion en place.
        """
        development_ids, _ = self.split(ids, target)
        expected = pd.Series(np.asarray(target), index=np.asarray(ids)).loc[development_ids]
        return bool(
            development_target.index.equals(expected.index)
            and np.array_equal(development_target.to_numpy(), expected.to_numpy())
        )

    def is_development_file(self, ids: pd.Series, target: pd.Series, path: Path, data_version: str) -> bool:
        """Vrai si path est le fichier de version data_version et contient la partie développement.

        L'empreinte est comparée d'abord : sans elle, un train.parquet régénéré après
        l'entraînement serait attesté à la place de celui qui a servi à la version examinée.
        """
        if FileFingerprint.of(path) != data_version:
            return False
        development_target = pd.read_parquet(path, columns=["TARGET"])["TARGET"]
        return self.is_development_part(ids, target, development_target)


class FileFingerprint:
    """Empreinte SHA-256 courte d'un fichier de données, qui identifie sa version dans MLflow."""

    # Longueur gardée : 12 caractères hexadécimaux, ceux des versions déjà enregistrées
    LENGTH = 12
    # Taille des blocs lus : le fichier n'est jamais chargé entièrement en mémoire
    CHUNK_BYTES = 1 << 20

    @staticmethod
    def of(path: Path) -> str:
        """Empreinte du fichier, lue par blocs ; identique à celle du fichier lu d'un seul tenant."""
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(FileFingerprint.CHUNK_BYTES):
                digest.update(chunk)
        return digest.hexdigest()[: FileFingerprint.LENGTH]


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
        """Retient le dossier des parquet, le mode d'exécution et l'échantillonnage du contrôle.

        train_fraction et random_state ne servent qu'en mode de contrôle (quick_run=True).
        """
        self.processed_dir = processed_dir
        self.quick_run = quick_run
        self.train_fraction = train_fraction
        self.random_state = random_state

    def load(self) -> ModelingData:
        """Charge les données du mode demandé."""
        train_path = self.processed_dir / "train.parquet"
        development = pd.read_parquet(train_path)
        if self.quick_run:
            return self._quick_run_data(development, FileFingerprint.of(train_path))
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
            evaluation_version=FileFingerprint.of(holdout_path),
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
    print(KaggleDownloader().download())
