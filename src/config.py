"""Configuration centrale du projet : chemins et identifiants.

Importer ce module depuis n'importe où (notebook, script) donne les mêmes chemins :

    from src.config import RAW_DATA_DIR
"""

import json
import math
import os
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

# --- Chemins --------------------------------------------------------------
# Racine du projet = dossier parent de src/, quel que soit le dossier courant.
PROJ_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"  # données brutes, jamais modifiées
INTERIM_DATA_DIR = DATA_DIR / "interim"  # étapes intermédiaires
PROCESSED_DATA_DIR = DATA_DIR / "processed"  # données prêtes pour la modélisation

REPORTS_DIR = PROJ_ROOT / "reports"

# --- Données du projet ----------------------------------------------------
COMPETITION = "home-credit-default-risk"
COMPETITION_DIR = RAW_DATA_DIR / COMPETITION

# --- Variables d'environnement (.env à la racine, non versionné) ----------
# URI PostgreSQL du serveur MLflow, mot de passe compris : nom lu par « mlflow server ».
BACKEND_URI_VARIABLE = "MLFLOW_BACKEND_STORE_URI"
# Variables réservées au serveur MLflow : jamais chargées dans l'environnement des notebooks,
# pour qu'aucune sortie de notebook ni aucun sous-processus ne puisse divulguer le secret.
SERVER_ONLY_VARIABLES = frozenset({BACKEND_URI_VARIABLE})
ENV_FILE = PROJ_ROOT / ".env"


@dataclass(frozen=True, eq=False)
class ProjectEnvironment:
    """Variables d'environnement du projet : fichier .env, coûts métier, URI de suivi, Kaggle.

    L'environnement est reçu en paramètre : les tests passent un simple dictionnaire et ne
    dépendent ni du .env du projet ni des variables de la session.

    L'environnement porte des secrets (jeton Kaggle, mot de passe de l'URI de suivi) : il est
    exclu de la représentation textuelle, qui apparaît dans les traces d'erreur et les sorties
    de notebook. L'égalité est celle de l'identité (eq=False), ce qui garde l'objet hachable
    alors qu'il porte un dictionnaire modifiable.
    """

    environ: MutableMapping[str, str] = field(repr=False)

    def load_env_file(self, env_file: Path) -> None:
        """Charge le fichier .env dans l'environnement, sauf les variables réservées au serveur.

        Une variable déjà définie n'est pas écrasée (comportement par défaut de python-dotenv) ;
        un fichier absent, cas de l'intégration continue, n'est pas une erreur.
        """
        if not env_file.exists():
            return
        for name, value in dotenv_values(env_file).items():
            if name in SERVER_ONLY_VARIABLES or value is None:
                continue
            self.environ.setdefault(name, value)

    def read_cost(self, name: str, default: float) -> float:
        """Coût métier lu dans l'environnement : un nombre fini strictement positif.

        Une valeur invalide arrête le projet avec un message explicite, au lieu de fausser en
        silence tous les coûts, seuils et comparaisons de modèles.
        """
        raw = self.environ.get(name, "").strip()
        if not raw:
            return default
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"{name} doit être un nombre (valeur lue : {raw!r})") from None
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} doit être un nombre fini strictement positif (valeur lue : {raw!r})")
        return value

    def tracking_uri(self) -> str:
        """Renvoie l'URI du serveur de suivi MLflow.

        ``MLFLOW_TRACKING_URI`` (environnement ou .env) l'emporte, par exemple en intégration
        continue ; une valeur vide ou absente donne le serveur local par défaut.
        """
        configured = self.environ.get("MLFLOW_TRACKING_URI", "").strip()
        return configured or DEFAULT_MLFLOW_TRACKING_URI

    def setup_kaggle_auth(self) -> None:
        """Rend le token Kaggle disponible pour kagglehub.

        Les nouveaux tokens Kaggle (préfixe ``KGAT_``) doivent être fournis via
        ``KAGGLE_API_TOKEN``. Placés dans le champ ``key`` de ``~/.kaggle/kaggle.json``,
        ils sont envoyés comme une ancienne clé et Kaggle répond 401.

        Ordre de recherche : ``KAGGLE_API_TOKEN`` (environnement ou .env), puis le
        champ ``key`` de ``~/.kaggle/kaggle.json`` s'il s'agit d'un token ``KGAT_``.
        """
        if self.environ.get("KAGGLE_API_TOKEN"):
            return
        kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
        if kaggle_json.exists():
            key = json.loads(kaggle_json.read_text(encoding="utf-8")).get("key", "")
            if key.startswith("KGAT_"):
                self.environ["KAGGLE_API_TOKEN"] = key


# Environnement de la session : seule instance utilisée par le projet hors des tests
PROJECT_ENVIRONMENT = ProjectEnvironment(os.environ)


PROJECT_ENVIRONMENT.load_env_file(ENV_FILE)

# --- Modélisation ---------------------------------------------------------
RANDOM_STATE = 42  # graine unique : séparation holdout, plis, modèles
HOLDOUT_SIZE = 0.2  # part de application_train mise de côté pour l'évaluation finale
QUICK_RUN_TRAIN_FRACTION = 0.2  # part du développement utilisée par l'exécution de contrôle


# Coûts métier des erreurs, modifiables par variable d'environnement sans toucher au code
COST_FN = PROJECT_ENVIRONMENT.read_cost("COST_FN", 10.0)  # client en difficulté accepté (perte en capital)
COST_FP = PROJECT_ENVIRONMENT.read_cost("COST_FP", 1.0)  # bon client refusé (marge perdue)

# Seuil d'alerte de la ROC-AUC, placé au-dessus des meilleurs scores publiés sur ce jeu de
# données : au-delà, suspecter une fuite ou un surapprentissage
AUC_SUSPICION_THRESHOLD = 0.82
# Tolérance de l'écart entre coût moyen OOF et coût moyen du jeu d'évaluation, en nombre
# d'erreurs-types de cet écart : 3 x écart-type du coût par demande x racine(1/n_train +
# 1/n_évaluation). Elle suit la taille des deux jeux au lieu d'une valeur fixe : environ 0,021
# sur les effectifs du projet (246 008 et 61 503 demandes, écart-type 1,57). Au-delà,
# instabilité ou fuite à expliquer avant toute promotion. Les deux estimations ne sont pas
# indépendantes (seuil choisi sur l'OOF) : la tolérance est un ordre de grandeur, pas un test.
COST_GAP_SE_MULTIPLIER = 3
# Marge d'équivalence pratique, fixée avant toute expérience : deux coûts moyens à moins de 1 %
# l'un de l'autre (environ 0,005 par demande) sont jugés équivalents. Elle sert aux choix entre
# solutions de rechange où un second critère a une valeur propre (algorithme plus rapide à
# optimiser, probabilités mieux calibrées) et à la garde de promotion du registre. Ordre de
# grandeur : l'optimisation des hyperparamètres gagne environ 2 % de coût.
COST_EQUIVALENCE_MARGIN = 0.01
# Choix de l'algorithme parmi les modèles équivalents (notebook 03, partie 2) : le moins coûteux,
# sauf si la validation croisée d'un autre est au moins 1,5 fois plus rapide. La durée comparée,
# fit_seconds, couvre toute la validation croisée (entraînements, prédictions et AUC
# d'entraînement de chaque pli). Elle varie d'une exécution à l'autre ; un ratio net rend le choix
# stable face à ces petites variations (LightGBM a été 2,3 et 2,9 fois plus rapide que
# HistGradientBoosting lors des exécutions des 7 et 8 décembre 2026 ; ratio fixé le 8 décembre,
# après ces deux exécutions).
MIN_SPEEDUP_RATIO = 1.5

# --- MLflow ---------------------------------------------------------------
# Les notebooks parlent au serveur de suivi MLflow en HTTP (scripts/start_mlflow_server.ps1).
# Le serveur seul se connecte à PostgreSQL : son URI n'est pas chargée dans les notebooks
# (SERVER_ONLY_VARIABLES). Les artefacts (modèles, graphiques) passent par le serveur, qui les
# range dans mlartifacts/ à la racine du projet.
DEFAULT_MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
MLFLOW_ARTIFACTS_DIR = PROJ_ROOT / "mlartifacts"


MLFLOW_TRACKING_URI = PROJECT_ENVIRONMENT.tracking_uri()
# MLflow imprime un lien vers l'UI à la fin de chaque run : bruit répété dans les sorties des
# notebooks, les runs se retrouvent dans l'UI. Une valeur déjà définie est respectée.
os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
MLFLOW_EXPERIMENT = "home-credit-scoring"
REGISTERED_MODEL_NAME = "home-credit-scoring"
