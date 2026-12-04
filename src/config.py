"""Configuration centrale du projet : chemins et identifiants.

Importer ce module depuis n'importe où (notebook, script) donne les mêmes chemins :

    from src.config import RAW_DATA_DIR
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv

# --- Chemins --------------------------------------------------------------
# Racine du projet = dossier parent de src/, quel que soit le dossier courant.
PROJ_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"  # données brutes, jamais modifiées
INTERIM_DATA_DIR = DATA_DIR / "interim"  # étapes intermédiaires
PROCESSED_DATA_DIR = DATA_DIR / "processed"  # données prêtes pour la modélisation
EXTERNAL_DATA_DIR = DATA_DIR / "external"  # données d'autres sources

MODELS_DIR = PROJ_ROOT / "models"
REPORTS_DIR = PROJ_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# --- Données du projet ----------------------------------------------------
COMPETITION = "home-credit-default-risk"
COMPETITION_DIR = RAW_DATA_DIR / COMPETITION

# --- Variables d'environnement (.env à la racine, non versionné) ----------
load_dotenv(PROJ_ROOT / ".env")

# --- Modélisation ---------------------------------------------------------
RANDOM_STATE = 42  # graine unique : séparation holdout, plis, modèles
HOLDOUT_SIZE = 0.2  # part de application_train mise de côté pour l'évaluation finale
QUICK_RUN_TRAIN_FRACTION = 0.2  # part du développement utilisée par l'exécution de contrôle

# Coûts métier des erreurs, modifiables par variable d'environnement sans toucher au code
COST_FN = float(os.getenv("COST_FN", "10"))  # client en difficulté accepté (perte en capital)
COST_FP = float(os.getenv("COST_FP", "1"))  # bon client refusé (marge perdue)

# ROC-AUC du premier du challenge Kaggle : au-delà, suspecter une fuite ou un surapprentissage
AUC_SUSPICION_THRESHOLD = 0.82

# --- MLflow ---------------------------------------------------------------
# Backend SQLite : backend par défaut de MLflow 3.x, il porte le Model Registry et les alias sans
# serveur. Le stockage en fichiers est en mode maintenance et refusé par défaut pour le registre.
# Les artefacts (modèles, graphiques) sont stockés dans mlruns/ à la racine du projet.
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(PROJ_ROOT / 'mlflow.db').as_posix()}")
MLFLOW_ARTIFACT_ROOT = (PROJ_ROOT / "mlruns").as_uri()
MLFLOW_EXPERIMENT = "home-credit-scoring"
REGISTERED_MODEL_NAME = "home-credit-scoring"


def setup_kaggle_auth() -> None:
    """Rend le token Kaggle disponible pour kagglehub.

    Les nouveaux tokens Kaggle (préfixe ``KGAT_``) doivent être fournis via
    ``KAGGLE_API_TOKEN``. Placés dans le champ ``key`` de ``~/.kaggle/kaggle.json``,
    ils sont envoyés comme une ancienne clé et Kaggle répond 401.

    Ordre de recherche : ``KAGGLE_API_TOKEN`` (environnement ou .env), puis le
    champ ``key`` de ``~/.kaggle/kaggle.json`` s'il s'agit d'un token ``KGAT_``.
    """
    if os.getenv("KAGGLE_API_TOKEN"):
        return

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        key = json.loads(kaggle_json.read_text()).get("key", "")
        if key.startswith("KGAT_"):
            os.environ["KAGGLE_API_TOKEN"] = key
