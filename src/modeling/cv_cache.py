"""Cache disque des validations croisées du notebook 03.

Une validation croisée complète coûte de quelques minutes à près de deux heures (recherche
d'hyperparamètres). Son résultat ne dépend que de ce qui entre dans la clé ci-dessous : il
peut donc être relu à l'identique lors d'une nouvelle exécution du notebook.

Clé du cache (empreinte SHA-256 de l'ensemble) :
- le pipeline non ajusté, avec tous ses hyperparamètres ;
- les données X et y, et les plis ;
- les options de la validation (rééchantillonnage, échantillon de l'AUC d'entraînement) ;
- la graine RANDOM_STATE (arrêt anticipé, sous-échantillonnage, AUC d'entraînement) ;
- le code de src/modeling/train.py, hors présentation (src/fingerprint.py : commentaires,
  docstrings, mise en forme et annotations de type n'invalident pas le cache), tel qu'il a
  été chargé : une modification du fichier en cours d'exécution ne compte, comme pour le code
  exécuté, qu'au rechargement du module ou au redémarrage du noyau ;
- les versions de Python, scikit-learn, LightGBM, numpy et pandas.

Toute modification de l'un de ces éléments produit une nouvelle clé : un résultat périmé ne
peut pas être relu. Limite : un estimateur sans graine (random_state=None) serait figé sur
son premier tirage ; tous les modèles du projet ont une graine. Effacer le dossier du cache
force un recalcul complet. Le dossier ne doit contenir que des fichiers produits localement :
leur relecture désérialise des objets Python (pickle).

Le cache est une optimisation : un fichier illisible est recalculé, et une écriture impossible
(fichier verrouillé, disque plein) est signalée sans faire perdre le résultat calculé.
"""

import hashlib
import logging
import pickle
import platform
import struct
import zipfile
import zlib
from dataclasses import replace
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from src.cache_io import AtomicFile
from src.config import CV_CACHE_DIR, RANDOM_STATE
from src.modeling import train
from src.modeling.train import DEFAULT_TRAIN_AUC_SAMPLE, CVResult, Folds

# Erreurs de relecture d'un fichier de cache tronqué, corrompu ou écrit par d'autres versions.
# Toutes conduisent à un recalcul, jamais à un échec du notebook.
UNREADABLE_CACHE_ERRORS = (
    OSError,  # fichier verrouillé, supprimé entre-temps, illisible
    EOFError,  # fichier tronqué : fin de flux pickle inattendue
    pickle.UnpicklingError,  # octets qui ne forment pas un flux pickle valide
    struct.error,  # en-tête binaire incomplet (tailles, entiers codés)
    zipfile.BadZipFile,  # conteneur compressé abîmé
    zlib.error,  # flux compressé tronqué ou corrompu
    IndexError,  # pile pickle vide ou incohérente après une troncature
    KeyError,  # mémo pickle incomplet (référence vers un objet jamais écrit)
    AttributeError,  # classe renommée ou déplacée depuis l'écriture
    ImportError,  # module disparu (inclut ModuleNotFoundError, sa sous-classe)
    ValueError,  # tableau numpy de taille incohérente, protocole pickle inconnu
    TypeError,  # signature de classe modifiée depuis l'écriture
)

logger = logging.getLogger(__name__)


class CrossValidationCache:
    """Validation croisée out-of-fold avec relecture des résultats déjà calculés."""

    def __init__(self, directory: Path = CV_CACHE_DIR) -> None:
        """Mémorise le dossier du cache ; il est créé au premier enregistrement."""
        self._directory = directory

    def cross_validate(
        self,
        pipeline: Pipeline,
        X: pd.DataFrame,
        y: pd.Series,
        folds: Folds,
        resample: bool = False,
        train_auc_sample: int = DEFAULT_TRAIN_AUC_SAMPLE,
    ) -> CVResult:
        """Relit le résultat s'il existe pour cette clé, sinon le calcule puis l'enregistre.

        `folds` doit être une séquence réutilisable (liste de make_folds) : elle est lue une
        première fois pour la clé, puis une seconde pour le calcul.
        """
        path = self._directory / f"{self.key(pipeline, X, y, folds, resample, train_auc_sample)}.joblib"
        cached = self._read(path)
        if cached is not None:
            return replace(cached, from_cache=True)
        # Appel par le module, comme la lecture de train.CODE_FINGERPRINT dans la clé : après un
        # rechargement de train (importlib.reload, %autoreload), le calcul et l'empreinte
        # changent ensemble, au lieu d'un ancien calcul rangé sous la nouvelle empreinte
        result = train.cross_validate_oof(
            pipeline, X, y, folds, resample=resample, train_auc_sample=train_auc_sample
        )
        self._write(path, result)
        return result

    @staticmethod
    def key(
        pipeline: Pipeline,
        X: pd.DataFrame,
        y: pd.Series,
        folds: Folds,
        resample: bool,
        train_auc_sample: int,
    ) -> str:
        """Empreinte de tout ce qui détermine le résultat de la validation croisée."""
        parts = [
            joblib.hash(clone(pipeline)),
            joblib.hash(X),
            joblib.hash(y),
            joblib.hash(folds),
            repr((resample, train_auc_sample, RANDOM_STATE)),
            train.CODE_FINGERPRINT,
            repr(
                (
                    platform.python_version(),
                    sklearn.__version__,
                    lightgbm.__version__,
                    np.__version__,
                    pd.__version__,
                    joblib.__version__,
                )
            ),
        ]
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:32]

    @staticmethod
    def _read(path: Path) -> CVResult | None:
        """Résultat enregistré, ou None s'il est absent ou illisible : il sera alors recalculé."""
        if not path.exists():
            return None
        try:
            result = joblib.load(path)
        except UNREADABLE_CACHE_ERRORS as error:
            # Signalé : un recalcul peut coûter de quelques minutes à près de deux heures
            logger.warning("Cache illisible, recalcul de la validation croisée : %s (%s)", path.name, error)
            return None
        if not isinstance(result, CVResult):
            logger.warning("Cache d'un type inattendu, recalcul : %s", path.name)
            return None
        return result

    @staticmethod
    def _write(path: Path, result: CVResult) -> None:
        """Enregistre le résultat par écriture atomique (src/cache_io.py).

        Une erreur système (fichier verrouillé par un antivirus ou OneDrive, disque plein) est
        journalisée par AtomicFile.write_tolerant et n'interrompt pas le notebook : le résultat
        calculé est renvoyé, seule sa relecture ultérieure est perdue.
        """
        AtomicFile(path).write_tolerant(lambda stream: joblib.dump(result, stream))
