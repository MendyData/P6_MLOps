"""Explicabilité SHAP du modèle de scoring : importance globale et explication d'une demande.

Logique métier seulement (calculs et contrôles) : les graphiques sont dans src/plots.py.

Méthode : TreeExplainer exact sur le classifieur à arbres, appliqué aux variables après
prétraitement (celles que le modèle reçoit réellement). Les valeurs SHAP sont exprimées en
log-odds : valeur de base + somme des contributions = score brut du modèle, dont la
fonction logistique redonne la probabilité. Ce contrôle d'additivité est vérifié pour chaque
explication locale, et sur les premières demandes de chaque explication globale (y compris
relue du cache), afin que l'explication montrée corresponde exactement aux scores du modèle.
Un écart lève ExplanationInconsistentError (et non une AssertionError, désactivée par python -O).

Cache : les valeurs SHAP globales (le calcul coûteux) sont enregistrées sous forme numérique
dans SHAP_CACHE_DIR, avec une clé qui couvre le pipeline ajusté, les données expliquées, la
configuration, le code de ce module et les versions de SHAP, LightGBM, scikit-learn et numpy.
Toute modification de l'un de ces éléments produit une nouvelle clé. Aucun objet SHAP n'est
sérialisé : seulement des tableaux et des noms de variables. Un index non numérique (par exemple
des identifiants de demandes sous forme de chaînes) est enregistré en chaînes de longueur fixe
(np.str_) : un tableau d'objets Python exigerait pickle et ne pourrait pas être relu avec
allow_pickle=False. L'écriture passe par AtomicFile (src/cache_io.py) : atomique, et tolérante
aux erreurs système, pour ne jamais perdre un résultat calculé faute de pouvoir l'enregistrer.
"""

import hashlib
import logging
import sys
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import numpy as np
import numpy.typing as npt
import pandas as pd
import shap
import sklearn
from sklearn.pipeline import Pipeline

from src.cache_io import AtomicFile
from src.config import SHAP_CACHE_DIR
from src.fingerprint import CodeFingerprint

logger = logging.getLogger(__name__)

# Empreinte du code de ce module, calculée une fois à son chargement (clé du cache SHAP) :
# elle décrit le code exécuté, même si le fichier est modifié ensuite
CODE_FINGERPRINT = CodeFingerprint.of_module(sys.modules[__name__])

# Tolérance du contrôle d'additivité (log-odds) : erreurs d'arrondi du calcul en flottants
ADDITIVITY_TOLERANCE = 1e-6
# Nombre de demandes d'une explication globale soumises au contrôle d'additivité
ADDITIVITY_CHECK_ROWS = 20
# Erreurs d'un fichier de cache tronqué, corrompu ou écrit par d'autres versions. Un .npz est une
# archive zip : une archive tronquée lève zipfile.BadZipFile, un flux compressé abîmé zlib.error.
UNREADABLE_CACHE_ERRORS = (
    OSError,
    EOFError,
    ValueError,
    KeyError,
    TypeError,
    zipfile.BadZipFile,
    zlib.error,
)


class ExplanationInconsistentError(RuntimeError):
    """Les valeurs SHAP ne redonnent pas le score du modèle : l'explication serait trompeuse."""


def _sigmoid(score: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Probabilité correspondant à un score brut en log-odds."""
    return np.asarray(1.0 / (1.0 + np.exp(-score)), dtype=np.float64)


# eq=False : l'égalité générée comparerait des tableaux et des DataFrame champ par champ, ce qui
# lève « truth value ambiguous » ; les explications se comparent donc par identité.
@dataclass(frozen=True, eq=False)
class GlobalExplanation:
    """Valeurs SHAP d'un échantillon de demandes et importance globale qui en découle."""

    values: npt.NDArray[np.float64]  # une ligne par demande, une colonne par variable encodée
    base_value: float  # score brut moyen du modèle (log-odds), commun à toutes les demandes
    data: pd.DataFrame  # variables encodées des demandes expliquées
    from_cache: bool = False  # vrai si les valeurs sont relues dans le cache

    @property
    def importance(self) -> pd.Series:
        """Moyenne des valeurs SHAP absolues par variable, de la plus à la moins influente."""
        mean_abs = np.abs(self.values).mean(axis=0)
        return pd.Series(mean_abs, index=self.data.columns, name="shap_moyen_abs").sort_values(
            ascending=False
        )

    def to_shap(self) -> shap.Explanation:
        """Objet SHAP reconstruit à partir des tableaux, pour les graphiques de src/plots.py."""
        return shap.Explanation(
            values=self.values,
            base_values=np.full(len(self.values), self.base_value),
            data=self.data.to_numpy(),
            feature_names=list(self.data.columns),
        )


@dataclass(frozen=True, eq=False)
class LocalExplanation:
    """Explication d'une demande : décision du modèle et contribution de chaque variable."""

    probability: float  # probabilité de difficultés de paiement (TARGET = 1)
    threshold: float  # seuil de décision appliqué
    base_value: float  # score brut moyen du modèle (log-odds)
    contributions: pd.DataFrame  # colonnes « valeur » et « contribution_shap », une ligne par variable

    @property
    def prediction(self) -> int:
        """Classe prédite : 1 (refus, risque élevé) si probabilité >= seuil, sinon 0."""
        return int(self.probability >= self.threshold)

    def top(self, n: int) -> pd.DataFrame:
        """Les n variables qui augmentent le plus le risque, puis les n qui le diminuent le plus."""
        up = self.contributions.nlargest(n, "contribution_shap").assign(sens="augmente le risque")
        down = self.contributions.nsmallest(n, "contribution_shap").assign(sens="diminue le risque")
        return pd.concat([up, down])

    def to_shap(self) -> shap.Explanation:
        """Objet SHAP d'une demande, pour le graphique en cascade de src/plots.py."""
        return shap.Explanation(
            values=self.contributions["contribution_shap"].to_numpy(),
            base_values=self.base_value,
            data=self.contributions["valeur"].to_numpy(),
            feature_names=list(self.contributions.index),
        )


class ShapExplainer:
    """Explications SHAP d'un pipeline ajusté (prétraitement + classifieur à arbres).

    Un seul TreeExplainer est construit par instance et réutilisé pour toutes les
    explications d'une même exécution.
    """

    def __init__(self, pipeline: Pipeline, cache_dir: Path | None = SHAP_CACHE_DIR) -> None:
        """Mémorise le pipeline ajusté ; `cache_dir=None` désactive le cache disque."""
        self._pipeline = pipeline
        self._preprocessor = pipeline[:-1]
        self._model = pipeline[-1]
        self._cache_dir = cache_dir
        self._explainer: shap.TreeExplainer | None = None

    @property
    def explainer(self) -> shap.TreeExplainer:
        """TreeExplainer du classifieur, construit au premier usage puis réutilisé."""
        if self._explainer is None:
            self._explainer = shap.TreeExplainer(self._model)
        return self._explainer

    def encode(self, X: pd.DataFrame) -> pd.DataFrame:
        """Variables d'entrée transformées par le prétraitement du pipeline."""
        encoded = self._preprocessor.transform(X)
        if not isinstance(encoded, pd.DataFrame):
            raise TypeError("Le prétraitement doit produire un DataFrame (set_output(transform='pandas'))")
        return encoded

    def _shap_values(self, encoded: pd.DataFrame) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Valeurs SHAP (demandes x variables) et valeurs de base, en log-odds de la classe 1."""
        explanation = self.explainer(encoded)
        values = np.asarray(explanation.values, dtype=np.float64)
        base = np.asarray(explanation.base_values, dtype=np.float64)
        if values.ndim == 3:  # une sortie par classe : seule la classe 1 (risque) est retenue
            values, base = values[:, :, 1], base[:, 1]
        return values, np.broadcast_to(base, (len(values),)).astype(np.float64)

    def _raw_scores(self, encoded: pd.DataFrame) -> npt.NDArray[np.float64]:
        """Score brut (log-odds de la classe 1) du classifieur pour des variables encodées.

        LightGBM le fournit directement (raw_score=True, qui respecte best_iteration_ en cas
        d'arrêt anticipé) ; pour un autre classifieur, logit de la probabilité de la classe 1.
        """
        if isinstance(self._model, lightgbm.LGBMClassifier):
            return np.asarray(self._model.predict_proba(encoded, raw_score=True), dtype=np.float64)
        probability = np.asarray(self._model.predict_proba(encoded)[:, 1], dtype=np.float64)
        clipped = np.clip(probability, np.finfo(np.float64).tiny, 1.0 - np.finfo(np.float64).eps)
        return np.asarray(np.log(clipped / (1.0 - clipped)), dtype=np.float64)

    def _check_additivity(
        self, encoded: pd.DataFrame, values: npt.NDArray[np.float64], base_value: float
    ) -> None:
        """Vérifie valeur de base + somme des SHAP = score brut du modèle, ligne par ligne."""
        explained = base_value + values.sum(axis=1)
        expected = self._raw_scores(encoded)
        gaps = np.abs(explained - expected)
        if not np.all(gaps <= ADDITIVITY_TOLERANCE):
            worst = int(np.argmax(gaps))
            raise ExplanationInconsistentError(
                f"Explication incohérente : SHAP donne un score brut de {explained[worst]:.8f}, "
                f"le modèle {expected[worst]:.8f} (écart maximal {gaps[worst]:.2e} sur {len(gaps)} demandes)"
            )

    def global_explanation(self, X: pd.DataFrame) -> GlobalExplanation:
        """Valeurs SHAP des demandes de X (variables d'entrée), relues dans le cache si possible.

        L'additivité est contrôlée sur les ADDITIVITY_CHECK_ROWS premières demandes, que les
        valeurs viennent d'être calculées ou soient relues du cache.
        """
        path = self._cache_path(X)
        cached = self._read(path) if path is not None else None
        if cached is not None:
            result = cached
        else:
            encoded = self.encode(X)
            values, base = self._shap_values(encoded)
            result = GlobalExplanation(values=values, base_value=float(base[0]), data=encoded)
        checked = slice(0, ADDITIVITY_CHECK_ROWS)
        self._check_additivity(result.data.iloc[checked], result.values[checked], result.base_value)
        if cached is None and path is not None:
            self._write(path, result)
        return result

    def local_explanation(self, row: pd.DataFrame, threshold: float) -> LocalExplanation:
        """Explication d'une seule demande, vérifiée contre la probabilité du pipeline."""
        if len(row) != 1:
            raise ValueError(f"Une explication locale porte sur une seule demande, reçu {len(row)}")
        encoded = self.encode(row)
        values, base = self._shap_values(encoded)
        probability = float(self._pipeline.predict_proba(row)[0, 1])
        shap_probability = float(_sigmoid(np.asarray(base[0] + values[0].sum())))
        if not np.isclose(shap_probability, probability, atol=ADDITIVITY_TOLERANCE):
            raise ExplanationInconsistentError(
                f"Explication incohérente : SHAP donne {shap_probability:.8f}, le modèle {probability:.8f}"
            )
        contributions = pd.DataFrame(
            {"valeur": encoded.iloc[0].to_numpy(), "contribution_shap": values[0]}, index=encoded.columns
        )
        return LocalExplanation(probability, float(threshold), float(base[0]), contributions)

    # --- Cache des valeurs globales -------------------------------------------------
    def cache_key(self, X: pd.DataFrame) -> str:
        """Empreinte de tout ce qui détermine les valeurs SHAP de X."""
        parts = [
            joblib.hash(self._pipeline),
            joblib.hash(X),
            repr({"explainer": "TreeExplainer", "output": "log-odds classe 1"}),
            CODE_FINGERPRINT,
            repr((shap.__version__, lightgbm.__version__, sklearn.__version__, np.__version__)),
        ]
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:32]

    def _cache_path(self, X: pd.DataFrame) -> Path | None:
        """Fichier de cache des valeurs de X, ou None si le cache est désactivé."""
        return None if self._cache_dir is None else self._cache_dir / f"shap_{self.cache_key(X)}.npz"

    @staticmethod
    def _read(path: Path) -> GlobalExplanation | None:
        """Valeurs enregistrées, ou None si elles sont absentes ou illisibles (recalcul)."""
        if not path.exists():
            return None
        try:
            # allow_pickle=False : seuls des tableaux numériques et des chaînes sont relus
            with np.load(path, allow_pickle=False) as stored:
                data = pd.DataFrame(stored["data"], columns=stored["columns"].tolist(), index=stored["index"])
                return GlobalExplanation(
                    values=stored["values"],
                    base_value=float(stored["base_value"]),
                    data=data,
                    from_cache=True,
                )
        except UNREADABLE_CACHE_ERRORS as error:
            logger.warning("Cache SHAP illisible, recalcul : %s (%s)", path.name, error)
            return None

    @staticmethod
    def _storable_index(index: pd.Index) -> npt.NDArray[Any]:
        """Index enregistrable sans pickle : numérique tel quel, sinon chaînes de type np.str_."""
        if pd.api.types.is_numeric_dtype(index.dtype) and not pd.api.types.is_bool_dtype(index.dtype):
            return index.to_numpy()
        return np.asarray(index.astype(str), dtype=np.str_)

    @staticmethod
    def _write(path: Path, result: GlobalExplanation) -> bool:
        """Écriture atomique et tolérante ; renvoie False si le fichier n'a pas pu être écrit.

        Une erreur système (verrou, droits, disque plein) est journalisée par AtomicFile : le
        résultat calculé reste renvoyé à l'appelant, seul l'enregistrement est perdu.
        """
        arrays: dict[str, Any] = {
            "values": result.values,
            "base_value": np.asarray(result.base_value),
            "data": result.data.to_numpy(dtype=np.float64),
            "columns": np.asarray(result.data.columns, dtype=str),
            "index": ShapExplainer._storable_index(result.data.index),
        }
        return AtomicFile(path).write_tolerant(lambda stream: np.savez(stream, **arrays))
