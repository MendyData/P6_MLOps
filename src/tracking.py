"""Provenance des runs MLflow : version du code, du notebook, des bibliothèques et du système.

Chaque run du notebook 03 porte ces tags, pour retrouver les conditions exactes de
l'expérience : commit git, présence de modifications non commitées dans le code, versions
de Python et des bibliothèques qui déterminent les résultats, système et processeur,
empreinte du code du notebook et identité de ce code avec celui du commit.
"""

import hashlib
import platform
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import nbformat

from src.config import PROJ_ROOT

# Chemins dont une modification non commitée rend le commit enregistré insuffisant pour
# reproduire le run : le code (src, scripts) et les dépendances (pyproject.toml, uv.lock),
# qui changent les résultats, mais aussi les tests. Une modification des tests ne change pas
# les résultats ; elle marque pourtant le code comme modifié, choix volontairement prudent :
# le commit enregistré doit correspondre exactement à l'état vérifié du dépôt. Les notebooks
# et rapports en sont exclus, car leur exécution les modifie elle-même.
TRACKED_CODE_PATHS = ("src", "tests", "scripts", "pyproject.toml", "uv.lock")
TRACKED_LIBRARIES = ("mlflow", "scikit-learn", "lightgbm", "pandas", "numpy", "shap")
UNKNOWN = "inconnu"
# Tag de provenance : le run vient-il d'un code non commité ? Lu par la garde de promotion.
CODE_MODIFIED_TAG = "code_non_commite"
# Seule valeur de ce tag qui atteste que le commit enregistré reproduit le run. La garde de
# promotion refuse toute autre valeur : code modifié ("true"), état inconnu, tag absent ou
# mal formé (liste blanche : une provenance non attestée n'est jamais présumée propre).
COMMITTED_CODE_STATE = "false"
# Tags du notebook : empreinte de son code, et identité de ce code avec la version commitée.
# Le notebook est exclu du statut git (son exécution le modifie) : sans le second tag, un
# notebook modifié puis exécuté sans commit produirait un run que le commit ne reproduit pas.
NOTEBOOK_SHA_TAG = "notebook_sha"
NOTEBOOK_COMMITTED_TAG = "notebook_commite"
# Seule valeur qui atteste que le code du notebook est celui du commit ; la garde de promotion
# refuse toute autre valeur ("false", "inconnu", absente), comme pour COMMITTED_CODE_STATE
COMMITTED_NOTEBOOK_STATE = "true"
# Système et processeur : LightGBM déterministe ne garantit des résultats identiques qu'avec
# le même système, le même processeur et les mêmes versions
SYSTEM_TAG = "systeme"
PROCESSOR_TAG = "processeur"
GIT_TIMEOUT_SECONDS = 30


class NotebookVersionMismatchError(RuntimeError):
    """Le run retenu n'a pas été produit par la version actuelle du code du notebook."""


class ProvenanceChangedError(RuntimeError):
    """La provenance a changé pendant l'exécution : le modèle ne correspondrait plus à ses tags."""


@dataclass(frozen=True)
class RunProvenance:
    """Version du code et de l'environnement au moment d'un run."""

    git_commit: str
    code_modified: bool | None
    library_versions: dict[str, str] = field(default_factory=dict)
    # Inconnus par défaut : une provenance construite à la main ne les invente pas
    system: str = UNKNOWN
    processor: str = UNKNOWN

    @classmethod
    def collect(cls, repo_dir: Path = PROJ_ROOT) -> "RunProvenance":
        """Interroge git et les métadonnées des paquets installés."""
        commit = cls._git(repo_dir, "rev-parse", "HEAD")
        status = cls._git(repo_dir, "status", "--porcelain", "--", *TRACKED_CODE_PATHS)
        return cls(
            git_commit=commit or UNKNOWN,
            # Statut illisible : état inconnu, jamais déclaré propre par défaut
            code_modified=None if commit is None or status is None else bool(status),
            library_versions={"python": platform.python_version(), **cls._library_versions()},
            # platform.platform() donne le numéro de build (Windows-10-10.0.26300 sous Windows 11 :
            # Python 3.11 ne distingue pas les deux noms, le build suffit à identifier le système)
            system=platform.platform() or UNKNOWN,
            # processor() est vide sur certains Linux : l'architecture (machine) le remplace
            processor=platform.processor() or platform.machine() or UNKNOWN,
        )

    def tags(self) -> dict[str, str]:
        """Tags MLflow de provenance."""
        if self.code_modified is None:
            modified = UNKNOWN
        else:
            modified = "true" if self.code_modified else COMMITTED_CODE_STATE
        return {
            "git_commit": self.git_commit,
            CODE_MODIFIED_TAG: modified,
            SYSTEM_TAG: self.system,
            PROCESSOR_TAG: self.processor,
            **{f"version_{name}": value for name, value in self.library_versions.items()},
        }

    @classmethod
    def require_unchanged(cls, recorded: Mapping[str, str], repo_dir: Path = PROJ_ROOT) -> None:
        """Refuse de poursuivre si la provenance a changé depuis le début de l'exécution.

        Le modèle final emporte une copie du dossier src au moment de sa journalisation,
        plusieurs heures après le calcul de la provenance en tête du notebook 03. Un commit, une
        modification du code ou une autre version de bibliothèque entre-temps rendrait les tags
        du run faux sans alerte : la provenance est recalculée juste avant la journalisation et
        comparée à celle du run (``recorded`` : les tags de ``tags()``, d'autres tags éventuels
        en plus sont ignorés).

        Limite : un code déjà non commité au départ (``code_non_commite = true``) peut encore
        changer sans que ce tag bouge ; la garde de promotion refuse de toute façon ce modèle.
        """
        current = cls.collect(repo_dir).tags()
        changed = [key for key, value in current.items() if recorded.get(key) != value]
        if changed:
            details = " ; ".join(f"{key} : {recorded.get(key)!r} -> {current[key]!r}" for key in changed)
            raise ProvenanceChangedError(
                f"Provenance modifiée pendant l'exécution ({details}) : relancer le notebook 03 "
                "depuis le début, sans modifier le dépôt pendant le calcul"
            )

    @classmethod
    def notebook_tags(cls, notebook: Path, repo_dir: Path = PROJ_ROOT) -> dict[str, str]:
        """Empreinte du code du notebook et son identité avec la version du dernier commit.

        La version commitée est lue par ``git show HEAD:<chemin>`` et comparée sur le code seul
        (les sorties de l'exécution en cours ne comptent pas). Valeurs du tag notebook_commite :
        "true" si le code est identique ; "false" si le code diffère ou si le notebook n'est pas
        dans le commit ; "inconnu" hors dépôt, hors du dossier du dépôt ou si la version
        commitée n'est pas un notebook lisible (jamais présumé commité par défaut).
        """
        current = cls.notebook_fingerprint(notebook)
        return {
            NOTEBOOK_SHA_TAG: current,
            NOTEBOOK_COMMITTED_TAG: cls._notebook_state(notebook, repo_dir, current),
        }

    @classmethod
    def _notebook_state(cls, notebook: Path, repo_dir: Path, current: str) -> str:
        """État du notebook par rapport au commit : "true", "false" ou "inconnu"."""
        try:
            relative = notebook.resolve().relative_to(repo_dir.resolve()).as_posix()
        except ValueError:
            return UNKNOWN
        if cls._git(repo_dir, "rev-parse", "HEAD") is None:
            return UNKNOWN
        # "./" : chemin relatif au dossier repo_dir, même s'il n'est pas la racine du dépôt
        committed = cls._git(repo_dir, "show", f"HEAD:./{relative}")
        if committed is None:
            return "false"  # dépôt lisible, mais notebook absent du commit
        try:
            committed_fingerprint = cls._code_fingerprint(nbformat.reads(committed, as_version=4))
        except (ValueError, KeyError, AttributeError, TypeError):
            # NotJSONError et NBFormatError dérivent de ValueError ; structure inattendue sinon
            return UNKNOWN
        return COMMITTED_NOTEBOOK_STATE if committed_fingerprint == current else "false"

    @staticmethod
    def _git(repo_dir: Path, *args: str) -> str | None:
        """Sortie d'une commande git, ou None si git est absent ou le dossier hors dépôt."""
        try:
            completed = subprocess.run(
                ["git", *args],
                cwd=repo_dir,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=GIT_TIMEOUT_SECONDS,
                check=True,
            )
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return None
        return completed.stdout.strip()

    @staticmethod
    def notebook_fingerprint(notebook: Path) -> str:
        """Empreinte du code d'un notebook (cellules de code seules, sans les sorties).

        Le notebook n'entre pas dans le statut git, car son exécution le modifie : cette
        empreinte identifie la version du code réellement exécutée.
        """
        return RunProvenance._code_fingerprint(nbformat.read(notebook, as_version=4))

    @staticmethod
    def _code_fingerprint(notebook: nbformat.NotebookNode) -> str:
        """Empreinte des cellules de code d'un notebook déjà lu (16 premiers caractères du SHA-256)."""
        code = "\n\x00\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
        return hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def require_same_notebook(cls, run_notebook_sha: object, notebook: Path) -> None:
        """Refuse un run produit par une autre version du code du notebook.

        Sans ce contrôle, le notebook 04 enregistrerait le dernier run final même si le
        notebook 03 a changé depuis : le modèle publié ne correspondrait plus au code
        d'entraînement publié à côté de lui. ``run_notebook_sha`` est le tag notebook_sha du
        run tel que search_runs le renvoie : absent, il vaut None, NaN ou pd.NA, et le run est
        refusé (provenance non attestée, comme pour la garde de promotion).
        """
        rerun = f"Réexécuter {notebook.name} avant d'enregistrer son modèle."
        if not isinstance(run_notebook_sha, str) or not run_notebook_sha:
            raise NotebookVersionMismatchError(
                f"Le run ne porte pas d'empreinte de {notebook.name} (tag notebook_sha : "
                f"{run_notebook_sha!r}). {rerun}"
            )
        current = cls.notebook_fingerprint(notebook)
        if run_notebook_sha != current:
            raise NotebookVersionMismatchError(
                f"Le run vient d'une autre version de {notebook.name} (empreinte du run : "
                f"{run_notebook_sha}, version actuelle : {current}). {rerun}"
            )

    @staticmethod
    def _library_versions() -> dict[str, str]:
        """Versions installées des bibliothèques suivies."""
        versions: dict[str, str] = {}
        for name in TRACKED_LIBRARIES:
            try:
                versions[name] = version(name)
            except PackageNotFoundError:
                versions[name] = UNKNOWN
        return versions
