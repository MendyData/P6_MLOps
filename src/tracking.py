"""Provenance des runs MLflow : version du code et des bibliothèques.

Chaque run du notebook 03 porte ces tags, pour retrouver les conditions exactes de
l'expérience : commit git, présence de modifications non commitées dans le code, versions
de Python et des bibliothèques qui déterminent les résultats, empreinte du code du notebook.
"""

import hashlib
import platform
import subprocess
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
GIT_TIMEOUT_SECONDS = 30


class NotebookVersionMismatchError(RuntimeError):
    """Le run retenu n'a pas été produit par la version actuelle du code du notebook."""


@dataclass(frozen=True)
class RunProvenance:
    """Version du code et de l'environnement au moment d'un run."""

    git_commit: str
    code_modified: bool | None
    library_versions: dict[str, str] = field(default_factory=dict)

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
            **{f"version_{name}": value for name, value in self.library_versions.items()},
        }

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
        cells = nbformat.read(notebook, as_version=4).cells
        code = "\n\x00\n".join(cell.source for cell in cells if cell.cell_type == "code")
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
