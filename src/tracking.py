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

# Fichiers dont une modification change les résultats ; les notebooks et rapports en sont
# exclus, car leur exécution les modifie elle-même.
TRACKED_CODE_PATHS = ("src", "tests", "scripts", "pyproject.toml", "uv.lock")
TRACKED_LIBRARIES = ("mlflow", "scikit-learn", "lightgbm", "pandas", "numpy", "shap")
UNKNOWN = "inconnu"
GIT_TIMEOUT_SECONDS = 30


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
        modified = UNKNOWN if self.code_modified is None else str(self.code_modified).lower()
        return {
            "git_commit": self.git_commit,
            "code_non_commite": modified,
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
