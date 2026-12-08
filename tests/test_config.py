"""Tests de l'environnement du projet : fichier .env, coûts, URI de suivi MLflow, Kaggle.

La résolution reçoit l'environnement en paramètre : les tests ne dépendent donc ni du .env
du projet ni des variables de la session.
Exécution depuis la racine du projet : uv run pytest tests/test_config.py
"""

from pathlib import Path

import pytest

from src.config import (
    DEFAULT_MLFLOW_TRACKING_URI,
    SERVER_ONLY_VARIABLES,
    ProjectEnvironment,
)


def test_uri_par_defaut_vise_le_serveur_local() -> None:
    """Sans variable d'environnement, le suivi passe par le serveur MLflow local."""
    assert ProjectEnvironment({}).tracking_uri() == DEFAULT_MLFLOW_TRACKING_URI
    assert DEFAULT_MLFLOW_TRACKING_URI == "http://127.0.0.1:5000"


def test_variable_d_environnement_prioritaire() -> None:
    """MLFLOW_TRACKING_URI remplace la valeur par défaut (CI, autre serveur)."""
    environ = {"MLFLOW_TRACKING_URI": "http://mlflow.example:8080"}
    assert ProjectEnvironment(environ).tracking_uri() == "http://mlflow.example:8080"


def test_variable_vide_ignoree() -> None:
    """Une ligne MLFLOW_TRACKING_URI= laissée vide ne doit pas produire une URI vide."""
    assert ProjectEnvironment({"MLFLOW_TRACKING_URI": "  "}).tracking_uri() == DEFAULT_MLFLOW_TRACKING_URI


class TestLoadProjectEnv:
    """Chargement du .env : les secrets du serveur MLflow n'entrent pas dans les notebooks."""

    @pytest.fixture
    def env_file(self, tmp_path: Path) -> Path:
        """Fichier .env temporaire contenant une variable ordinaire et l'URI du serveur."""
        path = tmp_path / ".env"
        path.write_text(
            "COST_FN=12\nMLFLOW_BACKEND_STORE_URI=postgresql://u:secret@h:5432/d\n",
            encoding="utf-8",
        )
        return path

    def test_variable_du_serveur_jamais_chargee(self, env_file: Path) -> None:
        """MLFLOW_BACKEND_STORE_URI reste hors de l'environnement des notebooks."""
        environ: dict[str, str] = {}
        ProjectEnvironment(environ).load_env_file(env_file)
        assert "MLFLOW_BACKEND_STORE_URI" in SERVER_ONLY_VARIABLES
        assert "MLFLOW_BACKEND_STORE_URI" not in environ
        assert environ["COST_FN"] == "12"

    def test_environnement_existant_prioritaire(self, env_file: Path) -> None:
        """Comme python-dotenv par défaut : une variable déjà définie n'est pas écrasée."""
        environ = {"COST_FN": "20"}
        ProjectEnvironment(environ).load_env_file(env_file)
        assert environ["COST_FN"] == "20"

    def test_fichier_absent_sans_erreur(self, tmp_path: Path) -> None:
        """Sans .env (CI), rien n'est chargé et rien n'échoue."""
        environ: dict[str, str] = {}
        ProjectEnvironment(environ).load_env_file(tmp_path / ".env")
        assert environ == {}


class TestReadCost:
    """Les coûts métier lus dans l'environnement sont validés."""

    def test_valeur_par_defaut_et_lecture(self) -> None:
        """Absent ou vide : valeur par défaut ; sinon la valeur lue."""
        assert ProjectEnvironment({}).read_cost("COST_FN", 10.0) == 10.0
        assert ProjectEnvironment({"COST_FN": " "}).read_cost("COST_FN", 10.0) == 10.0
        assert ProjectEnvironment({"COST_FN": "20"}).read_cost("COST_FN", 10.0) == 20.0

    @pytest.mark.parametrize("raw", ["dix", "0", "-1", "nan", "inf"])
    def test_valeur_invalide_refusee(self, raw: str) -> None:
        """Non numérique, nul, négatif ou non fini : erreur explicite nommant la variable."""
        with pytest.raises(ValueError, match="COST_FN"):
            ProjectEnvironment({"COST_FN": raw}).read_cost("COST_FN", 10.0)


class TestSetupKaggleAuth:
    """Le token Kaggle KGAT_ est rendu disponible à kagglehub par KAGGLE_API_TOKEN."""

    @staticmethod
    def _home_with_key(tmp_path: Path, key: str) -> Path:
        """Dossier personnel temporaire contenant un fichier .kaggle/kaggle.json."""
        kaggle_dir = tmp_path / ".kaggle"
        kaggle_dir.mkdir()
        (kaggle_dir / "kaggle.json").write_text(f'{{"key": "{key}"}}', encoding="utf-8")
        return tmp_path

    def test_token_deja_defini_conserve(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Un KAGGLE_API_TOKEN déjà présent n'est jamais remplacé par kaggle.json."""
        monkeypatch.setattr(Path, "home", lambda: self._home_with_key(tmp_path, "KGAT_fichier"))
        environ = {"KAGGLE_API_TOKEN": "KGAT_existant"}
        ProjectEnvironment(environ).setup_kaggle_auth()
        assert environ == {"KAGGLE_API_TOKEN": "KGAT_existant"}

    @pytest.mark.parametrize(
        ("key", "expected"), [("KGAT_abc", {"KAGGLE_API_TOKEN": "KGAT_abc"}), ("ancienne", {})]
    )
    def test_cle_kgat_seule_copiee(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str, expected: dict[str, str]
    ) -> None:
        """Seul un token KGAT_ de kaggle.json est copié ; une ancienne clé reste dans le fichier."""
        monkeypatch.setattr(Path, "home", lambda: self._home_with_key(tmp_path, key))
        environ: dict[str, str] = {}
        ProjectEnvironment(environ).setup_kaggle_auth()
        assert environ == expected


def test_aucun_secret_dans_la_representation() -> None:
    """Le repr (traces d'erreur, sorties de notebook, diffs pytest) n'affiche pas l'environnement."""
    environ = {"KAGGLE_API_TOKEN": "KGAT_secret", "MLFLOW_TRACKING_URI": "http://u:motdepasse@h"}
    environment = ProjectEnvironment(environ)
    assert "KGAT_secret" not in repr(environment) and "motdepasse" not in repr(environment)
    assert environment != ProjectEnvironment(dict(environ))  # égalité par identité, sans comparer
    hash(environment)  # hachable malgré le dictionnaire mutable qu'il porte
