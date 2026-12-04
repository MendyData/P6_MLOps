"""Tests de la résolution de l'URI de suivi MLflow.

La résolution reçoit l'environnement en paramètre : les tests ne dépendent donc ni du .env
du projet ni des variables de la session.
Exécution depuis la racine du projet : uv run pytest tests/test_config.py
"""

from pathlib import Path

import pytest

from src.config import (
    DEFAULT_MLFLOW_TRACKING_URI,
    SERVER_ONLY_VARIABLES,
    load_project_env,
    read_cost,
    resolve_tracking_uri,
)


def test_uri_par_defaut_vise_le_serveur_local() -> None:
    """Sans variable d'environnement, le suivi passe par le serveur MLflow local."""
    assert resolve_tracking_uri({}) == DEFAULT_MLFLOW_TRACKING_URI
    assert DEFAULT_MLFLOW_TRACKING_URI == "http://127.0.0.1:5000"


def test_variable_d_environnement_prioritaire() -> None:
    """MLFLOW_TRACKING_URI remplace la valeur par défaut (CI, autre serveur)."""
    environ = {"MLFLOW_TRACKING_URI": "http://mlflow.example:8080"}
    assert resolve_tracking_uri(environ) == "http://mlflow.example:8080"


def test_variable_vide_ignoree() -> None:
    """Une ligne MLFLOW_TRACKING_URI= laissée vide ne doit pas produire une URI vide."""
    assert resolve_tracking_uri({"MLFLOW_TRACKING_URI": "  "}) == DEFAULT_MLFLOW_TRACKING_URI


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
        load_project_env(env_file, environ)
        assert "MLFLOW_BACKEND_STORE_URI" in SERVER_ONLY_VARIABLES
        assert "MLFLOW_BACKEND_STORE_URI" not in environ
        assert environ["COST_FN"] == "12"

    def test_environnement_existant_prioritaire(self, env_file: Path) -> None:
        """Comme python-dotenv par défaut : une variable déjà définie n'est pas écrasée."""
        environ = {"COST_FN": "20"}
        load_project_env(env_file, environ)
        assert environ["COST_FN"] == "20"

    def test_fichier_absent_sans_erreur(self, tmp_path: Path) -> None:
        """Sans .env (CI), rien n'est chargé et rien n'échoue."""
        environ: dict[str, str] = {}
        load_project_env(tmp_path / ".env", environ)
        assert environ == {}


class TestReadCost:
    """Les coûts métier lus dans l'environnement sont validés."""

    def test_valeur_par_defaut_et_lecture(self) -> None:
        """Absent ou vide : valeur par défaut ; sinon la valeur lue."""
        assert read_cost({}, "COST_FN", 10.0) == 10.0
        assert read_cost({"COST_FN": " "}, "COST_FN", 10.0) == 10.0
        assert read_cost({"COST_FN": "20"}, "COST_FN", 10.0) == 20.0

    @pytest.mark.parametrize("raw", ["dix", "0", "-1", "nan", "inf"])
    def test_valeur_invalide_refusee(self, raw: str) -> None:
        """Non numérique, nul, négatif ou non fini : erreur explicite nommant la variable."""
        with pytest.raises(ValueError, match="COST_FN"):
            read_cost({"COST_FN": raw}, "COST_FN", 10.0)
