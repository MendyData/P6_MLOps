"""Test d'intégration : serveur MLflow sur PostgreSQL, du schéma jusqu'aux artefacts.

Exécuté seulement si P6_TEST_POSTGRES_URI désigne une base PostgreSQL jetable (intégration
continue : conteneur de service GitHub Actions). En local, il est ignoré : la base du projet
n'est jamais utilisée par les tests.
Exécution : P6_TEST_POSTGRES_URI=postgresql://... uv run pytest tests/test_mlflow_server_postgres.py
"""

import os
import subprocess
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import mlflow
import pytest
from mlflow import MlflowClient

from src.config import MLFLOW_ARTIFACTS_DIR
from src.mlflow_backend import BackendStoreUri, SchemaInitializer, ServerLauncher

TEST_URI_VARIABLE = "P6_TEST_POSTGRES_URI"
TEST_TRACKING_URI = "http://127.0.0.1:5055"  # port distinct du serveur du projet
STARTUP_TIMEOUT_SECONDS = 120

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.getenv(TEST_URI_VARIABLE), reason=f"{TEST_URI_VARIABLE} non définie : pas de base jetable"
    ),
]


def wait_for_health(url: str, process: subprocess.Popen, timeout: float) -> None:
    """Attend que le serveur réponde sur /health ; échoue dès qu'il s'arrête, ou après le délai."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Le serveur MLflow s'est arrêté au démarrage (code {process.returncode})")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            pass  # serveur pas encore à l'écoute : nouvel essai après la pause
        time.sleep(1)
    raise TimeoutError(f"Le serveur MLflow ne répond pas sur {url} après {timeout} s")


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[str, Path]]:
    """Schéma initialisé, puis serveur MLflow démarré sur la base jetable.

    Le serveur tourne dans un dossier temporaire : sa destination d'artefacts, relative
    (./mlartifacts), n'atteint jamais le dossier mlartifacts/ du projet.
    """
    uri = BackendStoreUri.from_environ({"MLFLOW_BACKEND_STORE_URI": os.environ[TEST_URI_VARIABLE]})
    SchemaInitializer(uri).initialize()
    launcher = ServerLauncher(uri, tracking_uri=TEST_TRACKING_URI)
    workdir = tmp_path_factory.mktemp("serveur_mlflow")
    process = subprocess.Popen(launcher.command(), env=launcher.environment(os.environ), cwd=workdir)
    try:
        wait_for_health(TEST_TRACKING_URI, process, STARTUP_TIMEOUT_SECONDS)
        yield TEST_TRACKING_URI, workdir / MLFLOW_ARTIFACTS_DIR.name
    finally:
        process.terminate()
        process.wait(timeout=30)


def test_schema_idempotent() -> None:
    """Sur une base déjà initialisée, aucune table n'est recréée."""
    uri = BackendStoreUri.from_environ({"MLFLOW_BACKEND_STORE_URI": os.environ[TEST_URI_VARIABLE]})
    first = SchemaInitializer(uri).initialize()
    second = SchemaInitializer(uri).initialize()
    assert second.tables_before == second.tables_after == first.tables_after > 0
    assert not second.created


def test_run_et_artefact_via_le_serveur(server: tuple[str, Path], tmp_path: Path) -> None:
    """Un run est relu depuis PostgreSQL et son artefact arrive dans le dossier du serveur."""
    tracking_uri, artifacts_dir = server
    mlflow.set_tracking_uri(tracking_uri)
    try:
        experiment_id = mlflow.create_experiment(f"integration-{time.time_ns()}")
        assert MlflowClient().get_experiment(experiment_id).artifact_location.startswith("mlflow-artifacts:/")
        note = tmp_path / "note.txt"
        note.write_text("integration", encoding="utf-8")
        with mlflow.start_run(experiment_id=experiment_id) as run:
            mlflow.log_param("backend", "postgresql")
            mlflow.log_artifact(str(note))
        stored = MlflowClient().get_run(run.info.run_id)
        assert stored.data.params == {"backend": "postgresql"}
        assert list(artifacts_dir.rglob(f"{run.info.run_id}/artifacts/note.txt"))
    finally:
        mlflow.set_tracking_uri(None)
