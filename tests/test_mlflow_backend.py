"""Tests du backend MLflow : masquage de l'URI et initialisation du schéma.

L'initialisation est testée sur une base SQLite temporaire : la base PostgreSQL du projet
n'est jamais touchée par les tests.
Exécution depuis la racine du projet : uv run pytest tests/test_mlflow_backend.py
"""

from pathlib import Path

import pytest
from mlflow.store.tracking import DEFAULT_ARTIFACTS_URI
from sqlalchemy import create_engine, text

import src.mlflow_backend
from src.mlflow_backend import (
    BACKEND_URI_VARIABLE,
    BackendCli,
    BackendStoreUri,
    MissingBackendUriError,
    SchemaInitializer,
    ServerLauncher,
)

SECRET = "MotDePasseTresSecret42"
POSTGRES_URI = f"postgresql://mlflow_user:{SECRET}@localhost:5432/mlflow_db"


class TestBackendStoreUri:
    """Lecture de l'URI et absence de fuite du mot de passe."""

    def test_lecture_depuis_l_environnement(self) -> None:
        """L'URI est lue dans MLFLOW_BACKEND_STORE_URI."""
        uri = BackendStoreUri.from_environ({BACKEND_URI_VARIABLE: POSTGRES_URI})
        assert uri.value == POSTGRES_URI

    @pytest.mark.parametrize("environ", [{}, {BACKEND_URI_VARIABLE: ""}, {BACKEND_URI_VARIABLE: " "}])
    def test_variable_absente_ou_vide_refusee(self, environ: dict[str, str]) -> None:
        """Sans URI, l'erreur nomme la variable attendue au lieu de démarrer sur un défaut."""
        with pytest.raises(MissingBackendUriError, match=BACKEND_URI_VARIABLE):
            BackendStoreUri.from_environ(environ)

    def test_masquage_du_mot_de_passe(self) -> None:
        """La forme affichable garde l'hôte et la base mais remplace le mot de passe."""
        masked = BackendStoreUri(POSTGRES_URI).masked
        assert SECRET not in masked
        assert masked == "postgresql://mlflow_user:***@localhost:5432/mlflow_db"

    def test_repr_et_str_ne_divulguent_rien(self) -> None:
        """Un print ou un message d'erreur sur l'objet ne doit jamais afficher le secret."""
        uri = BackendStoreUri(POSTGRES_URI)
        assert SECRET not in repr(uri)
        assert SECRET not in str(uri)
        assert SECRET not in f"{uri}"

    def test_uri_illisible_jamais_affichee(self) -> None:
        """Une URI malformée n'est pas recopiée : elle pourrait contenir le secret."""
        masked = BackendStoreUri(f"pas une uri {SECRET}").masked
        assert SECRET not in masked

    @pytest.mark.parametrize(
        "raw",
        [
            "postgresql://mlflow_user:p@ss@localhost:5432/mlflow_db",  # @ non encodé
            "postgresql://mlflow_user@localhost:5432/mlflow_db?password=p%40ss",  # mot de passe en paramètre
        ],
    )
    def test_uri_ambigue_jamais_affichee(self, raw: str) -> None:
        """Une URI dont le mot de passe est mal délimité n'est pas affichée, même en partie."""
        uri = BackendStoreUri(raw)
        redacted = uri.redact(f"erreur sur {raw}")
        assert "p@ss" not in uri.masked and "ss@" not in uri.masked and "p%40ss" not in uri.masked
        assert "ss@" not in redacted
        assert "p%40ss" not in redacted

    def test_redaction_du_mot_de_passe_encode(self) -> None:
        """La forme encodée pour URL du mot de passe est aussi retirée."""
        uri = BackendStoreUri("postgresql://u:a%2Fb%40c@h:5432/d")
        message = "auth a/b@c refusée pour postgresql://u:a%2Fb%40c@h:5432/d"
        redacted = uri.redact(message)
        assert "a/b@c" not in redacted
        assert "a%2Fb%40c" not in redacted

    def test_redaction_d_un_message_d_erreur(self) -> None:
        """Le mot de passe est retiré d'un texte quelconque, par exemple un message de pilote."""
        uri = BackendStoreUri(POSTGRES_URI)
        message = f"échec de connexion à {POSTGRES_URI} (mot de passe {SECRET})"
        assert SECRET not in uri.redact(message)


class TestReadBackendUri:
    """Le serveur lit son URI dans le .env sans passer par l'environnement des notebooks."""

    def test_lecture_dans_le_fichier_env(self, tmp_path: Path) -> None:
        """Sans variable de session, l'URI vient directement du fichier .env."""
        env_file = tmp_path / ".env"
        env_file.write_text(f"{BACKEND_URI_VARIABLE}={POSTGRES_URI}\n", encoding="utf-8")
        assert BackendStoreUri.from_env_file(env_file, {}).value == POSTGRES_URI

    def test_variable_de_session_prioritaire(self, tmp_path: Path) -> None:
        """Une variable déjà définie (script PowerShell, CI) l'emporte sur le fichier."""
        env_file = tmp_path / ".env"
        env_file.write_text(f"{BACKEND_URI_VARIABLE}=postgresql://autre:x@h/d\n", encoding="utf-8")
        environ = {BACKEND_URI_VARIABLE: POSTGRES_URI}
        assert BackendStoreUri.from_env_file(env_file, environ).value == POSTGRES_URI

    def test_absente_partout(self, tmp_path: Path) -> None:
        """Ni fichier ni variable : erreur explicite."""
        with pytest.raises(MissingBackendUriError, match="n'est pas définie"):
            BackendStoreUri.from_env_file(tmp_path / ".env", {})


class TestSchemaInitializer:
    """Création du schéma MLflow sur une base vide, idempotence."""

    @pytest.fixture
    def sqlite_uri(self, tmp_path: Path) -> BackendStoreUri:
        """URI d'une base SQLite temporaire, vide."""
        return BackendStoreUri(f"sqlite:///{(tmp_path / 'mlflow_test.db').as_posix()}")

    def test_base_vide_initialisee(self, sqlite_uri: BackendStoreUri) -> None:
        """Sur une base vide, les tables MLflow sont créées et la révision est renseignée."""
        report = SchemaInitializer(sqlite_uri).initialize()
        assert report.tables_before == 0
        assert report.tables_after > 0
        assert report.created
        assert report.revision

    def test_initialisation_idempotente(self, sqlite_uri: BackendStoreUri) -> None:
        """Un second appel ne recrée rien : le script de démarrage peut être relancé sans risque."""
        initializer = SchemaInitializer(sqlite_uri)
        first = initializer.initialize()
        second = initializer.initialize()
        assert not second.created
        assert second.tables_before == first.tables_after
        assert second.revision == first.revision

    def test_experience_par_defaut_passe_par_le_serveur(self, sqlite_uri: BackendStoreUri) -> None:
        """L'expérience 0 créée avec le schéma range ses artefacts via le serveur, pas sur disque."""
        SchemaInitializer(sqlite_uri).initialize()
        engine = create_engine(sqlite_uri.value)
        with engine.connect() as connection:
            location = connection.execute(
                text("SELECT artifact_location FROM experiments WHERE experiment_id = 0")
            ).scalar_one()
        engine.dispose()
        assert location.startswith(DEFAULT_ARTIFACTS_URI)


class TestServerLauncher:
    """Le secret passe par l'environnement du seul processus serveur."""

    def test_commande_sans_secret(self) -> None:
        """La ligne de commande, visible dans la liste des processus, ne contient pas l'URI."""
        command = ServerLauncher(BackendStoreUri(POSTGRES_URI)).command()
        assert all(SECRET not in part for part in command)
        assert command[command.index("--port") + 1] == "5000"
        assert command[command.index("--host") + 1] == "127.0.0.1"
        assert command[command.index("--artifacts-destination") + 1] == "./mlartifacts"

    def test_un_seul_processus_de_travail(self) -> None:
        """Un seul processus uvicorn : aucune socket d'écoute partagée entre processus."""
        command = ServerLauncher(BackendStoreUri(POSTGRES_URI)).command()
        assert command[command.index("--workers") + 1] == "1"

    def test_environnement_du_serveur(self) -> None:
        """Le serveur reçoit l'URI ; l'environnement de base n'est pas modifié."""
        base = {"PATH": "x"}
        environment = ServerLauncher(BackendStoreUri(POSTGRES_URI)).environment(base)
        assert environment[BACKEND_URI_VARIABLE] == POSTGRES_URI
        assert BACKEND_URI_VARIABLE not in base


class TestBackendCli:
    """Interface en ligne de commande : codes de retour et aucune fuite du mot de passe."""

    def test_uri_absente_code_1_et_message(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Sans .env ni variable de session, la commande s'arrête avec le code 1 et nomme la variable."""
        monkeypatch.setattr(src.mlflow_backend, "ENV_FILE", tmp_path / ".env")
        monkeypatch.delenv(BACKEND_URI_VARIABLE, raising=False)
        assert BackendCli.main(["init"]) == 1
        assert BACKEND_URI_VARIABLE in capsys.readouterr().err

    def test_echec_du_schema_sans_mot_de_passe_affiche(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Une erreur de connexion qui cite l'URI est masquée avant affichage ; échec signalé."""

        def failing_initialize(self: SchemaInitializer) -> None:
            """Simule une erreur du pilote qui recopie l'URI complète."""
            raise RuntimeError(f"connexion impossible : {POSTGRES_URI}")

        monkeypatch.setattr(SchemaInitializer, "initialize", failing_initialize)
        assert BackendCli.initialize_schema(BackendStoreUri(POSTGRES_URI)) is False
        output = capsys.readouterr()
        assert SECRET not in output.out + output.err
        assert "RuntimeError" in output.err
