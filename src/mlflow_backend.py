"""Backend du serveur MLflow : lecture sûre de l'URI PostgreSQL, schéma et démarrage du serveur.

Seul le serveur MLflow se connecte à la base. Appelé par scripts/start_mlflow_server.ps1 :

    python -m src.mlflow_backend init     # crée ou vérifie le schéma
    python -m src.mlflow_backend serve    # idem, puis démarre le serveur

L'URI, qui contient le mot de passe, est lue dans le fichier .env (ou dans la variable de
session MLFLOW_BACKEND_STORE_URI) et transmise au seul processus du serveur, par son
environnement : jamais en argument de ligne de commande, jamais affichée en clair.
"""

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, urlsplit

from dotenv import dotenv_values
from mlflow.store.tracking import DEFAULT_ARTIFACTS_URI
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError

from src.config import (
    BACKEND_URI_VARIABLE,
    DEFAULT_MLFLOW_TRACKING_URI,
    ENV_FILE,
    MLFLOW_ARTIFACTS_DIR,
    PROJ_ROOT,
)
from src.modeling.serving import ScoringServer

MASK = "***"
UNREADABLE_URI = "<URI illisible : format attendu postgresql://utilisateur:***@hôte:port/base>"
# Filets de sécurité du masquage : identifiants avant « @ » et mot de passe passé en paramètre.
CREDENTIALS_PATTERN = re.compile(r"://\S*@")
PASSWORD_PARAMETER_PATTERN = re.compile(r"(password=)[^&\s]*", re.IGNORECASE)
# Un seul processus de travail uvicorn au lieu des 4 que MLflow lance par défaut. Sous Windows, ces
# processus se partagent la socket d'écoute, et une création de run est restée sans réponse ni trace
# dans le journal du serveur (cause non établie). Le serveur n'a qu'un client, le notebook ; les
# requêtes de l'application Flask s'exécutent dans des threads et restent donc concurrentes.
SERVER_WORKERS = 1

__all__ = [
    "BACKEND_URI_VARIABLE",
    "BackendCli",
    "BackendStoreUri",
    "MissingBackendUriError",
    "SchemaInitializer",
    "SchemaReport",
    "ServerLauncher",
]


class MissingBackendUriError(RuntimeError):
    """L'URI du backend MLflow n'est pas définie : le serveur ne doit pas démarrer sur un défaut."""


@dataclass(frozen=True)
class BackendStoreUri:
    """URI SQLAlchemy du backend MLflow, qui ne s'affiche jamais en clair.

    ``repr`` et ``str`` renvoient la forme masquée : un ``print`` ou un message d'erreur
    construit sur l'objet ne peut pas divulguer le mot de passe.
    """

    value: str = field(repr=False)

    @classmethod
    def from_environ(cls, environ: Mapping[str, str]) -> "BackendStoreUri":
        """Lit l'URI dans l'environnement ; refuse une variable absente ou vide."""
        value = environ.get(BACKEND_URI_VARIABLE, "").strip()
        if not value:
            raise MissingBackendUriError(
                f"{BACKEND_URI_VARIABLE} n'est pas définie : renseigner la ligne correspondante "
                "dans le fichier .env à la racine du projet (modèle : .env.example)."
            )
        return cls(value)

    @classmethod
    def from_env_file(cls, env_file: Path, environ: Mapping[str, str]) -> "BackendStoreUri":
        """Lit l'URI dans la session si elle y est définie, sinon dans le fichier .env.

        Le fichier est lu par python-dotenv, le même lecteur que src/config.py : un seul
        format de .env pour tout le projet.
        """
        session_value = environ.get(BACKEND_URI_VARIABLE, "").strip()
        file_values = dotenv_values(env_file) if env_file.exists() else {}
        file_value = (file_values.get(BACKEND_URI_VARIABLE) or "").strip()
        return cls.from_environ({BACKEND_URI_VARIABLE: session_value or file_value})

    @property
    def masked(self) -> str:
        """Forme affichable : schéma, utilisateur, hôte, port et base, mot de passe masqué."""
        url = self._parsed()
        return UNREADABLE_URI if url is None else url.render_as_string(hide_password=True)

    def redact(self, message: str) -> str:
        """Retire l'URI, le mot de passe (en clair ou encodé) et tout identifiant d'un texte."""
        redacted = message.replace(self.value, self.masked)
        url = self._parsed()
        if url is not None and url.password:
            for form in {url.password, quote(url.password, safe="")}:
                redacted = redacted.replace(form, MASK)
        redacted = CREDENTIALS_PATTERN.sub(f"://{MASK}@", redacted)
        return PASSWORD_PARAMETER_PATTERN.sub(rf"\g<1>{MASK}", redacted)

    def _parsed(self) -> URL | None:
        """URI analysée, ou None si elle est illisible ou ambiguë.

        Ambiguë : un « @ » non encodé dans le mot de passe se retrouve dans l'hôte, et un
        mot de passe passé en paramètre échappe au masquage de SQLAlchemy. Dans ces cas,
        aucune partie de l'URI n'est affichée.
        """
        try:
            url = make_url(self.value)
        except ArgumentError:
            return None
        if "@" in (url.host or "") or any("password" in key.lower() for key in url.query):
            return None
        return url

    def __str__(self) -> str:
        """Forme masquée, pour l'affichage."""
        return self.masked

    def __repr__(self) -> str:
        """Forme masquée, pour le débogage."""
        return f"BackendStoreUri({self.masked!r})"


@dataclass(frozen=True)
class SchemaReport:
    """État du schéma MLflow avant et après l'initialisation."""

    tables_before: int
    tables_after: int
    revision: str

    @property
    def created(self) -> bool:
        """Vrai si le schéma vient d'être créé sur une base vide."""
        return self.tables_before == 0 and self.tables_after > 0


class SchemaInitializer:
    """Crée le schéma MLflow sur une base vide et vérifie sa révision sur une base existante.

    La création est déléguée au constructeur de ``SqlAlchemyStore``, qui crée les tables si
    la base est vide puis vérifie la révision Alembic. Cette classe n'est pas une API publique
    documentée de MLflow : son usage est isolé ici et couvert par les tests, à relancer à
    chaque montée de version. Un schéma d'une version antérieure n'est jamais migré
    automatiquement : MLflow lève une erreur qui demande une sauvegarde puis une migration.
    """

    def __init__(self, uri: BackendStoreUri) -> None:
        """Mémorise l'URI du backend ; aucune connexion n'est ouverte ici."""
        self._uri = uri

    def initialize(self) -> SchemaReport:
        """Initialise le schéma si nécessaire et renvoie l'état observé."""
        tables_before = self._table_count()
        # La racine d'artefacts est celle du serveur avec --serve-artifacts : l'expérience 0,
        # créée en même temps que le schéma, rangera ainsi ses artefacts via le serveur.
        store = SqlAlchemyStore(self._uri.value, DEFAULT_ARTIFACTS_URI)
        store.engine.dispose()
        return SchemaReport(tables_before, self._table_count(), self._revision())

    def _table_count(self) -> int:
        """Nombre de tables présentes dans la base."""
        engine = create_engine(self._uri.value)
        try:
            return len(inspect(engine).get_table_names())
        finally:
            engine.dispose()

    def _revision(self) -> str:
        """Révision Alembic du schéma MLflow, lue dans la table de suivi des migrations."""
        engine = create_engine(self._uri.value)
        try:
            with engine.connect() as connection:
                return str(connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one())
        finally:
            engine.dispose()


@dataclass(frozen=True)
class ServerLauncher:
    """Commande et environnement du serveur MLflow, construits sans exposer le secret.

    L'hôte et le port viennent de ``DEFAULT_MLFLOW_TRACKING_URI`` : l'adresse où écoute le
    serveur et celle qu'utilisent les notebooks sont une seule et même donnée.
    """

    uri: BackendStoreUri
    tracking_uri: str = DEFAULT_MLFLOW_TRACKING_URI

    @property
    def host(self) -> str:
        """Hôte d'écoute du serveur."""
        return urlsplit(self.tracking_uri).hostname or "127.0.0.1"

    @property
    def port(self) -> int:
        """Port d'écoute du serveur."""
        return urlsplit(self.tracking_uri).port or 5000

    def command(self) -> list[str]:
        """Ligne de commande du serveur : elle ne contient jamais l'URI de la base."""
        destination = f"./{MLFLOW_ARTIFACTS_DIR.relative_to(PROJ_ROOT).as_posix()}"
        return [
            sys.executable, "-m", "mlflow", "server",
            "--host", self.host, "--port", str(self.port),
            "--workers", str(SERVER_WORKERS),
            "--serve-artifacts", "--artifacts-destination", destination,
        ]  # fmt: skip

    def environment(self, base: Mapping[str, str]) -> dict[str, str]:
        """Environnement du seul processus serveur : la session, plus l'URI de la base."""
        return {**base, BACKEND_URI_VARIABLE: self.uri.value}

    def port_in_use(self) -> bool:
        """Vrai si un processus écoute déjà sur l'adresse du serveur.

        Même sonde, avec délai de connexion, que le serveur de scoring.
        """
        return ScoringServer.accepts_connections(self.host, self.port)

    def run(self) -> int:
        """Démarre le serveur au premier plan ; Ctrl+C l'arrête proprement."""
        try:
            # Code de sortie du serveur renvoyé tel quel (check=False) : main() le transmet au shell
            return subprocess.run(
                self.command(), env=self.environment(os.environ), cwd=PROJ_ROOT, check=False
            ).returncode
        except KeyboardInterrupt:
            return 0


class BackendCli:
    """Interface en ligne de commande du backend (python -m src.mlflow_backend init | serve)."""

    @staticmethod
    def initialize_schema(uri: BackendStoreUri) -> bool:
        """Initialise le schéma et affiche un bilan masqué ; renvoie False en cas d'échec."""
        print(f"Backend MLflow : {uri.masked}")
        try:
            report = SchemaInitializer(uri).initialize()
        except Exception as error:
            # Jamais de traceback : les arguments des appels peuvent contenir l'URI.
            print(f"ERREUR ({type(error).__name__}) : {uri.redact(str(error))}", file=sys.stderr)
            return False
        state = "créé" if report.created else "déjà présent"
        print(
            f"Schéma {state} : {report.tables_before} -> {report.tables_after} tables, "
            f"révision {report.revision}"
        )
        return True

    @staticmethod
    def main(argv: list[str] | None = None) -> int:
        """Point d'entrée : « init » crée ou vérifie le schéma, « serve » démarre ensuite le serveur."""
        parser = argparse.ArgumentParser(prog="python -m src.mlflow_backend", description=__doc__)
        parser.add_argument("action", choices=["init", "serve"], nargs="?", default="init")
        action = parser.parse_args(argv).action
        try:
            uri = BackendStoreUri.from_env_file(ENV_FILE, os.environ)
        except MissingBackendUriError as error:
            print(f"ERREUR : {error}", file=sys.stderr)
            return 1
        if not BackendCli.initialize_schema(uri):
            return 1
        if action == "init":
            return 0
        launcher = ServerLauncher(uri)
        if launcher.port_in_use():
            print(
                f"ERREUR : le port {launcher.port} est déjà occupé (serveur déjà démarré ?).", file=sys.stderr
            )
            return 1
        print(f"Serveur MLflow : {launcher.tracking_uri}  (artefacts : mlartifacts/ ; Ctrl+C pour arrêter)")
        return launcher.run()


if __name__ == "__main__":
    sys.exit(BackendCli.main())
