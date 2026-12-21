"""Serveur de scoring MLflow (« mlflow models serve ») démarré et arrêté depuis Python.

Le notebook 04 s'en sert pour tester le serving du modèle enregistré : démarrage, attente de
la route /ping, puis arrêt du serveur et de ses processus enfants, même en cas d'erreur.
Un port déjà occupé est refusé avant le lancement : le serveur d'une exécution interrompue
répondrait sinon à /ping à la place du modèle demandé. Un serveur démarré est aussi arrêté à
la sortie de l'interpréteur (arrêt du noyau Jupyter), même si aucune cellule ne l'a fait.

Environnement : ``--env-manager local`` réutilise l'environnement Python actif au lieu d'en
recréer un. MLflow lance alors la commande ``uvicorn`` par son nom : le dossier des exécutables
de cet environnement (``Scripts`` sous Windows, ``bin`` ailleurs) doit être dans le PATH. ``uv
run`` l'y place, mais pas un noyau Jupyter démarré par un éditeur sans activer l'environnement :
le serveur échouait alors avec « [WinError 2] Le fichier spécifié est introuvable ». Le PATH
transmis au serveur commence donc toujours par ce dossier.
"""

import atexit
import contextlib
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Self

import pandas as pd

# Délai maximal de démarrage (chargement du modèle compris), en secondes
STARTUP_TIMEOUT_SECONDS = 120
# Délai d'attente de la fin du processus après la demande d'arrêt, en secondes
STOP_TIMEOUT_SECONDS = 30
# Délai d'une requête de santé (/ping), en secondes
PING_TIMEOUT_SECONDS = 2
# Intervalle entre deux vérifications de la libération du port pendant l'arrêt, en secondes
PORT_RELEASE_POLL_SECONDS = 0.1


class ScoringServerError(RuntimeError):
    """Le serveur de scoring n'a pas démarré : le journal du serveur en donne la cause."""


@dataclass
class ScoringServer:
    """Serveur REST d'un modèle MLflow, utilisable comme gestionnaire de contexte.

    ``with ScoringServer(...) as server:`` démarre le serveur et garantit son arrêt.
    """

    model_uri: str  # par exemple models:/home-credit-scoring@candidate
    tracking_uri: str  # serveur de suivi qui résout l'URI du modèle
    log_path: Path  # journal du serveur (sorties standard et d'erreur)
    host: str = "127.0.0.1"
    port: int = 5001
    _process: subprocess.Popen[bytes] | None = field(default=None, init=False, repr=False)
    _log: IO[bytes] | None = field(default=None, init=False, repr=False)

    @property
    def url(self) -> str:
        """Adresse de base du serveur."""
        return f"http://{self.host}:{self.port}"

    def command(self) -> list[str]:
        """Ligne de commande du serveur, lancée avec l'interpréteur Python courant."""
        return [
            sys.executable, "-m", "mlflow", "models", "serve",
            "-m", self.model_uri,
            "--env-manager", "local",
            "--host", self.host, "--port", str(self.port),
        ]  # fmt: skip

    @staticmethod
    def request_body(df: pd.DataFrame) -> bytes:
        """Corps JSON d'une requête /invocations au format dataframe_split, sans perte de précision.

        DataFrame.to_json arrondit les flottants (10 chiffres significatifs par défaut, 15 au plus) :
        une valeur arrondie peut passer de l'autre côté d'un seuil de coupure d'un arbre et changer
        le score servi. Les valeurs passent donc par les scalaires Python, que json écrit sous leur
        forme la plus courte relue à l'identique ; une valeur manquante (NaN, None) devient null.
        Une valeur infinie, sans forme JSON standard, lève ValueError.
        """
        values = df.astype(object).where(df.notna(), None).to_numpy().tolist()
        payload = {"dataframe_split": {"columns": [str(column) for column in df.columns], "data": values}}
        return json.dumps(payload, allow_nan=False).encode()

    def environment(self, base: Mapping[str, str]) -> dict[str, str]:
        """Environnement du serveur : celui reçu, l'URI de suivi, et les exécutables en tête du PATH."""
        executables = str(Path(sys.executable).parent)
        path = os.pathsep.join([executables, base.get("PATH", "")])
        return {**base, "MLFLOW_TRACKING_URI": self.tracking_uri, "PATH": path}

    def is_ready(self) -> bool:
        """Vrai si la route /ping répond 200 ; faux sur toute erreur réseau ou HTTP."""
        try:
            with urllib.request.urlopen(f"{self.url}/ping", timeout=PING_TIMEOUT_SECONDS) as response:
                return bool(response.status == 200)
        except (OSError, http.client.HTTPException):
            # OSError couvre URLError, la connexion refusée et le délai de lecture dépassé
            return False

    @staticmethod
    def accepts_connections(host: str, port: int) -> bool:
        """Vrai si un processus accepte déjà les connexions sur cet hôte et ce port.

        Hôte IPv4 précis attendu (127.0.0.1 ou localhost) : une adresse joker comme 0.0.0.0 ne
        se teste pas ainsi. Un port réservé sans écoute n'est pas vu ici. Le délai de connexion
        borne l'attente si l'hôte ne répond pas. Seule sonde de port du projet : le lanceur du
        serveur MLflow (src.mlflow_backend.ServerLauncher) l'utilise aussi.
        """
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(PING_TIMEOUT_SECONDS)
            return probe.connect_ex((host, port)) == 0

    def port_in_use(self) -> bool:
        """Vrai si un processus accepte déjà les connexions sur l'hôte et le port du serveur.

        Un port réservé sans écoute n'est pas vu ici ; le serveur échoue alors au démarrage et
        l'erreur renvoie au journal.
        """
        return self.accepts_connections(self.host, self.port)

    def start(
        self, base_env: Mapping[str, str] | None = None, timeout: float = STARTUP_TIMEOUT_SECONDS
    ) -> None:
        """Démarre le serveur et attend /ping ; l'arrête et lève une erreur sinon.

        Toute erreur après le lancement, interruption comprise, arrête le serveur avant d'être
        transmise : aucun serveur orphelin ne reste sur le port.
        """
        if self._process is not None:
            raise ScoringServerError(f"Serveur déjà démarré sur {self.url}")
        if self.port_in_use():
            raise ScoringServerError(
                f"Port {self.port} déjà occupé sur {self.host} : arrêter le processus qui l'utilise "
                "(serveur d'une exécution interrompue ?) ou choisir un autre port"
            )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("wb")
        atexit.register(self.stop)  # filet de sécurité : arrêt à la sortie de l'interpréteur
        try:
            self._launch(os.environ if base_env is None else base_env)
            self._wait_until_ready(timeout)
        except BaseException:
            self.stop()
            raise

    def _launch(self, base_env: Mapping[str, str]) -> None:
        """Lance le processus du serveur dans son propre groupe, sorties vers le journal."""
        # Groupe de processus propre : l'arrêt atteint aussi les processus enfants (uvicorn).
        # Type déclaré avant le test de plateforme : mypy n'analyse que la branche de la
        # plateforme où il tourne, et typait sinon le dictionnaire en dict[str, bool] sous Linux.
        group: dict[str, Any]
        if sys.platform == "win32":
            group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        else:
            group = {"start_new_session": True}
        self._process = subprocess.Popen(
            self.command(),
            env=self.environment(base_env),
            stdout=self._log,
            stderr=subprocess.STDOUT,
            **group,
        )

    def _wait_until_ready(self, timeout: float) -> None:
        """Attend que /ping réponde ; lève ScoringServerError si le processus s'arrête ou tarde."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._process is None or self._process.poll() is not None:
                raise ScoringServerError(f"Le serveur s'est arrêté au démarrage : voir {self.log_path}")
            if self.is_ready():
                return
            time.sleep(1)
        raise ScoringServerError(f"Le serveur n'a pas démarré en {timeout:.0f} s : voir {self.log_path}")

    def stop(self) -> None:
        """Arrête le serveur et ses processus enfants, puis ferme le journal ; sans effet s'il est arrêté.

        L'arrêt n'est acquis qu'une fois le port libéré. Sous Linux, le processus principal de
        MLflow se termine avant son enfant uvicorn, qui répond encore à /ping pendant quelques
        dixièmes de seconde : attendre le seul processus principal rendait la main trop tôt, et
        un redémarrage immédiat sur le même port pouvait être refusé comme port occupé.

        Le journal est fermé même si l'arrêt dépasse le délai : l'erreur subprocess.TimeoutExpired
        est alors transmise, car le serveur tourne peut-être encore.
        """
        process, self._process = self._process, None
        atexit.unregister(self.stop)
        try:
            if process is not None and process.poll() is None:
                deadline = time.monotonic() + STOP_TIMEOUT_SECONDS
                self._terminate(process)
                process.wait(timeout=STOP_TIMEOUT_SECONDS)
                self._wait_until_port_released(process, deadline)
        finally:
            if self._log is not None:
                self._log.close()
                self._log = None

    def _wait_until_port_released(self, process: subprocess.Popen[bytes], deadline: float) -> None:
        """Attend que plus aucun processus du serveur n'accepte de connexion sur le port.

        Le port libéré est le signal retenu, plutôt que la fin du groupe de processus : un
        enfant terminé mais pas encore récupéré par le système (processus zombie) compte encore
        dans son groupe, alors qu'il n'écoute plus. Lève subprocess.TimeoutExpired au-delà de
        l'échéance commune à tout l'arrêt.
        """
        while self.port_in_use():
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(process.args, STOP_TIMEOUT_SECONDS)
            time.sleep(PORT_RELEASE_POLL_SECONDS)

    @staticmethod
    def _terminate(process: subprocess.Popen[bytes]) -> None:
        """Demande l'arrêt de l'arbre de processus du serveur."""
        if sys.platform == "win32":
            # /T : arbre de processus complet (uvicorn est un processus enfant)
            taskkill = ["taskkill", "/PID", str(process.pid), "/T", "/F"]
            subprocess.run(taskkill, capture_output=True, check=False)
        else:
            # Le processus a pu se terminer entre poll() et l'envoi du signal
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)

    def __enter__(self) -> Self:
        """Démarre le serveur à l'entrée du bloc with."""
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Arrête le serveur à la sortie du bloc with, erreur ou non."""
        self.stop()
