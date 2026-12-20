"""Tests du serveur de scoring : environnement transmis, démarrage réel, arrêt garanti.

Les tests d'arrêt utilisent un serveur factice (un processus Python qui attend) : ils
vérifient le nettoyage sans dépendre de MLflow ni du réseau.

Le test d'intégration reproduit la situation d'un noyau Jupyter non activé : le dossier des
exécutables de l'environnement est retiré du PATH reçu, et le serveur doit démarrer quand même.
Exécution depuis la racine du projet : uv run pytest tests/test_serving.py
"""

import http.client
import json
import os
import socket
import subprocess
import sys
import urllib.request
from pathlib import Path

import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.modeling import serving
from src.modeling.serving import ScoringServer, ScoringServerError

EXECUTABLES = str(Path(sys.executable).parent)


class _SleepingServer(ScoringServer):
    """Serveur factice : un processus Python qui attend une minute, sans MLflow ni réseau."""

    def command(self) -> list[str]:
        """Commande du processus factice."""
        return [sys.executable, "-c", "import time; time.sleep(60)"]


def _free_port() -> int:
    """Port local libre au moment de l'appel."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _sleeping_server(tmp_path: Path) -> _SleepingServer:
    """Serveur factice sur un port libre, journal dans le dossier temporaire."""
    return _SleepingServer(
        "models:/modele@candidate", tracking_uri="http://127.0.0.1:5000",
        log_path=tmp_path / "serving.log", port=_free_port(),
    )  # fmt: skip


def _server(tmp_path: Path, model_uri: str = "models:/modele@candidate", port: int = 5011) -> ScoringServer:
    """Serveur de test, journal dans le dossier temporaire."""
    log_path = tmp_path / "serving.log"
    return ScoringServer(model_uri, tracking_uri="http://127.0.0.1:5000", log_path=log_path, port=port)


def _without_executables(environment: dict[str, str]) -> dict[str, str]:
    """Environnement dont le PATH ne contient plus le dossier des exécutables de l'environnement."""
    entries = environment.get("PATH", "").split(os.pathsep)
    kept = [entry for entry in entries if Path(entry or ".").resolve() != Path(EXECUTABLES).resolve()]
    return {**environment, "PATH": os.pathsep.join(kept)}


def test_environnement_place_les_executables_en_tete_du_path(tmp_path: Path) -> None:
    """Le dossier de l'interpréteur passe en premier, le PATH d'origine est conservé ensuite."""
    environment = _server(tmp_path).environment({"PATH": "/opt/outil", "AUTRE": "1"})
    assert environment["PATH"].split(os.pathsep) == [EXECUTABLES, "/opt/outil"]
    assert environment["AUTRE"] == "1"
    assert environment["MLFLOW_TRACKING_URI"] == "http://127.0.0.1:5000"


def test_environnement_sans_path(tmp_path: Path) -> None:
    """Un environnement sans PATH reçoit au moins le dossier des exécutables."""
    assert _server(tmp_path).environment({})["PATH"].split(os.pathsep)[0] == EXECUTABLES


def test_commande_utilise_l_interpreteur_courant_et_l_environnement_local(tmp_path: Path) -> None:
    """Même interpréteur que l'appelant, environnement local, hôte et port demandés."""
    command = _server(tmp_path).command()
    assert command[:5] == [sys.executable, "-m", "mlflow", "models", "serve"]
    assert command[command.index("--env-manager") + 1] == "local"
    assert command[command.index("--port") + 1] == "5011"
    assert command[command.index("-m", 3) + 1] == "models:/modele@candidate"


def test_arret_sans_demarrage_sans_effet(tmp_path: Path) -> None:
    """Arrêter un serveur jamais démarré ne lève aucune erreur."""
    _server(tmp_path).stop()


def test_corps_de_requete_conserve_les_flottants_a_l_identique() -> None:
    """Chaque flottant arrive bit pour bit, là où DataFrame.to_json l'arrondirait.

    Un arrondi suffit à faire passer une valeur de l'autre côté d'un seuil de coupure d'un
    arbre : le score servi diffère alors de celui du notebook (cas observé sur 1 demande sur
    2 000 avec la précision par défaut de pandas, 10 chiffres significatifs).
    """
    df = pd.DataFrame({"ratio": [0.1 + 0.2, 1 / 3, np.nextafter(0.5, 1.0), 0.534592123456789]})
    data = json.loads(ScoringServer.request_body(df))["dataframe_split"]["data"]
    assert np.array_equal(np.array([row[0] for row in data]), df["ratio"].to_numpy())
    # Témoin : la sérialisation de pandas perd cette précision
    via_pandas = np.array(json.loads(df.to_json(orient="split", index=False))["data"]).ravel()
    assert not np.array_equal(via_pandas, df["ratio"].to_numpy())


def test_corps_de_requete_valeurs_manquantes_en_null_et_entiers_conserves() -> None:
    """Format dataframe_split sans index : NaN et None deviennent null, un entier reste entier."""
    df = pd.DataFrame({"montant": [1.5, np.nan], "enfants": [0, 2], "contrat": ["Cash loans", None]})
    body = json.loads(ScoringServer.request_body(df))
    assert body == {
        "dataframe_split": {
            "columns": ["montant", "enfants", "contrat"],
            "data": [[1.5, 0, "Cash loans"], [None, 2, None]],
        }
    }
    assert isinstance(body["dataframe_split"]["data"][1][1], int)


def test_corps_de_requete_refuse_une_valeur_infinie() -> None:
    """Une valeur infinie n'a pas de forme JSON standard : refus explicite plutôt qu'un null muet."""
    with pytest.raises(ValueError, match="JSON"):
        ScoringServer.request_body(pd.DataFrame({"ratio": [np.inf]}))


# Conseil de MLflow sur les colonnes entières sans valeur manquante : sans objet ici
@pytest.mark.filterwarnings("ignore:Hint. Inferred schema contains integer")
def test_corps_de_requete_relu_a_l_identique_par_le_serveur_mlflow() -> None:
    """Chemin réel du serveur : analyse de la requête avec le schéma d'entrée du modèle."""
    from mlflow.models import infer_signature
    from mlflow.pyfunc.scoring_server import infer_and_parse_data

    df = pd.DataFrame({"ratio": [1 / 3, np.nan, 0.1 + 0.2], "enfants": [0, 1, 2]})
    parsed = infer_and_parse_data(
        json.loads(ScoringServer.request_body(df)), schema=infer_signature(df).inputs
    )
    pd.testing.assert_frame_equal(parsed, df, check_exact=True)


@pytest.mark.integration
def test_modele_introuvable_arret_et_erreur_explicite(tmp_path: Path) -> None:
    """Un modèle introuvable arrête le serveur au démarrage : erreur qui renvoie au journal."""
    server = _server(tmp_path, model_uri=str(tmp_path / "absent"), port=_free_port())
    with pytest.raises(ScoringServerError, match=r"serving\.log"):
        server.start(timeout=60)
    assert (tmp_path / "serving.log").exists()


def test_port_occupe_refuse_avant_tout_lancement(tmp_path: Path) -> None:
    """Un port déjà pris (serveur d'une exécution interrompue) est refusé, sans rien lancer."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        server = _server(tmp_path, port=busy.getsockname()[1])
        assert server.port_in_use()
        with pytest.raises(ScoringServerError, match="déjà occupé"):
            server.start()
    assert not (tmp_path / "serving.log").exists()


@pytest.mark.parametrize(
    "error",
    [TimeoutError("lecture"), http.client.RemoteDisconnected("coupure"), ConnectionResetError()],
    ids=["delai_de_lecture", "connexion_coupee", "connexion_reinitialisee"],
)
def test_sante_fausse_sur_erreur_reseau(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """Une erreur de lecture de /ping signifie « pas prêt » au lieu d'interrompre l'attente."""

    def failing_urlopen(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(urllib.request, "urlopen", failing_urlopen)
    assert not _server(tmp_path).is_ready()


def test_interruption_au_demarrage_arrete_le_processus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Une interruption pendant l'attente de /ping arrête le processus lancé : aucun orphelin."""
    launched: list[subprocess.Popen[bytes] | None] = []

    def interrupted_wait(self: ScoringServer, timeout: float) -> None:
        launched.append(self._process)
        raise KeyboardInterrupt

    monkeypatch.setattr(_SleepingServer, "_wait_until_ready", interrupted_wait)
    server = _sleeping_server(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        server.start()
    process = launched[0]
    assert process is not None and process.poll() is not None
    server.stop()  # déjà arrêté : sans effet


def test_arret_ferme_le_journal_meme_si_le_processus_resiste(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Un processus qui ne s'arrête pas dans le délai : erreur transmise, journal fermé."""
    monkeypatch.setattr(_SleepingServer, "_wait_until_ready", lambda self, timeout: None)
    server = _sleeping_server(tmp_path)
    server.start()
    process = server._process
    assert process is not None
    monkeypatch.setattr(serving, "STOP_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(_SleepingServer, "_terminate", staticmethod(lambda process: None))
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            server.stop()
        assert server._log is None
    finally:
        process.kill()
        process.wait()


def test_arret_attend_que_le_port_soit_libere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Processus principal arrêté mais port encore écouté (enfant uvicorn) : arrêt non acquis.

    Le port est tenu par le test, comme par un enfant qui survit au processus principal :
    l'arrêt attend sa libération, puis lève TimeoutExpired à l'échéance, journal fermé.
    """
    monkeypatch.setattr(_SleepingServer, "_wait_until_ready", lambda self, timeout: None)
    server = _sleeping_server(tmp_path)
    server.start()
    process = server._process
    assert process is not None
    monkeypatch.setattr(serving, "STOP_TIMEOUT_SECONDS", 0.5)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as child:
        child.bind((server.host, server.port))
        child.listen()
        with pytest.raises(subprocess.TimeoutExpired):
            server.stop()
    assert process.poll() is not None
    assert server._log is None


@pytest.mark.integration
def test_serveur_demarre_sans_l_environnement_dans_le_path(tmp_path: Path) -> None:
    """Noyau non activé simulé : le serveur démarre, répond, puis s'arrête avec ses enfants."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(50, 2)), columns=["a", "b"])
    y = (X["a"] > 0).astype(int)
    model_path = tmp_path / "modele"
    mlflow.sklearn.save_model(LogisticRegression().fit(X, y), model_path)

    server = _server(tmp_path, model_uri=str(model_path), port=_free_port())
    server.start(base_env=_without_executables(dict(os.environ)))
    try:
        payload = {"dataframe_split": json.loads(X.head(3).to_json(orient="split", index=False))}
        request = urllib.request.Request(
            f"{server.url}/invocations",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            assert len(json.loads(response.read())["predictions"]) == 3
    finally:
        server.stop()
    assert not server.is_ready()
