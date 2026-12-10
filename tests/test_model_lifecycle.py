"""Test d'intégration du cycle de vie du modèle de scoring dans MLflow.

Chemin réel du serving, sur un magasin SQLite temporaire (le registre du projet n'est
jamais touché) : modèle pyfunc journalisé avec sa signature, enregistré, alias candidate,
rechargé par son alias, prédictions identiques au pipeline, probabilités valides, seuil
appliqué ; puis promotion contrôlée par la garde vers champion. Les valeurs manquantes sont
aussi éprouvées de bout en bout : requête JSON au format du serving, décodée par le serveur
de scoring de MLflow (application FastAPI appelée en processus, sans port réseau).
"""

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.pyfunc import scoring_server
from sklearn.pipeline import Pipeline

from src.modeling.predict import CreditScoringModel, SyntheticRequest
from src.modeling.registry import (
    CANDIDATE_ALIAS,
    CHAMPION_ALIAS,
    GUARD_PARAMETER_TAGS,
    ModelRegistryManager,
)

pytestmark = pytest.mark.integration

MODEL_NAME = "scoring-de-test"
THRESHOLD = 0.35


@pytest.fixture
def tracking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[MlflowClient]:
    """Magasin MLflow isolé (SQLite et artefacts dans un dossier temporaire)."""
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    experiment_id = mlflow.create_experiment("cycle", artifact_location=(tmp_path / "mlruns").as_uri())
    mlflow.set_experiment(experiment_id=experiment_id)
    yield MlflowClient(tracking_uri=uri, registry_uri=uri)
    mlflow.set_tracking_uri(None)


def _log_scoring_model(
    pipeline: Pipeline, X: pd.DataFrame
) -> tuple[str, str, pd.DataFrame, CreditScoringModel]:
    """Journalise le modèle de scoring comme le notebook 03.

    Signature et exemple construits sur la demande synthétique (aucune demande réelle) : toutes
    les variables sont alors requises, les valeurs manquantes restent acceptées.
    Renvoie l'identifiant du run, l'URI du modèle, les sorties attendues et le modèle journalisé.
    """
    model = CreditScoringModel(pipeline, THRESHOLD, X.dtypes)
    expected = model.predict(None, X)
    example = SyntheticRequest.from_training(X).frame
    with mlflow.start_run() as run:
        mlflow.log_params({"threshold": THRESHOLD, "cost_fn": 10.0, "cost_fp": 1.0})
        mlflow.log_metric("oof_cost_mean", 0.48)
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=model,
            signature=infer_signature(example, model.predict(None, example)),
            input_example=example,
        )
    return run.info.run_id, info.model_uri, expected, model


def _rows_with_missing_values(X: pd.DataFrame) -> pd.DataFrame:
    """Quelques demandes avec une variable qualitative et une variable numérique manquantes."""
    rows = X.iloc[:4].copy()
    rows.loc[rows.index[0], "NAME_CONTRACT_TYPE"] = np.nan
    rows.loc[rows.index[1], "DAYS_EMPLOYED"] = np.nan
    rows.loc[rows.index[2], ["NAME_CONTRACT_TYPE", "DAYS_EMPLOYED"]] = np.nan
    return rows


def _serving_payload(rows: pd.DataFrame) -> bytes:
    """Corps JSON d'une requête /invocations au format dataframe_split.

    double_precision=15 évite l'arrondi par défaut (10 décimales) de to_json : les entrées
    reçues par le serveur sont alors exactement celles du pipeline de référence.
    """
    split = json.loads(rows.to_json(orient="split", double_precision=15))
    return json.dumps({"dataframe_split": split}).encode("utf-8")


async def _post_invocations(app: Any, body: bytes) -> tuple[int, bytes]:
    """Appelle /invocations de l'application ASGI du serveur de scoring, sans réseau.

    app est l'application renvoyée par scoring_server.init (protocole ASGI : scope, receive, send).
    """
    messages: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        """Transmet le corps de la requête en un seul message."""
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        """Conserve les messages de réponse émis par l'application."""
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/invocations",
        "raw_path": b"/invocations",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json")],
        "client": ("test", 0),
        "server": ("test", 80),
    }
    await app(scope, receive, send)
    status = int(messages[0]["status"])
    content = b"".join(message.get("body", b"") for message in messages[1:])
    return status, content


def test_modele_journalise_recharge_a_l_identique(
    tracking: MlflowClient, lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Paramètres et métriques tracés ; modèle rechargé : mêmes probabilités et décisions."""
    X, _ = credit_data
    run_id, model_uri, expected, _ = _log_scoring_model(lgbm_pipeline, X)
    run = tracking.get_run(run_id)
    assert run.data.params["threshold"] == str(THRESHOLD)
    assert run.data.metrics["oof_cost_mean"] == 0.48

    reloaded = mlflow.pyfunc.load_model(model_uri)
    assert reloaded.metadata.signature is not None
    output = reloaded.predict(X)
    pd.testing.assert_frame_equal(output, expected)
    assert output["probability"].between(0, 1).all()
    assert set(output["prediction"].unique()) <= {0, 1}
    np.testing.assert_array_equal(output["prediction"], (output["probability"] >= THRESHOLD).astype(int))
    assert (output["threshold"] == THRESHOLD).all()


def test_registre_alias_puis_promotion_controlee(
    tracking: MlflowClient, lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Enregistrement idempotent, chargement par alias candidate, promotion par la garde."""
    X, _ = credit_data
    run_id, model_uri, expected, scoring_model = _log_scoring_model(lgbm_pipeline, X)
    manager = ModelRegistryManager(tracking, MODEL_NAME)
    tags = {
        # Seuil documenté construit à partir du modèle, pas d'une constante du test
        "threshold": str(scoring_model.threshold),
        "holdout_roc_auc": "0.78",
        "holdout_cost_mean": "0.48",
        "oof_cost_mean": "0.485",
        "baseline_cost_mean": "0.807",
        "data_version": "synthetique",
        "cost_fn": "10.0",
        "cost_fp": "1.0",
        "code_non_commite": "false",
        "notebook_commite": "true",
        # Ordres de grandeur du projet : tolérance de l'écart OOF / évaluation ≈ 0,021
        "oof_cost_sd": "1.57",
        "n_train": "246008",
        "n_evaluation": "61503",
    }
    version, created = manager.register_run_model(run_id, model_uri, tags)
    again, created_again = manager.register_run_model(run_id, model_uri, tags)
    assert created and not created_again and again.version == version.version

    manager.mark_candidate(version.version)
    served = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{CANDIDATE_ALIAS}")
    output = served.predict(X)
    pd.testing.assert_frame_equal(output, expected)
    # Seuil documenté sur la version du registre = seuil réellement appliqué par le modèle servi
    documented = tracking.get_model_version(MODEL_NAME, version.version).tags["threshold"]
    assert float(documented) == output["threshold"].iloc[0]
    # Exemple de requête relu dans le registre, comme le notebook 04 : la demande synthétique
    example = served.metadata.load_input_example(f"models:/{MODEL_NAME}/{version.version}")
    expected_example = SyntheticRequest.from_training(X).frame
    # Relu depuis JSON : mêmes valeurs, types texte éventuellement différents
    pd.testing.assert_frame_equal(example, expected_example, check_dtype=False)

    manager.mark_serving_checked(version.version)
    assert manager.promote(version.version) is None  # premier champion
    aliases = tracking.get_registered_model(MODEL_NAME).aliases
    assert str(aliases[CHAMPION_ALIAS]) == str(version.version) and CANDIDATE_ALIAS not in aliases
    # Paramètres effectifs de la garde écrits sur la version promue
    promoted = tracking.get_model_version(MODEL_NAME, version.version).tags
    assert set(GUARD_PARAMETER_TAGS) <= promoted.keys()


def test_requete_incomplete_refusee(
    tracking: MlflowClient, lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Le modèle servi refuse une requête à laquelle il manque une variable."""
    X, _ = credit_data
    _, model_uri, _, _ = _log_scoring_model(lgbm_pipeline, X)
    model = mlflow.pyfunc.load_model(model_uri).unwrap_python_model()
    with pytest.raises(ValueError, match="manquantes"):
        model.predict(None, X.drop(columns="AMT_CREDIT"))


def test_requete_incomplete_refusee_par_la_signature(
    tracking: MlflowClient, lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Signature issue de la demande synthétique : variable absente refusée, et nommée."""
    X, _ = credit_data
    _, model_uri, _, _ = _log_scoring_model(lgbm_pipeline, X)
    with pytest.raises(MlflowException, match="AMT_CREDIT"):
        mlflow.pyfunc.load_model(model_uri).predict(X.drop(columns="AMT_CREDIT"))


def test_valeurs_manquantes_acceptees_par_la_signature_sans_serving(
    tracking: MlflowClient, lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """DataFrame pandas avec NaN (qualitative et numérique) : la signature ne le refuse pas."""
    X, _ = credit_data
    _, model_uri, _, _ = _log_scoring_model(lgbm_pipeline, X)
    rows = _rows_with_missing_values(X)
    output = mlflow.pyfunc.load_model(model_uri).predict(rows)
    np.testing.assert_array_equal(output["probability"].to_numpy(), lgbm_pipeline.predict_proba(rows)[:, 1])


def test_valeurs_manquantes_par_le_decodage_du_serving(
    tracking: MlflowClient, lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """JSON du serving (null) décodé par MLflow avec la signature : mêmes scores qu'avec NaN."""
    X, _ = credit_data
    _, model_uri, _, _ = _log_scoring_model(lgbm_pipeline, X)
    rows = _rows_with_missing_values(X)
    payload = _serving_payload(rows)
    assert b"null" in payload  # NaN et valeur qualitative absente sérialisés en null
    reloaded = mlflow.pyfunc.load_model(model_uri)

    # Décodage du serveur de scoring : JSON -> DataFrame typé selon la signature du modèle
    parsed = scoring_server._parse_json_data(payload, reloaded.metadata, reloaded.metadata.get_input_schema())
    assert parsed.data["NAME_CONTRACT_TYPE"].isna().sum() == 2
    assert parsed.data["DAYS_EMPLOYED"].isna().sum() == 2
    output = reloaded.predict(parsed.data)  # signature appliquée par PyFuncModel.predict

    probability = lgbm_pipeline.predict_proba(rows)[:, 1]
    np.testing.assert_array_equal(output["probability"].to_numpy(), probability)
    np.testing.assert_array_equal(output["prediction"].to_numpy(), (probability >= THRESHOLD).astype(int))


def test_serveur_de_scoring_en_processus_avec_valeurs_manquantes(
    tracking: MlflowClient,
    lgbm_pipeline: Pipeline,
    credit_data: tuple[pd.DataFrame, pd.Series],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Application /invocations de MLflow appelée sans port : réponse 200 et scores attendus."""
    X, _ = credit_data
    _, model_uri, _, _ = _log_scoring_model(lgbm_pipeline, X)
    rows = _rows_with_missing_values(X)
    # init() positionne cette variable d'environnement : monkeypatch la restaure après le test
    monkeypatch.setenv("_MLFLOW_IS_IN_SERVING_ENVIRONMENT", "false")
    app = scoring_server.init(mlflow.pyfunc.load_model(model_uri))

    status, content = asyncio.run(_post_invocations(app, _serving_payload(rows)))

    assert status == 200, content
    predictions = pd.DataFrame(json.loads(content)["predictions"])
    assert list(predictions.columns) == ["probability", "prediction", "threshold"]
    probability = lgbm_pipeline.predict_proba(rows)[:, 1]
    np.testing.assert_allclose(predictions["probability"].to_numpy(), probability, rtol=1e-12)
    np.testing.assert_array_equal(
        predictions["prediction"].to_numpy(), (probability >= THRESHOLD).astype(int)
    )
    assert (predictions["threshold"] == THRESHOLD).all()
