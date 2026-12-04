"""Test d'intégration du cycle de vie du modèle de scoring dans MLflow.

Chemin réel du serving, sur un magasin SQLite temporaire (le registre du projet n'est
jamais touché) : modèle pyfunc journalisé avec sa signature, enregistré, alias candidate,
rechargé par son alias, prédictions identiques au pipeline, probabilités valides, seuil
appliqué ; puis promotion contrôlée par la garde vers champion.
"""

from collections.abc import Iterator
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.pipeline import Pipeline

from src.modeling.predict import CreditScoringModel
from src.modeling.registry import CANDIDATE_ALIAS, CHAMPION_ALIAS, ModelRegistryManager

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


def _log_scoring_model(pipeline: Pipeline, X: pd.DataFrame) -> tuple[str, str, pd.DataFrame]:
    """Journalise le modèle de scoring comme le notebook 03 ; renvoie run, URI et sorties attendues."""
    model = CreditScoringModel(pipeline, THRESHOLD, X.dtypes)
    expected = model.predict(None, X)
    example = X.head(5)
    with mlflow.start_run() as run:
        mlflow.log_params({"threshold": THRESHOLD, "cost_fn": 10.0, "cost_fp": 1.0})
        mlflow.log_metric("oof_cost_mean", 0.48)
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=model,
            signature=infer_signature(example, model.predict(None, example)),
            input_example=example,
        )
    return run.info.run_id, info.model_uri, expected


def test_modele_journalise_recharge_a_l_identique(
    tracking: MlflowClient, lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Paramètres et métriques tracés ; modèle rechargé : mêmes probabilités et décisions."""
    X, _ = credit_data
    run_id, model_uri, expected = _log_scoring_model(lgbm_pipeline, X)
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
    run_id, model_uri, expected = _log_scoring_model(lgbm_pipeline, X)
    manager = ModelRegistryManager(tracking, MODEL_NAME)
    tags = {
        "threshold": str(THRESHOLD),
        "holdout_roc_auc": "0.78",
        "holdout_cost_mean": "0.48",
        "oof_cost_mean": "0.485",
        "baseline_cost_mean": "0.807",
        "data_version": "synthetique",
        "cost_fn": "10.0",
        "cost_fp": "1.0",
        "code_non_commite": "false",
    }
    version, created = manager.register_run_model(run_id, model_uri, tags)
    again, created_again = manager.register_run_model(run_id, model_uri, tags)
    assert created and not created_again and again.version == version.version

    manager.mark_candidate(version.version)
    served = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{CANDIDATE_ALIAS}")
    pd.testing.assert_frame_equal(served.predict(X), expected)

    manager.mark_serving_checked(version.version)
    assert manager.promote(version.version) is None  # premier champion
    aliases = tracking.get_registered_model(MODEL_NAME).aliases
    assert str(aliases[CHAMPION_ALIAS]) == str(version.version) and CANDIDATE_ALIAS not in aliases


def test_requete_incomplete_refusee(
    tracking: MlflowClient, lgbm_pipeline: Pipeline, credit_data: tuple[pd.DataFrame, pd.Series]
) -> None:
    """Le modèle servi refuse une requête à laquelle il manque une variable."""
    X, _ = credit_data
    _, model_uri, _ = _log_scoring_model(lgbm_pipeline, X)
    model = mlflow.pyfunc.load_model(model_uri).unwrap_python_model()
    with pytest.raises(ValueError, match="manquantes"):
        model.predict(None, X.drop(columns="AMT_CREDIT"))
