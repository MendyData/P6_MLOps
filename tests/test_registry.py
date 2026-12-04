"""Tests du Model Registry : enregistrement idempotent et garde de promotion.

Les tests utilisent un magasin MLflow SQLite temporaire : la base du projet n'est jamais touchée.
Exécution depuis la racine du projet : uv run pytest tests/test_registry.py
"""

from pathlib import Path

import mlflow
import mlflow.pyfunc
import pytest
from mlflow import MlflowClient

from src.modeling.registry import (
    CANDIDATE_ALIAS,
    CHAMPION_ALIAS,
    ModelRegistryManager,
    PromotionGuard,
    PromotionRefusedError,
    VersionMetrics,
)

MODEL_NAME = "modele-de-test"


class ConstantModel(mlflow.pyfunc.PythonModel):
    """Modèle minimal : suffit pour créer une version dans le registre."""

    def predict(self, context, model_input, params=None):
        """Renvoie une probabilité constante."""
        return [0.5] * len(model_input)


def metrics(
    version: str = "2",
    auc: float = 0.78,
    cost: float = 0.48,
    oof_cost: float = 0.485,
    baseline: float = 0.807,
    data_version: str = "abc",
    serving_checked: bool = True,
    code_modified: str | None = "false",
) -> VersionMetrics:
    """Construit des métriques de version plausibles pour les tests de la garde."""
    return VersionMetrics(
        version=version,
        holdout_roc_auc=auc,
        holdout_cost_mean=cost,
        oof_cost_mean=oof_cost,
        baseline_cost_mean=baseline,
        data_version=data_version,
        serving_checked=serving_checked,
        code_modified=code_modified,
    )


# Tags d'une version valide, tels que les pose le notebook 04
VALID_TAGS = {
    "holdout_roc_auc": "0.79",
    "holdout_cost_mean": "0.48",
    "oof_cost_mean": "0.485",
    "baseline_cost_mean": "0.807",
    "data_version": "abc",
}


# --- Garde de promotion (sans MLflow) ---------------------------------------


def test_guard_accepts_first_champion_with_plausible_auc():
    assert PromotionGuard().refusals(metrics(), champion=None) == []


def test_guard_refuses_suspicious_auc():
    refusals = PromotionGuard().refusals(metrics(auc=0.83), champion=None)
    assert len(refusals) == 1 and "0.82" in refusals[0]


def test_guard_refuses_oof_cost_regression_against_champion():
    # La comparaison entre versions porte sur le coût OOF, pas sur le jeu d'évaluation
    champion = metrics(version="1", oof_cost=0.47)
    refusals = PromotionGuard().refusals(metrics(oof_cost=0.48), champion=champion)
    assert len(refusals) == 1 and "OOF" in refusals[0]


def test_guard_ignores_holdout_cost_when_comparing_versions():
    # Un coût holdout plus élevé que celui du champion ne bloque pas : le holdout ne sélectionne pas
    champion = metrics(version="1", cost=0.46, oof_cost=0.49)
    assert PromotionGuard().refusals(metrics(cost=0.48, oof_cost=0.485), champion=champion) == []


def test_guard_accepts_equal_or_lower_oof_cost_than_champion():
    champion = metrics(version="1", oof_cost=0.485)
    assert PromotionGuard().refusals(metrics(oof_cost=0.485), champion=champion) == []
    assert PromotionGuard().refusals(metrics(oof_cost=0.47, cost=0.47), champion=champion) == []


def test_guard_refuses_unchecked_serving():
    refusals = PromotionGuard().refusals(metrics(serving_checked=False), champion=None)
    assert len(refusals) == 1 and "serving" in refusals[0]


def test_guard_refuses_model_no_better_than_trivial_policy():
    refusals = PromotionGuard().refusals(metrics(cost=0.81, oof_cost=0.81, baseline=0.807), champion=None)
    assert len(refusals) == 1 and "triviale" in refusals[0]


@pytest.mark.parametrize("state", ["true", "inconnu"])
def test_guard_refuses_model_from_uncommitted_code(state):
    refusals = PromotionGuard().refusals(metrics(code_modified=state), champion=None)
    assert len(refusals) == 1 and "non commité" in refusals[0]


def test_guard_accepts_version_registered_before_provenance_tag():
    # Version antérieure à ce tag : la provenance reste sur le run, la garde ne bloque pas
    assert PromotionGuard().refusals(metrics(code_modified=None), champion=None) == []


def test_guard_refuses_large_oof_holdout_gap():
    refusals = PromotionGuard().refusals(metrics(cost=0.40, oof_cost=0.48), champion=None)
    assert len(refusals) == 1 and "écart" in refusals[0]


def test_guard_refuses_comparison_on_different_data():
    champion = metrics(version="1", data_version="autre")
    refusals = PromotionGuard().refusals(metrics(), champion=champion)
    assert len(refusals) == 1 and "données" in refusals[0]


def test_guard_accepts_same_version_already_champion():
    # Réexécuter le notebook ne doit pas bloquer la version déjà promue
    champion = metrics(version="2", data_version="autre", cost=0.10)
    assert PromotionGuard().refusals(metrics(version="2"), champion=champion) == []


# --- Registre (magasin SQLite temporaire) -----------------------------------


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Magasin MLflow isolé, un run avec un modèle journalisé et le gestionnaire du registre."""
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    experiment_id = mlflow.create_experiment("test", artifact_location=(tmp_path / "mlruns").as_uri())
    with mlflow.start_run(experiment_id=experiment_id) as run:
        model_info = mlflow.pyfunc.log_model(name="model", python_model=ConstantModel())
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    yield ModelRegistryManager(client, MODEL_NAME), run.info.run_id, model_info.model_uri, client
    mlflow.set_tracking_uri(None)


def test_register_creates_one_version_with_tags(registry):
    manager, run_id, model_uri, client = registry
    version, created = manager.register_run_model(run_id, model_uri, tags={"threshold": "0.4"})
    assert created
    assert version.run_id == run_id
    assert client.get_model_version(MODEL_NAME, version.version).tags["threshold"] == "0.4"


def test_register_is_idempotent_for_same_run(registry):
    manager, run_id, model_uri, client = registry
    first, _ = manager.register_run_model(run_id, model_uri, tags={})
    second, created = manager.register_run_model(run_id, model_uri, tags={})
    assert not created
    assert second.version == first.version
    assert len(client.search_model_versions(f"name = '{MODEL_NAME}'")) == 1


def test_champion_metrics_is_none_without_champion(registry):
    manager, run_id, model_uri, _ = registry
    manager.register_run_model(run_id, model_uri, tags={})
    assert manager.champion_metrics() is None


def test_promote_moves_candidate_to_champion(registry):
    manager, run_id, model_uri, client = registry
    version, _ = manager.register_run_model(run_id, model_uri, tags=VALID_TAGS)
    manager.mark_candidate(version.version)
    manager.mark_serving_checked(version.version)
    assert client.get_model_version_by_alias(MODEL_NAME, CANDIDATE_ALIAS).version == version.version

    assert manager.promote(version.version) is None  # pas de champion précédent

    champion = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    assert champion.version == version.version
    assert champion.tags["validation"] == "valide"
    assert CANDIDATE_ALIAS not in client.get_registered_model(MODEL_NAME).aliases
    assert manager.champion_metrics() == metrics(version=str(version.version), auc=0.79, code_modified=None)


def _registered(manager, run_id, model_uri, tags):
    """Enregistre la version du run de test et renvoie son numéro sous forme de texte."""
    version, _ = manager.register_run_model(run_id, model_uri, tags=tags)
    return str(version.version)


def test_promote_refuses_version_without_candidate_alias(registry):
    manager, run_id, model_uri, client = registry
    version = _registered(manager, run_id, model_uri, VALID_TAGS)
    with pytest.raises(PromotionRefusedError, match="candidate"):
        manager.promote(version)
    assert CHAMPION_ALIAS not in client.get_registered_model(MODEL_NAME).aliases


def test_promote_refuses_suspicious_auc_and_keeps_no_champion(registry):
    manager, run_id, model_uri, client = registry
    tags = {**VALID_TAGS, "holdout_roc_auc": "0.90"}
    version = _registered(manager, run_id, model_uri, tags)
    manager.mark_candidate(version)
    manager.mark_serving_checked(version)
    with pytest.raises(PromotionRefusedError, match=r"0.82"):
        manager.promote(version)
    model = client.get_registered_model(MODEL_NAME)
    assert CHAMPION_ALIAS not in model.aliases
    assert "validation" not in client.get_model_version(MODEL_NAME, version).tags


def test_missing_tags_give_explicit_error(registry):
    manager, run_id, model_uri, _ = registry
    version = _registered(manager, run_id, model_uri, {"holdout_roc_auc": "0.79"})
    manager.mark_candidate(version)
    with pytest.raises(ValueError, match="holdout_cost_mean"):
        manager.promote(version)


def test_version_not_ready_is_not_reused(monkeypatch: pytest.MonkeyPatch, registry):
    manager, run_id, model_uri, client = registry
    _registered(manager, run_id, model_uri, {})
    pending = client.search_model_versions(f"name = '{MODEL_NAME}'")[0]
    pending._status = "PENDING_REGISTRATION"
    monkeypatch.setattr(manager.client, "search_model_versions", lambda *args, **kwargs: [pending])
    with pytest.raises(RuntimeError, match="PENDING_REGISTRATION"):
        manager.find_version_for_run(run_id)


def test_manager_refuses_client_on_another_registry(tmp_path: Path, registry):
    other = MlflowClient(registry_uri=f"sqlite:///{(tmp_path / 'autre.db').as_posix()}")
    with pytest.raises(ValueError, match="registre"):
        ModelRegistryManager(other, MODEL_NAME)


def test_non_finite_metrics_are_rejected(registry):
    manager, run_id, model_uri, _ = registry
    tags = {**VALID_TAGS, "holdout_roc_auc": "nan"}
    version = _registered(manager, run_id, model_uri, tags)
    manager.mark_candidate(version)
    with pytest.raises(ValueError, match="non finie"):
        manager.promote(version)


def test_manager_refuses_model_name_that_breaks_filters(registry):
    _, _, _, client = registry
    with pytest.raises(ValueError, match="nom de modèle"):
        ModelRegistryManager(client, "modele'; drop")


def test_promote_refuses_candidate_without_serving_check(registry):
    manager, run_id, model_uri, client = registry
    version = _registered(manager, run_id, model_uri, VALID_TAGS)
    manager.mark_candidate(version)
    with pytest.raises(PromotionRefusedError, match="serving"):
        manager.promote(version)
    assert CHAMPION_ALIAS not in client.get_registered_model(MODEL_NAME).aliases
