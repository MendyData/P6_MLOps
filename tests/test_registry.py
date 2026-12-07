"""Tests du Model Registry : enregistrement idempotent et garde de promotion.

Les tests utilisent un magasin MLflow SQLite temporaire : la base du projet n'est jamais touchée.
Exécution depuis la racine du projet : uv run pytest tests/test_registry.py
"""

import re
from pathlib import Path

import mlflow
import mlflow.pyfunc
import pytest
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion, ModelVersionTag

from src.config import AUC_SUSPICION_THRESHOLD, COST_EQUIVALENCE_MARGIN, MAX_OOF_HOLDOUT_COST_GAP
from src.modeling.registry import (
    CANDIDATE_ALIAS,
    CHAMPION_ALIAS,
    PREVIOUS_CHAMPION_TAG,
    REFUSAL_REASON_TAG,
    VALIDATION_TAG,
    GuardRefusedError,
    ModelRegistryManager,
    PromotionGuard,
    PromotionRefusedError,
    VersionMetrics,
    VersionNotReadyError,
)
from src.tracking import CODE_MODIFIED_TAG, RunProvenance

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
    cost_fn: float = 10.0,
    cost_fp: float = 1.0,
) -> VersionMetrics:
    """Construit des métriques de version plausibles pour les tests de la garde."""
    return VersionMetrics(
        version=version,
        holdout_roc_auc=auc,
        holdout_cost_mean=cost,
        oof_cost_mean=oof_cost,
        baseline_cost_mean=baseline,
        data_version=data_version,
        cost_fn=cost_fn,
        cost_fp=cost_fp,
        serving_checked=serving_checked,
        code_modified=code_modified,
    )


# Tags d'une version valide, tels que les pose le notebook 04 (provenance du run comprise)
VALID_TAGS = {
    "holdout_roc_auc": "0.79",
    "holdout_cost_mean": "0.48",
    "oof_cost_mean": "0.485",
    "baseline_cost_mean": "0.807",
    "data_version": "abc",
    "cost_fn": "10.0",
    "cost_fp": "1.0",
    CODE_MODIFIED_TAG: "false",
}


def _model_version(tags: dict[str, str]) -> ModelVersion:
    """Version du registre portant les tags donnés, sans passer par un serveur MLflow."""
    return ModelVersion(
        name=MODEL_NAME,
        version="2",
        creation_timestamp=0,
        tags=[ModelVersionTag(key, value) for key, value in tags.items()],
    )


# --- Garde de promotion (sans MLflow) ---------------------------------------


def test_guard_accepts_first_champion_with_plausible_auc():
    assert PromotionGuard().refusals(metrics(), champion=None) == []


def test_guard_refuses_suspicious_auc():
    refusals = PromotionGuard().refusals(metrics(auc=0.83), champion=None)
    assert len(refusals) == 1 and str(AUC_SUSPICION_THRESHOLD) in refusals[0]


def test_guard_accepts_auc_equal_to_suspicion_threshold():
    # Règle stricte : seule une AUC supérieure au seuil est suspecte
    assert PromotionGuard().refusals(metrics(auc=AUC_SUSPICION_THRESHOLD), champion=None) == []


def test_guard_accumulates_refusals():
    refusals = PromotionGuard().refusals(metrics(auc=0.83, serving_checked=False), champion=None)
    assert len(refusals) == 2
    assert str(AUC_SUSPICION_THRESHOLD) in refusals[0] and "serving" in refusals[1]


def test_guard_refuses_oof_cost_regression_against_champion():
    # La comparaison entre versions porte sur le coût OOF, pas sur le jeu d'évaluation
    champion = metrics(version="1", oof_cost=0.47)
    refusals = PromotionGuard().refusals(metrics(oof_cost=0.48), champion=champion)
    assert len(refusals) == 1 and "OOF" in refusals[0]


def test_guard_ignores_holdout_cost_when_comparing_versions():
    # Un coût holdout plus élevé que celui du champion ne bloque pas : le holdout ne sélectionne pas
    champion = metrics(version="1", cost=0.46, oof_cost=0.49)
    assert PromotionGuard().refusals(metrics(cost=0.48, oof_cost=0.485), champion=champion) == []


def test_guard_accepts_oof_cost_regression_within_margin():
    # Non-infériorité : un écart sous la marge d'équivalence pratique (1 %) n'est pas un refus
    champion = metrics(version="1", oof_cost=0.4857)
    assert PromotionGuard().refusals(metrics(oof_cost=0.4900), champion=champion) == []


def test_guard_refuses_oof_cost_regression_beyond_margin():
    champion = metrics(version="1", oof_cost=0.480)
    refusals = PromotionGuard().refusals(metrics(oof_cost=0.485), champion=champion)
    assert len(refusals) == 1
    assert "marge d'équivalence de 1.0%" in refusals[0] and "limite 0.4848" in refusals[0]


def test_guard_margin_comes_from_configuration():
    assert PromotionGuard().cost_margin == COST_EQUIVALENCE_MARGIN


def test_guard_without_margin_compares_strictly():
    champion = metrics(version="1", oof_cost=0.4857)
    refusals = PromotionGuard(cost_margin=0.0).refusals(metrics(oof_cost=0.4859), champion=champion)
    assert len(refusals) == 1 and "OOF" in refusals[0]


@pytest.mark.parametrize("margin", [-0.01, float("nan"), float("inf")])
def test_guard_rejects_invalid_margin(margin: float) -> None:
    with pytest.raises(ValueError, match="Marge de coût invalide"):
        PromotionGuard(cost_margin=margin)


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


def test_guard_refuses_holdout_cost_equal_to_trivial_policy():
    refusals = PromotionGuard().refusals(metrics(cost=0.807, oof_cost=0.807, baseline=0.807), champion=None)
    assert len(refusals) == 1 and "triviale" in refusals[0]


@pytest.mark.parametrize("state", ["true", "inconnu"])
def test_guard_refuses_model_from_uncommitted_code(state):
    refusals = PromotionGuard().refusals(metrics(code_modified=state), champion=None)
    assert len(refusals) == 1 and "non commité" in refusals[0]


@pytest.mark.parametrize("code_modified", [True, None])
def test_guard_refuses_non_reproducible_state_produced_by_provenance(code_modified):
    # Lien entre les deux modules : la valeur écrite par RunProvenance est celle que lit la garde
    provenance = RunProvenance(git_commit="abc", code_modified=code_modified)
    state = provenance.tags()[CODE_MODIFIED_TAG]
    refusals = PromotionGuard().refusals(metrics(code_modified=state), champion=None)
    assert len(refusals) == 1 and "non commité" in refusals[0]


def test_guard_accepts_clean_state_produced_by_provenance():
    state = RunProvenance(git_commit="abc", code_modified=False).tags()[CODE_MODIFIED_TAG]
    assert PromotionGuard().refusals(metrics(code_modified=state), champion=None) == []


@pytest.mark.parametrize("state", [None, "", "nan", "False", "faux"])
def test_guard_refuses_version_without_committed_code_attestation(state):
    # Seule l'attestation explicite « false » autorise la promotion : un tag absent, vide ou
    # mal formé ne prouve pas que le commit enregistré reproduit le modèle
    refusals = PromotionGuard().refusals(metrics(code_modified=state), champion=None)
    assert len(refusals) == 1 and "non commité" in refusals[0]


def test_guard_refuses_large_oof_holdout_gap():
    refusals = PromotionGuard().refusals(metrics(cost=0.40, oof_cost=0.48), champion=None)
    assert len(refusals) == 1 and "écart" in refusals[0]


def test_guard_refuses_holdout_worse_than_oof():
    # L'écart est contrôlé dans les deux sens : un holdout nettement pire est aussi suspect
    refusals = PromotionGuard().refusals(metrics(cost=0.56, oof_cost=0.485), champion=None)
    assert len(refusals) == 1 and "écart" in refusals[0]


@pytest.mark.parametrize(
    ("cost", "oof_cost"),
    [
        pytest.param(MAX_OOF_HOLDOUT_COST_GAP + 1e-6, 0.0, id="juste_au_dela_de_la_limite"),
        pytest.param(0.5301, 0.48, id="ecart_0_0501"),
        pytest.param(0.4299, 0.48, id="ecart_0_0501_holdout_meilleur"),
    ],
)
def test_guard_refuses_gap_above_limit(cost: float, oof_cost: float) -> None:
    refusals = PromotionGuard().refusals(metrics(cost=cost, oof_cost=oof_cost), champion=None)
    assert len(refusals) == 1 and "écart" in refusals[0]


def test_guard_refuses_comparison_on_different_data():
    # Champion meilleur en coût OOF : si la garde comparait malgré des données différentes,
    # elle ajouterait un refus « coût OOF supérieur » ; un seul motif doit subsister
    champion = metrics(version="1", data_version="autre", oof_cost=0.40)
    refusals = PromotionGuard().refusals(metrics(oof_cost=0.485), champion=champion)
    assert len(refusals) == 1 and "données" in refusals[0]


@pytest.mark.parametrize(("cost_fn", "cost_fp"), [(20.0, 1.0), (10.0, 2.0)])
def test_guard_refuses_comparison_with_different_costs(cost_fn, cost_fp):
    # Coûts métier différents : les coûts OOF ne sont pas sur la même échelle. Champion meilleur
    # en coût OOF, pour qu'une comparaison faite malgré tout ajoute un second motif
    champion = metrics(version="1", oof_cost=0.40)
    candidate = metrics(oof_cost=0.485, cost_fn=cost_fn, cost_fp=cost_fp)
    refusals = PromotionGuard().refusals(candidate, champion=champion)
    assert len(refusals) == 1 and "coûts métier" in refusals[0]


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
    assert PREVIOUS_CHAMPION_TAG not in champion.tags  # premier champion : rien à restaurer
    assert CANDIDATE_ALIAS not in client.get_registered_model(MODEL_NAME).aliases
    assert manager.champion_metrics() == metrics(version=str(version.version), auc=0.79)


def _registered(manager, run_id, model_uri, tags):
    """Enregistre la version du run de test et renvoie son numéro sous forme de texte."""
    version, _ = manager.register_run_model(run_id, model_uri, tags=tags)
    return str(version.version)


def test_promote_refuses_version_without_candidate_alias(registry):
    manager, run_id, model_uri, client = registry
    version = _registered(manager, run_id, model_uri, VALID_TAGS)
    with pytest.raises(PromotionRefusedError, match="candidate") as refused:
        manager.promote(version)
    # Prérequis non rempli, pas un verdict de la garde : le notebook 04 doit s'arrêter
    assert not isinstance(refused.value, GuardRefusedError)
    assert CHAMPION_ALIAS not in client.get_registered_model(MODEL_NAME).aliases
    # Version jamais soumise à la garde : aucun verdict n'est consigné
    tags = client.get_model_version(MODEL_NAME, version).tags
    assert VALIDATION_TAG not in tags and REFUSAL_REASON_TAG not in tags


def test_promote_refuses_suspicious_auc_and_keeps_no_champion(registry):
    manager, run_id, model_uri, client = registry
    tags = {**VALID_TAGS, "holdout_roc_auc": "0.90"}
    version = _registered(manager, run_id, model_uri, tags)
    manager.mark_candidate(version)
    manager.mark_serving_checked(version)
    with pytest.raises(GuardRefusedError, match=re.escape(str(AUC_SUSPICION_THRESHOLD))) as refused:
        manager.promote(version)
    model = client.get_registered_model(MODEL_NAME)
    assert CHAMPION_ALIAS not in model.aliases
    # Le refus de la garde est consigné sur la version, avec le motif exact de l'exception
    tags = client.get_model_version(MODEL_NAME, version).tags
    assert tags[VALIDATION_TAG] == "refusee"
    assert str(refused.value) == f"Promotion refusée : {tags[REFUSAL_REASON_TAG]}"
    assert str(AUC_SUSPICION_THRESHOLD) in tags[REFUSAL_REASON_TAG]


def test_repeated_refusal_replaces_the_reason(registry):
    manager, run_id, model_uri, client = registry
    version = _checked_candidate(manager, run_id, model_uri, VALID_TAGS)
    with pytest.raises(GuardRefusedError):
        manager.promote(version, guard=PromotionGuard(auc_suspicion_threshold=0.5))

    # Écart OOF / évaluation de VALID_TAGS : 0,005, au-dessus de cette limite
    with pytest.raises(GuardRefusedError):
        manager.promote(version, guard=PromotionGuard(max_cost_gap=0.001))

    # Seul le dernier refus est décrit : le motif précédent est remplacé, pas cumulé
    tags = client.get_model_version(MODEL_NAME, version).tags
    assert tags[VALIDATION_TAG] == "refusee"
    assert "écart de coût" in tags[REFUSAL_REASON_TAG]
    assert "ROC-AUC" not in tags[REFUSAL_REASON_TAG]


def test_version_refused_then_promoted_loses_its_refusal_reason(registry):
    manager, run_id, model_uri, client = registry
    version = _registered(manager, run_id, model_uri, VALID_TAGS)
    manager.mark_candidate(version)
    manager.mark_serving_checked(version)
    with pytest.raises(PromotionRefusedError):
        manager.promote(version, guard=PromotionGuard(auc_suspicion_threshold=0.5))
    assert REFUSAL_REASON_TAG in client.get_model_version(MODEL_NAME, version).tags

    manager.promote(version)

    tags = client.get_model_version(MODEL_NAME, version).tags
    assert tags[VALIDATION_TAG] == "valide"
    assert REFUSAL_REASON_TAG not in tags  # un champion ne porte pas de motif de refus périmé
    assert str(client.get_registered_model(MODEL_NAME).aliases[CHAMPION_ALIAS]) == version


def test_missing_tags_give_explicit_error(registry):
    manager, run_id, model_uri, _ = registry
    version = _registered(manager, run_id, model_uri, {"holdout_roc_auc": "0.79"})
    manager.mark_candidate(version)
    with pytest.raises(ValueError, match="holdout_cost_mean"):
        manager.promote(version)


def _version_with_status(version: str, status: str, run_id: str | None = None) -> ModelVersion:
    """Version du registre au statut donné, construite par le constructeur public de MLflow."""
    return ModelVersion(
        name=MODEL_NAME,
        version=version,
        creation_timestamp=0,
        run_id=run_id,
        status=status,
        tags=[],
    )


def test_version_not_ready_is_not_reused(monkeypatch: pytest.MonkeyPatch, registry):
    manager, run_id, model_uri, _ = registry
    _registered(manager, run_id, model_uri, {})
    pending = _version_with_status("1", "PENDING_REGISTRATION", run_id)
    monkeypatch.setattr(manager.client, "search_model_versions", lambda *args, **kwargs: [pending])
    with pytest.raises(VersionNotReadyError, match="PENDING_REGISTRATION"):
        manager.find_version_for_run(run_id)


@pytest.mark.parametrize("status", ["PENDING_REGISTRATION", "FAILED_REGISTRATION"])
def test_mark_candidate_refuses_version_not_ready(monkeypatch: pytest.MonkeyPatch, registry, status):
    manager, run_id, model_uri, client = registry
    version = _registered(manager, run_id, model_uri, VALID_TAGS)
    not_ready = _version_with_status(version, status, run_id)
    monkeypatch.setattr(manager.client, "get_model_version", lambda *args, **kwargs: not_ready)
    with pytest.raises(VersionNotReadyError, match=status):
        manager.mark_candidate(version)
    assert CANDIDATE_ALIAS not in client.get_registered_model(MODEL_NAME).aliases


@pytest.mark.parametrize("status", ["PENDING_REGISTRATION", "FAILED_REGISTRATION"])
def test_promote_refuses_version_not_ready(monkeypatch: pytest.MonkeyPatch, registry, status):
    manager, run_id, model_uri, client = registry
    version = _registered(manager, run_id, model_uri, VALID_TAGS)
    manager.mark_candidate(version)
    manager.mark_serving_checked(version)
    not_ready = _version_with_status(version, status, run_id)
    monkeypatch.setattr(manager.client, "get_model_version", lambda *args, **kwargs: not_ready)
    with pytest.raises(VersionNotReadyError, match=status):
        manager.promote(version)
    assert CHAMPION_ALIAS not in client.get_registered_model(MODEL_NAME).aliases


def test_find_version_refuses_malformed_run_id(registry):
    # Le run_id est inséré dans le filtre de recherche : apostrophe et texte libre interdits
    manager, *_ = registry
    with pytest.raises(ValueError, match="run_id"):
        manager.find_version_for_run("abc' or name = 'autre")


def test_missing_cost_tags_give_explicit_error(registry):
    manager, run_id, model_uri, _ = registry
    tags = {key: value for key, value in VALID_TAGS.items() if key != "cost_fn"}
    version = _registered(manager, run_id, model_uri, tags)
    manager.mark_candidate(version)
    with pytest.raises(ValueError, match="cost_fn"):
        manager.promote(version)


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


# --- Promotions successives (deux runs, magasin SQLite temporaire) ----------


def _log_new_run_model() -> tuple[str, str]:
    """Journalise un second run avec son modèle dans l'expérience de test ; renvoie run et URI."""
    experiment = mlflow.get_experiment_by_name("test")
    assert experiment is not None
    with mlflow.start_run(experiment_id=experiment.experiment_id) as run:
        model_info = mlflow.pyfunc.log_model(name="model", python_model=ConstantModel())
    return run.info.run_id, model_info.model_uri


def _checked_candidate(manager, run_id, model_uri, tags) -> str:
    """Enregistre la version, la désigne candidate et atteste les contrôles du serving."""
    version = _registered(manager, run_id, model_uri, tags)
    manager.mark_candidate(version)
    manager.mark_serving_checked(version)
    return version


@pytest.fixture
def champion_v1(registry):
    """Registre dont la version 1 (coût OOF 0.485) est déjà champion."""
    manager, run_id, model_uri, client = registry
    first = _checked_candidate(manager, run_id, model_uri, VALID_TAGS)
    manager.promote(first)
    return manager, client, first


def test_promote_better_version_replaces_champion(champion_v1):
    manager, client, first = champion_v1
    run_id, model_uri = _log_new_run_model()
    second = _checked_candidate(manager, run_id, model_uri, {**VALID_TAGS, "oof_cost_mean": "0.47"})

    previous = manager.promote(second)

    assert previous is not None and previous.version == first
    assert previous.oof_cost_mean == 0.485
    aliases = client.get_registered_model(MODEL_NAME).aliases
    assert str(aliases[CHAMPION_ALIAS]) == second and CANDIDATE_ALIAS not in aliases
    tags = client.get_model_version(MODEL_NAME, second).tags
    assert tags[PREVIOUS_CHAMPION_TAG] == first
    assert tags["validation"] == "valide"


def test_promote_worse_version_keeps_champion(champion_v1):
    manager, client, first = champion_v1
    run_id, model_uri = _log_new_run_model()
    second = _checked_candidate(manager, run_id, model_uri, {**VALID_TAGS, "oof_cost_mean": "0.50"})

    with pytest.raises(PromotionRefusedError, match="OOF"):
        manager.promote(second)

    aliases = client.get_registered_model(MODEL_NAME).aliases
    assert str(aliases[CHAMPION_ALIAS]) == first
    tags = client.get_model_version(MODEL_NAME, second).tags
    assert tags[VALIDATION_TAG] == "refusee" and PREVIOUS_CHAMPION_TAG not in tags
    assert f"champion (version {first})" in tags[REFUSAL_REASON_TAG]
    # Le champion en place garde son verdict : seul le candidat refusé est marqué
    assert client.get_model_version(MODEL_NAME, first).tags[VALIDATION_TAG] == "valide"


def test_promote_version_with_other_costs_keeps_champion(champion_v1):
    manager, client, first = champion_v1
    run_id, model_uri = _log_new_run_model()
    # Coût OOF plus élevé que celui du champion (0.485) : seul le motif des coûts doit apparaître,
    # la comparaison des coûts OOF n'ayant pas de sens à coûts métier différents
    tags = {**VALID_TAGS, "cost_fn": "20.0", "oof_cost_mean": "0.50"}
    second = _checked_candidate(manager, run_id, model_uri, tags)

    with pytest.raises(PromotionRefusedError, match="coûts métier") as refused:
        manager.promote(second)
    assert "supérieur à celui du champion" not in str(refused.value)
    assert str(client.get_registered_model(MODEL_NAME).aliases[CHAMPION_ALIAS]) == first


def test_refused_current_champion_keeps_its_verdict(champion_v1):
    manager, client, first = champion_v1
    manager.mark_candidate(first)

    with pytest.raises(PromotionRefusedError):
        manager.promote(first, guard=PromotionGuard(auc_suspicion_threshold=0.5))

    # Toujours servi : un champion ne porte jamais d'autre verdict que « valide »
    tags = client.get_model_version(MODEL_NAME, first).tags
    assert tags[VALIDATION_TAG] == "valide" and REFUSAL_REASON_TAG not in tags
    assert str(client.get_registered_model(MODEL_NAME).aliases[CHAMPION_ALIAS]) == first


def test_repromoting_current_champion_is_idempotent(champion_v1):
    manager, client, first = champion_v1
    manager.mark_candidate(first)

    previous = manager.promote(first)

    assert previous is not None and previous.version == first
    aliases = client.get_registered_model(MODEL_NAME).aliases
    assert str(aliases[CHAMPION_ALIAS]) == first and CANDIDATE_ALIAS not in aliases
    assert PREVIOUS_CHAMPION_TAG not in client.get_model_version(MODEL_NAME, first).tags
