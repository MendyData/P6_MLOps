"""Tests du Model Registry : enregistrement idempotent et garde de promotion.

Les tests utilisent un magasin MLflow SQLite temporaire : la base du projet n'est jamais touchée.
Exécution depuis la racine du projet : uv run pytest tests/test_registry.py
"""

import re
from dataclasses import replace
from pathlib import Path

import mlflow
import mlflow.pyfunc
import pytest
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion, ModelVersionTag

from src.config import AUC_SUSPICION_THRESHOLD, COST_EQUIVALENCE_MARGIN, COST_GAP_SE_MULTIPLIER
from src.modeling.registry import (
    CANDIDATE_ALIAS,
    CHAMPION_ALIAS,
    GUARD_PARAMETER_TAGS,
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
from src.tracking import CODE_MODIFIED_TAG, NOTEBOOK_COMMITTED_TAG, RunProvenance

MODEL_NAME = "modele-de-test"


class ConstantModel(mlflow.pyfunc.PythonModel):
    """Modèle minimal : suffit pour créer une version dans le registre."""

    def predict(self, context, model_input, params=None):
        """Renvoie une probabilité constante."""
        return [0.5] * len(model_input)


# Dispersion du coût par demande et effectifs de l'exécution du 7 décembre 2026 (ordre de
# grandeur réel) : tolérance de l'écart OOF / évaluation = 3 x 1,57 x racine(1/246 008 + 1/61 503)
OOF_COST_SD = 1.57
N_TRAIN = 246_008
N_EVALUATION = 61_503
GAP_TOLERANCE = COST_GAP_SE_MULTIPLIER * OOF_COST_SD * (1 / N_TRAIN + 1 / N_EVALUATION) ** 0.5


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
    notebook_committed: str | None = "true",
    oof_cost_sd: float | None = OOF_COST_SD,
    n_train: int | None = N_TRAIN,
    n_evaluation: int | None = N_EVALUATION,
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
        notebook_committed=notebook_committed,
        oof_cost_sd=oof_cost_sd,
        n_train=n_train,
        n_evaluation=n_evaluation,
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
    NOTEBOOK_COMMITTED_TAG: "true",
    "oof_cost_sd": str(OOF_COST_SD),
    "n_train": str(N_TRAIN),
    "n_evaluation": str(N_EVALUATION),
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
        pytest.param(0.48 + GAP_TOLERANCE + 1e-6, 0.48, id="juste_au_dela_de_la_tolerance"),
        pytest.param(0.48 - GAP_TOLERANCE - 1e-6, 0.48, id="juste_au_dela_holdout_meilleur"),
        pytest.param(0.5301, 0.48, id="ecart_large"),
    ],
)
def test_guard_refuses_gap_above_limit(cost: float, oof_cost: float) -> None:
    """Écart OOF / évaluation au-delà de la tolérance, dans un sens ou dans l'autre : refus."""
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


# --- Tolérance de l'écart OOF / évaluation (ADR-0009) ------------------------


def test_guard_multiplier_comes_from_configuration():
    """Trois erreurs-types de l'écart, constante de la configuration."""
    assert PromotionGuard().cost_gap_se_multiplier == COST_GAP_SE_MULTIPLIER == 3


def test_gap_tolerance_is_three_standard_errors_of_the_difference():
    """3 x écart-type du coût par demande x racine(1/n_train + 1/n_évaluation)."""
    assert PromotionGuard().gap_tolerance(metrics()) == pytest.approx(GAP_TOLERANCE, rel=1e-12)
    assert abs(GAP_TOLERANCE - 0.0212) < 1e-4


def test_guard_accepts_gap_within_tolerance():
    """Écart de la version 4 (0,0073) : sous la tolérance, pas un motif de refus."""
    assert PromotionGuard().refusals(metrics(cost=0.4786, oof_cost=0.4859), champion=None) == []
    assert PromotionGuard().refusals(metrics(cost=0.48 + GAP_TOLERANCE * 0.99, oof_cost=0.48), None) == []


def test_gap_tolerance_widens_on_small_samples():
    """Même écart, petits effectifs : l'écart reste dans le bruit et n'est pas un refus."""
    candidate = metrics(cost=0.40, oof_cost=0.48, n_train=1_000, n_evaluation=250)
    assert PromotionGuard().refusals(candidate, champion=None) == []


@pytest.mark.parametrize(
    "missing",
    [{"oof_cost_sd": None}, {"n_train": None}, {"n_evaluation": None}],
    ids=["ecart_type", "n_train", "n_evaluation"],
)
def test_guard_refuses_when_gap_tolerance_cannot_be_computed(missing):
    """Tags de la tolérance absents : refus, jamais une tolérance par défaut."""
    candidate = metrics(**missing)
    assert PromotionGuard().gap_tolerance(candidate) is None
    refusals = PromotionGuard().refusals(candidate, champion=None)
    assert len(refusals) == 1 and "tolérance" in refusals[0]
    assert next(iter(missing)) in refusals[0]


@pytest.mark.parametrize("multiplier", [0.0, -1.0, float("nan"), float("inf")])
def test_guard_rejects_invalid_multiplier(multiplier: float) -> None:
    """Un multiplicateur nul, négatif ou non fini rendrait la tolérance absurde."""
    with pytest.raises(ValueError, match="Multiplicateur d'erreur-type invalide"):
        PromotionGuard(cost_gap_se_multiplier=multiplier)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("oof_cost_sd", "-0.1"),
        ("oof_cost_sd", "nan"),
        ("oof_cost_sd", "illisible"),
        ("n_train", "0"),
        ("n_evaluation", "12.5"),
        # Écritures que int() accepterait : un effectif s'écrit en chiffres, sans signe ni espace
        ("n_train", "246_008"),
        ("n_train", " 246008 "),
        ("n_evaluation", "+61503"),
    ],
)
def test_invalid_tolerance_tags_are_rejected(key: str, value: str) -> None:
    """Écart-type négatif ou non fini, effectif nul ou non entier : erreur qui nomme le tag."""
    with pytest.raises(ValueError, match=key):
        VersionMetrics.from_model_version(_model_version({**VALID_TAGS, key: value}))


def test_unreadable_metric_tag_is_named() -> None:
    """Mesure illisible : erreur qui nomme le tag, pas l'erreur brute de float()."""
    with pytest.raises(ValueError, match="holdout_cost_mean"):
        VersionMetrics.from_model_version(_model_version({**VALID_TAGS, "holdout_cost_mean": "abc"}))


def test_tolerance_tags_are_read_from_the_version():
    """Les tags posés par le notebook 04 donnent la tolérance de la garde."""
    candidate = VersionMetrics.from_model_version(_model_version(VALID_TAGS))
    assert (candidate.oof_cost_sd, candidate.n_train, candidate.n_evaluation) == (
        OOF_COST_SD,
        N_TRAIN,
        N_EVALUATION,
    )
    assert candidate.notebook_committed == "true"


def test_champion_without_new_tags_is_still_readable():
    """Champion enregistré avant ces tags (version 4) : il reste lisible et comparable."""
    old_tags = {
        key: value
        for key, value in VALID_TAGS.items()
        if key not in ("oof_cost_sd", "n_train", "n_evaluation", NOTEBOOK_COMMITTED_TAG)
    }
    champion = VersionMetrics.from_model_version(_model_version(old_tags))
    assert champion.oof_cost_sd is None and champion.notebook_committed is None
    champion = replace(champion, version="1")
    assert PromotionGuard().refusals(metrics(), champion=champion) == []


# --- Notebook d'entraînement commité ---------------------------------------------


@pytest.mark.parametrize("state", [None, "false", "inconnu", "", "True"])
def test_guard_refuses_version_without_committed_notebook_attestation(state):
    """Seul « true » atteste que le notebook commité a produit le modèle (liste blanche)."""
    refusals = PromotionGuard().refusals(metrics(notebook_committed=state), champion=None)
    assert len(refusals) == 1 and NOTEBOOK_COMMITTED_TAG in refusals[0]


# --- Paramètres effectifs de la garde ----------------------------------------------


def test_guard_parameters_describe_the_decision():
    """Valeurs effectives lues par la garde, consignées sur la version examinée."""
    champion = metrics(version="1", oof_cost=0.4857)
    parameters = PromotionGuard().parameters(metrics(cost=0.4786, oof_cost=0.4859), champion)
    assert set(parameters) == set(GUARD_PARAMETER_TAGS)
    assert float(parameters["garde_tolerance_ecart"]) == pytest.approx(GAP_TOLERANCE, rel=1e-12)
    assert float(parameters["garde_ecart_oof_evaluation"]) == pytest.approx(0.0073, abs=1e-12)
    assert parameters["garde_multiplicateur_erreur_type"] == "3"
    assert parameters["garde_seuil_auc"] == str(AUC_SUSPICION_THRESHOLD)
    assert parameters["garde_marge_equivalence"] == str(COST_EQUIVALENCE_MARGIN)
    assert parameters["garde_champion_compare"] == "1"
    assert float(parameters["garde_limite_cout_oof"]) == pytest.approx(0.4857 * 1.01, rel=1e-12)


def test_guard_parameters_without_champion_or_tolerance():
    """Sans champion ni tags de tolérance, les paramètres le disent au lieu de les inventer."""
    parameters = PromotionGuard().parameters(metrics(oof_cost_sd=None), champion=None)
    assert parameters["garde_tolerance_ecart"] == "non calculable"
    assert parameters["garde_champion_compare"] == "aucun"
    assert parameters["garde_limite_cout_oof"] == "sans objet"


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
    with pytest.raises(GuardRefusedError, match="ROC-AUC"):
        manager.promote(version, guard=PromotionGuard(auc_suspicion_threshold=0.5))

    # Écart OOF / évaluation de VALID_TAGS : 0,005, au-dessus de la tolérance à 0,5 erreur-type
    # (0,5 x 1,57 x 0,0045, soit 0,0035)
    with pytest.raises(GuardRefusedError, match="écart de coût"):
        manager.promote(version, guard=PromotionGuard(cost_gap_se_multiplier=0.5))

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
    with pytest.raises(PromotionRefusedError, match="ROC-AUC"):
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

    with pytest.raises(PromotionRefusedError, match="ROC-AUC"):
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


def test_guard_parameters_are_recorded_on_promoted_version(champion_v1):
    """Version promue : la décision est consignée avec les paramètres effectifs de la garde."""
    _manager, client, first = champion_v1
    tags = client.get_model_version(MODEL_NAME, first).tags
    assert set(GUARD_PARAMETER_TAGS) <= set(tags)
    assert tags["garde_champion_compare"] == "aucun"


def test_guard_parameters_are_recorded_on_refused_version(champion_v1):
    """Version refusée : mêmes paramètres, avec le champion auquel elle a été comparée."""
    manager, client, first = champion_v1
    run_id, model_uri = _log_new_run_model()
    second = _checked_candidate(manager, run_id, model_uri, {**VALID_TAGS, "oof_cost_mean": "0.60"})
    with pytest.raises(GuardRefusedError, match="supérieur à celui du champion"):
        manager.promote(second)
    tags = client.get_model_version(MODEL_NAME, second).tags
    assert tags[VALIDATION_TAG] == "refusee"
    assert set(GUARD_PARAMETER_TAGS) <= set(tags)
    assert tags["garde_champion_compare"] == first


def test_refused_current_champion_keeps_its_guard_parameters(champion_v1):
    """Un champion refusé à la réexécution garde les paramètres de sa promotion."""
    manager, client, first = champion_v1
    before = client.get_model_version(MODEL_NAME, first).tags
    manager.mark_candidate(first)
    with pytest.raises(GuardRefusedError, match="ROC-AUC"):
        manager.promote(first, guard=PromotionGuard(auc_suspicion_threshold=0.5))
    after = client.get_model_version(MODEL_NAME, first).tags
    assert {key: after[key] for key in GUARD_PARAMETER_TAGS} == {
        key: before[key] for key in GUARD_PARAMETER_TAGS
    }
