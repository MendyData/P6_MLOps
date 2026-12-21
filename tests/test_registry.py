"""Tests du Model Registry : enregistrement idempotent et garde de promotion.

Les tests utilisent un magasin MLflow SQLite temporaire : la base du projet n'est jamais touchée.
Exécution depuis la racine du projet : uv run pytest tests/test_registry.py
"""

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
    PROMOTION_REASON_TAG,
    REFUSAL_REASON_TAG,
    VALIDATION_TAG,
    GuardRefusedError,
    ModelRegistryManager,
    PromotionGuard,
    PromotionRefusedError,
    VersionMetrics,
    VersionNotReadyError,
)
from src.tracking import CODE_MODIFIED_TAG, NOTEBOOK_COMMITTED_TAG, UNKNOWN, RunProvenance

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


def code_state(code_modified: bool | None) -> str:
    """État du code tel que l'écrit RunProvenance : la garde lit exactement cette valeur."""
    return RunProvenance(git_commit="abc", code_modified=code_modified).tags()[CODE_MODIFIED_TAG]


def metrics(
    version: str = "2",
    auc: float = 0.78,
    cost: float = 0.48,
    oof_cost: float = 0.485,
    baseline: float = 0.807,
    data_version: str = "abc",
    serving_checked: bool = True,
    code_modified: str | None = code_state(False),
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
    CODE_MODIFIED_TAG: code_state(False),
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


@pytest.mark.parametrize(
    ("candidate", "champion"),
    [
        pytest.param(metrics(), None, id="premier_champion"),
        # Règle stricte : seule une AUC supérieure au seuil est suspecte
        pytest.param(metrics(auc=AUC_SUSPICION_THRESHOLD), None, id="auc_egale_au_seuil"),
        # Le holdout ne sélectionne pas : un coût holdout plus élevé que le champion ne bloque pas
        pytest.param(
            metrics(cost=0.48, oof_cost=0.485),
            metrics(version="1", cost=0.46, oof_cost=0.49),
            id="cout_holdout_ignore_entre_versions",
        ),
        # Non-infériorité : un écart sous la marge d'équivalence pratique (1 %) n'est pas un refus
        pytest.param(metrics(oof_cost=0.4900), metrics(version="1", oof_cost=0.4857), id="dans_la_marge"),
        # Écart OOF / évaluation de la version 4 (0,0073) : sous la tolérance
        pytest.param(metrics(cost=0.4786, oof_cost=0.4859), None, id="ecart_sous_la_tolerance"),
        # Même écart que le refus « au-delà de la tolérance », petits effectifs : bruit attendu
        pytest.param(
            metrics(cost=0.40, oof_cost=0.48, n_train=1_000, n_evaluation=250), None, id="petits_effectifs"
        ),
        # Réexécuter le notebook ne doit pas bloquer la version déjà promue
        pytest.param(
            metrics(version="2"),
            metrics(version="2", data_version="autre", cost=0.10),
            id="version_deja_champion",
        ),
    ],
)
def test_garde_accepte_une_version_conforme(
    candidate: VersionMetrics, champion: VersionMetrics | None
) -> None:
    """Aucun motif de refus pour une version conforme, seule ou face au champion."""
    assert PromotionGuard().refusals(candidate, champion=champion) == []


@pytest.mark.parametrize(
    ("candidate", "champion", "fragments"),
    [
        pytest.param(metrics(auc=0.83), None, (str(AUC_SUSPICION_THRESHOLD),), id="auc_suspecte"),
        pytest.param(metrics(serving_checked=False), None, ("serving",), id="serving_non_valide"),
        pytest.param(
            metrics(cost=0.807, oof_cost=0.807, baseline=0.807),
            None,
            ("triviale",),
            id="cout_egal_politique_triviale",
        ),
        # Liste blanche : seule l'attestation explicite d'un code commité autorise la promotion
        pytest.param(metrics(code_modified=code_state(True)), None, ("non commité",), id="code_modifie"),
        pytest.param(metrics(code_modified=code_state(None)), None, ("non commité",), id="code_inconnu"),
        pytest.param(metrics(code_modified=None), None, ("non commité", "absent"), id="code_sans_tag"),
        pytest.param(
            metrics(notebook_committed="false"), None, (NOTEBOOK_COMMITTED_TAG,), id="notebook_non_commite"
        ),
        pytest.param(
            metrics(notebook_committed=None), None, (NOTEBOOK_COMMITTED_TAG, "absent"), id="notebook_sans_tag"
        ),
        # État inconnu (hors dépôt, version commitée illisible) : refusé comme un notebook modifié
        pytest.param(
            metrics(notebook_committed=UNKNOWN),
            None,
            (NOTEBOOK_COMMITTED_TAG, f"= '{UNKNOWN}'"),
            id="notebook_etat_inconnu",
        ),
        # L'écart est contrôlé dans les deux sens, juste au-delà de la tolérance
        pytest.param(
            metrics(cost=0.48 + GAP_TOLERANCE + 1e-6, oof_cost=0.48), None, ("écart",), id="holdout_pire"
        ),
        pytest.param(
            metrics(cost=0.48 - GAP_TOLERANCE - 1e-6, oof_cost=0.48), None, ("écart",), id="holdout_meilleur"
        ),
        # Tags de la tolérance absents : refus, jamais une tolérance par défaut
        pytest.param(
            metrics(oof_cost_sd=None), None, ("tolérance", "oof_cost_sd"), id="tolerance_non_calculable"
        ),
        pytest.param(
            metrics(oof_cost=0.485),
            metrics(version="1", oof_cost=0.480),
            ("marge d'équivalence de 1.0%", "limite 0.4848"),
            id="cout_oof_au_dela_de_la_marge",
        ),
        # Champion meilleur en coût OOF : une comparaison faite malgré des données ou des coûts
        # métier différents ajouterait un second motif ; un seul doit subsister
        pytest.param(
            metrics(oof_cost=0.485),
            metrics(version="1", data_version="autre", oof_cost=0.40),
            ("données",),
            id="donnees_differentes",
        ),
        pytest.param(
            metrics(oof_cost=0.485, cost_fn=20.0),
            metrics(version="1", oof_cost=0.40),
            ("coûts métier",),
            id="couts_metier_differents",
        ),
    ],
)
def test_garde_refuse_une_version_non_conforme(
    candidate: VersionMetrics, champion: VersionMetrics | None, fragments: tuple[str, ...]
) -> None:
    """Chaque écart donne un motif de refus unique, qui nomme sa cause."""
    refusals = PromotionGuard().refusals(candidate, champion=champion)
    assert len(refusals) == 1, refusals
    assert all(fragment in refusals[0] for fragment in fragments), refusals


def test_garde_cumule_les_motifs() -> None:
    """Plusieurs écarts : tous les motifs sont rendus, dans l'ordre des contrôles."""
    refusals = PromotionGuard().refusals(metrics(auc=0.83, serving_checked=False), champion=None)
    assert len(refusals) == 2
    assert str(AUC_SUSPICION_THRESHOLD) in refusals[0] and "serving" in refusals[1]


def test_tolerance_de_l_ecart_trois_erreurs_types() -> None:
    """3 x écart-type du coût par demande x racine(1/n_train + 1/n_évaluation) (ADR-0009)."""
    assert PromotionGuard().gap_tolerance(metrics()) == pytest.approx(GAP_TOLERANCE, rel=1e-12)
    assert abs(GAP_TOLERANCE - 0.0212) < 1e-4


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        pytest.param({"cost_margin": float("nan")}, "Marge de coût invalide", id="marge_non_finie"),
        pytest.param(
            {"cost_gap_se_multiplier": 0.0}, "Multiplicateur d'erreur-type invalide", id="multiplicateur_nul"
        ),
        pytest.param(
            {"cost_gap_se_multiplier": float("inf")},
            "Multiplicateur d'erreur-type invalide",
            id="multiplicateur_infini",
        ),
    ],
)
def test_reglages_de_garde_absurdes_refuses(settings: dict[str, float], message: str) -> None:
    """Une marge ou un multiplicateur qui neutraliserait la garde est refusé à la construction."""
    with pytest.raises(ValueError, match=message):
        PromotionGuard(**settings)


def test_tags_de_version_lus() -> None:
    """Les tags posés par le notebook 04 donnent toutes les mesures lues par la garde."""
    read = VersionMetrics.from_model_version(_model_version(VALID_TAGS))
    assert read == metrics(auc=0.79, serving_checked=False)


def test_ancien_champion_sans_nouveaux_tags_reste_comparable() -> None:
    """Champion enregistré avant les tags de tolérance et de notebook : lisible et comparable."""
    old_tags = {
        key: value
        for key, value in VALID_TAGS.items()
        if key not in ("oof_cost_sd", "n_train", "n_evaluation", NOTEBOOK_COMMITTED_TAG)
    }
    champion = VersionMetrics.from_model_version(_model_version(old_tags))
    assert champion.oof_cost_sd is None and champion.notebook_committed is None
    assert PromotionGuard().refusals(metrics(), champion=replace(champion, version="1")) == []


@pytest.mark.parametrize(
    ("tags", "message"),
    [
        pytest.param(
            {key: value for key, value in VALID_TAGS.items() if key != "holdout_cost_mean"},
            "tags manquants.*holdout_cost_mean",
            id="mesure_absente",
        ),
        pytest.param(
            {**VALID_TAGS, "holdout_cost_mean": "abc"}, "holdout_cost_mean illisible", id="mesure_illisible"
        ),
        # Une valeur NaN rendrait toutes les comparaisons de la garde fausses, donc la passerait
        pytest.param({**VALID_TAGS, "holdout_roc_auc": "nan"}, "non finie", id="mesure_non_finie"),
        pytest.param({**VALID_TAGS, "oof_cost_sd": "-0.1"}, "oof_cost_sd invalide", id="ecart_type_negatif"),
        pytest.param(
            {**VALID_TAGS, "oof_cost_sd": "illisible"}, "oof_cost_sd invalide", id="ecart_type_illisible"
        ),
        pytest.param({**VALID_TAGS, "n_train": "0"}, "n_train invalide", id="effectif_nul"),
        # Écriture que int() accepterait : un effectif s'écrit en chiffres seuls
        pytest.param(
            {**VALID_TAGS, "n_evaluation": "61_503"}, "n_evaluation invalide", id="effectif_mal_ecrit"
        ),
    ],
)
def test_tag_de_version_invalide_nomme(tags: dict[str, str], message: str) -> None:
    """Tag absent, illisible, non fini ou hors domaine : erreur explicite qui nomme le tag."""
    with pytest.raises(ValueError, match=message):
        VersionMetrics.from_model_version(_model_version(tags))


def test_parametres_effectifs_de_la_garde() -> None:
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


def test_parametres_sans_champion_ni_tolerance() -> None:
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


def _registered(manager, run_id, model_uri, tags):
    """Enregistre la version du run de test et renvoie son numéro sous forme de texte."""
    version, _ = manager.register_run_model(run_id, model_uri, tags=tags)
    return str(version.version)


def _checked_candidate(manager, run_id, model_uri, tags) -> str:
    """Enregistre la version, la désigne candidate et atteste les contrôles du serving."""
    version = _registered(manager, run_id, model_uri, tags)
    manager.mark_candidate(version)
    manager.mark_serving_checked(version)
    return version


def _log_new_run_model() -> tuple[str, str]:
    """Journalise un second run avec son modèle dans l'expérience de test ; renvoie run et URI."""
    experiment = mlflow.get_experiment_by_name("test")
    assert experiment is not None
    with mlflow.start_run(experiment_id=experiment.experiment_id) as run:
        model_info = mlflow.pyfunc.log_model(name="model", python_model=ConstantModel())
    return run.info.run_id, model_info.model_uri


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


def test_enregistrement_idempotent_avec_tags(registry) -> None:
    """Une version par run, tags posés à la création ; relancer réutilise la version existante."""
    manager, run_id, model_uri, client = registry
    first, created = manager.register_run_model(run_id, model_uri, tags={"threshold": "0.4"})
    assert created and first.run_id == run_id
    assert client.get_model_version(MODEL_NAME, first.version).tags["threshold"] == "0.4"

    second, created = manager.register_run_model(run_id, model_uri, tags={})
    assert not created and second.version == first.version
    assert len(client.search_model_versions(f"name = '{MODEL_NAME}'")) == 1
    assert manager.champion_metrics() is None


def test_promotion_sans_alias_candidate_refusee(registry) -> None:
    """Prérequis non rempli : erreur distincte d'un verdict de la garde, et rien n'est consigné."""
    manager, run_id, model_uri, client = registry
    version = _registered(manager, run_id, model_uri, VALID_TAGS)
    with pytest.raises(PromotionRefusedError, match="candidate") as refused:
        manager.promote(version)
    # Le notebook 04 doit s'arrêter : intercepter GuardRefusedError ne masque pas l'étape manquante
    assert not isinstance(refused.value, GuardRefusedError)
    assert CHAMPION_ALIAS not in client.get_registered_model(MODEL_NAME).aliases
    tags = client.get_model_version(MODEL_NAME, version).tags
    assert VALIDATION_TAG not in tags and REFUSAL_REASON_TAG not in tags


def test_refus_successifs_puis_premiere_promotion(registry) -> None:
    """Chaque refus remplace le motif précédent ; la promotion l'efface et fait le premier champion."""
    manager, run_id, model_uri, client = registry
    version = _checked_candidate(manager, run_id, model_uri, VALID_TAGS)
    assert str(client.get_model_version_by_alias(MODEL_NAME, CANDIDATE_ALIAS).version) == version

    with pytest.raises(GuardRefusedError, match="ROC-AUC"):
        manager.promote(version, guard=PromotionGuard(auc_suspicion_threshold=0.5))
    # Écart OOF / évaluation de VALID_TAGS : 0,005, au-dessus de la tolérance à 0,5 erreur-type
    with pytest.raises(GuardRefusedError, match="écart de coût") as refused:
        manager.promote(version, guard=PromotionGuard(cost_gap_se_multiplier=0.5))
    tags = client.get_model_version(MODEL_NAME, version).tags
    assert tags[VALIDATION_TAG] == "refusee"
    assert str(refused.value) == f"Promotion refusée : {tags[REFUSAL_REASON_TAG]}"
    assert "ROC-AUC" not in tags[REFUSAL_REASON_TAG]

    assert manager.promote(version) is None  # pas de champion précédent

    tags = client.get_model_version(MODEL_NAME, version).tags
    assert tags[VALIDATION_TAG] == "valide"
    assert REFUSAL_REASON_TAG not in tags and PREVIOUS_CHAMPION_TAG not in tags
    assert set(GUARD_PARAMETER_TAGS) <= set(tags) and tags["garde_champion_compare"] == "aucun"
    aliases = client.get_registered_model(MODEL_NAME).aliases
    assert str(aliases[CHAMPION_ALIAS]) == version and CANDIDATE_ALIAS not in aliases
    assert manager.champion_metrics() == metrics(version=version, auc=0.79)


@pytest.fixture
def champion_v1(registry):
    """Registre dont la version 1 (coût OOF 0.485) est déjà champion."""
    manager, run_id, model_uri, client = registry
    first = _checked_candidate(manager, run_id, model_uri, VALID_TAGS)
    manager.promote(first)
    return manager, client, first


def test_meilleure_version_remplace_le_champion(champion_v1) -> None:
    """La nouvelle version devient champion et garde le numéro de l'ancienne pour un retour arrière."""
    manager, client, first = champion_v1
    run_id, model_uri = _log_new_run_model()
    second = _checked_candidate(manager, run_id, model_uri, {**VALID_TAGS, "oof_cost_mean": "0.47"})

    previous = manager.promote(second)

    assert previous is not None and previous.version == first and previous.oof_cost_mean == 0.485
    aliases = client.get_registered_model(MODEL_NAME).aliases
    assert str(aliases[CHAMPION_ALIAS]) == second and CANDIDATE_ALIAS not in aliases
    tags = client.get_model_version(MODEL_NAME, second).tags
    assert tags[PREVIOUS_CHAMPION_TAG] == first and tags[VALIDATION_TAG] == "valide"
    assert PROMOTION_REASON_TAG not in tags  # mêmes données : aucune raison à consigner


def test_version_moins_bonne_refusee_et_champion_conserve(champion_v1) -> None:
    """Refus consigné sur la candidate, avec le champion comparé ; le champion reste servi."""
    manager, client, first = champion_v1
    run_id, model_uri = _log_new_run_model()
    second = _checked_candidate(manager, run_id, model_uri, {**VALID_TAGS, "oof_cost_mean": "0.50"})

    with pytest.raises(GuardRefusedError, match="supérieur à celui du champion"):
        manager.promote(second)

    aliases = client.get_registered_model(MODEL_NAME).aliases
    assert str(aliases[CHAMPION_ALIAS]) == first and str(aliases[CANDIDATE_ALIAS]) == second
    tags = client.get_model_version(MODEL_NAME, second).tags
    assert tags[VALIDATION_TAG] == "refusee" and PREVIOUS_CHAMPION_TAG not in tags
    assert f"champion (version {first})" in tags[REFUSAL_REASON_TAG]
    assert set(GUARD_PARAMETER_TAGS) <= set(tags) and tags["garde_champion_compare"] == first
    assert client.get_model_version(MODEL_NAME, first).tags[VALIDATION_TAG] == "valide"


def test_meme_partie_developpement_seul_ecart_de_donnees_neutralise(champion_v1) -> None:
    """Nouvelle version des données, même partie développement : la garde juge tout le reste.

    Sans l'attestation, l'écart de version des données est un motif de refus ; avec elle, le
    coût OOF est comparé à celui du champion et la raison de la promotion est consignée.
    """
    manager, client, first = champion_v1
    run_id, model_uri = _log_new_run_model()
    tags = {**VALID_TAGS, "data_version": "def", "oof_cost_mean": "0.50"}
    second = _checked_candidate(manager, run_id, model_uri, tags)

    with pytest.raises(GuardRefusedError, match="données différentes"):
        manager.promote(second)
    # Écart de données neutralisé : le coût OOF au-delà de la marge reste un motif de refus
    with pytest.raises(GuardRefusedError, match="supérieur à celui du champion") as refused:
        manager.promote(second, same_development_data=True)
    assert "données différentes" not in str(refused.value)
    assert PROMOTION_REASON_TAG not in client.get_model_version(MODEL_NAME, second).tags

    client.set_model_version_tag(MODEL_NAME, second, "oof_cost_mean", "0.47")
    previous = manager.promote(second, same_development_data=True)

    assert previous is not None and previous.version == first and previous.data_version == "abc"
    assert str(client.get_registered_model(MODEL_NAME).aliases[CHAMPION_ALIAS]) == second
    tags = client.get_model_version(MODEL_NAME, second).tags
    assert tags[VALIDATION_TAG] == "valide" and REFUSAL_REASON_TAG not in tags
    assert tags["garde_champion_compare"] == first
    assert float(tags["garde_limite_cout_oof"]) == pytest.approx(0.485 * (1 + COST_EQUIVALENCE_MARGIN))
    assert f"champion (version {first}, données abc)" in tags[PROMOTION_REASON_TAG]


def test_reexecution_sur_le_champion_en_place(champion_v1) -> None:
    """Champion refusé à la réexécution : verdict et paramètres intacts ; repromotion idempotente."""
    manager, client, first = champion_v1
    before = client.get_model_version(MODEL_NAME, first).tags
    manager.mark_candidate(first)

    with pytest.raises(GuardRefusedError, match="ROC-AUC"):
        manager.promote(first, guard=PromotionGuard(auc_suspicion_threshold=0.5))
    after = client.get_model_version(MODEL_NAME, first).tags
    assert after[VALIDATION_TAG] == "valide" and REFUSAL_REASON_TAG not in after
    assert {key: after[key] for key in GUARD_PARAMETER_TAGS} == {
        key: before[key] for key in GUARD_PARAMETER_TAGS
    }

    previous = manager.promote(first)

    assert previous is not None and previous.version == first
    aliases = client.get_registered_model(MODEL_NAME).aliases
    assert str(aliases[CHAMPION_ALIAS]) == first and CANDIDATE_ALIAS not in aliases
    assert PREVIOUS_CHAMPION_TAG not in client.get_model_version(MODEL_NAME, first).tags


def test_version_non_prete_ni_reutilisee_ni_designee_ni_promue(
    monkeypatch: pytest.MonkeyPatch, registry
) -> None:
    """Enregistrement inachevé : la version n'est ni réutilisée, ni candidate, ni champion."""
    manager, run_id, model_uri, client = registry
    version = _registered(manager, run_id, model_uri, VALID_TAGS)
    pending = _version_with_status(version, "PENDING_REGISTRATION", run_id)
    monkeypatch.setattr(client, "search_model_versions", lambda *args, **kwargs: [pending])
    monkeypatch.setattr(client, "get_model_version", lambda *args, **kwargs: pending)

    with pytest.raises(VersionNotReadyError, match="PENDING_REGISTRATION"):
        manager.find_version_for_run(run_id)
    with pytest.raises(VersionNotReadyError, match="PENDING_REGISTRATION"):
        manager.mark_candidate(version)
    assert CANDIDATE_ALIAS not in client.get_registered_model(MODEL_NAME).aliases

    # Alias posé hors du gestionnaire : la promotion contrôle à nouveau le statut
    client.set_registered_model_alias(MODEL_NAME, CANDIDATE_ALIAS, version)
    with pytest.raises(VersionNotReadyError, match="PENDING_REGISTRATION"):
        manager.promote(version)
    assert CHAMPION_ALIAS not in client.get_registered_model(MODEL_NAME).aliases


def test_run_id_malforme_refuse(registry) -> None:
    """Le run_id est inséré dans un filtre de recherche : apostrophe et texte libre interdits."""
    manager, *_ = registry
    with pytest.raises(ValueError, match="run_id"):
        manager.find_version_for_run("abc' or name = 'autre")


def test_gestionnaire_refuse_nom_invalide_ou_autre_registre(tmp_path: Path, registry) -> None:
    """Nom de modèle qui casserait les filtres, ou client sur un autre registre que MLflow : refus."""
    *_, client = registry
    with pytest.raises(ValueError, match="nom de modèle"):
        ModelRegistryManager(client, "modele'; drop")
    other = MlflowClient(registry_uri=f"sqlite:///{(tmp_path / 'autre.db').as_posix()}")
    with pytest.raises(ValueError, match="registre"):
        ModelRegistryManager(other, MODEL_NAME)
