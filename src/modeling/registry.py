"""Model Registry : enregistrement idempotent et promotion contrôlée du modèle de scoring.

Cycle de vie d'une version (MLflow 3.x : alias, les stages sont dépréciés depuis 2.9) :
1. enregistrement du modèle du run final ; relancer l'étape réutilise la version existante ;
2. alias ``candidate`` : version servie pour les contrôles du serving ;
3. tag ``serving_checked = true`` posé par le notebook 04 quand les contrôles du serving
   sont passés ;
4. alias ``champion`` et tag ``validation = valide``, seulement si la garde de promotion
   l'autorise ; l'alias ``candidate`` est alors retiré.

Le gestionnaire s'appuie sur ``mlflow.register_model``, qui résout les URI des modèles
journalisés (``models:/m-...``) : le client doit donc viser le même registre que MLflow.
"""

import math
import re
from dataclasses import dataclass

import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.entities.model_registry.model_version_status import ModelVersionStatus

from src.config import AUC_SUSPICION_THRESHOLD, MAX_OOF_HOLDOUT_COST_GAP

CANDIDATE_ALIAS = "candidate"
CHAMPION_ALIAS = "champion"
SERVING_CHECKED_TAG = "serving_checked"
# Tag de provenance copié du run final : le modèle vient-il d'un code non commité ?
CODE_MODIFIED_TAG = "code_non_commite"
# Tags numériques posés à l'enregistrement de la version, lus par la garde de promotion
METRIC_TAGS = ("holdout_roc_auc", "holdout_cost_mean", "oof_cost_mean", "baseline_cost_mean")
REQUIRED_TAGS = (*METRIC_TAGS, "data_version")
# Noms de modèles sans apostrophe ni espace : ils sont insérés dans les filtres de recherche MLflow
MODEL_NAME_PATTERN = re.compile(r"[\w.\-]+")


class PromotionRefusedError(RuntimeError):
    """Promotion refusée par la garde : le champion en place reste servi."""


@dataclass(frozen=True)
class VersionMetrics:
    """Mesures d'une version du registre, lues dans ses tags, utiles à la promotion.

    - ``oof_cost_mean`` : coût moyen sur les prédictions out-of-fold, l'estimation qui a servi
      à choisir le modèle et le seuil ; c'est elle qui compare deux versions ;
    - ``holdout_*`` : mesures sur le jeu d'évaluation, utilisées seulement comme contrôles ;
    - ``baseline_cost_mean`` : coût de la meilleure politique triviale (tout accepter ou tout
      refuser) sur le même jeu d'évaluation.
    """

    version: str
    holdout_roc_auc: float
    holdout_cost_mean: float
    oof_cost_mean: float
    baseline_cost_mean: float
    data_version: str
    serving_checked: bool
    code_modified: str | None = None  # "true", "false", "inconnu", ou None (tag absent)

    @classmethod
    def from_model_version(cls, model_version: ModelVersion) -> "VersionMetrics":
        """Lit les mesures dans les tags posés à l'enregistrement de la version."""
        tags = model_version.tags
        missing = [key for key in REQUIRED_TAGS if key not in tags]
        if missing:
            raise ValueError(
                f"Version {model_version.version} de {model_version.name} : tags manquants "
                f"{missing}, impossible d'évaluer la promotion"
            )
        values = {key: float(tags[key]) for key in METRIC_TAGS}
        # Une valeur NaN rendrait toutes les comparaisons de la garde fausses, donc la passerait
        not_finite = {key: value for key, value in values.items() if not math.isfinite(value)}
        if not_finite:
            raise ValueError(
                f"Version {model_version.version} de {model_version.name} : mesure non finie "
                f"{not_finite}, impossible d'évaluer la promotion"
            )
        return cls(
            version=str(model_version.version),
            data_version=tags["data_version"],
            serving_checked=tags.get(SERVING_CHECKED_TAG) == "true",
            code_modified=tags.get(CODE_MODIFIED_TAG),
            **values,
        )


@dataclass(frozen=True)
class PromotionGuard:
    """Règles qu'une version candidate doit respecter pour devenir champion.

    La garde ne sélectionne pas de modèle : le modèle et son seuil ont été choisis sur les
    prédictions out-of-fold. Contrôles sur la version seule : AUC non suspecte, serving
    validé, meilleure qu'une politique triviale, écart OOF / évaluation contenu, code
    commité. Face à un champion construit sur les mêmes données, la comparaison porte sur le
    coût OOF : le jeu d'évaluation n'oriente ainsi aucun choix entre versions et reste un
    contrôle.

    Limite : le coût OOF d'une nouvelle version est celui du gagnant de sa recherche, donc
    légèrement optimiste, et la comparaison n'a pas de marge de bruit. Elle protège contre une
    régression nette, pas contre une différence inférieure à la variation entre plis.
    """

    auc_suspicion_threshold: float = AUC_SUSPICION_THRESHOLD
    max_cost_gap: float = MAX_OOF_HOLDOUT_COST_GAP

    def refusals(self, candidate: VersionMetrics, champion: VersionMetrics | None) -> list[str]:
        """Renvoie les motifs de refus ; une liste vide autorise la promotion."""
        reasons = self._version_checks(candidate)
        # Pas de champion, ou version déjà champion : rien à comparer
        if champion is None or champion.version == candidate.version:
            return reasons
        if champion.data_version != candidate.data_version:
            reasons.append(
                f"données différentes du champion (version {champion.version}) : coûts non "
                "comparables, promotion à décider et à faire manuellement"
            )
        elif candidate.oof_cost_mean > champion.oof_cost_mean:
            reasons.append(
                f"coût moyen OOF {candidate.oof_cost_mean:.4f} supérieur à celui du "
                f"champion (version {champion.version}) : {champion.oof_cost_mean:.4f}"
            )
        return reasons

    def _version_checks(self, candidate: VersionMetrics) -> list[str]:
        """Contrôles qui ne dépendent que de la version candidate."""
        reasons: list[str] = []
        if candidate.holdout_roc_auc > self.auc_suspicion_threshold:
            reasons.append(
                f"ROC-AUC holdout {candidate.holdout_roc_auc:.4f} > {self.auc_suspicion_threshold} : "
                "rechercher une fuite de données avant toute promotion"
            )
        if not candidate.serving_checked:
            reasons.append(f"contrôles du serving non validés (tag {SERVING_CHECKED_TAG} absent)")
        if candidate.holdout_cost_mean >= candidate.baseline_cost_mean:
            reasons.append(
                f"coût moyen {candidate.holdout_cost_mean:.4f} non inférieur à celui de la "
                f"meilleure politique triviale ({candidate.baseline_cost_mean:.4f})"
            )
        if candidate.code_modified in ("true", "inconnu"):
            reasons.append(
                f"modèle issu d'un code non commité ou d'état inconnu ({CODE_MODIFIED_TAG} = "
                f"{candidate.code_modified}) : le commit enregistré ne le reproduit pas"
            )
        gap = abs(candidate.holdout_cost_mean - candidate.oof_cost_mean)
        if gap > self.max_cost_gap:
            reasons.append(
                f"écart de coût OOF / évaluation {gap:.4f} > {self.max_cost_gap} : instabilité "
                "ou fuite à expliquer avant toute promotion"
            )
        return reasons


class ModelRegistryManager:
    """Opérations du registre pour un modèle enregistré donné."""

    def __init__(self, client: MlflowClient, model_name: str) -> None:
        if not MODEL_NAME_PATTERN.fullmatch(model_name):
            raise ValueError(
                f"nom de modèle invalide : {model_name!r} (lettres, chiffres, point, tiret, tiret bas)"
            )
        # register_model passe par le registre global : refuser un client qui en vise un autre
        if client._registry_uri != mlflow.get_registry_uri():
            raise ValueError(
                f"Le client vise le registre {client._registry_uri}, MLflow vise "
                f"{mlflow.get_registry_uri()} : appeler mlflow.set_tracking_uri avant"
            )
        self.client = client
        self.model_name = model_name

    def find_version_for_run(self, run_id: str) -> ModelVersion | None:
        """Renvoie la plus ancienne version créée à partir de ce run, ou None.

        Lève une erreur si cette version n'est pas prête (enregistrement interrompu) : la
        réutiliser ferait échouer le chargement à chaque réexécution.
        """
        versions = self.client.search_model_versions(
            f"name = '{self.model_name}' and run_id = '{run_id}'"
        )
        if not versions:
            return None
        version = min(versions, key=lambda v: int(v.version))
        if version.status != ModelVersionStatus.to_string(ModelVersionStatus.READY):
            raise RuntimeError(
                f"Version {version.version} de {self.model_name} au statut {version.status} : "
                "la supprimer dans le registre avant de relancer l'enregistrement"
            )
        return version

    def register_run_model(
        self, run_id: str, model_uri: str, tags: dict[str, str]
    ) -> tuple[ModelVersion, bool]:
        """Enregistre le modèle du run, sauf s'il l'est déjà.

        Les tags sont posés dès la création de la version : une version n'existe jamais sans
        son seuil ni ses mesures. Une version réutilisée garde ses tags d'origine. Renvoie la
        version et un booléen qui vaut True si elle vient d'être créée.
        """
        existing = self.find_version_for_run(run_id)
        if existing is not None:
            return existing, False
        return mlflow.register_model(model_uri, self.model_name, tags=tags), True

    def champion_metrics(self) -> VersionMetrics | None:
        """Mesures de la version champion, ou None s'il n'y a pas encore de champion."""
        # Lecture des alias plutôt qu'une exception : MLflow 3.18 signale un alias absent par
        # INVALID_PARAMETER_VALUE, code trop général pour être intercepté sans masquer d'erreur.
        aliases = self.client.get_registered_model(self.model_name).aliases
        if CHAMPION_ALIAS not in aliases:
            return None
        champion = self.client.get_model_version(self.model_name, aliases[CHAMPION_ALIAS])
        return VersionMetrics.from_model_version(champion)

    def mark_candidate(self, version: str) -> None:
        """Désigne la version à contrôler par le serving, sans la promouvoir."""
        self.client.set_registered_model_alias(self.model_name, CANDIDATE_ALIAS, version)

    def mark_serving_checked(self, version: str) -> None:
        """Atteste que les contrôles du serving sont passés pour cette version."""
        self.client.set_model_version_tag(self.model_name, str(version), SERVING_CHECKED_TAG, "true")

    def promote(
        self, version: str, guard: PromotionGuard = PromotionGuard()
    ) -> VersionMetrics | None:
        """Fait de la version candidate le champion validé, si la garde l'autorise.

        Renvoie les mesures du champion précédent (None s'il n'y en avait pas). Le tag de
        validation est posé avant l'alias : un champion n'existe jamais sans lui.
        """
        aliases = self.client.get_registered_model(self.model_name).aliases
        # Les alias renvoient le numéro de version en entier : comparaison sous forme de texte
        if str(aliases.get(CANDIDATE_ALIAS)) != str(version):
            raise PromotionRefusedError(
                f"La version {version} ne porte pas l'alias {CANDIDATE_ALIAS} : "
                "elle n'a pas passé les contrôles du serving"
            )
        candidate = VersionMetrics.from_model_version(
            self.client.get_model_version(self.model_name, str(version))
        )
        previous = self.champion_metrics()
        refusals = guard.refusals(candidate, previous)
        if refusals:
            raise PromotionRefusedError("Promotion refusée : " + " ; ".join(refusals))
        self.client.set_model_version_tag(self.model_name, str(version), "validation", "valide")
        self.client.set_registered_model_alias(self.model_name, CHAMPION_ALIAS, str(version))
        self.client.delete_registered_model_alias(self.model_name, CANDIDATE_ALIAS)
        return previous
