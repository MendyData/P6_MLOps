"""Model Registry : enregistrement idempotent et promotion contrôlée du modèle de scoring.

Cycle de vie d'une version (MLflow 3.x : alias, les stages sont dépréciés depuis 2.9) :
1. enregistrement du modèle du run final ; relancer l'étape réutilise la version existante ;
2. alias ``candidate`` : version servie pour les contrôles du serving ;
3. tag ``serving_checked = true`` posé par le notebook 04 quand les contrôles du serving
   sont passés ;
4. alias ``champion`` et tag ``validation = valide``, seulement si la garde de promotion
   l'autorise ; l'alias ``candidate`` est alors retiré et le tag ``previous_champion``
   conserve le numéro du champion remplacé, pour un retour arrière. En cas de refus, la
   version reçoit ``validation = refusee`` et son motif (tag ``motif_refus``) ; le champion
   en place reste servi. Une promotion sur de nouvelles données de la même partie
   développement que le champion porte sa raison (tag ``motif_promotion``).

Seule une version au statut ``READY`` peut devenir candidate ou champion.

Le gestionnaire s'appuie sur ``mlflow.register_model``, qui résout les URI des modèles
journalisés (``models:/m-...``) : le client doit donc viser le même registre que MLflow.
"""

import math
import re
from dataclasses import dataclass, replace

import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion

from src.config import AUC_SUSPICION_THRESHOLD, COST_EQUIVALENCE_MARGIN, COST_GAP_SE_MULTIPLIER
from src.tracking import (
    CODE_MODIFIED_TAG,
    COMMITTED_CODE_STATE,
    COMMITTED_NOTEBOOK_STATE,
    NOTEBOOK_COMMITTED_TAG,
)

CANDIDATE_ALIAS = "candidate"
CHAMPION_ALIAS = "champion"
SERVING_CHECKED_TAG = "serving_checked"
VALIDATION_TAG = "validation"
# Verdicts de la garde inscrits dans le tag validation (« en_attente » est posé à l'enregistrement)
VALIDATION_ACCEPTED = "valide"
VALIDATION_REFUSED = "refusee"
# Motifs du dernier refus de la garde, texte identique à celui de PromotionRefusedError
REFUSAL_REASON_TAG = "motif_refus"
# Numéro de la version champion remplacée par une promotion : cible d'un retour arrière
PREVIOUS_CHAMPION_TAG = "previous_champion"
# Raison d'une promotion face à un champion entraîné sur une autre version des mêmes données
PROMOTION_REASON_TAG = "motif_promotion"
# Tags numériques posés à l'enregistrement de la version, lus par la garde de promotion
METRIC_TAGS = ("holdout_roc_auc", "holdout_cost_mean", "oof_cost_mean", "baseline_cost_mean")
# Coûts métier FN et FP du run : deux coûts OOF ne se comparent qu'à coûts identiques
COST_TAGS = ("cost_fn", "cost_fp")
NUMERIC_TAGS = (*METRIC_TAGS, *COST_TAGS)
REQUIRED_TAGS = (*NUMERIC_TAGS, "data_version")
# Tags de la tolérance de l'écart OOF / évaluation : écart-type du coût par demande (OOF) et
# effectifs des deux jeux. Facultatifs à la lecture (un champion enregistré avant eux reste
# lisible et comparable) ; absents sur une candidate, la garde refuse la promotion.
COST_SD_TAG = "oof_cost_sd"
COUNT_TAGS = ("n_train", "n_evaluation")
# Paramètres effectifs de la garde, consignés sur la version examinée (promue ou refusée)
GUARD_PARAMETER_TAGS = (
    "garde_seuil_auc",
    "garde_multiplicateur_erreur_type",
    "garde_tolerance_ecart",
    "garde_ecart_oof_evaluation",
    "garde_marge_equivalence",
    "garde_champion_compare",
    "garde_limite_cout_oof",
)
NOT_COMPUTABLE = "non calculable"
NO_CHAMPION = "aucun"
NOT_APPLICABLE = "sans objet"
# Noms de modèles sans apostrophe ni espace : ils sont insérés dans les filtres de recherche MLflow
MODEL_NAME_PATTERN = re.compile(r"[\w.\-]+")
# Identifiant de run MLflow (uuid4 en hexadécimal) : lui aussi inséré dans un filtre de recherche
RUN_ID_PATTERN = re.compile(r"[0-9a-f]{32}")


# Statut d'une version de modèle prête à être chargée (libellé du registre MLflow)
READY_STATUS = "READY"


class PromotionRefusedError(RuntimeError):
    """Promotion refusée (garde ou prérequis non remplis) : le champion en place reste servi."""


class GuardRefusedError(PromotionRefusedError):
    """Verdict de la garde, consigné sur la version : résultat attendu, non une anomalie.

    Un prérequis non rempli (alias ``candidate`` absent) lève PromotionRefusedError seule :
    intercepter cette sous-classe ne masque pas une étape manquante du processus.
    """


class VersionNotReadyError(RuntimeError):
    """Version du registre dont l'enregistrement n'est pas terminé (statut autre que READY)."""


@dataclass(frozen=True)
class VersionMetrics:
    """Mesures d'une version du registre, lues dans ses tags, utiles à la promotion.

    - ``oof_cost_mean`` : coût moyen sur les prédictions out-of-fold, l'estimation qui a servi
      à choisir le modèle et le seuil ; c'est elle qui compare deux versions ;
    - ``holdout_*`` : mesures sur le jeu d'évaluation, utilisées seulement comme contrôles ;
    - ``baseline_cost_mean`` : coût de la meilleure politique triviale (tout accepter ou tout
      refuser) sur le même jeu d'évaluation ;
    - ``cost_fn`` et ``cost_fp`` : coûts métier avec lesquels les coûts moyens ont été calculés ;
    - ``oof_cost_sd``, ``n_train`` et ``n_evaluation`` : écart-type du coût par demande et
      effectifs, qui fixent la tolérance de l'écart OOF / évaluation (None si tag absent).
    """

    version: str
    holdout_roc_auc: float
    holdout_cost_mean: float
    oof_cost_mean: float
    baseline_cost_mean: float
    data_version: str
    cost_fn: float
    cost_fp: float
    serving_checked: bool
    code_modified: str | None = None  # "true", "false", "inconnu", ou None (tag absent)
    notebook_committed: str | None = None  # "true", "false", "inconnu", ou None (tag absent)
    oof_cost_sd: float | None = None
    n_train: int | None = None
    n_evaluation: int | None = None

    @classmethod
    def from_model_version(cls, model_version: ModelVersion) -> "VersionMetrics":
        """Lit les mesures dans les tags posés à l'enregistrement de la version."""
        tags = model_version.tags
        label = f"Version {model_version.version} de {model_version.name}"
        missing = [key for key in REQUIRED_TAGS if key not in tags]
        if missing:
            raise ValueError(f"{label} : tags manquants {missing}, impossible d'évaluer la promotion")
        values = {key: cls._numeric_tag(tags, key, label) for key in NUMERIC_TAGS}
        # Une valeur NaN rendrait toutes les comparaisons de la garde fausses, donc la passerait
        not_finite = {key: value for key, value in values.items() if not math.isfinite(value)}
        if not_finite:
            raise ValueError(f"{label} : mesure non finie {not_finite}, impossible d'évaluer la promotion")
        n_train, n_evaluation = (cls._count_tag(tags, key, label) for key in COUNT_TAGS)
        return cls(
            version=str(model_version.version),
            data_version=tags["data_version"],
            serving_checked=tags.get(SERVING_CHECKED_TAG) == "true",
            code_modified=tags.get(CODE_MODIFIED_TAG),
            notebook_committed=tags.get(NOTEBOOK_COMMITTED_TAG),
            oof_cost_sd=cls._cost_sd_tag(tags, label),
            n_train=n_train,
            n_evaluation=n_evaluation,
            **values,
        )

    @staticmethod
    def _numeric_tag(tags: dict[str, str], key: str, label: str) -> float:
        """Mesure obligatoire lue comme nombre ; illisible : ValueError qui nomme le tag."""
        try:
            return float(tags[key])
        except ValueError:
            raise ValueError(f"{label} : tag {key} illisible ({tags[key]!r}, nombre attendu)") from None

    @staticmethod
    def _cost_sd_tag(tags: dict[str, str], label: str) -> float | None:
        """Écart-type du coût par demande : None si absent, sinon nombre fini et positif ou nul."""
        if COST_SD_TAG not in tags:
            return None
        try:
            value = float(tags[COST_SD_TAG])
        except ValueError:
            value = math.nan
        if not (math.isfinite(value) and value >= 0):
            raise ValueError(
                f"{label} : tag {COST_SD_TAG} invalide ({tags[COST_SD_TAG]!r}, nombre fini >= 0 attendu)"
            )
        return value

    @staticmethod
    def _count_tag(tags: dict[str, str], key: str, label: str) -> int | None:
        """Effectif d'un jeu : None si absent, sinon entier strictement positif écrit sans décimale."""
        if key not in tags:
            return None
        # Chiffres seuls, sans zéro de tête : int() accepterait aussi « 1_000 », « +5 » ou des
        # espaces, écritures qu'aucun notebook du projet ne produit
        if not re.fullmatch(r"[1-9][0-9]*", tags[key]):
            raise ValueError(f"{label} : tag {key} invalide ({tags[key]!r}, entier >= 1 attendu)")
        return int(tags[key])


@dataclass(frozen=True)
class PromotionGuard:
    """Règles qu'une version candidate doit respecter pour devenir champion.

    La garde ne sélectionne pas de modèle : le modèle et son seuil ont été choisis sur les
    prédictions out-of-fold. Contrôles sur la version seule : AUC non suspecte, serving
    validé, meilleure qu'une politique triviale, écart OOF / évaluation contenu, code et
    notebook commités attestés par les tags de provenance. Face au champion en place, des données ou des coûts
    métier différents sont un motif de refus (promotion à décider manuellement) ; à données et
    coûts identiques, la comparaison porte sur le coût OOF : le jeu d'évaluation n'oriente
    ainsi aucun choix entre versions et reste un contrôle.

    Comparaison de non-infériorité : la candidate n'est refusée que si son coût OOF dépasse
    celui du champion de plus de la marge d'équivalence pratique (``cost_margin``, relative au
    coût du champion), fixée avant toute expérience. Un écart plus petit est jugé sans portée
    métier, et refuser sur ce motif garderait en service un modèle plus ancien sans raison.
    La marge ne dépend pas de la candidate : une version plus instable n'obtient pas une
    tolérance plus large. Une comparaison appariée pli par pli n'est pas possible ici : les
    versions ne conservent pas leurs coûts par pli.

    Limite : la référence est le champion en place. Des promotions successives, chacune dans
    la marge, peuvent donc dégrader le coût de proche en proche ; le tag ``previous_champion``
    et l'historique des versions permettent de le voir, et chaque promotion reste lancée par
    une personne depuis le notebook 04.

    Tolérance de l'écart OOF / évaluation (ADR-0009) : ``cost_gap_se_multiplier`` erreurs-
    types de la différence entre deux coûts moyens, soit multiplicateur x écart-type du coût
    par demande x racine(1/n_train + 1/n_évaluation). Elle s'élargit sur de petits jeux, où un
    écart important reste dans le bruit, et se resserre sur de grands jeux. Les deux coûts ne
    sont pas indépendants (seuil choisi sur l'OOF, holdout tiré de la même population) :
    cette tolérance est un ordre de grandeur pour repérer une anomalie, pas un test statistique.
    """

    auc_suspicion_threshold: float = AUC_SUSPICION_THRESHOLD
    cost_gap_se_multiplier: float = COST_GAP_SE_MULTIPLIER
    cost_margin: float = COST_EQUIVALENCE_MARGIN

    def __post_init__(self) -> None:
        """Refuse une marge ou un multiplicateur qui rendrait la garde absurde."""
        # Marge négative : comparaison plus stricte qu'une égalité ; non finie : sans effet
        if not (math.isfinite(self.cost_margin) and self.cost_margin >= 0):
            raise ValueError(f"Marge de coût invalide : {self.cost_margin} (nombre fini >= 0 attendu)")
        # Multiplicateur nul ou négatif : tout écart refusé ; non fini : aucun écart refusé
        if not (math.isfinite(self.cost_gap_se_multiplier) and self.cost_gap_se_multiplier > 0):
            raise ValueError(
                f"Multiplicateur d'erreur-type invalide : {self.cost_gap_se_multiplier} "
                "(nombre fini > 0 attendu)"
            )

    def gap_tolerance(self, candidate: VersionMetrics) -> float | None:
        """Écart OOF / évaluation toléré pour cette version, ou None si ses tags manquent."""
        if candidate.oof_cost_sd is None or candidate.n_train is None or candidate.n_evaluation is None:
            return None
        standard_error = candidate.oof_cost_sd * math.sqrt(1 / candidate.n_train + 1 / candidate.n_evaluation)
        return self.cost_gap_se_multiplier * standard_error

    def parameters(self, candidate: VersionMetrics, champion: VersionMetrics | None) -> dict[str, str]:
        """Valeurs effectives de la garde pour cette décision, à consigner sur la version.

        Elles permettent de relire une décision sans recalculer : seuil d'AUC, tolérance et
        écart observé, marge, champion comparé et limite de coût OOF qui en découle.
        """
        tolerance = self.gap_tolerance(candidate)
        limit, _ = self._comparison(candidate, champion)
        rival = self._compared_champion(candidate, champion)
        compared = NO_CHAMPION if rival is None else rival.version
        return {
            "garde_seuil_auc": str(self.auc_suspicion_threshold),
            "garde_multiplicateur_erreur_type": f"{self.cost_gap_se_multiplier:g}",
            "garde_tolerance_ecart": NOT_COMPUTABLE if tolerance is None else str(tolerance),
            "garde_ecart_oof_evaluation": str(self._cost_gap(candidate)),
            "garde_marge_equivalence": str(self.cost_margin),
            "garde_champion_compare": compared,
            "garde_limite_cout_oof": NOT_APPLICABLE if limit is None else str(limit),
        }

    @staticmethod
    def _cost_gap(candidate: VersionMetrics) -> float:
        """Écart absolu entre le coût moyen du jeu d'évaluation et le coût moyen OOF."""
        return abs(candidate.holdout_cost_mean - candidate.oof_cost_mean)

    @staticmethod
    def _compared_champion(
        candidate: VersionMetrics, champion: VersionMetrics | None
    ) -> VersionMetrics | None:
        """Champion face auquel juger la candidate, ou None : pas de champion, ou version déjà champion."""
        if champion is None or champion.version == candidate.version:
            return None
        return champion

    def _comparison(
        self, candidate: VersionMetrics, champion: VersionMetrics | None
    ) -> tuple[float | None, list[str]]:
        """Comparaison au champion : limite de coût OOF et motifs de refus qui en découlent.

        Seul endroit qui décide de la comparabilité. La limite est le coût OOF au-delà duquel la
        candidate est refusée ; elle vaut None s'il n'y a rien à comparer (pas de champion,
        version déjà champion : aucun motif) ou si les versions ne sont pas comparables (données
        ou coûts métier différents : un motif pour chaque différence, promotion manuelle).
        """
        rival = self._compared_champion(candidate, champion)
        if rival is None:
            return None, []
        reasons: list[str] = []
        if rival.data_version != candidate.data_version:
            reasons.append(
                f"données différentes du champion (version {rival.version}) : coûts non "
                "comparables, promotion à décider et à faire manuellement"
            )
        if (candidate.cost_fn, candidate.cost_fp) != (rival.cost_fn, rival.cost_fp):
            reasons.append(
                f"coûts métier différents du champion (version {rival.version}) : FN / FP "
                f"{candidate.cost_fn:g} / {candidate.cost_fp:g} contre {rival.cost_fn:g} / "
                f"{rival.cost_fp:g}, coûts OOF non comparables, promotion à décider et à "
                "faire manuellement"
            )
        if reasons:
            return None, reasons
        limit = rival.oof_cost_mean * (1 + self.cost_margin)
        if candidate.oof_cost_mean > limit:
            reasons.append(
                f"coût moyen OOF {candidate.oof_cost_mean:.4f} supérieur à celui du "
                f"champion (version {rival.version}) : {rival.oof_cost_mean:.4f}, au-delà "
                f"de la marge d'équivalence de {self.cost_margin:.1%} (limite {limit:.4f})"
            )
        return limit, reasons

    def refusals(self, candidate: VersionMetrics, champion: VersionMetrics | None) -> list[str]:
        """Renvoie les motifs de refus ; une liste vide autorise la promotion.

        Contrôles de la version seule d'abord, puis motifs de la comparaison au champion.
        """
        _, comparison_reasons = self._comparison(candidate, champion)
        return self._version_checks(candidate) + comparison_reasons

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
        # Liste blanche : seule l'attestation explicite d'un code commité est acceptée
        if candidate.code_modified != COMMITTED_CODE_STATE:
            state = "absent" if candidate.code_modified is None else f"= '{candidate.code_modified}'"
            reasons.append(
                f"modèle issu d'un code non commité ou de provenance non attestée "
                f"(tag {CODE_MODIFIED_TAG} {state}) : rien ne garantit que le commit enregistré "
                "le reproduise"
            )
        # Même règle pour le notebook d'entraînement, exclu du statut git du code
        if candidate.notebook_committed != COMMITTED_NOTEBOOK_STATE:
            state = (
                "absent" if candidate.notebook_committed is None else f"= '{candidate.notebook_committed}'"
            )
            reasons.append(
                f"modèle issu d'un notebook non commité ou de provenance non attestée "
                f"(tag {NOTEBOOK_COMMITTED_TAG} {state}) : rien ne garantit que le commit "
                "enregistré le reproduise"
            )
        reasons.extend(self._gap_check(candidate))
        return reasons

    def _gap_check(self, candidate: VersionMetrics) -> list[str]:
        """Motif de refus lié à l'écart OOF / évaluation (tolérance non calculable comprise)."""
        tolerance = self.gap_tolerance(candidate)
        if tolerance is None:
            absent = [
                key
                for key, value in zip(
                    (COST_SD_TAG, *COUNT_TAGS),
                    (candidate.oof_cost_sd, candidate.n_train, candidate.n_evaluation),
                    strict=True,
                )
                if value is None
            ]
            return [
                f"tolérance de l'écart de coût OOF / évaluation non calculable (tags absents : "
                f"{', '.join(absent)}) : enregistrer la version avec ces tags"
            ]
        gap = self._cost_gap(candidate)
        if gap > tolerance:
            return [
                f"écart de coût OOF / évaluation {gap:.4f} > tolérance {tolerance:.4f} "
                f"({self.cost_gap_se_multiplier:g} erreurs-types) : instabilité ou fuite à "
                "expliquer avant toute promotion"
            ]
        return []


class ModelRegistryManager:
    """Opérations du registre pour un modèle enregistré donné."""

    def __init__(self, client: MlflowClient, model_name: str) -> None:
        """Vérifie le nom du modèle et que le client vise le registre global de MLflow."""
        if not MODEL_NAME_PATTERN.fullmatch(model_name):
            raise ValueError(
                f"nom de modèle invalide : {model_name!r} (lettres, chiffres, point, tiret, tiret bas)"
            )
        # mlflow.register_model écrit dans le registre global : un client qui en viserait un autre
        # lirait ailleurs que là où le gestionnaire enregistre. MLflow 3.18 n'expose pas l'URI du
        # registre d'un client, d'où la lecture de l'attribut privé ; s'il est renommé, l'accès
        # lève AttributeError et les tests qui créent un gestionnaire échouent.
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
        if not RUN_ID_PATTERN.fullmatch(run_id):
            raise ValueError(f"run_id invalide : {run_id!r} (32 caractères hexadécimaux attendus)")
        versions = self.client.search_model_versions(f"name = '{self.model_name}' and run_id = '{run_id}'")
        if not versions:
            return None
        version = min(versions, key=lambda v: int(v.version))
        self._ensure_ready(version, "la supprimer dans le registre avant de relancer l'enregistrement")
        return version

    def _ensure_ready(self, model_version: ModelVersion, action: str) -> None:
        """Lève VersionNotReadyError si la version n'est pas au statut READY."""
        if model_version.status != READY_STATUS:
            raise VersionNotReadyError(
                f"Version {model_version.version} de {self.model_name} au statut "
                f"{model_version.status} : {action}"
            )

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
        """Désigne la version à contrôler par le serving, sans la promouvoir.

        Refuse une version dont l'enregistrement n'est pas terminé : elle ne pourrait pas
        être chargée par le serving.
        """
        model_version = self.client.get_model_version(self.model_name, str(version))
        self._ensure_ready(model_version, "impossible de la désigner candidate")
        self.client.set_registered_model_alias(self.model_name, CANDIDATE_ALIAS, version)

    def mark_serving_checked(self, version: str) -> None:
        """Atteste que les contrôles du serving sont passés pour cette version."""
        self.client.set_model_version_tag(self.model_name, str(version), SERVING_CHECKED_TAG, "true")

    def _record_refusal(self, version: str, reason: str) -> None:
        """Consigne le refus de la garde sur la version, qui resterait sinon « en_attente ».

        Le motif est posé avant le verdict : une version refusée n'existe jamais sans son motif.
        """
        self.client.set_model_version_tag(self.model_name, version, REFUSAL_REASON_TAG, reason)
        self.client.set_model_version_tag(self.model_name, version, VALIDATION_TAG, VALIDATION_REFUSED)

    def _record_guard_parameters(self, version: str, parameters: dict[str, str]) -> None:
        """Consigne sur la version les paramètres effectifs de la garde qui l'a jugée."""
        for key, value in parameters.items():
            self.client.set_model_version_tag(self.model_name, version, key, value)

    def promote(
        self, version: str, guard: PromotionGuard = PromotionGuard(), same_development_data: bool = False
    ) -> VersionMetrics | None:
        """Fait de la version candidate le champion validé, si la garde l'autorise.

        Renvoie les mesures du champion précédent (None s'il n'y en avait pas ; la version
        elle-même si elle était déjà champion). Le tag de validation est posé avant l'alias :
        un champion n'existe jamais sans lui. Seule une version au statut READY est promue.

        Refus de la garde (GuardRefusedError) : la version reçoit ``validation = refusee`` et le
        tag ``motif_refus`` (texte de l'exception, remplacé à chaque refus), sauf si elle est déjà
        champion ; l'alias ``candidate`` reste sur elle et le champion en place n'est pas modifié.
        Une promotion réussie retire ce motif et passe ``validation`` à ``valide``. Dans les deux
        cas, les paramètres effectifs de la garde (``GUARD_PARAMETER_TAGS``) sont posés avant le
        verdict ; une version déjà champion garde ceux de sa promotion.

        Quand la promotion remplace un autre champion, la nouvelle version reçoit le tag
        ``previous_champion`` avec le numéro de l'ancienne. Retour arrière : réattribuer
        l'alias ``champion`` à cette version, par exemple
        ``client.set_registered_model_alias(nom, "champion", tags["previous_champion"])`` ;
        le serving qui charge ``models:/<nom>@champion`` sert l'ancienne version dès son
        prochain chargement. L'alias ne suffit que si les deux versions attendent les mêmes
        variables ; sinon, calculer aussi les variables avec le code de préparation du commit de
        l'ancienne version (tag ``git_commit``), sans quoi elle refuse les demandes en nommant les
        variables manquantes. Le tag ``validation`` de la version retirée reste en place :
        consigner la raison du retour arrière dans un tag ou la description de cette version.

        ``same_development_data`` atteste que les données d'entraînement de la version sont la
        même partie développement que celles du champion (mêmes demandes, même ordre, même
        cible, donc mêmes plis), seule l'empreinte du fichier ayant changé : vérification faite
        par le notebook 04 avant l'appel. La garde, inchangée, juge alors la version face au
        champion copié avec la version des données de la candidate ; tous ses autres contrôles,
        comparaison des coûts OOF comprise, s'appliquent. Une promotion ainsi obtenue reçoit le
        tag ``motif_promotion``, posé avant l'alias.
        """
        aliases = self.client.get_registered_model(self.model_name).aliases
        # Les alias renvoient le numéro de version en entier : comparaison sous forme de texte
        if str(aliases.get(CANDIDATE_ALIAS)) != str(version):
            raise PromotionRefusedError(
                f"La version {version} ne porte pas l'alias {CANDIDATE_ALIAS} : "
                "elle n'a pas passé les contrôles du serving"
            )
        model_version = self.client.get_model_version(self.model_name, str(version))
        self._ensure_ready(model_version, "impossible de la promouvoir")
        candidate = VersionMetrics.from_model_version(model_version)
        previous = self.champion_metrics()
        # Même partie développement attestée : seul l'écart de version des données est neutralisé
        compared = previous
        if same_development_data and previous is not None and previous.data_version != candidate.data_version:
            compared = replace(previous, data_version=candidate.data_version)
        refusals = guard.refusals(candidate, compared)
        # Le champion en place garde le verdict et les paramètres de sa promotion
        already_champion = previous is not None and previous.version == candidate.version
        if not already_champion:
            self._record_guard_parameters(str(version), guard.parameters(candidate, compared))
        if refusals:
            reason = " ; ".join(refusals)
            if not already_champion:
                self._record_refusal(str(version), reason)
            raise GuardRefusedError(f"Promotion refusée : {reason}")
        # Version refusée auparavant : son motif ne décrit plus son état
        if REFUSAL_REASON_TAG in model_version.tags:
            self.client.delete_model_version_tag(self.model_name, str(version), REFUSAL_REASON_TAG)
        self.client.set_model_version_tag(self.model_name, str(version), VALIDATION_TAG, VALIDATION_ACCEPTED)
        if previous is not None and not already_champion:
            self.client.set_model_version_tag(
                self.model_name, str(version), PREVIOUS_CHAMPION_TAG, previous.version
            )
            if compared is not previous:  # écart de version des données neutralisé
                promotion_reason = (
                    f"données {candidate.data_version} de la même partie développement que le champion "
                    f"(version {previous.version}, données {previous.data_version}), vérifiée par le "
                    "notebook 04 : garde appliquée sans l'écart de version des données"
                )
                self.client.set_model_version_tag(
                    self.model_name, str(version), PROMOTION_REASON_TAG, promotion_reason
                )
        self.client.set_registered_model_alias(self.model_name, CHAMPION_ALIAS, str(version))
        self.client.delete_registered_model_alias(self.model_name, CANDIDATE_ALIAS)
        return previous
