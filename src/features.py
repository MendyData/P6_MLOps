"""Construction du jeu de modélisation : une ligne par demande (SK_ID_CURR).

Chaque méthode de TableFeatures traite une table brute et renvoie un DataFrame indexé par
SK_ID_CURR ; FeatureBuilder assemble les tables.
Les décisions appliquées ici sont celles documentées dans le notebook 01 (fiches de
décision) ; leur apport est mesuré dans le notebook 03.

Principes :
- aucune méthode de construction n'utilise TARGET : les agrégats sont calculés à partir des
  seules tables d'historique, ils peuvent donc être calculés avant la séparation train /
  holdout sans fuite (aucun paramètre n'est appris sur les données) ; seule la mesure de
  contrôle TableFeatures.univariate_auc reçoit la cible ;
- chaque agrégat a une définition explicite (docstring ou commentaire) ;
- les jointures sont contrôlées (validate="one_to_one") ;
- les types numériques d'origine (float64 / int64) sont conservés.

Usage :

    from src.features import FeatureBuilder
    train, test = FeatureBuilder(RAW_DATA_DIR).build()
"""

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Code utilisé par Home Credit pour une date « non applicable » (environ 1 000 ans)
DAYS_SENTINEL = 365243

# Taux d'effort (annuité / revenu) en dessous duquel le revenu est jugé incohérent.
# Seul le dossier à 117 M est concerné (0,02 % ; le suivant est à 0,33 %) : voir 01, 4.3.
MIN_EFFORT_RATE = 0.001

# Statuts de retard de bureau_balance (1 : 1-30 jours ... 5 : plus de 120 jours)
LATE_STATUSES = ["1", "2", "3", "4", "5"]

# Types de crédit externes suivis individuellement (les autres sont trop rares : 01, 8.1)
BUREAU_CREDIT_TYPES = {
    "Consumer credit": "CONSUMER",
    "Credit card": "CARD",
    "Car loan": "CAR",
    "Mortgage": "MORTGAGE",
    "Microloan": "MICROLOAN",
}

# Statuts d'une échéance à la date de la demande, dans l'ordre où ils sont attribués
# (instalment_status) ; le dernier est la valeur par défaut.
INSTALMENT_STATUSES = ["non_echue", "sans_paiement", "partielle", "en_retard", "a_temps"]

# Écart toléré entre montant dû et montant payé : 1 centime. Additionner plusieurs paiements
# en nombres flottants laisse des écarts de l'ordre de 1e-10, qui ne sont pas des impayés
# (69 372 échéances concernées : notebook 02, partie 1).
AMOUNT_TOLERANCE = 0.01

# Fenêtre de récence pour les échéances (seule table où la récence est discriminante : 01, 8.4)
RECENT_DAYS = 365

# Indicateur de présence et compteurs mis à 0 en l'absence d'historique (01, 8.7)
HISTORY_TABLES = {
    "BUREAU": ["BUREAU_COUNT", "ACTIVE_COUNT", "CLOSED_COUNT", "BB_MONTHS_COUNT"],
    "PREV": ["PREV_COUNT"],
    "INST": ["INST_COUNT", "INST_UNPAID_COUNT"],
    "POS": ["POS_MONTHS_COUNT"],
    "CC": ["CC_MONTHS_COUNT"],
}

# Nombre maximal d'identifiants cités dans un message d'erreur de cardinalité
MAX_IDS_IN_MESSAGE = 10


class TableFeatures:
    """Agrégats de chaque table brute : un DataFrame indexé par SK_ID_CURR par table.

    Méthodes statiques sans état : aucun agrégat n'utilise TARGET ni n'apprend de paramètre ;
    seule univariate_auc, mesure de contrôle et non variable du modèle, reçoit la cible.
    """

    @staticmethod
    def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
        """Ratio num / den, NaN quand le dénominateur est nul (ratio non défini)."""
        return num / den.replace(0, np.nan)

    # ---------------------------------------------------------------------------
    # Table principale
    # ---------------------------------------------------------------------------
    @staticmethod
    def application(app: pd.DataFrame) -> pd.DataFrame:
        """Nettoyage de application_{train|test} et variables métier.

        Nettoyage (fiches du notebook 01) :
        - DAYS_EMPLOYED = 365243 -> NaN, avec l'indicateur DAYS_EMPLOYED_ANOM (4.1) ;
        - CODE_GENDER = XNA et NAME_FAMILY_STATUS = Unknown -> NaN (4.2) ;
        - revenu incohérent (taux d'effort < MIN_EFFORT_RATE) -> NaN (4.3).

        Variables métier (partie 7 du notebook 01) :
        - CREDIT_INCOME_RATIO  = AMT_CREDIT / AMT_INCOME_TOTAL
        - ANNUITY_INCOME_RATIO = AMT_ANNUITY / AMT_INCOME_TOTAL
        - ANNUITY_CREDIT_RATIO = AMT_ANNUITY / AMT_CREDIT
        - GOODS_CREDIT_RATIO   = AMT_GOODS_PRICE / AMT_CREDIT
        - INCOME_PER_PERSON    = AMT_INCOME_TOTAL / CNT_FAM_MEMBERS
        - EXT_SOURCE_MEAN      = moyenne des EXT_SOURCE_1..3 renseignés
        - EXT_SOURCE_COUNT     = nombre de EXT_SOURCE renseignés (0 à 3)
        """
        df = app.copy()

        # Codes spéciaux et valeurs « inconnu » déguisées
        df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == DAYS_SENTINEL).astype("int64")
        df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(DAYS_SENTINEL, np.nan)
        df["CODE_GENDER"] = df["CODE_GENDER"].replace("XNA", np.nan)
        df["NAME_FAMILY_STATUS"] = df["NAME_FAMILY_STATUS"].replace("Unknown", np.nan)

        # Revenu incohérent avec l'échéance : remplacé par NaN (hypothèse H3, non démontrée)
        effort = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
        df.loc[effort < MIN_EFFORT_RATE, "AMT_INCOME_TOTAL"] = np.nan

        # Variables métier
        df["CREDIT_INCOME_RATIO"] = TableFeatures._safe_ratio(df["AMT_CREDIT"], df["AMT_INCOME_TOTAL"])
        df["ANNUITY_INCOME_RATIO"] = TableFeatures._safe_ratio(df["AMT_ANNUITY"], df["AMT_INCOME_TOTAL"])
        df["ANNUITY_CREDIT_RATIO"] = TableFeatures._safe_ratio(df["AMT_ANNUITY"], df["AMT_CREDIT"])
        df["GOODS_CREDIT_RATIO"] = TableFeatures._safe_ratio(df["AMT_GOODS_PRICE"], df["AMT_CREDIT"])
        df["INCOME_PER_PERSON"] = TableFeatures._safe_ratio(df["AMT_INCOME_TOTAL"], df["CNT_FAM_MEMBERS"])

        ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
        df["EXT_SOURCE_MEAN"] = ext.mean(axis=1)  # NaN ignorés ; NaN si aucun score
        df["EXT_SOURCE_COUNT"] = ext.notna().sum(axis=1)

        return df.set_index("SK_ID_CURR")

    # ---------------------------------------------------------------------------
    # Crédits externes : bureau et bureau_balance
    # ---------------------------------------------------------------------------
    @staticmethod
    def bureau_status_aggregates(bureau: pd.DataFrame, prefix: str) -> pd.DataFrame:
        """Agrégats d'un sous-ensemble de crédits externes (actifs ou clôturés), par client.

        - {prefix}COUNT           : nombre de crédits
        - {prefix}AGE_DAYS_MAX    : jours écoulés depuis l'octroi du plus ancien crédit
        - {prefix}AGE_DAYS_MIN    : jours écoulés depuis l'octroi du plus récent crédit
        - {prefix}CREDIT_SUM      : somme des montants accordés (devise 1)
        - {prefix}DEBT_SUM        : somme des dettes restantes (devise 1)
        - {prefix}DEBT_RATIO      : DEBT_SUM / CREDIT_SUM (part restant due)
        - {prefix}OVERDUE_SUM     : somme des montants en retard (devise 1)
        - {prefix}DAY_OVERDUE_MAX : retard en cours maximal, en jours
        - {prefix}PROLONG_SUM     : nombre total de prolongations
        """
        # Les montants ne sont additionnés que dans la devise 1 (99,9 % des crédits, 01, 8.1)
        in_main_currency = bureau["CREDIT_CURRENCY"] == "currency 1"
        work = bureau.assign(
            age_days=-bureau["DAYS_CREDIT"],
            credit=bureau["AMT_CREDIT_SUM"].where(in_main_currency),
            debt=bureau["AMT_CREDIT_SUM_DEBT"].where(in_main_currency),
            overdue=bureau["AMT_CREDIT_SUM_OVERDUE"].where(in_main_currency),
        )
        grouped = work.groupby("SK_ID_CURR")
        agg = grouped.agg(
            COUNT=("SK_ID_BUREAU", "size"),
            AGE_DAYS_MAX=("age_days", "max"),
            AGE_DAYS_MIN=("age_days", "min"),
            DAY_OVERDUE_MAX=("CREDIT_DAY_OVERDUE", "max"),
            PROLONG_SUM=("CNT_CREDIT_PROLONG", "sum"),
        )
        # min_count=1 : une somme sans aucun montant renseigné reste NaN (inconnue), pas 0
        sums = grouped[["credit", "debt", "overdue"]].sum(min_count=1)
        agg["CREDIT_SUM"] = sums["credit"]
        agg["DEBT_SUM"] = sums["debt"]
        agg["OVERDUE_SUM"] = sums["overdue"]
        agg["DEBT_RATIO"] = TableFeatures._safe_ratio(agg["DEBT_SUM"], agg["CREDIT_SUM"])
        return agg.add_prefix(prefix)

    @staticmethod
    def bureau(bureau: pd.DataFrame, bureau_balance: pd.DataFrame) -> pd.DataFrame:
        """Agrégats des crédits déclarés par les autres établissements, par client.

        Tous crédits :
        - BUREAU_COUNT, BUREAU_ACTIVE_SHARE (part de crédits actifs)
        - BUREAU_HAS_<TYPE> : détient au moins un crédit du type (BUREAU_CREDIT_TYPES)
        Crédits actifs (ACTIVE_) et clôturés (CLOSED_) : voir bureau_status_aggregates
        (sans les colonnes de retard et de dette pour les clôturés, retirées : voir plus bas).
        Historique mensuel (bureau_balance, relié par SK_ID_BUREAU) :
        - BB_MONTHS_COUNT     : nombre de mois observés, tous crédits confondus
        - BB_LATE_SHARE       : mois en retard (statut 1 à 5) / mois observés
        - BB_WORST_STATUS     : pire statut de retard observé (0 à 5)

        Les crédits mis à jour après la demande (DAYS_CREDIT_UPDATE > 0, 17 crédits) sont
        exclus : leur statut et leur dette peuvent refléter une situation postérieure à la
        décision, donc indisponible au moment de celle-ci. Les crédits sans date de mise à jour
        sont exclus aussi, par prudence (leur postériorité ne peut pas être écartée), et leur
        nombre est signalé par un avertissement quand il n'est pas nul.
        """
        update = bureau["DAYS_CREDIT_UPDATE"]
        missing_update = int(update.isna().sum())
        if missing_update:
            warnings.warn(
                f"bureau : {missing_update} crédit(s) sans date de mise à jour (DAYS_CREDIT_UPDATE) "
                "exclu(s) par prudence, leur mise à jour pouvant être postérieure à la demande",
                UserWarning,
                stacklevel=2,
            )
        # La comparaison est fausse pour une date manquante : ces crédits sont bien exclus
        bureau = bureau[update <= 0]
        agg = (
            bureau.assign(is_active=bureau["CREDIT_ACTIVE"].eq("Active"))
            .groupby("SK_ID_CURR")
            .agg(
                BUREAU_COUNT=("SK_ID_BUREAU", "size"),
                BUREAU_ACTIVE_SHARE=("is_active", "mean"),
            )
        )

        # Détention par type de crédit
        holds = (
            bureau[bureau["CREDIT_TYPE"].isin(BUREAU_CREDIT_TYPES)]
            .groupby(["SK_ID_CURR", "CREDIT_TYPE"])
            .size()
            .unstack(fill_value=0)
            .gt(0)
            # Toutes les colonnes de type, même absentes du lot : schéma stable pour le modèle servi
            .reindex(columns=list(BUREAU_CREDIT_TYPES), fill_value=False)
            .astype("int64")
            .rename(columns=lambda t: f"BUREAU_HAS_{BUREAU_CREDIT_TYPES[t]}")
        )
        agg = agg.join(holds, how="left")

        # Séparation actifs / clôturés (fiche 8.1)
        for status, prefix in [("Active", "ACTIVE_"), ("Closed", "CLOSED_")]:
            subset = bureau[bureau["CREDIT_ACTIVE"] == status]
            agg = agg.join(TableFeatures.bureau_status_aggregates(subset, prefix), how="left")
        # Crédits clôturés (02, fiche des crédits clôturés) : retard et montant en retard quasi
        # nuls, colonnes retirées ; dette restante positive sur 0,6 % des crédits clôturés,
        # colonnes de dette retirées sans mesure de leur apport.
        agg = agg.drop(
            columns=["CLOSED_DAY_OVERDUE_MAX", "CLOSED_OVERDUE_SUM", "CLOSED_DEBT_SUM", "CLOSED_DEBT_RATIO"]
        )

        # Historique mensuel
        bb = bureau_balance.merge(
            bureau[["SK_ID_BUREAU", "SK_ID_CURR"]], on="SK_ID_BUREAU", how="inner", validate="many_to_one"
        )
        is_late = bb["STATUS"].isin(LATE_STATUSES)
        # Pire statut : 0 si aucun retard, sinon le niveau de retard le plus élevé
        late_level = bb["STATUS"].where(is_late, "0").astype("int64")
        bb_agg = (
            bb.assign(is_late=is_late, late_level=late_level)
            .groupby("SK_ID_CURR")
            .agg(
                BB_MONTHS_COUNT=("MONTHS_BALANCE", "size"),
                BB_LATE_SHARE=("is_late", "mean"),
                BB_WORST_STATUS=("late_level", "max"),
            )
        )
        agg = agg.join(bb_agg, how="left")

        # Compteurs : un client présent dans bureau sans crédit d'un statut ou d'un type a 0
        count_cols = ["ACTIVE_COUNT", "CLOSED_COUNT", "BB_MONTHS_COUNT"] + [
            c for c in agg.columns if c.startswith("BUREAU_HAS_")
        ]
        agg[count_cols] = agg[count_cols].fillna(0).astype("int64")
        return agg

    # ---------------------------------------------------------------------------
    # Demandes antérieures chez Home Credit
    # ---------------------------------------------------------------------------
    @staticmethod
    def previous(previous: pd.DataFrame) -> pd.DataFrame:
        """Agrégats des demandes antérieures, par client.

        - PREV_COUNT, PREV_APPROVED_SHARE, PREV_REFUSED_SHARE
        - PREV_DAYS_DECISION_LAST : jours écoulés depuis la décision la plus récente
        - PREV_LAST_STATUS        : statut de la demande la plus récente (catégorielle)
        - PREV_LAST_REJECT_REASON : motif du refus le plus récent (catégorielle, NaN si jamais refusé)
        Demandes acceptées (APPROVED_) :
        - APPROVED_CREDIT_APPLICATION_RATIO : montant accordé / montant demandé (moyenne)
        - APPROVED_TOTAL_COST_RATIO : AMT_ANNUITY x CNT_PAYMENT / AMT_CREDIT (moyenne),
          coût total rapporté au capital ; croît avec la classe de taux (01, 8.3)
        - APPROVED_CNT_PAYMENT_MEAN : durée moyenne, en nombre d'échéances
        - APPROVED_AMT_CREDIT_SUM
        Demandes refusées (REFUSED_) : REFUSED_AMT_APPLICATION_MEAN

        Le code 365243 des colonnes DAYS_* est remplacé par NaN (même sens qu'en 4.1).
        """
        prev = previous.copy()
        days_cols = [c for c in prev.columns if c.startswith("DAYS_")]
        prev[days_cols] = prev[days_cols].replace(DAYS_SENTINEL, np.nan)

        status = prev["NAME_CONTRACT_STATUS"]
        agg = (
            prev.assign(is_approved=status.eq("Approved"), is_refused=status.eq("Refused"))
            .groupby("SK_ID_CURR")
            .agg(
                PREV_COUNT=("SK_ID_PREV", "size"),
                PREV_APPROVED_SHARE=("is_approved", "mean"),
                PREV_REFUSED_SHARE=("is_refused", "mean"),
                PREV_DAYS_DECISION_LAST=("DAYS_DECISION", "max"),
            )
        )
        agg["PREV_DAYS_DECISION_LAST"] = -agg["PREV_DAYS_DECISION_LAST"]

        # Chronologie : demande la plus récente, et refus le plus récent.
        # En cas d'égalité de date, SK_ID_PREV départage pour un résultat déterministe.
        ordered = prev.sort_values(["SK_ID_CURR", "DAYS_DECISION", "SK_ID_PREV"])
        agg["PREV_LAST_STATUS"] = ordered.groupby("SK_ID_CURR")["NAME_CONTRACT_STATUS"].last()
        refused = ordered[ordered["NAME_CONTRACT_STATUS"] == "Refused"]
        agg["PREV_LAST_REJECT_REASON"] = refused.groupby("SK_ID_CURR")["CODE_REJECT_REASON"].last()

        # Demandes acceptées
        approved = prev[status == "Approved"].assign(
            credit_application_ratio=lambda d: TableFeatures._safe_ratio(
                d["AMT_CREDIT"], d["AMT_APPLICATION"]
            ),
            total_cost_ratio=lambda d: TableFeatures._safe_ratio(
                d["AMT_ANNUITY"] * d["CNT_PAYMENT"].where(d["CNT_PAYMENT"] > 0), d["AMT_CREDIT"]
            ),
        )
        agg = agg.join(
            approved.groupby("SK_ID_CURR").agg(
                APPROVED_CREDIT_APPLICATION_RATIO=("credit_application_ratio", "mean"),
                APPROVED_TOTAL_COST_RATIO=("total_cost_ratio", "mean"),
                APPROVED_CNT_PAYMENT_MEAN=("CNT_PAYMENT", "mean"),
                APPROVED_AMT_CREDIT_SUM=("AMT_CREDIT", "sum"),
            ),
            how="left",
        )

        # Demandes refusées
        agg = agg.join(
            prev[status == "Refused"]
            .groupby("SK_ID_CURR")
            .agg(REFUSED_AMT_APPLICATION_MEAN=("AMT_APPLICATION", "mean")),
            how="left",
        )
        return agg

    # ---------------------------------------------------------------------------
    # Échéances et paiements
    # ---------------------------------------------------------------------------
    @staticmethod
    def instalment_status(installments: pd.DataFrame) -> pd.DataFrame:
        """Une ligne par échéance, avec son statut à la date de la demande.

        La table contient une ligne par PAIEMENT. Une échéance est identifiée par
        (SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER) ; son montant dû et sa
        date sont constants sur ses lignes (vérifié dans le notebook 02). Pour chaque échéance :
        - due_day / due : date (jours avant la demande) et montant dus
        - paid     = somme des paiements (0 si aucun paiement enregistré)
        - pay_day  = date du dernier paiement (NaN si aucun paiement)

        Statut, attribué dans cet ordre (le premier qui s'applique) :
        - non_echue     : échéance postérieure à la demande (due_day >= 0) ; ni retard ni
                          paiement ne peuvent encore être jugés ;
        - sans_paiement : échue, aucun paiement enregistré à la date de la demande ;
        - partielle     : au moins un paiement, total inférieur au montant dû de plus de
                          AMOUNT_TOLERANCE ;
        - en_retard     : payée intégralement, dernier paiement après la date d'échéance ;
        - a_temps       : payée intégralement, au plus tard à la date d'échéance.
        """
        key = ["SK_ID_PREV", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER"]
        per_inst = (
            installments.groupby(key)
            .agg(
                SK_ID_CURR=("SK_ID_CURR", "first"),
                due_day=("DAYS_INSTALMENT", "first"),
                due=("AMT_INSTALMENT", "first"),
                paid=("AMT_PAYMENT", "sum"),  # sum ignore les NaN : 0 si aucun paiement
                pay_day=("DAYS_ENTRY_PAYMENT", "max"),
            )
            .reset_index(drop=True)
        )

        conditions = [
            per_inst["due_day"] >= 0,
            per_inst["pay_day"].isna(),
            per_inst["due"] - per_inst["paid"] > AMOUNT_TOLERANCE,
            per_inst["pay_day"] > per_inst["due_day"],
        ]
        per_inst["status"] = np.select(conditions, INSTALMENT_STATUSES[:-1], default=INSTALMENT_STATUSES[-1])
        return per_inst

    @staticmethod
    def installments(installments: pd.DataFrame) -> pd.DataFrame:
        """Agrégats des échéances des crédits Home Credit, par client.

        Calculés sur les échéances ÉCHUES à la date de la demande (statuts de
        instalment_status, hors non_echue). Les statuts sont exclusifs : une échéance compte
        dans une seule part.
        - INST_COUNT          : nombre d'échéances échues
        - INST_LATE_SHARE     : part payée intégralement mais en retard (en_retard)
        - INST_PARTIAL_SHARE  : part partiellement payée (partielle)
        - INST_UNPAID_COUNT   : nombre d'échéances sans aucun paiement (sans_paiement)
        - INST_DAYS_LATE_MEAN, INST_DAYS_LATE_MAX, INST_DAYS_EARLY_MEAN : retard et avance
          du dernier paiement, en jours, sur les échéances ayant au moins un paiement
          (days_late = max(pay_day - due_day, 0) ; days_early = max(due_day - pay_day, 0))
        - INST_PAID_RATIO     : somme payée / somme due
        - INST_RECENT_LATE_SHARE : part en_retard parmi les échéances dues dans les
          RECENT_DAYS jours précédant la demande (NaN si aucune)
        """
        per_inst = TableFeatures.instalment_status(installments)
        per_inst = per_inst[per_inst["status"] != "non_echue"]

        delay = per_inst["pay_day"] - per_inst["due_day"]  # NaN si aucun paiement
        is_late = per_inst["status"].eq("en_retard")
        per_inst = per_inst.assign(
            is_late=is_late,
            is_partial=per_inst["status"].eq("partielle"),
            is_unpaid=per_inst["status"].eq("sans_paiement"),
            days_late=delay.clip(lower=0),
            days_early=(-delay).clip(lower=0),
            # float64 pour que la moyenne ignore les échéances hors fenêtre (NaN)
            recent_late=is_late.astype("float64").where(per_inst["due_day"] >= -RECENT_DAYS),
        )

        agg = per_inst.groupby("SK_ID_CURR").agg(
            INST_COUNT=("due", "size"),
            INST_LATE_SHARE=("is_late", "mean"),
            INST_PARTIAL_SHARE=("is_partial", "mean"),
            INST_UNPAID_COUNT=("is_unpaid", "sum"),
            INST_DAYS_LATE_MEAN=("days_late", "mean"),
            INST_DAYS_LATE_MAX=("days_late", "max"),
            INST_DAYS_EARLY_MEAN=("days_early", "mean"),
            due_sum=("due", "sum"),
            paid_sum=("paid", "sum"),
            INST_RECENT_LATE_SHARE=("recent_late", "mean"),
        )
        agg["INST_PAID_RATIO"] = TableFeatures._safe_ratio(agg["paid_sum"], agg["due_sum"])
        return agg.drop(columns=["due_sum", "paid_sum"])

    # ---------------------------------------------------------------------------
    # Soldes mensuels : POS / cash et cartes
    # ---------------------------------------------------------------------------
    @staticmethod
    def pos_cash(pos: pd.DataFrame) -> pd.DataFrame:
        """Agrégats mensuels des prêts point de vente et cash, par client.

        - POS_MONTHS_COUNT : nombre de mois observés
        - POS_LATE_SHARE   : part des mois avec SK_DPD > 0
        - POS_DPD_MAX      : retard maximal (jours)
        - POS_REMAINING_INSTALMENTS : somme, sur les prêts, des échéances restantes au mois
          le plus récent de chaque prêt (CNT_INSTALMENT_FUTURE)
        """
        agg = (
            pos.assign(is_late=pos["SK_DPD"].gt(0))
            .groupby("SK_ID_CURR")
            .agg(
                POS_MONTHS_COUNT=("MONTHS_BALANCE", "size"),
                POS_LATE_SHARE=("is_late", "mean"),
                POS_DPD_MAX=("SK_DPD", "max"),
            )
        )
        latest = pos.sort_values(["SK_ID_PREV", "MONTHS_BALANCE"]).groupby("SK_ID_PREV").tail(1)
        agg["POS_REMAINING_INSTALMENTS"] = latest.groupby("SK_ID_CURR")["CNT_INSTALMENT_FUTURE"].sum(
            min_count=1
        )
        return agg

    @staticmethod
    def credit_card(cards: pd.DataFrame) -> pd.DataFrame:
        """Agrégats mensuels des cartes de crédit Home Credit, par client.

        - CC_MONTHS_COUNT : nombre de mois observés
        - CC_UTILISATION_MEAN / _MAX : AMT_BALANCE / AMT_CREDIT_LIMIT_ACTUAL, sur les seuls
          mois à plafond positif (plafond nul : ratio non défini, 01, 8.6)
        - CC_LIMIT_MAX : plafond maximal accordé
        """
        utilisation = TableFeatures._safe_ratio(cards["AMT_BALANCE"], cards["AMT_CREDIT_LIMIT_ACTUAL"])
        return (
            cards.assign(utilisation=utilisation)
            .groupby("SK_ID_CURR")
            .agg(
                CC_MONTHS_COUNT=("MONTHS_BALANCE", "size"),
                CC_UTILISATION_MEAN=("utilisation", "mean"),
                CC_UTILISATION_MAX=("utilisation", "max"),
                CC_LIMIT_MAX=("AMT_CREDIT_LIMIT_ACTUAL", "max"),
            )
        )

    # ---------------------------------------------------------------------------
    # Contrôle : pouvoir discriminant d'une variable seule (notebooks 01 et 02)
    # ---------------------------------------------------------------------------
    @staticmethod
    def univariate_auc(x: pd.Series, y: pd.Series) -> float:
        """ROC-AUC d'une variable seule, prise comme score du défaut (y = 1).

        Calculée sur les lignes où x et y sont renseignés ; les ex aequo comptent pour moitié,
        comme dans la statistique de Mann-Whitney. Au-dessus de 0,5, le risque croît avec la
        variable ; en dessous, il décroît. Le Gini 2 x AUC - 1 du notebook 01 garde ce sens ;
        max(AUC, 1 - AUC), au notebook 02, mesure la force de la relation quel que soit son
        sens. NaN si la variable est constante ou si une seule classe est présente : aucun
        classement n'est alors possible.
        """
        known = x.notna() & y.notna()
        score, label = x[known], y[known]
        if score.nunique() < 2 or label.nunique() < 2:
            return np.nan
        return float(roc_auc_score(label, score))


@dataclass(frozen=True)
class FeatureBuilder:
    """Assemblage du jeu de modélisation à partir des CSV bruts, avec contrôles de cardinalité."""

    raw_dir: Path  # dossier des CSV de la compétition (data/raw)

    @staticmethod
    def _check_unique_requests(app: pd.DataFrame) -> None:
        """Vérifie qu'une demande (SK_ID_CURR) n'apparaît qu'une fois dans train et test réunis.

        Un doublon dupliquerait la demande dans le jeu de modélisation, ou la placerait à la
        fois en train et en test. Le contrôle lève une ValueError (et non un assert, supprimé
        par python -O) avant toute jointure, avec les premiers identifiants concernés.
        """
        duplicated = app.index[app.index.duplicated()].unique()
        if not duplicated.empty:
            shown = sorted(duplicated)[:MAX_IDS_IN_MESSAGE]
            raise ValueError(
                f"{len(duplicated)} SK_ID_CURR en double dans application_train et "
                f"application_test réunis, par exemple {shown} : chaque demande doit apparaître "
                "une seule fois"
            )

    @staticmethod
    def _check_request_count(data: pd.DataFrame, expected: int, step: str) -> None:
        """Vérifie que l'étape ``step`` a conservé exactement ``expected`` demandes.

        Contrôle de cardinalité obligatoire : lève une ValueError (maintenue sous python -O)
        si des lignes ont été dupliquées ou perdues.
        """
        if len(data) != expected:
            raise ValueError(f"Contrôle de cardinalité ({step}) : {len(data)} demandes au lieu de {expected}")

    def build(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Construit les jeux train (avec TARGET) et test (sans TARGET), une ligne par demande.

        Les tables d'historique sont lues une à une et libérées pour limiter la mémoire.
        Chaque jointure est contrôlée : une ligne par client de part et d'autre.
        """
        train = pd.read_csv(self.raw_dir / "application_train.csv")
        test = pd.read_csv(self.raw_dir / "application_test.csv")
        n_train, n_test = len(train), len(test)

        # Train et test sont nettoyés par la même fonction (aucun paramètre appris)
        app = TableFeatures.application(pd.concat([train, test], ignore_index=True))
        FeatureBuilder._check_unique_requests(app)

        bureau = pd.read_csv(self.raw_dir / "bureau.csv")
        history = [TableFeatures.bureau(bureau, pd.read_csv(self.raw_dir / "bureau_balance.csv"))]
        del bureau
        history.append(TableFeatures.previous(pd.read_csv(self.raw_dir / "previous_application.csv")))
        history.append(TableFeatures.installments(pd.read_csv(self.raw_dir / "installments_payments.csv")))
        history.append(TableFeatures.pos_cash(pd.read_csv(self.raw_dir / "POS_CASH_balance.csv")))
        history.append(TableFeatures.credit_card(pd.read_csv(self.raw_dir / "credit_card_balance.csv")))

        data = app
        for table in history:
            data = data.merge(table, left_index=True, right_index=True, how="left", validate="one_to_one")

        # Absence d'historique : indicateur explicite, compteurs à 0 ; moyennes et ratios restent NaN
        for name, count_cols in HISTORY_TABLES.items():
            data[f"HAS_{name}_HISTORY"] = data[count_cols[0]].notna().astype("int64")
            data[count_cols] = data[count_cols].fillna(0).astype("int64")
        # Compteurs de détention : 0 pour les clients absents de bureau
        has_cols = [c for c in data.columns if c.startswith("BUREAU_HAS_")]
        data[has_cols] = data[has_cols].fillna(0).astype("int64")

        FeatureBuilder._check_request_count(data, n_train + n_test, "jointure des tables d'historique")
        train_out = data[data["TARGET"].notna()].copy()
        test_out = data[data["TARGET"].isna()].drop(columns="TARGET")
        # Une demande de train sans TARGET basculerait dans test : la séparation est vérifiée
        FeatureBuilder._check_request_count(train_out, n_train, "séparation train : demandes avec TARGET")
        FeatureBuilder._check_request_count(test_out, n_test, "séparation test : demandes sans TARGET")
        train_out["TARGET"] = train_out["TARGET"].astype("int64")
        return train_out, test_out
