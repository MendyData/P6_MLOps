# ADR-0005 : Arrêt anticipé de LightGBM et modèle final

**Date** : 2026-12-07
**Statut** : acceptée

## Contexte

Le nombre d'arbres de LightGBM doit être choisi sans regarder le pli de validation ni le holdout,
et le modèle final doit suivre la procédure qui a été évaluée en validation croisée.

## Décision

- **Arrêt anticipé** (`PipelineFitting.fit`, `src/modeling/train.py`) : dans chaque pli, 10 % du pli
  d'entraînement (tirage stratifié) forment l'échantillon d'arrêt ; patience de 200 arbres,
  10 000 arbres au plus. Le critère est l'**AUC seule** : `eval_metric="auc"` et
  `first_metric_only=True`. LightGBM évalue aussi la logloss par défaut ; `PipelineFitting.fit` vérifie
  après l'entraînement que l'AUC était bien la première métrique et lève une erreur sinon.
- **Journalisation** : réglages (`PipelineFitting.early_stopping_params`) et nombre d'arbres de chaque pli
  journalisés dans MLflow ; pour le modèle final, courbe d'AUC de l'échantillon d'arrêt à chaque
  itération par `mlflow.lightgbm.autolog` (ADR-0008).
- **Modèle final** : même procédure appliquée à tout le développement (90 % pour apprendre, 10 %
  pour l'arrêt). La validation croisée a validé la procédure, pas un nombre d'arbres : avec plus
  de données, l'arrêt retient en général davantage d'arbres, ce qui est attendu.
- **Reproductibilité** : `random_state=42`, `deterministic=True`, `force_col_wise=True`
  (`make_lgbm`, notebook 03) : mêmes résultats pour les mêmes données, paramètres et versions,
  quel que soit le nombre de threads ; l'identité entre systèmes ou versions de LightGBM n'est pas
  garantie.

## Alternatives étudiées

### Alternative 1 : double critère (AUC et logloss, défaut de LightGBM)
- **Avantages** : aucun réglage.
- **Inconvénients** : l'arrêt dépend de la première métrique qui stagne, souvent la logloss, sans
  rapport avec le critère déclaré.
- **Raison du rejet** : critère différent de celui annoncé (corrigé le 2026-12-06).

### Alternative 2 : modèle final sur 100 % du développement au nombre moyen d'arbres des plis
- **Avantages** : utilise toutes les lignes pour apprendre.
- **Inconvénients** : nombre d'arbres extrapolé, modèle jamais évalué tel quel.
- **Raison du rejet** : procédure différente de celle validée.

## Conséquences

### Positives
- Aucune fuite : ni le pli de validation ni le holdout ne fixent le nombre d'arbres.

### Négatives
- 10 % du développement ne servent pas à apprendre ; entraînement un peu plus lent en mode
  déterministe.

### Risques
- Changer la règle après l'exécution complète invaliderait les comparaisons : les réglages sont
  des constantes nommées, journalisées avec chaque run.
