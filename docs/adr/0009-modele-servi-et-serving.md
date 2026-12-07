# ADR-0009 : Modèle servi, serving local et promotion

**Date** : 2026-12-07
**Statut** : acceptée

## Contexte

Un modèle scikit-learn servi tel quel renvoie la classe au seuil implicite de 0,5. La mission
demande la probabilité et la classe au seuil retenu, un test du serving MLflow distinct de
l'application métier, et une gestion du cycle de vie dans le Model Registry. Le développement se
fait sous Windows.

## Décision

- **Modèle servi** : `CreditScoringModel` (`src/modeling/predict.py`), un `mlflow.pyfunc` qui
  embarque le pipeline complet et le seuil, et renvoie `probability`, `prediction` et `threshold`.
  Il est journalisé avec `code_paths=src` et une signature ; l'entrée est le vecteur des
  variables déjà calculées.
- **Registre** (`ModelRegistryManager`, `src/modeling/registry.py`) : enregistrement idempotent
  du run final, tags de documentation (seuil, coûts, performances, données, commit), alias
  `candidate` puis `champion` ; les stages, dépréciés depuis MLflow 2.9, ne sont pas utilisés.
- **Garde de promotion** (`PromotionGuard`) : AUC holdout sous 0,82, serving attesté, coût
  inférieur à la meilleure politique sans modèle, écart OOF / holdout d'au plus 0,05, code commité,
  et face au champion en place : mêmes données et mêmes coûts, coût OOF au plus 1 % au-dessus de
  celui du champion (`COST_EQUIVALENCE_MARGIN`, marge d'équivalence pratique fixée à l'avance,
  la même que pour le choix de l'algorithme, ADR-0003). La marge ne dépend pas du candidat :
  une version instable n'obtient pas une tolérance plus large ; la référence étant le champion
  en place, des promotions successives dans la marge pourraient dégrader le coût de proche en
  proche (limite connue, visible dans l'historique des versions). Un refus est consigné sur la
  version.
- **Serving** : `mlflow models serve --env-manager local` sur `127.0.0.1:5001`, démarré et arrêté
  par `ScoringServer` (`src/modeling/serving.py`) : port déjà occupé refusé avant le lancement
  (le serveur d'une exécution interrompue répondrait à la place du modèle demandé), arrêt sur
  toute erreur ou interruption, et à la sortie de l'interpréteur. Sous Windows, `--env-manager local` lance
  `uvicorn` par son nom : `ScoringServer` place le dossier des exécutables de l'environnement en
  tête du PATH du serveur (sans quoi « [WinError 2] » depuis un noyau Jupyter lancé par un
  éditeur). Test réel de démarrage dans `tests/test_serving.py`, exécuté aussi sous Windows en CI.
- **Contrôles du serving** (notebook 04) : format, identité des probabilités et décisions avec le
  notebook 03, application du seuil, rejet d'une requête incomplète.
- **Précision des requêtes** : le corps des requêtes `/invocations` (format `dataframe_split`) est
  écrit par `ScoringServer.request_body`, qui passe par les flottants Python : `json` les écrit
  sous leur forme la plus courte relue à l'identique, une valeur manquante devient `null` et une
  valeur infinie est refusée. `DataFrame.to_json` arrondit les flottants (10 chiffres significatifs
  par défaut, 15 au plus) : lors de l'exécution complète du 7 décembre 2026, cet arrondi a fait
  passer une valeur de l'autre côté d'un seuil de coupure d'un arbre et changé de 7e-4 la
  probabilité servie d'une demande sur 2 000, sans changer de décision. Le contrôle d'identité
  l'a détecté ; le modèle et le serveur n'étaient pas en cause. Des tests vérifient l'aller-retour
  exact, y compris à travers l'analyse de la requête par MLflow.
- **Stabilité des scores** : PSI (`src/monitoring.py`) des scores de `application_test` par
  rapport au jeu d'évaluation, consigné sur la version ; point de départ du suivi de la dérive.

## Alternatives étudiées

### Alternative 1 : modèle scikit-learn natif
- **Avantages** : aucun code personnalisé.
- **Inconvénients** : seuil de 0,5 implicite.
- **Raison du rejet** : ne sert pas la décision au seuil retenu.

### Alternative 2 : serving isolé (`--env-manager virtualenv` ou `conda`)
- **Avantages** : éprouve les dépendances enregistrées avec le modèle.
- **Inconvénients** : recrée un environnement à chaque démarrage (plusieurs minutes), dépend
  d'outils supplémentaires sous Windows.
- **Raison du rejet** : l'environnement du projet est déjà figé par `uv.lock` (ADR-0002).

### Alternative 3 : entrée en tables brutes, variables calculées dans le modèle
- **Avantages** : plus proche d'un usage métier.
- **Inconvénients** : exige toutes les tables d'historique à chaque requête.
- **Raison du rejet** : l'application métier est hors du périmètre ; le serving est validé seul.

## Conséquences

### Positives
- Décision au seuil retenu servie telle quelle ; promotion contrôlée et traçable ; retour arrière
  possible (versions conservées, champion précédent noté).

### Négatives
- Serving testé en local uniquement : ce n'est pas une mise en production.

### Risques
- Écart entre l'environnement du serveur et celui de l'entraînement : même `.venv`, et contrôle
  d'identité des probabilités servies avec celles du notebook 03 (écart inférieur à 1e-9).
- Perte de précision dans le transport des données : un client qui sérialiserait les demandes par
  `DataFrame.to_json` (ou tout format qui arrondit) obtiendrait des probabilités légèrement
  différentes ; une application métier devra transmettre les valeurs à la précision complète.
