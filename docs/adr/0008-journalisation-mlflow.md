# ADR-0008 : Journalisation MLflow et provenance des runs

**Date** : 2026-12-07
**Statut** : acceptée

## Contexte

Chaque run doit permettre de retrouver les conditions exactes de l'expérience, et les expériences
intermédiaires doivent rester comparables. La recommandation officielle cite `mlflow.autolog()`
pour les modèles compatibles, sans doublon avec la journalisation manuelle des métriques métier.

## Décision

- **Organisation** : chaque exécution du notebook 03 ouvre un run parent `execution_<date>_<heure>`
  (suffixe `_controle` en mode de contrôle) ; chaque expérience est un run imbriqué. Tous les runs
  portent un nom, une description et les tags `etape` et `execution`.
- **Journalisation manuelle** des validations croisées (`log_cv_run`, notebook 03) : paramètres
  (modèle, hyperparamètres, déséquilibre, plis, coûts, prétraitement, arrêt anticipé), métriques
  out-of-fold (coût, seuil, AUC, PR-AUC, taux de refus...) et par pli (AUC, coût, nombre
  d'arbres), figure de diagnostic. Le run `modele_final` ajoute le holdout, les importances, SHAP,
  la politique de décision, le modèle `pyfunc` et l'erreur-type du coût OOF (`oof_cost_se`).
- **Autolog** : désactivé (`mlflow.autolog(disable=True)`), sauf `mlflow.lightgbm.autolog` pendant
  le seul ajustement du modèle final (run `apprentissage_modele_final`, sans modèle ni jeu de
  données journalisés). Dans les validations croisées, il journaliserait un modèle à chaque
  ajustement de pli (environ 250 modèles inutiles), sans le critère de sélection.
- **Provenance** (`RunProvenance`, `src/tracking.py`) : commit Git, état du code suivi (`src`,
  `tests`, `scripts`, `pyproject.toml`, `uv.lock`), versions des bibliothèques, empreinte des
  cellules de code du notebook 03 ; `data_version` = empreinte de `train.parquet`.

## Alternatives étudiées

### Alternative 1 : autolog seul
- **Avantages** : aucune ligne de journalisation.
- **Inconvénients** : ni coût métier, ni seuil, ni prédictions out-of-fold ; un run par ajustement.
- **Raison du rejet** : ne répond pas au critère de sélection.

### Alternative 2 : runs à plat, sans run parent
- **Avantages** : plus simple.
- **Inconvénients** : les exécutions successives se mélangent dans l'interface.
- **Raison du rejet** : remplacée le 2026-12-07 par les runs imbriqués.

## Conséquences

### Positives
- Runs comparables entre étapes et entre exécutions ; un modèle se rattache à son commit.

### Négatives
- Journalisation manuelle plus longue à écrire que l'autolog.

### Risques
- Run produit par du code non commité : tag `code_non_commite = true`, et la garde de promotion
  refuse la version (ADR-0009). Le code est donc commité avant l'exécution complète.
