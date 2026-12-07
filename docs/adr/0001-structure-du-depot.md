# ADR-0001 : Structure du dépôt et place du code

**Date** : 2026-12-07
**Statut** : acceptée

## Contexte

Le projet livre des notebooks d'entraînement (livrable 2), des tests des fonctions critiques et un
modèle servi qui embarque son code de prédiction. Le code doit être testable, la configuration
séparée du code, et le dépôt ne doit contenir que ce qui sert à faire tourner le projet.

## Décision

- `notebooks/` orchestre et explique les quatre étapes (exploration, préparation, modélisation,
  registre et serving) ; toute logique réutilisable ou critique est dans `src/`, installé en mode
  éditable (`pyproject.toml`, hatchling), ce qui permet `from src... import ...` partout.
- `src/` ne contient que le code nécessaire à l'exécution : configuration (`config.py`), données
  (`dataset.py`, `features.py`), modélisation (`modeling/train.py`, `predict.py`, `registry.py`,
  `serving.py`), explicabilité (`explain.py`, `plots.py`), suivi de stabilité (`monitoring.py`),
  provenance des runs (`tracking.py`) et serveur MLflow (`mlflow_backend.py`).
- Les outils qui ne servent pas à l'exécution sont dans `scripts/` : démarrage du serveur MLflow
  (`start_mlflow_server.ps1`) et retrait des données individuelles avant publication
  (`notebook_privacy.py`).
- Données (`data/`), magasin d'artefacts MLflow (`mlartifacts/`) et fichier `.env` sont exclus de
  Git ; `reports/` archive les notebooks exécutés ; `docs/` contient les ADR et le tutoriel.

## Alternatives étudiées

### Alternative 1 : tout le code dans les notebooks
- **Avantages** : itération rapide.
- **Inconvénients** : rien de testable ; le modèle servi ne pourrait pas embarquer son code.
- **Raison du rejet** : les fonctions critiques (coût, seuil, jointures, modèle servi) doivent être testées.

### Alternative 2 : scripts sans notebooks
- **Avantages** : exécution en ligne de commande.
- **Inconvénients** : lecture pédagogique moins directe des choix et des résultats.
- **Raison du rejet** : les notebooks documentés sont attendus ; ils délèguent déjà la logique à `src/`.

### Alternative 3 : caches de calcul (validations croisées, valeurs SHAP) dans `src/`
- **Avantages** : relances plus rapides.
- **Inconvénients** : code d'invalidation complexe (empreintes du code, des données et des
  versions), risque de relire un résultat périmé.
- **Raison du rejet** : retirés le 2026-12-07 ; une exécution complète recalcule tout, ce qui
  garantit que les résultats publiés viennent du code publié.

## Conséquences

### Positives
- Code testé (couverture minimale de 80 %, vérifiée par la CI) et importable par le modèle servi.

### Négatives
- Une partie de la mise en forme des résultats reste dans les notebooks (tableaux, figures).

### Risques
- Renommer un module de `src/` après l'enregistrement d'un modèle le rendrait illisible : le modèle
  enregistré embarque `src/` (paramètre `code_paths`) ; tout renommage impose un nouvel entraînement.
