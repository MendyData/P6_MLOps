# ADR-0002 : Environnement et dépendances gérés par uv

**Date** : 2026-12-07
**Statut** : acceptée

## Contexte

MLflow est sensible aux versions de ses dépendances ; la recommandation officielle demande un
environnement isolé, et le projet exige des dépendances maîtrisées et figées. Le poste de
développement est sous Windows 11.

## Décision

- uv gère un environnement unique, `.venv` : `pyproject.toml` déclare les dépendances
  (Python >= 3.11.5), `uv.lock` les fige, `uv sync --locked` recrée l'environnement à l'identique.
  Versions utilisées : Python 3.11.16, MLflow 3.18.0, LightGBM 4.7.0, scikit-learn 1.9.1,
  SHAP 0.51.0, pandas 3.1.2.
- Les outils de qualité (pytest, pytest-cov, ruff, mypy, pandas-stubs) et Jupyter sont dans le
  groupe de développement.
- `requirements.txt` est un export de `uv.lock` sans les dépendances de développement, pour les
  outils qui ne lisent pas le verrou ; la CI vérifie qu'il correspond toujours au verrou.
- Notebooks, serveur MLflow et serveur de scoring utilisent tous `.venv` (`uv run`).

## Alternatives étudiées

### Alternative 1 : pip et requirements.txt seul
- **Avantages** : outil standard.
- **Inconvénients** : pas de résolution verrouillée multiplateforme ni de groupe de développement.
- **Raison du rejet** : reproductibilité moindre.

### Alternative 2 : conda
- **Avantages** : gestionnaire supporté par MLflow pour le serving isolé.
- **Inconvénients** : installation plus lourde sous Windows, second gestionnaire à maintenir.
- **Raison du rejet** : uv suffit et `mlflow models serve` est lancé avec `--env-manager local` (ADR-0009).

### Alternative 3 : plusieurs environnements (un par usage)
- **Avantages** : aucun.
- **Inconvénients** : versions divergentes entre notebooks et serving, confusion sur l'interpréteur.
- **Raison du rejet** : un second environnement a été supprimé le 2026-12-07.

## Conséquences

### Positives
- Environnement reconstruit à l'identique en une commande ; versions vérifiées par la CI.

### Négatives
- Chaque mise à jour de dépendance impose de régénérer `requirements.txt`.

### Risques
- Avis de sécurité sur une dépendance figée : pip-audit dans la CI ; montée de version ciblée avec
  `uv lock --upgrade-package`. Sans version corrigée publiée, exception `--ignore-vuln` justifiée
  dans le workflow (exposition du projet), retirée dès que la version corrigée paraît.
