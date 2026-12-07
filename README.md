# Scoring du risque de défaut de remboursement avec MLflow

Projet 6 du parcours AI Engineer d'OpenClassrooms : « Initiez-vous au MLOps (partie 1/2) ».
La société fictive « Prêt à dépenser » veut un outil qui estime la probabilité qu'un client
rencontre des difficultés de remboursement, puis classe sa demande de crédit.

## Objectif

Construire un modèle de scoring :

- qui fournit, pour chaque demande, une **probabilité** de difficultés de remboursement
  (`TARGET = 1`), une **classe** obtenue avec un seuil de décision optimisé, et des
  **explications** globales et locales des facteurs qui ont pesé sur le score ;
- choisi selon un **coût métier asymétrique** : un faux négatif (client en difficulté accepté)
  coûte 10, un faux positif (bon client refusé) coûte 1 ;
- traçable et reproductible de bout en bout : suivi des expériences, registre de modèles et test
  du serving avec MLflow.

Le modèle est servi et testé **en local** : il est préparé pour une préproduction, il n'est pas
déployé en production.

## Données

Jeu [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk)
(Kaggle) : table principale `application_train` (307 511 demandes, cible `TARGET`) et tables
d'historique reliées par `SK_ID_CURR` (bureau de crédit, demandes précédentes, paiements, cartes,
crédits POS). `TARGET = 1` signale des difficultés de remboursement au sens du jeu de données,
pas une faillite.

Les données ne sont pas versionnées. Placer les fichiers CSV de la compétition dans `data/raw/`,
à la main ou avec `uv run python -m src.dataset` (nécessite un token Kaggle, voir `.env.example`,
et l'acceptation préalable du règlement de la compétition sur Kaggle).

## Organisation du dépôt

```
├── notebooks/
│   ├── V2_01_exploration_donnees.ipynb   analyse exploratoire, valeurs manquantes, stabilité (PSI)
│   ├── V2_02_preparation_donnees.ipynb   variables, séparation développement / holdout, contrôles
│   ├── 03_modelisation.ipynb             comparaison, optimisation, seuil, SHAP, tracking MLflow
│   └── 04_registry_serving.ipynb         Model Registry, serving MLflow, promotion
├── src/
│   ├── config.py           chemins, graine, coûts métier, adresse du serveur MLflow
│   ├── dataset.py          téléchargement, séparation holdout, chargement pour la modélisation
│   ├── features.py         agrégation des tables d'historique, jointures contrôlées
│   ├── explain.py          valeurs SHAP (cache, contrôle d'additivité) ; plots.py : graphiques
│   ├── tracking.py         provenance des runs (commit, code non commité, versions)
│   ├── mlflow_backend.py   initialisation de PostgreSQL et lancement du serveur MLflow
│   ├── notebook_privacy.py contrôle d'absence de données individuelles dans les notebooks
│   ├── cache_io.py         écriture atomique des caches ; fingerprint.py : empreintes du code
│   └── modeling/
│       ├── train.py        coût métier, seuil, validation croisée, arrêt anticipé, métriques
│       ├── cv_cache.py     cache des validations croisées
│       ├── predict.py      modèle servi : pipeline + seuil (mlflow.pyfunc)
│       └── registry.py     enregistrement, alias candidate / champion, garde de promotion
├── tests/                  tests pytest (métier, données, MLflow, SHAP, serving, notebooks)
├── scripts/start_mlflow_server.ps1
├── reports/                notebooks exécutés archivés
├── .github/                intégration continue (CI), livraison (CD)
├── pyproject.toml, uv.lock dépendances déclarées et figées
├── requirements.txt        export de uv.lock, sans les dépendances de développement
└── .env.example            modèle de configuration locale
```

## Environnement et installation

Prérequis : Windows 11 et PowerShell (commandes ci-dessous), Python 3.11.5 ou plus récent,
[uv](https://docs.astral.sh/uv/), PostgreSQL avec une base et un utilisateur dédiés au serveur
MLflow, à créer au préalable : le script de démarrage crée les tables, pas la base.

Depuis la racine du projet :

```powershell
uv sync --locked                 # environnement .venv identique au verrou uv.lock
Copy-Item .env.example .env      # puis renseigner .env (jamais versionné)
```

uv crée l'environnement dans `.venv`. Pour le placer ailleurs, définir `UV_PROJECT_ENVIRONMENT`
dans la session avant toute commande uv (chemin relatif à la racine du projet, par exemple
`$env:UV_PROJECT_ENVIRONMENT = "P6_MLOps"`) : le script de démarrage du serveur suit la même
variable. Sans elle, uv recrée `.venv`.

`.env` contient l'URI de la base PostgreSQL du serveur MLflow (`MLFLOW_BACKEND_STORE_URI`), lue
par le seul processus serveur, et, si besoin, le token Kaggle et les coûts `COST_FN` / `COST_FP`
(10 et 1 par défaut).

## Exécution

Dans un premier terminal, démarrer le serveur MLflow et le laisser tourner :

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_mlflow_server.ps1
```

Dans un second terminal, exécuter les notebooks dans l'ordre :

```powershell
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/V2_01_exploration_donnees.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/V2_02_preparation_donnees.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/03_modelisation.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/04_registry_serving.ipynb
```

Le notebook 02 écrit `train.parquet`, `holdout.parquet` et `test.parquet` dans `data/processed/`.
L'exécution complète du notebook 03 dure environ deux heures. Une exécution de contrôle rapide
(`$env:P6_QUICK_RUN = "1"`) utilise 20 % du jeu de développement et 4 configurations
d'hyperparamètres, évalue sur un jeu de substitution sans jamais ouvrir le holdout, et écrit dans
une expérience MLflow distincte (`home-credit-scoring-controle`). Le notebook 04 suit la même
variable et enregistre alors le modèle sous `home-credit-scoring-controle` ; la retirer ensuite
avec `Remove-Item Env:P6_QUICK_RUN`.

Avant tout commit, retirer les sorties qui montrent des clients individuels (vérifié par la CI) :

```powershell
uv run python -m src.notebook_privacy --redact (Get-ChildItem notebooks\*.ipynb).FullName
```

## Entraînement et évaluation du modèle

- **Protocole sans fuite** : 20 % de `application_train` sont mis de côté (holdout stratifié,
  graine 42) avant toute modélisation. Hyperparamètres et seuil sont choisis sur les prédictions
  out-of-fold d'une validation croisée `StratifiedKFold` à 5 plis ; le holdout ne sert qu'à
  l'évaluation finale. Les transformations sont ajustées dans des pipelines scikit-learn, pli par pli.
- **Modèles comparés** : référence triviale, régression logistique, forêt aléatoire,
  HistGradientBoosting et LightGBM.
- **Déséquilibre des classes** : aucune correction, pondération (`class_weight`) et
  sous-échantillonnage limité aux plis d'entraînement sont comparés.
- **Hyperparamètres** : 20 configurations LightGBM tirées au hasard (`ParameterSampler`),
  classées par coût métier moyen out-of-fold. Le nombre d'arbres est fixé par arrêt anticipé
  sur la seule AUC (10 % du pli d'entraînement, patience de 200 itérations), journalisé dans
  MLflow pour chaque pli.
- **Seuil de décision** : celui qui minimise le coût métier sur les prédictions out-of-fold,
  parmi les seuils de 0,005 à 0,995 (pas de 0,005) ; une probabilité supérieure ou égale au
  seuil donne la classe 1.
- **Métriques** : coût métier total et moyen, ROC-AUC, PR-AUC, score de Brier, précision, rappel,
  F1, accuracy, matrice de confusion. Une ROC-AUC supérieure à 0,82 est traitée comme suspecte
  (fuite ou surapprentissage à rechercher).
- **Explicabilité** : valeurs SHAP (TreeExplainer) globales et locales, dont l'additivité avec le
  score du modèle est vérifiée, et importance par permutation.
- **Reproductibilité** : graine unique (`RANDOM_STATE = 42`) et LightGBM en mode déterministe
  (`deterministic=True`, `force_col_wise=True`) : mêmes résultats d'une exécution à l'autre pour
  les mêmes données, paramètres et versions, quel que soit le nombre de threads. Un autre système
  ou une autre version de LightGBM peut donner des résultats légèrement différents.

## Tracking MLflow

Le serveur de suivi tourne sur `http://127.0.0.1:5000` (interface web à la même adresse). Il
enregistre les métadonnées dans PostgreSQL et les fichiers dans `mlartifacts/`.

Dans l'expérience `home-credit-scoring`, chaque run de validation croisée journalise les
paramètres (modèle, hyperparamètres, gestion du déséquilibre, validation croisée, coûts, version
des données, prétraitement), les métriques out-of-fold et par pli dont le seuil optimal, et une
figure de diagnostic (matrice de confusion, courbes ROC et précision-rappel, coût selon le seuil).
Le run `modele_final` ajoute le seuil retenu en paramètre, les métriques du holdout, les figures
de calibration et SHAP, les importances, la politique de décision et le modèle. Tous les runs
portent des étiquettes de provenance (commit Git, code non commité, versions des bibliothèques,
empreinte du notebook).

## Model Registry et serving

Le modèle retenu est enregistré sous le nom `home-credit-scoring`. C'est un modèle
`mlflow.pyfunc` (`src/modeling/predict.py`) qui embarque le pipeline et le seuil : pour chaque
demande, il renvoie `probability`, `prediction` et `threshold`. Le seuil, les coûts et les
performances sont aussi documentés dans les étiquettes de la version.

Le notebook 04 :

1. enregistre la version issue du run final et lui pose l'alias `candidate` ;
2. démarre le serveur de scoring sur le port 5001 et l'interroge en REST (journal :
   `reports/serving.log`). Il vérifie le format de la réponse, la cohérence avec les prédictions
   du notebook 03 (sur 2 000 demandes du holdout en lot : écart de probabilité inférieur à 1e-9
   et décisions identiques ; sur 50 demandes envoyées une par une : même écart de probabilité),
   l'application du seuil enregistré et le rejet d'une requête incomplète ;
3. promeut la version en `champion` par `ModelRegistryManager.promote`, sous le contrôle d'une
   garde : ROC-AUC non suspecte, serving validé, coût inférieur à la meilleure politique triviale,
   écart de coût out-of-fold / holdout d'au plus 0,05, code commité et, face au champion en place,
   mêmes données et mêmes coûts (sinon la promotion est refusée et reste une décision manuelle)
   et coût out-of-fold non supérieur. Le champion remplacé est noté pour un éventuel retour
   arrière ; l'alias `candidate` est retiré. En cas de refus, le motif est affiché et consigné
   sur la version (`validation = refusee`, tag `motif_refus`) et le champion en place reste servi.

Servir à la main la version champion (l'adresse du serveur de suivi n'est pas lue dans `.env`
par cette commande) :

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
uv run mlflow models serve -m "models:/home-credit-scoring@champion" --env-manager local --host 127.0.0.1 --port 5001
```

Chargement de la version champion depuis Python :
`mlflow.set_tracking_uri("http://127.0.0.1:5000")` puis
`mlflow.pyfunc.load_model("models:/home-credit-scoring@champion")`.

## Qualité et intégration continue

À chaque push, sur toutes les branches, le workflow `CI` (`.github/workflows/ci.yml`) :

- vérifie le verrou des dépendances (`uv lock --check`) et installe l'environnement figé ;
- vérifie que `requirements.txt` correspond toujours à l'export de `uv.lock` ;
- lance ruff (règles et formatage) et mypy en mode strict sur `src/` ;
- vérifie qu'aucun notebook publié ne contient de données individuelles ;
- exécute les tests avec un seuil de couverture de 80 %, y compris un test d'intégration du
  serveur MLflow sur PostgreSQL ;
- audite les vulnérabilités connues des dépendances figées (pip-audit).

Le workflow `CD` (`.github/workflows/cd.yml`), déclenché sur `main` et sur les étiquettes
`vX.Y.Z`, relance la CI, construit et vérifie une archive de livraison, puis, pour une étiquette
portée par un commit de `main`, publie une release depuis l'environnement GitHub `release`.

## Commandes utiles

Depuis la racine du projet :

| Action | Commande |
|---|---|
| Installer l'environnement | `uv sync --locked` |
| Mettre à jour une dépendance | `uv lock --upgrade-package <paquet>`, puis `uv sync --locked` et régénérer `requirements.txt` |
| Régénérer `requirements.txt` après un changement de `uv.lock` | `uv export --frozen --no-hashes --no-dev --no-emit-project --format requirements-txt -o requirements.txt` |
| Tests et couverture | `uv run pytest --cov` |
| Règles et formatage | `uv run ruff check src tests` ; `uv run ruff format --check src tests` |
| Typage strict | `uv run mypy` |
| Confidentialité des notebooks | `uv run python -m src.notebook_privacy --check notebooks/03_modelisation.ipynb` |
| Serveur et interface MLflow | `powershell -ExecutionPolicy Bypass -File scripts\start_mlflow_server.ps1`, puis `http://127.0.0.1:5000` |

## Licence

MIT, voir [LICENCE](LICENCE).
