# Scoring du risque de défaut de remboursement avec MLflow

Modèle de scoring de crédit entraîné sur le jeu Home Credit Default Risk (Kaggle), suivi,
enregistré et servi en local avec MLflow ; sur le holdout, il réduit le coût métier de 40,9 %
par rapport à l'acceptation de toutes les demandes.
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
│   ├── 01_exploration_donnees.ipynb   analyse exploratoire, valeurs manquantes, stabilité (PSI)
│   ├── 02_preparation_donnees.ipynb   variables, séparation développement / holdout, contrôles
│   ├── 03_modelisation.ipynb          comparaison, optimisation, seuil, SHAP, tracking MLflow
│   └── 04_registry_serving.ipynb      Model Registry, serving MLflow, promotion, stabilité des scores
├── src/                    code nécessaire à l'exécution du projet, et lui seul
│   ├── config.py           chemins, graine, coûts métier, adresse du serveur MLflow
│   ├── dataset.py          téléchargement, séparation holdout, chargement pour la modélisation
│   ├── features.py         agrégation des tables d'historique, jointures contrôlées
│   ├── explain.py          valeurs SHAP (contrôle d'additivité) ; plots.py : graphiques SHAP
│   ├── monitoring.py       indice de stabilité de population (PSI) : variables et scores
│   ├── tracking.py         provenance des runs (commit, code non commité, versions)
│   ├── mlflow_backend.py   initialisation de PostgreSQL et lancement du serveur MLflow
│   └── modeling/
│       ├── train.py        coût métier, seuil, validation croisée, comparaison appariée, métriques
│       ├── predict.py      modèle servi : pipeline + seuil (mlflow.pyfunc)
│       ├── registry.py     enregistrement, alias candidate / champion, garde de promotion
│       └── serving.py      démarrage et arrêt du serveur de scoring (mlflow models serve)
├── scripts/
│   ├── start_mlflow_server.ps1   démarrage du serveur de suivi MLflow
│   └── notebook_privacy.py       outil de publication : retrait des données individuelles
├── tests/                  tests pytest (métier, données, MLflow, SHAP, serving, PSI, notebooks)
├── docs/                   décisions d'architecture (adr/)
├── reports/                copies des notebooks en mode de contrôle (controle/) ; le reste est local
├── .github/                intégration continue (CI, Linux et Windows), livraison (CD)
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

uv crée l'environnement dans `.venv`, seul environnement du projet : les notebooks, le serveur
MLflow et le serveur de scoring l'utilisent tous (dans VS Code, choisir
`.venv\Scripts\python.exe` comme interpréteur et comme noyau).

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
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploration_donnees.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02_preparation_donnees.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/03_modelisation.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/04_registry_serving.ipynb
```

Le notebook 02 écrit `train.parquet`, `holdout.parquet` et `test.parquet` dans `data/processed/`.
L'exécution complète du notebook 03 dure plusieurs heures (durée mesurée : voir son bilan).

Une **exécution de contrôle** vérifie la chaîne en moins d'une heure : 20 % du jeu de
développement, 4 configurations d'hyperparamètres, évaluation sur un jeu de substitution sans
jamais ouvrir le holdout, expérience MLflow distincte (`home-credit-scoring-controle`) et modèle
enregistré sous `home-credit-scoring-controle`. Les copies exécutées sont écrites dans
`reports/controle/`, sans modifier les notebooks :

```powershell
$env:P6_QUICK_RUN = "1"
uv run jupyter nbconvert --to notebook --execute --output-dir reports/controle notebooks/03_modelisation.ipynb
uv run jupyter nbconvert --to notebook --execute --output-dir reports/controle notebooks/04_registry_serving.ipynb
Remove-Item Env:P6_QUICK_RUN
```

Les copies publiées dans `reports/controle/` proviennent de l'exécution de contrôle du
22 décembre 2026, faite sur le commit d2d15ad et publiée par le commit 37ac32e : leur texte
Markdown précède la mise à jour des chiffres datés des notebooks qui a suivi l'exécution
complète, et la prochaine exécution de contrôle les régénère.

Le code (`src/`, `tests/`, `scripts/`, `pyproject.toml`, `uv.lock`) et les cellules de code du
notebook `notebooks/03_modelisation.ipynb` doivent être **commités avant l'exécution
complète** : le run est étiqueté avec son commit (`git_commit`), l'état du code
(`code_non_commite`) et l'identité du notebook 03 avec sa version commitée
(`notebook_commite`). La garde de promotion du notebook 04 refuse un modèle entraîné sur du
code ou un notebook non commité, qu'aucun commit ne reproduirait.

Le dépôt et l'environnement ne doivent pas changer **pendant** l'exécution du notebook 03 : le
dossier `src/` est copié dans le modèle à la partie 10, plusieurs heures après le calcul de la
provenance. Juste avant de journaliser le modèle final, le notebook recalcule la provenance et
s'arrête (`ProvenanceChangedError`, qui nomme chaque tag changé) si, depuis son démarrage :

- le commit courant a changé : nouveau commit, ou passage à une branche ou à un commit
  différent (tag `git_commit`) ;
- un fichier de `src/`, `tests/`, `scripts/`, `pyproject.toml` ou `uv.lock` a été modifié sans
  commit (`code_non_commite` passe de `false` à `true`) ;
- un `uv sync` ou une installation a changé la version de Python ou d'une bibliothèque suivie
  (mlflow, scikit-learn, lightgbm, pandas, numpy, shap : tags `version_*`).

Le run `modele_final` est alors marqué en échec et aucun modèle n'est journalisé : relancer le
notebook 03 depuis le début, sans toucher au dépôt pendant le calcul. Un `git push`, qui ne
déplace pas le commit courant, reste possible. Limite : si le code était déjà non commité au
démarrage, une modification ultérieure n'est pas détectée ; la garde de promotion refuse de
toute façon ce modèle.

Avant tout commit, retirer les sorties qui montrent des clients individuels (vérifié par la CI) :

```powershell
uv run python scripts/notebook_privacy.py --redact (Get-ChildItem notebooks\*.ipynb, reports\controle\*.ipynb).FullName
```

## Entraînement et évaluation du modèle

- **Protocole sans fuite** : 20 % de `application_train` sont mis de côté (holdout stratifié,
  graine 42) avant toute modélisation. Hyperparamètres et seuil sont choisis sur les prédictions
  out-of-fold d'une validation croisée `StratifiedKFold` à 5 plis ; le holdout ne sert qu'à
  l'évaluation finale. Les transformations sont ajustées dans des pipelines scikit-learn, pli par pli.
- **Modèles comparés** : référence triviale, régression logistique, forêt aléatoire,
  HistGradientBoosting, LightGBM et perceptron multicouche (activations ReLU et tanh comparées).
  Les modèles à moins de 1 % du meilleur coût out-of-fold (`COST_EQUIVALENCE_MARGIN`) sont jugés
  équivalents ; le moins coûteux est optimisé, sauf si un autre s'entraîne au moins 1,5 fois plus
  vite (`MIN_SPEEDUP_RATIO`), ce qui rend le choix stable face aux petites variations de temps.
  Ce ratio a été fixé le 8 décembre 2026, après les exécutions des 7 et 8 décembre : il n'était
  pas défini avant les expériences et ne change pas le modèle retenu (ADR-0003).
- **Déséquilibre des classes** : aucune correction, pondération (`class_weight`) et
  sous-échantillonnage limité aux plis d'entraînement sont comparés ; à moins de 1 % du meilleur
  coût, l'option aux probabilités les mieux calibrées (Brier) est retenue.
- **Validation des variables** : chaque bloc de variables est retiré à tour de rôle et comparé à
  la référence pli par pli ; il n'est retiré que si l'écart d'AUC et de coût reste inférieur à
  une erreur-type (règle de l'erreur-type, Hastie, Tibshirani et Friedman). La suppression
  combinée des blocs retenus est contrôlée de la même façon.
- **Hyperparamètres** : 20 configurations LightGBM tirées au hasard (`ParameterSampler`),
  classées par coût métier moyen out-of-fold ; un tableau signale les valeurs retenues restées
  sur une borne de l'espace de recherche. Le nombre d'arbres est fixé par arrêt anticipé sur la
  seule AUC (10 % du pli d'entraînement, patience de 200 itérations), journalisé pour chaque pli.
- **Seuil de décision** : celui qui minimise le coût métier sur les prédictions out-of-fold,
  parmi les seuils de 0,005 à 0,995 (pas de 0,005) ; une probabilité supérieure ou égale au
  seuil donne la classe 1. Il est comparé au seuil théorique de probabilités calibrées,
  COST_FP / (COST_FP + COST_FN) = 1/11.
- **Métriques** : coût métier total et moyen, taux de refus, taux de défaut des demandes
  acceptées, ROC-AUC, PR-AUC, score de Brier, précision, rappel, F1, accuracy, matrice de
  confusion. Une ROC-AUC supérieure à 0,82 est traitée comme suspecte (fuite ou surapprentissage
  à rechercher).
- **Explicabilité** : valeurs SHAP (TreeExplainer) globales et locales, dont l'additivité avec le
  score du modèle est vérifiée, et importance par permutation.
- **Reproductibilité** : graine unique (`RANDOM_STATE = 42`) et LightGBM en mode déterministe
  (`deterministic=True`, `force_col_wise=True`) : mêmes résultats d'une exécution à l'autre pour
  les mêmes données, paramètres et versions, quel que soit le nombre de threads. Un autre système
  ou une autre version de LightGBM peut donner des résultats légèrement différents.

## Résultats

Exécution complète du 22 décembre 2026 (3 h 53 pour le notebook 03 sur le poste de
développement, 50 runs MLflow sous `execution_2026-12-22_1949`), sur une nouvelle version des
données : six indicateurs redondants ne sont plus créés, la dette et la part restant due des
crédits clôturés sont ajoutées (`CLOSED_DEBT_SUM`, `CLOSED_DEBT_RATIO`).

**Modèle retenu** : LightGBM sur les 181 variables, sans correction du déséquilibre (probabilités
calibrées, déséquilibre traité par le seuil), 15 feuilles par arbre, 2 983 arbres, seuil de
décision 0,090. Version 7 de `home-credit-scoring`, alias `champion` ; les versions
précédentes restent enregistrées.

**Retour arrière vers la version 6** (seuil 0,085) : rendre l'alias `champion` à la version 6 **et**
calculer les variables avec le code de préparation de son commit (`faa59c4`). Les versions 4 à 6
attendent six indicateurs que le code actuel ne crée plus : avec l'alias seul, les demandes sont
refusées, en nommant les variables manquantes, et aucun score faux n'est renvoyé.

| | OOF (train, 5 plis) | Holdout (61 503 demandes) |
|---|---|---|
| Coût moyen par demande (FN = 10, FP = 1) | 0,4850 | 0,4774 |
| Coût moyen si toutes les demandes sont acceptées | 0,8073 | 0,8073 |
| ROC-AUC | 0,7898 | 0,7915 |
| PR-AUC | 0,2808 | 0,2956 |
| Taux de refus | 27,8 % | 27,4 % |
| Taux de défaut des demandes acceptées | 3,62 % | 3,55 % |
| Rappel / précision de la classe 1 | 0,676 / 0,196 | 0,681 / 0,200 |

- **Coût métier** : -40,9 % sur le holdout par rapport à l'acceptation de toutes les demandes.
  Au seuil de 0,5, le même modèle coûterait 0,7715 par demande en OOF (0,7 % de refus), avec une
  meilleure accuracy (0,920 contre 0,750) : l'accuracy ne mesure pas le coût.
- **Choix mesurés** : LightGBM et HistGradientBoosting sont équivalents (écart de coût de
  0,04 %), LightGBM est 2,3 à 3,3 fois plus rapide selon l'exécution ; « aucune correction » et
  pondération des classes sont équivalentes (0,7 %), la première a le meilleur Brier (0,066 contre
  0,171) ; aucun des 14 blocs de variables testés n'est retiré ; le seuil optimal (0,090) est
  proche du seuil théorique 1/11.
- **Contrôles** : AUC d'apprentissage 0,842 contre 0,792 sur le holdout, aucune AUC de validation
  ni de holdout au-dessus de 0,82 ; valeurs du holdout stables d'une exécution à l'autre (AUC de
  0,7912 à 0,7918, coût de 0,4774 à 0,4815), identiques au millionième entre les exécutions des 7,
  10 et 20 décembre, faites sur les mêmes données.
- **Limites** : le holdout a déjà été lu par des exécutions antérieures (mesure confirmatoire) ;
  le coût OOF du modèle retenu est optimiste (sélection sur les mêmes plis) ; le seuil dépend du
  rapport de coût supposé (seuil optimal de 0,16 pour un rapport de 5, de 0,045 pour 20) ; le
  modèle est moins bon sur les crédits renouvelables (AUC 0,768) et utilise le genre (ADR-0011) :
  parmi les demandes sans défaut, 31,9 % des hommes sont refusés contre 19,9 % des femmes (mesures
  par cohorte, notebook 03, partie 8) ; le serving n'est testé qu'en local.

Lectures détaillées et bilans : notebooks 03 (parties 2 à 12) et 04 (partie 7).

## Tracking MLflow

Le serveur de suivi tourne sur `http://127.0.0.1:5000` (interface web à la même adresse). Il
enregistre les métadonnées dans PostgreSQL et les fichiers dans `mlartifacts/`.

Dans l'expérience `home-credit-scoring`, chaque exécution du notebook 03 ouvre un run parent
(`execution_<date>_<heure>`) qui contient un run imbriqué par expérience. Chaque run porte un
nom, une description et des étiquettes (`etape`, `execution`) : le filtre
`tags.execution = '<nom>'` isole une exécution dans l'interface.

Chaque run de validation croisée journalise les paramètres (modèle, hyperparamètres, gestion du
déséquilibre, validation croisée, coûts, version des données, prétraitement), les métriques
out-of-fold et par pli (AUC, coût) dont le seuil optimal, et une figure de diagnostic (matrice
de confusion, courbes ROC et précision-rappel, coût selon le seuil). `mlflow.lightgbm.autolog`
n'est activé que pour l'ajustement du modèle final (run `apprentissage_modele_final` : courbe
d'AUC de l'arrêt anticipé, importance native) ; dans les validations croisées, il journaliserait
un modèle inutile à chaque pli. Le run `modele_final` ajoute le seuil retenu, les métriques du
holdout, les figures de calibration et SHAP, les importances, la politique de décision et le
modèle. Tous les runs portent des étiquettes de provenance (commit Git, code non commité,
versions des bibliothèques, système et processeur, empreinte du notebook et son identité avec
la version commitée : `notebook_commite`).

## Model Registry et serving

Le modèle retenu est enregistré sous le nom `home-credit-scoring`. C'est un modèle
`mlflow.pyfunc` (`src/modeling/predict.py`) qui embarque le pipeline et le seuil : pour chaque
demande, il renvoie `probability`, `prediction` et `threshold`. Le seuil, les coûts et les
performances sont aussi documentés dans les étiquettes de la version.

Le notebook 04 :

1. enregistre la version issue du run final et lui pose l'alias `candidate` ;
2. démarre le serveur de scoring sur le port 5001 (`src/modeling/serving.py`) et l'interroge en
   REST (journal : `reports/serving.log`), avec des requêtes écrites à la précision complète
   (`ScoringServer.request_body` ; `DataFrame.to_json` arrondit les flottants, ce qui peut changer
   un score). Il vérifie le format de la réponse, la cohérence avec les prédictions
   du notebook 03 (sur 2 000 demandes du holdout en lot : écart de probabilité inférieur à 1e-9
   et décisions identiques ; sur 50 demandes envoyées une par une : même écart de probabilité),
   l'application du seuil enregistré et le rejet d'une requête incomplète ;
3. promeut la version en `champion` par `ModelRegistryManager.promote`, sous le contrôle d'une
   garde : ROC-AUC non suspecte, serving validé, coût inférieur à la meilleure politique triviale,
   écart de coût out-of-fold / holdout sous trois erreurs-types de cet écart (environ 0,022),
   code et notebook 03 commités et, face au champion en place,
   mêmes données et mêmes coûts (sinon la promotion est refusée et reste une décision manuelle,
   sauf nouvelle version des données de la même partie développement, vérifiée par le
   notebook 04 : tag `motif_promotion`)
   et coût out-of-fold au plus 1 % au-dessus du sien (marge d'équivalence pratique
   `COST_EQUIVALENCE_MARGIN`, fixée à l'avance). Le champion remplacé est noté
   pour un éventuel retour arrière (conditions : partie Résultats) ; l'alias `candidate` est retiré. En cas de refus, le motif
   est affiché et consigné sur la version (`validation = refusee`, tag `motif_refus`) et le
   champion en place reste servi ;
4. mesure la stabilité des scores des demandes de `application_test` par rapport au jeu
   d'évaluation (PSI et taux de refus), consignée sur la version comme point de départ du suivi
   de la dérive.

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
- lance ruff (règles sur `src/`, `scripts/`, `tests/` et les notebooks ; formatage sur les trois
  dossiers, les notebooks n'étant jamais reformatés), puis mypy en mode strict sur `src/` et
  `scripts/` ;
- vérifie qu'aucun notebook publié ne contient de données individuelles ;
- exécute les tests sous Linux avec un seuil de couverture de 80 %, y compris un test
  d'intégration du serveur MLflow sur PostgreSQL ;
- exécute les tests sous Windows, système de développement du projet (démarrage réel d'un
  serveur de scoring compris) ;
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
| Tests rapides, sans démarrage de serveur ni de base | `uv run pytest -m "not integration"` |
| Règles et formatage | `uv run ruff check src scripts tests notebooks` ; `uv run ruff format --check src scripts tests` (notebooks analysés, jamais reformatés) |
| Typage strict | `uv run mypy` |
| Confidentialité des notebooks | `uv run python scripts/notebook_privacy.py --check (Get-ChildItem notebooks\*.ipynb, reports\controle\*.ipynb).FullName` |
| Serveur et interface MLflow | `powershell -ExecutionPolicy Bypass -File scripts\start_mlflow_server.ps1`, puis `http://127.0.0.1:5000` |

## Licence

MIT, voir [LICENCE](LICENCE).
