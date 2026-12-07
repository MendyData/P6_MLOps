# Tutoriel d'exécution du projet P6 (scoring crédit avec MLflow)

Ce document explique, commande par commande, comment faire tourner le projet sous Windows 11 :
environnement, serveur MLflow, notebooks, interface web, Model Registry, serving, tests et arrêt
propre. Toutes les commandes sont à lancer dans PowerShell, **depuis la racine du projet** ;
chacune indique le résultat attendu.

---

## 1. Architecture

```
                    navigateur : http://127.0.0.1:5000 (interface MLflow)
                                   |
notebooks 03 / 04  --HTTP-->  serveur MLflow (port 5000)  --SQL-->  PostgreSQL (port 5432)
(environnement .venv)          |                                    base mlflow_db : expériences,
                               |                                    runs, Model Registry, alias
                               +--> mlartifacts\ : modèles, figures, tables (fichiers)

client REST (Invoke-RestMethod)  --HTTP-->  serveur de scoring MLflow (port 5001)
                                            modèle models:/home-credit-scoring@champion
```

| Processus | Rôle | Port | Lancé par |
|---|---|---|---|
| PostgreSQL | Métadonnées MLflow (runs, paramètres, métriques, registre) | 5432 | Service Windows |
| Serveur de suivi MLflow | API de suivi, Model Registry, interface web, service des artefacts | 5000 | `scripts\start_mlflow_server.ps1` |
| Serveur de scoring MLflow | Sert un modèle du registre en REST (`/ping`, `/invocations`) | 5001 | `mlflow models serve` (ou le notebook 04) |

Un seul environnement Python : `.venv`, créé par uv à partir de `uv.lock` (Python 3.11.16,
MLflow 3.18.0, LightGBM 4.7.0, scikit-learn 1.9.1, pandas 3.1.2, SHAP 0.51.0). Notebooks,
serveur MLflow et serveur de scoring l'utilisent tous. Choix et alternatives : `docs/adr/`.

---

## 2. Installation (une seule fois)

### 2.1 Environnement Python

Prérequis : [uv](https://docs.astral.sh/uv/) installé.

```powershell
uv sync --locked
```

Résultat attendu : `Resolved ... packages`, puis `Installed ...` ou `Checked ...`. `--locked`
échoue si `uv.lock` ne correspond plus à `pyproject.toml` : c'est voulu. Vérification :

```powershell
uv run python -c "import sys, mlflow, lightgbm; print(sys.prefix, mlflow.__version__, lightgbm.__version__)"
```

Résultat attendu : un chemin qui finit par `\.venv`, puis `3.18.0 4.7.0`.

Dans VS Code, choisir `.venv\Scripts\python.exe` comme interpréteur et comme noyau des notebooks.

### 2.2 Configuration `.env`

```powershell
Copy-Item .env.example .env
notepad .env
```

Renseigner au minimum `MLFLOW_BACKEND_STORE_URI` (mot de passe sans `@ : / %`, ou encodé pour
une URL). `MLFLOW_TRACKING_URI`, `COST_FN`, `COST_FP` et `KAGGLE_API_TOKEN` sont facultatifs.
`.env` n'est jamais versionné.

### 2.3 Base PostgreSQL

Le script du serveur crée les tables MLflow, pas la base ni l'utilisateur. Avec le compte
administrateur `postgres` (mot de passe demandé par `psql`), en adaptant le chemin à la version
installée :

```powershell
& "C:\Program Files\PostgreSQL\19\bin\psql.exe" -U postgres -h localhost -c "CREATE USER mlflow_user WITH PASSWORD 'MOT_DE_PASSE';"
& "C:\Program Files\PostgreSQL\19\bin\psql.exe" -U postgres -h localhost -c "CREATE DATABASE mlflow_db OWNER mlflow_user;"
```

Résultat attendu : `CREATE ROLE`, puis `CREATE DATABASE`. Utiliser les mêmes valeurs dans `.env`.

### 2.4 Données Kaggle

Les 9 fichiers CSV de la compétition doivent être directement dans `data\raw\`.
Téléchargement automatique, après acceptation du règlement sur Kaggle et avec
`KAGGLE_API_TOKEN` dans `.env` :

```powershell
uv run python -m src.dataset
```

Résultat attendu : `Get-ChildItem data\raw\*.csv` liste les fichiers de la compétition.

---

## 3. Démarrer une séance de travail

### 3.1 Vérifier PostgreSQL

```powershell
Get-Service postgresql*
```

Résultat attendu : `Status` = `Running`. Sinon, dans un PowerShell lancé en administrateur :
`Start-Service <nom du service>`.

### 3.2 Terminal 1 : serveur de suivi MLflow (à laisser ouvert)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_mlflow_server.ps1
```

Le script lit l'URI PostgreSQL dans `.env` sans l'afficher, crée ou vérifie le schéma MLflow,
puis lance `mlflow server` sur `127.0.0.1:5000` avec `--serve-artifacts` (fichiers dans
`mlartifacts\`). Résultat attendu, après 30 à 60 secondes :

```
Backend MLflow : postgresql://mlflow_user:***@localhost:5432/mlflow_db
...
INFO:     Uvicorn running on http://127.0.0.1:5000 (Press CTRL+C to quit)
```

Messages sans gravité : `mlflow.agent.hint` (désactivable par `$env:MLFLOW_DISABLE_AGENT_HINT = "1"`),
`StarletteDeprecationWarning`, `MLflow job execution requirements not met`.

**`mlflow ui` ou `mlflow server` ?** Les deux ouvrent la même interface web. `mlflow ui` sert à
consulter un suivi local ; le projet a besoin de ce qu'ajoute `mlflow server` : un backend en
base de données (obligatoire pour le Model Registry en MLflow 3.x), le service des artefacts et
une adresse unique pour les notebooks, l'interface et le serving. Ne pas lancer `mlflow ui` sans
argument à la racine : il créerait un suivi local vide, distinct de la base PostgreSQL.

### 3.3 Vérifier que le serveur répond (autre terminal)

```powershell
Invoke-RestMethod http://127.0.0.1:5000/health
```

Résultat attendu : `OK`. L'interface est à l'adresse http://127.0.0.1:5000.

---

## 4. Exécuter les notebooks

### 4.1 Ordre et rôle

| Notebook | Rôle | Produit | Durée |
|---|---|---|---|
| `01_exploration_donnees.ipynb` | Analyse exploratoire, manquants, stabilité train / test (PSI) | fiches de décision | quelques minutes |
| `02_preparation_donnees.ipynb` | Variables agrégées, séparation développement / holdout, contrôles de jointure et de fuite | `train.parquet`, `holdout.parquet`, `test.parquet` | quelques minutes |
| `03_modelisation.ipynb` | Comparaison, déséquilibre, validation des variables, hyperparamètres, seuil, holdout, SHAP | runs MLflow, `holdout_predictions.parquet` | plusieurs heures (2 h 53 le 7 décembre 2026, processeur 6 cœurs, 16 Go de mémoire) |
| `04_registry_serving.ipynb` | Model Registry, serving, promotion, stabilité des scores | versions et alias du modèle | environ une minute |

### 4.2 Exécution de contrôle (vérifier la chaîne, moins d'une heure)

20 % du développement, 4 configurations d'hyperparamètres, jeu d'évaluation de substitution
(le holdout n'est jamais ouvert), expérience et modèle distincts (`home-credit-scoring-controle`).
Les copies exécutées vont dans `reports\controle\`, sans modifier les notebooks :

```powershell
$env:P6_QUICK_RUN = "1"
uv run jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir reports/controle notebooks/03_modelisation.ipynb
uv run jupyter nbconvert --to notebook --execute --output-dir reports/controle notebooks/04_registry_serving.ipynb
Remove-Item Env:P6_QUICK_RUN
```

Résultat attendu : `[NbConvertApp] Writing ... reports\controle\03_modelisation.ipynb`, sans
`CellExecutionError`. Les métriques du contrôle ne sont jamais des résultats.

### 4.3 Exécution complète

**Commiter d'abord le code** (`src`, `tests`, `scripts`, `pyproject.toml`, `uv.lock`) : chaque
run est étiqueté avec le commit, et la garde de promotion du notebook 04 refuse un modèle
entraîné sur du code non commité, qu'aucun commit ne reproduirait. Vérification :

```powershell
git status --short src tests scripts pyproject.toml uv.lock
```

Résultat attendu : aucune ligne. Puis, sans `P6_QUICK_RUN` :

```powershell
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploration_donnees.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02_preparation_donnees.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/03_modelisation.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/04_registry_serving.ipynb
```

Pendant l'exécution du notebook 03, ne modifier ni le code suivi ni les cellules de code du
notebook 03 : le notebook 04 vérifie que le run final vient de la version du notebook 03
présente dans le dépôt (empreinte `notebook_sha`).

### 4.4 Exécution interactive (VS Code)

Ouvrir le notebook, choisir le noyau `.venv`, puis « Run All ». Le serveur de scoring du
notebook 04 fonctionne aussi depuis un noyau lancé par l'éditeur : `ScoringServer`
(`src\modeling\serving.py`) place les exécutables de `.venv` en tête du PATH du serveur.

### 4.5 Avant un commit : retirer les données individuelles

```powershell
uv run python scripts/notebook_privacy.py --redact (Get-ChildItem notebooks\*.ipynb, reports\controle\*.ipynb).FullName
uv run python scripts/notebook_privacy.py --check (Get-ChildItem notebooks\*.ipynb, reports\controle\*.ipynb).FullName
```

Résultat attendu pour `--check` : aucune ligne, code de sortie 0. La CI fait le même contrôle.

---

## 5. Utiliser l'interface MLflow (livrable 1 : captures)

### 5.1 Organisation des runs

Chaque exécution du notebook 03 crée un run parent `execution_<date>_<heure>` (suffixe
`_controle` en mode de contrôle), qui contient un run par expérience. Chaque run a un nom, une
description (visible dans l'onglet du run) et des tags :

| Tag | Valeurs |
|---|---|
| `execution` | nom de l'exécution (affiché en tête du notebook 03) |
| `etape` | `comparaison_modeles`, `desequilibre`, `validation_variables`, `hyperparametres`, `apprentissage_final`, `modele_final` |
| `git_commit`, `code_non_commite`, `notebook_sha` | provenance du run |

### 5.2 Filtres utiles (barre de recherche de l'expérience `home-credit-scoring`)

| Objectif | Filtre |
|---|---|
| Une exécution | `tags.execution = 'execution_AAAA-MM-JJ_HHMM'` |
| Une étape d'une exécution | `tags.execution = '...' and tags.etape = 'hyperparametres'` |
| Les modèles finaux | `tags.etape = 'modele_final'` |

Déplier le run parent pour voir ses runs imbriqués ; ajouter les colonnes `cost_mean`,
`roc_auc`, `threshold`, `refusal_rate` ; trier par `cost_mean`.

### 5.3 Captures du livrable 1

Dossier à déposer : `Mendy_Angele_1_screenshots_122026`.

1. Liste des runs de l'exécution complète (run parent déplié), colonnes `cost_mean`, `roc_auc`,
   `threshold` ajoutées, triée par `cost_mean`.
2. Comparaison des runs `comparaison_*` (bouton **Compare**) : paramètres et métriques côte à côte.
3. Recherche d'hyperparamètres : vue **Compare**, graphique en coordonnées parallèles
   (hyperparamètres vers `cost_mean`).
4. Run `apprentissage_modele_final` : courbe d'AUC de l'arrêt anticipé (autolog LightGBM).
5. Run `modele_final` : description, métriques du holdout, onglet **Artifacts**
   (`holdout_diagnostics.png`, `decision_policy.json`, `shap_global_beeswarm.png`, modèle).
6. Onglet **Models** : `home-credit-scoring`, ses versions, les alias `champion` et `candidate`,
   les tags de la version (seuil, coûts, métriques, `psi_scores_test`).
7. Terminal du test de serving (section 8) : requête et réponse JSON.

Recadrer les captures sur l'interface (pas de chemin personnel ni d'onglet sans rapport).

---

## 6. Inspecter le Model Registry en ligne de commande

```powershell
uv run python -c "import mlflow; mlflow.set_tracking_uri('http://127.0.0.1:5000'); c = mlflow.MlflowClient(); print(c.get_registered_model('home-credit-scoring').aliases); [print(v.version, v.run_id[:8], v.tags.get('validation'), v.tags.get('threshold')) for v in c.search_model_versions(\"name='home-credit-scoring'\")]"
```

Résultat attendu : le dictionnaire des alias (`champion`, éventuellement `candidate`), puis une
ligne par version : numéro, run d'origine, état de validation (`valide`, `refusee`,
`en_attente`) et seuil.

---

## 7. Cycle de vie du modèle

### 7.1 Alias et tags

| Alias / tag | Signification | Posé par |
|---|---|---|
| alias `candidate` | version en cours de contrôle | notebook 04, partie 3 |
| tag `serving_checked = true` | les contrôles du serving sont passés | notebook 04, partie 4 |
| alias `champion` + tag `validation = valide` | version retenue, servie par défaut | `ModelRegistryManager.promote`, si la garde l'autorise |
| tag `validation = refusee` + `motif_refus` | refus de la garde | `promote` |
| tag `previous_champion` | champion remplacé, pour un retour arrière | `promote` |
| tags `psi_scores_test`, `taux_refus_test` | stabilité des scores sur `application_test` | notebook 04, partie 5 |

Les stages `Staging` / `Production` sont dépréciés depuis MLflow 2.9 : le projet utilise les alias.

### 7.2 Garde de promotion

La garde (`PromotionGuard`, `src\modeling\registry.py`) refuse une version si : AUC holdout
supérieure à 0,82, serving non attesté, coût supérieur à la meilleure politique sans modèle,
écart de coût OOF / holdout supérieur à 0,05, code non commité, ou, face au champion en place,
données ou coûts différents, ou coût OOF supérieur de plus de 1 % à celui du champion
(`COST_EQUIVALENCE_MARGIN`, `src\config.py`). Le motif est affiché et consigné sur la version ; le champion en place reste
servi.

### 7.3 Retour arrière

```powershell
uv run python -c "import mlflow; mlflow.set_tracking_uri('http://127.0.0.1:5000'); mlflow.MlflowClient().set_registered_model_alias('home-credit-scoring', 'champion', 'NUMERO_DE_VERSION')"
```

Un serveur de scoring déjà démarré garde le modèle chargé : le redémarrer (section 8).

---

## 8. Tester le serving MLflow à la main

### 8.1 Terminal 2 : démarrer le serveur de scoring (à laisser ouvert)

Le serveur de suivi (section 3.2) doit tourner : le serving télécharge le modèle depuis lui.

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
uv run mlflow models serve -m "models:/home-credit-scoring@champion" --env-manager local --host 127.0.0.1 --port 5001
```

- `models:/home-credit-scoring@champion` : la version désignée par l'alias, pas un numéro figé ;
- `--env-manager local` : réutilise `.venv` au lieu de recréer un environnement ;
- `MLFLOW_TRACKING_URI` est nécessaire : `mlflow models serve` ne lit pas `.env` ;
- `uv run` place `.venv\Scripts` dans le PATH, où MLflow trouve `uvicorn`.

Résultat attendu : `Uvicorn running on http://127.0.0.1:5001`.

### 8.2 Terminal 3 : interroger le serveur

```powershell
Invoke-WebRequest http://127.0.0.1:5001/ping -UseBasicParsing | Select-Object StatusCode
```

Résultat attendu : `200`.

```powershell
$reponse = Invoke-RestMethod -Uri http://127.0.0.1:5001/invocations -Method Post -ContentType "application/json" -InFile data\interim\exemple_requete.json
$reponse.predictions | Format-Table
```

Résultat attendu : 3 lignes avec `probability` (entre 0 et 1), `prediction` (1 si
`probability >= threshold`, refus) et `threshold` (seuil de la version). `exemple_requete.json`
est écrit par le notebook 04 (3 demandes du jeu d'évaluation) ; il contient des données Kaggle et
n'est pas versionné.

Rejet d'une requête incomplète :

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:5001/invocations -Method Post -ContentType "application/json" -Body '{"dataframe_split": {"columns": ["EXT_SOURCE_1"], "data": [[0.5]]}}'
```

Résultat attendu : erreur HTTP 400, message `INVALID_PARAMETER_VALUE ... Failed to enforce schema`.

### 8.3 Arrêter le serveur de scoring

`Ctrl+C` dans le terminal 2.

---

## 9. Tests et qualité du code

| Contrôle | Commande | Résultat attendu |
|---|---|---|
| Tests et couverture | `uv run pytest --cov` | tous les tests passent, couverture d'au moins 80 % (sinon échec) ; environ 7 minutes |
| Règles de style | `uv run ruff check src scripts tests` | `All checks passed!` |
| Formatage | `uv run ruff format --check src scripts tests` | `... files already formatted` |
| Typage strict | `uv run mypy` | `Success: no issues found` |
| Verrou cohérent | `uv lock --check` | aucune erreur |

Le test d'intégration PostgreSQL (`tests\test_mlflow_server_postgres.py`) est ignoré en local :
il ne s'exécute qu'avec une base jetable désignée par `P6_TEST_POSTGRES_URI` (cas de la CI) et
ne touche jamais la base du projet. Le test du serveur de scoring (`tests\test_serving.py`)
démarre un vrai serveur sur un petit modèle (environ une minute).

---

## 10. Arrêter proprement

1. `Ctrl+C` dans le terminal du serving (port 5001), puis dans celui du serveur MLflow (port 5000).
2. Vérifier qu'aucun port ne reste occupé :

```powershell
Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { $_.LocalPort -in 5000, 5001 }
```

Résultat attendu : aucune ligne. Sinon, arrêter le processus et ses enfants :
`taskkill /PID <OwningProcess> /T /F`. PostgreSQL peut rester démarré.

---

## 11. Dépannage

| Symptôme | Cause | Solution |
|---|---|---|
| `[WinError 2] Le fichier spécifié est introuvable` au lancement de `mlflow models serve` | Sous Windows, `--env-manager local` lance `uvicorn` par son nom : `.venv\Scripts` doit être dans le PATH | Lancer avec `uv run` (section 8.1). Le notebook 04 passe par `ScoringServer`, qui le fait lui-même |
| `ERREUR : le port 5000 est déjà occupé` | Un serveur MLflow tourne déjà | Réutiliser ce serveur, ou l'arrêter (section 10) |
| `MLFLOW_BACKEND_STORE_URI n'est pas définie` | `.env` absent ou ligne vide | Section 2.2 |
| Erreur de connexion PostgreSQL au démarrage | Service arrêté, base ou utilisateur absents, mot de passe faux | Sections 3.1 et 2.3 |
| Le notebook 03 annonce `exécution rapide : True` | `P6_QUICK_RUN` resté posé dans la session | `Remove-Item Env:P6_QUICK_RUN` |
| Le notebook 04 refuse le run (`notebook_sha`) | Les cellules de code du notebook 03 ont changé depuis son exécution | Réexécuter le notebook 03 |
| Version non promue (notebook 04) | La garde refuse la version ; motif dans le tag `motif_refus` | Lire le motif (section 7.2) ; si le code n'était pas commité, commiter puis réexécuter le notebook 03 |
| `l'exécution de scripts est désactivée sur ce système` | Stratégie d'exécution PowerShell | Garder `powershell -ExecutionPolicy Bypass -File ...` |

---

## 12. Aide-mémoire

```powershell
# Terminal 1 : serveur MLflow (interface et API sur http://127.0.0.1:5000)
powershell -ExecutionPolicy Bypass -File scripts\start_mlflow_server.ps1

# Terminal 2 : notebooks (code commité au préalable)
uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/03_modelisation.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/04_registry_serving.ipynb

# Terminal 2 : serving du champion (http://127.0.0.1:5001)
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
uv run mlflow models serve -m "models:/home-credit-scoring@champion" --env-manager local --host 127.0.0.1 --port 5001

# Terminal 3 : test du serving
Invoke-RestMethod -Uri http://127.0.0.1:5001/invocations -Method Post -ContentType "application/json" -InFile data\interim\exemple_requete.json

# Qualité
uv run pytest --cov
uv run ruff check src scripts tests
uv run mypy
```
