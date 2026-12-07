# ADR-0007 : Serveur MLflow sur PostgreSQL et stockage des artefacts

**Date** : 2026-12-07
**Statut** : acceptée

## Contexte

Le Model Registry et la promotion par alias sont demandés. En MLflow 3.x, le stockage en fichiers
(`mlruns/`) est en mode maintenance et refusé par défaut pour le registre : il faut un backend de
métadonnées en base de données. Les notebooks, l'interface, le serving et les tests doivent
partager le même suivi, sans que le mot de passe de la base apparaisse dans le code ou les
notebooks.

## Décision

- Un **serveur de suivi MLflow** (`mlflow server`) tourne sur `http://127.0.0.1:5000`, démarré
  par `scripts/start_mlflow_server.ps1` (`python -m src.mlflow_backend serve`), avec un seul
  processus de travail.
- **Métadonnées** (expériences, runs, Model Registry, alias) : base PostgreSQL dédiée. L'URI de
  la base (`MLFLOW_BACKEND_STORE_URI`, mot de passe compris) n'est lue que par le serveur, dans
  `.env` (hors Git) ; elle est masquée dans les messages (`BackendStoreUri`).
- **Artefacts** : servis par le serveur (`--serve-artifacts`), stockés dans `mlartifacts/` à la
  racine du projet ; les expériences pointent vers `mlflow-artifacts:/`, indépendant du chemin local.
- Les notebooks et `mlflow models serve` ne connaissent que l'adresse HTTP (`MLFLOW_TRACKING_URI`).
- La commande `mlflow ui` n'est pas utilisée : elle ouvre la même interface mais ne fournit ni le
  backend partagé ni le service des artefacts ; l'interface est celle du serveur.

## Alternatives étudiées

### Alternative 1 : stockage en fichiers (`mlruns/`)
- **Avantages** : aucune base à gérer.
- **Inconvénients** : mode maintenance, registre refusé par défaut en MLflow 3.x.
- **Raison du rejet** : incompatible avec le Model Registry.

### Alternative 2 : SQLite (`mlflow.db`)
- **Avantages** : un fichier, aucune installation.
- **Inconvénients** : accès concurrents mal gérés (interface, notebook et serving en même temps) ;
  chemin absolu de la base et des artefacts lié au poste.
- **Raison du rejet** : utilisée dans une version précédente, remplacée par PostgreSQL ; l'ancienne
  base a été supprimée le 2026-12-07.

## Conséquences

### Positives
- Accès concurrents fiables ; architecture identique à un serveur partagé : pour une équipe, seul
  l'hébergement change (serveur distant, stockage objet pour les artefacts).

### Négatives
- PostgreSQL à installer et une base à créer avant le premier démarrage (le script crée les
  tables, pas la base).

### Risques
- Serveur non démarré : les notebooks échouent dès la connexion, avec l'adresse attendue ; la CI
  teste le serveur sur une base PostgreSQL jetable.
