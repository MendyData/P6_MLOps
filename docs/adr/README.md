# Décisions d'architecture (ADR)

Chaque fichier consigne une décision technique du projet : son contexte, la décision, les
alternatives étudiées et leurs conséquences. Les choix de modélisation mesurés (modèle retenu,
variables, hyperparamètres, seuil) sont justifiés dans les notebooks, par leurs résultats ; les
ADR fixent les règles qui encadrent ces choix. Gabarit : [template.md](template.md).

| ADR | Titre | Statut | Date |
|-----|-------|--------|------|
| [0001](0001-structure-du-depot.md) | Structure du dépôt et place du code | acceptée | 2026-12-07 |
| [0002](0002-environnement-et-dependances.md) | Environnement et dépendances gérés par uv | acceptée | 2026-12-07 |
| [0003](0003-protocole-evaluation.md) | Protocole d'évaluation (holdout, plis, comparaisons) | acceptée | 2026-12-07 |
| [0004](0004-cout-metier-et-seuil.md) | Coût métier et seuil de décision | acceptée | 2026-12-07 |
| [0005](0005-arret-anticipe-et-modele-final.md) | Arrêt anticipé de LightGBM et modèle final | acceptée | 2026-12-07 |
| [0006](0006-pretraitement-et-variables.md) | Construction des variables et prétraitement | acceptée | 2026-12-07 |
| [0007](0007-backend-mlflow-et-artefacts.md) | Serveur MLflow sur PostgreSQL et stockage des artefacts | acceptée | 2026-12-07 |
| [0008](0008-journalisation-mlflow.md) | Journalisation MLflow et provenance des runs | acceptée | 2026-12-07 |
| [0009](0009-modele-servi-et-serving.md) | Modèle servi, serving local et promotion | acceptée | 2026-12-07 |
| [0010](0010-regroupement-en-classes.md) | Regroupement des fonctions en classes et compatibilité des modèles enregistrés | acceptée | 2026-12-08 |
| [0011](0011-genre-conserve-et-cohortes.md) | Genre conservé dans les variables du modèle et mesures par cohorte | acceptée | 2026-12-10 |
