# ADR-0010 : Regroupement des fonctions en classes et compatibilité des modèles enregistrés

**Date** : 2026-12-08
**Statut** : acceptée

## Contexte

La convention du projet demande de regrouper fonctions, nommage et typage dans des classes. La
revue du 8 décembre comptait 41 fonctions libres dans `src` et `scripts`. Le regroupement ne doit
changer aucun résultat : la relance complète doit reproduire la version 4 du registre (seuil,
coût et AUC du holdout), et la version 4, champion en place, doit rester rechargeable pour un
retour arrière. Or ses fichiers sérialisés désignent une fonction par son chemin
(`src.modeling.train._one_hot_name`, passée au `OneHotEncoder`).

## Décision

- Chaque fonction libre devient une méthode de classe, corps inchangé :

  | Module | Classes |
  |---|---|
  | `src/config.py` | `ProjectEnvironment` (fichier .env, coûts, URI de suivi, Kaggle), instance `PROJECT_ENVIRONMENT` |
  | `src/dataset.py` | `KaggleDownloader`, `HoldoutSplitter`, `FileFingerprint` (lecture par blocs, même empreinte) |
  | `src/features.py` | `TableFeatures` (une méthode par table), `FeatureBuilder` (assemblage, contrôles de cardinalité) |
  | `src/modeling/train.py` | `BusinessCost`, `ScoreEvaluator`, `Preprocessing`, `PipelineFitting`, `CrossValidation` |
  | `src/explain.py` | `ShapExplainer._sigmoid` (méthode statique) |
  | `src/mlflow_backend.py` | `BackendCli` ; la commande `python -m src.mlflow_backend` ne change pas |
  | `scripts/notebook_privacy.py` | `PrivacyCli` ; la commande de la CI ne change pas |

- Méthodes statiques quand il n'y a pas d'état ; dataclass figée quand des paramètres
  accompagnent les calculs (`BusinessCost(cost_fn, cost_fp)`, `FeatureBuilder(raw_dir)`,
  `KaggleDownloader(raw_dir, competition_dir, authenticate)`).
- Les coûts métier forment un objet unique, `BusinessCost`, au lieu de paramètres répétés dans
  chaque fonction. `CVResult` garde le `BusinessCost` qui l'a jugé ; `PairedComparison` refuse
  deux validations croisées aux coûts différents (cas qui ne pouvait pas se produire avant, les
  coûts étant toujours ceux de la configuration, mais qui fausserait la comparaison).
- `CrossValidation.out_of_fold` remplace `cross_validate_oof` : le contrôle des notebooks
  (`tests/test_notebooks_contract.py`) repère les entraînements par nom de méthode, et un nom
  générique comme `run` y aurait été confondu avec d'autres appels.
- **Exception unique** : l'alias de module `_one_hot_name = Preprocessing.one_hot_name` reste
  dans `src/modeling/train.py`. Les modèles enregistrés avant le regroupement le désignent par
  ce nom ; un test (`test_nom_one_hot_rechargeable_par_les_modeles_deja_enregistres`, dans
  `tests/test_training.py`) en garde la présence et l'identité.

## Alternatives étudiées

### Alternative 1 : garder les fonctions libres
- **Avantages** : aucun changement, aucun risque de régression.
- **Inconvénients** : contraire à la convention du projet ; coûts métier passés à la main dans
  chaque appel.
- **Raison du rejet** : choix du 8 décembre de restructurer maintenant, avant la relance
  complète des notebooks.

### Alternative 2 : supprimer l'alias et réenregistrer la version 4
- **Avantages** : aucun nom hérité dans le module.
- **Inconvénients** : la version 4 telle qu'elle a été promue ne serait plus rechargeable ; un
  réenregistrement créerait une autre version, sans la traçabilité de l'originale.
- **Raison du rejet** : le retour arrière vers le champion en place doit rester possible.

### Alternative 3 : classes à état pour la validation croisée (plis gardés dans l'objet)
- **Avantages** : `CrossValidation(folds).out_of_fold(pipeline, X, y)` éviterait de repasser
  les plis.
- **Inconvénients** : réécriture plus large du notebook 03, hors du périmètre « sans changement
  de comportement ».
- **Raison du rejet** : reportée ; les méthodes statiques suffisent à la convention.

## Conséquences

### Positives
- Coûts métier explicites et portés par les résultats qu'ils jugent.
- Dépendances injectables dans les tests (`KaggleDownloader`, `ProjectEnvironment`) au lieu de
  remplacer des attributs de module.
- Vérifications faites : corps des fonctions identiques avant et après (comparaison des arbres
  syntaxiques, seules les différences attendues sur les coûts) ; version 4 rechargée avec le code
  restructuré, prédictions du holdout identiques à la référence (écart maximal nul) ; suite de
  tests et couverture au moins égales.

### Négatives
- L'empreinte du code du notebook 03 change : les runs déjà enregistrés ne correspondent plus au
  notebook actuel (contrôle de provenance), d'où la relance complète prévue.
- Expressions d'appel plus longues dans les notebooks (`BusinessCost().best_threshold(...)`).

### Risques
- Suppression de l'alias lors d'un nettoyage : le test dédié échoue.
- Les modèles enregistrés à partir de maintenant référencent `Preprocessing.one_hot_name` :
  renommer cette classe ou cette méthode casserait leur rechargement. La même règle s'applique
  donc à ce nom (alias à garder en cas de renommage).
- Une dataclass affiche tous ses champs dans son `repr` (traces d'erreur, sorties de notebook,
  différences affichées par pytest). Tout champ qui porte un secret, ou un objet qui en porte
  (`ProjectEnvironment.environ`, la méthode liée `KaggleDownloader.authenticate`), est déclaré
  avec `field(repr=False)` ; des tests vérifient l'absence des secrets dans ces deux `repr`.
