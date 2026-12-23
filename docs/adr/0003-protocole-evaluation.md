# ADR-0003 : Protocole d'évaluation (holdout, plis, comparaisons)

**Date** : 2026-12-07
**Statut** : acceptée

## Contexte

`application_test` n'a pas de cible : `application_train` est la seule donnée étiquetée. Le seuil
doit être choisi sur des prédictions out-of-fold, une validation finale indépendante doit être
conservée, et aucun choix ne doit dépendre du jeu final. Les écarts entre variantes sont souvent
de l'ordre du bruit de la validation croisée.

## Décision

1. **Holdout** : `application_train` est coupé en développement (80 %) et holdout (20 %),
   stratifié, graine 42, avant toute modélisation (`src/dataset.py`, `HoldoutSplitter`).
2. **Sélection** : tous les choix (modèle, déséquilibre, variables, hyperparamètres, seuil) se
   font sur les mêmes 5 plis `StratifiedKFold` du développement, à partir des prédictions
   out-of-fold. Les transformations sont ajustées dans des pipelines, pli par pli.
3. **Comparaisons** : deux règles selon la question posée. La marge d'équivalence est fixée
   avant les premières expériences ; la règle de l'erreur-type remplace, le 2026-12-07, un
   seuil fixe sur les écarts (alternative 3).
   - *Choix entre solutions de rechange* (algorithme, traitement du déséquilibre) : des coûts
     OOF à moins de 1 % l'un de l'autre (`COST_EQUIVALENCE_MARGIN`, `src/config.py`) sont jugés
     équivalents et départagés par un second critère qui a une valeur propre (temps
     d'entraînement, calibration des probabilités). Pour l'algorithme, la règle initiale,
     fixée avant de lire les résultats, retenait le plus rapide des modèles équivalents. Elle
     est révisée le 2026-12-08, après les exécutions des 7 et 8 décembre : le moins coûteux est
     retenu, sauf si un autre dure au moins 1,5 fois moins longtemps en validation croisée
     (`MIN_SPEEDUP_RATIO`). Les temps varient d'une exécution à l'autre ; ce ratio rend le
     choix stable face aux petites variations, sans le rendre indépendant du temps mesuré.
     Le ratio a été choisi après ces deux exécutions (LightGBM 2,3 et 2,9 fois plus rapide
     que HistGradientBoosting) et ne change pas le modèle retenu : LightGBM selon les deux
     règles. Il est appliqué dans le code par le commit a2f262e du 10 décembre 2026, avant
     l'exécution complète de ce jour. La même marge sert à la garde de promotion du registre
     (ADR-0009).
   - *Retrait d'un bloc de variables* : la variante est comparée à la référence pli par pli ; un
     écart d'AUC ou de coût inférieur à une erreur-type de la différence entre plis n'est pas
     distingué du hasard, et le modèle le plus simple l'emporte (règle de l'erreur-type,
     Hastie, Tibshirani et Friedman, *The Elements of Statistical Learning*, 7.10 ;
     `PairedComparison`, `src/modeling/train.py`). C'est une heuristique de parcimonie, pas un
     test statistique : 5 plis dont les jeux d'entraînement se recouvrent, plusieurs variantes
     comparées à la même référence.
4. **Holdout en lecture** : il ne sert à aucun choix. Il est lu par l'exécution complète du
   notebook 03 pour l'évaluation finale, puis de façon descriptive pour l'explicabilité. Il a déjà
   été lu par des exécutions antérieures (versions précédentes du projet) : la mesure est
   **confirmatoire**, pas vierge, et c'est déclaré dans le notebook 03. Décompte : au moins sept
   lectures avant l'exécution complète du 10 décembre 2026, qui en est donc au moins la
   huitième ; elle a reproduit au millionième les mesures de celle du 7 décembre, et aucun choix
   n'en dépend. L'exécution complète du 20 décembre 2026, au moins la neuvième lecture, les a
   reproduites à son tour. Celle du 22 décembre 2026, au moins la dixième, porte sur une nouvelle
   version des données (181 variables) ; aucun choix n'en dépend.
5. **Mode de contrôle** (`P6_QUICK_RUN=1`) : 20 % du développement, jeu d'évaluation de
   substitution tiré du développement ; `holdout.parquet` n'est jamais ouvert
   (`ModelingDataLoader`, testé par `tests/test_modeling_data.py`). Ses métriques ne sont jamais
   rapportées comme performance.

## Alternatives étudiées

### Alternative 1 : validation imbriquée (nested cross-validation)
- **Avantages** : estimation non biaisée par la sélection, sans holdout.
- **Inconvénients** : coût de calcul multiplié par le nombre de plis externes (plusieurs heures
  par pli externe avec la recherche d'hyperparamètres).
- **Raison du rejet** : coût ; le holdout joue le rôle de contrôle externe.

### Alternative 2 : nouveau holdout tiré du développement
- **Avantages** : jamais lu par une exécution.
- **Inconvénients** : moins de données ; toutes les lignes du développement ont servi à
  l'exploration, il ne serait pas plus indépendant.
- **Raison du rejet** : aucun gain d'indépendance réel.

### Alternative 3 : seuil fixe de décision sur les écarts (par exemple 0,0005 d'AUC)
- **Avantages** : simple.
- **Inconvénients** : tranche des écarts plus petits que la variation entre plis ; la décision
  dépend du découpage.
- **Raison du rejet** : remplacée le 2026-12-07 par la règle de l'erreur-type.

### Alternative 4 : règle de l'erreur-type pour tous les choix
- **Avantages** : une seule règle dans tout le protocole.
- **Inconvénients** : les algorithmes sont comparés avec leurs hyperparamètres par défaut ; la
  question est « lequel optimiser », et un écart de moins de 1 % entre modèles non optimisés est
  plus petit que le gain de l'optimisation (environ 2 % attendus, 1,4 % mesurés), alors que le
  temps d'entraînement est multiplié par une centaine dans la recherche. Pour la garde de promotion, les versions ne
  conservent pas leurs coûts par pli : la comparaison appariée est impossible, et l'erreur-type
  non appariée du candidat élargirait la marge pour un candidat instable.
- **Raison du rejet** : la règle de l'erreur-type est gardée pour la seule question à laquelle
  elle répond (une information apporte-t-elle quelque chose de mesurable ?).

## Conséquences

### Positives
- Protocole déterministe et apparié ; seuil et modèle jamais choisis sur le holdout ; décisions
  robustes au hasard du découpage.

### Négatives
- Une seule graine de découpage ; l'estimation holdout est confirmatoire.

### Risques
- Présenter le résultat holdout comme une estimation vierge : la double lecture est déclarée dans
  le notebook 03, avec le nombre d'exécutions antérieures qui l'ont lu.
