# ADR-0006 : Construction des variables et prétraitement

**Date** : 2026-12-07
**Statut** : acceptée

## Contexte

Huit tables sont reliées par `SK_ID_CURR`, dont plusieurs à plusieurs lignes par client. Il faut
agréger avant de fusionner, ne jamais multiplier les lignes de la table principale, exclure
`TARGET` et les identifiants des variables, et n'ajuster les transformations que sur les données
d'entraînement.

## Décision

- **Agrégation** (`src/features.py`) : chaque table d'historique est agrégée par client (filtres
  temporels, code 365 243 des durées non applicables, tolérance d'arrondi sur les montants,
  statuts d'échéance, compteurs à 0 et indicateurs `HAS_*` pour les clients sans historique), puis
  jointe à gauche avec contrôle de cardinalité (`validate="one_to_one"`). Les hypothèses et
  décisions de chaque table sont consignées dans des fiches de décision (notebooks 01 et 02).
- **Prétraitement** (`Preprocessing.make`, `src/modeling/train.py`), dans le pipeline, donc ajusté
  pli par pli : pour les arbres, variables numériques laissées telles quelles (valeurs manquantes
  gérées par le modèle) ; pour les modèles linéaires et le MLP, médiane, indicateur de manquant et
  standardisation ; variables qualitatives imputées « Manquant » puis encodées en one-hot
  (modalités de moins de 100 demandes regroupées, modalités inconnues traitées comme rares).
- **Validation des blocs** (notebook 03, partie 4) : chaque famille de variables est retirée à
  tour de rôle et n'est supprimée que si l'écart reste sous une erreur-type (ADR-0003).

## Alternatives étudiées

### Alternative 1 : reprise de kernels Kaggle publics
- **Avantages** : variables éprouvées sur ce jeu.
- **Inconvénients** : à analyser et adapter ; variables parfois difficiles à expliquer.
- **Raison du rejet** : variables construites table par table, justifiées par l'exploration.

### Alternative 2 : catégories natives de LightGBM au lieu du one-hot
- **Avantages** : moins de colonnes.
- **Inconvénients** : traitement différent selon les modèles comparés.
- **Raison du rejet** : même prétraitement des qualitatives pour tous les modèles comparés.

## Conséquences

### Positives
- Pas de `TARGET` dans les variables, cardinalité contrôlée, transformations ajustées dans les plis.

### Négatives
- Le modèle attend des variables déjà calculées : une application métier devra reproduire ce
  calcul à partir des historiques du client (`src/features.py`).

### Risques
- Modifier une définition de variable après l'exécution complète invalide les runs : `data_version`
  (empreinte de `train.parquet`) est journalisée avec chaque run et contrôlée par la garde de
  promotion.
