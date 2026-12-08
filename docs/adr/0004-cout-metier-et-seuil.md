# ADR-0004 : Coût métier et seuil de décision

**Date** : 2026-12-07
**Statut** : acceptée

## Contexte

Un faux négatif (client en difficulté accepté) coûte environ dix fois un faux positif (bon
client refusé). Le seuil de 0,5 n'est pas l'optimum ; le seuil doit être choisi sans le jeu final
et documenté avec le modèle.

## Décision

- Coût total = `COST_FN` x FN + `COST_FP` x FP, coût moyen = coût total / nombre de demandes
  (`src/modeling/train.py`). `COST_FN` = 10 et `COST_FP` = 1 par défaut, modifiables par variables
  d'environnement ; une valeur non numérique, infinie ou non strictement positive arrête le projet
  (`ProjectEnvironment.read_cost`, `src/config.py`).
- Le seuil est le premier minimum du coût moyen sur les probabilités out-of-fold, parmi les seuils
  de 0,005 à 0,995 au pas de 0,005 ; une probabilité supérieure ou égale au seuil donne la classe 1
  (refus). La grille dépasse la plage 0,1 à 0,9 de l'exemple officiel : avec un rapport de coût de
  10, l'optimum se situe vers 0,09.
- Contrôle de cohérence : pour des probabilités calibrées, le seuil optimal vaut
  `COST_FP / (COST_FP + COST_FN)` = 1/11, soit environ 0,091 ; l'écart au seuil retenu est
  commenté dans le notebook 03 (une pondération des classes décale les probabilités).
- Le seuil est embarqué dans le modèle servi, journalisé avec le run final et posé en tag sur la
  version du Model Registry. Les métriques métier complètent la lecture : taux de refus et taux
  de défaut des demandes acceptées.

## Alternatives étudiées

### Alternative 1 : grille de 0,1 à 0,9
- **Avantages** : conforme à l'exemple de la mission.
- **Inconvénients** : exclut l'optimum attendu (vers 0,09).
- **Raison du rejet** : l'optimum serait sur la borne de la grille.

### Alternative 2 : seuil théorique 1/11 sans optimisation
- **Avantages** : justification directe par les coûts.
- **Inconvénients** : exact seulement pour des probabilités calibrées.
- **Raison du rejet** : conservé comme référence de contrôle, pas comme seuil.

## Conséquences

### Positives
- Seuil cohérent avec le coût, choisi sans fuite, appliqué tel quel au serving.

### Négatives
- Le seuil dépend de la calibration des probabilités : tout changement de méthode de déséquilibre
  ou de modèle impose de le recalculer.

### Risques
- Hypothèse de coût contestée par le métier : sensibilité au rapport de coût (5, 10, 20) présentée
  dans le notebook 03 ; les coûts sont paramétrables.
