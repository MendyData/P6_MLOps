# ADR-0011 : Genre conservé dans les variables du modèle et mesures par cohorte

**Date** : 2026-12-10
**Statut** : acceptée

## Contexte

`CODE_GENDER` fait partie des variables du modèle dans toutes les versions du registre, depuis
la première. La permutation et SHAP le comptent parmi les variables qualitatives utiles
(`CODE_GENDER_M`, partie 9 du notebook 03). Or le genre est un critère protégé dans l'octroi de crédit : l'utiliser peut
améliorer le classement du risque, mais aussi conduire à refuser davantage une cohorte sans écart
équivalent de défaut réel. Le cahier des charges ne traite pas l'équité ; la relance du
10 décembre 2026 devait en outre reproduire la version 4 (mêmes variables, mêmes données), pour
vérifier que le regroupement en classes (ADR-0010) ne change aucun résultat.

## Décision

- `CODE_GENDER` reste dans les variables du modèle (décision du 8 décembre 2026, qui revient
  sur un premier choix de retrait de la variable avant la relance).
  Le choix, sa limite et son suivi sont présentés dans la fiche de décision du notebook 03
  (partie 9, « Genre conservé dans les variables du modèle »).
- Le comportement du modèle est mesuré par cohorte sur le jeu d'évaluation, au seuil retenu
  (`CohortReport`, `src/modeling/train.py`) : type de contrat, genre (valeur manquante :
  « inconnu ») et tranche d'âge (moins de 30 ans, puis par décennie jusqu'à 60 ans et plus).
  Pour chaque cohorte : effectif, taux de défaut réel, ROC-AUC (si les deux classes sont
  présentes et l'effectif atteint 100 demandes), coût moyen, taux de refus, taux de défaut des
  demandes acceptées, rappel et précision. Le tableau est journalisé avec le modèle final
  (`metriques_cohortes.json`, run `modele_final`).
- Les explications locales ne sont pas filtrées : la contribution du genre reste affichée quand
  elle pèse sur le score, pour que l'explication corresponde à la prédiction réellement produite.

## Alternatives étudiées

### Alternative 1 : retirer `CODE_GENDER` des variables
- **Avantages** : le score ne dépend plus directement d'un critère protégé.
- **Inconvénients** : la relance ne serait plus un contrôle de reproduction de la version 4 ;
  le genre reste approché par des variables corrélées (situation familiale, type de revenu,
  métier), si bien que le retrait seul ne garantit pas l'absence d'écart entre cohortes.
- **Raison du rejet** : la décision relève de l'équité et de la conformité, à prendre avec le
  métier sur la base des mesures par cohorte, pas d'un choix technique isolé.

### Alternative 2 : retirer le genre et contraindre l'équité pendant l'apprentissage
- **Avantages** : contrôle explicite d'un critère d'équité choisi (parité des taux de refus,
  égalité des rappels).
- **Inconvénients** : critère à définir avec le métier et la conformité ; ajoute une dépendance
  et un compromis coût / équité hors du cahier des charges.
- **Raison du rejet** : hors périmètre ; à étudier si la conformité le demande.

## Conséquences

### Positives
- La relance du 10 décembre 2026 a reproduit la version 4 au millionième (seuil 0,085, coût
  holdout 0,478595, AUC holdout 0,791189), par comparaison des runs `modele_final` des deux
  exécutions avant l'enregistrement de la version 5 : le genre conservé garde la relance
  comparable au modèle déjà promu.
- Les écarts entre cohortes sont mesurés, journalisés et relisibles dans MLflow à chaque
  exécution complète.

### Négatives
- Le modèle utilise un critère protégé : il n'est pas utilisable en l'état pour une décision
  réelle de crédit sans validation de la conformité.

### Risques
- Écart de taux de refus entre genres sans écart équivalent de défaut réel : mesuré par les
  cohortes à chaque exécution ; à soumettre au métier avant tout usage réel.
- Lecture abusive des cohortes : un écart décrit le comportement du modèle, il ne prouve ni une
  discrimination ni son absence ; les petites cohortes sont très bruitées.

## Mesures de la relance du 10 décembre 2026

Holdout (61 503 demandes), seuil 0,085, version 5 du registre (mêmes prédictions que la
version 4) ; tableau complet dans `metriques_cohortes.json` (run `modele_final`). Le refus des
demandes sans défaut est calculé à partir de ce tableau :
(taux de refus − rappel × taux de défaut) / (1 − taux de défaut). La relance du
20 décembre 2026 (version 6) a produit un fichier `metriques_cohortes.json` identique octet
pour octet : les mesures ci-dessous valent pour les versions 5 et 6.

| Cohorte | Demandes | Défaut réel | Refus | Refus des demandes sans défaut | Défaut des acceptés | Rappel | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Femmes | 40 561 | 6,99 % | 24,4 % | 21,4 % | 3,30 % | 0,643 | 0,785 |
| Hommes | 20 940 | 10,17 % | 38,8 % | 34,4 % | 3,71 % | 0,777 | 0,790 |
| Genre inconnu | 2 | 0 % | 100 % | 100 % | non mesuré | non mesuré | non mesurée |
| Moins de 30 ans | 8 905 | 11,30 % | 46,2 % | 41,8 % | 4,07 % | 0,806 | 0,768 |
| 60 ans et plus | 7 191 | 4,96 % | 14,5 % | 12,8 % | 3,15 % | 0,457 | 0,744 |
| Prêts (cash loans) | 55 672 | 8,35 % | 30,4 % | 26,7 % | 3,45 % | 0,712 | 0,792 |
| Crédits renouvelables | 5 831 | 5,42 % | 19,1 % | 17,2 % | 3,18 % | 0,525 | 0,767 |

- **Genre** : parmi les demandes sans défaut, 34,4 % des hommes sont refusés contre 21,4 % des
  femmes. Sur l'ensemble des demandes, le refus est de 38,8 % contre 24,4 % (écart de
  14,4 points), pour un défaut réel de 10,2 % contre 7,0 % (écart de 3,2 points). Le défaut des
  crédits accordés reste proche (3,7 % contre 3,3 %) et les AUC sont voisines (0,790 et 0,785,
  sans intervalle de confiance). Une explication possible, non démontrée : avec un seuil bas
  (0,085), une petite différence de risque moyen se traduit par une grande différence de refus.
  Ces écarts sont mesurés ; ils ne prouvent ni une discrimination ni son absence, et sont à
  soumettre au métier et à la conformité.
- **Âge et type de contrat** : le refus suit le défaut réel (46 % avant 30 ans, 14 % après
  60 ans) ; le modèle classe moins bien aux âges extrêmes et sur les crédits renouvelables.
- **Lecture** : mesures sans intervalle de confiance, sur un holdout déjà lu plusieurs fois
  (ADR-0003) ; les deux demandes de genre inconnu ne permettent aucune conclusion.

## Mesures de l'exécution du 22 décembre 2026

Holdout (61 503 demandes), seuil 0,090, version 7 du registre : parmi les demandes sans défaut,
31,9 % des hommes sont refusés contre 19,9 % des femmes. Le tableau complet et sa lecture sont
dans la partie 8 du notebook 03.
