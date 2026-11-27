# Rendu TP PXCS Perceptron

## Difficultés rencontrées :
- Pour les imports dans les fichiers .h contenant les en-têtes de fonctions, j'avais besoin des structures de dataset.h dans perceptron.h, mais cela générait une erreur d'import en boucle si dataset.h importait perceptron.h et perceptron.h importait dataset.h. J'ai donc utilisé #ifndef et #define pour que les fichiers .h ne soient chargés qu'une seule et unique fois.
- J'ai aussi fait le choix d'automatiser la phase de test pour ne pas avoir à tâtonner à la main en lançant le programme en boucle : j'ai créé un deuxième programme en C (maindata.c) qui lance main.c à répétition en changeant les paramètres à chaque fois, puis stocke toutes les données dans un fichier .csv.
- J'ai également essayé d'utiliser un petit programme Python pour tracer des courbes, mais cela n'a pas été très concluant car le jeu de données était trop petit, ce qui donnait des graphiques saccadés (avec 40 données et un ratio d'entraînement de 0,8, on a un très faible jeu de test et donc une *accuracy* avec peu de valeurs possibles).

## Protocole expérimental

maindata.c exécute le perceptron sur champignons.csv (40 exemples) pour
toutes les combinaisons de : normalisation (0/1), train_ratio ∈ {0.5, 0.6, 0.7, 0.8, 0.9}
et taux d'apprentissage ∈ {0.00, 0.01, …, 0.10}, avec 500 époques demandées.
Classe positive : label 1 (non comestible). Le test set est la fin du fichier
(découpage sans mélange), donc sa taille varie de 20 exemples (ratio 0.5) à 4 (ratio 0.9).
Les colonnes epoques_reels indiquent le nombre d'époques effectivement exécutées
avant arrêt, arrêt si acc monte à 1 avant la dernière époque.

Le cas taux = 0 sert de **référence** : les poids restent nuls, donc y = 0.5 pour tout
exemple, tout est classé « 1 », et l'accuracy vaut simplement la proportion de
positifs dans le test (25 % à 37,5 %). Aucun apprentissage n'a lieu (0 époque).

(Données dans outputs/run_champignon_data.csv)

## Résultats

### Accuracy de test après apprentissage (taux ≥ 0.01)

| Ratio | Taille test | Sans normalisation | Avec normalisation |
|---|---|---|---|
| 0.5 | 20 | 0.900 (quel que soit le taux) | 0.90 (taux 0.01-0.02), 0.95 (taux 0.03-0.10) |
| 0.6 | 16 | 0.9375 | 0.875 – 0.9375 ; 0.8125 à taux 0.10 |
| 0.7 | 12 | 1.000 | 0.833 |
| 0.8 | 8 | 0.875 | 0.75 (0.625 à taux 0.02) |
| 0.9 | 4 | 1.000 | 0.75 |

(taux 0) : 0.35 / 0.375 / 0.333 / 0.375 / 0.25.
Dans tous les cas, le training fait passer l'accuracy d'environ 30 % à 75-100 %.

### Convergence avec / sans normalisation (à taux égal)

- **Sans normalisation** : 1 à 2 époques suffisent, pour tous les taux de 0.01 à 0.10, et
  les résultats (matrice de confusion comprise) sont **identiques d'un taux à l'autre**.
- **Avec normalisation** : le nombre d'époques est beaucoup plus grand (de ~7 à ~400, et
  jusqu'à 485-499 sur 500 dans quelques cas, donc proche de la limite) et décroît quand
  le taux augmente (ex. ratio 0.7 : 205 époques à 0.01 → 21 à 0.10).

### Explication

Ces résultats contredisent l'intuition du sujet (« sans normalisation, l'apprentissage
diverge ou oscille »). Voici l'interprétation que je propose :

- Sans normalisation, les x_i valent jusqu'à 255 : dès les premières mises à jour,
  z = w·x + b est très grand en valeur absolue et la sigmoïde est **saturée** (y ≈ 0 ou 1).
  L'erreur label − y vaut alors ≈ 0 ou ±1, et la règle ressemble au perceptron classique
  (mise à jour seulement en cas d'erreur). Partant de w = 0, le taux ne fait que **multiplier
  l'échelle des poids** sans changer le signe de z : d'où des résultats identiques quel que
  soit le taux. Les données étant (apparemment) bien séparables, la convergence est
  quasi immédiate.
- Avec normalisation, z reste dans une zone où la sigmoïde est non saturée : les mises à
  jour sont petites et progressives, il faut plus d'époques pour que les poids atteignent
  la bonne échelle. La convergence est plus **douce** mais plus lente en nombre d'époques.
- Le bénéfice de la normalisation est donc ici la **stabilité et la sensibilité au taux**
  (le taux a un effet réel et prévisible), pas la rapidité ni une meilleure accuracy.
  Le risque d'instabilité décrit dans le sujet n'a pas été observé sur ce jeu de données
  (taux ≤ 0.1 ; il apparaîtrait sans doute avec des taux plus élevés ou des données non
  séparables).
- Avec normalisation et un taux élevé (≥ 0.05 au ratio 0.6), on observe parfois une
  dégradation (FN = 1 ou 2, accuracy 0.8125-0.875) : signe d'oscillations autour de la
  frontière avec la descente de gradient en ligne.

Limite statistique : avec un test de moins de 20 exemples, un seul exemple vaut 5 à 25% d'acc. Les écarts entre normalisé / non normalisé (ex. 0.875 vs 0.75 au ratio 0.8, soit un seul exemple de différence) ne sont pas  vraiment significatifs. Ca explique aussi les courbes généré très 'sacadé'.

## Matrice de confusion et métriques (test set)

Classe positive = **non comestible (label 1)**. Taux 0.1.

| Config | TP | FP | TN | FN | Accuracy | Précision | Rappel | F1 |
|---|---|---|---|---|---|---|---|---|
| Ratio 0.8, avec normalisation | 3 | 2 | 3 | 0 | 0.750 | 0.600 | 1.000 | 0.750 |
| Ratio 0.8, sans normalisation | 3 | 1 | 4 | 0 | 0.875 | 0.750 | 1.000 | 0.857 |
| Ratio 0.5, avec normalisation | 7 | 1 | 12 | 0 | 0.950 | 0.875 | 1.000 | 0.933 |
| Ratio 0.5, sans normalisation | 6 | 1 | 12 | 1 | 0.900 | 0.857 | 0.857 | 0.857 |

### Choix de la classe positive et de la métrique

Je choisis comme classe positive 'non comestible', parce que dans le cadre du sujet le plus important est de ne pas classer comme commestible un champignong qui ne l'est pas :
- Faux négatif (FN) : Un champignon toxic déclaré commestible.
- Faux positif (FP) : un champignon comestible 'jeté'.

La métrique à privilégier est donc le **rappel** (TP / (TP + FN)) : il doit être de 100 %.
La précision compte moins (on accepte de jeter quelques bons champignons), mais elle ne
doit pas s'effondrer, sinon le peuple Mushroom perd trop de nourriture. Le F1 sert de
résumé secondaire. L'accuracy seule est insuffisante : elle ne distingue pas les deux types d'erreur.

Observation : le rappel est de 1.0 dans presque toutes les configurations (FN = 0), sauf
sans normalisation au ratio 0.5 (FN = 1) et avec normalisation au ratio 0.6 à taux ≥ 0.05
(FN = 1 ou 2). Quand le perceptron se trompe, c'est surtout par des FP (prudence excessive),
ce qui est le « bon » côté pour ce cas d'usage. Cela vient en partie du seuil de 0.5 et du fait
que le déséquilibre des classes pousse le modèle à prédire la classe 1.

## Effet du shuffle

[À compléter : désactiver le mélange, lancer 5 à 10 époques, comparer l'accuracy
avec / sans, idéalement sur plusieurs graines (ex. 20 exécutions) et en moyenne.
Le CSV actuel ne contient pas cette expérience.]

## Conclusion : peut-on remplacer le vieux sage ?

Non, pas en l'état. Le perceptron atteint 75 à 100 % d'accuracy et un rappel quasi
parfait, mais :
1. le test set est minuscule (4 à 20 exemples) : un rappel de 7/7 est compatible avec un
   taux réel de faux négatifs de plusieurs dizaines de pourcents (règle des trois : borne
   haute à 95 % ≈ 3/n) ;
2. les résultats varient selon la découpe train/test et le taux, et un FN apparaît dans
   certaines configurations ;
3. les données sont synthétiques et le sujet rappelle qu'une erreur peut être mortelle.

Pour un usage sérieux, il faudrait beaucoup plus de données, une validation croisée,
et un seuil de décision abaissé (ex. classer « non comestible » dès y ≥ 0.3) pour
sacrifier de la précision au profit du rappel.