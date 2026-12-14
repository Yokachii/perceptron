# Rendu TP PXCS Perceptron

## Difficultés rencontrées :
- Pour les imports dans les fichiers .h contenant les en-têtes de fonctions, j'avais besoin des structures de dataset.h dans perceptron.h, mais cela générait une erreur d'import en boucle si dataset.h importait perceptron.h et perceptron.h importait dataset.h. J'ai donc utilisé #ifndef et #define pour que les fichiers .h ne soient chargés qu'une seule et unique fois.
- J'ai aussi fait le choix d'automatiser la phase de test pour ne pas avoir à tâtonner à la main en lançant le programme en boucle : j'ai créé un deuxième programme en C (maindata.c) qui lance main.c à répétition en changeant les paramètres à chaque fois, puis stocke toutes les données dans un fichier .csv.
- J'ai également essayé d'utiliser un petit programme Python pour tracer des courbes, mais cela n'a pas été très concluant car le jeu de données était trop petit, ce qui donnait des graphiques saccadés (avec 40 données et un ratio d'entraînement de 0,8, on a un très faible jeu de test et donc une *accuracy* avec peu de valeurs possibles).

## Protocole expérimental

Les tests sur champignons.csv (40 exemples) étaient pas exploitables : un test set
de 8 exemples rend l'accuracy illisible. Après avoir corrigé la normalisation, j'ai donc
refait les expériences sur champignon200hard.csv (200 exemples, plus difficile et plus
représentatif).

maindata.c lance le perceptron avec train_ratio = 0.8 (160 exemples d'entraînement,
40 de test, dont 20 positifs et 20 négatifs : la référence « tout classé 1 » donne donc
une accuracy de 0.5), pour :
- normalisation ∈ {0, 1} ;
- taux d'apprentissage ∈ {0.10, 0.15, 0.20} ;
- nombre d'époques demandées de 1 à 4801 par pas de 200.

Classe positive : label 1 (non comestible). Pour chaque configuration, le CSV
(outputs/run_champignon_data.csv) donne l'accuracy avant/après entraînement, la matrice
de confusion (TP, FP, TN, FN) sur le test set, ainsi que la meilleure accuracy de test
rencontrée pendant l'entraînement (accMax) et l'époque où elle est atteinte
(epoques_max).

## Résultats

### Sans normalisation : l'apprentissage n'est pas stable

Pour les 3 taux, l'accuracy finale oscille sans converger, entre environ 0.45 et
0.78 dès 201 époques, et ne converge jamais, même après 4800 époques (taux 0.10 :
0.475, 0.60, 0.50, 0.575, 0.725). Elle reste proche du hasard (0.5) en moyenne.

La matrice de confusion montre pourquoi : le perceptron bascule souvent d'un extrême à l'autre.
- À 601, 2601 ou 3401 époques (taux 0.10 ou 0.15), il classe tout en « non comestible »
  (FP = 20, FN = 0, accuracy 0.5).
- À 1401, 4001 ou 4601 époques, il classe tout en « comestible » (FN = 20, FP = 0,
  accuracy 0.5).

Pourtant, accMax atteint 0.95 à 0.975 : un séparateur linéaire existe donc et le
perceptron passe parfois par de bonnes valeurs, mais il ne sait pas s'y maintenir.

Sans normalisation, il nous faudrait un lr beaucoup plus haut pour compenser les valeurs plus grandes sans normalisation.

### Avec normalisation : convergence régulière

L'accuracy augmente de façon monotone avec le nombre d'époques, jusqu'à 100 %.

| Taux | Accuracy à 201 époques | Accuracy à ~1200 | Accuracy à ~2000 | Époques pour 100 % |
|---|---|---|---|---|
| 0.10 | 0.900 | 0.925 | 0.975 | 3587 |
| 0.15 | 0.900 | 0.975 | 0.975 | 2236 |
| 0.20 | 0.900 |   1   |   1   | 428  |

Plus le taux est grand, plus la convergence est rapide, ce qui est cohérent avec la règle
de mise à jour (un taux plus grand fait des pas plus grands). Les trois valeurs ne sont
pas strictement proportionnelles au taux (3587, 2236, 428) : c'est normal avec une
descente de gradient en ligne et un seul tirage aléatoire par configuration.

### Comparaison à taux égal

| Taux | Sans normalisation (accuracy finale, 4801 ép.) | Avec normalisation (accMax) |
|---|---|---|
| 0.10 | 0.625 | 1.000 |
| 0.15 | 0.725 | 1.000 |
| 0.20 | 0.725 | 1.000 |

### Cas d'un taux d'apprentissage élevé (taux = 1), sans normalisation

Les taux testés jusqu'ici (0.10 à 0.20) ne permettent pas de conclure que l'absence de
normalisation empêche toujours la convergence. En relançant sans normalisation avec un taux
beaucoup plus élevé (taux = 1), le perceptron **converge aussi**, en environ 1000 à 2000
époques il atteint aussi les 100% d'acc.

Hypothèses pour expliquer ce résultat :
- Un taux élevé multiplie l'échelle des poids : z = w·x + b prend très vite de grandes
  valeurs et la sigmoïde est saturée (y ≈ 0 ou 1) dès les premiers exemples. La mise
  à jour devient alors presque « tout ou rien » (erreur ≈ 0 ou +-1), ce qui correspond à
  l'algorithme du perceptron classique, dont on sait qu'il converge en un nombre
  fini d'erreurs si les données sont linéairement séparables. Le fait qu'accMax atteigne
  0.95 à 0.975 sans normalisation va dans le sens d'une séparabilité (au moins approximative).
- Avec un taux faible (0.10 à 0.20), les taux augmentent beaucoup plus vite que le biais et le biais reste bas, on n'obtient jamais de convergence.

Ces observations nuance la conclusion précédente : la normalisation n'est pas obligatoir pour obtenir la convergence. En revanche, elle reste préférable : elle n'impose pas de chercher un taux adapté à l'échelle des données, et son comportement est régulier pendant tout l'entraînement. Sans normalisation, le bon taux dépend du jeu de données
(ici, un taux ≈ 5 à 10 fois plus grand que le taux « usuel » est nécessaire).

Remarque : comme l'entraînement s'arrête dès que l'accuracy atteint 100 % en fonction des parametres, on ne peut pas forcement conclure sur une convergence stable aussi rapide. Mais le jeu de test important avec les differentes seed et parametres indique quand même une convergence dans la plus part des cas.
### Choix de la classe positive et de la métrique

Je choisis comme classe positive « non comestible », parce que l'erreur la plus grave est
de classer comestible un champignon qui ne l'est pas :
- Faux négatif (FN) : un champignon toxique déclaré comestible → intoxication, potentiellement mortelle ;
- Faux positif (FP) : un champignon comestible jeté → perte de nourriture, sans danger.

## Conclusion : peut-on remplacer le vieux sage ?

La normalisation est utile : sans elle, le le taux doit être adapté au données ce qui complque les choses.
Avec elle, il atteint 100 % d'accuracy sur le test, en 400 à 3600 époques selon le taux, un taux plus élevé converge plus vite.

Les limites pratiques pour remplacer le vieu sage.
Pour pouvoir le remplacer completement il faudrait être en mesure d'entrainer le perceptron sur un jeu de donné très large pour garantir une accuracy de 100% sans erreur sur des champignons inconnu.
Par exemple sur le dataset de 20000champignons

Training ratio | AccMax | EpoquesMax | AccFinal | FP | FN

0.5.  | 1      | 117 | 1 | 0 | 0
0.3   | 1      | 252 | 0.9995 | 7 | 0
0.1   | 1.     | 842 | 0.998833 | 21 | 0
0.05  | 0.9964 | 521 | 0.991 | 172 | 0
0.01  | 0.983  | 406 | 0.979 | 406 | 0
0.005 | 0.97   | 996 | 0.969 | 598 | 1
0.001 | 0.88   | 651 |0.88 | 1218 | 1233

Avec 1000 epoques et 0.1 de lr, avec plus d'epoques, le resultat est similaire.

L'acurracy baisse a partir de 0.5, pour être 100% en sécurité il faudrait avoir au moins 20000*0.5 champignons pour ne pas courir de risque. jusqu'à 0.1 (2000 champignons) l'erreur reste basse, puis à partir de 0.05 (1000champignons) l'erreur devient problematique

dans ce cas précis, jusqu'à 0.01  les seuls erreurs sont des FP (sans danger), on jete simplement des champignons comestible. Donc 200 champignons suffiraient dans ce cas pour ne pas courir de risque, on jeterais 500 champignons tout les 20000, environs 4% de perte, ce qui parait acceptable.