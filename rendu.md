# Compte rendu TP PX221 CS : Perceptron

**Question posée : un perceptron peut-il remplacer le vieux sage pour dire si un champignon est comestible ?**

## 1. Difficultés rencontrées

- **Inclusions circulaires.** `perceptron.h` avait besoin des structures de `dataset.h`, mais si `dataset.h` incluait `perceptron.h` et inversement, l’import bouclait. J’ai utilisé `#ifndef` / `#define` pour que chaque en-tête ne soit chargé qu’une seule fois.
- **Automatisation des tests.** Lancer le programme à la main en changeant les paramètres était trop long. J’ai crée un second programme C (`maindata.c`). Il lance `./perceptron` via `popen` avec chaque combinaison de paramètres, lit la ligne de sortie (`epoques;accBefore;accAfter;FN;FP;TN;TP;epoquesMax;accMax`) et écrit tout dans un fichier CSV.
- **Jeu de données trop petit pour tracer des courbes.** J’ai essayé un petit programme Python pour tracer des courbes, sans succès sur `champignons.csv` : avec 40 exemples et un ratio d’entraînement de 0,8, le test set ne fait que 8 exemples. L’accuracy n’y prend que très peu de valeurs possibles et les graphiques sont en escalier.

## 2. Protocole expérimental

### Phase 1 : Essaies sur champignons.csv abandoné

Les tests sur `champignons.csv` (40 exemples) ne sont pas exploitables, car un test set de 8 exemples rend l’accuracy illisible. Après avoir corrigé la normalisation, j’ai donc refait les expériences sur des jeux plus grands.

### Phase 2 : ratio d’entraînement fixe (0,8) sur `champignons200hard.csv`

J’ai utilisé 200 exemples, un jeu plus difficile et plus représentatif. Avec un ratio de 0,8, on a 160 exemples d’entraînement et 40 de test, dont 20 positifs et 20 négatifs. La référence « tout classé 1 » donne donc une accuracy de 0,5. Les paramètres sont :

- normalisation ∈ {0, 1} ;
- taux d’apprentissage ∈ {0,10 ; 0,15 ; 0,20} ;
- nombre d’époques demandées de 1 à 4801 par pas de 200.

### Phase 3 : recherche en grille (`maindata.c`) sur trois jeux de données

| Paramètre | Valeurs |
| --- | --- |
| Jeux de données | `champignons200.csv`, `champignons200hard.csv`, `champignons20000.csv` |
| Normalisation | 0 ou 1 |
| Ratio d’entraînement | de 0,01 à 0,49 par pas de 0,02 (25 valeurs) ; le reste du jeu sert de test |
| Taux d’apprentissage | de 0,05 à 0,75 par pas de 0,05 (15 valeurs) |
| Époques max | 10 000, avec arrêt dès que l’accuracy de test atteint 100 % |

Nous changeons maintenant de point de vue : avant, on cherchait comment entrainer corectement avec beaucoup de données, alors que nous cherchont maintenant 'combien d’exemples il faut au minimum'. Le ratio d’entraînement est donc volontairement faible. Avec 20 000 champignons, un ratio de 0,01 correspond à 200 exemples d’entraînement et environ 19 800 exemples de test, ce qui donne une estimation de l’erreur bien plus fiable que sur 200 exemples.

**Classe positive : « non comestible ».** L’erreur la plus grave est de classer comestible un champignon qui ne l’est pas :

- Faux négatif (FN) : un champignon toxique déclaré comestible → intoxication, potentiellement mortelle ;
- Faux positif (FP) : un champignon comestible jeté → perte de nourriture, sans danger.

L'accuracy n'est donc pas le plus important, je m'interesse surtout aux FN.

**Grandeurs relevées :** `accBefore` et `accAfter` (accuracy avant et après entraînement), la matrice de confusion (TP, FP, TN, FN), `accMax` (meilleure accuracy de test rencontrée pendant l’entraînement) et `epoques_max` (l’époque où elle est atteinte).
Pour ces tests, on stop l'entrainement dès que l'accuracy atteint 100% Pour économiser du temps car les tests sur le 20000 sont plutôt longs

## 3. Résultats de la phase 2 (ratio 0,8, `champignons200hard.csv`)

### 3.1 Sans normalisation : l’apprentissage n’est pas stable

Pour la plus part des taux, l’accuracy finale oscille sans converger, entre environ 0,45 et 0,78 dès 201 époques. Elle ne converge jamais, même après 4 800 époques (taux 0,10 : 0,475 ; 0,60 ; 0,50 ; 0,575 ; 0,725). Elle reste proche du hasard (0,5) en moyenne.

La matrice de confusion montre pourquoi : le perceptron bascule souvent d’un extrême à l’autre.

- À 601, 2 601 ou 3 401 époques (taux 0,10 ou 0,15), il classe tout en « non comestible » (FP = 20, FN = 0, accuracy 0,5).
- À 1 401, 4 001 ou 4 601 époques, il classe tout en « comestible » (FN = 20, FP = 0, accuracy 0,5).

Pourtant, `accMax` atteint 0,95 à 0,975. Un séparateur linéaire existe donc et le perceptron passe parfois par de bonnes valeurs, mais il ne sait pas s’y maintenir. Sans normalisation, il faudrait un taux beaucoup plus haut pour compenser l’échelle des valeurs.

Avec un taux de l'odre de 1, on converge bien sans normalisation.
Le problème étant qu'il faut addapté le lr au dataset.

### 3.2 Avec normalisation : convergence régulière

L’accuracy augmente de façon monotone avec le nombre d’époques, jusqu’à 100 %.

| Taux | Accuracy à 201 époques | Accuracy à \~1 200 | Accuracy à \~2 000 | Époques pour 100 % |
| --- | --- | --- | --- | --- |
| 0,10 | 0,900 | 0,925 | 0,975 | 3 587 |
| 0,15 | 0,900 | 0,975 | 0,975 | 2 236 |
| 0,20 | 0,900 | 1 | 1 | 428 |

Plus le taux est grand, plus la convergence est rapide, ce qui est cohérent avec la règle de mise à jour (un taux plus grand fait des pas plus grands). Les trois valeurs ne sont pas strictement proportionnelles au taux : c’est normal avec une descente de gradient en ligne et un seul tirage aléatoire par configuration.
Pour autant, il y a forcement une limite, si on augmentait trop le taux, le perceptron finierait par diverger.

### 3.3 Comparaison à taux égal

| Taux | Sans normalisation (accuracy finale, 4 801 ép.) | Avec normalisation (accMax) |
| --- | --- | --- |
| 0,10 | 0,625 | 1,000 |
| 0,15 | 0,725 | 1,000 |
| 0,20 | 0,725 | 1,000 |

### 3.4 Cas d’un taux élevé (taux = 1) sans normalisation

Les taux testés jusqu’ici (0,10 à 0,20) ne convergeait pas, nous allont tester d'autres taux pour voir si il peut converger sans normalisation.

En relançant sans normalisation avec un taux beaucoup plus élevé (taux = 1), le perceptron **converge aussi** : il atteint 100 % d’accuracy en 1 000 à 2 000 époques environ.

Hypothèses pour expliquer ce résultat :
- Avec un taux faible (0,10 à 0,20), les poids évoluent beaucoup plus vite que le biais et celui-ci reste bas : on n’obtient jamais de convergence.

Ces observations nuancent la conclusion précédente : la normalisation n’est pas obligatoire pour obtenir la convergence. En revanche, elle reste préférable : elle évite de chercher un taux adapté à l’échelle des données, et son comportement est régulier pendant tout l’entraînement. Sans normalisation, le bon taux dépend du jeu de données (ici, un taux 5 à 10 fois plus grand que le taux « usuel » est nécessaire).

**Remarque :** l’entraînement s’arrête dès que l’accuracy atteint 100 % (selon les paramètres). On ne peut donc pas conclure que cette convergence est stable. Le grand nombre de combinaisons de paramètres et de tirages aléatoires indique quand même une convergence dans la plupart des cas.

## 4. Résultats de la phase 3 : recherche en grille

### 4.1 La normalisation stabilise l’apprentissage, surtout avec peu de données

Le tableau donne la fourchette d’accuracy finale (`accAfter`) sur les 15 taux, pour chaque groupe de ratios. Le nombre d’exemples d’entraînement est indiqué entre parenthèses.

| Ratio d’entraînement | 200 sans norm. | 200 avec norm. | 200hard sans norm. | 200hard avec norm. |
| --- | --- | --- | --- | --- |
| 0,01 à 0,03 (2–6 ex.) | 0,44 – 0,56 | 0,72 – 0,93 | 0,44 – 0,59 | 0,71 – 0,87 |
| 0,05 à 0,15 (9–29 ex.) | 0,47 – 0,98 | 0,88 – 0,93 | 0,44 – 0,66 | 0,83 – 0,95 |
| 0,17 à 0,23 (33–45 ex.) | 0,53 – 0,99 | 0,95 – 0,99 | 0,48 – 0,97 | 0,93 – 0,97 |
| 0,25 à 0,49 (49–98 ex.) | 0,53 – 1,00 | 0,985 – 1,00 | 0,51 – 1,00 | 0,94 – 1,00 |

Observations :

- **Sans normalisation, le résultat dépend de la configuration, pas seulement du taux.** À 0,31 de ratio sur `champignons200`, le taux 0,10 donne 0,68 et le taux 0,30 donne 0,98. Environ une configuration sur dix avec un ratio ≥ 0,25 tombe sous 0,8, alors que son `accMax` dépasse souvent 0,96. Exemple : ratio 0,29 et taux 0,25, avec une accuracy finale de 0,556 mais un `accMax` de 0,993. Le perceptron trouve donc la bonne solution puis la perd, comme en phase 2.
- **Avec normalisation, la courbe est régulière.** Sur `champignons200`, aucune configuration avec un ratio ≥ 0,17 ne passe sous 0,95. Sur `champignons200hard`, aucune configuration avec un ratio ≥ 0,19 ne passe sous 0,93.
- **Avec très peu d’exemples (2 ou 6), rien ne marche.** On calcul quand même ces cas pour avoir une idée de la frontière du nombre de champignons minimum pour entrainer le perceptron, mais ils ne sont pas représentatifs.

### 4.2 Effet du taux : avec normalisation, epoque × taux ≈ constante

Avec normalisation, quand l’entraînement atteint 100 %, le nombre d’époques nécessaires est à peu près inversement proportionnel au taux. Exemple sur `champignons200` :

Le produit reste voisin de 1 200 à ratio 0,47 (taux de 0,15 à 0,50). Doubler le taux revient donc à diviser par deux le nombre d’époques nescecaire pour atteindre une acc de 100%. Cela correspond à ce qu’on attend d’une descente de gradient : un pas deux fois plus grand parcourt le même chemin en deux fois moins d’itérations.

À partir de taux ≈ 0,40 à 0,55, la convergence devient parfois nettement plus rapide que cette loi (par exemple 614 époques à 0,55 au lieu des ≈ 1 000 attendues, ratio 0,43).

Le taux modifie donc surtout la vitesse (dans une certaine mesure). La précision finale dépend surtout de la taille du jeu d’entraînement.

### 4.3 Combien d’exemples faut-il ?

- Sur `champignons200` avec normalisation, l’accuracy se stabilise entre 0,88 et 0,93 jusqu’à environ 30 exemples d’entraînement, passe à 0,95–0,97 vers 33–41 exemples, puis à plus de 0,985 à partir de 45 exemples. À partir d’environ 57 exemples (ratio 0,29), les 15 taux ≥ 0,10 atteignent tous 100 % en moins de 8 000 époques.
- Sur `champignons200hard`, le seuil est plus haut : 100 % n’est atteint qu’à partir de 49 à 66 exemples (ratio 0,25 à 0,33), et seulement avec des taux ≥ 0,55 environ. Au-delà de 70 exemples (ratio ≥ 0,35), je ne vois pas de 100 % avec normalisation : l’accuracy reste à 0,95–0,98 (`accMax` ≤ 0,977). Ce n’est pas monotone, ce qui me fait penser à du bruit d’échantillonnage : un seul tirage par configuration et un test set de 100 à 130 exemples, où une erreur coûte 0,8 point.
- Le jeu « hard » est plus difficile : à ratio égal, son accuracy est de 1 à 5 points plus basse en dessous de 0,15, et il demande des taux plus grands pour atteindre 100 %.

### 4.5 Tests complémentaires précédents sur le jeu de 20 000 (taux 0,1, 1 000 époques)

Ces tests ont été faits avant la grille et je les conserve tels quels, car ils vont jusqu’à des ratios plus faibles (jusqu’à 0,001, soit 20 exemples).

| Ratio d’entraînement | AccMax | Époques max | Accuracy finale | FP | FN |
| --- | --- | --- | --- | --- | --- |
| 0,5 | 1 | 117 | 1 | 0 | 0 |
| 0,3 | 1 | 252 | 0,9995 | 7 | 0 |
| 0,1 | 1 | 842 | 0,998833 | 21 | 0 |
| 0,05 | 0,9964 | 521 | 0,991 | 172 | 0 |
| 0,01 | 0,983 | 406 | 0,979 | 406 | 0 |
| 0,005 | 0,97 | 996 | 0,969 | 598 | 1 |
| 0,001 | 0,88 | 651 | 0,88 | 1 218 | 1 233 |

Avec plus d’époques, le résultat est similaire. L’accuracy se dégrade quand on diminue le jeu d’entraînement. Elle reste très haute jusqu’à un ratio de 0,1 (2 000 exemples), puis l’erreur devient problématique à partir de 0,05 (1 000 exemples) et surtout 0,005 (100 exemples). Jusqu’à 0,01, les erreurs sont essentiellement des FP (sans danger), alors qu’aux ratios 0,005 et 0,001 les FN apparaissent.

## 5. Limites de l’étude
- **Un seul tirage par configuration.** Sur les petits jeux (200 exemples), un test set de 100 à 190 exemples signifie qu’une erreur change l’accuracy d’environ 0,5 à 1 point. Les variations entre configurations voisines sont en partie du bruit. Il faudrait répéter chaque configuration avec plusieurs graines et donner la moyenne et l’écart-type pour avoir des données plus précises, mais cela demanderait plus de tests et plus de temps.
- **Un test set sans erreur ne garantit pas zéro erreur.** Avec 0 erreur sur n exemples, on peut seulement dire (règle des trois) que le taux d’erreur réel est environ inferieur à 3/n avec 95 % de confiance. Pour 200 exemples avec environ 100 en test, cela fait jusqu’à 3 %. Pour 20 000 exemples avec environ 18 000 en test, cela fait environ 0,017 %.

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

L'acurracy baisse a partir de 0.5, pour être 100% en sécurité il faudrait avoir au moins 20000*0.5 champignons pour ne pas courir de risque. jusqu'à 0.1 (2000 champignons) l'erreur reste basse, puis à partir de 0.05 (1000champignons) l'erreur devient problematique.

dans ce cas précis, jusqu'à 0.01-0.005 les seuls erreurs sont des FP (sans danger), on jete simplement des champignons comestible. Donc 100 ou 200 champignons suffiraient dans ce cas pour courir un risque minimal, on jeterais 400 à 500 champignons comestible tout les 20000, environs 4% de perte, ce qui parait acceptable.


Annexes :
Les fichier de test en csv est dans outputs/resultats_grid_search.csv
De même pour des graphs tracé avec les outputs d'une run sur 200hard et 20000
Le fichier g.py  permet de tracer une courbe à partir d'un fichier contenant les datas de chaques epoques en activant "human output" en lancant la commande.