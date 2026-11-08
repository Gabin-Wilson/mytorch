# Résultats

Chaque changement qui touche aux données, à l'encodage ou à l'entraînement est mesuré ici. Ces chiffres justifient les décisions de `decisions.md`. Une expérience qui n'apporte rien est consignée aussi.

## Protocole

- **Données** : un seul découpage figé (80 % entraînement, 10 % validation, 10 % test) après dédoublonnage, stratifié par libellé et par nombre de pièces. Son empreinte figure dans chaque run.
- **Décider sur la validation, constater sur le test** : le jeu de test n'est évalué qu'aux jalons (premier réseau livré, réseau final).
- **Une variable à la fois**, comparée à la référence courante (`configs/reference.conf`), sur **3 graines**. Résultats en moyenne ± écart type.
- **Budget** : de E05 à E07a, chaque variante d'un balayage est entraînée sur le même quart stratifié du train, la référence comprise (D20). E07c a vérifié ces choix sur tout le train et en a annulé deux ; la suite tourne sur tout le train, sur GPU (D21, D24).
- **Métrique principale** : exactitude sur les 5 libellés complets. Secondaires : F1 macro, F1 par classe, temps par époque, nombre de paramètres, écart entre entraînement et validation.
- **Preuve visuelle** : chaque entrée renvoie à au moins une figure de `docs/figures/`.
- **Traçabilité** : chaque chiffre provient d'un run versionné dans `runs/`, et les tableaux sont générés par `tools/bench/report.py`.

## Comment lire une entrée

- **Plan d'une entrée** : la question posée ; la référence ou la configuration de départ (un fichier de `configs/`) ; les variantes, c'est-à-dire ce qui change, une chose à la fois, et le nombre de graines ; la commande qui la rejoue ; le dossier de runs d'où viennent tous les chiffres ; les figures ; le poste (machine et nombre de runs en parallèle, qui comptent pour les temps) ; les tableaux ; la lecture (ce qu'on en conclut et pourquoi) ; la décision (renvoi à `decisions.md`, ou aucun changement).
- **Un run** : un entraînement complet d'une variante avec une graine. `runs/<id>/<variante>_s<graine>/` contient `config.json` (la config exacte, base et variante fusionnées), `history.json` (perte, exactitude et taux d'apprentissage à chaque époque, meilleure époque) et `metrics.json` (scores de validation, et de test aux jalons : exactitude, F1 par classe, matrice de confusion, tranches, temps). Le `model.nn` n'est pas versionné. Pendant l'entraînement, `checkpoint.npz` garde l'état de la dernière époque finie, pour reprendre un run interrompu avec `--resume`. Pour la recherche d'hyperparamètres, `runs/hpo_*/trials.jsonl` garde un essai par ligne.
- **Colonnes des tableaux** : chaque case donne la moyenne ± l'écart type sur les graines.
  - Exactitude : part des plateaux dont le libellé complet (état et couleur) est juste.
  - F1 d'une classe : moyenne harmonique de la précision (quand le réseau annonce cette classe, a-t-il raison ?) et du rappel (parmi les plateaux de cette classe, combien sont trouvés). F1 macro : moyenne des F1 des 5 classes, chacune comptant autant, donc les mats, plus rares, pèsent autant que Nothing. Les colonnes F1 Checkmate suivent les deux classes les plus difficiles.
  - Écart train - val : exactitude d'entraînement moins exactitude de validation, à l'époque gardée, en points. Plus il est grand, plus le réseau surapprend.
  - Époques : nombre moyen d'époques jouées avant l'arrêt anticipé ou le plafond.
  - s / époque : temps moyen d'une époque, qui dépend du poste et du nombre de runs en parallèle.
  - Paramètres : nombre de poids et de biais du réseau.
  - Tableau par tranche : exactitude selon le nombre de pièces du plateau (`10_pieces` : 2 à 9 pièces, `20_pieces` : 10 à 19, `many_pieces` : 20 à 32, voir R00).
  - Tableau de test : seulement aux jalons (E01, F01, F02).
- **Figures** :
  - `*_curves.png` : perte à gauche, exactitude à droite, à chaque époque ; une couleur par variante, trait plein pour l'entraînement, tirets pour la validation. Un écart qui s'ouvre entre les deux traits, ou une perte de validation qui remonte, signale le surapprentissage. La perte de validation est toujours la log loss des probabilités, quelle que soit la perte d'entraînement (E11).
  - `*_confusion.png` : meilleur run en validation ; une ligne par libellé attendu, une colonne par libellé prédit, et dans chaque case la part de la ligne et le nombre de plateaux. La diagonale est ce qui est juste.
  - `*_bars.png` : exactitude et F1 macro de validation par variante, l'écart type en barre d'erreur.
  - Les autres figures (`*_scaling`, `*_mc`, `*_uncertainty`, `*_progress`, `*_importance`, `*_compare`, `*_speedup`) sont expliquées dans leur entrée.
- **Rejouer une expérience** : la commande de chaque entrée relance ses runs. B01, E01, E02, E09, E11, H03, F01 et F02 retrouvent exactement les configs de leurs runs. B02 et E03 à E08 partaient de `configs/reference.conf` tel qu'il était à leur moment, et ce fichier a avancé avec chaque décision (elu, plateau, miroir...) : relancées aujourd'hui, elles comparent leurs variantes à la référence actuelle. La config exacte de chacun de leurs runs reste dans son `config.json`, et ce sont ces runs qui justifient les décisions. E10 se rejoue avec `tools.bench.mc`, la recherche d'hyperparamètres avec `tools.hpo.*` (journal `trials.jsonl`).
- **Quand un écart compte** : on le compare à l'écart type. Un écart plus petit que l'écart type n'est pas une victoire (E05c).
- **Du chiffre au réglage** : `decisions.md` dit ce qui a été décidé à partir de chaque entrée, et `defense.md` relie chaque réglage du réseau livré à sa preuve.

## Vocabulaire

- **Époque** : un passage complet sur le jeu d'entraînement, par lots de plateaux.
- **Graine** : le nombre qui fixe le hasard d'un run (poids initiaux, ordre des lots, dropout). Trois graines par variante mesurent la part du hasard.
- **Train, validation, test** : 80 % des plateaux pour apprendre, 10 % pour comparer, décider et arrêter l'entraînement, 10 % gardés pour constater le score aux jalons.
- **Surapprentissage** : le réseau apprend le train par cœur et progresse moins, voire recule, en validation.
- **Arrêt anticipé** : l'entraînement s'arrête quand la perte de validation ne baisse plus depuis quelques époques, et reprend les poids de la meilleure époque.
- **Dropout** : pendant l'entraînement, une part des neurones est éteinte au hasard à chaque lot, pour que le réseau ne dépende pas de quelques-uns. MC dropout : le garder à la prédiction et moyenner plusieurs passes (E10).
- **Décroissance des poids (L2)** : une petite pénalité qui tire les poids vers 0.
- **Taux d'apprentissage, calendrier** : la taille des pas qui corrigent les poids, et la façon de la réduire en cours d'entraînement.
- **Perte** : le nombre que l'entraînement fait baisser. Entropie croisée, erreur quadratique et lissage des libellés : E11.
- **Augmentation** : plateaux transformés sans changer leur libellé, ici le miroir a-h (E08).

## Index

| Id | Sujet | Décision |
| --- | --- | --- |
| R00 | Dataset fourni | D03, D08 |
| B01 | Entraînements en parallèle | aucun changement (bonus calcul parallèle mesuré) |
| B02 | Entraînement sur GPU (CuPy) contre CPU (numpy) | D21 |
| E01 | Référence MLP 512/256 et premier réseau livré | D17 |
| E02 | Sortie : 5 classes contre plateau vu du camp qui a le trait | D18 |
| E03 | Initialisation des poids | aucun changement (He conservé) |
| E04 | Activation des couches cachées | D19 |
| E05 | Taille de lot, optimiseur, taux d'apprentissage et calendrier | aucun changement |
| E06 | Déséquilibre des classes | D22, annulée par D24 |
| E07 | Surapprentissage, régularisation et taille du train | D23, puis D24 (retour à elu seul) |
| E08 | Augmentation par symétrie | D25 |
| E09 | Capacité du réseau | aucun changement ; bornes de la Partie 6 (D26) |
| E10 | MC dropout et incertitude | aucun changement (prédiction classique) |
| E11 | Fonction de perte | D29 |
| H01 | Recherche aléatoire d'hyperparamètres | aucune décision (voir H03) |
| H02 | Algorithme génétique | aucune décision (voir H03) |
| H03 | Comparaison des méthodes et configuration retenue | D27, D28 |
| F01 | Réseau final et évaluation sur le test | aucune nouvelle décision (réseau livré de D27, remplacé par F02) |
| F02 | Réseau final avec lissage des libellés et évaluation sur le test | aucune nouvelle décision (réseau livré de D29) |

Préfixes : R (données), E (expériences), B (performance de calcul), H (recherche d'hyperparamètres), F (réseau final).

## R00 · Dataset fourni

- Question : que contient le dataset fourni, et qu'est-ce qui doit conditionner la conception ?
- Méthode : `python3 -m tools.data.analyze`, après `make data`. Chaque ligne est lue par l'analyzer et chaque label est recalculé avec un moteur de règles d'échecs (python-chess).
- Run : `runs/r00_dataset/analysis.json`
- Figures : `docs/figures/dataset_classes.png`, `docs/figures/dataset_buckets.png`, `docs/figures/dataset_pieces.png`

### Contenu

| Fichier | Lignes | Répartition |
| --- | ---: | --- |
| `check/10_pieces.txt` | 75 198 | Check White 38 454, Check Black 36 744 |
| `check/20_pieces.txt` | 100 000 | Check White 53 171, Check Black 46 829 |
| `check/many_pieces.txt` | 74 102 | Check White 43 962, Check Black 30 140 |
| `checkmate/10_pieces.txt` | 45 087 | Checkmate White 23 144, Checkmate Black 21 943 |
| `checkmate/20_pieces.txt` | 100 000 | Checkmate White 53 875, Checkmate Black 46 125 |
| `checkmate/many_pieces.txt` | 28 632 | Checkmate White 17 276, Checkmate Black 11 356 |
| `nothing/10_pieces.txt` | 100 000 | Nothing 100 000 |
| `nothing/20_pieces.txt` | 100 000 | Nothing 100 000 |
| `nothing/many_pieces.txt` | 100 000 | Nothing 100 000 |
| **Total** | **723 019** | |

| Classe | Lignes | Part |
| --- | ---: | ---: |
| Nothing | 300 000 | 41,5 % |
| Check White | 135 587 | 18,8 % |
| Check Black | 113 713 | 15,7 % |
| Checkmate White | 94 295 | 13,0 % |
| Checkmate Black | 79 424 | 11,0 % |

Tranches de pièces : `10_pieces` contient de 2 à 9 pièces, `20_pieces` de 10 à 19, `many_pieces` de 20 à 32.

![Répartition des libellés](figures/dataset_classes.png)

![Composition de chaque tranche](figures/dataset_buckets.png)

### Constats

| Constat | Chiffre | Conséquence |
| --- | --- | --- |
| Labels conformes aux règles | 723 019 / 723 019 | pas de bruit d'étiquetage à traiter |
| La couleur du label est celle du camp qui n'a **pas** le trait | 423 019 / 423 019 lignes Check et Checkmate | trait encodé en entrée ; variante canonicalisée à mesurer (D03) |
| Positions de pat | 0 | le bonus pat demanderait de générer des données |
| Doublons (placement, trait, roque, en passant identiques) | 7 460, tous de même label ; 715 559 positions uniques | dédoublonner avant le découpage, sinon fuite entre entraînement et test |
| Trait | noirs 388 181, blancs 334 838 | léger déséquilibre, couvert par la stratification |
| Droits de roque présents | 23 677 lignes | sans effet sur l'état d'échec, non encodés |
| Case en passant présente | 209 lignes | impact négligeable, non encodée par défaut |
| Échecs doubles | 1 272 en Check, 849 en Checkmate | cas difficiles à surveiller dans les erreurs |
| Un roi par camp | 723 019 / 723 019 | validation stricte possible à la lecture |
| Positions signalées impossibles par le moteur de règles (`Board.status()`) | 12 | conservées, labels cohérents |

### Lecture

Le dataset est propre et cohérent avec les règles. La difficulté ne viendra pas des labels mais :
- de la classe mat, la plus rare (24 %), surtout avec beaucoup de pièces (28 632 lignes) ;
- de la distinction entre échec et mat, qui dépend des cases de fuite du roi et des pièces qui peuvent s'interposer.

Le nombre de pièces dépend de la classe en dehors de la tranche 10 à 19, où les trois états ont la même distribution. Avec 2 à 9 pièces, le nombre de mats est à peu près constant, alors que les Nothing et les Check augmentent avec le nombre de pièces. Au-delà de 20 pièces, les mats et les échecs se raréfient plus vite que les Nothing. Un réseau peut s'appuyer sur ce biais au lieu des règles : c'est pourquoi les résultats sont aussi donnés par tranche.

![Nombre de pièces par état](figures/dataset_pieces.png)

## B01 · Entraînements en parallèle

- Question : lancer plusieurs entraînements à la fois, un fil de calcul BLAS par processus, va-t-il plus vite que les lancer l'un après l'autre avec tous les fils, et les résultats restent-ils les mêmes ?
- Méthode : `python3 -m tools.bench.parallel experiments/b01_parallel.toml --workers 1 2 3 6`. Les mêmes 6 runs (`configs/baseline.conf`, graines 1 à 6, un quart du train, 3 époques) sont relancés avec 1, 2, 3 et 6 workers. Avec 1 worker, les runs se suivent dans le processus courant et numpy utilise tous ses fils ; au-delà, chaque worker est un processus neuf limité à un fil. Poste : Ryzen 5 7600X, 6 coeurs et 12 fils.
- Run : `runs/b01_parallel/timing.json`, et les 6 runs dans `runs/b01_parallel/baseline_s*/`
- Figure : `docs/figures/b01_speedup.png`

| Workers | Temps total (s) | Accélération |
| ---: | ---: | ---: |
| 1 | 82,3 | 1,00 |
| 2 | 38,0 | 2,17 |
| 3 | 28,4 | 2,90 |
| 6 | 18,5 | 4,44 |

Résultats identiques dans les 4 cas : mêmes métriques et mêmes historiques, au temps près.

![Temps et accélération selon le nombre de workers](figures/b01_speedup.png)

- Lecture : avec des matrices de cette taille (lots de 256, couche de 256), un fil par processus est bien plus efficace que plusieurs fils sur un seul entraînement : 2 workers vont déjà plus de 2 fois plus vite. Le gain continue jusqu'à 6 workers, un par coeur physique. Les résultats ne dépendent pas du nombre de workers, donc les expériences peuvent tourner en parallèle sans changer les chiffres.
- Décision : aucun changement de réseau ; les expériences se lancent avec `--workers` jusqu'au nombre de coeurs.

## B02 · Entraînement sur GPU (CuPy) contre CPU (numpy)

- Question : le moteur GPU optionnel (D21) donne-t-il les mêmes résultats que numpy, et va-t-il plus vite ?
- Méthode : la référence de E05 (elu, sur un quart du train, D20) entraînée avec les mêmes graines par numpy sur le CPU (un fil BLAS par run) et par CuPy sur le GPU. Les trois runs GPU tournent ensemble, puis les trois runs CPU. Poste : Intel i9-10900K, NVIDIA RTX 3080, CUDA 13, CuPy 14.1.1.
- Commande : `python3 -m tools.bench.run experiments/b02_backend.toml --workers 3` (après `pip install -r requirements-gpu.txt`)
- Run : `runs/b02_backend/`
- Figures : `docs/figures/b02_curves.png`, `docs/figures/b02_bars.png`

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cpu | 3 | 82,96 ± 0,05 | 81,07 ± 0,03 | 80,74 ± 0,20 | 80,90 ± 0,17 | 6,69 ± 0,15 | 21,7 | 10,3 | 525 827 |
| gpu | 3 | 82,96 ± 0,05 | 81,07 ± 0,03 | 80,74 ± 0,20 | 80,90 ± 0,17 | 6,69 ± 0,15 | 21,7 | 3,0 | 525 827 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| cpu | 84,63 ± 0,05 | 80,76 ± 0,16 | 84,46 ± 0,26 |
| gpu | 84,63 ± 0,05 | 80,76 ± 0,16 | 84,46 ± 0,26 |

![Courbes d'apprentissage sur CPU et sur GPU](figures/b02_curves.png)

![Scores de validation sur CPU et sur GPU](figures/b02_bars.png)

- Lecture : sur chaque graine, les deux moteurs donnent exactement la même exactitude, la même matrice de confusion et la même meilleure époque ; leurs pertes de validation diffèrent de moins de 3e-7 à chaque époque, la trace d'additions en float32 faites dans un autre ordre. Les runs CPU retrouvent aussi exactement les scores de la référence de E05a. Une époque passe de 10,3 s à 3,0 s, soit 3,4 fois plus vite. La carte n'est pas à son plein rendement : avec des lots de 256 et des couches de 512, chaque pas lance des dizaines de petits calculs (Adam met à jour chaque tenseur en plusieurs opérations), et le temps passe surtout à les lancer et à envoyer chaque lot sur la carte. Les lots restent de 256 (E05a).
- Décision : D21 (moteur GPU optionnel pour entraîner) ; la suite de la Partie 5 tourne sur GPU, sauf les lots de 1 de E05e.

## E01 · Référence et premier réseau livré

- Question : que vaut le MLP de référence sur le split figé, et quel réseau livrer en premier ?
- Référence : `configs/e01_reference.conf`, figée depuis D18 (769 -> 512 relu -> dropout 0,2 -> 256 relu -> 5, adam 0,001, lots de 256, plateau, arrêt anticipé sur la perte de validation avec patience 5)
- Variantes : reference ; 3 graines ; évaluée sur val et sur test (jalon)
- Commande : `python3 -m tools.bench.run experiments/e01_baseline.toml --workers 3`
- Run : `runs/e01_baseline/`
- Figures : `docs/figures/e01_curves.png`, `docs/figures/e01_confusion.png`, `docs/figures/e01_bars.png`

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reference | 3 | 85,88 ± 0,08 | 83,92 ± 0,12 | 83,68 ± 0,58 | 82,24 ± 0,58 | 4,46 ± 0,31 | 13,3 | 33,7 | 526 853 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| reference | 88,05 ± 0,08 | 83,69 ± 0,13 | 86,85 ± 0,23 |

| Variante | Exactitude test (%) | F1 macro test (%) | Exactitude test 10_pieces (%) | Exactitude test 20_pieces (%) | Exactitude test many_pieces (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| reference | 85,58 ± 0,05 | 83,70 ± 0,08 | 87,60 ± 0,08 | 83,42 ± 0,12 | 86,66 ± 0,09 |

![Courbes d'apprentissage des 3 graines](figures/e01_curves.png)

![Matrice de confusion du run livré en validation](figures/e01_confusion.png)

![Scores de validation](figures/e01_bars.png)

- Lecture : les 3 graines donnent 85,9 % en validation à 0,1 point près, et le test confirme (85,6 %) : les choix faits sur la validation ne sont pas sur-ajustés. La perte de validation est minimale vers l'époque 8 ou 9 puis remonte alors que l'exactitude d'entraînement continue vers 95 % : le réseau surapprend vite, et l'arrêt anticipé s'arrête 5 époques plus tard en restaurant les meilleurs poids (écart train - val de 4,5 points à la meilleure époque). Les erreurs ne mélangent jamais les couleurs : elles portent sur l'état, entre échec et mat de la même couleur (jusqu'à 20 % des Checkmate Black pris pour des Check Black) et entre Nothing et échec. La tranche de 10 à 19 pièces reste la plus difficile (83,7 %).
- Livraison : le run de la graine 3 (meilleure exactitude de validation, 85,93 %, test 85,53 %) est copié en `my_torch_network.nn` (2,1 Mo). Sur les 5 plateaux du sujet, il donne la sortie de l'exemple `full` du sujet, et `make check-dump` le charge et prédit dans l'image Epitech.
- Décision : D17 (référence des expériences de la Partie 5).

## E02 · Sortie : 5 classes contre plateau vu du camp qui a le trait

- Question : vaut-il mieux prédire les 5 libellés complets avec le trait en entrée, ou voir le plateau du point de vue du camp qui a le trait et prédire 3 états (`Nothing`, `Check`, `Checkmate`), la couleur venant du trait ?
- Référence : `configs/e01_reference.conf` (`onehot769` + `full5`, la référence de E01)
- Variantes : full5 (la référence) ; canonical3 (`canonical768` + `canonical3`, même réseau avec 768 entrées et 3 sorties) ; 3 graines. Les deux sont notées sur les libellés complets décodés.
- Commande : `python3 -m tools.bench.run experiments/e02_output.toml --workers 3`
- Run : `runs/e02_output/`
- Figures : `docs/figures/e02_curves.png`, `docs/figures/e02_confusion.png`, `docs/figures/e02_bars.png`
- Poste : Intel i9-10900K, 3 workers, avant l'accélération d'Adam (les secondes par époque ne se comparent qu'à l'intérieur de E02).

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| canonical3 | 3 | 91,36 ± 0,09 | 89,78 ± 0,11 | 88,48 ± 0,09 | 88,43 ± 0,25 | 3,22 ± 0,20 | 13,7 | 84,9 | 525 827 |
| full5 | 3 | 85,90 ± 0,21 | 83,92 ± 0,14 | 83,88 ± 0,29 | 82,11 ± 0,36 | 4,69 ± 0,27 | 13,7 | 87,6 | 526 853 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| canonical3 | 93,38 ± 0,12 | 90,07 ± 0,04 | 91,13 ± 0,24 |
| full5 | 88,02 ± 0,30 | 83,74 ± 0,24 | 86,87 ± 0,15 |

![Courbes d'apprentissage des deux variantes](figures/e02_curves.png)

![Matrice de confusion du meilleur run en validation](figures/e02_confusion.png)

![Scores de validation](figures/e02_bars.png)

- Lecture : le plateau vu du camp qui a le trait gagne 5,5 points d'exactitude et 5,9 points de F1 macro, soit 25 fois l'écart type. Le gain touche chaque classe (F1 des mats + 4,6 et + 6,3 points) et chaque tranche (+ 4,3 à + 6,3 points), pour le même nombre de paramètres. Un échec des blancs et un échec des noirs deviennent le même motif, appris avec deux fois plus d'exemples ; l'écart entre entraînement et validation baisse aussi (3,2 points contre 4,7). La couleur décodée ne peut pas être fausse : seul le camp qui a le trait peut être en échec, c'est une règle du jeu et pas seulement une propriété du dataset (R00). Les erreurs restantes portent sur l'état : environ 9 % des mats pris pour des échecs et 8 % des échecs pris pour des mats, puis 4 % des échecs pris pour des Nothing. La variante full5 retrouve le chiffre de E01 (85,90 % contre 85,88 %) sur un autre poste.
- Décision : D18 (`canonical768` + `canonical3` devient la référence).

## E03 · Initialisation des poids

- Question : quelle initialisation pour les couches cachées relu ?
- Référence : `configs/reference.conf` (après E02, He normale par défaut pour relu)
- Variantes : he_normal (la référence) ; normal (normale naïve d'écart type 0,01) ; xavier_normal ; lecun_normal ; la couche de sortie garde son initialisation par défaut ; 3 graines
- Commande : `python3 -m tools.bench.run experiments/e03_init.toml --workers 10`
- Run : `runs/e03_init/`
- Figures : `docs/figures/e03_curves.png`, `docs/figures/e03_confusion.png`, `docs/figures/e03_bars.png`
- Poste : Intel i9-10900K, 10 workers. Les deux derniers runs de lecun_normal ont tourné presque seuls, d'où leur temps par époque plus court : la colonne ne se compare pas ici.

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| he_normal | 3 | 91,36 ± 0,09 | 89,78 ± 0,11 | 88,48 ± 0,09 | 88,43 ± 0,25 | 3,22 ± 0,20 | 13,7 | 115,0 | 525 827 |
| lecun_normal | 3 | 91,33 ± 0,33 | 89,72 ± 0,37 | 88,23 ± 0,44 | 88,28 ± 0,29 | 3,22 ± 0,49 | 13,7 | 64,5 | 525 827 |
| normal | 3 | 90,99 ± 0,23 | 89,31 ± 0,27 | 87,63 ± 0,19 | 87,74 ± 0,45 | 2,77 ± 0,39 | 12,0 | 119,4 | 525 827 |
| xavier_normal | 3 | 91,34 ± 0,23 | 89,74 ± 0,24 | 88,14 ± 0,26 | 88,33 ± 0,25 | 3,07 ± 0,40 | 13,3 | 115,4 | 525 827 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| he_normal | 93,38 ± 0,12 | 90,07 ± 0,04 | 91,13 ± 0,24 |
| lecun_normal | 93,38 ± 0,39 | 89,95 ± 0,32 | 91,20 ± 0,32 |
| normal | 93,19 ± 0,26 | 89,48 ± 0,23 | 90,92 ± 0,20 |
| xavier_normal | 93,33 ± 0,13 | 89,90 ± 0,29 | 91,38 ± 0,39 |

![Courbes d'apprentissage des quatre initialisations](figures/e03_curves.png)

![Matrice de confusion du meilleur run en validation](figures/e03_confusion.png)

![Scores de validation](figures/e03_bars.png)

- Lecture : avec Adam et deux couches cachées, l'initialisation compte peu. He, LeCun et Xavier finissent à 0,03 point les unes des autres, bien moins que leurs écarts types. La normale naïve part le plus vite (devant en validation aux deux premières époques sur la figure) : ses petits poids donnent des sorties presque nulles, et Adam, qui normalise chaque pas, fixe lui-même l'échelle. Mais sa perte de validation remonte plus tôt, l'arrêt anticipé coupe vers l'époque 12, et elle finit 0,37 point sous He, plus que les écarts types. Le réseau est trop peu profond pour que les variances explosent ou s'éteignent, ce qui est le problème que règlent He et Xavier.
- Décision : aucun changement, He normale reste l'initialisation des couches relu (c'est aussi le défaut du module).

## E04 · Activation des couches cachées

- Question : quelle activation pour les couches cachées ?
- Référence : `configs/reference.conf` (après E03 : relu, He normale)
- Variantes : relu (la référence) ; leaky_relu (pente 0,01) et elu (alpha 1), avec He normale ; tanh et sigmoid, avec Xavier uniforme (chaque activation garde l'initialisation que le module lui donne par défaut) ; 3 graines
- Commande : `python3 -m tools.bench.run experiments/e04_activation.toml --workers 4`
- Run : `runs/e04_activation/`
- Figures : `docs/figures/e04_curves.png`, `docs/figures/e04_confusion.png`, `docs/figures/e04_bars.png`
- Poste : Intel i9-10900K, 4 runs à la fois. Les runs ont été lancés en trois fois après des interruptions ; chacun est déterministe, seul son temps dépend de la charge, restée de 4 runs.

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| elu | 3 | 92,39 ± 0,25 | 90,90 ± 0,26 | 89,49 ± 0,40 | 89,55 ± 0,18 | 2,91 ± 0,26 | 31,3 | 44,6 | 525 827 |
| leaky_relu | 3 | 91,36 ± 0,13 | 89,78 ± 0,17 | 88,33 ± 0,15 | 88,47 ± 0,34 | 3,25 ± 0,13 | 13,7 | 43,1 | 525 827 |
| relu | 3 | 91,36 ± 0,09 | 89,78 ± 0,11 | 88,48 ± 0,09 | 88,43 ± 0,25 | 3,22 ± 0,20 | 13,7 | 41,7 | 525 827 |
| sigmoid | 3 | 91,91 ± 0,12 | 90,47 ± 0,15 | 89,32 ± 0,22 | 89,36 ± 0,10 | 3,56 ± 0,39 | 38,3 | 46,0 | 525 827 |
| tanh | 3 | 90,22 ± 0,29 | 88,52 ± 0,32 | 87,01 ± 0,51 | 87,28 ± 0,15 | 3,71 ± 0,44 | 36,7 | 41,8 | 525 827 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| elu | 94,05 ± 0,26 | 91,18 ± 0,25 | 92,42 ± 0,28 |
| leaky_relu | 93,39 ± 0,10 | 90,03 ± 0,23 | 91,18 ± 0,01 |
| relu | 93,38 ± 0,12 | 90,07 ± 0,04 | 91,13 ± 0,24 |
| sigmoid | 93,33 ± 0,07 | 90,94 ± 0,11 | 91,86 ± 0,25 |
| tanh | 92,26 ± 0,40 | 88,62 ± 0,16 | 90,44 ± 0,48 |

![Courbes d'apprentissage des cinq activations](figures/e04_curves.png)

![Matrice de confusion du meilleur run en validation](figures/e04_confusion.png)

![Scores de validation](figures/e04_bars.png)

- Lecture : elu gagne 1,03 point d'exactitude et 1,12 point de F1 macro sur relu, environ 4 fois l'écart type, et le gain touche les deux mats et chaque tranche. Les courbes montrent pourquoi. Avec relu (et leaky_relu, identique ici à 0,01 point près), l'entraînement va très vite, la perte de validation touche son minimum vers l'époque 8 puis remonte pendant que l'exactitude d'entraînement file vers 97 % : le réseau mémorise. Avec elu, l'entraînement est plus lent, et la perte de validation baisse encore jusque vers l'époque 25 à 30, plus bas que celle de relu ; l'écart entre entraînement et validation est aussi le plus petit. Les activations lisses surapprennent moins vite, mais sigmoid et tanh saturent : sigmoid monte lentement et atteint presque le plafond de 40 époques (91,91 %), tanh finit sous relu. La contrepartie d'elu est le temps : 31 époques au lieu de 14, pour un temps par époque à peine plus élevé.
- Décision : D19 (elu devient l'activation des couches cachées).

## E05 · Taille de lot, optimiseur, taux d'apprentissage et calendrier

- Question : quelle taille de lot, quel optimiseur, quel taux d'apprentissage et quel calendrier ? Et que vaut la descente de gradient stochastique (lots de 1) face aux mini-lots ?
- Référence : `configs/reference.conf` (après E04 : elu), entraînée sur un quart du train (D20)
- Méthode : une variable à la fois, en cinq expériences chaînées (E05a à E05e) ; chacune part du gagnant de la précédente.
- Poste : Intel i9-10900K, 4 runs à la fois.

### E05a · Taille de lot

- Variantes : lots de 32, 64, 128, 256 (la référence), 512 et 1024, Adam à 0,001 ; 3 graines
- Commande : `python3 -m tools.bench.run experiments/e05a_batch.toml --workers 4`
- Run : `runs/e05a_batch/`
- Figures : `docs/figures/e05a_curves.png`, `docs/figures/e05a_confusion.png`, `docs/figures/e05a_bars.png`

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| batch_1024 | 3 | 82,34 ± 0,35 | 80,37 ± 0,31 | 80,24 ± 0,29 | 80,55 ± 0,20 | 7,12 ± 0,95 | 29,0 | 11,5 | 525 827 |
| batch_128 | 3 | 82,63 ± 0,36 | 80,76 ± 0,36 | 80,80 ± 0,48 | 80,73 ± 0,59 | 5,62 ± 0,91 | 17,7 | 20,8 | 525 827 |
| batch_256 | 3 | 82,96 ± 0,05 | 81,07 ± 0,03 | 80,74 ± 0,20 | 80,90 ± 0,17 | 6,69 ± 0,15 | 21,7 | 14,9 | 525 827 |
| batch_32 | 3 | 83,16 ± 0,24 | 81,22 ± 0,14 | 80,83 ± 0,20 | 81,09 ± 0,48 | 5,76 ± 1,28 | 16,3 | 56,0 | 525 827 |
| batch_512 | 3 | 82,65 ± 0,32 | 80,69 ± 0,33 | 80,44 ± 0,25 | 80,83 ± 0,46 | 7,06 ± 1,15 | 24,7 | 13,8 | 525 827 |
| batch_64 | 3 | 82,52 ± 0,42 | 80,65 ± 0,46 | 80,76 ± 0,46 | 80,88 ± 0,69 | 4,91 ± 0,48 | 16,3 | 33,6 | 525 827 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| batch_1024 | 83,97 ± 0,50 | 80,23 ± 0,38 | 83,77 ± 0,17 |
| batch_128 | 84,07 ± 0,46 | 80,49 ± 0,54 | 84,29 ± 0,32 |
| batch_256 | 84,63 ± 0,05 | 80,76 ± 0,16 | 84,46 ± 0,26 |
| batch_32 | 84,66 ± 0,38 | 81,07 ± 0,26 | 84,68 ± 0,32 |
| batch_512 | 84,30 ± 0,65 | 80,49 ± 0,19 | 84,11 ± 0,21 |
| batch_64 | 83,90 ± 0,39 | 80,58 ± 0,70 | 83,93 ± 0,26 |

![Courbes d'apprentissage des six tailles de lot](figures/e05a_curves.png)

![Scores de validation](figures/e05a_bars.png)

- Lecture : aucun lot ne bat 256 de plus d'un écart type. De 32 à 1024, les exactitudes tiennent dans une bande de 0,8 point, sans ordre net (64 passe sous 128 et sous 32). Les petits lots atteignent leur meilleur score plus tôt (16 époques contre 22), et le bruit de leur gradient freine un peu le surapprentissage (écart entre entraînement et validation de 4,9 à 5,8 points contre 6,7), sans gain net en validation. Le coût, lui, change beaucoup : une époque prend 56 s avec des lots de 32 contre 14,9 s avec 256, car chaque pas paie la mise à jour complète d'Adam sur tous les poids, et les produits matriciels sont trop petits pour être efficaces. Au-delà de 256, l'époque ne raccourcit presque plus (13,8 s puis 11,5 s), et il faut plus d'époques (25 à 29) pour un score un peu plus bas : à taux fixe, moins de pas par époque.
- Décision : aucun changement, lots de 256.

### E05b · Optimiseur

- Variantes : sgd (taux 0,1) ; momentum (sgd, taux 0,01, momentum 0,9) ; nesterov (pareil, avec Nesterov) ; adam (la référence, taux 0,001) ; lots de 256 ; 3 graines
- Commande : `python3 -m tools.bench.run experiments/e05b_optimizer.toml --workers 4`
- Run : `runs/e05b_optimizer/`
- Figures : `docs/figures/e05b_curves.png`, `docs/figures/e05b_confusion.png`, `docs/figures/e05b_bars.png`

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adam | 3 | 82,96 ± 0,05 | 81,07 ± 0,03 | 80,74 ± 0,20 | 80,90 ± 0,17 | 6,69 ± 0,15 | 21,7 | 11,1 | 525 827 |
| momentum | 3 | 78,22 ± 0,37 | 76,21 ± 0,40 | 77,76 ± 0,33 | 77,57 ± 0,05 | 2,11 ± 0,22 | 40,0 | 9,3 | 525 827 |
| nesterov | 3 | 78,17 ± 0,36 | 76,17 ± 0,39 | 77,74 ± 0,53 | 77,40 ± 0,46 | 2,30 ± 0,21 | 40,0 | 9,5 | 525 827 |
| sgd | 3 | 68,07 ± 1,70 | 65,40 ± 1,92 | 68,98 ± 2,45 | 68,40 ± 2,46 | 0,03 ± 0,31 | 40,0 | 9,5 | 525 827 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| adam | 84,63 ± 0,05 | 80,76 ± 0,16 | 84,46 ± 0,26 |
| momentum | 77,42 ± 0,59 | 76,41 ± 0,17 | 81,73 ± 0,43 |
| nesterov | 77,41 ± 0,66 | 76,37 ± 0,22 | 81,64 ± 0,42 |
| sgd | 67,56 ± 1,71 | 65,46 ± 1,95 | 72,48 ± 1,36 |

![Courbes d'apprentissage des quatre optimiseurs](figures/e05b_curves.png)

![Scores de validation](figures/e05b_bars.png)

- Lecture : Adam l'emporte de loin, 4,7 points devant momentum et Nesterov (identiques ici) et près de 15 points devant sgd seul, en deux fois moins d'époques. Les trois variantes sgd s'arrêtent au plafond de 40 époques sans avoir convergé : leur perte d'entraînement baisse encore et leur écart entre entraînement et validation reste presque nul. Les courbes montrent aussi un palier au départ : la perte reste vers 0,8 pendant 5 à 10 époques avant de redescendre, sgd seul oscille pendant les premières époques et reste coincé autour de 65 %. L'entrée explique l'écart : chaque case d'une pièce donnée n'est occupée que dans une petite partie des plateaux, donc le gradient de son poids est souvent nul et petit en moyenne. sgd applique le même taux à tous les poids et ces poids rares avancent lentement ; Adam divise chaque pas par l'amplitude récente du gradient de ce poids, et les poids rares avancent aussi vite que les autres. Avec plus d'époques ou un taux réglé pour lui, sgd avec momentum se rapprocherait peut-être d'Adam, mais au prix d'un réglage de plus et d'entraînements bien plus longs.
- Décision : aucun changement, Adam.

### E05c · Taux d'apprentissage

- Variantes : Adam à 0,0003, 0,001 (la référence) et 0,003 ; lots de 256 ; 3 graines
- Commande : `python3 -m tools.bench.run experiments/e05c_lr.toml --workers 4`
- Run : `runs/e05c_lr/`
- Figures : `docs/figures/e05c_curves.png`, `docs/figures/e05c_confusion.png`, `docs/figures/e05c_bars.png`

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lr_1e-3 | 3 | 82,96 ± 0,05 | 81,07 ± 0,03 | 80,74 ± 0,20 | 80,90 ± 0,17 | 6,69 ± 0,15 | 21,7 | 11,8 | 525 827 |
| lr_3e-3 | 3 | 83,38 ± 0,44 | 81,48 ± 0,50 | 81,73 ± 0,55 | 81,92 ± 0,76 | 5,65 ± 1,15 | 15,7 | 11,9 | 525 827 |
| lr_3e-4 | 3 | 82,17 ± 0,14 | 80,17 ± 0,16 | 79,90 ± 0,28 | 80,34 ± 0,20 | 7,52 ± 0,09 | 39,7 | 12,1 | 525 827 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| lr_1e-3 | 84,63 ± 0,05 | 80,76 ± 0,16 | 84,46 ± 0,26 |
| lr_3e-3 | 84,41 ± 0,34 | 81,60 ± 0,48 | 84,94 ± 0,51 |
| lr_3e-4 | 83,92 ± 0,17 | 79,92 ± 0,10 | 83,66 ± 0,18 |

![Courbes d'apprentissage des trois taux](figures/e05c_curves.png)

![Scores de validation](figures/e05c_bars.png)

- Lecture : à 0,0003, l'apprentissage est trop lent : il atteint le plafond de 40 époques et finit 0,8 point sous la référence. À 0,003, le réseau atteint son meilleur score en 16 époques au lieu de 22 et finit 0,42 point au-dessus, mais avec un écart type de 0,44 point : sa perte de validation oscille davantage d'une époque à l'autre (figure). Le gain est plus petit que l'écart type, ce n'est donc pas une victoire selon le protocole. Le bon taux est entre 0,001 et 0,003, une plage à donner à la recherche d'hyperparamètres de la Partie 6.
- Décision : aucun changement, taux de 0,001.

### E05d · Calendrier du taux d'apprentissage

- Variantes : constant ; step (taux divisé par 2 toutes les 10 époques) ; cosine (de 0,001 à 0 sur les 40 époques) ; plateau (la référence : taux divisé par 2 après 2 époques sans progrès de la perte de validation) ; 3 graines. La référence écrit désormais `schedule = { type = "plateau" }` : ses réglages sont ceux du module par défaut, le comportement est identique, et une variante peut ainsi passer à un calendrier qui n'a pas les mêmes réglages.
- Commande : `python3 -m tools.bench.run experiments/e05d_schedule.toml --workers 4`
- Run : `runs/e05d_schedule/`
- Figures : `docs/figures/e05d_curves.png`, `docs/figures/e05d_confusion.png`, `docs/figures/e05d_bars.png`

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| constant | 3 | 82,21 ± 0,70 | 80,30 ± 0,65 | 80,43 ± 0,10 | 80,61 ± 0,14 | 5,22 ± 1,12 | 19,7 | 12,2 | 525 827 |
| cosine | 3 | 82,54 ± 0,32 | 80,64 ± 0,28 | 80,65 ± 0,08 | 80,62 ± 0,23 | 6,12 ± 0,54 | 21,3 | 12,0 | 525 827 |
| plateau | 3 | 82,96 ± 0,05 | 81,07 ± 0,03 | 80,74 ± 0,20 | 80,90 ± 0,17 | 6,69 ± 0,15 | 21,7 | 11,7 | 525 827 |
| step | 3 | 82,14 ± 0,28 | 80,31 ± 0,23 | 80,59 ± 0,13 | 80,70 ± 0,06 | 5,29 ± 0,43 | 19,3 | 12,0 | 525 827 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| constant | 83,57 ± 0,88 | 80,16 ± 0,60 | 83,83 ± 0,71 |
| cosine | 84,08 ± 0,39 | 80,43 ± 0,27 | 84,04 ± 0,44 |
| plateau | 84,63 ± 0,05 | 80,76 ± 0,16 | 84,46 ± 0,26 |
| step | 83,31 ± 0,35 | 80,05 ± 0,28 | 84,01 ± 0,27 |

![Courbes d'apprentissage des quatre calendriers](figures/e05d_curves.png)

![Scores de validation](figures/e05d_bars.png)

- Lecture : les quatre calendriers suivent la même courbe pendant les 10 premières époques, puis se séparent quand la perte de validation approche de son minimum. plateau baisse le taux au moment où la validation cesse de progresser, ce qui affine les poids juste avant l'arrêt anticipé : il finit premier, avec le plus petit écart type. step baisse le taux à une époque fixe (la 11e), qui ne tombe pas forcément au bon moment ; cosine est pensé pour un horizon fixe de 40 époques, et l'arrêt anticipé le coupe vers l'époque 21, quand son taux vaut encore la moitié du départ. constant est le plus dispersé d'une graine à l'autre. Les écarts restent faibles (moins de 0,8 point), mais plateau bat cosine de plus d'un écart type.
- Décision : aucun changement, plateau.

### E05e · Descente de gradient stochastique (lots de 1)

- Variantes : sgd_batch_1 (sgd, lots de 1, taux 0,001) ; sgd_batch_32 (sgd, taux 0,01) ; sgd_batch_256 (sgd, taux 0,1, le sgd de E05b) ; reference (Adam, lots de 256) ; toutes sur 5 % du train (28 622 plateaux, le même sous-ensemble), car un lot de 1 est très lent en numpy ; 3 graines
- Commande : `python3 -m tools.bench.run experiments/e05e_online.toml --workers 4`
- Run : `runs/e05e_online/`
- Figures : `docs/figures/e05e_curves.png`, `docs/figures/e05e_confusion.png`, `docs/figures/e05e_bars.png`
- Poste : CPU, comme le reste de E05 (le GPU n'aide pas pour des lots de 1, D21). Les lots de 1 ont tourné pendant que d'autres expériences occupaient le GPU, leur temps par époque est un peu gonflé.

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reference | 3 | 68,99 ± 0,25 | 66,87 ± 0,11 | 69,37 ± 0,08 | 68,99 ± 0,18 | 9,72 ± 1,90 | 18,0 | 3,8 | 525 827 |
| sgd_batch_1 | 3 | 66,53 ± 1,60 | 63,96 ± 2,06 | 66,32 ± 2,37 | 65,90 ± 2,22 | 5,35 ± 1,86 | 40,0 | 94,3 | 525 827 |
| sgd_batch_256 | 3 | 62,75 ± 0,05 | 59,58 ± 0,10 | 62,35 ± 0,24 | 61,82 ± 0,18 | 2,42 ± 0,29 | 40,0 | 3,5 | 525 827 |
| sgd_batch_32 | 3 | 62,71 ± 0,20 | 59,55 ± 0,24 | 62,22 ± 0,50 | 61,85 ± 0,47 | 2,25 ± 0,04 | 40,0 | 5,4 | 525 827 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| reference | 68,57 ± 0,47 | 66,27 ± 0,16 | 73,45 ± 0,29 |
| sgd_batch_1 | 65,94 ± 1,36 | 63,60 ± 1,99 | 71,49 ± 1,30 |
| sgd_batch_256 | 62,03 ± 0,16 | 59,72 ± 0,09 | 67,98 ± 0,16 |
| sgd_batch_32 | 61,95 ± 0,42 | 59,71 ± 0,31 | 67,94 ± 0,19 |

![Courbes d'apprentissage, lots de 1 contre mini-lots](figures/e05e_curves.png)

![Scores de validation](figures/e05e_bars.png)

- Lecture : à sgd égal, les lots de 1 vont plus loin que les mini-lots (66,5 % contre 62,7 %) : à chaque époque, ils font 28 622 pas au lieu de 112 avec des lots de 256, et le bruit de chaque pas les fait sortir du palier où sgd en mini-lots reste coincé (E05b). Mais une époque coûte 94 s contre 3,5 s, 25 fois plus, parce que chaque pas ne traite qu'un plateau et paie tout le coût fixe d'une mise à jour ; les résultats varient aussi beaucoup d'une graine à l'autre. Adam en lots de 256 fait mieux que tous, en 18 époques. Les mini-lots sont le compromis : assez de pas pour avancer, des produits matriciels assez gros pour être efficaces, et un gradient moins bruité.
- Décision : aucun changement, Adam en lots de 256.

## E06 · Déséquilibre des classes

- Question : faut-il corriger le déséquilibre des classes (Nothing 41,5 %, Check 34,5 %, Checkmate 24,0 % avec `canonical3`), et comment ?
- Référence : `configs/reference.conf` (après E05 : elu, Adam 0,001, lots de 256, plateau), sur un quart du train (D20)
- Variantes : none (la référence) ; balanced (poids de la perte inverses des effectifs : n / (classes x effectif)) ; oversample (copies tirées au hasard des plateaux de chaque classe jusqu'à la taille de la plus grande, seulement à l'entraînement) ; 3 graines
- Commande : `python3 -m tools.bench.run experiments/e06_imbalance.toml --workers 4 --backend cupy`
- Run : `runs/e06_imbalance/`
- Figures : `docs/figures/e06_curves.png`, `docs/figures/e06_confusion.png`, `docs/figures/e06_bars.png`
- Poste : NVIDIA RTX 3080 (D21), 4 runs à la fois.

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced | 3 | 82,15 ± 0,79 | 80,42 ± 0,75 | 80,94 ± 0,34 | 81,03 ± 0,53 | 5,58 ± 1,65 | 20,0 | 5,3 | 525 827 |
| none | 3 | 82,96 ± 0,05 | 81,07 ± 0,03 | 80,74 ± 0,20 | 80,90 ± 0,17 | 6,69 ± 0,15 | 21,7 | 4,9 | 525 827 |
| oversample | 3 | 83,49 ± 0,24 | 81,90 ± 0,24 | 82,39 ± 0,46 | 82,84 ± 0,64 | 6,08 ± 0,96 | 20,0 | 6,2 | 525 827 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| balanced | 83,45 ± 1,05 | 80,28 ± 0,68 | 83,56 ± 0,71 |
| none | 84,63 ± 0,05 | 80,76 ± 0,16 | 84,46 ± 0,26 |
| oversample | 84,78 ± 0,24 | 82,01 ± 0,42 | 84,32 ± 0,28 |

![Courbes d'apprentissage des trois traitements](figures/e06_curves.png)

![Matrice de confusion du meilleur run en validation](figures/e06_confusion.png)

![Scores de validation](figures/e06_bars.png)

- Lecture : le sur-échantillonnage gagne 0,53 point d'exactitude, plus de deux fois son écart type, et 0,83 point de F1 macro ; le gain porte surtout sur les mats (F1 + 1,7 et + 1,9 point) et sur la tranche de 10 à 19 pièces, la plus difficile. Les mats, plus souvent vus, sont mieux reconnus, au prix de quelques plateaux Nothing de plus classés en échec ou en mat (matrice de confusion). Les poids de classe font l'inverse de ce qu'on attend : ils remontent le rappel des mats mais font perdre des échecs, et l'exactitude baisse de 0,8 point avec un écart type 15 fois plus grand. Un poids élevé grossit les pas faits sur les exemples rares, ce qui rend l'entraînement instable avec Adam ; une copie les montre plus souvent avec des pas normaux. À noter : une époque sur-échantillonnée compte 25 % de plateaux en plus (178 539 contre 143 112), donc aussi 25 % de mises à jour en plus pour un nombre d'époques semblable.
- Décision : D22 (sur-échantillonnage des classes rares), annulée par D24 : sur tout le train, le gain disparaît (E07c).

## E07 · Surapprentissage, régularisation et taille du train

- Question : comment le réseau surapprend-il, quelle régularisation l'en empêche, et combien de données faut-il ?
- Méthode : trois expériences. E07a compare les régularisations sur un quart du train (D20) ; E07b entraîne la référence issue de E07a sur 10 à 100 % du train ; E07c vérifie sur tout le train les choix faits sur un quart (garde-fou de D20).
- Poste : NVIDIA RTX 3080 (D21), 4 runs à la fois.

### E07a · Régularisation

- Référence : `configs/reference.conf` après E06 (elu, sur-échantillonnage), sur un quart du train
- Variantes : none (ni dropout, ni arrêt anticipé, ni L2 : 40 époques et les poids de la dernière) ; l2 (décroissance des poids de 1e-4, biais exclus, sans dropout ni arrêt) ; dropout (0,2 après la première couche, sans arrêt) ; early_stopping (arrêt anticipé seul) ; dropout_early_stopping (la référence) ; all (dropout, arrêt anticipé et L2). L'arrêt anticipé est coupé par une patience de 40 époques sans restauration des meilleurs poids ; 3 graines
- Commande : `python3 -m tools.bench.run experiments/e07a_regularization.toml --workers 4 --backend cupy`
- Run : `runs/e07a_regularization/`
- Figures : `docs/figures/e07a_curves.png`, `docs/figures/e07a_confusion.png`, `docs/figures/e07a_bars.png`

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 3 | 84,99 ± 0,11 | 83,39 ± 0,14 | 83,51 ± 0,32 | 84,03 ± 0,24 | 6,21 ± 0,10 | 40,0 | 6,1 | 525 827 |
| dropout_early_stopping | 3 | 83,49 ± 0,24 | 81,90 ± 0,24 | 82,39 ± 0,46 | 82,84 ± 0,64 | 6,08 ± 0,96 | 20,0 | 6,3 | 525 827 |
| dropout | 3 | 84,49 ± 0,10 | 82,87 ± 0,07 | 83,04 ± 0,20 | 83,48 ± 0,17 | 6,08 ± 0,96 | 40,0 | 6,2 | 525 827 |
| early_stopping | 3 | 82,91 ± 0,79 | 81,26 ± 0,80 | 81,73 ± 0,53 | 82,29 ± 0,34 | 7,00 ± 1,89 | 15,3 | 5,3 | 525 827 |
| l2 | 3 | 85,00 ± 0,25 | 83,26 ± 0,26 | 83,06 ± 0,15 | 83,41 ± 0,44 | 7,33 ± 0,68 | 40,0 | 5,4 | 525 827 |
| none | 3 | 83,91 ± 0,14 | 82,20 ± 0,14 | 82,27 ± 0,14 | 82,66 ± 0,14 | 7,00 ± 1,89 | 40,0 | 5,3 | 525 827 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| all | 86,25 ± 0,16 | 83,59 ± 0,16 | 85,75 ± 0,11 |
| dropout_early_stopping | 84,78 ± 0,24 | 82,01 ± 0,42 | 84,32 ± 0,28 |
| dropout | 86,02 ± 0,20 | 83,02 ± 0,13 | 85,05 ± 0,29 |
| early_stopping | 84,14 ± 1,20 | 81,24 ± 0,85 | 84,11 ± 0,29 |
| l2 | 86,78 ± 0,26 | 83,28 ± 0,32 | 85,68 ± 0,23 |
| none | 85,83 ± 0,21 | 82,15 ± 0,19 | 84,49 ± 0,14 |

![Courbes d'apprentissage des six régularisations](figures/e07a_curves.png)

![Scores de validation](figures/e07a_bars.png)

- Lecture : sans régularisation, le réseau mémorise : l'exactitude d'entraînement monte vers 98 %, la perte de validation touche son minimum vers l'époque 10 puis remonte jusqu'à la fin, et l'écart final entre entraînement et validation atteint environ 14 points (figure). Chaque régularisation réduit cet écart. Le résultat le plus instructif concerne l'arrêt anticipé : surveillé sur la perte de validation, il s'arrête trop tôt. La perte remonte parce que le réseau devient trop sûr de lui sur ses erreurs, alors que son exactitude progresse encore ; none, entraîné 40 époques, finit d'ailleurs 1 point au-dessus de early_stopping. L2 retient la perte de validation : elle baisse jusqu'à l'époque 40, l'arrêt anticipé ne se déclenche plus, et all finit 1,5 point au-dessus de la référence, avec le plus petit écart final (environ 6 points) et un écart type parmi les plus petits.
- Décision : D23 (L2 de 1e-4 ajouté à la référence), annulée par D24 après E07c.

### E07b · Taille du train

- Référence : celle de E07a avec L2 (elu, sur-échantillonnage, dropout, arrêt anticipé, L2)
- Variantes : 10 %, 25 %, 50 % et 100 % du train (sous-ensembles stratifiés, toujours les mêmes) ; 3 graines. La taille comptée dans la figure inclut les copies du sur-échantillonnage.
- Commande : `python3 -m tools.bench.run experiments/e07b_train_size.toml --workers 4 --backend cupy`
- Run : `runs/e07b_train_size/`
- Figures : `docs/figures/e07b_scaling.png`, `docs/figures/e07b_curves.png`, `docs/figures/e07b_bars.png`, `docs/figures/e07b_confusion.png`

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| size_100 | 3 | 90,63 ± 0,20 | 89,14 ± 0,20 | 88,05 ± 0,25 | 88,46 ± 0,15 | 1,20 ± 0,14 | 40,0 | 23,2 | 525 827 |
| size_10 | 3 | 77,08 ± 0,10 | 75,34 ± 0,14 | 77,49 ± 0,11 | 77,58 ± 0,16 | 8,44 ± 0,63 | 26,0 | 2,4 | 525 827 |
| size_25 | 3 | 84,99 ± 0,11 | 83,39 ± 0,14 | 83,51 ± 0,32 | 84,03 ± 0,24 | 6,21 ± 0,10 | 40,0 | 5,8 | 525 827 |
| size_50 | 3 | 88,59 ± 0,33 | 87,06 ± 0,36 | 86,41 ± 0,28 | 86,73 ± 0,32 | 2,51 ± 0,68 | 40,0 | 11,3 | 525 827 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| size_100 | 91,90 ± 0,25 | 89,64 ± 0,15 | 90,77 ± 0,29 |
| size_10 | 77,01 ± 0,18 | 75,35 ± 0,18 | 79,72 ± 0,29 |
| size_25 | 86,25 ± 0,16 | 83,59 ± 0,16 | 85,75 ± 0,11 |
| size_50 | 89,89 ± 0,35 | 87,38 ± 0,39 | 88,99 ± 0,22 |

![Exactitude et temps selon la taille du train](figures/e07b_scaling.png)

![Courbes d'apprentissage selon la taille du train](figures/e07b_curves.png)

- Lecture : l'exactitude de validation monte de 77,1 % avec 10 % du train à 90,6 % avec tout le train, sans plafonner : le problème demande beaucoup d'exemples, ce qui explique aussi la valeur de la symétrie à tester en E08. L'écart entre entraînement et validation fond avec les données (8,4 points à 10 %, 1,2 à 100 %) : plus il y a de plateaux, moins le réseau peut les mémoriser. Mais à 100 %, ce réseau fait moins bien que elu seul de E04 (90,63 % contre 92,39 %), et son exactitude d'entraînement plafonne vers 92 % : avec 4 fois plus de données, la régularisation choisie sur un quart du train le freine. D'où E07c.
- Décision : pas de décision propre ; la courbe déclenche le garde-fou de D20.

### E07c · Vérification sur tout le train

- Variantes : elu (la référence de E04 : ni sur-échantillonnage ni L2) ; oversample ; l2 ; both (la référence après E07a) ; tout le train ; 3 graines
- Commande : `python3 -m tools.bench.run experiments/e07c_full_check.toml --workers 4 --backend cupy`
- Run : `runs/e07c_full_check/`
- Figures : `docs/figures/e07c_curves.png`, `docs/figures/e07c_confusion.png`, `docs/figures/e07c_bars.png`

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| both | 3 | 90,63 ± 0,20 | 89,14 ± 0,20 | 88,05 ± 0,25 | 88,46 ± 0,15 | 1,20 ± 0,14 | 40,0 | 18,8 | 525 827 |
| elu | 3 | 92,39 ± 0,25 | 90,90 ± 0,26 | 89,49 ± 0,39 | 89,55 ± 0,18 | 2,90 ± 0,26 | 31,3 | 17,3 | 525 827 |
| l2 | 3 | 90,39 ± 0,07 | 88,74 ± 0,05 | 87,41 ± 0,19 | 87,63 ± 0,03 | 0,47 ± 0,18 | 40,0 | 16,7 | 525 827 |
| oversample | 3 | 92,15 ± 0,56 | 90,77 ± 0,55 | 89,66 ± 0,33 | 89,82 ± 0,37 | 3,12 ± 0,92 | 25,7 | 21,4 | 525 827 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| both | 91,90 ± 0,25 | 89,64 ± 0,15 | 90,77 ± 0,29 |
| elu | 94,06 ± 0,26 | 91,18 ± 0,24 | 92,42 ± 0,29 |
| l2 | 91,80 ± 0,16 | 89,16 ± 0,09 | 90,74 ± 0,16 |
| oversample | 93,79 ± 0,61 | 91,12 ± 0,67 | 91,95 ± 0,39 |

![Courbes d'apprentissage sur tout le train](figures/e07c_curves.png)

![Scores de validation sur tout le train](figures/e07c_bars.png)

- Lecture : sur tout le train, elu seul reste devant. L2 coûte 2 points : l'écart entre entraînement et validation tombe à 0,5 point, le réseau sous-apprend, et le calendrier plateau baisse son taux tôt parce que la perte de validation progresse lentement. Le sur-échantillonnage reste dans l'écart type de elu seul, un peu plus bas et plus irrégulier (une graine s'arrête à l'époque 19). Les gains de E06 et E07a venaient du régime à un quart du train, où le réseau surapprend nettement et où tout frein aide. Sur GPU, elu seul retrouve aussi les chiffres de E04 calculés sur CPU, à 0,01 point près sur une graine.
- Décision : D24 (retour à elu seul ; E08 et E09 sur tout le train).

## E08 · Augmentation par symétrie

- Question : ajouter au train les plateaux transformés par une symétrie qui garde le libellé aide-t-il le réseau ?
- Référence : `configs/reference.conf` après E07c (elu seul), sur tout le train (D24)
- Variantes : none (la référence) ; mirror (chaque plateau du train ajouté avec les colonnes a et h échangées, droits de roque retirés, prise en passant suivie : le train double) ; 3 graines. color_swap (rangées inversées et couleurs échangées) n'est pas mesuré : avec le plateau vu du camp qui a le trait (D18), il donne exactement la même entrée que le plateau d'origine (test `test_color_swap_is_a_copy_for_the_canonical_view`).
- Vérification des libellés : `python3 -m tools.data.check_augment --out runs/e08_symmetry/check_augment.json` recalcule avec python-chess l'état de chaque plateau transformé : 723 019 plateaux par transformation, 0 libellé changé, pour mirror comme pour color_swap.
- Commande : `python3 -m tools.bench.run experiments/e08_symmetry.toml --workers 4 --backend cupy`
- Run : `runs/e08_symmetry/`
- Figures : `docs/figures/e08_curves.png`, `docs/figures/e08_confusion.png`, `docs/figures/e08_bars.png`
- Poste : NVIDIA RTX 3080 (D21), 4 runs à la fois.

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mirror | 3 | 95,13 ± 0,13 | 93,96 ± 0,14 | 92,32 ± 0,03 | 92,83 ± 0,25 | 1,62 ± 0,18 | 38,7 | 33,1 | 525 827 |
| none | 3 | 92,39 ± 0,25 | 90,90 ± 0,26 | 89,49 ± 0,39 | 89,55 ± 0,18 | 2,90 ± 0,26 | 31,3 | 15,7 | 525 827 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| mirror | 96,67 ± 0,14 | 94,45 ± 0,10 | 94,51 ± 0,22 |
| none | 94,06 ± 0,26 | 91,18 ± 0,24 | 92,42 ± 0,29 |

![Courbes d'apprentissage avec et sans miroir](figures/e08_curves.png)

![Matrice de confusion du meilleur run en validation](figures/e08_confusion.png)

![Scores de validation](figures/e08_bars.png)

- Lecture : le miroir gagne 2,74 points d'exactitude, environ dix fois l'écart type, et 3,06 points de F1 macro ; le gain touche les deux mats (F1 + 2,8 et + 3,3 points) et chaque tranche (+ 2,1 à + 3,3 points). Les règles de l'échec ne dépendent pas de la colonne : un échec vu dans un coin l'est aussi dans le coin opposé. Le miroir donne donc deux fois plus d'exemples de chaque motif, ce qui est exactement ce qui manque au réseau d'après E07b. Contrairement au sur-échantillonnage, ce ne sont pas des copies : chaque plateau ajouté est une position nouvelle. Le surapprentissage recule aussi (écart entre entraînement et validation de 1,6 point contre 2,9), et la perte de validation baisse encore à l'époque 40 : le réseau s'arrête au plafond d'époques avant d'avoir fini. Une époque prend deux fois plus de temps, puisque le train double.
- Décision : D25 (augmentation par miroir).
- Livraison intermédiaire : le run mirror de la graine 1 (meilleure exactitude de validation, 95,24 %) remplace le réseau de E01 dans `my_torch_network.nn`. Évalué avec numpy seul, il retrouve les 95,24 % calculés sur GPU, sur les 5 plateaux du sujet il donne la sortie de l'exemple `full`, et `make check-dump` le charge et prédit dans l'image Epitech. Le test n'est pas évalué : il est réservé au réseau final (8.01).

## E09 · Capacité du réseau

- Question : quelle largeur et quelle profondeur pour les couches cachées ?
- Référence : `configs/reference.conf` après E08 (512 elu -> dropout 0,2 -> 256 elu, miroir), sur tout le train (D24)
- Variantes : 1x128 et 1x512 (une couche cachée) ; reference (512 puis 256) ; 2x512 ; 2x1024 ; 4x512 ; chaque variante garde elu, le dropout de 0,2 après la première couche et l'entraînement de la référence ; 3 graines. 3x1024 et 4x1024 ne sont pas mesurés : avec le miroir, ils auraient ajouté environ 1 h 30 de calcul, et 2x1024 ne fait déjà pas mieux que la référence.
- Commande : `python3 -m tools.bench.run experiments/e09_capacity.toml --workers 4 --backend cupy`
- Run : `runs/e09_capacity/`
- Figures : `docs/figures/e09_scaling.png`, `docs/figures/e09_curves.png`, `docs/figures/e09_bars.png`
- Poste : NVIDIA RTX 3080 (D21), 4 runs à la fois.

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1x128 | 3 | 87,26 ± 0,10 | 85,22 ± 0,14 | 83,54 ± 0,30 | 84,25 ± 0,13 | -2,99 ± 0,11 | 40,0 | 23,3 | 98 819 |
| 1x512 | 3 | 89,36 ± 0,05 | 87,37 ± 0,06 | 85,35 ± 0,12 | 85,85 ± 0,12 | -1,09 ± 0,08 | 40,0 | 22,5 | 395 267 |
| 2x1024 | 3 | 94,97 ± 0,06 | 93,77 ± 0,06 | 92,12 ± 0,12 | 92,61 ± 0,04 | 2,52 ± 0,16 | 22,7 | 43,3 | 1 840 131 |
| 2x512 | 3 | 95,19 ± 0,06 | 94,06 ± 0,06 | 92,52 ± 0,08 | 92,96 ± 0,13 | 1,79 ± 0,11 | 35,3 | 27,4 | 657 923 |
| 4x512 | 3 | 95,32 ± 0,24 | 94,22 ± 0,27 | 92,73 ± 0,28 | 93,12 ± 0,27 | 1,56 ± 0,21 | 23,0 | 40,8 | 1 183 235 |
| reference | 3 | 95,13 ± 0,13 | 93,96 ± 0,14 | 92,32 ± 0,03 | 92,83 ± 0,25 | 1,62 ± 0,18 | 38,7 | 26,4 | 525 827 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| 1x128 | 90,61 ± 0,06 | 85,09 ± 0,08 | 86,95 ± 0,24 |
| 1x512 | 92,94 ± 0,08 | 87,33 ± 0,07 | 88,61 ± 0,14 |
| 2x1024 | 96,66 ± 0,02 | 94,24 ± 0,09 | 94,27 ± 0,06 |
| 2x512 | 96,77 ± 0,11 | 94,50 ± 0,20 | 94,56 ± 0,10 |
| 4x512 | 96,64 ± 0,20 | 94,69 ± 0,29 | 94,86 ± 0,28 |
| reference | 96,67 ± 0,14 | 94,45 ± 0,10 | 94,51 ± 0,22 |

![Exactitude et temps selon le nombre de paramètres](figures/e09_scaling.png)

![Courbes d'apprentissage des six tailles](figures/e09_curves.png)

![Scores de validation](figures/e09_bars.png)

- Lecture : la profondeur compte plus que la largeur. Avec une seule couche cachée, le réseau sous-apprend : 87,3 % avec 128 neurones, 89,4 % avec 512, une exactitude d'entraînement sous celle de validation (le dropout est actif à l'entraînement) et le plafond de 40 époques atteint. Reconnaître un échec demande de combiner deux informations, la position du roi et les cases attaquées par chaque pièce adverse, ce qu'une couche seule fait mal. Dès deux couches, le score saute à 95 % et ne bouge presque plus : de 0,53 à 1,84 million de paramètres, les écarts restent sous 0,4 point. 4x512 est devant de 0,19 point, moins que son écart type (0,24), avec deux fois plus de paramètres et 50 % de temps en plus par époque ; 2x1024 surapprend un peu plus (écart entre entraînement et validation de 2,5 points) et finit derrière. La référence reste le meilleur compromis : le plus petit réseau à deux couches, le plus rapide, et un fichier de 2,1 Mo.
- Décision : aucun changement. Le run de la graine 1 de la référence (95,24 % en validation) est identique au bit près au run mirror de la graine 1 de E08, déjà livré : `my_torch_network.nn` ne change pas. Bornes de l'espace de recherche de la Partie 6 : D26.

## E10 · MC dropout et incertitude

- Question : moyenner N passes avec le dropout actif (MC dropout) améliore-t-il la prédiction, à quel coût, et l'écart entre les passes signale-t-il les erreurs ?
- Méthode : aucun entraînement. Les 3 réseaux de la référence finale (E09, tout le train) prédisent la validation en mode classique (dropout coupé) puis avec la moyenne de 1, 10 et 30 passes, avec la graine de l'entraînement, comme l'analyzer avec `metadata.mc_samples`. Pour 30 passes, l'incertitude d'un plateau est l'écart type, entre les passes, de la probabilité de la classe choisie ; les 71 554 plateaux sont rangés par incertitude et coupés en 10 groupes de même taille.
- Commande : `python3 -m tools.bench.mc experiments/e10_mc.toml`
- Run : `runs/e10_mc/` (`mc.json` par graine)
- Figures : `docs/figures/e10_mc.png`, `docs/figures/e10_uncertainty.png`
- Poste : CPU, numpy (le moteur de la prédiction notée), tous les fils.

| Passes MC | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Secondes de prédiction (val) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (classique) | 3 | 95,13 ± 0,13 | 93,96 ± 0,14 | 92,32 ± 0,03 | 92,83 ± 0,25 | 1,0 |
| 1 | 3 | 93,65 ± 0,15 | 92,34 ± 0,18 | 90,88 ± 0,18 | 91,20 ± 0,29 | 1,4 |
| 10 | 3 | 95,04 ± 0,10 | 93,89 ± 0,12 | 92,29 ± 0,12 | 92,80 ± 0,22 | 13,2 |
| 30 | 3 | 95,14 ± 0,12 | 94,00 ± 0,14 | 92,38 ± 0,16 | 92,91 ± 0,20 | 36,8 |

| Groupe d'incertitude | Plateaux | Écart type du choix | Taux d'erreur (%) |
| --- | ---: | ---: | ---: |
| 1 | 7156 | 0,000 à 0,000 | 0,00 ± 0,00 |
| 2 | 7156 | 0,000 à 0,000 | 0,00 ± 0,01 |
| 3 | 7156 | 0,000 à 0,000 | 0,05 ± 0,02 |
| 4 | 7156 | 0,000 à 0,002 | 0,10 ± 0,03 |
| 5 | 7155 | 0,002 à 0,007 | 0,37 ± 0,08 |
| 6 | 7155 | 0,007 à 0,020 | 0,77 ± 0,12 |
| 7 | 7155 | 0,020 à 0,057 | 2,09 ± 0,28 |
| 8 | 7155 | 0,057 à 0,128 | 5,12 ± 0,38 |
| 9 | 7155 | 0,128 à 0,214 | 13,19 ± 1,08 |
| 10 | 7155 | 0,214 à 0,447 | 26,86 ± 0,52 |

![Exactitude et temps de prédiction selon le nombre de passes](figures/e10_mc.png)

![Taux d'erreur par groupe d'incertitude](figures/e10_uncertainty.png)

- Lecture : la moyenne de 30 passes retrouve l'exactitude de la prédiction classique (95,14 % contre 95,13 %), sans gain mesurable, et une passe seule perd 1,5 point : un seul masque de dropout bruite la prédiction, et la moyenne de nombreux masques revient vers le réseau complet, que le dropout inversé approche déjà. Le coût, lui, croît avec le nombre de passes : 36,8 s pour la validation avec 30 passes contre 1,0 s. En revanche, l'écart entre les passes est un très bon signal d'erreur : les 40 % de plateaux les plus sûrs ne contiennent presque aucune erreur, les 10 % les plus incertains en contiennent 27 %, et les deux groupes les plus incertains (20 % des plateaux) regroupent environ 82 % des erreurs. Le MC dropout sert donc à dire quand le réseau doute, pas à mieux prédire.
- Décision : aucun changement, prédiction classique (`metadata.mc_samples = 0`) dans le réseau livré. L'incertitude reste utilisable pour analyser les erreurs.

## E11 · Fonction de perte

- Question : l'entropie croisée est-elle la bonne perte, face à l'erreur quadratique et au lissage des libellés ?
- Configuration : `configs/f01_final.conf`, la configuration finale de D27 (celle de F01), sur tout le train
- Variantes : mse (erreur quadratique entre les sorties brutes et la cible one-hot, sans softmax) ; smoothing (entropie croisée avec un lissage de 0,1 : cible de 0,933 pour la bonne classe et de 0,033 pour les autres) ; 3 graines. La référence, l'entropie croisée sans lissage, n'est pas réentraînée : ce sont les 3 runs de F01 (mêmes configs résolues, mêmes graines), à 96,45 ± 0,10 % d'exactitude et 95,51 ± 0,12 % de F1 macro en validation.
- Commande : `python3 -m tools.bench.run experiments/e11_loss.toml --workers 4 --backend cupy`
- Run : `runs/e11_loss/`
- Figures : `docs/figures/e11_curves.png`, `docs/figures/e11_confusion.png`, `docs/figures/e11_bars.png`
- Poste : NVIDIA RTX 3080 (D21), 4 runs à la fois puis moins en fin d'expérience, 1 h 46 ; les temps par époque ne se comparent pas à ceux de F01 (3 runs à la fois).

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mse | 3 | 95,82 ± 0,24 | 94,83 ± 0,27 | 93,38 ± 0,30 | 93,90 ± 0,29 | 0,51 ± 0,52 | 35,7 | 89,2 | 1 063 203 |
| smoothing | 3 | 96,75 ± 0,13 | 95,87 ± 0,16 | 94,47 ± 0,13 | 94,92 ± 0,22 | 1,56 ± 0,17 | 41,7 | 77,0 | 1 063 203 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| mse | 96,69 ± 0,20 | 95,49 ± 0,25 | 95,42 ± 0,29 |
| smoothing | 97,67 ± 0,06 | 96,27 ± 0,20 | 96,49 ± 0,11 |

![Courbes d'apprentissage des deux pertes](figures/e11_curves.png)

![Matrice de confusion du meilleur run en validation](figures/e11_confusion.png)

![Scores de validation](figures/e11_bars.png)

- Lecture : le lissage gagne 0,30 point d'exactitude sur l'entropie croisée seule (96,75 ± 0,13 % contre 96,45 ± 0,10 %), environ trois écarts types, et 0,36 point de F1 macro. Le gain se voit sur chaque graine (+ 0,28, + 0,24 et + 0,37 point contre la même graine de F01), sur chaque tranche de nombre de pièces (+ 0,23, + 0,24 et + 0,46 point) et sur le F1 des deux mats (+ 0,36 et + 0,44 point). Son meilleur run (graine 3, 96,87 %) fait 2 238 erreurs en validation contre 2 491 pour le réseau livré de F01 : moins d'échecs et de mats confondus (1 718 contre 1 868) et moins de fausses alertes sur les plateaux sans échec (392 contre 447). Une cible de 0,933 empêche les sorties de grandir sans fin pour approcher une probabilité de 1, ce qui agit comme une régularisation : la perte de validation baisse plus longtemps, et l'arrêt anticipé coupe en moyenne à 41,7 époques au lieu de 29,7. L'écart entre entraînement et validation grandit un peu (1,56 point contre 0,98), sans coûter à la validation.
- L'erreur quadratique perd 0,63 point d'exactitude (95,82 ± 0,24 %) et 0,68 point de F1 macro, sur chaque graine et chaque tranche, avec un écart type plus de deux fois plus grand. Elle traite chaque sortie comme une régression indépendante vers 1 ou 0 : elle punit aussi une bonne réponse trop sûre (une sortie de 3 pour la bonne classe coûte autant qu'une sortie de - 1) et ne met pas les classes en concurrence comme le softmax. Son écart entre entraînement et validation est le plus petit (0,51 point) : elle apprend moins, elle ne surapprend pas moins. Comme elle s'applique ici aux sorties brutes, l'argument habituel des gradients écrasés par un softmax ne la concerne pas ; c'est la mesure qui la départage.
- Lire la perte sur la figure : la perte de validation est toujours la log loss des probabilités du softmax, quelle que soit la perte d'entraînement, donc l'arrêt anticipé et le calendrier suivent la même mesure pour les trois pertes. D'où une perte de validation de la MSE vers 0,6, au-dessus de sa perte d'entraînement (des sorties de 1 et 0 donnent au plus 0,58 de probabilité après softmax), et une perte de validation du lissage (0,15) sous sa perte d'entraînement, qui ne peut pas descendre sous l'entropie de la cible lissée (0,29). Seule la partie exactitude se compare d'une perte à l'autre.
- Décision : D29 (lissage des libellés de 0,1 dans la configuration finale, réseau final réentraîné dans F02). L'entropie croisée reste la perte, l'erreur quadratique n'est pas retenue.

## H01 · Recherche aléatoire

- Question : quelle configuration une recherche aléatoire trouve-t-elle dans l'espace borné par D26, à budget fixé ?
- Espace (`experiments/hpo_space.toml`) : 2 à 4 couches cachées elu ; première couche de 256 à 1024 neurones (tirage logarithmique, pas de 32) ; chaque couche suivante multipliée par un rétrécissement de 0,5 à 1, sans descendre sous 256 ; dropout de 0 à 0,3 après la première couche ; Adam avec un taux d'apprentissage de 0,0005 à 0,003 (logarithmique) ; lot de 128, 256 ou 512 ; weight decay de 0, 1e-6, 3e-6 ou 1e-5. Le reste vient de la référence (miroir, calendrier plateau, arrêt anticipé).
- Méthode : 32 essais tirés d'avance (graine 1), chacun entraîné une fois sur tout le train, 20 époques au plus, avec la même graine d'entraînement, et noté sur l'exactitude de validation.
- Commande : `python3 -m tools.hpo.random_search experiments/hpo_space.toml --workers 4 --backend cupy --top 10`
- Run : `runs/hpo_random/` (`trials.jsonl`, un run par essai)
- Figures : `docs/figures/h01_progress.png`, `docs/figures/h01_importance.png`
- Poste : NVIDIA RTX 3080 (D21), 4 essais à la fois, 1 h 40 (6,4 h de calcul cumulé).

Les 10 meilleurs essais :

| Essai | Exactitude val (%) | F1 macro val (%) | Couches | dropout | lr | batch_size | weight_decay | Époques | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| t11 | 96,21 | 95,26 | 832-768-736 | 0,263 | 0,00116 | 128 | 3e-06 | 20 | 1 847 747 |
| t30 | 95,97 | 95,06 | 448-448-448-416 | 0,188 | 0,00173 | 256 | 3e-06 | 20 | 934 851 |
| t31 | 95,89 | 94,82 | 448-448-416 | 0,0604 | 0,00294 | 128 | 3e-06 | 20 | 733 699 |
| t01 | 95,88 | 94,90 | 960-544-320 | 0,285 | 0,000874 | 256 | 1e-05 | 20 | 1 436 387 |
| t07 | 95,68 | 94,70 | 608-576-544 | 0,0119 | 0,00129 | 512 | 1e-05 | 20 | 1 133 859 |
| t05 | 95,53 | 94,44 | 992-960-960 | 0,217 | 0,00132 | 256 | 1e-05 | 20 | 2 641 571 |
| t13 | 95,52 | 94,44 | 608-544-480 | 0,289 | 0,000655 | 128 | 0 | 20 | 1 061 891 |
| t15 | 95,40 | 94,32 | 800-768-704 | 0,198 | 0,000776 | 512 | 3e-06 | 20 | 1 773 859 |
| t29 | 95,34 | 94,21 | 704-416-256-256 | 0,118 | 0,000758 | 128 | 0 | 20 | 1 007 971 |
| t14 | 95,15 | 94,05 | 896-640-448 | 0,177 | 0,000522 | 256 | 3e-06 | 20 | 1 551 619 |

| Paramètre | Corrélation de rang avec l'exactitude | Meilleur essai |
| --- | ---: | ---: |
| depth | +0,52 | 3 |
| width | +0,63 | 832 |
| taper | +0,34 | 0,931 |
| dropout | +0,23 | 0,263 |
| lr | -0,15 | 0,00116 |
| batch_size | -0,07 | 128 |
| weight_decay | +0,08 | 3e-06 |
| paramètres | +0,75 | 1 847 747 |
| couches |  | 832-768-736 |

![Exactitude de chaque essai et meilleure jusqu'ici](figures/h01_progress.png)

![Exactitude selon chaque paramètre](figures/h01_importance.png)

- Lecture : le meilleur essai, t11 (832-768-736, dropout 0,26, lot de 128), atteint 96,21 % en validation en 20 époques, contre 95,13 ± 0,13 % pour la référence en 40 (E09) ; les 5 meilleurs font 95,93 % en moyenne, la médiane des 32 essais 94,59 %. La profondeur ressort d'abord : 95,28 % en moyenne avec 3 couches (13 essais), 94,87 % avec 4 (8 essais), 93,31 % avec 2 (11 essais, jamais au-dessus de 94,64 %). Viennent ensuite la taille (corrélation de rang de +0,75 avec le nombre de paramètres) et des couches de largeurs proches (rétrécissement près de 1). Dans leurs bornes, le taux d'apprentissage, le lot et le weight decay n'ont pas d'effet net (corrélation sous 0,15 en valeur absolue) ; le lot de 128 coûte en revanche 3 fois plus que celui de 512 (1 204 s contre 376 s par essai en moyenne). Deux réserves : 30 essais sur 32 vont jusqu'à la 20e époque, dont 18 avec leur meilleure exactitude à la dernière, donc le budget coupe des réseaux qui progressent encore et favorise ceux qui apprennent vite, comme les plus gros (E09 : 2x1024 était devant à 20 époques et finissait derrière) ; et chaque essai n'a qu'une graine, alors que l'écart type entre graines de la référence est de 0,13 point.
- Décision : aucune à ce stade. Le meilleur essai des deux méthodes est confirmé sur 3 graines et 80 époques dans H03.

## H02 · Algorithme génétique

- Question : avec le même espace et le même budget que H01, un algorithme génétique trouve-t-il mieux que la recherche aléatoire ?
- Méthode : population de 8 configurations tirées au hasard (graine 2), puis 6 générations. À chaque génération, les 4 meilleures configurations restent sans être réentraînées (élitisme) et 4 enfants sont entraînés : deux parents choisis par tournoi de 3, croisement uniforme (probabilité 0,9, chaque paramètre pris à l'un ou l'autre parent), mutation de chaque paramètre avec une probabilité de 0,25 (décalage d'écart type 15 % de son intervalle, en échelle logarithmique pour la largeur et le taux d'apprentissage, autre valeur pour un paramètre à choix), et jamais un enfant identique à une configuration déjà entraînée. Soit 8 + 6 x 4 = 32 essais, avec le même budget par essai que H01.
- Commande : `python3 -m tools.hpo.genetic experiments/hpo_space.toml --workers 4 --backend cupy --top 10`
- Run : `runs/hpo_genetic/` (`trials.jsonl`, un run par essai)
- Figures : `docs/figures/h02_progress.png`, `docs/figures/h02_importance.png`
- Poste : NVIDIA RTX 3080 (D21), 4 essais à la fois, 2 h 30 (7,4 h de calcul cumulé).

Les 10 meilleurs essais :

| Essai | Génération | Exactitude val (%) | F1 macro val (%) | Couches | dropout | lr | batch_size | weight_decay | Époques | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| g5_02 | 5 | 96,14 | 95,17 | 480-480-480-480 | 0,182 | 0,00221 | 128 | 3e-06 | 20 | 1 063 203 |
| g0_08 | 0 | 96,12 | 95,18 | 480-448-416-416 | 0,184 | 0,00221 | 256 | 1e-06 | 20 | 946 115 |
| g1_04 | 1 | 96,12 | 95,16 | 480-480-480-448 | 0,182 | 0,00221 | 256 | 3e-06 | 20 | 1 047 715 |
| g6_04 | 6 | 96,01 | 95,03 | 480-480-480-480 | 0,182 | 0,00163 | 256 | 3e-06 | 20 | 1 063 203 |
| g3_04 | 3 | 95,97 | 94,98 | 480-480-480-480 | 0,182 | 0,00221 | 256 | 3e-06 | 20 | 1 063 203 |
| g1_01 | 1 | 95,94 | 94,99 | 448-416-352-320 | 0,0276 | 0,000971 | 128 | 1e-05 | 20 | 792 003 |
| g0_01 | 0 | 95,83 | 94,84 | 384-352-320-288 | 0,0276 | 0,00147 | 128 | 1e-05 | 20 | 637 091 |
| g5_03 | 5 | 95,76 | 94,75 | 416-352-288-256 | 0,0276 | 0,00147 | 128 | 3e-06 | 20 | 643 107 |
| g4_02 | 4 | 95,75 | 94,75 | 416-352-288-256 | 0,0276 | 0,00147 | 128 | 1e-05 | 20 | 643 107 |
| g4_03 | 4 | 95,75 | 94,74 | 480-480-480 | 0,182 | 0,00221 | 256 | 1e-06 | 20 | 832 323 |

![Exactitude de chaque essai, génération par génération](figures/h02_progress.png)

![Exactitude selon chaque paramètre](figures/h02_importance.png)

- Lecture : le meilleur essai, g5_02 (4 couches de 480, dropout 0,18, lot de 128), atteint 96,14 %, mais la population de départ contenait déjà g0_08 à 96,12 % : en 6 générations, l'évolution n'a ajouté que 0,02 point au meilleur score, moins que le bruit d'une graine (0,13 point). L'algorithme a surtout exploité g0_08 : 16 des 24 enfants reprennent son dropout (0,182 ou 0,184) et 13 son taux d'apprentissage (0,00221), et 23 des 32 essais ont 4 couches. Il fait donc moins de mauvais essais que le hasard (médiane de 95,51 % contre 94,59 %), mais l'exactitude moyenne d'une génération ne monte pas (de 95,2 à 95,8 % sans tendance) : chaque essai n'a qu'une graine, et l'élitisme garde aussi les essais chanceux. Il coûte enfin plus cher : 7,4 h de calcul contre 6,4 h (des réseaux à 4 couches presque partout), et 2 h 30 au lieu de 1 h 40, car chaque génération attend son enfant le plus lent. Dans une population aussi resserrée, les corrélations de rang de la figure ne sont pas comparables à celles de H01.
- Décision : aucune à ce stade. La comparaison des deux méthodes et le choix final sont dans H03.

## H03 · Comparaison des méthodes et configuration retenue

- Question : laquelle des deux méthodes trouve la meilleure configuration, et le meilleur essai de chacune tient-il sur 3 graines avec le budget complet ?
- Méthode : les deux recherches (H01, H02) sont comparées à budget égal, 32 essais chacune. Puis le meilleur essai de chaque méthode, t11 (aléatoire) et g5_02 (génétique), est réentraîné tel quel sur 3 graines, jusqu'à 80 époques avec l'arrêt anticipé de la référence ; la référence est réentraînée au même budget comme témoin. La graine 1 de t11 et de g5_02 reprend exactement l'essai, prolongé.
- Commandes : `python3 -m tools.hpo.plot experiments/hpo_space.toml runs/hpo_random runs/hpo_genetic --prefix h03` ; `python3 -m tools.bench.run experiments/h03_final.toml --workers 4 --backend cupy`
- Run : `runs/h03_final/` (9 runs)
- Figures : `docs/figures/h03_compare.png`, `docs/figures/h03_curves.png`, `docs/figures/h03_confusion.png`, `docs/figures/h03_bars.png`
- Poste : NVIDIA RTX 3080 (D21), 4 runs à la fois, 1 h 25.

| Méthode | Essais | Meilleure exactitude val (%) | Meilleur essai | Trouvé à | Moyenne des 5 meilleurs (%) | Médiane (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hpo_random | 32 | 96,21 | t11 | essai 11 | 95,93 | 94,59 |
| hpo_genetic | 32 | 96,14 | g5_02 | essai 26 | 96,07 | 95,51 |

![Meilleure exactitude selon le nombre d'essais, pour les deux méthodes](figures/h03_compare.png)

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| g5_02 | 3 | 96,45 ± 0,10 | 95,51 ± 0,12 | 94,11 ± 0,14 | 94,48 ± 0,11 | 0,98 ± 0,07 | 29,7 | 82,2 | 1 063 203 |
| reference | 3 | 95,14 ± 0,14 | 93,97 ± 0,16 | 92,29 ± 0,02 | 92,86 ± 0,28 | 1,66 ± 0,24 | 41,3 | 26,7 | 525 827 |
| t11 | 3 | 96,52 ± 0,20 | 95,58 ± 0,23 | 94,21 ± 0,34 | 94,54 ± 0,18 | 1,30 ± 0,25 | 29,3 | 87,2 | 1 847 747 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| g5_02 | 97,44 ± 0,09 | 96,03 ± 0,08 | 96,03 ± 0,15 |
| reference | 96,68 ± 0,17 | 94,47 ± 0,12 | 94,50 ± 0,20 |
| t11 | 97,61 ± 0,18 | 96,09 ± 0,25 | 96,00 ± 0,20 |

![Courbes d'apprentissage des 9 runs](figures/h03_curves.png)

![Matrice de confusion du meilleur run](figures/h03_confusion.png)

![Scores de validation](figures/h03_bars.png)

- Lecture : à budget égal, les deux méthodes trouvent le même niveau (96,21 et 96,14 %, un écart sous le bruit d'une graine). L'algorithme génétique concentre ses essais sur une bonne région (médiane de 95,51 % contre 94,59 %), mais son meilleur score vient pour l'essentiel de sa population de départ, tirée au hasard, et il coûte 2 h 30 au lieu de 1 h 40 : sur cet espace de 7 paramètres, la recherche aléatoire suffit. Avec le budget complet, les deux configurations trouvées gagnent 1,3 à 1,4 point sur la référence (96,52 ± 0,20 % pour t11, 96,45 ± 0,10 % pour g5_02, contre 95,14 ± 0,14 %), sur chaque classe et chaque tranche de nombre de pièces ; prolonger l'entraînement ajoute 0,2 à 0,3 point aux essais à 20 époques (graine 1 : 96,48 % contre 96,21 % pour t11, 96,33 % contre 96,14 % pour g5_02). La référence, elle, ne profite pas du plafond de 80 époques : l'arrêt anticipé la coupe entre 36 et 48 époques, au même score qu'en E09. Les deux configurations sont à égalité (0,07 point, sous l'écart type) ; g5_02 a 43 % de paramètres en moins (fichier de 4,3 Mo contre 7,4 Mo), l'écart type le plus faible et le plus petit écart entre entraînement et validation (0,98 point contre 1,30). Les erreurs restantes sont surtout des confusions entre échec et mat : dans le meilleur run (t11, graine 3), 1 777 des 2 335 erreurs de validation (76 %) confondent un échec et un mat de la même couleur, alors que 98,6 % des plateaux sans échec sont bien reconnus. Le réseau voit l'échec ; ce qui reste dur, c'est de savoir si le roi peut en sortir.
- Décision : `configs/final.conf` reprend g5_02, le plus petit réseau à score égal (D27). Porte de la Partie 7 : les deux conditions prévues sont réunies (les mats restent la principale source d'erreur, et passer de 1,06 à 1,85 million de paramètres n'apporte plus rien), mais la Partie 7 n'est pas lancée (D28).

## F01 · Réseau final

- Question : la configuration retenue tient-elle sur le test, et quel réseau livrer ?
- Configuration : `configs/final.conf` (D27), essai g5_02 de H02 (768 -> 480 elu -> dropout 0,18 -> 480 elu -> 480 elu -> 480 elu -> 3, Adam à 0,0022 avec une décroissance des poids de 3e-6, lots de 128, plateau, arrêt anticipé, miroir, jusqu'à 80 époques), sur tout le train
- Variantes : final ; 3 graines ; évaluée sur val et sur test (jalon)
- Commande : `python3 -m tools.bench.run experiments/f01_final.toml --workers 3 --backend cupy`
- Run : `runs/f01_final/`
- Figures : `docs/figures/f01_curves.png`, `docs/figures/f01_confusion.png`, `docs/figures/f01_bars.png`
- Poste : NVIDIA RTX 3080 (D21), 3 runs à la fois, 46 min.

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| final | 3 | 96,45 ± 0,10 | 95,51 ± 0,12 | 94,11 ± 0,14 | 94,48 ± 0,11 | 0,98 ± 0,07 | 29,7 | 84,6 | 1 063 203 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| final | 97,44 ± 0,09 | 96,03 ± 0,08 | 96,03 ± 0,15 |

| Variante | Exactitude test (%) | F1 macro test (%) | Exactitude test 10_pieces (%) | Exactitude test 20_pieces (%) | Exactitude test many_pieces (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| final | 96,40 ± 0,06 | 95,45 ± 0,07 | 97,48 ± 0,09 | 96,07 ± 0,12 | 95,74 ± 0,04 |

![Courbes d'apprentissage des 3 graines](figures/f01_curves.png)

![Matrice de confusion du run livré en validation](figures/f01_confusion.png)

![Scores de validation](figures/f01_bars.png)

- Lecture : les 3 runs refont exactement ceux de g5_02 dans H03 : mêmes configs résolues, mêmes historiques et mêmes métriques de validation, seules les durées changent. Le test confirme la validation : 96,40 ± 0,06 % contre 96,45 ± 0,10 %, soit 0,05 point d'écart (entre - 0,02 et + 0,13 point selon la graine), et chaque tranche de nombre de pièces est à 0,3 point au plus de sa validation. Les choix faits sur la validation depuis E01 ne sont donc pas sur-ajustés à elle. Depuis E01, le test gagne 10,8 points (85,58 % à 96,40 %) et le F1 macro 11,8 points (83,70 % à 95,45 %). Les erreurs gardent la forme vue en H03 : sur le test, le run livré fait 2 528 erreurs, dont 1 909 (75,5 %) confondent un échec et un mat de la même couleur ; aucune ne se trompe de couleur, et 98,5 % des plateaux sans échec sont bien reconnus. L'arrêt anticipé coupe les runs à 28 ou 33 époques, loin du plafond de 80.
- Livraison : le run de la graine 2 (meilleure exactitude de validation, 96,52 %, test 96,47 %) est copié en `my_torch_network.nn` (4,3 Mo), jusqu'à F02. Évalué avec numpy seul par `my_torch_analyzer --predict`, il retrouve les 96,52 % calculés sur GPU (69 063 plateaux de validation sur 71 554). Sur les 5 plateaux du sujet, il donne la sortie de l'exemple `full`, et `make check-dump` le charge et prédit dans l'image Epitech.
- Décision : aucune nouvelle décision ; c'est le réseau livré de D27, remplacé ensuite par celui de F02 (D29).

## F02 · Réseau final avec lissage des libellés

- Question : la configuration finale avec le lissage des libellés (D29) tient-elle sur le test, et quel réseau livrer ?
- Configuration : `configs/final.conf` (D29), celle de F01 (D27) avec un lissage des libellés de 0,1, sur tout le train
- Variantes : final ; 3 graines ; évaluée sur val et sur test (jalon)
- Commande : `python3 -m tools.bench.run experiments/f02_final.toml --workers 3 --backend cupy --resume`
- Run : `runs/f02_final/`
- Figures : `docs/figures/f02_curves.png`, `docs/figures/f02_confusion.png`, `docs/figures/f02_bars.png`
- Poste : NVIDIA RTX 3080 (D21), 3 runs à la fois, 61 min, avec un checkpoint écrit à chaque époque.

| Variante | Runs | Exactitude val (%) | F1 macro val (%) | F1 Checkmate White (%) | F1 Checkmate Black (%) | Écart train - val (points) | Époques | s / époque | Paramètres |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| final | 3 | 96,75 ± 0,13 | 95,87 ± 0,16 | 94,47 ± 0,13 | 94,92 ± 0,22 | 1,56 ± 0,17 | 41,7 | 76,5 | 1 063 203 |

| Variante | Exactitude val 10_pieces (%) | Exactitude val 20_pieces (%) | Exactitude val many_pieces (%) |
| --- | ---: | ---: | ---: |
| final | 97,67 ± 0,06 | 96,27 ± 0,20 | 96,49 ± 0,11 |

| Variante | Exactitude test (%) | F1 macro test (%) | Exactitude test 10_pieces (%) | Exactitude test 20_pieces (%) | Exactitude test many_pieces (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| final | 96,70 ± 0,16 | 95,83 ± 0,18 | 97,68 ± 0,14 | 96,41 ± 0,22 | 96,10 ± 0,12 |

![Courbes d'apprentissage des 3 graines](figures/f02_curves.png)

![Matrice de confusion du run livré en validation](figures/f02_confusion.png)

![Scores de validation](figures/f02_bars.png)

- Lecture : les 3 runs refont exactement ceux du lissage dans E11 : mêmes configs résolues, mêmes historiques et mêmes métriques de validation, seules les durées changent. Le test confirme la validation : 96,70 ± 0,16 % contre 96,75 ± 0,13 %, et chaque tranche de nombre de pièces reste à 0,4 point au plus de sa validation. Face à F01, le test gagne 0,30 point d'exactitude (96,70 % contre 96,40 %) et 0,38 point de F1 macro (95,83 % contre 95,45 %), le même gain qu'en validation : le choix du lissage, fait sur la validation, n'y est pas sur-ajusté. Depuis E01, le test gagne 11,1 points (85,58 % à 96,70 %). Le run livré fait 2 253 erreurs sur le test contre 2 528 pour celui de F01 ; 1 735 (77,0 %) confondent un échec et un mat de la même couleur, aucune ne se trompe de couleur, et 98,7 % des plateaux sans échec sont bien reconnus. L'arrêt anticipé coupe les runs à 34, 42 et 49 époques (meilleures époques 29, 37 et 44), loin du plafond de 80. Le checkpoint écrit à chaque époque (environ 25 Mo) n'a pas ralenti l'entraînement : 76,5 s par époque, contre 84,6 s pour F01, aussi avec 3 runs à la fois.
- Livraison : le run de la graine 3 (meilleure exactitude de validation, 96,87 %, test 96,85 %) est copié en `my_torch_network.nn` (4,3 Mo). Évalué avec numpy seul, il retrouve exactement les 96,87 % de validation et les 96,85 % de test calculés sur GPU. Sur les 5 plateaux du sujet, il donne la sortie de l'exemple `full`, comme le réseau de F01, et `make check-dump` le charge et prédit dans l'image Epitech.
- Décision : aucune nouvelle décision ; c'est le réseau livré de D29, qui remplace celui de F01.
