# Résultats

Chaque changement qui touche aux données, à l'encodage ou à l'entraînement est mesuré ici. Ces chiffres justifient les décisions de `decisions.md`. Une expérience qui n'apporte rien est consignée aussi.

## Protocole

- **Données** : un seul découpage figé (80 % entraînement, 10 % validation, 10 % test) après dédoublonnage, stratifié par libellé et par nombre de pièces. Son empreinte figure dans chaque run.
- **Décider sur la validation, constater sur le test** : le jeu de test n'est évalué qu'aux jalons (premier réseau livré, réseau final).
- **Une variable à la fois**, comparée à la référence courante (`configs/reference.conf`), sur **3 graines**. Résultats en moyenne ± écart type.
- **Métrique principale** : exactitude sur les 5 libellés complets. Secondaires : F1 macro, F1 par classe, temps par époque, nombre de paramètres, écart entre entraînement et validation.
- **Preuve visuelle** : chaque entrée renvoie à au moins une figure de `docs/figures/`.
- **Traçabilité** : chaque chiffre provient d'un run versionné dans `runs/`, et les tableaux sont générés par `tools/bench/report.py`.

## Index

| Id | Sujet | Décision |
| --- | --- | --- |
| R00 | Dataset fourni | D03, D08 |
| B01 | Entraînements en parallèle | aucun changement (bonus calcul parallèle mesuré) |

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
