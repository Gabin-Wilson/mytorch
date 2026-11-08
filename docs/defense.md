# Soutenance

Support de la soutenance : d'où vient chaque réglage du réseau livré, quelles méthodes d'analyse et d'optimisation ont été utilisées, et une démonstration qui tourne en quelques minutes sur un poste sans GPU. Les chiffres sont des exactitudes de validation sur les 5 libellés complets, moyennées sur 3 graines, tirées de `docs/results.md`.

## Chaque réglage du réseau final et sa preuve

Réseau livré : `configs/final.conf` (D27, plus le lissage des libellés de D29), entraîné dans F02.

### Données

- Découpage 80 / 10 / 10 après dédoublonnage, stratifié par libellé et par nombre de pièces, figé une fois pour toutes : R00 (7 460 doublons qui auraient fui entre train et test), protocole de `docs/results.md`.
- Décider sur la validation, constater sur le test : le test n'est évalué qu'à E01, F01 et F02. En E01, test et validation sont à 0,3 point l'un de l'autre ; en F02, à 0,05 point (96,70 % contre 96,75 %).
- `val_ratio = 0.1` : ne sert qu'à `--train`, qui garde 10 % de CHESSFILE pour l'arrêt anticipé, la même part que la validation du découpage figé.

### Entrée et sortie

- `encoder = "canonical768"`, `labels = "canonical3"`, `input = 768`, 3 unités en sortie : E02 et D18. Voir le plateau du camp qui a le trait et prédire 3 états gagne 5,5 points (91,36 % contre 85,90 %). Un échec des blancs et un échec des noirs deviennent le même motif. La couleur décodée est exacte par les règles : seul le camp qui a le trait peut être en échec.

### Architecture

- 4 couches cachées de 480 : E09 a montré que la profondeur compte plus que la largeur (une seule couche perd environ 6 points) et qu'au-delà de 1,2 million de paramètres rien ne bouge, d'où les bornes de D26 (2 à 4 couches, 256 à 1024 neurones). L'algorithme génétique (H02) a trouvé 4 x 480 ; H03 le met à égalité avec le meilleur essai de la recherche aléatoire (96,45 ± 0,10 % contre 96,52 ± 0,20 %), avec 43 % de paramètres en moins : à score égal, le plus petit réseau (D27).
- elu : E04 et D19. elu gagne 1 point sur relu (92,39 % contre 91,36 %) parce qu'il surapprend moins vite : sa perte de validation baisse encore vers l'époque 25 quand celle de relu remonte dès l'époque 8.
- Initialisation He normale (défaut du module pour elu) : E03. He, LeCun et Xavier finissent à 0,03 point les unes des autres ; la normale naïve perd 0,37 point.
- Dropout de 0,18 après la première couche cachée : le dropout réduit l'écart entre entraînement et validation (E07a) ; son taux a été cherché entre 0 et 0,3 (D26) et vient de l'essai g5_02 (H02).

### Entraînement

- `softmax_cross_entropy` : E11. L'entropie croisée bat l'erreur quadratique de 0,63 point (96,45 % contre 95,82 %), sur chaque graine. La MSE traite chaque sortie comme une régression vers 1 ou 0 : elle punit aussi une bonne réponse trop sûre et ne met pas les classes en concurrence comme le softmax.
- Lissage des libellés de 0,1 : E11 et D29. Viser 0,933 au lieu de 1 pour la bonne classe gagne 0,30 point (96,75 % contre 96,45 %), sur chaque graine et chaque tranche, au prix d'environ 40 % d'époques en plus : les sorties ne grandissent plus sans fin pour approcher une probabilité de 1, ce qui régularise.
- Sans poids de classe : E06. Les poids de classe rendent l'entraînement instable (0,8 point de moins, écart type 15 fois plus grand).
- `resample = "none"` : le sur-échantillonnage des mats gagnait 0,5 point sur un quart du train (E06, D22), mais ce gain disparaît sur tout le train (E07c), d'où D24.
- Adam : E05b. Adam devance momentum et Nesterov de 4,7 points et sgd seul de près de 15, en deux fois moins d'époques. E05e montre que les lots de 1 sortent sgd de son palier, mais coûtent 25 fois plus de temps par époque.
- Taux de 0,0022 : E05c place le bon taux entre 0,001 et 0,003 (0,0003 est trop lent) ; la recherche l'a tiré dans 0,0005 à 0,003 (D26), et H01 montre que, dans ces bornes, il n'a pas d'effet net.
- Décroissance des poids de 3e-6 : à 1e-4, elle aidait sur un quart du train (E07a, D23) mais coûte 2 points sur tout le train (E07c, D24). D'où la borne de 0 à 1e-5 (D26) ; la valeur vient de l'essai retenu.
- Lots de 128 : de 32 à 1024, les exactitudes tiennent dans une bande de 0,8 point (E05a) ; la recherche les a tirés entre 128 et 512 (D26). Un lot plus petit coûte du temps par époque, pas de l'exactitude.
- Calendrier plateau (taux divisé par 2 après 2 époques sans progrès) : E05d. Il finit premier avec le plus petit écart type, parce qu'il baisse le taux au moment où la validation cesse de progresser.
- Arrêt anticipé sur la perte de validation (patience 5, meilleurs poids restaurés) : E01 montre un surapprentissage dès l'époque 8 ou 9 sans lui, E07a le montre sur figure (écart d'environ 14 points sans régularisation).
- Jusqu'à 80 époques : avec le miroir, la référence atteignait le plafond de 40 époques (E08, E09) ; à 80, l'arrêt anticipé coupait la configuration de D27 entre les époques 28 et 33 (H03), et coupe le réseau livré, avec le lissage, entre 34 et 49 (F02).
- `augment = ["mirror"]` : E08 et D25. Échanger les colonnes a et h garde l'état d'échec, vérifié par python-chess sur les 723 019 lignes (`tools.data.check_augment`). Le réseau manque de données (E07b : de 77,1 % avec 10 % du train à 90,6 % avec tout le train, sans plafond), et le miroir en double le nombre : + 2,7 points (95,13 % contre 92,39 %).
- `mc_samples = 0` : E10. Moyenner 30 passes MC dropout ne change pas l'exactitude (95,14 % contre 95,13 %) et coûte 37 fois plus de temps. L'écart entre les passes reste un bon signal d'erreur : les 10 % de plateaux les plus incertains contiennent 27 % des erreurs.

### Réglages gardés sans mesure

- Arrêt anticipé : patience de 5 époques et seuil de 0,0001. Seul le principe est mesuré (E01, E07a). La patience est plus longue que celle du calendrier (2) : avant l'arrêt, le calendrier peut diviser le taux par 2 jusqu'à deux fois, et les meilleurs poids sont remis à la fin, donc une patience un peu trop longue ne coûte que du temps. Le seuil ignore seulement les progrès négligeables.
- Calendrier plateau : facteur 0,5 et patience 2, les valeurs par défaut du module. E05d compare les types de calendrier, pas ces deux valeurs.
- Adam : betas de 0,9 et 0,999, epsilon de 1e-8, les valeurs de l'article d'Adam (Kingma et Ba). Seul le taux d'apprentissage, le réglage qui compte le plus, est mesuré (E05c, H01).
- Dropout seulement après la première couche cachée : c'est le gabarit de la référence, repris par la recherche d'hyperparamètres (D26), qui n'a cherché que son taux. Cette couche reçoit les 768 entrées et porte le plus de poids (369 120 sur 1 063 203).

### Ce qui n'a pas été fait, et pourquoi

- Pas de convolutions (D11, D28) : les erreurs restantes confondent surtout échec et mat de la même couleur, mais la configuration retenue gagne déjà 1,3 point, et une convolution en numpy demande une couche, un encodeur et des entraînements bien plus lents, pour un gain incertain.
- Pas de pat : le dataset fourni n'en contient aucun (R00), il faudrait générer les données (Partie 9, dans `bonus/`).

## Méthodes d'analyse et d'optimisation montrées

- Une variable à la fois contre une référence, 3 graines, moyenne et écart type : un écart plus petit que l'écart type n'est pas une victoire (E05c).
- Courbes d'apprentissage superposées, perte et exactitude en entraînement et en validation (`*_curves.png`).
- Matrice de confusion, précision, rappel et F1 par classe, F1 macro (`*_confusion.png`, `*_bars.png`).
- Scores par tranche de nombre de pièces (tous les tableaux de `docs/results.md`).
- Courbes de passage à l'échelle : score selon la taille du train (E07b) et selon le nombre de paramètres (E09).
- Garde-fou de budget : les choix faits sur un quart du train ont été revérifiés sur tout le train, et deux ont été annulés (D20, E07c, D24).
- Incertitude par MC dropout et lien avec les erreurs (E10).
- Recherche aléatoire et algorithme génétique (tournoi, croisement uniforme, mutation, élitisme) au même budget, avec courbe du meilleur score selon le nombre d'essais et importance de chaque paramètre (H01 à H03).
- Calcul parallèle (B01, 4,4 fois plus vite avec 6 workers, mêmes résultats) et GPU optionnel (B02, 3,4 fois plus vite par époque, mêmes scores).
- Checkpoints : chaque run sauve son état complet à chaque époque ; après une coupure, `--resume` reprend au bit près, donc une panne coûte au plus une époque.

## Démonstration

Sur un poste sans GPU, en quelques minutes. Depuis la racine du dépôt :

```bash
make venv && make data && make re
DEMO=$(mktemp -d)
shuf -n 5000 --random-source=<(yes) data/splits/train.txt > "$DEMO/train.txt"
head -n 10 data/splits/val.txt > "$DEMO/val.txt"
cut -d' ' -f1-6 "$DEMO/val.txt" > "$DEMO/boards.txt"
```

1. Le dataset : `datasets/dataset.tar.xz` est versionné, `make data` l'extrait dans `data/raw/` (9 fichiers, sha256 vérifiés) et écrit le découpage figé dans `data/splits/` ; `data/splits/manifest.json` donne son empreinte, la même que dans chaque `metrics.json`. L'analyse du dataset est dans R00 (`docs/figures/dataset_*.png`).
2. Générer un réseau vierge et lire son en-tête :
   ```bash
   (cd "$DEMO" && "$OLDPWD/my_torch_generator" "$OLDPWD/configs/baseline.conf" 1)
   head -n 2 "$DEMO/baseline_1.nn"
   ```
3. L'entraîner sur 5 000 positions (moins d'une minute, une ligne par époque, arrêt anticipé) :
   ```bash
   ./my_torch_analyzer --train --save "$DEMO/trained.nn" "$DEMO/baseline_1.nn" "$DEMO/train.txt"
   ```
4. Prédire avec ce petit réseau, puis avec le réseau livré, et comparer aux libellés attendus :
   ```bash
   ./my_torch_analyzer --predict "$DEMO/trained.nn" "$DEMO/boards.txt"
   ./my_torch_analyzer --predict my_torch_network.nn "$DEMO/boards.txt" | paste - <(cut -d' ' -f7- "$DEMO/val.txt")
   ```
5. Les erreurs en 84 : `./my_torch_analyzer --predict my_torch_network.nn README.md; echo $?`.
6. Les courbes, refaites à partir des runs versionnés, sans réentraîner :
   ```bash
   .venv/bin/python -m tools.bench.plot runs/h03_final --out "$DEMO"
   .venv/bin/python -m tools.bench.report runs/h03_final
   ```
7. Le rendu dans l'image de correction : `make check-dump`.

## Questions probables

- Pourquoi numpy et pas une bibliothèque de réseaux ? Le sujet les interdit ; numpy ne fournit que le calcul matriciel. Couches, gradients, optimiseurs et boucle d'entraînement sont écrits à la main et vérifiés par gradient numérique.
- CuPy, est-ce permis ? C'est une bibliothèque de tableaux avec l'interface de numpy, sans couche, sans dérivation automatique ni optimiseur. Elle ne sert qu'à entraîner plus vite ; le réseau livré prédit avec numpy seul (D21).
- Comment savoir que le réseau ne surapprend pas ? Arrêt anticipé sur la validation, dropout, et un écart entre entraînement et validation d'environ 1,5 point pour le réseau livré (F02) ; le test, jamais utilisé pour décider, n'est évalué qu'aux jalons, et il retrouve la validation à 0,05 point près (F02).
- Pourquoi la recherche aléatoire et l'algorithme génétique trouvent-ils le même score ? Sur 7 paramètres, dont la plupart sans effet net dans leurs bornes, le hasard suffit ; l'algorithme génétique fait moins de mauvais essais (médiane plus haute) mais coûte plus de temps (H03).
- Quelles erreurs restent ? Surtout des mats pris pour des échecs et l'inverse, de la même couleur : le réseau voit l'échec, mais savoir si le roi peut en sortir demande de raisonner sur les coups (H03 ; 77 % des erreurs de test du réseau livré, F02).
