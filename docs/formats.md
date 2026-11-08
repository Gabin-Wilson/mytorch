# Formats

Trois formats de fichiers : la config d'un réseau (`.conf`), le réseau lui-même (`.nn`) et le fichier de positions lu par l'analyzer (CHESSFILE). Les expériences (`experiments/*.toml`) sont décrites dans `docs/architecture.md`.

## Config `.conf`

Un fichier TOML, lu par `tomllib` (bibliothèque standard), qui accepte les commentaires. Il a trois sections : `[network]` et `[training]` sont obligatoires, `[metadata]` est facultative. Toute autre section est refusée. Exemples : `configs/baseline.conf` (point de départ du générateur), `configs/e01_reference.conf` (référence de E01, figée), `configs/reference.conf` (référence des expériences E02 à E10), `configs/f01_final.conf` (configuration finale de D27, figée, base de F01 et E11), `configs/final.conf` (réseau livré : D27 avec le lissage des libellés de D29).

### `[network]`

- `input` : taille de l'entrée, un entier (ou une liste d'entiers pour une forme). 768 pour `canonical768`, 769 pour `onehot769`.
- `layers` : liste ordonnée des couches. Chaque couche est une table avec `type` et ses options :
  - `dense` : `units` (obligatoire), `init` (initialisation des poids), `bias_init` (par défaut `zeros`) ;
  - `dropout` : `rate`, part des neurones éteints à l'entraînement (dropout inversé, rien à la prédiction) ;
  - activations : `relu`, `leaky_relu` (`alpha`, 0,01 par défaut), `elu` (`alpha`, 1 par défaut), `tanh`, `sigmoid`, `identity`.
- Raccourci : `{ type = "dense", units = 480, activation = "elu" }` équivaut à une couche `dense` suivie d'une couche `elu`.
- Initialisation par défaut d'une couche `dense`, selon l'activation qui la suit : `he_normal` pour relu, leaky_relu et elu, `xavier_uniform` pour tanh, sigmoid, identity et la couche de sortie.
- Initialiseurs disponibles : `zeros`, `normal` (`std`, 0,01 par défaut), `uniform` (`limit`, 0,05 par défaut), `xavier_uniform`, `xavier_normal`, `he_uniform`, `he_normal`, `lecun_uniform`, `lecun_normal`. Un initialiseur s'écrit par son nom ou comme une table (`{ type = "normal", std = 0.1 }`).
- La dernière couche n'a pas d'activation : la perte `softmax_cross_entropy` applique elle-même le softmax.

### `[training]`

- `epochs` : nombre maximal d'époques (l'arrêt anticipé peut finir avant).
- `batch_size` : taille des mini-lots, mélangés à chaque époque.
- `seed` : graine de l'entraînement (mélange des lots, masques de dropout, découpage de validation de `--train`).
- `val_ratio` (0,1 par défaut) : part de CHESSFILE gardée pour la validation dans `--train`, tirée par libellé.
- `loss` (`softmax_cross_entropy` par défaut) :
  - `softmax_cross_entropy` : `class_weights` vaut `"none"`, `"balanced"` (poids inverses de la fréquence, calculés sur le train) ou une liste d'un poids par classe ; `label_smoothing` de 0 à 1 exclu ;
  - `mse` : erreur quadratique entre les sorties brutes et la cible one-hot, sans softmax et sans option (`class_weights = "none"` est accepté, comme absent).
  - Quelle que soit la perte, la perte de validation suivie par l'arrêt anticipé et le calendrier est la log loss des probabilités du softmax.
- `optimizer` (obligatoire), avec `lr` et `weight_decay` (L2 sur les poids, biais exclus, 0 par défaut) :
  - `sgd` : `momentum` (0 par défaut), `nesterov` (faux par défaut) ;
  - `adam` : `beta1` (0,9), `beta2` (0,999), `eps` (1e-8) ;
  - `adamw` : mêmes options qu'`adam`, avec une décroissance des poids découplée.
- `schedule` (`constant` par défaut) :
  - `constant` : taux fixe ;
  - `step` : taux multiplié par `factor` (0,5) toutes les `every` (10) époques ;
  - `cosine` : descente en cosinus jusqu'à `min_lr` (0) sur `epochs` ;
  - `plateau` : taux multiplié par `factor` (0,5) après `patience` (2) époques sans progrès de la perte de validation (d'entraînement s'il n'y a pas de validation), sans descendre sous `min_lr` (0).
- `early_stopping` (désactivé par défaut, ou si la table est vide) : `monitor` (`val_loss` par défaut, ou `val_accuracy`, `val_macro_f1`, `train_loss`, `train_accuracy`), `patience`, `min_delta` (0 par défaut), `restore_best` (vrai par défaut : les poids de la meilleure époque sont remis à la fin). Sans validation, c'est la perte d'entraînement qui est surveillée.

### `[metadata]`

Le module la transporte telle quelle dans le `.nn` sans la lire. L'analyzer y trouve :

- `encoder` : `onehot769` (12 plans de pièces sur 64 cases, plus le trait) ou `canonical768` (12 plans, plateau vu du camp qui a le trait) ;
- `labels` : `full5` (les 5 libellés complets) ou `canonical3` (`Nothing`, `Check`, `Checkmate`, la couleur étant celle du camp qui n'a pas le trait) ;
- `augment` : liste d'augmentations du train, parmi `mirror` (colonnes a et h échangées) et `color_swap` (rangées inversées et couleurs échangées) ; chacune double le train ;
- `resample` : `none` ou `oversample` (les classes rares sont recopiées au hasard jusqu'à la taille de la plus grande) ;
- `mc_samples` : 0 pour une prédiction classique, sinon le nombre de passes MC dropout moyennées.

L'encodeur doit correspondre à `network.input`, et le schéma de sortie au nombre d'unités de la dernière couche : l'analyzer refuse un réseau incohérent (code 84).

### Générateur

`./my_torch_generator config.conf N` lit et vérifie la config, puis écrit `config_1.nn` à `config_N.nn` dans le dossier courant. Le réseau i est initialisé avec la graine `training.seed + i`, enregistrée dans son fichier. Les réseaux générés ne sont pas entraînés : `--train` les entraîne avec la config qu'ils contiennent.

## Réseau `.nn`

Un fichier binaire en trois parties, lisible au début avec `head -2` :

1. la ligne `MYTORCH-NN 1` (nom du format et version) ;
2. un en-tête JSON sur une seule ligne ;
3. les poids, en float32 petit-boutiste (`<f4`), à la suite, sans séparateur.

L'en-tête contient sept clés, toutes obligatoires :

- `format` : la version, 1 ;
- `network` : `input` et la liste des couches, développée : chaque activation y est une couche à part, et chaque couche `dense` porte son `init` et son `bias_init` ;
- `training` : la config d'entraînement complète, valeurs par défaut comprises ;
- `metadata` : la section `[metadata]` de la config ;
- `seed` : la graine qui a initialisé le réseau (ou `null`) ;
- `tensors` : un élément par tenseur de poids, avec `name` (`<rang de la couche>.<type>.<W ou b>`, par exemple `0.dense.W`), `shape` et `offset` (position en octets dans la partie binaire) ;
- `trained` : `epochs` (époques faites, 0 pour un réseau vierge) et `best_val_accuracy` (ou `null`).

Au chargement, le réseau est reconstruit à partir de `network`, puis chaque tenseur est vérifié (nom, forme, position, taille totale des poids) avant d'être lu. Un fichier tronqué, un en-tête invalide ou une autre version sont refusés avec un message clair. L'écriture passe par un fichier temporaire renommé à la fin, donc un fichier interrompu en cours d'écriture ne remplace jamais le précédent. Le format est le même que le réseau ait été entraîné sur CPU ou sur GPU.

## Checkpoint d'entraînement

`tools.bench.run` sauve l'état de chaque run après chaque époque dans `runs/<id>/<variante>_s<graine>/checkpoint.npz` (non versionné, supprimé quand le run est écrit). C'est une archive numpy (`np.savez`, lue sans pickle) :

- `meta` : un texte JSON avec `format` (1), `config` et `network` (la config d'entraînement et le réseau, comparés à la reprise : un checkpoint d'un autre entraînement est refusé), `logs` (les époques faites), `rng` (état du générateur qui mélange les lots), `layers` (état du générateur de chaque couche, celui des masques de dropout), `optimizer_steps` et `stopper` (meilleure valeur, meilleure époque, attente et arrêt de l'arrêt anticipé) ;
- `weights/<tenseur>` : les poids courants ; `best/<tenseur>` : les meilleurs poids gardés par l'arrêt anticipé ; `optimizer/<tenseur>/<case>` : l'état de l'optimiseur (moments d'Adam).

Le fichier est écrit à côté puis renommé, donc une coupure ne laisse jamais un checkpoint à moitié écrit. Repris, l'entraînement finit au bit près comme s'il n'avait pas été coupé.

## Fichier de positions (CHESSFILE)

Une position par ligne, en notation FEN, suivie en entraînement de son libellé :

```
rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3 Checkmate Black
```

- La couleur du libellé est celle du camp qui donne l'échec ou le mat, c'est-à-dire celui qui n'a pas le trait. Ici, les blancs ont le trait et sont mats par la dame noire : `Checkmate Black`. C'est la convention du dataset fourni (R00).

- Le placement et le trait sont obligatoires. Le roque, la prise en passant et les deux compteurs sont facultatifs, mais vérifiés s'ils sont présents ; un champ absent vaut `-`, `-`, `0` et `1`.
- Le libellé commence au premier mot `Nothing`, `Check`, `Checkmate` ou `Stalemate`, suivi de la couleur pour les deux autres.
- Les lignes vides sont ignorées. Une ligne invalide arrête le programme avec son numéro sur la sortie d'erreur et le code 84.
- En `--predict`, un libellé éventuel est ignoré, et l'analyzer écrit un libellé par position, dans l'ordre du fichier.
