# Architecture

Le dépôt a quatre couches de code, chacune avec ses dépendances permises. Les formats de fichiers sont dans `docs/formats.md`, les choix et leurs preuves dans `docs/decisions.md` et `docs/results.md`.

## Les quatre couches

- `my_torch/` : le module de réseau de neurones. Générique, il ne sait rien des échecs. Bibliothèque standard et numpy uniquement (CuPy en option pour entraîner, voir plus bas).
- `analyzer/` : tout ce qui touche aux échecs (lecture FEN, encodage, libellés, entraînement et prédiction). Bibliothèque standard, numpy et `my_torch`.
- `tools/` : les scripts de développement (données, expériences, recherche d'hyperparamètres, figures). Ils peuvent aussi utiliser matplotlib et python-chess, qui ne servent jamais à prédire.
- `entrypoints/` : les deux programmes, que `make` copie à la racine sous les noms `my_torch_analyzer` et `my_torch_generator`.

`my_torch` n'importe jamais `analyzer` ni `tools`, et `analyzer` n'importe jamais `tools`. `tests/test_layering.py` lit les imports de chaque fichier et échoue si une règle est violée. Les tests suivent la même arborescence dans `tests/`.

## Le module `my_torch`

- `registry.py` : registre de composants par nom et découverte des fichiers d'un dossier (voir plus bas).
- `layers/` : interface `Layer` (`build`, `forward`, `backward`, paramètres et gradients) ; couche dense, activations (relu, leaky_relu, elu, tanh, sigmoid, identity) et dropout inversé, avec son mode MC dropout.
- `initializers.py` : zéros, normale, uniforme, et la famille à variance réglée (Xavier, He, LeCun, en normale ou uniforme).
- `losses.py` : entropie croisée avec softmax (poids de classe, lissage des libellés) et erreur quadratique.
- `optimizers/` : SGD (momentum, Nesterov), Adam et AdamW, avec décroissance des poids sur les poids et pas sur les biais.
- `schedules.py` : calendriers du taux d'apprentissage (constant, step, cosine, plateau).
- `network.py` : `Network` (passe avant, rétropropagation, prédiction par lots, MC dropout) et `build_network`, qui construit les couches à partir d'une spec et d'une graine.
- `trainer.py` : `TrainConfig` et `fit`, la boucle d'entraînement par mini-lots mélangés, avec validation à chaque époque, calendrier et arrêt anticipé qui restaure les meilleurs poids. Avec un checkpoint, `fit` sauve son état après chaque époque et reprend un fichier existant là où il s'était arrêté.
- `checkpoint.py` : lecture et écriture du fichier de checkpoint (`docs/formats.md`).
- `metrics.py` : exactitude, matrice de confusion, précision, rappel et F1 par classe, F1 macro et pondéré.
- `serialization.py` : `save` et `load` du format `.nn`.
- `config.py` : lecture et vérification d'une config `.conf`, fusion de configs (utilisée par les expériences).
- `generator.py` : le générateur de réseaux vierges.
- `backend.py` : choix de la bibliothèque de calcul (numpy, ou CuPy sur GPU).
- `defaults.py` : toutes les valeurs par défaut du module, en un seul endroit.

Chaque couche calcule elle-même son gradient : il n'y a pas de dérivation automatique. Chaque couche et chaque perte est vérifiée par un contrôle de gradient numérique (différences finies en float64). L'entraînement et la prédiction calculent en float32.

## Découverte par registre

Couches, initialiseurs, pertes, optimiseurs, calendriers, encodeurs et schémas de sortie ont chacun leur registre. Un composant s'enregistre lui-même avec un décorateur, par exemple `@LAYERS.register("dense")`, et le paquet charge tous les fichiers de son dossier à l'import. Ajouter un composant revient donc à ajouter un fichier, avec son test, sans toucher à une liste centrale. Une config qui cite un nom inconnu est refusée avec la liste des noms disponibles.

## L'analyzer

- `constants.py` : constantes du domaine (nom du programme, codes de sortie, plateau, pièces).
- `cli.py`, `main.py`, `errors.py` : lecture des arguments, aiguillage vers l'entraînement ou la prédiction, et règle d'erreur unique : toute erreur écrit un message sur la sortie d'erreur et sort avec le code 84.
- `fen.py`, `chessfile.py` : lecture d'une position FEN et d'un fichier de positions.
- `encoding/` : encodeurs d'un plateau en vecteur, `onehot769` et `canonical768`.
- `labels/` : schémas de sortie, `full5` et `canonical3`, qui passent d'un libellé à un indice de classe et retour.
- `augment.py` : augmentations du train (`mirror`, `color_swap`).
- `data.py` : préparation des matrices d'entraînement (augmentation, rééchantillonnage, encodage) et d'évaluation (encodage seul).
- `training.py` : chargement d'un réseau, contrôle qu'il est compatible avec son encodeur et son schéma, découpage de validation de `--train`.
- `predict.py` : prédiction des libellés complets, classique ou MC dropout.

L'analyzer ne code rien en dur qui dépende d'un réseau. Il lit dans les `metadata` du `.nn` l'encodeur, le schéma de sortie, les augmentations et le nombre de passes MC. Changer d'encodage ou de schéma est donc un réglage de config.

## Les flux

- **Générer** : `.conf` -> `load_config` (lecture et vérification) -> `build_network` avec la graine `training.seed + i` -> `save` -> `<nom>_<i>.nn`.
- **Entraîner** (`--train`) : `load(LOADFILE)` -> encodeur et schéma lus dans `metadata` -> lecture de CHESSFILE (libellés obligatoires) -> découpage stratifié train / validation selon `val_ratio` -> préparation des matrices -> `fit` -> `save` dans SAVEFILE, ou dans LOADFILE sans `--save`.
- **Prédire** (`--predict`, ou sans mode) : `load` -> lecture de CHESSFILE -> encodage -> prédiction par lots -> décodage en libellé complet avec le plateau (pour `canonical3`, la couleur est celle du camp qui n'a pas le trait) -> une ligne par position sur la sortie standard, dans l'ordre.
- **Expérimenter** : `make data` -> `tools.bench.run` -> `tools.bench.report` et `tools.bench.plot` -> entrée dans `docs/results.md` -> décision si une variante gagne.
- **Chercher les hyperparamètres** : `experiments/hpo_space.toml` -> `tools.hpo.random_search` ou `tools.hpo.genetic` -> essais en parallèle -> `runs/hpo_*/trials.jsonl` -> `tools.hpo.plot` -> configuration retenue (`configs/f01_final.conf`, D27), complétée ensuite par le lissage des libellés mesuré dans E11 (`configs/final.conf`, D29).

## Données et expériences (`tools/`)

- `tools/data/extract.py` extrait `datasets/dataset.tar.xz` dans `data/raw/` et vérifie le sha256 de chaque fichier.
- `tools/data/split.py` dédoublonne les positions, puis les découpe une fois pour toutes en 80 % train, 10 % validation et 10 % test, stratifié par libellé et par nombre de pièces, avec une graine fixe. L'empreinte du découpage est recopiée dans chaque run.
- `tools/data/cache.py` garde les matrices préparées en `.npz` dans `data/cache/`, avec une clé qui dépend du découpage, des métadonnées, de la graine et du code de l'analyzer.
- Une expérience (`experiments/<id>.toml`) part d'une config de base (`experiment.base`), liste ses graines et ses variantes, et chaque variante ne change que quelques clés de la base. `experiment.eval_test` ajoute l'évaluation sur le test, réservée aux jalons (E01, F01, F02).
- `configs/` : `baseline.conf` (point de départ du générateur), `e01_reference.conf` (référence de E01, figée), `reference.conf` (référence des expériences E02 à E10), `f01_final.conf` (configuration de D27, figée, base de F01 et E11) et `final.conf` (réseau livré, D29). `e01_reference.conf` et `f01_final.conf` sont des copies figées, pour que E01, E02, F01 et E11 se rejouent à l'identique ; `reference.conf`, lui, a avancé avec chaque décision de E02 à E10 (voir « Rejouer une expérience » dans `docs/results.md`).
- Chaque run écrit `runs/<id>/<variante>_s<graine>/` : `config.json` (config résolue), `history.json` (courbes par époque), `metrics.json` (scores par classe et par tranche de pièces, temps, paramètres) et `model.nn` (non versionné). Pendant l'entraînement, `checkpoint.npz` garde l'état de la dernière époque finie ; il est supprimé quand le run est écrit, et `--resume` reprend les runs interrompus.
- `tools/bench/run.py` lance chaque variante et chaque graine d'une expérience en passant par le même chemin que `--train` (cache, `train_network`), écrit les runs et gère les checkpoints (`--resume`).
- `tools/bench/parallel.py` lance plusieurs runs à la fois, un processus et un fil de calcul chacun, et chronomètre le passage à l'échelle (B01).
- `tools/bench/evaluate.py` note un réseau sur un fichier libellé : rapport global, par classe et par tranche de pièces.
- `tools/bench/report.py` et `tools/bench/plot.py` produisent les tableaux et les figures d'une expérience à partir de ses runs (guide de lecture en tête de `docs/results.md`).
- `tools/bench/mc.py` évalue les runs d'une variante en MC dropout et mesure le lien entre incertitude et erreurs (E10).
- `tools/data/analyze.py` refait l'analyse du dataset (R00) ; `tools/data/check_augment.py` vérifie avec python-chess que chaque augmentation garde un libellé exact.
- `tools/hpo/` : `space.py` (espace de recherche et gabarit de réseau), `trial.py` (un essai est un run à budget borné, noté en validation, avec journal et reprise), `random_search.py` et `genetic.py` (les deux méthodes, au même budget), `plot.py` (progression, importance des paramètres, comparaison).

## Moteur GPU optionnel

Le module peut calculer avec CuPy sur un GPU NVIDIA (D21). Seul `my_torch/backend.py` importe CuPy, et seulement quand un outil d'expérience le demande (`--backend cupy`). Un réseau garde le moteur avec lequel il a été construit ; les données restent sur l'hôte et les masques de dropout y sont tirés, donc une graine donne les mêmes tirages sur les deux moteurs. Les poids sont ramenés en numpy à la sauvegarde : un réseau entraîné sur GPU se charge et prédit avec numpy seul. L'analyzer et le générateur n'utilisent jamais CuPy.
