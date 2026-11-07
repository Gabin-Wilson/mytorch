# my_torch

Projet Epitech "A Clash of Kings" en deux parties :
- `my_torch` : un module de réseau de neurones écrit à la main en Python et numpy, sans bibliothèque de réseau de neurones ;
- `my_torch_analyzer` : un exécutable qui classe des positions d'échecs (notation FEN) en `Nothing`, `Check White`, `Check Black`, `Checkmate White` ou `Checkmate Black`.

## Installation

- Pour utiliser les programmes : Python 3.12 ou plus récent, numpy 2.3.5 (`pip install -r requirements.txt`) et `make`. C'est ce que fournit l'image de correction `epitechcontent/epitest-docker` (Python 3.14).
- Pour développer, tester et refaire les expériences : `make venv` crée `.venv` avec `requirements-dev.txt` (numpy, matplotlib, python-chess, pytest, ruff).
- Pour entraîner sur GPU (optionnel, NVIDIA, CUDA 13) : `.venv/bin/python -m pip install -r requirements-gpu.txt` installe CuPy. L'analyzer et le réseau livré n'en ont jamais besoin.

Puis `make` produit `my_torch_analyzer` et `my_torch_generator` à la racine.

## Usage

```
./my_torch_analyzer [--predict | --train [--save SAVEFILE]] LOADFILE CHESSFILE
./my_torch_generator config_file_1 nb_1 [config_file_2 nb_2...]
```

- `--predict` écrit un libellé par position de CHESSFILE, dans l'ordre, avec le réseau LOADFILE. Sans `--predict` ni `--train`, l'analyzer prédit aussi.
- `--train` entraîne LOADFILE sur les positions étiquetées de CHESSFILE avec la config contenue dans le réseau, puis l'enregistre dans SAVEFILE, ou dans LOADFILE sans `--save`.
- Le générateur crée des réseaux vierges à partir de configs (`docs/formats.md`).
- Toute erreur écrit un message sur la sortie d'erreur et sort avec le code 84.

```
./my_torch_generator configs/baseline.conf 1
./my_torch_analyzer --train --save trained.nn baseline_1.nn positions.txt
./my_torch_analyzer --predict my_torch_network.nn positions.txt
```

## Réseau livré

`my_torch_network.nn` est le meilleur run en validation de l'entraînement final F01, avec la configuration `configs/final.conf` (D27) :

- MLP 768 -> 480 elu -> dropout 0,18 -> 480 elu -> 480 elu -> 480 elu -> 3, soit 1 063 203 paramètres (4,3 Mo) ;
- entrée : le plateau vu du camp qui a le trait (`canonical768`), sortie : `Nothing`, `Check` ou `Checkmate`, la couleur étant celle du camp qui n'a pas le trait (`canonical3`) ; l'analyzer écrit toujours les 5 libellés complets ;
- entraînement : Adam (0,0022, décroissance des poids de 3e-6), lots de 128, calendrier plateau, arrêt anticipé sur la perte de validation, train doublé par symétrie a-h ;
- 96,45 ± 0,10 % d'exactitude en validation sur les 5 libellés complets, sur 3 graines (H03) ; le score sur le jeu de test, mesuré une seule fois, est dans l'entrée F01 de `docs/results.md`.

Il a été entraîné sur GPU, mais se charge et prédit avec numpy seul.

## Reproduire le réseau livré de A à Z

1. `make venv`, puis `make data` : extrait le dataset (723 019 lignes, sha256 vérifiés) et écrit le découpage figé dans `data/splits/`.
2. Optionnel : `.venv/bin/python -m pip install -r requirements-gpu.txt` pour CuPy.
3. `.venv/bin/python -m tools.bench.run experiments/f01_final.toml --workers 3 --backend cupy` : 3 graines de `configs/final.conf`, notées sur la validation et sur le test. Environ 45 minutes par run sur une RTX 3080 ; sans `--backend`, le même entraînement tourne sur CPU, environ 3,4 fois plus lentement (B02), et ses poids peuvent différer au dernier chiffre (D21). Les configs résolues sont celles des runs g5_02 de H03, donc la validation doit retrouver 96,45 ± 0,10 %.
4. `.venv/bin/python -m tools.bench.report runs/f01_final` : tableaux de l'entrée F01 ; `.venv/bin/python -m tools.bench.plot runs/f01_final` : `docs/figures/f01_curves.png`, `f01_confusion.png` et `f01_bars.png`.
5. Copier le `model.nn` du run qui a la meilleure exactitude de validation (`val.accuracy` dans `metrics.json`) : `cp runs/f01_final/final_s<graine>/model.nn my_torch_network.nn`.
6. `make re`, puis `make check-dump` : le réseau se charge et prédit dans l'image de correction.

Toutes les expériences qui justifient cette configuration se rejouent de la même façon : la commande de chacune est dans son entrée de `docs/results.md`.

## Résumé des benchmarks

Exactitude en validation sur les 5 libellés complets, moyenne sur 3 graines, sur le même découpage figé. Le détail, les tableaux et les lectures sont dans `docs/results.md`, et le lien entre chaque réglage du réseau final et sa preuve dans `docs/defense.md`.

- E01, référence MLP 512/256 relu : 85,88 ± 0,08 % (85,58 ± 0,05 % en test).
- E02, plateau vu du camp qui a le trait et 3 états : 91,36 ± 0,09 % (+ 5,5 points).
- E03, initialisation des poids : aucun gain net, He normale conservée.
- E04, activation elu : 92,39 ± 0,25 % (+ 1,0 point), elu surapprend moins vite que relu.
- E05, lots, optimiseur, taux et calendrier : Adam, lots de 256 et plateau conservés ; Adam devance momentum de 4,7 points et sgd seul de près de 15.
- E06 et E07, déséquilibre et régularisation : gains sur un quart du train, qui disparaissent sur tout le train (E07c).
- E08, augmentation par miroir a-h : 95,13 ± 0,13 % (+ 2,7 points).
- E09, capacité : deux couches cachées suffisent, rien de mesurable au-delà de 1,2 million de paramètres.
- E10, MC dropout : aucun gain d'exactitude, mais l'écart entre les passes signale bien les erreurs.
- H01 à H03, recherche aléatoire contre algorithme génétique (32 essais chacun) : même niveau ; la configuration retenue fait 96,45 ± 0,10 %, contre 95,14 ± 0,14 % pour la référence au même budget.
- B01 et B02, calcul : 6 entraînements en parallèle vont 4,4 fois plus vite que l'un après l'autre ; le GPU va 3,4 fois plus vite par époque, avec les mêmes scores.

![Meilleure exactitude selon le nombre d'essais, recherche aléatoire contre algorithme génétique](docs/figures/h03_compare.png)

![Courbes d'apprentissage de la configuration retenue, de l'autre finaliste et de la référence](docs/figures/h03_curves.png)

![Matrice de confusion du meilleur run de H03 en validation](docs/figures/h03_confusion.png)

Les erreurs restantes sont surtout des confusions entre un échec et un mat de la même couleur : le réseau reconnaît l'échec, mais savoir si le roi peut en sortir reste le plus difficile (H03).

## Commandes

Les commandes sont listées ici au fur et à mesure qu'elles existent.

| Commande | Effet |
| --- | --- |
| `make` | produit `my_torch_analyzer` et `my_torch_generator` à la racine à partir de `entrypoints/` |
| `make re` | supprime puis reproduit les exécutables |
| `make clean` | supprime les caches (Python, tests, lint) et la couverture |
| `make fclean` | `clean`, plus les exécutables |
| `make venv` | crée l'environnement de dev `.venv` avec `requirements-dev.txt` (`PYTHON=python3.12` pour choisir l'interpréteur) |
| `make lint` | vérifie le lint et le format avec ruff |
| `make test` | lance les tests |
| `make verify` | lint, tests et couverture (au moins 80 % sur `my_torch` et `analyzer`) |
| `make data` | extrait `datasets/dataset.tar.xz` dans `data/raw/` (sha256 des 9 fichiers vérifiés), puis écrit le split figé dédoublonné dans `data/splits/` (`train.txt`, `val.txt`, `test.txt`, `manifest.json`) |
| `python3 -m tools.data.analyze` | recalcule l'analyse du dataset (R00) après `make data` : `runs/r00_dataset/analysis.json` et `docs/figures/dataset_*.png` (dans le venv) |
| `python3 -m tools.bench.run experiments/<id>.toml [--workers N] [--backend numpy\|cupy]` | lance chaque variante et chaque graine d'une expérience sur le split figé, N runs à la fois (un fil BLAS chacun) ; écrit `runs/<id>/<variante>_s<graine>/` (`config.json`, `history.json`, `metrics.json`, `model.nn` non versionné) ; une variante peut changer `experiment.train_fraction`, `experiment.max_epochs` et `experiment.backend` ; `--backend cupy` entraîne sur GPU (optionnel, D21) |
| `.venv/bin/python -m pip install -r requirements-gpu.txt` | installe CuPy (GPU NVIDIA, CUDA 13), seulement pour entraîner sur GPU ; l'analyzer et le réseau livré n'en ont jamais besoin |
| `python3 -m tools.bench.report runs/<id>` | tableaux markdown de l'expérience (moyenne ± écart type sur les graines), à coller dans `docs/results.md` |
| `python3 -m tools.bench.plot runs/<id> [--scaling params\|train_size]` | courbes d'apprentissage de tous les runs, matrice de confusion du meilleur run et barres par variante dans `docs/figures/<préfixe>_*.png` ; avec `--scaling`, score et temps par époque selon le nombre de paramètres ou la taille du train (`<préfixe>_scaling.png`) |
| `python3 -m tools.bench.mc experiments/e10_mc.toml` | évalue en validation les réseaux entraînés d'une variante, en prédiction classique puis en moyenne de N passes MC dropout : `runs/<id>/<variante>_s<graine>/mc.json`, tableaux markdown, `docs/figures/<préfixe>_mc.png` et `<préfixe>_uncertainty.png` |
| `python3 -m tools.hpo.random_search experiments/hpo_space.toml [--workers N] [--backend numpy\|cupy] [--top K]` | recherche aléatoire dans l'espace de `hpo_space.toml` (bornes de D26) : `search.trials` essais tirés d'avance, chacun noté en validation après un budget borné (`[budget]`), N essais à la fois ; chaque essai est un run `runs/hpo_random/<essai>_s<graine>/`, et `runs/hpo_random/trials.jsonl` garde un résultat par ligne, donc une recherche interrompue reprend où elle s'est arrêtée ; affiche le tableau markdown des essais (les K meilleurs) |
| `python3 -m tools.hpo.genetic experiments/hpo_space.toml [--workers N] [--backend numpy\|cupy] [--top K]` | algorithme génétique sur le même espace et le même budget (population, tournoi, croisement uniforme, mutation, élitisme réglés dans `[genetic]`) : `runs/hpo_genetic/`, même journal et même reprise |
| `python3 -m tools.hpo.plot experiments/hpo_space.toml runs/<id> [runs/<id2>...] --prefix PRÉFIXE` | avec une recherche : exactitude de chaque essai et meilleure jusqu'ici (`<préfixe>_progress.png`), exactitude selon chaque paramètre (`<préfixe>_importance.png`) et tableau des corrélations de rang ; avec plusieurs : comparaison des méthodes (`<préfixe>_compare.png`) et tableau |
| `python3 -m tools.data.check_augment [--out FICHIER]` | vérifie avec python-chess que chaque augmentation garde un libellé exact sur les 723 019 lignes du dataset (après `make data`) |
| `python3 -m tools.bench.parallel experiments/b01_parallel.toml --workers 1 2 3 6` | chronomètre une expérience pour chaque nombre de workers (B01) : `runs/<id>/timing.json` et `docs/figures/<préfixe>_speedup.png` |
| `make check-dump` | rejoue le rendu dans l'image `epitechcontent/epitest-docker` : versions (Python 3.14, numpy 2.3.5), `make re`, `clean`, `fclean`, `--help`, erreurs en 84 et, dès que `my_torch_network.nn` existe, une prédiction |
| `./my_torch_analyzer --help` | affiche l'usage de l'analyzer |
| `./my_torch_generator configs/baseline.conf 3` | crée `baseline_1.nn` à `baseline_3.nn` dans le dossier courant, graine du réseau i : `training.seed + i` |
| `./my_torch_generator --help` | affiche l'usage du générateur |

## Documentation

| Document | Contenu |
| --- | --- |
| `docs/roadmap.md` | étapes du projet |
| `docs/architecture.md` | organisation du code, du module et de l'analyzer, flux de génération, d'entraînement et de prédiction |
| `docs/formats.md` | formats `.conf`, `.nn` et du fichier de positions |
| `docs/decisions.md` | choix techniques et leur justification |
| `docs/results.md` | benchmarks et mesures qui justifient les choix |
| `docs/defense.md` | soutenance : chaque réglage du réseau final relié à sa preuve, démonstration |
| `docs/history.md` | journal des tâches réalisées |
