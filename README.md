# my_torch

Projet Epitech "A Clash of Kings" en deux parties :
- `my_torch` : un module de réseau de neurones écrit à la main en Python et numpy, sans bibliothèque de réseau de neurones ;
- `my_torch_analyzer` : un exécutable qui classe des positions d'échecs (notation FEN) en `Nothing`, `Check White`, `Check Black`, `Checkmate White` ou `Checkmate Black`.

## Usage

```
./my_torch_analyzer [--predict | --train [--save SAVEFILE]] LOADFILE CHESSFILE
./my_torch_generator config_file_1 nb_1 [config_file_2 nb_2...]
```

Le réseau pré-entraîné livré est `my_torch_network.nn` : le meilleur run de l'expérience E08 (variante `mirror`, graine 1 : MLP 768 -> 512 elu -> dropout 0,2 -> 256 elu -> 3, plateau vu du camp qui a le trait, train doublé par symétrie ; 95,2 % d'exactitude en validation sur les 5 libellés complets, voir `docs/results.md`). Il a été entraîné sur GPU, mais se charge et prédit avec numpy seul. Pour le refaire : `make data`, puis `pip install -r requirements-gpu.txt` et `python3 -m tools.bench.run experiments/e08_symmetry.toml --workers 4 --backend cupy`, puis copier `runs/e08_symmetry/mirror_s1/model.nn` (sans `--backend`, le même entraînement tourne sur CPU, environ 3 fois plus lentement, et ses poids peuvent différer au dernier chiffre, D21). Sans `--predict` ni `--train`, l'analyzer prédit. Toute erreur écrit un message sur la sortie d'erreur et sort avec le code 84.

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
| `docs/decisions.md` | choix techniques et leur justification |
| `docs/results.md` | benchmarks et mesures qui justifient les choix |
| `docs/history.md` | journal des tâches réalisées |
