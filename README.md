# my_torch

Projet Epitech "A Clash of Kings" en deux parties :
- `my_torch` : un module de réseau de neurones écrit à la main en Python et numpy, sans bibliothèque de réseau de neurones ;
- `my_torch_analyzer` : un exécutable qui classe des positions d'échecs (notation FEN) en `Nothing`, `Check White`, `Check Black`, `Checkmate White` ou `Checkmate Black`.

## Usage

```
./my_torch_analyzer [--predict | --train [--save SAVEFILE]] LOADFILE CHESSFILE
./my_torch_generator config_file_1 nb_1 [config_file_2 nb_2...]
```

Le réseau pré-entraîné livré est `my_torch_network.nn` : le meilleur run de l'expérience E01 (`configs/reference.conf`, 85,9 % d'exactitude en validation et 85,6 % en test sur les 5 libellés complets, voir `docs/results.md`). Pour le refaire : `make data`, puis `python3 -m tools.bench.run experiments/e01_baseline.toml --workers 3`, puis copier `runs/e01_baseline/reference_s3/model.nn`. Sans `--predict` ni `--train`, l'analyzer prédit. Toute erreur écrit un message sur la sortie d'erreur et sort avec le code 84.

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
| `python3 -m tools.bench.run experiments/<id>.toml [--workers N]` | lance chaque variante et chaque graine d'une expérience sur le split figé, N runs à la fois (un fil BLAS chacun) ; écrit `runs/<id>/<variante>_s<graine>/` (`config.json`, `history.json`, `metrics.json`, `model.nn` non versionné) |
| `python3 -m tools.bench.report runs/<id>` | tableaux markdown de l'expérience (moyenne ± écart type sur les graines), à coller dans `docs/results.md` |
| `python3 -m tools.bench.plot runs/<id>` | courbes d'apprentissage de tous les runs, matrice de confusion du meilleur run et barres par variante dans `docs/figures/<préfixe>_*.png` |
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
