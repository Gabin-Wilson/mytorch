# my_torch

Projet Epitech "A Clash of Kings" en deux parties :
- `my_torch` : un module de réseau de neurones écrit à la main en Python et numpy, sans bibliothèque de réseau de neurones ;
- `my_torch_analyzer` : un exécutable qui classe des positions d'échecs (notation FEN) en `Nothing`, `Check White`, `Check Black`, `Checkmate White` ou `Checkmate Black`.

## Usage

```
./my_torch_analyzer [--predict | --train [--save SAVEFILE]] LOADFILE CHESSFILE
./my_torch_generator config_file_1 nb_1 [config_file_2 nb_2...]
```

Le réseau pré-entraîné livré est `my_torch_network.nn`.

## Commandes

Les commandes sont listées ici au fur et à mesure qu'elles existent.

## Documentation

| Document | Contenu |
| --- | --- |
| `docs/roadmap.md` | étapes du projet |
| `docs/decisions.md` | choix techniques et leur justification |
| `docs/results.md` | benchmarks et mesures qui justifient les choix |
| `docs/history.md` | journal des tâches réalisées |
