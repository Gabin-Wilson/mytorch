# Historique

### 0.01 · L.BA & G.WI

- `docs/decisions.md` : décisions de cadrage D01 à D13
- `docs/roadmap.md` : feuille de route
- `docs/results.md` : protocole expérimental et analyse du dataset fourni (R00)
- `docs/history.md` : journal des tâches
- `README.md` : présentation du projet
- Source : sujet my_torch v2.6.0
- Source : image `epitechcontent/epitest-docker` (Python 3.14, numpy 2.3.5, matplotlib 3.10.7)

### 1.01 · G.WI

- `Makefile` : cibles all, re, clean, fclean, venv, lint, test, verify ; liste `BINARIES` vide, complétée par 1.03 et 3.06
- `pyproject.toml` : réglages ruff (100 colonnes, règles E, F, W, I, B, UP, N, SIM, RUF), pytest et couverture (seuil 80 %)
- `requirements.txt`, `requirements-dev.txt` : dépendances en versions exactes
- `.gitignore` : cible du plan, `/data/` ancré à la racine pour ne pas ignorer `tools/data/`
- `my_torch/__init__.py`, `analyzer/__init__.py`, `tools/__init__.py` : paquets vides
- `my_torch/registry.py` : registre générique (syntaxe PEP 695, équivalente à `Generic[T]`), `UnknownComponentError`, découverte par dossier
- `tests/my_torch/test_registry.py` : enregistrement, noms triés, nom inconnu, doublon refusé, découverte
- `tests/test_layering.py` : imports autorisés par couche (`my_torch`, `analyzer`, `tools`, `entrypoints`), détection des violations
- `docs/figures/.gitkeep` : dossier des figures
- `README.md` : commandes make (écart : prévu en 1.04, reporté dès cette tâche)

### 1.02 · G.WI

- `datasets/dataset.tar.xz` : dataset fourni, 9 fichiers, 723 019 lignes (11 Mo)
- `tools/data/__init__.py` : paquet vide
- `tools/data/extract.py` : extraction dans `data/raw/` via un dossier temporaire, vérification du sha256 des 9 fichiers, erreur sur stderr et code 84
- `Makefile` : cible data
- `tests/tools/test_extract.py` : extraction, remplacement, sha256 faux, fichier manquant ou en trop, chemin dangereux, archive corrompue ou absente, archive versionnée
- `README.md` : commande make data (même écart que 1.01)
- Source : dataset fourni avec le sujet

### 1.03 · G.WI

- `entrypoints/my_torch_analyzer.py` : point d'entrée, copié par make en `./my_torch_analyzer`
- `analyzer/main.py` : `main` (0 ou 84, sans `sys.exit`), aiguillage des modes vers `train` et `predict` encore vides, toute erreur sur stderr en 84
- `analyzer/cli.py` : `Command`, `parse_args` (options dans n'importe quel ordre, sans mode : prédiction, D14), `check_files` (LOADFILE, CHESSFILE, dossier de SAVEFILE), texte d'aide du sujet ; en mode aide, `load` et `chess` valent `Path()` et ne sont jamais lus
- `analyzer/errors.py` : `AnalyzerError`, `UsageError`
- `analyzer/constants.py` : nom du programme, codes de sortie
- `Makefile` : `my_torch_analyzer` ajouté à `BINARIES`
- `tests/analyzer/test_cli.py` : analyse des arguments, contrôle des fichiers, `main` en mémoire (aide, erreurs, échecs inattendus en 84)
- `tests/e2e/test_analyzer_cli.py` : point d'entrée lancé en sous-processus (aide, erreurs en 84 sur stderr, modes valides)
- `docs/decisions.md` : D14
- Source : sujet my_torch v2.6.0 (usage et texte d'aide)

### 1.04 · G.WI

- `tools/check_dump.sh` : copie du rendu dans `epitechcontent/epitest-docker` sans réseau, versions, `make re`, `clean` et `fclean` pour chaque point d'entrée, `--help`, erreurs en 84, prédiction des 5 plateaux du sujet dès que `my_torch_network.nn` existe
- `Makefile` : cible check-dump
- `README.md` : mode par défaut, codes d'erreur, `make check-dump`, `--help`
- `docs/decisions.md` : D15
- Source : image `epitechcontent/epitest-docker` à jour (Python 3.14.4, numpy 2.3.5, matplotlib 3.10.7)

