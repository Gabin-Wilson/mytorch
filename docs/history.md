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

### 2.01 · G.WI

- `analyzer/fen.py` : `Board` (gelé), `parse_fen`, `FenError` ; placement, rois et trait vérifiés, champs optionnels vérifiés et complétés par défaut (D16), roque normalisé dans l'ordre `KQkq`
- `analyzer/chessfile.py` : `Entry`, `read_chessfile` ; libellé à partir du premier jeton `Nothing`, `Check`, `Checkmate` ou `Stalemate`, lignes vides ignorées, erreurs avec fichier et numéro de ligne
- `analyzer/constants.py` : constantes de l'échiquier, des libellés et des tranches de pièces
- `tests/analyzer/test_fen.py` : FEN du sujet, index des cases, valeurs par défaut, 17 FEN invalides
- `tests/analyzer/test_chessfile.py` : libellé optionnel, numéros de ligne, fichiers invalides, lecture des 723 019 lignes depuis l'archive versionnée (chargée une fois par session de tests)
- `docs/decisions.md` : D16
- Source : notation Forsyth-Edwards (FEN), spécification PGN standard, section 16.1

### 2.02 · G.WI

- `analyzer/labels/__init__.py` : découverte des schémas
- `analyzer/labels/base.py` : `LabelScheme`, `LabelError`, registre `LABEL_SCHEMES`, `waiting_side` (camp qui n'a pas le trait)
- `analyzer/labels/full5.py` : les 5 libellés complets
- `analyzer/labels/canonical3.py` : `Nothing`, `Check`, `Checkmate`, avec un libellé refusé s'il désigne le camp qui a le trait
- `tests/analyzer/test_labels.py` : aller-retour exact sur tout le dataset pour les deux schémas, libellés inconnus, index hors limites ; le chargeur du dataset vient de `test_chessfile.py`

### 2.03 · G.WI

- `analyzer/encoding/__init__.py` : découverte des encodeurs
- `analyzer/encoding/base.py` : `Encoder`, registre `ENCODERS`, codes des cases et one-hot vectorisés
- `analyzer/encoding/onehot.py` : `onehot769` (12 plans `PNBRQKpnbrqk` x 64 cases de a8 à h1, puis le bit de trait à 1 si les blancs jouent)
- `analyzer/encoding/canonical.py` : `canonical768` et `flip` (rangées inversées, couleurs, trait, roque et prise en passant échangés)
- `analyzer/data.py` : `encode_entries` (classe -1 pour une ligne sans libellé), `prepare_training_data`, `prepare_eval_data` ; `encoder` et `labels` obligatoires dans `metadata`, `augment = []` et `resample = "none"` par défaut, toute autre valeur refusée
- `tests/analyzer/test_encoding.py` : index sur des positions connues, double retournement, 100 000 plateaux encodés en 0,15 s
- `tests/analyzer/test_data.py` : types, libellés absents, métadonnées manquantes ou inconnues

### 2.04 · G.WI

- `tools/data/split.py` : dédoublonnage sur les 4 premiers champs, split 80/10/10 stratifié par libellé et tranche de pièces (graine 42), écart vérifié à 0,5 point au plus, écriture via un dossier temporaire, `data/splits/manifest.json` (empreinte du split)
- `Makefile` : la cible data enchaîne extraction et split
- `tests/tools/test_split.py` : split disjoint et complet, stratification, libellés conservés, déterminisme, doublon contradictoire refusé
- `README.md` : commande make data mise à jour (même écart que 1.01)
- Résultat : 715 559 positions uniques (train 572 448, val 71 554, test 71 557), écart maximal de 0,0011 point, empreinte `c62f11ab8129cfcd2256305c971a948a472db8ebbf13cb59ceb9d12d710d2124`

### 2.05 · G.WI

- `tools/data/analyze.py` : analyse parallèle des 9 fichiers avec python-chess, tableaux markdown de R00, figures
- `runs/r00_dataset/analysis.json` : chiffres de R00 (écart : fichier de run en plus, pour que chaque chiffre de `results.md` sorte d'un run versionné)
- `docs/figures/dataset_classes.png`, `docs/figures/dataset_buckets.png`, `docs/figures/dataset_pieces.png` : répartition des libellés, composition des tranches, nombre de pièces par état
- `docs/results.md` : R00 avec méthode, run, figures et lecture du biais lié au nombre de pièces ; tous les chiffres de l'analyse initiale retrouvés
- `README.md` : commande d'analyse (même écart que 1.01)
- Source : python-chess 1.11.2 (`Board.is_checkmate`, `is_check`, `is_stalemate`, `checkers`, `status`)

### 2.06 · G.WI

- `tools/data/cache.py` : `training_data` et `eval_data` mémorisés dans `data/cache/<clé>.npz` ; clé = sha256 du fichier de split, métadonnées utiles (avec leurs valeurs par défaut), graine pour l'entraînement et empreinte du code du paquet `analyzer` (écart : l'empreinte du code n'est pas dans le plan) ; matrices binaires stockées en uint8 compressé (14 Mo et 0,9 s au lieu de 9 s pour le train), écriture atomique
- `tests/tools/test_cache.py` : relecture du cache, changement de clé par option, split, graine ou code, valeurs non binaires conservées

### 3.01 · L.BA

- `my_torch/layers/__init__.py` : découverte des couches
- `my_torch/layers/base.py` : `Layer`, `Activation` (couche sans paramètre), registre `LAYERS`, `spec` et `from_spec` génériques
- `my_torch/layers/dense.py` : `dense` (`units`, `init`, `bias_init`), gradients écrits en place dans des tampons fixes
- `my_torch/layers/activations.py` : `identity`, `relu`, `leaky_relu(alpha)`, `elu(alpha)`, `tanh`, `sigmoid` (écrite avec tanh pour ne pas déborder)
- `my_torch/initializers.py` : registre `INITIALIZERS`, `zeros`, `normal(std)`, `uniform(limit)`, Xavier, He et LeCun (uniforme et normale) ; un initialiseur se donne par son nom ou par une table avec ses paramètres
- `my_torch/defaults.py` : dtype float32, initialiseur par défaut selon l'activation suivante, valeurs par défaut des paramètres
- `tests/my_torch/gradcheck.py` : gradient par différences finies centrées en float64, erreur relative en norme
- `tests/my_torch/test_dense.py` : forme, valeurs, gradient numérique, tampons en place, aller-retour de `spec`
- `tests/my_torch/test_activations.py` : valeurs connues, gradient numérique de chaque activation, float32 et valeurs extrêmes
- `tests/my_torch/test_initializers.py` : variance conforme à la formule à 3 % près sur 150 000 poids, bornes des lois uniformes
- Source : Glorot et Bengio (2010), He et al. (2015), LeCun et al. (1998, "Efficient BackProp")

### 3.02 · L.BA

- `my_torch/losses.py` : registre `LOSSES`, `softmax_cross_entropy` (softmax fusionné, soustraction du max, poids de classe en moyenne pondérée, lissage des libellés), `mse` (cibles ou indices de classe), `softmax`, `make_loss`
- `my_torch/network.py` : `Network` (contrat 4.5 sauf `predict_mc`, prévu en 3.04), `build_network`, `expand_layers` (`activation` d'une couche développée en couche à part, initialiseur choisi selon l'activation suivante et écrit dans la spec) ; `set_weights` copie en place et refuse tout nom ou forme qui ne correspond pas ; erreurs de spec avec l'index de la couche
- `my_torch/defaults.py` : taille de lot de prédiction
- `tests/my_torch/test_losses.py` : valeurs à la main, logits de ±1000, moyenne pondérée, lissage, gradient numérique
- `tests/my_torch/test_network.py` : développement des couches, noms des paramètres, gradient numérique du réseau complet, prédiction par lots, copies de `get_weights`, aller-retour de la spec, specs invalides
- Source : Goodfellow, Bengio et Courville, "Deep Learning" (2016), section 6.2.2.3 (softmax stable)

### 3.03 · L.BA

- `my_torch/optimizers/__init__.py` : découverte des optimiseurs
- `my_torch/optimizers/base.py` : `Optimizer`, registre `OPTIMIZERS`, état par nom de paramètre, `make_optimizer` ; la décroissance des poids ne touche pas les paramètres à une dimension (biais)
- `my_torch/optimizers/sgd.py` : `sgd(momentum, nesterov)`
- `my_torch/optimizers/adam.py` : `adam(beta1, beta2, eps)` et `adamw` (décroissance découplée)
- `my_torch/schedules.py` : registre `SCHEDULES`, `constant`, `step(every, factor)`, `cosine(min_lr)`, `plateau(factor, patience, min_lr)`, `make_schedule` ; chaque calendrier reçoit le nombre d'époques (utile à cosine), plateau rejoue l'historique (perte de validation, sinon d'entraînement) et ne garde aucun état ; l'historique est décrit par un protocole, en attendant `History` (4.02)
- `my_torch/defaults.py` : valeurs par défaut des optimiseurs et des calendriers
- `tests/my_torch/test_optimizers.py` : XOR résolu avec sgd, momentum, nesterov, adam et adamw ; deux étapes d'adam et de momentum vérifiées à la main ; décroissance couplée et découplée
- `tests/my_torch/test_schedules.py` : valeurs de chaque calendrier, plateau avec patience et plancher
- Source : Adam, Kingma et Ba (2015), algorithme 1 ; AdamW, Loshchilov et Hutter (2019) ; Nesterov selon Sutskever et al. (2013) ; SGDR, Loshchilov et Hutter (2017) pour cosine

### 3.04 · L.BA

- `my_torch/layers/dropout.py` : `dropout(rate)` inversé, masque tiré d'un générateur dérivé de celui du build, actif en entraînement ou en mode MC
- `my_torch/network.py` : `predict_mc` (moyenne et écart type des probabilités sur N passes), protocole `Stochastic` pour trouver les couches qui acceptent un générateur MC sans modifier `Layer`
- `tests/my_torch/test_dropout.py` : espérance conservée sur 800 000 valeurs, inactif en inférence, masque réutilisé au backward, `predict_mc` reproductible à graine fixe et égal à la moyenne des passes, inférence intacte après MC
- Source : Srivastava et al. (2014), dropout ; Gal et Ghahramani (2016), MC dropout

### 3.05 · L.BA

- `my_torch/serialization.py` : format `.nn` v1 (`MYTORCH-NN 1`, en-tête JSON sur une ligne, poids float32 little-endian), `save` atomique (fichier temporaire puis rename), `load`, `LoadedNetwork`, `NetworkFileError` ; au chargement le réseau est reconstruit avec la graine de l'en-tête (ou celle de l'entraînement si elle est absente), donc les masques de dropout restent reproductibles
- `my_torch/trainer.py` : `TrainConfig` seul (écart : le fichier est prévu en 4.02, mais `save` et `load` en ont besoin dès maintenant), `from_dict` avec valeurs par défaut de `val_ratio`, `loss`, `schedule` et `early_stopping`, et erreurs qui nomment la clé fautive
- `my_torch/defaults.py` : valeurs par défaut des entrées d'entraînement facultatives
- `tests/my_torch/test_serialization.py` : aller-retour bit à bit et prédictions identiques, en-tête lisible sur deux lignes, écriture atomique, 15 fichiers corrompus rejetés (magie, version, JSON, poids tronqués, tenseur absent, forme, offset, clé absente, graine, config, réseau...), validation de `TrainConfig`
- Écart au contrat 4.9 : `save(path, network, training, *, seed=None, trained=None)` et `LoadedNetwork` gagne `seed` et `trained`, pour remplir les champs de l'en-tête que la signature ne fournissait pas

### 3.06 · L.BA

- `my_torch/config.py` : `NetworkConfig`, `load_config`, `parse_config` (sections `network`, `training`, `metadata` facultative), `merge` (fusion profonde, listes remplacées), `ConfigError` ; réseau, perte, optimiseur et calendrier construits une fois pour valider, et chaque erreur nomme la clé fautive (`network.layers[1]`, `training.optimizer`...)
- `my_torch/generator.py` : `main` (aide du sujet, paires `config_file nb`, toutes les configs validées avant d'écrire, erreurs sur stderr en 84), `generate` (`<nom>_<i>.nn` dans le dossier courant, graine `training.seed + i` enregistrée dans l'en-tête)
- `entrypoints/my_torch_generator.py` : point d'entrée, copié par make en `./my_torch_generator`
- `Makefile` : `my_torch_generator` ajouté à `BINARIES`
- `configs/baseline.conf` : MLP 769 -> 256 relu -> dropout 0,2 -> 5, réglages de l'exemple du plan
- `my_torch/defaults.py` : modes `none` et `balanced` de `class_weights`
- `tests/my_torch/test_config.py` : config valide, défauts, chemins de clé dans les erreurs, `merge`
- `tests/e2e/test_generator.py` : aide, 3 réseaux aux poids différents, même graine même fichier, erreurs en 84 sans fichier écrit
- `README.md` : commandes du générateur (même écart que 1.01)

### 4.01 · L.BA

- `my_torch/metrics.py` : `accuracy`, `confusion_matrix` (lignes = classes vraies), `classification_report` (précision, rappel, F1 et support par classe, F1 macro et pondéré), `log_loss`, `Report` et `ClassStats` gelés ; une division par zéro vaut 0, et le F1 macro ne compte que les classes présentes dans les libellés ou les prédictions
- `my_torch/defaults.py` : plancher de probabilité de `log_loss`
- `tests/my_torch/test_metrics.py` : cas construits calculés à la main, classe absente, classe prédite mais absente des libellés, entrées invalides

### 4.02 · L.BA

- `my_torch/trainer.py` : `EpochLog`, `History`, `Callback`, `fit` (mini-lots mélangés à chaque époque par le générateur de `training.seed`, lr donné par le calendrier, validation à chaque époque : perte logarithmique, exactitude, F1 macro), `EarlyStopping` (`monitor`, `patience`, `min_delta`, `restore_best` ; table vide = désactivé ; sans validation, la perte d'entraînement est suivie), `resolve_loss` (`class_weights` `none`, `balanced` = n / (classes présentes x effectif), ou liste) ; options d'arrêt anticipé vérifiées par `TrainConfig.from_dict` (fichier créé en 3.05, complété ici)
- `my_torch/__init__.py` : API publique (réseau, entraînement, config, sauvegarde, métriques)
- `my_torch/defaults.py` : valeurs par défaut de l'arrêt anticipé
- `tests/my_torch/test_trainer.py` : jeu jouet appris (97 % en validation), XOR, même graine même historique, arrêt anticipé sur des libellés aléatoires avec restauration des meilleurs poids, métrique à maximiser, sans validation, calendrier appliqué, poids "balanced" transmis à la perte
- Source : Prechelt, "Early Stopping, but when?" (1998) ; King et Zeng (2001) pour la pondération inverse des effectifs

### 4.03 · L.BA

- `analyzer/training.py` : `load_network` (erreur de fichier rapportée avec LOADFILE), `check_compatible` (taille de l'encodeur = entrée du réseau, nombre de classes du schéma = sortie du réseau), `split_entries` (stratifié par libellé, ordre du fichier conservé), `train_network`, `progress` (une ligne par époque sur stdout)
- `analyzer/main.py` : `--train` branché (lecture, découpage `val_ratio` avec la graine de la config, préparation, entraînement, sauvegarde dans SAVEFILE ou LOADFILE avec graine conservée et nombre d'époques cumulé)
- `tests/analyzer/test_training.py` : découpage stratifié et reproductible, réseaux incompatibles refusés, `--train` sur 5 000 lignes du dataset (perte de validation en baisse, LOADFILE intact avec `--save`), sans `--save`, erreurs en 84
- `tests/e2e/test_analyzer_cli.py` : vrai réseau en fixture, entraînement qui sauve un réseau chargeable, réseau incompatible ou fichier qui n'est pas un réseau en 84
- `tests/analyzer/test_cli.py` : le test des modes valides vérifie l'aiguillage avec `train` et `predict` remplacés (écart : fichier hors de la tâche, ses fonctions vides n'existent plus)

### 4.04 · L.BA

- `analyzer/predict.py` : `predict_labels` (libellés attendus retirés avant l'encodage, prédiction par lots, ou moyenne de `metadata.mc_samples` passes MC dropout avec la graine de l'entraînement, décodage en libellés complets par le schéma du réseau), `mc_samples` vérifié
- `analyzer/main.py` : `--predict` branché ; tout est calculé avant d'écrire, donc une erreur ne laisse aucune prédiction partielle sur stdout
- `analyzer/constants.py` : nombre de passes MC par défaut
- `tests/analyzer/test_predict.py` : ordre du fichier sur un réseau aux poids connus, libellés attendus ignorés, schéma `canonical3` décodé, `mc_samples` respecté et reproductible, 100 000 lignes du dataset prédites en 2,7 s avec un MLP 512/256
- `tests/e2e/test_analyzer_cli.py` : une ligne par plateau, ordre conservé, ligne invalide en 84 sans sortie

### 2.04 (correctif) · L.BA

- `tools/data/split.py` : fichiers du split et manifeste écrits en LF sur toutes les plateformes ; sous Windows ils sortaient en CRLF et l'empreinte valait `aaa41dcf...` au lieu de `c62f11ab...` pour un contenu identique
- `tests/tools/test_split.py` : aucun retour chariot dans les fichiers écrits

### 4.05 · L.BA

- `tools/bench/__init__.py` : paquet vide
- `tools/bench/run.py` : `load_experiment` (section `experiment` et variantes vérifiées), `plan_jobs` (config de base fusionnée avec la variante, graine du run, plafond `max_epochs`, config validée avant tout calcul), `run_job` (données par le cache de 2.06, sous-ensemble stratifié à graine fixe si `train_fraction` < 1, `train_network` comme l'analyzer, évaluation sur val et sur test si `eval_test`), `run_experiment`, `main` ; chaque run écrit `config.json`, `history.json`, `metrics.json` (rapport global et par tranche, empreinte du split, paramètres, temps) et `model.nn`
- `tools/bench/evaluate.py` : `evaluate`, `evaluate_loaded`, `EvalResult` ; prédiction par `predict_labels` puis comparaison sur les 5 libellés complets, globalement et par tranche de pièces
- `tests/tools/test_run.py` : expérience à 2 variantes et 2 graines sur un petit split, fichiers et contenu des runs, `train_fraction` et `max_epochs`, reproductibilité, passage par le cache et `train_network`, expériences invalides
- `README.md` : commande du lanceur (même écart que 1.01)
- Écart au contrat 4.16 : `run_experiment` accepte aussi `splits_dir`, `runs_dir` et `cache_dir` (valeurs par défaut du dépôt), pour les tests

### 4.06 · L.BA

- `tools/bench/parallel.py` : `run_many` (1 worker : dans le processus courant ; sinon pool de processus neufs, lancés en spawn avec les variables de fils BLAS à 1, un run par processus), `pool_map`, `single_thread_blas` (environnement restauré après), `benchmark` et `main` (mesure pour plusieurs nombres de workers, `timing.json`, figure)
- `tools/bench/run.py` : option `--workers`, `run_experiment` passe par `run_many`
- `tests/tools/test_parallel.py` : un seul fil BLAS dans les workers, environnement restauré, mêmes métriques et mêmes poids en 1 ou 3 workers, mesure écrite
- `tests/tools/test_run.py` : `main` vérifié avec `--workers`
- `experiments/b01_parallel.toml`, `runs/b01_parallel/` : 6 runs courts mesurés avec 1, 2, 3 et 6 workers (fichiers en plus, validés avant)
- `docs/figures/b01_speedup.png` : temps et accélération
- `docs/results.md` : B01 (82,3 s en séquentiel, 18,5 s avec 6 workers, accélération 4,44, résultats identiques)
- `README.md` : commandes `--workers` et mesure B01 (même écart que 1.01)

### 4.07 · L.BA

- `tools/bench/report.py` : `load_runs`, tableaux markdown prêts à coller (par variante : exactitude et F1 macro en validation, F1 des deux mats, écart train - val à la meilleure époque, époques, secondes par époque, paramètres ; exactitude par tranche ; scores de test s'ils existent), moyenne ± écart type sur les graines
- `tools/bench/plot.py` : courbes de perte et d'exactitude de tous les runs sur un même graphe (train en trait plein, val en tirets, une couleur par variante), matrice de confusion du meilleur run en validation, barres par variante avec écart type ; figures `docs/figures/<préfixe>_{curves,confusion,bars}.png`
- `README.md` : commandes de rapport et de figures (même écart que 1.01)

### 4.08 · L.BA

- `configs/reference.conf` : MLP 769 -> 512 relu -> dropout 0,2 -> 256 relu -> 5, réglages d'entraînement de la base
- `experiments/e01_baseline.toml` : référence, 3 graines, évaluée sur val et test
- `runs/e01_baseline/` : 3 runs (13 à 14 époques, arrêt anticipé)
- `my_torch_network.nn` : run de la graine 3 (85,93 % en validation, 85,53 % en test, 2,1 Mo) ; sortie de l'exemple `full` du sujet sur ses 5 plateaux, `make check-dump` vert avec prédiction
- `docs/figures/e01_curves.png`, `docs/figures/e01_confusion.png`, `docs/figures/e01_bars.png` : courbes, confusion du run livré, scores
- `docs/results.md` : E01 (85,88 ± 0,08 % en validation, 85,58 ± 0,05 % en test)
- `docs/decisions.md` : D17
- `README.md` : provenance du réseau livré et commande pour le refaire

### 4.06 (correctif) · G.WI

- `tests/tools/test_parallel.py` : poids comparés entre 1 et 3 workers à une tolérance près au lieu des octets ; sous Windows, OpenBLAS multithreadé somme dans un autre ordre que dans les workers à un fil, ce qui changeait le dernier bit des poids (les métriques restent comparées exactement)

### 5.01 · G.WI

- `experiments/e02_output.toml` : full5 contre canonical3, 3 graines
- `runs/e02_output/` : 6 runs
- `docs/figures/e02_curves.png`, `docs/figures/e02_confusion.png`, `docs/figures/e02_bars.png` : courbes, confusion du meilleur run, scores
- `docs/results.md` : E02 (91,36 ± 0,09 % pour canonical3 contre 85,90 ± 0,21 % en validation)
- `docs/decisions.md` : D18
- `configs/reference.conf` : `canonical768` + `canonical3`, 768 entrées et 3 sorties
- `configs/e01_reference.conf` : référence de E01 figée, celle du réseau livré ; `experiments/e01_baseline.toml` et `experiments/e02_output.toml` partent de ce fichier, leurs configs rejouées sont identiques à celles de `runs/` (écart : fichier en plus, sinon la commande du README ne referait plus le réseau livré)
- Écart : les expériences de la Partie 5 sont numérotées de E02 (5.01) à E10 (5.09), car E01 est la référence de 4.08 ; celle de 7.02 devient E11

### 3.03 (optimisation) · G.WI

- `my_torch/optimizers/adam.py` : mise à jour en place dans deux tampons de travail, dans le même ordre d'opérations ; poids identiques au bit près et pas 2,2 fois plus rapide (Adam prenait 44 % d'une époque de la référence)
- `tests/my_torch/test_optimizers.py` : adam avec décroissance des poids égal à la formule au bit près sur 5 pas en float32

### 4.06 (bonus GPU) · G.WI

- `my_torch/backend.py` : moteur de calcul (`use`, `active`, `xp`, `to_host`, `array_module`), numpy par défaut, CuPy importé seulement quand il est demandé
- `my_torch/defaults.py` : moteurs disponibles et moteur par défaut
- `my_torch/network.py` : le réseau garde le moteur de sa construction, y place ses poids et ses entrées, et rend prédictions et poids en numpy
- `my_torch/layers/dropout.py` : masque tiré sur l'hôte puis placé comme l'entrée, mêmes tirages avec les deux moteurs
- `my_torch/losses.py` : libellés, poids de classe et one-hot placés comme les logits
- `my_torch/trainer.py`, `my_torch/serialization.py` : décompte des bonnes réponses et sauvegarde depuis l'hôte
- `tools/bench/run.py` : option `--backend`, `experiment.backend` par variante, moteur noté dans `metrics.json`
- `requirements-gpu.txt` : CuPy pour CUDA 13 (écart : dépendance optionnelle en plus, demandée par l'utilisateur)
- `tests/my_torch/test_backend.py` : numpy par défaut, moteur inconnu ou CuPy absent signalés ; sur GPU, mêmes prédictions, même entraînement, mêmes pertes que numpy, réseau GPU relu par numpy (sautés sans GPU)
- `tests/test_layering.py` : `cupy` permis dans `my_torch/backend.py` seulement
- `tests/tools/test_run.py` : moteur venu de la ligne de commande ou de la variante, moteur inconnu refusé
- `experiments/b02_backend.toml`, `runs/b02_backend/` : 6 runs, CPU contre GPU
- `docs/figures/b02_curves.png`, `docs/figures/b02_confusion.png`, `docs/figures/b02_bars.png` : courbes, confusion, scores
- `docs/results.md` : B02 (mêmes résultats, 3,4 fois plus rapide par époque)
- `docs/decisions.md` : D21
- `README.md` : `--backend`, installation de CuPy
- Source : CuPy 14.1.1, interface compatible numpy et protocoles `__array_ufunc__` et `__array_function__` (NEP 13, NEP 18)

### 5.02 · G.WI

- `experiments/e03_init.toml` : normale naïve, Xavier, He et LeCun pour les couches relu, 3 graines
- `runs/e03_init/` : 12 runs
- `docs/figures/e03_curves.png`, `docs/figures/e03_confusion.png`, `docs/figures/e03_bars.png` : courbes, confusion du meilleur run, scores
- `docs/results.md` : E03 (aucun changement, He conservé)
- Source : Glorot et Bengio (2010), He et al. (2015), LeCun et al. (1998, "Efficient BackProp")

### 5.03 · G.WI

- `experiments/e04_activation.toml` : relu, leaky_relu et elu avec He, tanh et sigmoid avec Xavier, 3 graines
- `runs/e04_activation/` : 15 runs
- `docs/figures/e04_curves.png`, `docs/figures/e04_confusion.png`, `docs/figures/e04_bars.png` : courbes, confusion du meilleur run, scores
- `docs/results.md` : E04 (elu, 92,39 % contre 91,36 % en validation), budget des balayages dans le protocole
- `docs/decisions.md` : D19 ; D20 (écart : balayages de E05 à E09 sur un quart du train, référence finale confirmée sur tout le train)
- `configs/reference.conf` : couches cachées en elu
- Source : Clevert, Unterthiner et Hochreiter (2016), ELU ; Maas, Hannun et Ng (2013), leaky ReLU

### 5.04 · G.WI

- `experiments/e05a_batch.toml`, `experiments/e05b_optimizer.toml`, `experiments/e05c_lr.toml`, `experiments/e05d_schedule.toml`, `experiments/e05e_online.toml` : taille de lot, optimiseur, taux d'apprentissage, calendrier, lots de 1 (écart : 5 fichiers chaînés, une variable à la fois)
- `runs/e05a_batch/`, `runs/e05b_optimizer/`, `runs/e05c_lr/`, `runs/e05d_schedule/`, `runs/e05e_online/` : 18, 12, 9, 12 et 12 runs
- `docs/figures/e05a_*.png` à `docs/figures/e05e_*.png` : courbes, confusion du meilleur run, scores
- `docs/results.md` : E05 (aucun changement : Adam à 0,001, lots de 256, plateau)
- `configs/reference.conf` : calendrier écrit `{ type = "plateau" }`, mêmes réglages par défaut, pour que E05d puisse passer à un calendrier sans `factor` ni `patience`
- `tools/bench/run.py` : une variante peut changer `experiment.train_fraction` et `experiment.max_epochs` (écart : fichier en plus, pour E05e et E07b)
- `tests/tools/test_run.py` : réglages par variante, réglages invalides
- `tools/bench/plot.py` : 8 couleurs distinctes pour les courbes (écart : fichier en plus, E05a a 6 variantes et E09 en a 8)
- `README.md` : réglages par variante
- Source : Kingma et Ba (2015), Adam ; Sutskever et al. (2013), momentum et Nesterov ; Bottou (2010), "Large-scale machine learning with stochastic gradient descent" ; Loshchilov et Hutter (2017), cosine

### 5.05 · G.WI

- `analyzer/data.py` : `resample = "oversample"`, copies tirées avec la graine de l'entraînement jusqu'à la taille de la plus grande classe du schéma, après l'augmentation et avant l'encodage, plateaux d'origine en premier dans leur ordre
- `tests/analyzer/test_data.py` : chaque classe complétée, ordre d'origine gardé, même graine même résultat, classes comptées selon le schéma, augmentation avant le sur-échantillonnage, validation intacte
- `experiments/e06_imbalance.toml` : none, balanced, oversample, sur un quart du train, 3 graines
- `runs/e06_imbalance/` : 9 runs
- `docs/figures/e06_curves.png`, `docs/figures/e06_confusion.png`, `docs/figures/e06_bars.png` : courbes, confusion du meilleur run, scores
- `docs/results.md` : E06 (oversample, 83,49 % contre 82,96 % en validation)
- `docs/decisions.md` : D22
- `configs/reference.conf` : `resample = "oversample"`
- Source : Buda, Maki et Mazurowski (2018), "A systematic study of the class imbalance problem in convolutional neural networks" ; King et Zeng (2001) pour les poids inverses des effectifs

### 5.06 · G.WI

- `experiments/e07a_regularization.toml` : none, l2, dropout, early_stopping, dropout_early_stopping, all, sur un quart du train, 3 graines
- `experiments/e07b_train_size.toml` : 10, 25, 50 et 100 % du train (écart : `experiment.train_fraction` par variante)
- `experiments/e07c_full_check.toml` : elu, oversample, l2, both, sur tout le train (écart : expérience en plus, garde-fou de D20)
- `runs/e07a_regularization/`, `runs/e07b_train_size/`, `runs/e07c_full_check/` : 18, 12 et 12 runs, sur GPU
- `docs/figures/e07a_*.png`, `docs/figures/e07b_*.png` (dont `e07b_scaling.png`, exactitude et temps selon la taille du train), `docs/figures/e07c_*.png`
- `docs/results.md` : E07 (régularisation, courbe selon la taille du train, vérification sur tout le train), protocole et index à jour
- `docs/decisions.md` : D23, D24 (retour à elu seul, annule D22 et D23 ; fin des balayages sur un quart du train)
- `configs/reference.conf` : ni sur-échantillonnage ni L2, comme après E04
- `experiments/e08_symmetry.toml`, `experiments/e09_capacity.toml`, `experiments/e10_mc.toml` : sur tout le train, E10 lit les runs de E09
- Source : Krogh et Hertz (1992), décroissance des poids ; Srivastava et al. (2014), dropout ; Prechelt (1998), arrêt anticipé

### 5.07 · G.WI

- `analyzer/augment.py` : `mirror` (colonnes a et h échangées, droits de roque retirés, prise en passant suivie) et `color_swap` (plateau retourné et couleur du libellé échangée), registre de transformations, `augment` (chaque transformation ajoute la copie transformée de tout ce qui précède)
- `analyzer/data.py` : augmentations branchées avant le sur-échantillonnage et l'encodage, seulement à l'entraînement
- `tools/data/check_augment.py` : libellé de chaque plateau transformé recalculé avec python-chess sur les 9 fichiers du dataset, en parallèle, code 84 si un libellé change
- `tests/analyzer/test_augment.py` : transformations sur des positions connues, libellés vérifiés par python-chess sur un échantillon de 1 plateau sur 500, `color_swap` identique au plateau d'origine avec `canonical768`
- `tests/tools/test_cache.py` : l'augmentation inconnue de l'exemple passe de `mirror` à `rotate` (écart : fichier en plus)
- `runs/e08_symmetry/check_augment.json` : 723 019 plateaux par transformation, 0 libellé changé
- `experiments/e08_symmetry.toml` : none et mirror sur tout le train, 3 graines (écart : color_swap non mesuré, même entrée que le plateau d'origine avec `canonical768`)
- `runs/e08_symmetry/` : 6 runs, sur GPU
- `docs/figures/e08_curves.png`, `docs/figures/e08_confusion.png`, `docs/figures/e08_bars.png` : courbes, confusion du meilleur run, scores
- `docs/results.md` : E08 (miroir, 95,13 % contre 92,39 % en validation)
- `docs/decisions.md` : D25
- `configs/reference.conf` : `augment = ["mirror"]`
- `my_torch_network.nn` : livraison intermédiaire du run mirror de la graine 1 (95,24 % en validation, entraîné sur GPU, chargé et évalué avec numpy seul), sortie de l'exemple `full` du sujet, `make check-dump` vert dans l'image Epitech (Python 3.14, numpy 2.3.5)
- `README.md` : commande `tools.data.check_augment`, provenance du réseau livré
- Source : python-chess 1.11.2 (`Board.is_check`, `is_checkmate`) ; Shorten et Khoshgoftaar (2019), "A survey on image data augmentation for deep learning"

### 5.08 · G.WI

- `experiments/e09_capacity.toml` : 1x128, 1x512, 512-256 (référence), 2x512, 2x1024, 4x512, sur tout le train avec le miroir, 3 graines (écart : 3x1024 et 4x1024 non mesurés, environ 1 h 30 de calcul en plus pour des réseaux déjà sans gain à 2x1024)
- `runs/e09_capacity/` : 18 runs, sur GPU
- `docs/figures/e09_scaling.png` (exactitude et temps selon le nombre de paramètres), `docs/figures/e09_curves.png`, `docs/figures/e09_confusion.png`, `docs/figures/e09_bars.png`
- `docs/results.md` : E09 (aucun changement, référence 512-256)
- `docs/decisions.md` : D26 (bornes de la Partie 6)
- `tools/bench/plot.py` : `--scaling params|train_size` (écart : fichier en plus, aussi utilisé par E07b)
- `README.md` : option `--scaling`
- Source : Goodfellow, Bengio et Courville, "Deep Learning" (2016), section 6.4 (profondeur et largeur)

### 5.09 · G.WI

- `tools/bench/mc.py` : évaluation sans réentraînement des runs d'une variante en prédiction classique et en moyenne de N passes MC dropout (même graine que l'analyzer), incertitude par groupes de même taille, `mc.json`, tableaux markdown, figures (écart : fichier en plus)
- `tests/tools/test_mc.py` : mêmes libellés que l'analyzer avec `mc_samples`, groupes de même taille malgré les égalités, tableaux, figures, expériences invalides (écart : fichier en plus)
- `experiments/e10_mc.toml` : runs de la référence de E09, 0, 1, 10 et 30 passes, 10 groupes (écart : fichier lu par `tools/bench/mc.py`)
- `runs/e10_mc/` : 3 évaluations
- `docs/figures/e10_mc.png`, `docs/figures/e10_uncertainty.png` : exactitude et temps selon le nombre de passes, taux d'erreur par groupe d'incertitude
- `docs/results.md` : E10 (pas de gain à la prédiction, incertitude qui signale les erreurs)
- `README.md` : commande `tools.bench.mc`
- Source : Gal et Ghahramani (2016), "Dropout as a Bayesian approximation"

### 6.01 · G.WI

- `tools/hpo/__init__.py`
- `tools/hpo/space.py` : paramètres uniformes (avec ou sans pas), log-uniformes et catégoriels, tirage et projection dans les bornes, gabarit MLP (profondeur, largeur de la première couche, rétrécissement de couche en couche avec un plancher, dropout après la première couche), config d'un essai construite à partir de la référence
- `tools/hpo/trial.py` : lecture d'un fichier de recherche, `run_trial` (un essai est un run de `tools.bench.run`, budget borné, noté en validation), `Runner` (essais en parallèle, journal `trials.jsonl`, reprise d'une recherche interrompue), tableau markdown des essais, ligne de commande commune aux deux méthodes (écart : contrat de `run_trial` étendu par les arguments nommés `search`, `name`, `runs_dir`, `backend_name`, `splits_dir` et `cache_dir`)
- `experiments/hpo_space.toml` : espace de D26, gabarit retenu, budget d'un essai (tout le train, 20 époques au plus, même graine d'entraînement pour tous), 32 essais par méthode, réglages des deux méthodes
- `tests/tools/test_space.py` : distributions des tirages, grille, projection, reproductibilité, largeurs du gabarit, référence comprise dans l'espace, espaces invalides
- `tests/tools/test_trial.py` : essai réel sur un petit split, reprise du journal, parallèle identique au séquentiel, fichier du dépôt conforme à D26 (écart : fichier en plus)
- Source : Bergstra et Bengio (2012), "Random search for hyper-parameter optimization" (tirage logarithmique des grandeurs d'échelle)

### 6.02 · G.WI

- `tools/hpo/random_search.py` : essais tirés d'avance avec leur graine, puis entraînés en parallèle
- `tools/hpo/plot.py` : exactitude de chaque essai et meilleure jusqu'ici, exactitude selon chaque paramètre avec corrélation de rang, comparaison des méthodes, tableaux (écart : fichier en plus)
- `tests/tools/test_random_search.py` : tirage reproductible, entraînement puis reprise sans réentraîner, corrélation de rang, figures et tableaux (écart : fichier en plus)
- `runs/hpo_random/` : 32 essais, sur GPU
- `docs/figures/h01_progress.png`, `docs/figures/h01_importance.png` : exactitude de chaque essai, exactitude selon chaque paramètre
- `docs/results.md` : H01 (meilleur essai 832-768-736, 96,21 % en validation en 20 époques)
- `README.md` : commandes `tools.hpo.random_search`, `tools.hpo.genetic` et `tools.hpo.plot` (écart)
- Source : Bergstra et Bengio (2012) ; Spearman (1904), "The proof and measurement of association between two things" (corrélation de rang)

### 6.03 · G.WI

- `tools/hpo/genetic.py` : population tirée au hasard, sélection par tournoi, croisement uniforme, mutation adaptée à chaque type de paramètre (pas sur la grille, échelle logarithmique, autre choix), élitisme, enfants toujours nouveaux, nombre de générations déduit du budget pour qu'il soit le même que celui de la recherche aléatoire
- `tests/tools/test_genetic.py` : réglages invalides et budget inégal refusés, tournoi, croisement, mutations dans les bornes, taux de mutation, nouveauté des enfants, élitisme, générations conformes au budget, reprise du journal sans réentraîner
- `runs/hpo_genetic/` : 32 essais (8 puis 6 générations de 4 enfants), sur GPU
- `docs/figures/h02_progress.png`, `docs/figures/h02_importance.png` : exactitude de chaque essai par génération, exactitude selon chaque paramètre
- `docs/results.md` : H02 (meilleur essai 4 x 480, 96,14 % en validation en 20 époques, au niveau de la recherche aléatoire)
- Source : Goldberg (1989), "Genetic Algorithms in Search, Optimization, and Machine Learning" (sélection par tournoi, élitisme) ; Syswerda (1989), "Uniform crossover in genetic algorithms"

### 6.04 · G.WI

- `docs/figures/h03_compare.png` : meilleure exactitude selon le nombre d'essais, recherche aléatoire contre algorithme génétique
- `experiments/h03_final.toml` : meilleur essai de chaque méthode (t11 et g5_02) réentraîné tel quel sur 3 graines, jusqu'à 80 époques, avec la référence au même budget comme témoin (écart : fichier en plus, deux configurations au lieu d'une, les deux meilleurs essais étant à égalité)
- `runs/h03_final/` : 9 runs, sur GPU (écart : dossier en plus)
- `docs/figures/h03_curves.png`, `docs/figures/h03_confusion.png`, `docs/figures/h03_bars.png` : courbes, confusion du meilleur run, scores
- `docs/results.md` : H03 (96,45 ± 0,10 % pour g5_02 et 96,52 ± 0,20 % pour t11 contre 95,14 ± 0,14 % pour la référence ; les trois quarts des erreurs restantes confondent échec et mat), index H01 à H03
- `configs/final.conf` : configuration de g5_02 (4 couches de 480, lots de 128, jusqu'à 80 époques)
- `docs/decisions.md` : D27 (configuration finale), D28 (Partie 7 non lancée)

### 8.01 · L.BA

- `experiments/f01_final.toml` : configuration finale (D27) sur tout le train, 3 graines, notée sur la validation et sur le test ; configs résolues identiques à celles des runs g5_02 de H03 (écart : fichier en plus, run nommé `runs/f01_final/` au lieu de `runs/final/` pour suivre les autres runs et donner le préfixe `f01` aux figures)
- `runs/f01_final/` : 3 runs, sur GPU ; configs, historiques et métriques de validation identiques à ceux des runs g5_02 de H03
- `my_torch_network.nn` : run de la graine 2 (96,52 % en validation, 96,47 % en test, 4,3 Mo, entraîné sur GPU, mêmes 96,52 % avec numpy seul) ; sortie de l'exemple `full` du sujet sur ses 5 plateaux, `make check-dump` vert dans l'image Epitech (Python 3.14, numpy 2.3.5)
- `docs/figures/f01_curves.png`, `docs/figures/f01_confusion.png`, `docs/figures/f01_bars.png` : courbes, confusion du run livré, scores
- `docs/results.md` : F01 (96,45 ± 0,10 % en validation, 96,40 ± 0,06 % en test), index

### 8.02 · L.BA

- `README.md` : installation, usage, réseau livré (configuration finale), reproduction de A à Z avec `experiments/f01_final.toml`, résumé des benchmarks avec figures, liens vers les nouveaux documents
- `docs/architecture.md` : couches du dépôt et règles d'import, module, registres, analyzer, flux, données et expériences, moteur GPU
- `docs/formats.md` : formats `.conf`, `.nn` et du fichier de positions, générateur

### 8.03 · L.BA

- `docs/defense.md` : chaque réglage du réseau final relié à son expérience ou sa décision, méthodes d'analyse et d'optimisation, démonstration sur CPU (générer, entraîner, prédire, erreurs, courbes, dump), questions probables

### 9.01 · G.WI

- `experiments/e11_loss.toml` : erreur quadratique et lissage des libellés de 0,1 sur la configuration finale de D27, 3 graines, tout le train ; l'entropie croisée seule reprend les runs de F01 (écart : l'id E11, prévu pour les convolutions de 7.02, est repris puisque la Partie 7 n'est pas lancée)
- `runs/e11_loss/` : 6 runs, sur GPU
- `docs/figures/e11_curves.png`, `docs/figures/e11_confusion.png`, `docs/figures/e11_bars.png` : courbes, confusion du meilleur run, scores
- `my_torch/config.py` : `class_weights = "none"` est retiré avant de vérifier la perte, comme à l'entraînement, pour qu'une perte sans poids de classe comme l'erreur quadratique soit acceptée (écart : fichier en plus)
- `tests/my_torch/test_config.py` : erreur quadratique acceptée avec `class_weights = "none"`, refusée avec `"balanced"` (écart : fichier en plus)
- `docs/results.md` : E11 (lissage 96,75 ± 0,13 %, erreur quadratique 95,82 ± 0,24 %, contre 96,45 ± 0,10 % pour l'entropie croisée seule), index
- `docs/decisions.md` : D29 (lissage des libellés de 0,1)
- `configs/f01_final.conf` : configuration de D27 figée, base de F01 et E11 ; `experiments/f01_final.toml` part de ce fichier, ses configs rejouées sont identiques à celles de `runs/f01_final/` (écart : fichier en plus)
- `configs/final.conf` : lissage des libellés de 0,1 (D29)
- `docs/defense.md` : perte et lissage reliés à E11, réglages gardés sans mesure (écart)
- Source : Szegedy et al. (2016), "Rethinking the Inception Architecture for Computer Vision" (lissage des libellés) ; Golik, Doetsch et Ney (2013), "Cross-entropy vs. squared error training: a theoretical and experimental comparison"

### 9.02 · G.WI

- `my_torch/checkpoint.py` : fichier de checkpoint (archive numpy lue sans pickle, en-tête JSON versionné, écrit à côté puis renommé)
- `my_torch/trainer.py` : avec un checkpoint, `fit` sauve après chaque époque l'état complet de l'entraînement (poids, meilleurs poids et état de l'arrêt anticipé, état de l'optimiseur, générateurs aléatoires, historique) et reprend un fichier existant ; un checkpoint d'une autre config ou d'un autre réseau est refusé (écart : contrat de `fit` étendu par l'argument nommé `checkpoint`)
- `my_torch/optimizers/base.py` : lecture et restauration de l'état de l'optimiseur
- `my_torch/layers/base.py`, `my_torch/layers/dropout.py`, `my_torch/network.py` : état du générateur des masques de dropout
- `my_torch/defaults.py` : version du format de checkpoint
- `analyzer/training.py` : `train_network` transmet le checkpoint (écart : contrat étendu)
- `tools/bench/run.py` : checkpoint dans le dossier de chaque run, supprimé une fois le run écrit ; `--resume` garde les runs finis (refusés s'ils viennent d'une autre config) et reprend les runs interrompus, temps des époques déjà faites compris (écart : contrat de `run_experiment` étendu)
- `tests/my_torch/test_checkpoint.py`, `tests/my_torch/test_trainer.py`, `tests/my_torch/test_optimizers.py`, `tests/my_torch/test_dropout.py`, `tests/tools/test_run.py` : reprise après une coupure à la 1re, 4e ou 7e époque identique au bit près à un entraînement sans coupure, checkpoint d'un run fini non réentraîné, checkpoints étrangers ou illisibles refusés, état de l'optimiseur et du dropout, `--resume` du lanceur
- `.gitignore` : checkpoints non versionnés
- `README.md`, `docs/formats.md`, `docs/architecture.md`, `docs/results.md` : option `--resume`, format du checkpoint
- Vérification : sur GPU, un run de la configuration finale coupé à la 3e époque puis repris retrouve les métriques, l'historique et les poids du run sans coupure

### 9.03 · G.WI

- `experiments/f02_final.toml` : configuration finale avec le lissage (D29) sur tout le train, 3 graines, notée sur la validation et sur le test ; configs résolues identiques à celles des runs du lissage de E11
- `runs/f02_final/` : 3 runs, sur GPU, avec checkpoints ; configs, historiques et métriques de validation identiques à ceux des runs du lissage de E11
- `my_torch_network.nn` : run de la graine 3 (96,87 % en validation, 96,85 % en test, 4,3 Mo, entraîné sur GPU, mêmes scores avec numpy seul) ; sortie de l'exemple `full` du sujet sur ses 5 plateaux, `make check-dump` vert dans l'image Epitech (Python 3.14, numpy 2.3.5)
- `docs/figures/f02_curves.png`, `docs/figures/f02_confusion.png`, `docs/figures/f02_bars.png` : courbes, confusion du run livré, scores
- `docs/results.md` : F02 (96,75 ± 0,13 % en validation, 96,70 ± 0,16 % en test), index, F01 remplacé ; en tête, guide de lecture, vocabulaire et ce qui se rejoue à l'identique (écart)
- `README.md` : réseau livré, reproduction de A à Z avec `experiments/f02_final.toml`, résumé des benchmarks (E11, F02), commandes de `tools.data`, démarrage rapide (exemple du sujet avec sa sortie, convention de couleur, positions pour essayer, sortie de `--train`, lancement sans `make`) et ordre de lecture des documents (écart)
- `docs/defense.md` : réseau livré, jalons du test, époques, questions probables
- `docs/architecture.md`, `docs/formats.md`, `docs/roadmap.md` : rôle de chaque outil, liste des configs, perte de validation, état des Parties 7 et 9 ; dans `docs/formats.md`, l'exemple de fichier de positions portait `Checkmate White` au lieu de `Checkmate Black`, corrigé avec la convention de couleur du dataset (écart)

### 9.04 · L.BA

- `bonus/web/js/network.js` : lecture du format `.nn`, passage avant (dense, activations, dropout, softmax), FEN, encodage `canonical768` et libellés `canonical3` en JavaScript, sans dépendance
- `bonus/web/index.html`, `bonus/web/style.css`, `bonus/web/js/main.js`, `bonus/web/js/analyze.js`, `bonus/web/js/thinker.js`, `bonus/web/js/mistakes.js`, `bonus/web/js/journey.js` : démo en trois onglets (analyse avec jauge de confiance en direct et verdict de chess.js, erreurs du réseau, progression interactive), thèmes clair et sombre, avertissement si les données générées décrivent un autre réseau
- `bonus/web/config.json` : chemins, bibliothèques en versions fixes, nombre de passes, exemples
- `bonus/visuals/parity.py`, `bonus/tests/parity.test.mjs` : parité entre la page et `my_torch_analyzer --predict` sur 200 positions de validation
- `bonus/Makefile`, `bonus/config.toml`, `bonus/visuals/settings.py`, `bonus/.gitignore` : cibles `serve`, `figures`, `test`, `lint`, réglages des outils du bonus
- `docs/bonus.md` : lancement, fonctionnement, constats et licences
- Écart : les commits de 9.04 à 9.06 poussés avant F02 portent `[9.01-9.03]`, numéros pris en parallèle par E11, les checkpoints et F02

### 9.05 · L.BA

- `bonus/visuals/progression.py` : escalier de l'exactitude en validation à chaque décision retenue, lu dans `runs/`, points de test, expériences sans gain en note ; `bonus/figures/progression.png` et `bonus/web/data/progression.json`
- `bonus/config.toml` : étapes E01, E02, E04, E08, H03 et E11 (runs de F02, qui rejouent ceux du lissage)
- `bonus/tests/test_progression.py`, `bonus/tests/test_settings.py` : lecture des runs, scores de test, réglages invalides

### 9.06 · L.BA

- `bonus/visuals/mistakes.py`, `bonus/visuals/board.py` : erreurs du réseau livré sur la validation, avec 30 passes de MC dropout par erreur ; `bonus/web/data/mistakes.json` et `bonus/figures/mistakes.png` (erreurs les plus sûres des trois confusions les plus fréquentes)
- `bonus/tests/test_mistakes.py` : votes du MC dropout, choix des erreurs montrées, dessin des plateaux
- Constat sur F02 : 2 238 erreurs sur 71 554 positions, 77 % confondent un échec et un mat de la même couleur, 23 % gardent la même réponse sur les 30 passes

