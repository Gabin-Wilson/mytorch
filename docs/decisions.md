# Décisions

Décisions de l'équipe, qui priment sur le reste de la documentation. Une entrée par décision : ce qui est décidé, pourquoi en quelques lignes, et la preuve quand il y en a une (sujet, entrée de `results.md`).

## D01 · Python et numpy

- Décision : le module `my_torch` et l'analyzer sont écrits en Python, avec numpy pour le calcul matriciel.
- Pourquoi : le sujet accepte tout langage qui fonctionne sur l'environnement de test, et interdit seulement les bibliothèques de réseaux de neurones. L'image `epitechcontent/epitest-docker` fournit Python 3.14, numpy 2.3.5 et matplotlib 3.10.7 (vérifié). numpy apporte des produits matriciels multithreadés : une époque sur 700 000 positions prend quelques secondes au lieu de plusieurs heures en Python pur. Le C++ aurait demandé d'écrire nous-mêmes un produit matriciel performant, pour un coût 2 à 3 fois plus élevé.
- Conséquence : l'environnement de dev reprend numpy 2.3.5, et `make check-dump` vérifie le rendu dans l'image officielle.

## D02 · Bibliothèques autorisées par couche

- Décision : `my_torch` et `analyzer` n'utilisent que la bibliothèque standard et numpy. matplotlib et python-chess ne sont utilisés que dans `tools/` (graphes, analyse et génération de données), jamais pour prédire.
- Pourquoi : la prédiction doit venir uniquement du réseau entraîné. python-chess sert seulement à vérifier les labels et à analyser le dataset.

## D03 · Sortie en 5 classes, canonicalisation mesurée

- Décision : le réseau livré produit les 5 libellés complets (`Nothing`, `Check White`, `Check Black`, `Checkmate White`, `Checkmate Black`), avec le trait en entrée. La variante "plateau vu du camp qui a le trait + 3 classes" est mesurée en 5.01 et adoptée seulement si les chiffres le justifient.
- Pourquoi : c'est le format du dataset et celui de l'exemple le plus complet du sujet. Dans le dataset, la couleur est toujours celle du camp qui n'a pas le trait (R00). La canonicalisation simplifie donc le problème, mais elle doit être justifiée par des chiffres.
- Conséquence : le schéma de sortie et l'encodage sont des métadonnées du fichier `.nn`, donc changer de variante ne touche pas au code.

## D04 · Un seul réseau livré

- Décision : un unique `my_torch_network.nn` à la racine, en sortie complète. Les autres réseaux restent hors de la racine et ne sont pas versionnés.
- Pourquoi : le sujet exige un réseau dont le nom commence par `my_torch_network`, évalué automatiquement, sans dire comment l'autograder choisit s'il y en a plusieurs. Les variantes `basic`, `medium` et `full` du sujet ne sont que des illustrations.

## D05 · Format `.nn` maison

- Décision : ligne magique `MYTORCH-NN 1`, puis un en-tête JSON sur une ligne (architecture, config d'entraînement, métadonnées, table des tenseurs), puis les poids en float32 binaires.
- Pourquoi : l'en-tête se lit avec `head -2`, ce qui permet de montrer le réseau en soutenance. Le format est à nous, versionné et compact. Le fichier contient tout ce qu'il faut pour reconstruire, ré-entraîner et décoder les sorties.

## D06 · Configuration en TOML, embarquée dans le réseau

- Décision : réseaux, entraînement, expériences et espaces de recherche sont décrits en TOML. Le générateur copie la config d'entraînement dans le `.nn`, et `--train` l'utilise.
- Pourquoi : TOML est lu par la bibliothèque standard (`tomllib`) et accepte les commentaires, utiles pour justifier chaque réglage. Embarquer la config permet à `--train LOADFILE CHESSFILE` de savoir comment entraîner sans option supplémentaire.

## D07 · Exécutables produits par make

- Décision : `make` copie les points d'entrée Python à la racine sous les noms `my_torch_analyzer` et `my_torch_generator` et les rend exécutables. `fclean` les supprime. Ils ne sont pas versionnés.
- Pourquoi : c'est ce que demande le sujet (compilation via Makefile avec `re`, `clean` et `fclean`, pas de binaire dans le rendu).

## D08 · Dataset versionné en archive

- Décision : le dataset fourni est versionné compressé (`datasets/dataset.tar.xz`, 11 Mo contre 42 Mo brut) et extrait par `make data` dans `data/`, qui n'est pas versionné.
- Pourquoi : le sujet exige de garder les datasets et scripts d'entraînement pour pouvoir refaire l'entraînement. L'archive donne les mêmes données aux deux développeurs et rend le split figé rejouable.

## D09 · Bonus retenus dès le départ

- Décision :
  - plusieurs courbes d'apprentissage sur un même graphe ;
  - métriques multiples (matrice de confusion, précision, rappel et F1 par classe, F1 macro) ;
  - calcul parallèle (plusieurs entraînements à la fois en multiprocessing, un thread de calcul par processus).
- Pourquoi : ces bonus coûtent peu, et `results.md` et les recherches d'hyperparamètres en ont besoin de toute façon.
- Conséquence : le pat, l'IA d'échecs complète et d'autres extensions ne sont pas exclus. L'architecture permet de les ajouter plus tard (Partie 9 de la feuille de route, code dans `bonus/`).

## D10 · Recherche d'hyperparamètres : random search puis algorithme génétique

- Décision : une recherche aléatoire sert de base de comparaison, puis un algorithme génétique (métaheuristique) tourne avec le même budget. Les deux sont comparés dans `results.md`.
- Pourquoi : le sujet pointe vers l'optimisation d'hyperparamètres et les métaheuristiques, et demande de démontrer plusieurs méthodes. La grid search n'est pas retenue : à budget égal, elle explore moins bien que la recherche aléatoire.

## D11 · Couches denses d'abord, convolutions sous condition

- Décision : tout le pipeline est construit et optimisé avec un MLP. Les convolutions (Partie 7) ne sont lancées que si les résultats de la recherche d'hyperparamètres le justifient. Cette décision est prise sur chiffres en 6.04.
- Pourquoi : un MLP couvre le problème à moindre coût. Une convolution en numpy demande plus de code à tester et des entraînements 10 à 30 fois plus lents, pour un gain incertain.

## D12 · Environnement de dev et vérification sur le dump

- Décision : on code et on teste dans un `.venv` local (Python du poste, numpy 2.3.5 comme sur le dump). Le rendu est validé par `make check-dump` dans l'image `epitechcontent/epitest-docker` (Python 3.14).
- Pourquoi : rien à installer de plus sur les postes, tests rapides, et le vrai environnement de correction reste la référence. On n'utilise aucune syntaxe propre à Python 3.13 ou 3.14.

## D13 · Ligne FEN invalide en prédiction : erreur 84

- Décision : en `--predict`, une ligne invalide arrête le programme avec un message sur la sortie d'erreur et le code 84, sans prédiction. La lecture reste tolérante sur la forme : les champs après le trait sont optionnels et les espaces multiples sont acceptés.
- Pourquoi : c'est la règle générale d'erreur du sujet. Les tests automatiques vérifient souvent qu'un fichier invalide renvoie 84.

## D14 · Sans mode, l'analyzer prédit

- Décision : `./my_torch_analyzer LOADFILE CHESSFILE`, sans `--predict` ni `--train`, lance la prédiction. `--help` (ou `-h`) s'utilise seul.
- Pourquoi : dans l'usage du sujet, le mode est entre crochets, donc optionnel. Si l'autograder appelle sans mode, on prédit au lieu de tout rater avec 84. Le risque inverse (un test qui attendrait 84 sans mode) coûte au plus un test.

## D15 · `make check-dump` exige les versions du dump

- Décision : `make check-dump` échoue si l'image ne fournit pas Python 3.14 et numpy 2.3.5. Il copie dans l'image les fichiers du rendu (suivis par git ou non ignorés), sans accès réseau. La prédiction n'est vérifiée qu'une fois `my_torch_network.nn` présent.
- Pourquoi : une copie locale de l'image peut être périmée. Celle du poste datait de 2025 et fournissait Python 3.12 et numpy 1.26, donc un check vert y aurait validé un environnement qui n'est pas celui de la correction. Sans réseau livré, une prédiction ne prouverait rien, et un faux fichier serait refusé dès que l'analyzer chargera vraiment le réseau.
- Conséquence : en cas d'échec sur les versions, lancer `docker pull epitechcontent/epitest-docker`. Si Epitech change les versions de l'image, mettre à jour D01, `requirements.txt` et le script.

## D16 · Format des champs FEN optionnels vérifié

- Décision : en plus du placement, des rois et du trait, la lecture vérifie le format des champs optionnels. Le roque vaut `-` ou des lettres parmi `KQkq`, sans doublon. La prise en passant vaut `-` ou une case de `a1` à `h8`. Les compteurs sont des entiers positifs ou nuls. Un champ absent prend sa valeur par défaut (`-`, `-`, `0`, `1`).
- Pourquoi : un champ au mauvais format signale une ligne corrompue, et D13 l'arrête en 84 au lieu de prédire sur une donnée douteuse. Le contrôle reste large : une case en passant improbable ou un compteur à 0 passe, pour ne pas refuser un fichier correct produit par un autre outil.

## D17 · Référence MLP 512/256

- Décision : la référence des expériences (`configs/reference.conf`) est un MLP 769 -> 512 relu -> dropout 0,2 -> 256 relu -> 5, entraîné avec adam (0,001), des lots de 256, un calendrier plateau et un arrêt anticipé sur la perte de validation. Son meilleur run de E01 est le premier réseau livré.
- Pourquoi : deux couches cachées donnent un premier livrable plus solide que l'exemple à une couche du plan, pour un coût encore faible (527 000 paramètres, 34 s par époque avec un fil). Chaque réglage sera remis en cause une variable à la fois dans la Partie 5.
- Preuve : E01 (85,9 % en validation, 85,6 % en test sur 3 graines).
- Conséquence : la référence change dès qu'une expérience de la Partie 5 gagne, et le réseau livré avec elle.

