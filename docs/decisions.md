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

## D18 · Plateau vu du camp qui a le trait, 3 états

- Décision : la référence encode le plateau vu du camp qui a le trait (`canonical768`) et prédit `Nothing`, `Check` ou `Checkmate` (`canonical3`). La couleur du libellé complet est celle du camp qui n'a pas le trait. L'analyzer écrit toujours les 5 libellés complets.
- Pourquoi : un échec ou un mat ne s'apprend qu'une fois au lieu d'une fois par couleur, avec deux fois plus d'exemples par motif. La couleur décodée est exacte par les règles du jeu (seul le camp qui a le trait peut être en échec).
- Preuve : E02 (91,36 % contre 85,90 % en validation sur 3 graines, gain dans chaque classe et chaque tranche).
- Conséquence : `configs/reference.conf` passe en `canonical768` + `canonical3`, ce qui tranche D03. La référence de E01, dont vient le réseau livré, est figée dans `configs/e01_reference.conf` : E01 et E02 partent de ce fichier et se rejouent à l'identique. Le réseau livré suivra à la fin de la Partie 5, avec la référence finale.

## D19 · Activation elu

- Décision : les couches cachées de la référence passent de relu à elu (alpha 1, initialisation He normale par défaut).
- Pourquoi : elu surapprend moins vite que relu : sa perte de validation continue de baisser bien après le moment où celle de relu remonte. Le gain dépasse 4 écarts types et touche toutes les classes et toutes les tranches.
- Preuve : E04 (92,39 % contre 91,36 % en validation sur 3 graines).
- Conséquence : un entraînement de la référence dure environ 31 époques au lieu de 14, plus du double du temps, d'où D20 pour la suite de la Partie 5.

## D20 · Balayages de la Partie 5 sur un quart du train

- Décision : de E05 à E09, chaque variante est entraînée sur le même sous-ensemble stratifié de 25 % du train (`train_fraction = 0.25`), avec 3 graines et la référence relancée au même budget. Exceptions : E05e (lots de 1, sur 5 % du train), E07b (courbe de 10 à 100 %) et E08 (symétrie, sur tout le train). La référence retenue à la fin est entraînée sur tout le train (E09b) : son meilleur run en validation est livré et sert à E10.
- Pourquoi : avec elu (D19), toute la grille sur le train complet représentait environ 20 h de calcul sur le poste, contre environ 8 h ainsi. Deux variantes entraînées au même budget restent comparables entre elles.
- Limites : les exactitudes de E05 à E09 ne se comparent pas à celles de E01 à E04, seuls les écarts entre variantes comptent. Un écart mesuré sur un quart des données peut changer avec 4 fois plus de données, surtout pour la capacité (un gros réseau surapprend plus vite) et l'augmentation (plus utile quand les données manquent). E08 tourne donc sur tout le train, et E09b vérifie la référence finale.
- Garde-fou : sur un quart du train, le réseau surapprend nettement plus (autour de 83 % en validation contre 92 % sur tout le train), ce qui peut favoriser les réglages qui freinent l'apprentissage. E09b compare donc la référence finale, entraînée sur tout le train, à elu de E04 (même budget complet) ; si elle ne fait pas mieux, la meilleure des deux est gardée et livrée.
- Conséquence : chaque fichier d'expérience concerné porte `train_fraction` et renvoie à D20 en commentaire.

## D21 · Moteur GPU optionnel (CuPy) pour entraîner

- Décision : `my_torch` peut calculer avec CuPy sur un GPU NVIDIA, en option. numpy reste le moteur par défaut, et le seul de l'analyzer, du générateur et du réseau livré. Le moteur se choisit par `my_torch.backend.use`, que seuls les outils d'expérience appellent (`tools.bench.run --backend cupy`, ou `experiment.backend` dans une variante). Seul `my_torch/backend.py` importe `cupy`, et seulement à la demande (vérifié par le test des couches). CuPy s'installe à part avec `requirements-gpu.txt`.
- Pourquoi : le sujet interdit les bibliothèques de réseaux de neurones, pas les bibliothèques de tableaux. CuPy reprend l'interface de numpy, sans couche, sans dérivation automatique ni optimiseur : tout reste écrit à la main. Le sujet cite d'ailleurs le calcul sur GPU parmi les pistes pour aller plus loin. Sur le poste (RTX 3080), une époque de la référence passe de 10,3 s à 3,0 s.
- Garanties : un réseau garde le moteur avec lequel il a été construit. Les données restent sur l'hôte et les masques de dropout y sont tirés, donc une graine donne les mêmes tirages avec les deux moteurs. Prédictions, poids et sauvegarde reviennent en numpy, et le format `.nn` ne change pas : un réseau entraîné sur GPU se charge et prédit sans CuPy.
- Preuve : B02 (mêmes scores et mêmes matrices de confusion sur les 3 graines, 3,4 fois plus rapide par époque).
- Conséquence : assouplit D01 et D02 pour l'entraînement seulement ; l'image Epitech et `make check-dump` ne changent pas. Pour des lots de 1, le GPU n'apporte rien (chaque pas lance des dizaines de petits calculs) : E05e reste sur CPU.

## D22 · Sur-échantillonnage des classes rares

- Décision : l'entraînement de la référence sur-échantillonne les classes rares (`metadata.resample = "oversample"`) : chaque classe du schéma de sortie reçoit des copies tirées au hasard de ses propres plateaux, avec la graine de l'entraînement, jusqu'à la taille de la plus grande. La validation, le test et la prédiction ne changent pas.
- Pourquoi : les mats sont la classe la plus rare (24 %) et celle qu'il coûte le plus de manquer. Les recopier les fait voir plus souvent sans changer la taille des pas, alors que des poids de classe grossissent les pas faits sur les exemples rares et rendent l'entraînement instable.
- Preuve : E06 (83,49 % contre 82,96 % en validation sur un quart du train, F1 des mats + 1,7 et + 1,9 point).
- Conséquence : une époque compte 25 % de plateaux en plus, donc 25 % de temps en plus. La référence finale le confirme sur tout le train (E09b, garde-fou de D20).

## D23 · L2 sur les poids (sur un quart du train)

- Décision : la référence ajoute une décroissance des poids (L2) de 1e-4 à Adam, biais exclus, et garde dropout et arrêt anticipé.
- Pourquoi : sur un quart du train, le réseau surapprend ; L2 retient la perte de validation, l'entraînement va jusqu'au bout et l'écart final entre entraînement et validation est le plus petit.
- Preuve : E07a (84,99 % contre 83,49 % en validation sur un quart du train).
- Conséquence : annulée par D24 après la vérification sur tout le train (E07c).

## D24 · Retour à elu seul, fin des balayages sur un quart du train

- Décision : la référence revient à elu sans sur-échantillonnage ni L2, la configuration de E04, ce qui annule D22 et D23. E08 et E09 tournent sur tout le train, sur GPU (D21). E09b n'a plus lieu d'être : le meilleur run en validation de la variante retenue dans E09 est livré, et ses runs servent à E10. Cela révise D20.
- Pourquoi : sur tout le train, L2 freine l'apprentissage (2 points de moins en validation, le réseau sous-apprend) et le sur-échantillonnage n'apporte rien. Les gains de E06 et E07a venaient du régime à un quart du train, où le réseau surapprend nettement. Le GPU rend le train complet abordable : un run de la référence prend environ 9 min au lieu de 23 sur CPU.
- Preuve : E07c (en validation sur tout le train : elu 92,39 %, avec sur-échantillonnage 92,15 %, avec L2 90,39 %, les deux 90,63 %).
- Conséquence : les décisions sans changement de E03 et E05 restent valables, puisqu'elles gardent la configuration de départ, mais elles ont été prises sur un quart du train pour E05 ; la recherche d'hyperparamètres de la Partie 6 pourra les revoir sur tout le train. Le garde-fou de D20 a joué son rôle.

## D25 · Augmentation par miroir

- Décision : l'entraînement de la référence ajoute chaque plateau du train avec les colonnes a et h échangées (`metadata.augment = ["mirror"]`). La validation, le test et la prédiction ne changent pas.
- Pourquoi : l'état d'échec ne dépend pas de la colonne, et le réseau manque de données (E07b). Chaque plateau en miroir est une position nouvelle au libellé exact, vérifié par python-chess sur tout le dataset.
- Preuve : E08 (95,13 % contre 92,39 % en validation sur tout le train, 3 graines).
- Conséquence : une époque prend deux fois plus de temps. Le réseau atteint le plafond de 40 époques avant que sa perte de validation ne remonte : plus d'époques est une piste pour la Partie 6.

## D26 · Bornes de la recherche d'hyperparamètres

- Décision : la recherche de la Partie 6 explore 2 à 4 couches cachées de 256 à 1024 neurones, elu, un dropout de 0 à 0,3, un taux d'Adam de 0,0005 à 0,003, des lots de 128 à 512, une décroissance des poids de 0 à 1e-5, et jusqu'à 80 époques, avec le miroir, sur tout le train.
- Pourquoi : une seule couche cachée perd 6 points et plus de 1,2 million de paramètres n'apporte rien de mesurable (E09) ; les taux de 0,001 à 0,003 sont au même niveau (E05c) ; les lots de 128 à 512 aussi (E05a) ; une décroissance de 1e-4 freine l'apprentissage sur tout le train (E07c) ; la référence atteint le plafond de 40 époques avec le miroir (E08, E09).
- Preuve : E05a, E05c, E07c, E08, E09.
- Conséquence : `experiments/hpo_space.toml` (6.01) reprend ces bornes.

## D27 · Configuration finale : 4 couches de 480

- Décision : `configs/final.conf` reprend l'essai g5_02 de l'algorithme génétique : 4 couches cachées elu de 480 neurones, dropout de 0,18 après la première, Adam à 0,0022 avec une décroissance des poids de 3e-6, lots de 128, jusqu'à 80 époques avec l'arrêt anticipé. Le reste ne change pas (plateau vu du camp qui a le trait, miroir, calendrier plateau). C'est la configuration du réseau final (8.01).
- Pourquoi : sur 3 graines, elle fait 96,45 ± 0,10 % en validation, contre 95,14 ± 0,14 % pour la référence au même budget. Le meilleur essai de la recherche aléatoire, t11 (96,52 ± 0,20 %), est à égalité dans le bruit avec 1,85 million de paramètres au lieu de 1,06 : à score égal, le plus petit réseau, comme en E09.
- Preuve : H01, H02, H03.
- Conséquence : `configs/reference.conf` ne change pas : il reste la base des expériences E01 à E10 et le témoin de H03.

## D28 · Pas de convolutions : la Partie 7 n'est pas lancée

- Décision : le réseau final reste un MLP (D11), et le projet passe directement à la finalisation (Partie 8).
- Pourquoi : les deux conditions prévues pour ouvrir la Partie 7 sont réunies : les trois quarts des erreurs restantes confondent un échec et un mat de la même couleur, et passer de 1,06 à 1,85 million de paramètres n'apporte plus rien (H03). Mais la configuration retenue gagne déjà 1,3 point sur la référence, et une convolution demande une couche et un encodeur nouveaux et des entraînements bien plus lents en numpy (D11), pour un gain incertain. Le temps restant va à la finalisation.
- Preuve : H03.
- Conséquence : la Partie 8 part de `configs/final.conf` (D27).

## D29 · Lissage des libellés de 0,1

- Décision : `configs/final.conf` ajoute à l'entropie croisée un lissage des libellés de 0,1 (cible de 0,933 pour la bonne classe et de 0,033 pour les autres). La configuration de D27 est figée dans `configs/f01_final.conf`, d'où partent F01 et E11. Le réseau livré est réentraîné avec la nouvelle configuration dans F02.
- Pourquoi : sur 3 graines et tout le train, le lissage fait 96,75 ± 0,13 % en validation contre 96,45 ± 0,10 % sans lissage, environ trois écarts types ; chaque graine, chaque tranche de nombre de pièces et le F1 des deux mats gagnent. Il coûte environ 40 % d'époques en plus. L'erreur quadratique perd 0,63 point : l'entropie croisée reste la perte.
- Preuve : E11.
- Conséquence : F02 remplace F01 comme réseau livré ; `configs/reference.conf` ne change pas.

## D30 · Bonus : démo dans le navigateur et visuels, dans `bonus/`

- Décision : une démo web où le réseau livré tourne en JavaScript (réponse, jauge de confiance par MC dropout qui se remplit en direct, verdict des règles, erreurs du réseau, progression du projet), une figure de progression et une galerie d'erreurs. Tout vit dans `bonus/` avec son Makefile, seule la doc est dans `docs/bonus.md`.
- Pourquoi : montrer le réseau sans rien installer et raconter les étapes chiffrées, sans toucher au périmètre noté. La page lit directement `my_torch_network.nn` pour ne jamais garder une copie périmée des poids. L'échiquier (chessboard.js) et les règles (chess.js) viennent de bibliothèques existantes plutôt que d'être recodés ; servis par un CDN, ils demandent une connexion internet. La galerie porte sur la validation : le test reste mesuré une seule fois.
- Preuve : sur 200 positions de validation, la page retrouve les probabilités de numpy à 2e-6 près et les libellés de `my_torch_analyzer --predict` (`make -C bonus test`).
- Conséquence : après un nouveau réseau, `make -C bonus figures` refait les figures et les données de la page ; une nouvelle étape de la progression s'ajoute dans `bonus/config.toml`.

