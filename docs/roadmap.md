# Feuille de route

Vue d'ensemble du projet. Le détail des tâches est dans le plan ; ici on garde le fil : où on va, dans quel ordre, et pourquoi cet ordre.

## Objectif

Livrer un réseau de neurones écrit par nous qui lit une position d'échecs et dit si un camp est en échec, s'il est mat, ou s'il ne se passe rien. Chaque choix doit pouvoir se justifier par une mesure. Les dépôts publics d'autres équipes sur ce sujet annoncent 85 à 92 % d'exactitude en 5 classes. On vise mieux, chiffres à l'appui.

## Les étapes

### 0. Cadrage

Sujet lu, dataset analysé, grandes décisions prises, documentation en place.

### 1. Socle

On pose un dépôt propre et conforme au sujet avant toute logique : Makefile, exécutables, gestion des erreurs, dataset versionné, vérification dans l'image de test Epitech. Le but est de ne plus jamais se demander si le rendu passe l'autograder.

### 2. Échecs et données | 3. Module de réseau de neurones

Ces deux parties sont indépendantes et peuvent avancer en parallèle, une par personne.

- **Échecs et données** : lire les FEN, encoder un plateau en vecteur, définir les sorties, figer un découpage train / validation / test sans fuite, et analyser le dataset de façon reproductible.
- **Module NN** : couches, activations, pertes, optimiseurs, dropout, sauvegarde et chargement, fichiers de config et générateur. Chaque brique est validée par un contrôle de gradient numérique.

### 4. Entraînement et premier livrable

On branche tout : boucle d'entraînement avec arrêt anticipé, `--train`, `--predict`, lanceur d'expériences en parallèle, graphes et rapports. L'étape se termine par un premier réseau poussé et vérifié sur l'image de test.

> **Jalon : rendu sûr.** Dès la fin de cette étape, le dépôt contient un réseau fonctionnel. Tout ce qui suit l'améliore sans jamais le casser.

### 5. Expériences

On améliore le réseau une variable à la fois et on garde une trace chiffrée et visuelle de tout :
- sortie en 5 classes contre plateau canonicalisé ;
- initialisation des poids, activations ;
- optimiseurs, taille de lot, taux d'apprentissage ;
- déséquilibre des classes ;
- surapprentissage et régularisation ;
- augmentation par symétrie ;
- taille du réseau ;
- MC dropout.

Chaque victoire devient la nouvelle référence.

### 6. Recherche d'hyperparamètres

Une fois l'espace de recherche borné par les expériences, on laisse chercher deux méthodes : une recherche aléatoire et un algorithme génétique, avec le même budget. On les compare, et on retient la meilleure configuration.

> **Porte de décision : convolutions ?** Selon où se concentrent les erreurs restantes, on décide ici, chiffres en main, si l'étape 7 vaut son coût.

### 7. Convolutions (si la porte s'ouvre)

Couche convolutive et encodage du plateau en image 8 x 8, comparés au meilleur réseau dense.

État : non lancée (D28). La configuration retenue gagnait déjà 1,3 point, pour un coût de calcul bien plus élevé et un gain incertain.

### 8. Finalisation

Entraînement final, unique évaluation sur le jeu de test, réseau livré. Documentation complète : README, formats, architecture, benchmarks. Préparation de la soutenance : chaque hyperparamètre est relié à l'expérience qui le justifie.

### 9. Extensions (si le temps le permet)

Fait après la finalisation :
- fonction de perte (E11) : l'entropie croisée bat l'erreur quadratique, et le lissage des libellés, adopté (D29), gagne encore 0,3 point ;
- checkpoints : chaque run sauve son état à chaque époque, et un run interrompu reprend au bit près ;
- réseau final réentraîné avec le lissage (F02) ;
- démo dans le navigateur, figure de progression et galerie d'erreurs (D30, `docs/bonus.md`).

Pistes encore ouvertes :
- pat (bonus du sujet, il faut générer les données) ;
- IA d'échecs complète ;
- améliorations du module (normalisation par lot, ensembles de réseaux).

Tout ce qui changerait la sortie notée vit dans `bonus/`.

## Ce qui rend l'enchaînement sans retour arrière

- Le fichier réseau porte avec lui son encodage, son schéma de sortie et sa config d'entraînement. Changer de variante est un réglage, pas une réécriture.
- Le découpage des données est figé une fois pour toutes. Tous les résultats sont donc comparables entre eux.
- Les outils de mesure (rapports, graphes, exécution parallèle) existent avant la première expérience.
- Un réseau valide est livré dès l'étape 4.
