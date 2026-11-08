# Bonus

Tout ce qui suit vit dans `bonus/` et sort du périmètre noté : ni l'analyzer, ni le générateur, ni `my_torch_network.nn` ne changent à cause d'un bonus. Les outils du bonus lisent seulement le réseau livré, `runs/` et le découpage de `data/splits/`.

## Lancer

- `make -C bonus serve` sert le dépôt en local, puis la démo s'ouvre sur `http://127.0.0.1:8000/bonus/web/` (hôte et port réglables : `make -C bonus serve PORT=9000`). Les bibliothèques de la page viennent d'un CDN : il faut une connexion internet.
- `make -C bonus figures` refait les deux figures et les données de la page à partir de `runs/` et du réseau livré.
- `make -C bonus test` lance les tests Python du bonus, puis le test de parité entre la page et `my_torch_analyzer`.
- `make -C bonus lint` vérifie le code Python du bonus avec ruff.
- Les réglages (chemins, nombre de passes, étapes de la figure) sont dans `bonus/config.toml` et `bonus/web/config.json`.

## Démo dans le navigateur

- La page lit directement `my_torch_network.nn` : en-tête JSON puis poids en float32. Le passage avant (couches denses, elu, softmax), le découpage de la FEN, l'encodage `canonical768` et les libellés `canonical3` sont refaits en JavaScript dans `bonus/web/js/network.js`, sans bibliothèque de calcul.
- La page n'embarque aucune copie des poids : quand le réseau livré change, l'onglet Analyze suit sans rien relancer. Les onglets Mistakes et Journey et les deux figures lisent des données générées : il faut relancer `make -C bonus figures`, et la page affiche un avertissement tant que ce n'est pas fait.
- Parité vérifiée par `make -C bonus test` sur 200 positions de validation tirées au hasard : probabilités à 2e-6 près de numpy, et libellés identiques à ceux de `my_torch_analyzer --predict`.
- Onglet Analyze : on déplace les pièces, on colle une FEN ou on choisit un exemple. La réponse affichée est celle du programme (dropout coupé), avec la probabilité de chaque classe.
- Jauge de confiance : la page repose ensuite la question 100 fois en coupant au hasard 18 % des neurones de la première couche cachée (MC dropout, comme en E10), une passe par image. La barre à gauche de l'échiquier et le compteur « X / 100 » se remplissent en direct. Plus les passes sont d'accord, plus le réseau est sûr.
- Les règles des échecs (chess.js) donnent la vraie réponse à côté, avec la même convention de couleur que le dataset : la couleur nommée est celle du camp qui n'a pas le trait.
- Onglet Mistakes : toutes les erreurs du réseau livré sur la validation, filtrables par confusion, chacune ouvrable dans l'onglet Analyze.
- Onglet Journey : la figure de progression ci-dessous, interactive.

## Figure de progression

![Exactitude du réseau à chaque décision retenue](../bonus/figures/progression.png)

- Chaque marche est une décision retenue, mesurée en validation sur les 5 libellés (moyenne des graines, points clairs : chaque graine). Les losanges sont le jeu de test, mesuré une seule fois, pour E01, F01 (marche H03) et F02 (marche E11, dont F02 rejoue les runs du lissage).
- Les expériences sans gain (E03, E05, E06, E07, E09, E10) ne font pas de marche : E05 à E07a tournaient sur un quart du train, les placer sur l'escalier ferait croire à des reculs.
- Les chiffres sont lus dans `runs/` par `bonus/visuals/progression.py`. Pour ajouter une étape, on ajoute un bloc `[[progression.steps]]` dans `bonus/config.toml` et on relance `make -C bonus figures`.

## Galerie d'erreurs

![Erreurs les plus sûres, pour les confusions les plus fréquentes](../bonus/figures/mistakes.png)

- Le réseau livré (F02) se trompe sur 2 238 des 71 554 positions de validation (96,87 % de bonnes réponses, celles de son run dans F02).
- 77 % de ces erreurs confondent seulement un échec et un mat de la même couleur. La plus fréquente est un échec pris pour un mat (617 cas côté blanc, 486 côté noir) : le réseau voit l'attaque sur le roi, mais pas la pièce qui peut prendre l'attaquant ou s'interposer. Exemple « Fooled » de la démo : le fou noir de f8 peut prendre la dame en g7, ce n'est donc pas un mat.
- 23 % des erreurs gardent la même réponse sur les 30 passes de MC dropout. Ces erreurs sûres d'elles sont invisibles pour l'incertitude, ce qui confirme E10 : le MC dropout n'aide pas à repérer les erreurs restantes.
- Le lissage des libellés (D29) borne la confiance : le réseau apprend à viser 93,3 % pour la bonne classe, et ses erreurs les plus sûres plafonnent vers 94 %, contre 100 % pour F01.
- La figure montre, pour les trois confusions les plus fréquentes, les quatre erreurs où le réseau est le plus sûr de lui. La galerie complète est dans l'onglet Mistakes de la démo.

## Licences

- Pièces : jeu cburnett (CC BY-SA 3.0), servi depuis le dépôt de lichess.
- Échiquier : chessboard.js (MIT), avec jQuery (MIT).
- Règles : chess.js (BSD 2-Clause).
