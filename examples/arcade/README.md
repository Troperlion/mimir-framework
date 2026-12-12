# Mímir Arcade — dix jeux, un modèle commun

Les dix jeux utilisent **le même modèle natif Mímir et le même état Adam**.
Jouer ou entraîner un jeu modifie les poids utilisés par tous les autres, y
compris les deux camps des plateaux et les préférences apprises de vos commandes.
Il n'y a pas de politique de démonstration séparée et figée.

| Touche | Jeu | Option CLI |
| --- | --- | --- |
| F1 | Neon Catch | `--game catch` |
| F2 | Neon Rally | `--game rally` |
| F3 | Échecs | `--game chess` |
| F4 | Go 9 × 9 | `--game go` |
| F5 | Dames 10 × 10, prises facultatives | `--game draughts` |
| F6 | Snake | `--game snake` |
| F7 | Pac-Man | `--game pacman` |
| F8 | Marche / locomotion | `--game locomotion` ou `--morph biped` |
| F9 | Casse-brique | `--game breakout` |
| F10 | Reversi | `--game reversi` |

Les boutons en haut changent de jeu dans la même fenêtre. Chaque partie garde
sa position, son score, sa pause et son mode humain/IA lorsque vous changez de
jeu. Seul le jeu affiché avance ; ses mises à jour changent immédiatement le
modèle utilisé par les parties en attente. Ouvrir un autre jeu ou changer de
morphologie ne recrée pas les poids.

```sh
./examples/arcade/run.sh
./examples/arcade/run.sh --game reversi
./examples/arcade/run.sh --game draughts --manual
```

Le lanceur compile `build-evolution/bin/mimir_arcade`, utilise le runtime CPU et
limite OpenMP à un fil. `MIMIR_ARCADE_BUILD_DIR` choisit un autre dossier de
compilation ; `--font CHEMIN.ttf` choisit la police.

## Compilation statique Linux

Le lanceur accepte `--static`, `--headless`, `--build-only` et `--build-help`.
Les options de jeu restent transmises à Arcade ; `--` termine les options du
lanceur. Les variantes utilisent des dossiers distincts pour ne pas mélanger
leurs caches CMake.

```sh
# Entraînement, évaluation et tests natifs, sans dépendance SFML.
./examples/arcade/run.sh --static --headless --build-only
./build-evolution-static-headless/bin/mimir_arcade --help
OMP_NUM_THREADS=1 MIMIR_RUNTIME_AUTOTUNE=0 ./build-evolution-static-headless/bin/mimir_arcade --self-test

# Interface graphique : nécessite les archives statiques de SFML 3 ET de ses
# dépendances système (OpenGL, X11, FreeType, etc.).
./examples/arcade/run.sh --static --build-only
```

La variante sans interface compile le même modèle Mímir, l'entraînement
Catch/Rally, l'évaluation et les tests des dix jeux. Elle ne propose pas de jeu
interactif. Elle utilise `mimir_core_static`, sans GPU, Viz ni FFmpeg. Lua et
SQLite doivent être disponibles en archives `.a`. Le lancement graphique
habituel reste `./examples/arcade/run.sh`.

`--static` impose `-static` au lien : la compilation échoue si une dépendance
n'existe qu'en bibliothèque partagée. Installer SFML partagé ne suffit pas.
Le compilateur peut signaler l'utilisation de `dlopen` par SQLite ; les
extensions chargées dynamiquement restent soumises aux contraintes de glibc.
Les polices et sauvegardes sont toujours des fichiers externes.

### Cible x86_64 sans OS

Le port autonome utilise le même Arcade et le cœur Mímir natif, avec un
framebuffer logiciel, un runtime x86_64 et des sauvegardes sur disque IDE.
Les sorties BIOS, UEFI et Multiboot2 sont construites ensemble :

```sh
./examples/arcade/run.sh --baremetal --build-only
./examples/arcade/run.sh --baremetal --firmware bios
./examples/arcade/run.sh --baremetal --firmware uefi
```

Voir [les prérequis, formats, contrôles et limites matérielles](baremetal/README.md).

Les trois modes de construction répondent à des usages différents :

| Mode | Programme obtenu | Exécution |
| --- | --- | --- |
| Habituel | Arcade avec SFML et les dix jeux | OS hôte avec affichage graphique |
| `--static --headless` | Entraînement Catch/Rally, évaluation et tests natifs | Linux, sans fenêtre |
| `--baremetal` | Arcade avec rendu logiciel, runtime et images d'amorçage | PC de référence x86_64, BIOS/UEFI ou chargeur Multiboot2 |

Le [constructeur firmware général](../../firmware/README.md) lancé par
`config.sh` produit la CLI Mímir et ses BSP ; le lanceur Arcade ci-dessus
construit l'application des jeux. La présence d'un fichier `.bin` ou d'un
processeur x86_64 ne suffit pas à valider un démarrage sur un PC physique.

## Modèle et apprentissage communs

`SharedArcadeModel` est un graphe natif **1221 → 96 → 64 → 123**, avec deux
activations ReLU et une initialisation Xavier au premier lancement. Ses entrées
regroupent jusqu'à 1208 valeurs d'observation, dix indicateurs de jeu et trois
indicateurs de tâche : valeurs d'action, valeur de position et préférence humaine.
Chaque adaptateur conserve les observations et actions de son simulateur ; les
places inutilisées sont remplies de zéros.

Les 123 sorties comprennent 121 valeurs d'action, une valeur de position
transformée par tanh et un score de préférence. Les préférences sont normalisées
sur les choix disponibles. Toutes les tâches entraînent les couches communes
et **un unique optimiseur Adam**. Les vues en ligne, cible, adversaire et style
référencent ce même objet : elles ne possèdent ni poids distincts ni cible retardée
resynchronisée périodiquement.

Les objectifs restent adaptés au jeu : valeurs Q et perte de Huber sur les
transitions des jeux d'action, valeur TD et résultat final pour les plateaux,
entropie croisée sur les commandes réellement choisies par vous. Les replays,
RNG et compteurs de partie restent propres aux jeux. Un choix de l'IA n'est
jamais enregistré comme une commande humaine.

C'est un apprentissage multitâche effectif par gradients. Partager les paramètres
peut aussi faire interférer les jeux : le partage, les pertes et les compteurs
ne démontrent pas à eux seuls une meilleure force de jeu. Aucun poids de test
ou modèle expert préentraîné n'est fourni comme apprentissage initial.

## Commandes et persistance

- **Espace** : suspendre ou reprendre le jeu affiché.
- **S**, sur les plateaux, Snake, Pac-Man, Marche et Casse-brique : une décision
  avec apprentissage, même en pause.
- **Tab** : mode humain/IA ; sur Catch et Rally, défi personnel/auto-jeu.
  La locomotion reste autonome et ignore Tab.
- **R** : nouvelle partie ou nouvel essai du jeu affiché, poids communs conservés.
- **N**, depuis n'importe quel jeu : réinitialiser **les poids et Adam pour tous
  les jeux**, puis mettre toutes les sessions déjà ouvertes en pause. Les scores,
  positions et replays locaux sont conservés ; N ne supprime pas les expériences.
- **Échap** : quitter.

### Poids communs et état des parties

Le dossier par défaut est `examples/arcade/artifacts/player-profiles/`.
`--player-profile DOSSIER` choisit un autre ensemble de poids et de parties.

```text
player-profiles/
└── shared-v1/
    ├── model/                          # poids communs + Adam, une seule copie
    └── games/
        ├── neon-catch-v2/
        ├── neon-rally-v1/
        ├── chess-live/
        ├── go-live/
        ├── draughts-live/
        ├── snake-live/
        ├── pacman-live/
        ├── breakout-live/
        ├── reversi-live/
        └── articulated-annotor-v3/<morphologie>/<signature>/
```

Le modèle de `shared-v1/model` est **chargé automatiquement**, même sans
`--resume-player`. En l'absence de checkpoint commun, il démarre aléatoire.
Les poids acquis persistent donc entre lancements et entre jeux. Changer
seulement `--out` ne crée pas un nouveau modèle commun ; pour une expérience
sans apprentissage antérieur, choisissez un nouveau `--player-profile`.

`--resume-player` reprend en plus les états des parties : plateau ou monde,
replay, RNG, compteurs, exploration et données de choix humains. Les sessions
reprises attendent votre reprise en pause. Sans cette option, une nouvelle partie
utilise tout de même les derniers poids communs.

```sh
# Poids communs automatiquement repris, nouvelle partie de Snake.
./examples/arcade/run.sh --game snake
# Poids communs et partie de Snake repris.
./examples/arcade/run.sh --game snake --resume-player
# Autre profil, commun à tous les jeux ouverts avec ce dossier.
./examples/arcade/run.sh --game chess --player-profile /tmp/mon-profil
```

La fenêtre sauvegarde le modèle commun après 32 mises à jour supplémentaires
et à la fermeture. Les états des jeux sont aussi publiés périodiquement, en fin
d'essai ou de partie et à la fermeture après activité. Ils référencent le modèle
commun sans recopier ses poids. `latest.json` n'est publié qu'après une génération
complète ; deux générations sont retenues. Une coupure peut perdre ce qui s'est
passé depuis la dernière sauvegarde.

Les anciens checkpoints individuels restent sur disque. Leurs architectures et
contrats ne sont pas ceux du modèle commun : ils ne sont ni chargés ni fusionnés.
Les profils `shared-v1` sont isolés de ces anciens fichiers.

## Plateaux : Échecs, Go, Dames et Reversi

Les quatre plateaux démarrent en pause. **Espace** lance l'auto-jeu des deux camps,
**S** joue un coup et **+ / −** règle la vitesse de 0,5 à 20 coups par seconde.
**Tab** permet de jouer le premier camp contre Mímir : blancs aux échecs et aux
dames, noirs au Go et à Reversi. Cliquez une pièce puis une destination ; au Go
et à Reversi, cliquez directement la case ou intersection. Une promotion humaine
aux échecs devient une dame ; l'IA peut choisir les quatre promotions.
**P** passe au Go et à Reversi lorsque ce choix est légal.

Les rôles A et B désignent les camps et leurs statistiques de coups ; ils
utilisent le même réseau et Adam. Les coups réels alimentent l'apprentissage TD :
valeur de la position suivante avec signe inversé, actualisation 0,99 et bonus de
variation de matériel de 0,025. À la fin, les positions réellement jouées
apprennent le résultat +1 / −1 / 0. Les couleurs alternent après les parties
d'auto-jeu achevées ; R conserve l'affectation en cas de partie interrompue.
Les compteurs par rôle décrivent l'origine des exemples, pas des modèles séparés.

L'encodeur de plateau fournit 1208 valeurs : pièces vues depuis le joueur au
trait et compteurs des règles. La recherche compare les réponses adverses,
approfondit sélectivement jusqu'à trois demi-coups, puis évalue avec la tâche de
valeur commune. Elle n'entraîne pas sur les positions simulées. L'exploration
décroît de 25 % vers 4 % en auto-jeu et reste à 2 % contre vous.

La tâche de préférence apprend vos choix sur les coups disponibles avec les
256 exemples humains récents. Ses 24 caractéristiques décrivent positions,
déplacements, promotions, prises, matériel, voisinage ou passe. Ses réponses
anticipées pondèrent l'analyse ; la fiabilité est mesurée avant mise à jour par
un score de Brier face à une distribution uniforme. Cette estimation n'est pas
une certitude sur votre prochain coup.

### Règles des variantes

- **Échecs 8 × 8** : échec au roi, roque, prise en passant, quatre promotions,
  mat et pat. Nulles à trois répétitions, 100 demi-coups sans pion ni capture,
  matériel manifestement insuffisant ou limite de 400 demi-coups. Toutes les
  positions mortes et procédures de réclamation de tournoi ne sont pas reproduites.
- **Go 9 × 9** : captures de groupes sans libertés, suicide interdit, superko
  positionnel, deux passes pour terminer, score de surface avec komi 7,5.
  Les groupes morts doivent être capturés avant les passes ; il n'y a pas de
  marquage négocié des pierres mortes. Limite de 360 coups.
- **Dames 10 × 10** : vingt pions par camp, captures avant et arrière, dames
  volantes et promotion en fin de coup. **Les prises sont facultatives** : un
  déplacement simple est possible même si un ou plusieurs pions peuvent être
  mangés. Vous pouvez choisir une prise plus courte ou arrêter une rafle à
  n'importe quel atterrissage. Un oubli n'enlève aucun pion par pénalité et ne
  bloque pas votre tour. Les pièces sautées bloquent encore les trajectoires
  pendant la rafle choisie ; seuls les pions effectivement pris sont retirés.
  Nulles à trois répétitions, 50 demi-coups de dames sans capture ni mouvement
  de pion, ou limite de 400 demi-coups. C'est une variante permissive, sans prise
  maximale imposée.
- **Reversi 8 × 8** : quatre disques au centre, noirs en premier. Toute pose
  doit retourner au moins un disque adverse encadré dans l'une des huit
  directions ; tous les alignements encadrés sont retournés. Les points indiquent
  les poses possibles. Sans pose possible, la passe est obligatoire. Lorsque
  les deux camps ne peuvent plus jouer, la majorité de disques gagne ; égalité
  possible, même s'il reste des cases vides.

### Duel avec Ollama local

**O** active ou désactive le duel sur un plateau. Mímir garde le camp initial ;
les coups d'Ollama sont demandés en arrière-plan à partir de la position et de
la liste exhaustive des coups légaux. Arcade vérifie l'index choisi avant de
jouer. Les transitions et résultats de ce duel entraînent le modèle commun.
Une erreur affichée met la partie en pause sans bloquer la fenêtre.

Le modèle Ollama par défaut est `qwen3.5:latest`. Les variables
`MIMIR_ARCADE_OLLAMA_MODEL` et `MIMIR_ARCADE_OLLAMA_PORT` choisissent le modèle et
le port ; la connexion est limitée à `127.0.0.1`. Ce service n'intervient que
dans le duel demandé. Les autres modes utilisent le réseau natif Mímir.

## Neon Catch — F1

Déplacez un vaisseau sur cinq voies pour attraper les étoiles et éviter les
météorites. Trois objets peuvent être présents simultanément, avec dérive
latérale et rebonds. Un secteur contient 45 objets ; la chute accélère pendant
la partie. Des objets peuvent arriver ensemble sur des voies différentes.

Les étoiles rapportent de 12 à 20 points selon le combo ; une étoile manquée ou
un impact sans protection le casse. Une météorite coûte une vie et 15 points,
sauf si elle consomme un bouclier. Un bonus violet ajoute un bouclier, jusqu'à
deux, et 3 points. La partie se termine après 45 objets ou à zéro vie.

**← / →** ou **A / D** dirigent le vaisseau en mode humain. **Tab** alterne
l'auto-jeu et le défi personnel : vous jouez d'abord, puis Mímir recommence avec
la même graine et le même état initial pour tenter de dépasser votre score.
Les expériences de ces deux tours entraînent le modèle commun ; la fin du tour
IA ajoute +2 / −2 / 0 selon la comparaison des scores. Le mode auto-jeu apprend
lui aussi des transitions exécutées, sans politique préentraînée séparée.

La projection examine trois coups, jusqu'à 39 transitions et 27 feuilles,
ou quatre coups en défi personnel. Elle suit uniquement les objets visibles :
la création d'objets est désactivée dans les projections et les tirages futurs
restent inconnus. Le score affiché combine retours simulés et valeur Q commune :

```text
score = r0 + 0,97 × r1 + 0,97² × r2 + 0,97³ × max Q(état projeté)
```

Les repères sur le terrain montrent le chemin retenu. En mode humain, ce chemin
reste une proposition ; la commande exécutée est la vôtre. La réflexion ne change
ni la partie ni les poids. Seules les actions réellement jouées entraînent.

## Neon Rally — F2

La balle rebondit sur les côtés et le haut du terrain. La raquette se dirige avec
**← / →** ou **A / D** en mode humain. L'objectif est 15 renvois avant de perdre
trois vies, avec une limite de 800 pas. Un renvoi rapporte 10 points et accélère
la balle ; une balle perdue coûte une vie et 15 points.

L'adaptateur fournit 37 valeurs, dont treize décrivent raquette, balle, vitesse,
vies, temps et écarts relatifs. La position d'arrivée estimée vient des rebonds
visibles, pas d'un futur service. Les retours d'apprentissage comprennent +1 par
renvoi, −2 par balle perdue, −0,001 par pas et un signal de rapprochement de
0,03 fois la réduction de distance.

Catch et Rally partagent le même défi en deux tours et la même tâche Q commune.
Ils conservent jusqu'à 4096 transitions de défi ; l'apprentissage peut commencer
après huit expériences et s'applique tous les quatre pas. La recherche utilise
les rebonds connus, puis les valeurs apprises ; les futurs services restent
inconnus. Les anciens résultats mesurés avec des réseaux propres à chaque jeu
ne décrivent pas les performances de ce modèle commun.

### Entraîner ou évaluer sans fenêtre

Ces modes sont disponibles uniquement pour Catch et Rally. Ils utilisent le
même `--player-profile` et le même modèle commun que les parties visibles.

```sh
./examples/arcade/run.sh --game catch --train --steps 180000 \
  --out /tmp/catch-run --player-profile /tmp/arcade-commun
./examples/arcade/run.sh --game catch --train --resume --steps 200000 \
  --out /tmp/catch-run --player-profile /tmp/arcade-commun
./examples/arcade/run.sh --game rally --train --steps 180000 \
  --out /tmp/rally-run --player-profile /tmp/arcade-commun
./examples/arcade/run.sh --game rally --evaluate --player-profile /tmp/arcade-commun
```

L'entraînement utilise un replay de 40000 transitions, des lots de 64 et commence
après 512 expériences, puis tous les quatre pas. L'état de ce run est conservé
sous `--out/shared-training` ; les poids et Adam restent sous le profil commun.
`--steps` est le total visé. Les sauvegardes se font toutes les 10000 interactions
et à la fin ; `--resume` reprend ce run sans créer un autre modèle. Il refuse un
run existant sans reprise explicite.

`--evaluate` exige un checkpoint commun existant. Il compare réseau avec
projection, réseau seul et hasard sur 200 graines de test ; il n'applique aucun
gradient et vérifie que les poids restent inchangés. Cette évaluation figée ne
rend pas l'auto-jeu visible figé. Les autres jeux refusent `--train`, `--evaluate`
et `--resume` : ils apprennent dans la fenêtre.

## Snake — F6

```sh
./examples/arcade/run.sh --game snake
./examples/arcade/run.sh --game snake --manual
```

Terrain 12 × 12, croissance à chaque pomme ; mur ou corps termine l'essai.
Entrer dans la case libérée par la queue est autorisé si le serpent ne grandit
pas. Remplir la grille gagne ; une limite sans nourriture interrompt les boucles.

Le jeu démarre en pause. **Espace** lance les essais, **S** exécute un pas,
**Tab** permet de jouer avec les flèches sans demi-tour immédiat et **+ / −**
règle la vitesse de 2 à 200 pas/s. L'IA réessaie automatiquement après un échec ;
en mode humain, R relance. Le modèle commun et le replay restent acquis.

Les 37 observations décrivent dangers, direction, nourriture, corps, distances
et faim. La tâche d'action estime gauche/tout droit/droite relativement à la
tête. Les dangers ne masquent pas les actions : le modèle peut se tromper.
La réflexion simule quatre coups et s'arrête à la pomme connue sans révéler la
suivante. Récompenses : pomme +5, grille remplie +10, collision −5, faim −2,
coût par pas −0,01 et signal de rapprochement. Un record humain complet ajoute
+2 / −2 / 0 à l'IA en fin d'essai selon la comparaison des scores.

Le replay conserve 16384 transitions ; lots de 64, perte de Huber, Adam à 0,0007,
actualisation 0,97. Les gradients commencent après 64 pas, puis tous les deux
pas. L'exploration décroît de 90 % à 5 % sur 20000 pas. Le mode humain fournit
aussi des transitions Q et des choix à la tâche de préférence commune.

## Pac-Man — F7

```sh
./examples/arcade/run.sh --game pacman
./examples/arcade/run.sh --game pacman --manual
```

Labyrinthe original de 15 × 15, pastilles, super-pastilles et trois fantômes.
Ramassez toutes les pastilles avec trois vies. Une super-pastille rend les
fantômes vulnérables pendant 30 pas ; un fantôme mangé revient au centre et
reste temporairement inactif. Les fantômes avancent un pas sur deux et alternent
poursuite et patrouille ; l'un vise devant vous.

Le jeu démarre en pause. **Espace**, **S**, **Tab**, les flèches et **+ / −**
contrôlent le déroulement ; R relance. L'IA réessaie après la fin ; le mode humain
attend R. La faim à 180 pas sans pastille ou la limite de 2000 pas termine l'essai.

L'adaptateur fournit 697 valeurs au réseau commun : murs, pastilles, fantômes,
position, direction, vies et compteurs. Les quatre directions sont évaluées
avec une projection de trois coups et un objectif TD Q sur les actions réelles,
y compris les commandes humaines. L'exploration décroît de 80 % à 4 % en
25000 pas. Récompenses : pastille +1, super-pastille +2, fantôme +5, vie perdue −8,
victoire +15, coûts de temps/mur et signal de progression vers les pastilles.

## Marche — F8

```sh
./examples/arcade/run.sh --morph biped
./examples/arcade/run.sh --morph hexapod
./examples/arcade/run.sh --morph apode --resume-player
```

Le modèle commun commande les moteurs articulaires pour atteindre une case
rouge aléatoire en **45 secondes de simulation**, puis s'y stabiliser pendant
0,6 seconde. L'apprentissage démarre dès l'ouverture du jeu. Aucun pilotage
humain n'intervient : les touches de jambes, les flèches et Tab sont ignorées ;
`--manual` est refusé pour la locomotion. La capacité à marcher ou atteindre
la cible n'est pas garantie par les mises à jour.

**Espace** suspend/reprend, **S** donne une décision, **R** relance avec une
nouvelle cible, **M** ou les boutons changent la morphologie et **+ / −** règle
la vitesse. Comme partout, N réinitialise les poids communs de tous les jeux.

### Squelettes et moteurs

| Morphologie | Pattes | Articulations motorisées |
| --- | ---: | ---: |
| Bipède (exemple Annotor par défaut) | 2 | 15 (bassin, cou, bras, mains, jambes et pieds) |
| Quadrupède | 4 | 8 |
| Apode | 0 | 7 articulations de colonne, 8 segments |
| Hexapode | 6 | 12 |
| Octopode | 8 | 16 |
| Décapode | 10 | 20 |
| Myriapode | 20 | 40 |

Les identifiants CLI sont `biped`, `quadruped`, `apode`, `hexapod`, `octopod`,
`decapod`, `myriapod`. `--game biped` et `--game locomotion` ouvrent aussi F8.

Le squelette reprend la structure Annotor : `name`, `points` avec `name`,
`parent`, `role`, `position`, et les éventuelles `edges`. Le bipède chargé par
défaut provient de `examples/arcade/assets/biped.json` : 20 points physiques,
19 os, 18 contraintes angulaires dont 15 moteurs. Le bassin, le torse, le cou,
la tête, les épaules, les coudes, les poignets, les mains, les hanches, les genoux,
les chevilles et les pieds sont présents.

```sh
./examples/arcade/run.sh --skeleton examples/arcade/assets/biped.json
./examples/arcade/run.sh --skeleton mon_annotation.json --skeleton-entity personnage_1
```

L'import lit `entities[].skeleton`. Plusieurs squelettes exigent une sélection
explicite par `--skeleton-entity`. `width` et `height` sont requis pour convertir
les coordonnées normalisées sans déformer le rapport largeur/hauteur. L'axe
vertical est inversé et la pose est mise à l'échelle dans le monde 2D ; le graphe
et ses proportions proviennent des points, pas d'une détection sur le JPG.

Les rôles explicites sont prioritaires ; en leur absence, les noms sont reconnus
comme dans Annotor (bassin, épaules, genoux, mains, pieds…).
Les rôles `support` définissent les pieds, `saisie` les mains, et `articulation
majeure` les pivots motorisés. Les jonctions `point` sont maintenues passivement.
Les points faciaux restent des métadonnées et ne deviennent pas des membres ou
moteurs. Les positions `null`, les marqueurs et les directions restent dans la
structure sauvegardée ; aucune oreille masquée n'est inventée. Un enfant physique
positionné dont le parent est absent ou non positionné est refusé. Les cycles,
noms dupliqués, coordonnées hors image et os nuls sont refusés.

Le JSON fourni contient une pose annotée approximative, pas des limites
biomécaniques mesurées. Les bornes et couples de simulation restent distincts,
dans `simulation` à l'export. Pour un squelette importé, les paramètres par défaut
sont des débattements mécaniques de ±0,95 rad autour de la pose annotée et un
couple maximal de 2 unités ; ils ne sont pas déduits anatomiquement de l'image.
Les jonctions non motorisées ont un débattement de 0,002 rad. Une extension Arcade
optionnelle du squelette permet de préciser les paramètres :

```json
"physics": {
  "height_m": 1.7,
  "joints": {
    "genou gauche": {"half_range": 0.8, "max_torque": 4.0},
    "épaule gauche": {"half_range": 1.2, "max_torque": 2.0}
  }
}
```

`half_range` est exprimé en radians autour de l'angle de référence annoté.
`physics.points` peut aussi définir `mass` et `radius` par nom de point. Les
formes procédurales gardent leurs propres paramètres physiques ; leur définition
exportée utilise aussi les champs Annotor, avec un bloc `simulation` séparé pour
les contraintes résolues. Le fichier d'annotation d'origine n'est pas réécrit.
Le chargement est limité à 64 nœuds et 40 contraintes angulaires.

Le modèle peut régler chaque moteur à couple négatif, nul ou positif, ou relâcher
tous les moteurs. Les réglages persistent jusqu'à la prochaine décision qui les
change. Les moteurs appliquent des efforts internes opposés aux os voisins.
Aucune action ne translate directement le corps ou les pieds, ne lève un membre,
ne pose un pied et ne choisit un groupe de marche préprogrammé. L'apode doit
également apprendre à coordonner ses articulations ; les ancrages et changements
de longueur commandés ont été supprimés.

Cette physique 2D utilise gravité, inertie, friction du sol et projection itérative
des contraintes de longueur et d'angle. Les contacts apparaissent lorsque les
membres touchent le sol. C'est une simulation arcade contrainte, pas un simulateur
biomécanique validé. Le solveur conserve une tolérance de 0,5 mm pour les longueurs et de 0,002 rad
pour les butées. Un calcul qui ne converge pas termine l'essai sur la dernière
pose valide.

### Apprentissage et état de locomotion

Les 448 observations décrivent positions/vitesses des nœuds, angles, vitesses
articulaires, couples, limites, contacts, cible et temps. Les sorties actives
sont une relaxation globale et trois réglages par articulation ; les moteurs
absents sont masqués dans les décisions, l'exploration et la cible TD.
Aucun contrôleur expert ni démonstration ne fournit la marche.

Les sept morphologies et tous les squelettes utilisent les mêmes poids communs
et Adam. Leur replay et leur monde restent distincts sous
`shared-v1/games/articulated-annotor-v3/<morphologie>/<signature>/`.
La signature inclut structure, proportions et contraintes. `--resume-player`
reprend en pause les nœuds, vitesses, couples, cible, chrono, RNG et replay ; le
squelette doit correspondre aux longueurs, butées et moteurs enregistrés.
Le fichier Annotor d'origine reste inchangé.

## Casse-brique — F9

```sh
./examples/arcade/run.sh --game breakout
./examples/arcade/run.sh --game breakout --manual
```

Cinq rangées de dix briques et trois vies. La balle rebondit sur murs, briques
et raquette ; une balle perdue retire une vie et provoque un nouveau service.
Détruire les 50 briques gagne. Chaque brique rapporte 10 à 50 points selon sa
rangée. Le jeu démarre en pause ; **Espace**, **S**, **Tab** et **+ / −**
contrôlent l'essai. En mode humain, **← / →**, **A / D** ou la souris dirigent
la raquette. R recommence avec poids et expériences conservés.

Les 62 observations décrivent les 50 briques et douze informations de partie.
La tâche d'action commune estime gauche/attendre/droite. Replay de 8192
expériences, lots de 32, Huber, Adam à 0,0007 et actualisation 0,99 ; premier
gradient au pas 32, puis tous les quatre pas. L'exploration diminue de 90 % à
5 % en 50000 pas. Vos commandes alimentent aussi les transitions et la tâche
de préférence commune ; les actions IA ne sont pas étiquetées humaines.

Les récompenses valent +0,4 par brique, +0,12 par renvoi, −2 par vie perdue,
+5 pour la victoire et −0,0005 par pas. Limite à 18000 pas ou 6000 pas sans
brique détruite. L'IA recommence automatiquement après la fin d'un essai.

## Vérifications et capture

```sh
./examples/arcade/run.sh --self-test
python3 examples/arcade/tests/verify_boards.py
# Depuis une session graphique X11 :
python3 examples/arcade/tests/shared_model_ui_smoke.py
python3 examples/arcade/tests/reversi_ui_smoke.py
./examples/arcade/run.sh --game reversi --frames 90 --screenshot /tmp/reversi.png
```

La suite native exécute d'abord les tests historiques avec leurs réseaux isolés
pour vérifier les règles et mécanismes propres aux jeux. Elle exécute ensuite
`sharedModelTests()` dans le mode commun : identité du modèle et d'Adam pour les
dix jeux, les camps/cibles/styles, vrais gradients par jeu, changement des
prédictions de Rally après apprentissage de Catch et continuation exacte d'Adam
après sauvegarde/reprise. L'ouverture de nouveaux jeux et des sept morphologies
après entraînement doit conserver l'apprentissage commun.

Les règles testées comprennent le perft d'échecs 20 / 400 / 8902, le ko et le
komi au Go, les prises omises, rafles partielles et prises courtes aux dames,
le perft Reversi jusqu'à 1396 positions à cinq coups, les huit directions,
les passes forcées, la victoire et l'égalité. Les tests de physique couvrent
Snake, Pac-Man, Casse-brique, les contraintes articulaires, les moteurs et
l'import Annotor sans modification de sa source.

Le test de fenêtre commun utilise un profil temporaire et vérifie les sélecteurs,
l'apprentissage partagé, la sauvegarde et la reprise. Les anciens scripts UI
visant des modèles indépendants restent des références de leurs contrats
historiques ; `shared_model_ui_smoke.py` est la vérification du comportement
commun actuel. Le test Reversi ajoute la sélection F10, le retournement par une
action humaine, les deux rôles et la reprise de partie.

Ces commandes décrivent les vérifications disponibles : leur présence dans la
documentation ne remplace pas leur exécution sur le binaire et le backend à
publier. Les assertions portent sur les règles, les gradients et la persistance ;
elles ne mesurent pas un niveau de jeu expert. Les vérifications X11 et QEMU
restent distinctes d'un essai sur matériel physique.
