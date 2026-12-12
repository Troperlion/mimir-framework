# Choisir l’interface Viz avant compilation

`Mimir.Viz` conserve son API Lua, ses panneaux, métriques, images, raccourcis,
réglages LIVE et captures PNG. Le choix de l’interface est exclusif et se fait
avec `MIMIR_VIZ_BACKEND` dans CMake, ou avec le menu de `./config.sh`.

| Valeur | Interface | Dépendances graphiques |
|---|---|---|
| `SFML` (défaut) | Fenêtre et primitives SFML | SFML 3 |
| `QT` | QMainWindow, QToolBar et QPainter | Qt 6 Widgets et Cairo |
| `GTK` | GtkWindow, GtkToolbar et Cairo | GTK 3, Cairo et pkg-config |
| `WEB` | HTML/CSS et Canvas2D dans le navigateur local | Cairo, navigateur avec JavaScript |
| `NONE` | Sans Viz graphique | Aucune |

Les nouveaux hôtes QT/GTK/WEB sont implémentés pour Linux. SFML reste soumis aux
plateformes prises en charge par le projet. Qt et GTK tournent dans un processus
séparé pour que leur boucle GUI s’exécute sur le thread principal, tandis que
l’entraînement et le thread Viz restent dans Mímir.

## Icône et état des validations

Le [SVG canonique](../../assets/viz/mimir.svg) est la source de l'icône Mímir :
icônes de fenêtre SFML, Qt et GTK, splash et logo permanent du panneau Metrics,
ainsi que petit logo en couleurs dans l'en-tête Htop. Le terminal utilise un
raster de 12×12 pixels, soit six lignes de demi-blocs ANSI en couleurs 24 bits,
dans un en-tête compact incluant les progressions. À partir de 60 colonnes,
l'icône accompagne le texte ; les terminaux plus étroits conservent l'en-tête
texte. L'icône AppImage reprend également ce SVG.

La vue Htop principale résume les charges par composant (forward, backward,
RAM) et affiche les diagnostics MSE, KL, beta effectif, Wasserstein, entropie,
moments, cohérence spatiale et temporelle, même en présence de métriques propres
au modèle. Les barres d'époque, de batch, des diagnostics et des charges restent
présentes ; les valeurs signées sont affichées à côté des barres d'amplitude.
Le pied de page et les ressources restent visibles dans la disposition normale.
Sous 30 colonnes ou 12 lignes, une vue minimale affiche le titre, la loss, le
batch et une demande d'agrandir le terminal.

La touche **M** ouvre la vue complète des métriques, incluant paramètres de
l'optimiseur, signaux du modèle et détails `component_usage_detail/` de chaque
bloc. Haut/Bas fait défiler les lignes ; PgUp/PgDn change de page et Home/End
rejoint le début ou la fin. Les clés longues sont repliées sur plusieurs lignes
pour conserver leur nom complet et leur valeur. **M** ou **Échap** revient à la
vue principale. Consulter cette vue ne modifie aucun paramètre d'entraînement.

Sous Linux, les fenêtres utilisent l'identité de bureau `mimir` et le SVG
canonique pour être reconnues par le dock, y compris les hôtes Qt/GTK. Pour un
lancement depuis un checkout, le [script d'installation](../../scripts/python/tools/install_mimir_desktop.py),
appelé avec `python3 scripts/python/tools/install_mimir_desktop.py`, enregistre l'entrée
`mimir.desktop` et son icône sous `~/.local/share`. L'option
`--dry-run` affiche les fichiers prévus ; `--prefix` et `--executable` permettent
un autre emplacement. Le script préserve les entrées personnalisées existantes.

Le build régénère les rasters avec `rsvg-convert` et Python quand ces outils
sont disponibles. Un cache généré est fourni pour les autres environnements ;
son empreinte est vérifiée contre le SVG. Aucun convertisseur n'est lancé
pendant l'entraînement.

Le bandeau en haut de Metrics affiche l'état réel de la validation : en cours
avec progression, récompense avec `validation-reward.png`, ou pénalité avec
`validation-penalty.png`. La dernière décision reste visible après la reprise
de l'entraînement et est effacée au début de la validation suivante. Les états
de référence, de surveillance ou de plateau restent neutres : ils ne signifient
pas qu'une pénalité a été appliquée. Les assets sont recherchés depuis le dépôt,
le répertoire de l'exécutable ou `share/mimir/viz`, même si le lancement se fait
depuis un autre dossier.

## Observation de l'exécution

Activer les captures Viz conserve le même graphe, les mêmes fusions, placements
et règles de réutilisation des buffers. Les aperçus lisent les sorties déjà
produites. Lorsqu'un noyau fusionné n'expose que sa sortie finale, Viz ne lance
pas les nœuds intermédiaires pour obtenir une vignette. Les tips restent capturés
sur les valeurs disponibles pendant l'exécution normale. La préparation des
aperçus consomme du temps hôte ; elle ne justifie aucune modification du calcul.
Les comparaisons oracle et bruitées de Lumen font partie du passage de validation
avec ou sans affichage.

Le graphe du planner est publié après le forward terminé. `kernel_fused`
indique les nœuds exécutés par un noyau fusionné. Le compteur « kernel » utilise
`kernel_fusion_count`, nombre d'appels natifs fusionnés observés, distinct des
groupes logiques imbriqués du planner. Les séquences
FP32 `Linear → activation` placées sur CPU utilisent un épilogue natif par tuiles,
y compris sans calibration de latence ; avec calibration, la décision mesurée
reste prioritaire. Les sorties nécessaires au backward et aux tips sont conservées.

La ligne mémoire distingue le pic estimé du plan des octets de buffers réellement
réutilisés pendant le passage. En entraînement, les allocations de snapshots du
backward sont recyclées entre les pas, après expiration du graphe précédent.
Cela ne réduit pas artificiellement les durées de vie requises par le backward.
Le premier passage ou une nouvelle taille nécessitant une allocation peut encore
avoir un compteur nul. Les champs JSON `buffer_reuse_count` et
`buffer_reuse_bytes` exposent ces réutilisations observées ; `buffer_reuse_saved`
reste l'estimation des économies entre tenseurs du plan.

## Charge des modèles composés

Le panneau des métriques affiche deux barres par composant : part du temps
FWD/BWD mesuré avec sa durée en millisecondes, puis part de la mémoire CPU
attribuée avec sa valeur en Mio. Lumen distingue son encodeur texte, le DiT et
les parties encodeur/décodeur du VAEConv. Les noms de graphes préfixés permettent
également de distinguer les composants des autres modèles ; un modèle peut
préciser `model_config.component_prefixes` sous la forme `{ "label": "prefix/" }`.

Un clic sur le nom ou sur l'une des barres déplie l'arborescence du composant.
Les blocs possédant des sous-blocs affichent `[+]` / `[-]` ; cliquer leur ligne ou
leurs barres les déplie ou les replie. Les durées et la mémoire des enfants sont
agrégées depuis les couches mesurées, et leurs pourcentages sont relatifs au
parent. Les totaux du modèle restent inchangés. Chaque composant garde son propre
état de dépliage pendant les mises à jour ; le panneau s'allonge et reste défilable.
Les préfixes de nommage communs sont masqués pour arriver directement aux blocs.

Pour Lumen, les barres et `PERF` décrivent le même passage d'entraînement ;
les validations conservent leurs métriques préfixées `last_validation_` sans
remplacer ces barres. Les temps sont des durées hôte des couches et des appels aux codecs, incluant
les transferts et la préparation effectués pendant ces appels. Ils ne mesurent
pas l'occupation matérielle d'un GPU. La préparation des vignettes dans la boucle
principale est retranchée du temps des composants. Les fusions sont attribuées au composant
du premier nœud exécuté ; les étapes DDIM accumulent leurs mesures dans la
génération courante. La mémoire comptabilise les poids heap chargés, les copies
de poids et les buffers CPU détenus par les graphes (activations, snapshots et
gradients). Les blocs de poids partagés ne sont comptés qu'une fois. Cette
mesure exclut RSS, VRAM, poids paginés/compressés, scratch et états de
l'optimiseur ; la ligne mémoire globale reste affichée séparément.

## Compiler

Depuis la racine du dépôt, choisir **une** valeur :

```bash
cmake -S . -B build-qt -DMIMIR_VIZ_BACKEND=QT -DENABLE_SFML=OFF
cmake --build build-qt --target mimir -j2
```

Remplacer `QT` par `GTK`, `WEB` ou `SFML` et adapter le dossier de build.
Les dépendances de développement supplémentaires sur Debian/Ubuntu sont
`qt6-base-dev` pour Qt, `libgtk-3-dev` pour GTK et `libcairo2-dev` pour les trois
interfaces alternatives. Seul le backend SFML exige **SFML 3**. Une dépendance absente provoque une erreur CMake
explicite ; le backend demandé n’est pas remplacé silencieusement.

```bash
cmake -S . -B build-none -DMIMIR_VIZ_BACKEND=NONE
cmake --build build-none --target mimir -j2
```

La commande historique `-DENABLE_SFML=OFF` avec le backend par défaut reste
équivalente à `NONE`. Avec `MIMIR_VIZ_BACKEND=QT`, `GTK` ou `WEB`, cette option
reste désactivée et SFML n’est ni recherchée ni liée. Pour réactiver le backend
SFML dans un ancien cache, passer `-DENABLE_SFML=ON -DMIMIR_VIZ_BACKEND=SFML`.

`./config.sh` propose un menu dédié, puis installe les dépendances et configure
CMake. Sans interaction :

```bash
NON_INTERACTIVE=1 MIMIR_VIZ_BACKEND=WEB SKIP_SYSTEM_DEPS=1 ./config.sh
```

`SKIP_SYSTEM_DEPS=1` suppose que les dépendances sont déjà installées. Pour QT/GTK,
conserver `mimir_viz_host` à côté de `mimir` lors d’une copie manuelle des binaires.
`cmake --install` installe les deux. `MIMIR_VIZ_HOST=/chemin/mimir_viz_host` permet
un emplacement spécifique, notamment pour tester une application liée à la
bibliothèque statique `mimir_core`.

### Lancement depuis un éditeur installé avec Snap

Le sous-processus Qt/GTK reçoit une copie de l’environnement dont les chemins
Snap de bibliothèques et de modules GUI ont été retirés. Cela évite de mélanger
la glibc native avec les bibliothèques de l’éditeur (par exemple l’erreur
`libpthread.so.0: undefined symbol: __libc_pthread_init, version GLIBC_PRIVATE`).
Les chemins natifs personnalisés et les variables de session graphique sont
conservés ; l’environnement du processus Mímir n’est pas modifié.

## Utiliser l’interface Web

Lancer le script Lua habituel qui appelle `Mimir.Viz.create(...)`. La console
indique une URL locale :

```text
[Viz WEB] http://127.0.0.1:PORT/JETON/
```

Ouvrir cette URL complète dans le navigateur. Le port est attribué automatiquement ;
`MIMIR_VIZ_WEB_PORT=8765` permet d’en imposer un. Le serveur écoute uniquement sur
`127.0.0.1`. Un jeton aléatoire propre à chaque instance fait partie de l’URL ; il
ne s’agit pas d’un service à publier sur Internet.

Cliquer dans le canvas pour lui donner le focus. Les touches, saisies de texte,
modificateurs, clics, glissements et molette sont transmis au gestionnaire
`Visualizer` existant. Les raccourcis réservés par le navigateur peuvent interférer
avec ceux de la Viz. Le bouton **Fermer** transmet la fermeture à Mímir ;
fermer simplement l’onglet laisse la Viz disponible pour une reconnexion. Plusieurs
onglets partagent le même état et les mêmes contrôles.

## Projection 3D commune aux modèles

Le bouton 3D du panneau **Pilotage** utilise le même calcul de projection et le
même gestionnaire d'interaction pour les architectures natives et les graphes
personnalisés. Le modèle fournit une copie bornée de ses poids et activations ;
`Visualizer` dessine les axes, marqueurs, légende et infobulles avec les
primitives du backend sélectionné.

Le choix SFML/Qt/GTK/Web ne sélectionne pas un autre algorithme d'ACP. Les
commandes restent glisser, molette, `R` et `Échap`. `NONE` conserve le mode sans
interface graphique. Voir le [guide de la projection 3D](18-Projection-3D.md)
pour l'exemple sans dataset, les points de capture et les limites.

La réussite des tests de capture communs ne valide pas à elle seule le rendu
d'un hôte graphique : exécuter aussi `VizTest.GenericProjection` dans la
compilation du backend à vérifier.

## Graphe du modèle et exports PNG

La touche `N` ouvre une vue arborescente du graphe nodal/planner du modèle actif.
Les nœuds sont disposés par profondeur et par voie ; les arêtes orthogonales
arrivent sur des ports séparés. Une connexion simple entre deux nœuds alignés
est un segment horizontal. Les embranchements ont des ports et des rails
distincts, sans traverser ni recouvrir les cartes ou les autres connexions.
Les flèches ou la molette déplacent la vue, un clic sélectionne un nœud pour
afficher ses détails, `R` revient à l’origine et `N`/`Esc` ferment la vue.

Dans cette vue, `X` enregistre l'image PNG complète du graphe dans le dossier
`snapshots/` sous le nom `model_graph_<horodatage>.png`. Le rendu est produit en
tuiles pour éviter la limite de taille des textures de rendu ; l'export conserve
toute la topologie, y compris pour les graphes trop larges ou trop hauts pour une
seule texture.

La touche `E` ouvre la sélection du snapshot PNG de la Viz. Elle permet
d'inclure la fenêtre courante, les tips de couches, la projection et la sortie.
Les éléments indisponibles sont signalés ; au moins un élément disponible doit
être sélectionné. Les tips choisis sont présentés sous la capture de la fenêtre,
groupés par catégorie, avec leurs labels complets renvoyés à la ligne. Le fichier
est écrit dans `snapshots/viz_snapshot_<horodatage>.png`.

## Rendu et limites

Un clic droit dans l'espace principal ouvre **Gérer les sections** pour
masquer ou rouvrir les panneaux, même si tous ont été fermés. Les changements
sont enregistrés dans la disposition `last` de `viz_ui_settings.json` sans
interrompre l'entraînement. Dans un tenseur agrandi, le clic droit conserve
sa fonction de sélection ; quittez ce zoom avant d'ouvrir le gestionnaire.
Voir [la gestion des sections](../03-API-Reference/15-Viz-Htop.md#masquer-et-rouvrir-les-sections).

Les panneaux partagent un thème d'éditeur sombre inspiré de Blender : surfaces
gris neutre, en-têtes compacts, séparateurs fins et accents de sélection. Les
contrôles du panneau des tenseurs se répartissent sur plusieurs lignes quand le
panneau devient étroit. Les aperçus s'adaptent à la surface disponible. Le
placement initial répartit contexte, sortie, tenseurs et validation à gauche,
entraînement, propriétés et courbes à droite. Les dispositions sauvegardées et
le déplacement/redimensionnement des panneaux restent disponibles.

Chaque backend dessine réellement les primitives avec sa technologie :

- SFML utilise `sf::RenderWindow`, ses formes, textes et textures ;
- Qt utilise un `QMainWindow`, une `QToolBar` et un widget qui dessine les
  rectangles, textes, courbes et images avec `QPainter` ;
- GTK utilise un `GtkWindow`, une `GtkToolbar` et un `GtkDrawingArea` dont le
  signal `draw` dessine la scène avec Cairo ;
- Web utilise une barre d'outils HTML/CSS et dessine la scène avec Canvas2D.

Qt/GTK/Web reçoivent les commandes de dessin et les textures PNG nécessaires,
sans framebuffer complet de l'interface. Le processus Mímir enregistre la
scène ; il ne rasterise cette interface que lors d'une capture explicite. Le protocole desktop reste interne à
une même compilation. Le Web expose la scène JSON sur `/JETON/frame` et son
module JavaScript sur `/JETON/renderer.js`. Les barres d'outils natives ouvrent
l'aide, les propriétés et le graphe, demandent une capture et actualisent les
textures via les mêmes actions que les raccourcis H/C/N/E/R.

Les builds Qt/GTK/Web n'utilisent pas SFML. Cairo reste utilisé dans le
processus Mímir pour les textures hors écran et les captures PNG, et pour le
rendu GTK. Qt/GTK nécessitent une session graphique ; Web fonctionne sans
`DISPLAY`, sans serveur graphique ni OpenGL. `NONE` reste le backend sans
moteur de dessin ni serveur d'interface.

Les hôtes alternatifs limitent la surface logique à 8192 pixels par côté et
33 554 432 pixels au total, et chaque scène transportée à 128 Mio. Les textures
sont partagées entre leurs occurrences dans une même scène. Les captures PNG
utilisent le chemin hors écran commun ; les métriques de police peuvent varier
légèrement par rapport à l'affichage natif Qt ou au navigateur. Le DPI du
bureau et le zoom du navigateur changent la taille physique à l'écran.

Les modules de rendu sont séparés :

- `src/viz/backends/SfmlVizWindow.cpp` : fenêtre et rendu SFML ;
- `src/viz/backends/QtDesktop.cpp` et `src/viz/renderers/QtScene.hpp` : Qt ;
- `src/viz/backends/GtkDesktop.cpp` et `src/viz/renderers/GtkScene.hpp` : GTK ;
- `src/viz/backends/WebPage.hpp`, `src/viz/renderers/WebScene.hpp` et
  `src/viz/WebHost.cpp` : interface, rendu et serveur Web ;
- `src/viz/SoftwareVizWindow.cpp` : enregistrement et transport des scènes
  pour Qt/GTK/Web, avec capture hors écran commune ;
- `src/viz/renderers/CairoScene.hpp` : primitives Cairo partagées par le
  signal GTK et les captures hors écran.

`Visualizer.cpp` ne sélectionne plus lui-même une bibliothèque GUI. Il construit
l'interface abstraite `VizWindow` via `createVizWindow()` ; CMake compile une
seule fabrique de backend, celle demandée par `MIMIR_VIZ_BACKEND`.

## Réactivité de Qt et GTK

GTK transmet les clics, mouvements, molettes, touches et événements de focus
au même flux Viz. Un clic rend le focus au canvas ; les boutons de la barre
d’outils émettent une pression puis un relâchement de touche, puis rendent le
focus au canvas. Qt conserve aussi le clavier sur le canvas, notamment pour
Tab, et traduit les actions de barre d’outils dans ce flux commun.

Les hôtes ne redessinent pas une scène inchangée à chaque tick. Les textures
stables réutilisent leur image encodée et les caches de décodage Qt/Cairo ; une
mise à jour invalide le contenu concerné, et les assets inutilisés sont évincés.
Les captures continuent de lire les pixels actualisés. Ces caches réduisent le
coût de rendu et de transport sans déplacer le calcul du modèle dans la GUI.

## Vérification reproductible

Les tests CTest suivants vérifient les assets, le terminal et les mesures sans
remplacer un contrôle du bureau ou du backend graphique choisi :

| Test | Portée |
| --- | --- |
| `VizTest.BrandAssets` | Pixels et empreinte du SVG, logo ANSI et recherche des assets depuis un autre répertoire |
| `VizTest.HtopBrand` | Présence du logo et des indicateurs d'entraînement dans la sortie du terminal |
| `VizTest.HtopLayout`, `VizTest.HtopMetricsInput` | Disposition dans un pseudo-terminal, vue complète des métriques et défilement au clavier |
| `MetricsTest.ComponentUsage`, `MetricsTest.ComponentUsageTree` | Attribution des temps et de la mémoire, agrégation des blocs et conservation des totaux |
| `VizTest.ComponentUsageBars` | Dépliage et repliage de l'arbre de composants dans la Viz |
| `VizTest.DesktopIdentity` | Propriétés X11 `WM_CLASS`, identifiant de l'application et icône canonique |

Par exemple, dans un dossier configuré avec `MIMIR_ENABLE_TESTS=ON` et
`BUILD_TESTING=ON`, après compilation des cibles concernées :

```bash
ctest --test-dir build-qt --output-on-failure \
  -R '^(VizTest\.(BrandAssets|HtopBrand|HtopLayout|HtopMetricsInput)|MetricsTest\.(ComponentUsage|ComponentUsageTree))$'
```

`VizTest.DesktopIdentity` est disponible lorsque l'intégration X11 est compilée ;
il nécessite un affichage X11 accessible, éventuellement Xvfb. Les tests qui
retournent le code 77 sont signalés comme ignorés lorsque leur environnement est
indisponible. Une réussite ne vérifie pas l'association réelle au dock de chaque
compositeur, ni le rendu Qt/GTK/Web à elle seule. Exécuter les contrôles ci-dessous
sur chaque backend distribué avant d'en annoncer la validation.

Une cible graphique explicite évite d’ajouter une dépendance à un écran aux tests
CTest habituels :

```bash
cmake --build build-qt --target mimir_viz_smoke -j2
xvfb-run -a python3 Tests/viz_backend_smoke.py \
  --backend QT --executable "$PWD/build-qt/bin/mimir_viz_smoke" \
  --output /tmp/mimir-viz-qt-results
```

Pour WEB, le test ci-dessus vérifie les captures locales, la scène JSON, le
protocole HTTP, les événements, le redimensionnement, les requêtes invalides et
la fermeture. Il ne lance pas de navigateur.

Pour vérifier les pixels effectivement rendus dans les fenêtres desktop, sans
Pillow ni xdotool (bibliothèques X11 et XTest requises), utiliser une session X11 avec XTest (ou Xvfb) :

```bash
python3 Tests/viz_native_window_smoke.py \
  --backend QT --executable /tmp/mimir-gui-qt/bin/mimir_viz_smoke
```

Adapter le backend et le chemin à la compilation locale. Ce test vérifie les
primitives, textes, textures, clips, clics, touches, barre d'outils, dimensions
après redimensionnement et fermeture. Le test historique desktop
`viz_backend_smoke.py` reste disponible avec Pillow et xdotool ; `xvfb-run`
requiert Xvfb et xauth.

Un contrôle du rendu Web dans un vrai navigateur utilise Node 22 et Chrome :

```bash
node Tests/viz_web_canvas_smoke.mjs /tmp/mimir-gui-web/bin/mimir_viz_smoke
```

`CHROME` permet de choisir un autre exécutable Chromium compatible. Le test
compare les pixels du Canvas2D et vérifie les textures, le clipping, les boutons
HTML, la souris, le clavier, le redimensionnement et la fermeture. Il produit
une capture `mimir-web-native.png` dans le dossier temporaire du système.

Le fonctionnement des panneaux et du monitoring est décrit dans
[Monitoring, htop et visualisation](../04-Architecture-Internals/04-Monitoring-Htop-Visualizer.md).

## Pilotage par script et édition d'image

`Mimir.Viz.backend()` identifie le backend actif ; **H** ouvre l'aide avec cette
information et les raccourcis regroupés. Les quatre interfaces partagent les
panneaux et boutons configurables avec `Viz.configure` et la file
`Viz.poll_events`. Voir [l'API des scènes Lua et l'éditeur VAEConv](../03-API-Reference/15-Viz-Htop.md#scènes-et-événements-pilotés-en-lua).

## Viz indisponible après une compilation sans interface

`--viz` demande l’ouverture de l’interface ; ce paramètre ne change pas le
backend compilé. Le message `Visualizer indisponible (MIMIR_VIZ_BACKEND=NONE)`
signale un binaire sans interface. Avec le backend par défaut SFML,
`ENABLE_SFML=OFF` sélectionne également `NONE`, même si le cache affiche encore
`MIMIR_VIZ_BACKEND=SFML`.

Pour conserver un build graphique séparé, avec SFML 3 installé :

```bash
cmake -S . -B build-viz -DCMAKE_BUILD_TYPE=Release \
  -DMIMIR_VIZ_BACKEND=SFML -DENABLE_SFML=ON
cmake --build build-viz --target mimir -j 4
MIMIR_EXECUTABLE="$PWD/build-viz/bin/mimir" ./run_mimir.sh --lua votre_script.lua -- --viz
```

Les builds secondaires placent leurs exécutables dans leur propre dossier
`bin/`. Le préfixe `MIMIR_EXECUTABLE` choisit donc explicitement la version
avec interface, y compris si une autre compilation alimente `./bin/mimir`.
L’ouverture requiert un affichage local accessible. Une initialisation refusée,
puis une nouvelle demande via `Viz.create`, doit produire une erreur normale,
sans `std::terminate` ; le thread terminé est récupéré avant son remplacement.
