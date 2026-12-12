# Atelier d’annotation Mímir

Application PHP locale, sans bibliothèque JavaScript, pour composer et annoter récursivement un dataset de textes, images, vidéos et audio. Les vues **Fichiers** et **Annotation** sont séparées : la première sert à parcourir et filtrer le dataset, la seconde garde le média au centre avec un éditeur à onglets et des panneaux défilants. Chaque média conserve son JSON dans son propre dossier. Le texte de conditionnement principal est `captions.primary`, une description naturelle ; les entités, attributs, relations, boîtes, éclairage, composition et l’identité reconnue complètent cette description.

## Lancer

PHP **8.1 ou supérieur**, avec l’extension `fileinfo`, est requis. Sur Ubuntu, le paquet `php-cli` fournit le lanceur PHP ; vérifiez `php -v` et `php -m` (`fileinfo` doit apparaître).

Depuis la racine du dépôt :

```sh
php -S 127.0.0.1:8080 -t annotator
```

Ouvrir **http://127.0.0.1:8080**, saisir le chemin du dataset et cliquer sur **Ouvrir / rescanner**. Le serveur doit pouvoir lire les images et écrire dans leurs dossiers et à la racine du dataset. L’application est prévue pour le serveur local PHP ; les requêtes provenant d’une adresse ou d’un hôte distant sont refusées.

## Créer un dataset depuis l’interface

Déplier **Créer un dataset et importer des images**, cliquer sur **Parcourir…** pour choisir le dossier parent dans la boîte de sélection, puis donner un nom au nouveau dataset. Sélectionner des fichiers images ou un dossier entier : les sous-dossiers sont conservés à l’import. Les annotations JSON et le résumé `composition.mimir-meta` produits par Mímir Dataset Composer sont également copiés. Pour ces annotations, les classes, boîtes et libellés existants préremplissent les entités dans Annoter ; la phrase principale est initialisée avec les classes détectées. Cliquer sur **Créer et importer** crée le nouveau dossier, copie les fichiers sélectionnés, rescane le dataset et ouvre la première image pour l’annotation.

Pour charger ou modifier un dataset existant, cliquer sur **Choisir un dossier…** sous le champ du dataset. Naviguer jusqu’au dossier voulu puis choisir **Ouvrir / modifier ce dataset** ; Annoter le rescane et ouvre une image. Le chemin peut aussi être saisi directement.

Les sidecars de détection conservent leurs boîtes `boxes` et leurs classes. Lorsqu’une annotation est sauvegardée depuis Annoter, ces boîtes sont synchronisées avec les entités éditées afin que le dataset reste exploitable par le composeur.

Les masques image sont associés à leur image par nom relatif, en ignorant les dossiers `images/`, `masks/`, `segmentations/` et les suffixes `_mask`, `-mask`, `.mask`, `_segmentation` ou `-segmentation`. Ils ne sont pas listés comme images à annoter. À l’ouverture, Annoter calcule leur boîte englobante à partir des pixels de premier plan et ajoute une entité à sauvegarder avec l’image correspondante.

Les formats d’image acceptés sont JPG/JPEG, PNG, WebP, BMP, GIF, TIFF/TIF, AVIF, HEIC/HEIF, PPM/PGM/PNM, TGA et ICO, selon les codecs ImageMagick installés. En mode automatique, PNG/JPG/JPEG sont conservés et les autres formats sont convertis en PNG. Une image identique déjà présente au même chemin est ignorée; une image différente n’est jamais écrasée. Si une partie de l’import échoue, l’interface affiche les erreurs et conserve le dossier créé. Réessayer la même sélection reprend les transferts : les fichiers déjà importés sont détectés et ignorés. La taille maximale dépend des limites `upload_max_filesize` et `post_max_size` de PHP.

## Annoter

Après ouverture, le panneau **Filesystem** reproduit la navigation du gestionnaire de dataset VS Code : dossiers, recherche, filtre par type, état d’annotation et taille. Choisir un média l’ouvre dans l’éditeur; le fil d’Ariane affiche l’icône du projet suivie de `MIMIR / FILESYSTEM`, `MIMIR / CONFIGURATION` ou `MIMIR / DATASET / nom de l’item` selon la vue consultée. Les outils de tracé sont regroupés près des informations et des calques de l’image. **Annuler / Rétablir** (ou `Ctrl+Z` / `Ctrl+Y`) parcourt l’historique non sauvegardé. Les boutons de zoom, `Ctrl` + molette et les barres de défilement aident à examiner les détails. Les requêtes Ollama affichent leur progression et une animation de balayage sur l’image, avec le message « Analyse Ollama en cours… ». Les onglets Description, Entités, Relations et Contexte restent consultables à la souris et au clavier ; les champs, les outils d’édition et les changements de média restent bloqués pendant l’analyse. L’animation respecte la préférence de réduction des mouvements. La fin de la requête, une erreur ou une annulation retire l’animation et réactive les champs. Les requêtes peuvent être annulées sans appliquer de suggestion.

1. Si souhaité, rédiger une phrase humaine dans la description principale (facultative). Les alternatives se saisissent une par ligne.
2. Glisser sur une zone libre de l’image pour créer une entité et sa boîte. Renseigner sa description et son rôle. L’identifiant automatique reste éditable.
3. Cliquer sur une boîte pour sélectionner l’entité, glisser son intérieur pour la déplacer, ou ses huit poignées pour la redimensionner. Les coordonnées enregistrées sont `[x_min, y_min, x_max, y_max]`, normalisées entre 0 et 1.
4. Pour remplacer la boîte d’une entité, utiliser **Sélectionner / dessiner** sur sa fiche. Pour dessiner un nouvel objet dans une boîte existante, utiliser **Dessiner une nouvelle boîte**.
5. Ajouter les attributs et les relations avec les sélecteurs d’entités, puis renseigner l’éclairage, la composition et les vérifications.
6. Cliquer sur **Sauvegarder** ou **Sauvegarder et suivante**. La description principale peut rester vide ; les références et les autres champs renseignés doivent être valides.

Pour annoter le décor, cliquer sur **Tracer un masque de décor**, puis dessiner son contour en glissant sur l’image. Les points trop rapprochés ou écartés de moins de 1,5 pixel sont simplifiés pour réduire les irrégularités du tracé. **Tracer un masque par points** permet de cliquer les sommets du contour ; fermer en cliquant près du premier sommet ou avec Entrée, annuler le dernier sommet avec Retour arrière, ou annuler le tracé avec Échap. Les masques existants peuvent être redessinés depuis leur fiche. La simulation des attaches mesure la distance à la forme polygonale réelle, et non à sa seule boîte englobante.

Pour obtenir un premier contour à partir d'une boîte, cliquer sur **Détourer depuis la boîte** dans la fiche d'une entité sans masque. Le détourage local utilise GrabCut d'OpenCV avec la boîte comme zone de premier plan probable ; le contour proposé reste à vérifier et ne remplace jamais un masque déjà présent. Le bouton n'est proposé qu'aux entités avec boîte sans masque. Il nécessite Python et OpenCV ; `ANNOTATOR_PYTHON` permet de choisir l'interpréteur Python.

Le JSON conserve un polygone normalisé sur l’image dans `entities[].mask`; son enveloppe `bbox` est calculée pour rester compatible avec les consommateurs de boîtes :

```json
{"id":"decor_floor","phrase":"sol en pierre","role":"background",
 "mask":{"type":"polygon","points":[[0,0.78],[1,0.74],[1,1],[0,1]]}}
```

Le chargeur natif valide le polygone, calcule sa boîte englobante lors du chargement paresseux et garde le masque dans `item.annotation`. La pondération spatiale exploite les pixels couverts par le polygone; les relations existantes peuvent référencer l’entité par identifiant.

### OCR et suivi d’identités

**Annoter une zone OCR** permet de tracer le contour d’un texte, puis de saisir sa transcription exacte, sa traduction facultative, les langues source/cible (par exemple `ja` et `fr`) et des tags séparés par des virgules. Une zone OCR requiert une transcription non vide et un masque; les langues, la traduction et les tags peuvent rester vides.

Pour suivre une personne dans les images d’un chapitre, tracer d’abord son masque d’occurrence puis donner à son entité un **ID de suivi** stable et un **nom** lisible. Réutiliser cet ID et ce nom dans chaque image où le personnage apparaît. Après sauvegarde, un rescannage liste les identités déjà trouvées, le nombre d’images concernées et les éventuels noms divergents. **Tracer une occurrence** crée rapidement une nouvelle entité masquée à partir d’une identité choisie. Les IDs sont uniques par convention dans le dataset; le validateur signale une identité incomplète ou sans masque. Le nommage explicite des identités de suivi est distinct de la suggestion d’identité visuelle facultative décrite ci-dessous.

Exemples des données ajoutées aux entités :

```json
{"id":"ocr_1","phrase":"texte dans l’image","role":"text",
 "mask":{"type":"polygon","points":[[0.2,0.1],[0.8,0.1],[0.8,0.2],[0.2,0.2]]},
 "ocr":{"text":"こんにちは","translation":"Bonjour","source_language":"ja","target_language":"fr","tags":["dialogue"]}}
```

```json
{"id":"person_1","phrase":"Asha","role":"primary_subject",
 "mask":{"type":"polygon","points":[[0.2,0.1],[0.5,0.1],[0.5,0.9],[0.2,0.9]]},
 "track":{"id":"chapter-asha","name":"Asha"}}
```

**Suppr** ou **Retour arrière**, quand le canvas a le focus, supprime uniquement la boîte sélectionnée. **Supprimer l’entité** supprime aussi ses attributs et ses relations, après confirmation. Renommer un identifiant met à jour ses références.

Le statut distingue une annotation existante, une modification non sauvegardée et une annotation sauvegardée. La navigation et la fermeture avertissent en présence de modifications. Les sauvegardes sont déclenchées par les boutons ; elles ne se font pas en arrière-plan pendant la saisie. Le préremplissage en série constitue un mode distinct : il sauvegarde chaque nouvelle proposition réussie, comme décrit dans la section [Préremplissage Ollama en série](#préremplissage-ollama-en-série).

## Fichiers et reprise

- `portraits/photo.jpg` → `portraits/photo.json` (jamais `photo.jpg.json`).
- `.annotation_state.json` à la racine conserve le dossier, la dernière image visitée, son index **à partir de zéro**, les images annotées, la dernière sauvegarde et la date ISO 8601 avec fuseau.
- `.annotation_state.lock` coordonne les écritures d’historique et les sauvegardes concurrentes.
- Après réouverture du même dossier, l’outil reprend la dernière image visitée si elle est inachevée. Si elle est déjà annotée, il cherche la prochaine image non annotée, en bouclant dans la liste. Si tout est annoté, il conserve la dernière image.
- **Dernière annotation** revient à la dernière image sauvegardée. Le chemin du dernier dossier est mémorisé dans le navigateur ; l’ouverture reste explicite.
- Le compteur considère comme annotés les médias ayant un JSON conforme sauvegardé, même sans description principale. Les cases de vérification restent des indicateurs de qualité indépendants.

Les formats d’image pris en charge sont scannés récursivement. Les images autres que PNG/JPG/JPEG sont automatiquement converties en PNG : leurs originaux restent conservés à côté avec le suffixe `.converted-<identifiant>.bak`, ignoré par les scans. Les dimensions sont conservées, ainsi que les annotations, les partitions de l’index Annotator et les chemins de reprise. Les masques et les liens symboliques gardent leur format original. Les sous-dossiers symboliques ne sont pas parcourus ; les images symboliques ne sont acceptées que si leur cible reste dans le dataset, avec un JSON placé à côté du lien.

Le bouton **Convertir les images en PNG** est visible près d’**Ouvrir / rescanner**, sans ouvrir le panneau de création. Ouvrir d’abord le dataset pour l’activer. Cette action convertit aussi les JPEG du dossier ouvert ; les PNG, masques et liens symboliques sont conservés. Les originaux restent sauvegardés en `.bak`.

Pendant la conversion, un panneau affiche une barre de progression, le nombre d’images traitées, le pourcentage, le fichier courant et les compteurs de réussites, d’images ignorées et d’échecs. **Arrêter après cette image** laisse terminer le fichier en cours. Une erreur sur une image est affichée et n’empêche pas les suivantes d’être traitées. Une nouvelle action reprend une conversion interrompue dans la même session ; après arrêt volontaire, elle poursuit les images restantes. Le dataset est actualisé à la fin et l’image sélectionnée reste affichée sous son nouveau nom.

Un JSON existant invalide ou étranger au format est signalé et bloque l’édition de cette image. Les champs supplémentaires d’un JSON conforme sont conservés. Si `photo.jpg` et `photo.png` partagent un dossier, le scan résout leur collision par un suffixe lorsque l’association des annotations est certaine ; les associations ambiguës restent bloquées. Les liens symboliques de sortie sont refusés.

Les JSON sont écrits en UTF-8, formatés et remplacés atomiquement dans le même dossier. Une révision SHA-256 refuse de remplacer un fichier modifié depuis son chargement. Un onglet dont le dataset actif a changé doit rouvrir son dossier. Si le JSON est enregistré mais que l’historique échoue, un message explicite le signale ; un nouveau scan retrouve le JSON.

Mímir reconnaît ce format dans son loader natif. Si le JSON structuré est présent, `captions.primary` remplace la description historique pour les entraînements textuels, VAE conditionnés et DiT/Lumen ; sinon le loader conserve sa lecture historique, notamment du `.txt`. Les métadonnées complètes sont accessibles via `Mimir.Dataset.get(i).annotation`. Voir le [guide des datasets](../docs/02-User-Guide/03-Data.md#annotations-json-de-léditeur-lumen).

## Vérifier

```sh
node --check annotator/assets/app.js
python3 annotator/tests/smoke.py
python3 annotator/tests/agent-settings.py
node annotator/tests/batch-prefill.cjs
node annotator/tests/multimedia-browser.cjs
```

Le test API démarre son propre serveur PHP et un faux serveur Ollama local ; le détourage OpenCV est également testé si OpenCV est disponible. Les tests API et navigateur créent des fixtures temporaires. Le contrôle `agent-settings.py` utilise un faux Ollama local pour vérifier les réglages réellement transmis, le redimensionnement et la persistance dans des index isolés ; `batch-prefill.cjs` teste la file série avec des appels HTTP simulés. Ces contrôles ne mesurent pas la qualité d’un modèle Ollama installé. Ils couvrent le scan récursif, les chemins Unicode, les sauvegardes et le rechargement, les propositions de vision et de squelette, la conservation des annotations existantes, les contours libres et par points, les annotations OCR, la reprise entre sessions, les révisions concurrentes, les références et boîtes invalides, les JSON étrangers, les collisions de noms, les liens symboliques, les traversées, les jetons CSRF, les hôtes distants et la conservation des images. `PHP_BIN` permet de sélectionner un autre binaire ; `PHP_ARGS` accepte ses options supplémentaires.

## Squelettes nommés

Chaque entité peut porter un squelette : **+ Squelette humain** propose 20 repères reliés : bassin, torse, cou, tête, puis épaules, coudes, poignets, mains, hanches, genoux, chevilles et pieds ; **+ Squelette personnalisé** démarre vide. Le nom du squelette et les noms des points sont libres. **Relié à** définit les segments. Utiliser **Placer**, puis cliquer sur l’image ; un point placé peut ensuite être déplacé par glissement. Les points non placés restent autorisés. Supprimer un point retire ses liaisons.

**Assister le positionnement** demande au modèle de vision local de proposer les points encore vides dans la boîte du personnage. Seul un aperçu JPEG recadré autour de la boîte est envoyé, réduit selon les limites de [Configuration des agents](#configuration-des-agents) (1024 px par côté par défaut), en conservant les proportions ; les coordonnées reçues sont remappées sur l’image complète. Les propositions sous 60 % de confiance, hors image ou sans nom correspondant sont écartées. Les points déjà placés ne sont ni envoyés pour correction ni déplacés ; les propositions acceptées restent éditables et doivent être vérifiées avant sauvegarde. Une boîte englobante est nécessaire, et Ollama doit être actif. Aucune limite explicite `num_predict` n’est imposée à cette requête; elle reste soumise à la fenêtre de contexte Ollama et au délai HTTP configuré (240 secondes par défaut, de 10 à 600 secondes). En cas d’expiration, vérifiez les journaux Ollama et réessayez.

Le JSON conserve le squelette dans `entities[].skeleton`, sans modifier les descriptions, boîtes, attributs ou relations :

```json
{"name":"humain","points":[
  {"name":"bassin","position":[0.5,0.6],"parent":null,"role":"articulation majeure"},
  {"name":"torse","position":[0.5,0.4],"parent":"bassin","role":"point"},
  {"name":"cou","position":[0.5,0.25],"parent":"torse","role":"articulation majeure"},
  {"name":"tête","position":[0.5,0.2],"parent":"cou","role":"tête"}
]}
```

Les positions `[x,y]` sont normalisées sur l’image entière, entre 0 et 1. Les noms des points doivent être uniques dans chaque squelette. Les annotations précédentes sans squelette restent compatibles. Lumen exploite ces métadonnées dans son conditionnement textuel et la pondération spatiale de sa loss de diffusion existante, en entraînement comme en validation (voir le guide des datasets).

### Lier des éléments et personnaliser la structure

Dans chaque point, **Entités liées à ce point** permet de cocher plusieurs entités (par exemple une main liée à la personne et à un objet tenu). Les associations restent indépendantes des boîtes ; si le point et la boîte cible sont placés, un trait pointillé les relie. Les références suivent le renommage des entités et sont retirées à leur suppression.

**Liaisons libres entre points** ajoute autant de segments que nécessaire, avec un nom optionnel. Plusieurs liaisons par point, branches et cycles sont possibles, en complément du champ **Relié à** existant. Le modèle humain est entièrement éditable : ajouter, renommer, supprimer et repositionner ses points, effacer une position, modifier les liaisons et renommer le squelette. Le squelette personnalisé permet la même édition à partir de zéro, pour des personnes, animaux, objets ou structures abstraites.

Les associations sont stockées dans `points[].entities` (liste d’identifiants d’entités), les segments supplémentaires dans `skeleton.edges` (`from`, `to` : noms de points ; `label` : nom libre). Ces champs sont optionnels, pour conserver les anciens fichiers.

### Ajouter une queue

**+ Queue** ajoute un membre prêt à placer : base, deux segments intermédiaires et extrémité, reliés en chaîne. La base est attachée à `hanche`, `bassin` ou `pelvis` si ce point existe ; sinon, choisir son attache avec **Relié à**. Le bouton crée un squelette personnalisé si l’entité n’en possède pas encore. Plusieurs queues peuvent être ajoutées avec des noms distincts. Chaque point reste renommable, déplaçable, supprimable et associable aux entités ; **+ Point nommé** permet de détailler davantage la courbure. Le format JSON reste celui des points et liaisons déjà pris en charge par Lumen.

### Simuler la cohérence des attaches

Activer **Vérifier les liens squelette → entité** dans le panneau **Simulation des attaches**. Les attaches sont recalculées pendant l’édition et superposées avec quatre couleurs : vert **Plausible**, jaune **Ambigu**, rouge **À corriger**, gris **Non vérifiable**. Chaque résultat explique son raisonnement ; **Voir cette attache** sélectionne le squelette et met en évidence le point et la boîte cible.

La simulation mesure la distance du point au bord le plus proche de la boîte cible, en tenant compte des dimensions de l’image. La tolérance est réglable de 0 à 10 % de sa diagonale (3 % par défaut). Un point dans la boîte ou assez proche est plausible ; une boîte concurrente aussi proche rend le résultat ambigu. Une cible éloignée est signalée et une autre entité proche peut être proposée. **Remplacer par…** modifie uniquement le lien explicitement choisi ; il faut ensuite sauvegarder.

Les points racines (sans parent ni liaison libre entrante) vérifient aussi leur attache à l’entité propriétaire du squelette. Les autres points sans association explicite peuvent dépasser sa boîte, notamment les queues. Les cibles volontairement liées au même point et le propriétaire ne sont pas considérés comme des concurrents. Un point non placé, une boîte absente ou une image non chargée produit **Non vérifiable**.

Cette aide simule une cohérence géométrique ; elle ne reconnaît ni le contenu de l’image ni l’anatomie, et un lien plausible demande votre vérification visuelle. L’activation de la simulation et ses diagnostics ne modifient pas le JSON et ne valident pas automatiquement l’annotation.

Test des règles de simulation :

```sh
node annotator/tests/skeleton-links.cjs
```

### Contexte fourni aux modèles

Les bbox, rôles, squelettes et relations sauvegardés entrent dans le contexte textuel natif des modèles conditionnés. Les identifiants maintiennent les références entre entités et points. Ce contexte reste actif même si la pondération de loss spatiale vaut zéro. `Mimir.Model.conditioning_prompt(caption, annotation)` permet d’obtenir la représentation exacte pour la tokenisation ou la génération. Lumen et les entraînements VAE conditionnés refusent une séquence trop courte pour le contexte annoté ; augmenter respectivement `text_seq_len` et `seq_len` selon l’erreur. Les diagnostics du simulateur restent une aide d’édition et ne sont pas transmis comme des vérités au modèle.

### Nature des points du squelette

Le sélecteur « Nature du point » distingue la tête, les membres de support
(pieds), de saisie (mains), les articulations majeures (hanches) et les points
ordinaires. Les associations aux entités précisent les éléments tenus ou les
appuis. Le champ optionnel `points[].role` conserve ce choix ; les anciens
points sans rôle sont présentés selon leur nom.

Sur une tête, « Positionner le calque du visage » ajoute les deux yeux, les deux
oreilles, le nez et la bouche. Cliquez au centre du visage pour placer cet
ensemble, puis glissez chaque détail pour ajuster sa position. Le bouton permet
aussi de repositionner les six détails existants. Ces points sont enregistrés
comme enfants de la tête, avec le rôle `détail facial`.

Vérification : `node annotator/tests/skeleton-roles.cjs`.

## Index Mímir automatique

La création d'un dataset initialise `dataset.index.json`. L'import terminé et chaque ouverture/rescan composent un index des images, de leurs annotations JSON et des masques associés sans ambiguïté. Les masques ne deviennent pas des images d'entraînement distinctes. Les documents annexes restent exclus.

L'index utilise le schéma natif `mimir.dataset_index` version 1, le profil `annotations` et le format `annotated_images_v1`. Tous les exemples sont initialement dans `train` ; `validation` et `test` restent vides. Aucun découpage aléatoire n'est imposé. Les partitions déjà attribuées dans cet index sont conservées lors des rescans ; seules les nouvelles images vont dans `train`. Les chemins relatifs, tailles et SHA-256 permettent de déplacer le dataset et de détecter un fichier modifié.

La sauvegarde d'une annotation actualise son entrée dans l'index sans recalculer toutes les empreintes d'images. Le bouton **Ouvrir / rescanner** reconstruit l'index complet après des modifications externes. Un index appartenant à un autre outil est conservé avec un avertissement. Les index des dossiers importés ne sont pas copiés : ils sont régénérés pour le dataset destination.

Le loader Mímir lit directement le dossier ou `dataset.index.json`, charge les images et leurs annotations à la demande et conserve les boîtes, classes, relations et squelettes. Le profil d'images est refusé par le préparateur causal de texte.

```lua
local ok, count = Mimir.Dataset.load("/chemin/mon-dataset", 64, 64, 1)
assert(ok, count)
```

Test HTTP et lecture native optionnelle : `MIMIR_BIN=/chemin/vers/mimir python3 annotator/tests/smoke.py`.

## Réparation et annotation multimédia

**Ouvrir / rescanner** répare automatiquement les problèmes déterministes. **Réparer ce dataset** relance cette même opération sur le dossier saisi, y compris pour un dataset déjà constitué. Le bilan affiche les corrections et les fichiers restant à vérifier.

- Les collisions de noms sans extension sont résolues par un suffixe (`photo.jpg` et `photo.png` deviennent, par exemple, `photo.jpg` et `photo_png.png`). Si un JSON partagé désigne explicitement un fichier, celui-ci conserve son nom. Une association ambiguë reste signalée ; elle n'est pas devinée. Les octets des médias sont conservés, les noms peuvent changer. L'historique et les partitions de l'index Annotator suivent ces renommages.
- Les anciens sidecars `photo.jpg.json` sont copiés vers `photo.json` si la destination est libre. Les sources restent disponibles.
- Pour les annotations reconnues, les champs structurels manquants reçoivent leurs valeurs vides ou non vérifiées, puis le nom du média, les dimensions réelles des images et les boîtes normalisées inversées ou dépassant les bords sont corrigés. Les boîtes dégénérées, références invalides et documents étrangers restent à vérifier. Les dimensions des boîtes du composeur en pixels ne sont pas remplacées lorsqu'un changement de repère est ambigu.
- Chaque JSON remplacé conserve une copie `*.repair-<identifiant>.bak`. Un nouveau scan sans changement ne crée pas d'autres sauvegardes. Aucune image n'est redimensionnée : aucune résolution cible n'est imposée.

Le composeur importe maintenant des datasets mixtes : images JPG/JPEG/PNG/WebP/BMP, textes UTF-8 TXT/MD/CSV, vidéos MP4/WebM/MOV/MKV et audio WAV/MP3/OGG/FLAC/M4A. La lecture audio/vidéo dépend des codecs du navigateur ; le serveur accepte les requêtes par plages d'octets pour la navigation temporelle.

Le texte source est affiché sans interprétation HTML. Sélectionner un passage puis **Annoter le texte sélectionné** crée une entité avec `text_span: {start, end, text}` ; les indices comptent les caractères Unicode, fin exclue. Les passages sont vérifiés à la sauvegarde. L'aperçu et le préremplissage sont limités à 64 Kio ; le fichier source reste complet. L'import texte accepte jusqu'à 16 Mio.

L'audio et la vidéo disposent d'un lecteur et d'un éditeur de transcription ou description par segments `segments: [{start, end, text}]` en secondes. **+ Segment à la position courante** initialise le début ; début, fin et texte restent éditables. Les durées incohérentes sont refusées ; si `ffprobe` est disponible, la durée réelle borne les segments. Les entités, attributs et relations restent éditables pour chaque média.

Le préremplissage exploite les annotations existantes du composeur (classes et boîtes), les masques associés, le texte source et, à défaut, le nom du fichier. Avec Tesseract installé dans `/usr/bin/tesseract`, les nouvelles annotations d'images reçoivent automatiquement les mots reconnus avec leur zone OCR. **Détecter et préremplir** lance aussi, à la demande, le modèle de vision Ollama local `qwen3-vl:2b` par défaut, sans plafond explicite de génération. Pour limiter le coût de l'analyse, seul un aperçu JPEG réduit selon la [Configuration des agents](#configuration-des-agents), à 1024 px maximum par côté par défaut et en conservant les proportions, est envoyé au modèle ; l'image originale et les coordonnées normalisées des annotations ne sont pas modifiées. Cette limite est également appliquée côté serveur avant chaque envoi à Ollama, y compris sans aperçu navigateur. Avec les réglages par défaut, une image de 2040 × 2880 devient ainsi 725 × 1024 pour l’analyse. L'OCR continue à utiliser l'image originale. Le modèle propose une description française détaillée des éléments visibles, de leur apparence, posture, positions relatives, couleurs, décor, cadrage et lumière, ainsi que des entités avec boîtes, l'éclairage et la composition. S'il reconnaît avec confiance un personnage d'une œuvre ou une personnalité, il suggère aussi son nom et l'œuvre ou le contexte dans les champs d'identité ; en cas de doute, ces champs restent vides. À chaque clic, la description principale proposée remplace celle déjà renseignée. Le modèle propose aussi des attributs visuels et des relations entre les entités détectées. `ANNOTATOR_VISION_MODEL` définit le modèle initial des datasets sans réglage enregistré, par exemple `qwen3.5:latest` ou `llava:latest`, ou `off` pour désactiver initialement la vision. `llama3.2-vision` utilise `mllama` et peut échouer avec des versions de `llama-server` qui ne la prennent pas en charge. Installer et démarrer Ollama séparément. `ANNOTATOR_OLLAMA_URL` peut changer le port, mais doit rester une adresse de boucle locale. Les images ne sont pas envoyées à un service externe.

Pour un personnage, les champs facultatifs **Espèce**, **Catégorie de locomotion ou appui** et **Description anatomique visible** sont dans le panneau **Identification**. Le modèle peut suggérer l’espèce reconnaissable (y compris mythologique ou fantastique), une catégorie observable comme plantigrade, digitigrade ou ongligrade, et une description anatomique explicite des seules parties visibles. Il ne doit pas déduire les parties cachées ou ambiguës. Les valeurs sont enregistrées dans `character.species`, `character.locomotion_category` et `character.anatomy` ; elles sont distinctes de l’identité reconnue (`identity`) et des annotations `stance` propres à un point de squelette. Vérifier les suggestions avant sauvegarde.

Les valeurs présentes dans l’éditeur sont transmises au modèle à chaque clic, **même avant sauvegarde** : description, personnage et œuvre, anatomie, entités, attributs, relations, éclairage et composition. Elles guident la nouvelle description et les propositions. Le nom du personnage et le titre de l’œuvre déjà saisis sont conservés séparément ; le modèle peut compléter un champ vide sans remplacer l’autre. Une **œuvre seule**, sans personnage nommé, peut être saisie et sauvegardée. L’appel API sans contexte d’éditeur réutilise les informations du sidecar ; un contexte explicitement vidé reste prioritaire sur ce sidecar.

Par défaut, la requête Ollama demande explicitement **16 384 tokens de contexte**, pour inclure l’image, les consignes, les champs saisis et la réponse structurée. Le champ **Contexte initial** de Configuration permet de régler cette valeur entre 1 024 et 65 536 tokens ; `ANNOTATOR_VISION_CONTEXT` fournit la valeur initiale lorsque le dataset n’a pas encore de réglage enregistré. Si Ollama indique le nombre de tokens d’une requête trop longue, Annotator peut refaire **un seul essai** avec un contexte plus grand, plafonné à 65 536 tokens, sans retirer les informations saisies. Un serveur qui reste limité malgré la taille demandée renvoie une erreur explicite. Une analyse refusée, indisponible ou sans nouvelle description laisse l’éditeur dans son état précédent et affiche une erreur, sans annoncer une réécriture réussie.

La partie **Identification** utilise les cinq champs retournés par le modèle : personnage, œuvre, espèce, locomotion et anatomie visible. Les sections `identity` et `character`, avec leurs champs textuels, sont obligatoires dans la réponse structurée ; une section manquante ou invalide provoque une erreur explicite. Pour un personnage visible, les caractéristiques physiques discernables sont demandées même si son nom est inconnu. Les données indiscernables peuvent rester vides. Les valeurs saisies dans ces cinq champs sont conservées et les champs vides sont complétés ; le bilan indique combien ont été remplis.

Les propositions automatiques ne sont pas vérifiées. **Détecter et préremplir réécrit la description principale à chaque clic**, même après une saisie manuelle ou un préremplissage précédent, et retire sa coche de vérification. Les attributs et relations proposés sont ajoutés sans doublon ; leurs références sont adaptées aux identifiants des entités conservées ou ajoutées. Les relations nouvellement ajoutées restent à vérifier. Les entités existantes conservent leurs données ; une détection qui les recouvre réutilise leur identifiant. Les autres champs de contexte ne sont complétés que s'ils sont vides. **Annuler / Rétablir** couvre aussi ce préremplissage. Pour l’image ouverte dans l’éditeur, rien n'est enregistré avant **Sauvegarder** ; le mode série décrit plus bas sauvegarde ses nouvelles propositions séparément. L'OCR lit les textes dans les images ; aucune transcription audio ni reconnaissance de parole n'est effectuée automatiquement.

`/usr/bin/ffprobe` fournit durée, dimensions vidéo, fréquence et canaux audio. Tesseract, Ollama et OpenCV sont des outils locaux facultatifs ; l'absence du moteur de vision ou de l'OCR est signalée dans l'interface, et l'absence d'OpenCV désactive le détourage assisté. Les médias destinés à Ollama passent par HTTP sur la boucle locale ; aucun serveur distant n’est accepté par cette configuration.

L'index garde le profil natif `annotations` / `annotated_images_v1` pour les images. Les autres médias sont catalogués séparément dans `media` / `annotated_media_v1`, avec leurs JSON et empreintes. Ce nouveau profil sert au composeur ; le loader d'entraînement natif ne le prend pas encore en charge. Le scan conserve les partitions existantes et ajoute les nouveaux fichiers à `train`.

Tests du navigateur filesystem et de l’interface réelle (Chrome installé) : `node annotator/tests/dataset-browser.cjs` et `node annotator/tests/multimedia-browser.cjs`. `CHROME_BIN` et `PHP_BIN` permettent de sélectionner les exécutables.

## Choisir le type et convertir les images à la création

Le formulaire demande explicitement **Texte**, **Images**, **Vidéo**, **Audio** ou **Mixte** avant la création. Le sélecteur de fichiers s'adapte au choix ; le navigateur et le serveur refusent les médias d'un autre type. Les annotations JSON et résumés du composeur restent importables. Le choix est conservé dans `.annotation_config.json` et s'applique aussi après réouverture. Les datasets antérieurs sans ce fichier restent mixtes et bénéficient aussi de la conversion automatique au scan.

Pour **Images** et **Mixte**, le mode par défaut **Automatique** conserve les PNG/JPG/JPEG et convertit les autres images en PNG, à l’import comme au scan d’un dataset existant. Les options **PNG** et **JPEG** permettent en plus de convertir les PNG/JPEG importés dans le format choisi ; les autres formats restent normalisés en PNG. Les anciennes configurations WebP/BMP sont encore lisibles et leurs imports sont désormais normalisés en PNG.

La conversion utilise ImageMagick (`/usr/bin/convert`, et `/usr/bin/identify` pour les formats que PHP ne sait pas inspecter), conserve les dimensions et adapte l’extension. La transparence devient un fond blanc lors d’une conversion explicite vers JPEG. Les GIF animés et images multipages utilisent la première image. Les masques gardent leurs octets et leur format d’origine. Les sidecars canoniques conservent leur nom ; les anciens noms avec extension suivent celle de l’image convertie. Les champs de nom dans les annotations reconnues sont corrigés au scan. Les fichiers externes sélectionnés restent intacts. Une collision avec un contenu différent est signalée, aucun fichier existant n’est écrasé. En cas d’échec au scan (codec absent, image illisible, permissions), l’original reste en place et un avertissement explique le problème.

Une conversion échouée n'importe pas l'image source à la place du format choisi. La conversion est limitée à 40 mégapixels et quinze secondes par image. Les fichiers temporaires sont supprimés après l'import. Les fichiers internes de configuration, d'historique et d'index ne sont pas recopiés lors de l'import d'un dossier.

**Description naturelle → Description principale** est facultative. Effacer le champ puis sauvegarder conserve `captions.primary: ""` et l'annotation reste comptabilisée après un rescan. Le préremplissage automatique reste une suggestion éditable. Les textes OCR, passages textuels et descriptions de segments renseignés gardent leurs propres règles de validation.

## Couleurs, relations et visibilité des tracés

Chaque **identité suivie** possède une couleur distincte associée à son ID de suivi. Elle reste la même entre ses occurrences, même si son nom change. La palette est mémorisée dans le navigateur pour ce dossier de dataset. Chaque **rôle d’entité** et chaque **nature de point de squelette** possède également sa couleur : une légende apparaît au-dessus de l’image, avec des pastilles dans les fiches. Le contour d’un personnage suivi utilise sa couleur d’identité ; un trait discontinu indique aussi son rôle. La sélection épaissit le contour sans changer sa couleur.

Les relations définies sont dessinées avec une **flèche du sujet vers l’objet** et leur prédicat (`tient`, `regarde`, etc.). Le rendu suit immédiatement la modification des relations et le déplacement des éléments. Les relations multiples et les relations d’une entité vers elle-même ont des courbes distinctes. Une entité doit avoir une boîte, un masque ou des points de squelette placés pour que son lien soit dessiné ; les relations sans position restent conservées dans le formulaire et le JSON.

Dans **Tracés sur l’image**, utiliser **Afficher les tracés** pour tout masquer ou réafficher. Les cases **Boîtes**, **Masques**, **Squelettes et attaches**, **Maillages du visage**, **Relations** et **Libellés** contrôlent les catégories séparément. Ces préférences sont mémorisées dans le navigateur. Chaque fiche d’entité dispose aussi d’**Afficher le tracé**, valable pour l’image courante : masquer l’entité masque ses formes, son squelette et les relations qui la concernent. Les formes masquées ne peuvent pas être sélectionnées ou déplacées sur le canvas. Une action explicite de dessin réactive la catégorie nécessaire.

Ces commandes changent uniquement l’affichage : elles ne suppriment pas les annotations, ne changent pas le statut de sauvegarde et n’ajoutent aucun champ de couleur ou de visibilité au JSON.

Vérification des palettes, géométries et relations : `node annotator/tests/overlays.cjs`. Le test `node annotator/tests/multimedia-browser.cjs` vérifie aussi le rendu effectif, la mise à jour des relations, le masquage et l’intégrité des annotations dans Chrome.


## Articulations et maillage facial

Le preset humain représente les **articulations**, et non le milieu d’un bras ou d’une jambe : `épaule → coude → poignet → main` et `hanche → genou → cheville → pied`. Positionner chaque articulation en son centre visible. Le torse et le bassin sont des repères d’axe ; mains et pieds restent les extrémités de saisie/support. Gauche et droite sont celles du personnage, donc inversées à l’écran pour un personnage vu de face. Tous les noms, rôles et liens restent modifiables.

Pour un ancien squelette nommé **humain**, utiliser **Compléter / corriger les articulations**. Les points manquants sont ajoutés sans position inventée ; les positions existantes, liens aux entités et liaisons libres sont conservés. Les anciens `bras` et `jambe` deviennent des coudes et genoux lorsqu’aucun point homonyme n’existe : **vérifier leur placement**, car l’ancien nom ne prouve pas qu’ils étaient déjà sur l’articulation. La modification n’est enregistrée qu’après sauvegarde.

Pour le visage :

1. Sur le point de nature **tête**, cliquer **Positionner le calque du visage** puis sur le centre du visage.
2. Ajuster les deux yeux, le nez, la bouche et les deux oreilles avec **Placer / Replacer** ou en glissant les points. Le placement initial est une proposition de face, pas une détection automatique.
3. Le **maillage 2D de cinq triangles** se dessine automatiquement à partir des repères disponibles et suit leur déplacement. Le compteur indique le nombre de repères et de facettes présents ; des points alignés/confondus ou des facettes repliées invitent à vérifier la géométrie. Ce diagnostic n’interdit pas une pose de profil ou atypique.
4. Utiliser **Maillages du visage** pour masquer/réafficher le maillage indépendamment des points du squelette. Le réglage ne modifie pas les annotations.

Le maillage est un repère de construction transparent, **pas le contour réel de la peau, une segmentation validée ou une reconstruction 3D**. Il est recalculé après rechargement à partir des positions sauvegardées. Les points faciaux ajoutés portent un identifiant `facial_feature` (`eye_left`, `eye_right`, `nose`, `mouth`, `ear_left`, `ear_right`) afin de conserver leur fonction si leur nom est personnalisé. Les anciens points nommés `tête · œil gauche`, etc., restent reconnus sans cet identifiant.

Tests : `node annotator/tests/skeleton-model.cjs`, `node annotator/tests/skeleton-roles.cjs`, `node annotator/tests/multimedia-browser.cjs` et `python3 annotator/tests/smoke.py`.

## Marqueurs orientés des mains et des pieds

Les mains portent un pictogramme de paume/doigts et les pieds un pictogramme de semelle/talon. Leur couleur suit la nature du point. **Marquage** permet de choisir explicitement **Point classique**, **Main · poignet → doigts** ou **Pied · talon → orteils**, y compris pour des points personnalisés. Les anciens fichiers sans ce champ restent lisibles ; leur nom ou leur rôle fournit le marquage affiché, sans modifier le JSON au chargement.

Chaque main ou pied propose **Type d’appui** : **Non précisé**, **Digitigrade**, **Plantigrade** ou **Onguligrade**. Le choix est propre à chaque membre et reste possible avant son placement. Il ajoute le champ optionnel `stance` au point (`digitigrade`, `plantigrade` ou `unguligrade` dans le JSON). **Non précisé** supprime ce champ ; les anciens fichiers et les nouveaux squelettes ne reçoivent aucune valeur automatique. Le libellé du point sur l’image affiche le choix lorsque les libellés sont visibles.

Ce type d’appui est indépendant du rôle, du marquage et de la direction. Changer le pictogramme ne supprime pas un choix existant ; son menu reste alors disponible pour le modifier ou l’effacer. Mímir conserve et valide ce champ, et l’ajoute au conditionnement des modèles et à la légende Viz. Il ne modifie ni les positions, ni les flèches, ni les pondérations spatiales à partir de ce seul choix.

Après placement du point, cliquer **Tracer la direction** :

1. Main : cliquer au **poignet**, puis vers le **bout des doigts**.
2. Pied : cliquer au **talon**, puis vers les **orteils**. La cheville n’est pas utilisée comme talon par défaut.

Le carré représente le départ, la pointe de flèche l’arrivée. Les deux poignées peuvent être déplacées séparément. Le point principal conserve sa position et son rôle d’origine ; le déplacement de ce point translate la flèche entière en conservant son orientation et sa longueur. La translation est bornée pour garder les deux extrémités dans l’image. Les origines sont des positions indépendantes : déplacer un autre point du squelette ne les recale pas automatiquement.

**Échap** annule le placement ou le geste en cours. Avant le second clic, la nouvelle flèche n’est qu’un aperçu. **Redéfinir la direction** remplace les deux extrémités, **Effacer la direction** retire uniquement l’orientation. Effacer la position ou choisir **Point classique** retire également cette orientation. Masquer les squelettes ou l’entité masque les flèches et annule un geste inachevé. Si une poignée se superpose à une articulation, utiliser **Replacer** dans la ligne de l’articulation pour déplacer celle-ci.

Le curseur indique le tracé actif avec un réticule et un pictogramme : boîte, masque de décor, personnage suivi, zone OCR, point du squelette ou repères du visage. Les mains et les pieds ont leurs propres marqueurs ; pendant leur orientation, le curseur distingue **poignet / doigts** et **talon / orteils**. Un libellé près du pointeur précise l’action et, pour un point à placer, son nom. Le survol d’un repère ou d’une boîte affiche une main, le déplacement une main fermée et les poignées des boîtes indiquent leur axe de redimensionnement. Les marges de l’image et les tracés masqués restent hors dessin ; **Échap** rétablit immédiatement le curseur correspondant à la sélection.

### Interprétation native dans Mímir

Le lecteur natif conserve le JSON, accepte `captions.primary: ""` et valide les champs `role`, `marker`, `facial_feature` et `direction` des points. Les anciens fichiers sans ces champs restent lisibles : les noms et rôles fournissent les mêmes valeurs par défaut que l’éditeur, sans réécrire les annotations. Un `marker: "point"` explicite désactive l’orientation affichée et utilisée, même si un ancien champ `direction` subsiste.

`Mimir.Model.conditioning_prompt(caption, annotation)` transmet aux modèles conditionnés les natures de points, les repères faciaux et les directions **ordonnées**. Les coordonnées sont normalisées sur l’image entière, avec x vers la droite et y vers le bas ; pour le squelette humain et les repères faciaux, gauche/droite désignent le personnage. Les origines des flèches sont indépendantes des articulations et des parents : Mímir ne remplace jamais un talon par une cheville ni un poignet par le point de la main. Les repères non placés n’acquièrent aucune position automatique.

Les directions actives ajoutent leurs segments aux zones de pondération spatiale existantes, en entraînement et en validation. La pondération ne distingue pas à elle seule les deux sens d’un segment ; cet ordre est fourni dans le contexte textuel. Les fichiers sans directions gardent leurs pondérations précédentes. La Viz native affiche les marqueurs orientés et les facettes du visage sous forme filaire. Les couleurs, curseurs et préférences d’affichage restent des aides de l’interface.

Cette prise en charge fournit des annotations au modèle ; elle ne donne pas une compréhension anatomique acquise à un checkpoint non entraîné, et n’ajoute ni tête de prédiction de pose ni masque de segmentation du visage.

La direction est une annotation **2D**, non une orientation 3D ou une détection automatique. Elle n’est pas déduite d’une liaison parent/enfant. Le champ optionnel reste compatible avec les anciennes annotations :

```json
{
  "name": "main gauche",
  "parent": "poignet gauche",
  "role": "saisie",
  "marker": "hand",
  "position": [0.5, 0.5],
  "direction": {"from": [0.45, 0.48], "to": [0.55, 0.52]}
}
```

Les coordonnées sont normalisées sur l’image ; `from` et `to` doivent être distincts. Le calcul de l’angle à l’écran tient compte du rapport largeur/hauteur. `marker` accepte `point`, `hand` et `foot` ; les noms et les rôles restent éditables indépendamment.

Tests : `node annotator/tests/skeleton-direction.cjs`, `node annotator/tests/skeleton-stance.cjs`, tests de géométrie existants, smoke HTTP (sauvegarde/relecture et rejet des directions ou types d’appui invalides), Chrome (deux clics, poignées, translation, annulation, masquage, choix par membre et rechargement).

## Configuration des agents

L’onglet **Configuration**, dans la navigation principale à côté de **Fichiers**
et **Annotation**, fonctionne aussi avant l’ouverture d’un dataset.

Il permet de piloter les agents de vision/préremplissage, d’OCR et de
positionnement du squelette. Vision et positionnement partagent le modèle
Ollama choisi ; l’OCR utilise Tesseract. Chaque agent peut être activé séparément.
Avec la vision désactivée, la détection peut encore ajouter les zones OCR et
conserve la description existante.

Les champs **Adresse Ollama**, **Modèle**, **Contexte initial**, **Délai maximal**
et **Température** alimentent les prochaines requêtes.

| Réglage | Valeur initiale par défaut | Limites |
| --- | --- | --- |
| Contexte | 16 384 tokens | Entier de 1 024 à 65 536 |
| Délai HTTP | 240 secondes | Entier de 10 à 600 |
| Température | 0,1 | Nombre de 0 à 2 |
| Hauteur d’aperçu | 1 024 pixels | Entier de 1 à 1 024 ; largeur plafonnée à 1 024 |
| Prompt système | Consignes affichées dans l’éditeur | Au plus 65 536 octets UTF-8 |

Le modèle se sélectionne
dans la liste des modèles installés renvoyée par Ollama (`GET /api/tags`).
**Actualiser les modèles Ollama** recharge cette liste, notamment après un
changement d’adresse. Si Ollama est indisponible, le réglage actuel reste affiché
et un message explique l’échec du chargement.

Le champ **Hauteur maximale des images pour Ollama (pixels)** accepte un entier
entre 1 et 1024 (1024 par défaut). Le redimensionnement conserve les proportions,
sans agrandir les petites images ; la largeur reste plafonnée à 1024 pixels.
Avec une hauteur de 512, une image de 2040 × 2880 devient 363 × 512. Cette valeur
s’applique aux aperçus de détection et aux recadrages de pose, ainsi qu’aux appels
sans aperçu navigateur. Les originaux et les coordonnées normalisées sont conservés. Les boîtes retournées par Ollama sont conservées en coordonnées normalisées `[0,1]`, puis projetées sur les dimensions réelles de l’image originale lors de l’affichage. Elles ne restent donc pas aux dimensions de l’aperçu réduit.

**Appliquer les réglages** enregistre tous les paramètres dans
`dataset.index.json`, sous `annotator.agent_settings`. Ils sont restaurés à la
réouverture du dataset, y compris dans une nouvelle session. Chaque dataset
conserve ses propres réglages ; les profils et les partitions de l’index sont
préservés. Avant d’ouvrir un dataset, les réglages restent uniquement en session.
**Recharger les réglages** affiche les valeurs enregistrées. Les variables
d’environnement servent de valeurs initiales aux datasets sans configuration.

La configuration utilise la même protection locale et CSRF que les autres API.
Les adresses de services distants, les réglages inconnus et les valeurs hors
limites sont refusés. Elle n’est pas enregistrée dans les annotations des médias.

Le champ **Prompt système du préremplissage** affiche les consignes complètes
utilisées par défaut. Elles sont modifiables et enregistrées avec les autres
paramètres dans l’index. Le texte effectivement enregistré est transmis dans
`system`, séparément du contexte saisi dans l’éditeur et de l’image. Un prompt
personnalisé est aussi utilisé pour l’assistance de pose ; les consignes par défaut
du préremplissage ne remplacent pas celles de la pose. Un champ vide utilise le
prompt système défini par le modèle.

### Préremplissage Ollama en série

Après ouverture du dataset, cliquer sur **Lister les éléments non annotés**,
choisir le **Nombre d’images par lancement**, puis **Préremplir avec Ollama en série**.
La liste couvre le dossier ouvert et ses sous-dossiers ; seuls les médias image
sont envoyés au modèle de vision configuré. Les requêtes se succèdent une par une.
Chaque suggestion réussie est sauvegardée immédiatement dans son JSON, avec
`quality.caption_verified=false`, et reste à vérifier dans l’éditeur.
Les JSON existants et l’image courante si elle contient des modifications non
sauvegardées sont ignorés. Une erreur sur une image est affichée et la série
continue. **Arrêter après cette image** termine et sauvegarde l’image en cours ;
**Annuler la requête** interrompt la requête active et arrête la série.
La page doit rester ouverte pendant le traitement. Après interruption, relister
les éléments permet de lancer une nouvelle série sans reprendre les JSON déjà
sauvegardés. Les annotations concurrentes sont protégées par le contrôle de révision.

Vérification de la file : `node annotator/tests/batch-prefill.cjs`.


### Portée des vérifications

Les commandes ci-dessus permettent de reproduire les contrôles sur des médias
synthétiques et des répertoires temporaires. Les tests de navigateur nécessitent
un Chrome/Chromium disponible ; les tests API lancent leurs services PHP et
Ollama simulé sur la boucle locale. Une réussite de ces fixtures ne remplace ni
un essai du modèle de vision choisi, ni la vérification humaine des suggestions.
Ces tests n'exploitent pas un dataset utilisateur et ne mesurent pas la qualité
d'annotation sur des données réelles.
