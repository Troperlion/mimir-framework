# `Mimir.Dataset`

Trouver rapidement le contrat API réel et les paramètres utilisables.

**Public concerné :** Développeur et utilisateur intermédiaire/avancé.

> **Prérequis**
>
> Connaître les commandes de base de Mímir.


Sources : [bridge Lua](../../src/scriptings/Lua/luaScripting/LuaScriptingTokenizerDataset.cpp),
[chargement des items](../../src/Helpers.hpp) et
[validation des annotations](../../src/DatasetAnnotation.hpp).

## Chargement

```text
Mimir.Dataset.load(dir, target_w=64, target_h=64, min_modalities=1,
                   use_cache=false, cache_path="dataset_cache.json",
                   max_ram_mb=10240, lazy_loading=true, profile="", split="train") -> (true, n) | (false, err)
```

Charge un dataset multimodal depuis un dossier. `target_w` et `target_h`
définissent les dimensions du décodage d'image. Les options de cache s'appliquent
lorsque `use_cache=true` ; `max_ram_mb` est exprimé en Mio.

Un dossier contenant `dataset.index.json` (ou le chemin direct de cet index)
utilise les fichiers explicitement déclarés par le profil et le split demandés.
Le schéma `mimir.dataset_index`, version `1`, définit `default_profile` et
`profiles`; chaque profil déclare `format` (`plain_utf8` ou
`causal_dialogue_v1` ou `annotated_images_v1`) et `splits.train`, `splits.validation`, `splits.test`.
Chaque entrée fournit `path` relatif à l'index, `bytes` et `sha256`. Le loader
vérifie tailles, chemins et absence d'alias entre splits, conserve les fichiers
en lazy loading, puis vérifie leur SHA-256 lors de la lecture du texte.
Pour `annotated_images_v1`, `path` désigne l'image et les objets optionnels
`annotation` et `mask` fournissent chacun leurs propres `path`, `bytes` et
`sha256`. L'annotation déclare `format: "mimir_annotation"` ou
`"composer_detection"`. Le loader conserve les métadonnées structurées et
vérifie les empreintes à la lecture de chaque ressource. Ce format peut avoir
un split d'entraînement vide lors de la création du dataset ; il est refusé
par le préparateur causal. L'atelier `annotator/` crée et actualise cet index.

Les documents annexes ne sont pas parcourus. Le cache générique est contourné
pour conserver le routage explicite; la limite RAM reste appliquée.
`Dataset.get()` expose `dataset_metadata` (profil, split, format, index et groupe).

### Conventions des annotations Annotor

Pour les annotations d’images, `Dataset.get().annotation` conserve les champs
structurés, y compris les extensions de métadonnées. Les annotations partielles
sont acceptées : `image`, `captions`, `captions.primary`, les identifiants,
les champs OCR, les liens et les autres sections peuvent être absents.
Un objet vide ou limité à `image` est également une annotation valide.
Les valeurs fournies doivent respecter leurs types ; une géométrie complète
doit respecter ses coordonnées et ses dimensions. Si `image` est renseigné,
son nom doit correspondre à celui du fichier associé.

`item.text` contient exactement `captions.primary`, ou une chaîne vide quand
ce champ manque. Une annotation structurée reconnue reste prioritaire sur un
ancien fichier `.txt`, même sans caption. Les alternatives ne remplacent pas
la valeur primaire dans `item.text` : elles restent accessibles dans
`item.annotation.captions.alternatives`. Les JSON historiques sans champ
d'annotation reconnu restent des modalités texte brutes.

```json
{
  "captions": {"alternatives": ["Une forêt au bord d'une rivière"]},
  "identity": {"work": "Carnet de voyage"}
}
```

Cet exemple fournit une description alternative tout en laissant la primaire
et le nom de personnage inconnus. Aucun texte, identifiant ou masque n'est
inventé pour compléter les champs absents. Les métadonnées d'un masque ou
d'un squelette incomplet restent disponibles ; les pondérations spatiales
n'utilisent que les régions exploitables. De même, une relation dont les
extrémités n'ont pas de région associée ne crée pas de contrainte spatiale.

Les points du squelette acceptent les natures `point`, `tête`, `support`,
`saisie`, `articulation majeure` et `détail facial`. Le marquage `marker`
accepte `point`, `hand` et `foot`. Les clés `facial_feature` sont `eye_left`,
`eye_right`, `nose`, `mouth`, `ear_left` et `ear_right` ; elles restent
utilisables après renommage des points. Les valeurs par défaut des anciens
fichiers suivent celles d’Annotor, sans mutation du document.

Le champ optionnel `stance` d’un point décrit le type d’appui de sa main ou de
son pied : `digitigrade`, `plantigrade` ou `unguligrade` (libellé **Onguligrade**
dans Annotor). L’absence du champ correspond à **Non précisé** ; aucune valeur
n’est déduite automatiquement. Cette classification est conservée dans le
contexte de conditionnement et reste indépendante de `marker`, des coordonnées
et de `direction`. Elle ne change pas les pondérations spatiales.

`direction: {from: [x,y], to: [x,y]}` décrit deux positions 2D finies,
distinctes et comprises entre 0 et 1. La position du point et les extrémités
de sa direction peuvent être annotées séparément ; une direction incomplète
reste une métadonnée, sans segment spatial. Pour une
main, l’ordre est poignet → doigts ; pour un pied, talon → orteils. Aucune
origine n’est déduite du parent. Un marquage explicite `point` désactive la
direction. Les coordonnées concernent l’image entière (x à droite, y vers le
bas) ; les côtés du squelette humain et du visage sont ceux du personnage.

`Mimir.Model.conditioning_prompt(item.text, item.annotation)` expose ces
conventions aux modèles conditionnés, même sans description principale et
avec une pondération spatiale désactivée. Le VAE prépare également son
tokenizer sur ce contexte lorsque la description est vide. Les segments de
direction actifs rejoignent les régions de supervision existantes ; les
anciennes annotations sans direction conservent leurs poids. La Viz ajoute
les flèches et le maillage facial filaire sans modifier les tenseurs.

Ces métadonnées alimentent le conditionnement et les objectifs existants ;
elles ne constituent pas une tête de prédiction anatomique. Le profil
multimédia `annotated_media_v1` de l’éditeur reste distinct du profil image
`annotated_images_v1` et n’est pas pris en charge par ce lecteur d’entraînement.

### Sélection des descriptions pour Lumen

Le chargement conserve les images sans description. C'est l'entraîneur Lumen
qui applique `--item-type described` : texte primaire ou sidecar texte non
blanc, ou au moins une alternative non blanche. Une identité, des tags, des
boîtes ou un masque seuls ne satisfont pas ce filtre. Les modes `all`,
`annoted` et `no-annoted` restent disponibles, avec leurs règles de sélection.

Lumen choisit une caption primaire ou alternative distincte de façon
reproductible selon la graine du pas, sans réécrire le sidecar. La sélection
précède la préparation du tokenizer, la calibration VAE et le holdout ; les
textes réservés aux splits validation/test ne participent pas au vocabulaire.
Avec `described`, la validation exige aussi une description. Les autres modes
conservent la validation sur les items annotés. Voir le
[guide d'entraînement](../02-User-Guide/04-Training.md#lumen--partitions-et-descriptions).

Les tests [annotations natives](../../Tests/test_dataset_annotations.cpp),
[supervision Lumen](../../Tests/test_lumen_annotations.cpp) et
[sélection de descriptions](../../scripts/python/tests/test_lumen_description_selection.py)
utilisent des fixtures synthétiques pour vérifier ces contrats.

```lua
local ok, n = Mimir.Dataset.load("/chemin/dataset", 64, 64, 1,
    true, "dataset_cache.json", 1024, true, "discussion", "validation")
assert(ok, n)
```

Le préparateur causal accepte également ce dossier ou cet index dans `--corpus`,
avec `--dataset-profile` pour choisir le profil. Les textes ordinaires restent
explicitement en mode préentraînement; les dialogues gardent leurs historiques
et seules les réponses cibles sont supervisées. Si un split validation est
déclaré, il remplace le holdout interne et n'est pas ajouté au corpus du BPE.
Le test n'est jamais lu par l'entraînement. Le checkpoint conserve l'identité
de l'index/profil et refuse une reprise avec un autre index.

Le modèle causal utilise maintenant par défaut un streaming par blocs pour
les index : voir [le guide causal](../02-User-Guide/12-Transformer-GPT.md#corpus-indexé-et-mémoire-bornée).
Les limites `max_corpus_bytes` (512 Mio) et `max_validation_bytes` (16 Mio)
restent celles du chemin complet en mémoire (`--dataset-streaming 0`).
Le loader générique peut indexer les fichiers sans les charger. En streaming,
la validation est lue sur un préfixe borné du split externe, avec au plus
`validate_items` exemples ; les partitions sont celles de l'index.

Le dossier racine peut être un lien symbolique. Le parcours suit aussi les
liens de fichiers et de sous-dossiers, relatifs ou absolus, y compris vers
une cible extérieure. Il conserve les chemins locaux pour associer les
modalités et sidecars. Les liens cassés et les branches cycliques sont ignorés
avec un diagnostic ; deux alias distincts restent deux groupes d'items.
Le hash du cache inclut les cibles résolues et les fichiers traversés, afin de
réindexer après changement de cible. Voir l'[exemple de liens symboliques](../02-User-Guide/03-Data.md#liens-symboliques-de-fichiers-et-de-dossiers).

Le builder `Mimir.Database` prépare le même chargement avec cache :

```lua
-- Le dossier doit déjà contenir vos données.
local loader = Mimir.Database.load("dataset/mes_images", 64, 64, 1)
local ok, count = loader.cache("dataset_cache.json", 1024, true)
assert(ok, count)
```

`Database.load(...)` seul ne charge rien : c'est l'appel `cache(...)` qui remplit
le dataset courant.

Les items peuvent contenir :

- `text_file`, `image_file`, `mask_file`, `audio_file`, `video_file` ;
- `text`, `label_candidates`, `annotation_file`, `annotation` selon les données ;
- `width`, `height`, `channels` pour les images.

## `get(index: int, load_image?: bool = true) -> table | (nil, err)`

Les indices commencent à 1. Retourne les métadonnées et le texte disponible.
Avec `load_image=true`, ajoute `image`, un tableau aplati RGB d'octets dans
`[0,255]`, et `mask` si un masque est associé. Les images animées exposent aussi
`is_animated`, `frame_count`, `loop_count`, `frame_delays_ms` et `animation_frames`
lorsqu'elles ont été décodées. `get(index, false)` évite le décodage de l'image
et du masque, tout en conservant l'accès aux chemins et au texte.

`release(index: int) -> true | (false, err)` décharge les contenus de l'item tout
en gardant son entrée dans le dataset.

## Cache de fenêtres VAEText

Le mode `all` de l'entraînement VAEText utilise le composant natif
`TextTokenCache`. Ce cache de tokens est distinct du cache d'indexation de
`Dataset.load(..., use_cache=true)` et de la file de préchargement ci-dessous.
Il n'ajoute pas de fonction `Mimir.Dataset` à appeler depuis Lua : le script
[`train_vae_texte.lua`](../../scripts/lua/training/train_vae_texte.lua) le configure
par les champs `text_window_mode`, `text_tokenization`, `text_token_cache_dir` et
`text_token_cache_block_bytes` du modèle.

Pour une source indexée, la première ouverture vérifie le SHA-256 complet en
lecture séquentielle, puis ne tokenise que les blocs demandés. Les IDs sont
persistés en int32 little-endian, avec empreintes des blocs et état lexical
pour reprendre une préparation interrompue. Les fenêtres couvrent tous les
tokens du fichier ; la dernière reçoit du padding. Les partitions restent
celles de l'index : le cache ne rassemble pas `train`, `validation` et `test`.

Une réouverture du cache vérifie l'identité du tokenizer, de l'encodage
(`words` ou `bpe-v1`) et de la source
(chemin résolu, taille, date de modification et, sous Unix, inode/device et
date de changement). Un fichier inchangé réutilise ses IDs sans relecture
ni tokenisation du texte. Chaque bloc lu est vérifié par SHA-256 ; une corruption
est refusée. La validation VAEText demande la première fenêtre au moment de
l'évaluation et peut ainsi réutiliser le même cache.
Les tokens BPE ne réutilisent jamais les anciens blocs encodés par mots,
même si le tokenizer et le fichier source sont identiques. Il n'est pas
nécessaire de supprimer les caches existants pour utiliser le correctif.

La mémoire active contient les blocs courants, l'index des blocs du fichier
et un token lexical en cours, limité à 16 Mio. En BPE, un mémo d'encodage
retient au plus 65 536 mots et 8 Mio de chaînes et d'IDs, hors structure de
la table ; les règles BPE sont préparées une fois par flux.
La taille du cache sur disque
dépend du nombre de tokens préparés. La suppression du cache hors entraînement
libère cet espace ; sa prochaine utilisation le reconstruira. Les lecteurs
natifs détiennent un verrou exclusif par source jusqu'à leur destruction.
Ce chemin lit à la demande et ne lance pas un worker de préchargement.

Le mode historique `sample` continue à utiliser la file de préchargement et
une fenêtre par fichier/époque. Voir le
[guide VAEText](../02-User-Guide/11-VAEText.md#parcours-complet-et-cache-de-tokens)
pour les budgets de pas et la reprise au prochain token.

## Préchargement en arrière-plan

En mode lazy, le lecteur prépare un nombre fixe d'échantillons d'avance, dans
une file bornée, avec un emplacement supplémentaire pour l'échantillon utilisé.
`./run_mimir.sh` fixe actuellement ce nombre à **10**, y compris si la variable
est définie dans le shell ; le défaut natif, pour un lancement direct sans
variable, reste **8**.
Un worker natif lit les fichiers, décode/redimensionne les images RGB et les
masques, et prépare le texte et les annotations. Les boucles natives de VAEConv,
VGG et du détecteur médical demandent aussi la normalisation et la disposition
HWC/CHW attendues. En mode historique `sample`, VAEText prépare la tokenisation
et le padding avec une copie stable du tokenizer ; les fenêtres aléatoires
restent sur le thread d'entraînement. Le mode `all` utilise le cache de fenêtres
à la demande décrit ci-dessus.
Les tampons de conversion sont réutilisés et les contenus natifs sont déchargés
sur le worker après leur dernière utilisation.

`get` anticipe les indices suivants en lecture séquentielle. Pour un ordre
mélangé ou une reprise à une position donnée, fournir l'ordre réel avant la boucle :

```lua
local order = { 7, 2, 2, 11, 1 } -- indices 1-based, doublons permis
assert(Mimir.Dataset.prefetch(order, true))
for _, index in ipairs(order) do
    local item = assert(Mimir.Dataset.get(index))
    -- Consommer item.image et item.text.
    assert(Mimir.Dataset.release(index))
end
local stats = Mimir.Dataset.prefetch_stats()
print(stats.hits, stats.waits, stats.wait_ms)
```

`prefetch(indices, load_image=true) -> (true, count) | (false, err)` ne change
ni l'ordre ni le nombre d'éléments consommés. Un tableau vide rétablit
l'anticipation séquentielle au prochain `get`. `load_image=false` prépare
uniquement le texte, les annotations et les métadonnées. Les boucles natives
fournissent automatiquement leur permutation ; le script Lumen fournit aussi
son ordre sauvegardé/mélangé. Les mêmes fonctions sont accessibles via les
bridges JavaScript et Rust.

`prefetch_stats() -> table` expose `enabled`, `capacity`, `queued`, `ready`,
`leased`, `loading`, `resident_bytes`, `peak_bytes`, `requests`, `hits`, `waits`,
`prepared`, `recycled`, `errors`, `buffer_growths`, `wait_ms` et `prepare_ms`.
`buffer_growths` compte les agrandissements des buffers de conversion réutilisés,
pas toutes les allocations des décodeurs. Un hit indique un échantillon déjà
prêt lors de l'appel. Les temps de préparation et d'attente sont des cumuls.

Les variables `MIMIR_DATASET_PREFETCH` (nombre d'éléments, défaut natif 8,
défaut du lanceur 10, maximum 256)
et `MIMIR_DATASET_PREFETCH_BYTES` (budget de préchargement en octets, défaut
64 Mio) sont lues au chargement. Avec un lancement direct, mettre l'une à `0`
conserve le chemin synchrone. Avec `run_mimir.sh`, qui fixe le nombre à 10,
`MIMIR_DATASET_PREFETCH_BYTES=0` permet de désactiver cette anticipation.
Le chargement explicitement eager (`lazy_loading=false` avec cache) conserve
son comportement. Les contrôles RAM du dataset et du décodeur restent actifs.
Si le prochain élément est plus grand que le budget d'anticipation, il peut
être préparé seul à la demande ; il doit encore tenir dans la RAM autorisée.

Le premier élément, un accès imprévu ou un producteur plus lent que le calcul
peuvent encore nécessiter une attente. La libération native demandée par
`release` peut être différée jusqu'au passage du worker. Les tables Lua/JSON
restent construites sur le thread du langage. Les vidéos gardent leur lecteur
de frames en streaming ; cette file ne préconvertit pas toutes leurs frames.
Un rechargement ou la fermeture du runtime arrête le worker et attend la
lecture déjà engagée, sans parcourir le reste du dataset.

Le [rapport de mesures et de validation](../04-Architecture-Internals/Runtime-Dataset-Prefetch-20261112.md)
détaille les gains CPU, la consommation mémoire et les comparaisons numériques.

## `prepare_sequences(seq_len: int) -> (bool, n|err)`

Recharge le dossier courant et prépare des séquences par mots avec padding ou
troncature à longueur fixe. Ce chemin utilise `Tokenizer::tokenize`, pas BPE.

Notes :

- Sans tokenizer, il peut retourner un succès avec zéro séquence.
- Ce chemin est conservé pour les scripts legacy. Pour le causal, utiliser
  `Model.causal_lm_prepare_corpus`, qui possède sa préparation, son BPE et ses
  masques de cibles.

## Étapes suivantes

- [Page précédente : API : `Mimir.Tokenizer`](12-Tokenizer.md)
- [Index de la documentation](../00-INDEX.md)
- [Page suivante : API : mémoire](14-Memory.md)

## Couverture Annotator dans Lumen

L’entraînement image Lumen utilise les annotations enregistrées dans les sidecars.
Le champ `item.text` et les fichiers source restent inchangés.
Les annotations peuvent être volontairement incomplètes, jusqu’à un objet JSON
vide : absence de légende, de champs d’entité, de traduction, de masque ou de
métadonnées de qualité. Ces exemples restent dans le dataset. Une légende absente
donne un texte vide ; aucune information manquante n’est inventée. Le
conditionnement utilise les champs disponibles et les objectifs spatiaux utilisent
seulement les régions et liens exploitables. Les valeurs présentes de type incorrect
ou les coordonnées invalides restent des erreurs.

| Données Annotator | Utilisation dans Lumen |
|---|---|
| `captions.primary`, `captions.alternatives` | Une légende non vide, dédupliquée, choisie par graine à chaque pas ; sélection reproductible après reprise. Validation : principale, ou première alternative non vide. |
| Entités, rôles, boîtes | Conditionnement textuel et pondération des régions sur la grille latente. |
| Masques polygonaux | Sommets complets dans le contexte ; couverture du polygone dans la pondération spatiale. |
| Masque image associé par l’index | `item.mask` transmis à la loss ; premier plan non nul pondéré 4:1 par rapport au fond, moyenne de surface vers les latents, poids normalisés et combinés aux régions. |
| Attributs et relations dirigées | Contexte avec références ; loss relationnelle et pondérations par rôle existantes. |
| OCR, traduction, langues, tags | Contexte textuel exact, région spatiale du masque OCR. |
| Identités suivies | ID et nom dans le contexte ; région du masque d’occurrence. |
| `identity`, `character` | Nom, œuvre, espèce, locomotion et anatomie dans le contexte. |
| Squelettes, parents, attaches, liens libres | Contexte et régions de loss ; les points non placés ne reçoivent pas de position inventée. |
| Repères faciaux, mains/pieds, directions, appuis | Conventions et direction ordonnée dans le contexte ; points/segments dans la pondération spatiale existante. Les facettes du visage sont dérivées des repères. |
| Éclairage et composition | Description, source et cible dans le contexte. |
| Vérifications de qualité | Compteurs dans l’audit d’entraînement sauvegardé ; ces indicateurs de relecture ne deviennent pas des propriétés de l’image ni une vérité automatiquement validée. |
| Index, profils et partitions | Train seul pour le vocabulaire, la calibration et les pas d’optimiseur. Partition `validation` explicite prioritaire ; sinon holdout historique. `test` réservé. |

Le checkpoint conserve `training_state.annotation_audit` et la source de validation.
Le journal indique la longueur effective du contexte, les pixels de masque, les
régions et les relations utilisées. Avec un encodeur préentraîné, son tokenizer
reste figé ; avec l’encodeur Transformer neuf, toutes les alternatives et leur
contexte structuré participent à l’hydratation du vocabulaire train uniquement.

Les couleurs, calques masqués, zoom, curseurs, historique de navigation et
simulations d’édition sont des aides de l’interface et ne constituent pas des
cibles d’apprentissage. Les profils texte/audio/vidéo `annotated_media_v1`
restent refusés par cet entraîneur image : Lumen ne devient pas un générateur
audio/vidéo en lisant ces métadonnées. Cette supervision ne remplace pas un
entraînement effectif ni ne garantit à elle seule une pose ou un texte OCR exact.

Vérifications : `FrameworkTest.LumenAnnotations` et
`python3 scripts/python/tests/test_lumen_annotator.py`.
