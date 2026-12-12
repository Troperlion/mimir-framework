# Scripts et outils par langage

Les scripts suivent l'organisation `scripts/<langage>/<catégorie>/<nom>`.
Choisir le langage, puis le workflow : inspection, test, benchmark, inférence,
entraînement ou outillage. Lua contient les workflows natifs détaillés ci-dessous ;
les branches JavaScript, Rust et C# utilisent les bridges du même moteur.

**Public concerné :** Débutant qui apprend par l’exécution, utilisateur qui cherche un workflow existant, ou développeur qui veut réutiliser les modules Lua du dépôt.

> **Prérequis**
>
> Exécuter les commandes depuis la racine du dépôt avec un binaire `./bin/mimir` compilé.

## Sur cette page

- [1. Convention de lancement](#1-convention-de-lancement)
- [2. Choisir une famille](#2-choisir-une-famille)
- [3. Parcours sans dataset](#3-parcours-sans-dataset)
- [4. Exemples](#4-exemples)
- [5. Templates](#5-templates)
- [6. Outils d’inspection](#6-outils-dinspection)
- [7. Conversion de checkpoints](#7-conversion-de-checkpoints)
- [8. MPK : packaging d’architecture](#8-mpk--packaging-darchitecture)
- [9. Scripts d’inférence](#9-scripts-dinférence)
- [10. Scripts d’entraînement](#10-scripts-dentraînement)
- [11. Modules réutilisables](#11-modules-réutilisables)
- [12. Dépannage](#12-dépannage)
- [Références](#références)
- [Étapes suivantes](#étapes-suivantes)

## 1. Convention de lancement

Les commandes se lancent depuis la racine du dépôt. Choisir le point d'entrée
correspondant au langage :

| Langage | Commande d'exemple |
| --- | --- |
| Lua | `./bin/mimir --lua scripts/lua/examples/inspect_vae_conv.lua` |
| JavaScript | `./bin/mimir --js scripts/js/examples/bridge_smoke.js` |
| Rust | `./bin/mimir --rust scripts/rust/examples/bridge_smoke.rs` |
| C# | `./bin/mimir --csharp scripts/csharp/examples/bridge_smoke.csx` |
| Python | `python3 scripts/python/tools/verify_docs.py` |
| Bash | `bash scripts/bash/tools/verify_api_sync.sh` |
| C++ | `cmake --build build --target mimir_bench_whole_model -j2` |

Les bridges nécessitent leurs options de compilation et leur runtime. Les
benchmarks C++ sont des cibles optionnelles définies lorsque les tests CMake
sont activés. Les SDK et les déclarations des éditeurs restent dans
[ide/](../../ide/README.md).

Forme générale pour Lua :

```bash
./bin/mimir --lua chemin/script.lua -- arguments_du_script
```

Exemple :

```bash
./bin/mimir --lua scripts/lua/tools/inspect_architectures.lua -- \
  --list vae_conv --params --layers
```

Le premier `--` sépare les options de Mímir des arguments Lua. Le runtime construit :

```lua
arg[0] = "scripts/lua/tools/inspect_architectures.lua"
arg[1] = "--list"
arg[2] = "vae_conv"
```

Les scripts qui chargent `scripts/lua/modules/args.lua` acceptent :

```text
--key value
--key=value
--flag
--no-flag
--override chemin.valeur=valeur
```

Pour afficher l’aide détectée :

```bash
./bin/mimir --lua scripts/lua/training/train_vae_conv.lua -- --help
```

## 2. Choisir une famille

Les catégories Lua se trouvent toutes sous `scripts/lua/` :

| Dossier | Rôle | Peut écrire ? | Peut demander des données ? |
| --- | --- | --- | --- |
| `scripts/lua/examples/` | exemples ciblés et lisibles | parfois | selon l'exemple |
| `scripts/lua/templates/` | base pour un nouveau workflow | si sauvegarde ou entraînement activé | optionnel |
| `scripts/lua/tools/` | inspection, conversion, packaging, rapports | souvent | checkpoint/config selon l'outil |
| `scripts/lua/tests/` | tests fonctionnels | souvent dans un chemin temporaire | certains oui |
| `scripts/lua/benchmarks/` | mesures et stress | logs/rapports possibles | généralement synthétique |
| `scripts/lua/inferences/` | utilisation des modèles et checkpoints | images/rapports possibles | checkpoint et entrées |
| `scripts/lua/training/` | entraînement et préparation du tokenizer | checkpoints, CSV, logs | selon le script |
| `scripts/lua/modules/` | bibliothèques chargées par `dofile` | dépend du module | non directement |
| `scripts/lua/debug/` | diagnostics ciblés | selon le diagnostic | selon le script |

Les exemples des bridges sont dans `scripts/js/examples/`,
`scripts/rust/examples/` et `scripts/csharp/examples/`. Les tests JavaScript
sont dans `scripts/js/tests/`.

Python regroupe les outils dans `scripts/python/tools/`, les contrôles dans
`tests/`, les audits et générateurs dans `dev/`, ainsi que les pilotes
`benchmarks/` et `colab/`. Les manifestes JSON des diagrammes sont colocalisés
avec leur générateur dans `scripts/python/docs/`. Bash rassemble ses outils dans
`scripts/bash/tools/` et ses lanceurs d'entraînement dans `scripts/bash/training/`.
Les sources des benchmarks natifs se trouvent dans `scripts/cpp/benchmarks/`.

```bash
python3 scripts/python/tools/generate_ide_helpers.py --binary ./bin/mimir --check
python3 scripts/python/docs/generate_diagrams.py --check
bash scripts/bash/tools/verify_api_sync.sh
```

L'[index des scripts](../../scripts/README.md) présente l'arborescence complète.
Les anciens chemins par catégorie n'ont pas de wrapper de compatibilité :
adapter les commandes personnelles et les imports, en conservant les arguments
existants. `config.sh` et `run_mimir.sh` restent à la racine du dépôt.

## 3. Parcours sans dataset

### Inspecter le registre

```bash
./bin/mimir --lua scripts/lua/tools/inspect_architectures.lua -- -a

./bin/mimir --lua scripts/lua/tools/inspect_architectures.lua -- \
  --list vae_conv --params --layers --stats --ops --runtime
```

Fonctions utiles :

- `-a`, `--show-archs` : architectures et dtypes ;
- `--list <arch>` : sélection ;
- `--params` : config par défaut ;
- `--layers` : graphe construit ;
- `--stats` : paramètres et estimation d’opérations ;
- `--ops` : types de layers observés ;
- `--runtime` : capacités exposées par le runtime ;
- `--json` : export structuré du registre.

### Construire depuis le registre natif

```bash
./bin/mimir --lua scripts/lua/templates/template_pipeline_args.lua -- \
  --from-registry --arch basic_mlp --no-train
```

Ce template appelle directement les API natives, après lecture de la
configuration du registre et application des options :

```text
Architectures.default_config
  → overrides de configuration
  → Model.create
  → Model.allocate_params
  → Model.init_weights
```

Le module `Args` fournit le parsing commun ; le template ne charge pas le module
pipeline. `--dataset` active l'entraînement et `--save` choisit la sauvegarde.

### Inspecter VAEConv

```bash
./bin/mimir --lua scripts/lua/examples/inspect_vae_conv.lua
```

Cet exemple construit un petit graphe avec GroupNorm et prior appris. Il ne charge aucune donnée.

### Tester la sérialisation

```bash
./bin/mimir --lua scripts/lua/tests/test_serialization_smoke.lua
```

Ce smoke test écrit des artefacts temporaires. Utilise-le pour vérifier ensemble API Lua, poids et sérialisation.

### Mesurer le runtime

```bash
./bin/mimir --lua scripts/lua/benchmarks/benchmark_official.lua -- \
  --safe --iters 1
```

`--safe` choisit un profil réduit, qui peut encore allouer plusieurs Gio selon
les cas sélectionnés. Consultez les options et le budget avant de le lancer.
Un benchmark mesure le temps ; ce n'est pas une preuve de correction
mathématique. Complétez-le par les tests C++.

## 4. Exemples

| Script | Usage |
| --- | --- |
| `scripts/lua/examples/inspect_vae_conv.lua` | structure VAEConv sans données |
| `scripts/lua/examples/example_conf_inference.lua` | exemple piloté par la globale `CONF` |
| `scripts/lua/examples/classify_vgg16_feat.lua` | classification depuis checkpoint et labels |
| `scripts/lua/examples/lora_dora.lua` | création, entraînement et rechargement d'adaptateurs |

`classify_vgg16_feat.lua` lit des images et un checkpoint. Consulte son `--help` avant exécution.

## 5. Templates

### `template_new_model.lua`

Template minimal : configuration d'un `basic_mlp`, création, allocation,
initialisation, forward et sauvegarde SafeTensors avec les API natives.

```bash
./bin/mimir --lua scripts/lua/templates/template_new_model.lua
```

Utilise-le pour apprendre le cycle bas niveau, pas comme script de production sans relecture.

### `template_pipeline_only.lua`

Pipeline minimal piloté surtout par variables d’environnement :

```bash
./bin/mimir --lua scripts/lua/templates/template_pipeline_only.lua
```

### `template_pipeline_args.lua`

Template recommandé pour commencer un nouveau script paramétrable :

```bash
./bin/mimir --lua scripts/lua/templates/template_pipeline_args.lua -- \
  --from-registry --arch transformer \
  --d-model 128 --layers 2 --heads 4 \
  --no-train
```

Pour sauvegarder :

```bash
./bin/mimir --lua scripts/lua/templates/template_pipeline_args.lua -- \
  --from-registry --arch transformer \
  --no-train \
  --save /tmp/transformer_demo.safetensors
```

### Templates `--conf`

- `template_conf_load_and_train.lua` : lit `CONF`, crée/alloue/initialise le
  modèle ; `dataset.path` active l'entraînement et `output.path` la sauvegarde ;
- `example_conf_inference.lua` : lit la même configuration pour l’inférence.

Voir [Config-driven scripting](08-Config-Driven-Scripting.md).

## 6. Outils d’inspection

### `analyze_model.lua`

Analyse RawFolder, SafeTensors ou DebugJson :

```bash
./bin/mimir --lua scripts/lua/tools/analyze_model.lua -- \
  --in checkpoint/model.safetensors \
  --graph-format mermaid
```

Il lit les métadonnées et tensors du checkpoint. Il ne construit pas automatiquement un modèle entraînable.

### `show-graph.lua`

Transforme un ou plusieurs CSV d’entraînement en rapport HTML :

```bash
./bin/mimir --lua scripts/lua/tools/show-graph.lua \
  --csv checkpoint/run/loss_history.csv \
  --checkpoint checkpoint/run/final --strict-context \
  --out /tmp/mimir_training_report.html \
  --no-interactive
```

Le mode `--watch` surveille les changements et régénère le rapport.
Le parser actuel de cet outil refuse le séparateur `--` isolé. Les chemins
doivent désigner le CSV et un checkpoint du même run ; le
[tutoriel d’observation](../08-Tuto/14-Tuto-Viz-Metriques-Diagnostic.md)
donne une recette vérifiée.

### `inspect_z_prior_raw_folder.lua`

Inspecte le tensor du prior VAEConv dans un checkpoint RawFolder :

```bash
./bin/mimir --lua scripts/lua/tools/inspect_z_prior_raw_folder.lua -- --help
```

Il peut produire statistiques, CSV ou aperçu PPM selon ses options.

## 7. Conversion de checkpoints

```bash
# RawFolder → SafeTensors
./bin/mimir --lua scripts/lua/tools/convert_checkpoint2safetensor.lua -- --help

# SafeTensors → RawFolder
./bin/mimir --lua scripts/lua/tools/convert_safetensors2raw_folder.lua -- --help
```

Avant conversion :

1. conserve une copie de l’original ;
2. vérifie l’architecture et le dtype ;
3. convertis vers un nouveau chemin ;
4. analyse la sortie ;
5. charge-la en mode strict si le workflow le permet.

## 8. MPK : packaging d’architecture

Les fichiers MPK encapsulent métadonnées, configuration et éventuellement structure de graphe.
Par défaut, ils sont écrits dans un pseudocode lisible inspiré de Visu :
déclarations `map`/`list`, puis opérations `.set(...)` et `.append(...)`.
L’écriture produit uniquement le pseudocode moderne. Celui-ci peut ensuite être
compilé en binaire v4 opaque avec `compile_mpk.lua`. La lecture reste compatible avec
les anciens MPK JSON et binaires pour migration.

Pour le format complet, l’écriture en Lua, l’export, le prototypage nodal et
l’autochargement via `_archi/`, voir
[MPK : packages d’architecture](15-MPK.md).

| Outil | Rôle |
| --- | --- |
| `build_mpk.lua` | construire un package |
| `compile_mpk.lua` | compiler une source pseudocode MPK vers le binaire v4 opaque |
| `load_mpk.lua` | vérifier, inspecter ou créer |
| `export_arch_mpk.lua` | exporter une architecture complète |
| `mpk_node_wizard.lua` | assembler interactivement un graphe |
| `scripts/lua/modules/mpk.lua` | lecture, écriture, checksum, conteneur |
| `scripts/lua/modules/mpk_layers.lua` | normalisation des types de layers |

Exemple :

```bash
./bin/mimir --lua scripts/lua/tools/build_mpk.lua -- \
  --name vae_conv_demo \
  --type vae_conv \
  --from-registry \
  --out /tmp/vae_conv_demo.mpk

./bin/mimir --lua scripts/lua/tools/load_mpk.lua -- \
  --in /tmp/vae_conv_demo.mpk \
  --create
```

Depuis Lua, le même chargement passe directement par le registre :

```lua
local ok, err = Mimir.Model.create("/tmp/vae_conv_demo.mpk")
assert(ok, err)
```

### Découverte automatique avec `_archi`

Quand un dossier `_archi/` existe à la racine du projet, Mímir inspecte
automatiquement ses fichiers `.mpk` au démarrage. Chaque package valide dont
l’architecture de base existe est ajouté à `Mimir.Architectures.available()`.

```text
_archi/
└── vae_conv_pseudocode.mpk
```

```lua
local cfg = Mimir.Architectures.default_config("vae_conv_pseudocode")
local ok, err = Mimir.Model.create("vae_conv_pseudocode", cfg)
assert(ok, err)
```

Le nom déclaré dans le MPK est utilisé en priorité. S’il entre en collision
avec une architecture native, le nom du fichier sans l’extension devient
l’alias. Un MPK invalide est ignoré avec un avertissement au démarrage.

`--apply-graph` est un mécanisme d’import MPK expérimental : il reconstruit un
graphe nodal uniquement si ses types sont compatibles avec les bindings bas
niveau. MPK n’est pas entièrement exploitable en production. Ce mécanisme ne
définit pas une troisième voie de conception de graphes dans les scripts Lua ;
la voie native est une classe C++ dérivée de `Model`, selon le
[contrat des architectures](../07-Devs/08-Architecture-Contract.md).

## 9. Scripts d’inférence

Le dossier `scripts/lua/inferences/` contient :

- génération et chat natifs : `causal_lm_generate.lua` ;
- Llama importé, forward ou génération d'IDs : `imported_llama_forward.lua` ;
- reconstruction d'un prompt et export des logits VAEText : `vae_text_logits.lua` ;
- encodage/décodage et édition d'image : `infer_vae_conv_generate.lua` et `generate_edit_vae_conv.lua` ;
- génération Lumen : `lumen_text2img_generate.lua` ;
- détection médicale : `generate_detect_medical_anomalies.lua`.

Ces scripts nécessitent généralement des checkpoints précis. Pour Lumen :

```bash
./bin/mimir --lua scripts/lua/inferences/lumen_text2img_generate.lua -- --help
```

Le [guide d'inférence](../../scripts/lua/inferences/README.md) décrit les entrées,
formats et limites. Un checkpoint PyTorch/Hugging Face doit passer par un import
compatible : noms, shapes, tokenizer et mappings doivent correspondre.

## 10. Scripts d’entraînement

Les workflows se trouvent dans `scripts/lua/training/`. Le point d'entrée
Lumen utilise explicitement ce chemin :

```bash
./run_mimir.sh --lua scripts/lua/training/train_lumen_diffusion.lua -- --help
```

| Script | Domaine |
| --- | --- |
| `train_vae_conv.lua` | VAE image convolutionnel |
| `train_vae_texte.lua` | VAE texte |
| `train_t5.lua` | encodeur T5 entraîné depuis un corpus local |
| `train_lumen_diffusion.lua` | diffusion latente Lumen |
| `train_medical_detector.lua` | détection médicale multi-classe |
| `train_causal_lm.lua` | modèle de langage causal |
| `pretrain_vgg16_feat.lua` | extracteur perceptuel |
| `train_vgg16_tags_multilabel.lua` | classification multi-label |
| `prepare_tokenizer_dataset.lua` | préparation tokenizer |
| `train_face_recognition_mimir.lua` | workflow reconnaissance faciale |

Les scripts d’entraînement peuvent écrire checkpoints, historique CSV, logs et
artefacts de visualisation. Lire l'aide et choisir explicitement les chemins de
sortie. Le lanceur VGG16 est dans
`scripts/bash/training/pretrain_vgg16_feat.sh` ; il appelle le script Lua
correspondant et accepte ses variables de configuration.

## 11. Modules réutilisables

| Module | Contrat principal |
| --- | --- |
| `args.lua` | parse flags, booléens, nombres et overrides |
| `help_cli.lua` | aide automatique dérivée du script |
| `fs.lua` | chemins et filesystem multiplateforme |
| `pipeline.lua` | façade compatible vers `pipeline_api.lua` |
| `pipeline_api.lua` | construction registry-first, train, infer, save |
| `checkpoint_resume.lua` | résolution du RawFolder récent parmi le dernier `epoch_*`, les `step_*`/`step-*`, `final` et la racine |
| `base_tokenizer.lua` | vocabulaire/tokenizer partagé |
| `mpk.lua` | format MPK |
| `mpk_layers.lua` | validation de graphes MPK |
| `api_ws_server.lua` | serveur HTTP/WebSocket ; dépend de LuaSocket |

Exemple de parsing :

```lua
local Args = dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
local opts = Args.parse(arg) or {}

local epochs = Args.get_int(opts, "epochs", 1)
local train = Args.get_bool(opts, "train", true)
local cfg = Args.apply_overrides(base_cfg, opts)
```

## 12. Dépannage

| Problème | Cause probable | Action |
| --- | --- | --- |
| Le script ignore les flags | séparateur `--` absent | ajouter `--` avant les arguments Lua |
| Architecture inconnue | nom non enregistré/alias incorrect | lancer `inspect_architectures.lua -- -a` |
| Forward avant allocation | cycle incomplet | appeler `allocate_params`, puis init ou load |
| Checkpoint incompatible | config/topologie différente | analyser config, layers et shapes |
| GPU non utilisé | backend non compilé, désactivé ou op refusée | activer les logs runtime et vérifier le fallback |
| OOM | résolution, batch, attention ou cache trop grands | réduire progressivement et fixer MemoryGuard |

## Références

- [Organisation des scripts par langage](../../scripts/README.md)
- [Benchmarks Lua et pilotes de mesure](../../scripts/lua/benchmarks/README.md)
- [Recettes d'inférence](../../scripts/lua/inferences/README.md)
- [Parcours par niveau](../01-Getting-Started/06-Learning-Paths.md)
- [API Lua](06-Lua-Scripting.md)
- [Cycle de vie](02-Model-Lifecycle.md)
- [Checkpoints](08-Checkpoints.md)
- [VAEConv](14-VAEConv.md)
- [MPK : packages d’architecture](15-MPK.md)
- [Référence des architectures](../03-API-Reference/11-Architectures.md)

## Étapes suivantes

- [Page précédente : Mémoire (Allocator, MemoryGuard)](09-Memory.md)
- [Index de la documentation](../00-INDEX.md)
- [Page suivante : Tutoriel : VAEText](11-VAEText.md)
