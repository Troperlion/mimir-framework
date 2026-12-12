# Mímir AI Engine

![logo](./logo.png)

## Framework Philosophy

**[Framework Philosophy](./docs/00-Framework-Philosophy.md)** — pourquoi C++, Lua, JSON, CPU-first, Registry, Planner, runtime independant et architectures compilees.

**[Scripting Contract](./docs/03-API-Reference/00-Scripting-Contract.md)** — specification officielle que tous les bridges doivent implementer.

| Branche | unit-tests | publish-wiki |
| --- | --- | --- |
| `main` | [![unit-tests main](https://github.com/brit45/mimir-framework/actions/workflows/unit-tests.yml/badge.svg?branch=main)](https://github.com/brit45/mimir-framework/actions/workflows/unit-tests.yml) | [![publish-wiki main](https://github.com/brit45/mimir-framework/actions/workflows/wiki.yml/badge.svg?branch=main)](https://github.com/brit45/mimir-framework/actions/workflows/wiki.yml) |
| `develop` | [![unit-tests develop](https://github.com/brit45/mimir-framework/actions/workflows/unit-tests.yml/badge.svg?branch=develop)](https://github.com/brit45/mimir-framework/actions/workflows/unit-tests.yml) | [![publish-wiki develop](https://github.com/brit45/mimir-framework/actions/workflows/wiki.yml/badge.svg?branch=develop)](https://github.com/brit45/mimir-framework/actions/workflows/wiki.yml) |

Version engine : **3.7.0**
Révision documentation : **2026-12-12**

Le [guide bare metal](docs/01-Getting-Started/08-Baremetal.md) décrit le
questionnaire de la machine cible, les consoles TUI/Lua et framebuffer, les
pilotes GPU/réseau statiques fournis par le développeur et l'écriture externe
optionnelle des images PC BIOS/UEFI.

Consultez d'abord l'[état réel du projet](./docs/00-PROJECT-STATUS.md) : cette
page distingue les chemins stables, partiels, expérimentaux, placeholders et
matériels testés dans le checkout courant.

**Mímir est un AI Engine C++ de conception, d'entraînement et d'analyse de systèmes IA, pilotable par Lua, JavaScript, Rust, C#, REST ou JSON, avec runtime, mémoire, dataset, visualisation et sérialisation intégrés, dans une approche CPU-first orientée recherche et expérimentation.**

Les évolutions en cours sont détaillées dans le [CHANGELOG](CHANGELOG.md#non-publié) :
[bridges et aides IDE](docs/03-API-Reference/27-Bridge-Parity.md),
[adaptateurs LoRA/DoRA](docs/03-API-Reference/26-LoRA-DoRA.md),
[entraînement Lumen et sélection des descriptions](docs/02-User-Guide/04-Training.md),
[samplers de diffusion](docs/03-API-Reference/25-Diffusion-Sampling.md),
[profils natifs et firmware](firmware/README.md) et
[Arcade](examples/arcade/README.md).

Les architectures DL sont définies en C/C++ dans une classe dérivée de `Model`.
Pour prototyper directement dans un script, JavaScript propose aussi
`nn.Module`, `nn.Sequential` et des couches composables, converties en graphe
natif Mímir. Lua et JSON configurent et exécutent les modèles du registre.
MPK transporte une description d’architecture sans les poids ; sa prise en
charge des graphes reste partielle.
Consultez le [contrat des architectures](./docs/07-Devs/08-Architecture-Contract.md)
et les [tutoriels du niveau débutant à l’expertise moteur](./docs/08-Tuto/00-INDEX.md).

---

## Vitrine (FR)

Mímir est un **AI Engine de recherche IA CPU-first** où tu conçois les architectures en **C++** ou les prototypes avec **`Mimir.nn` en JavaScript**, puis tu pilotes entraînement et inférence depuis les scripts ou **JSON (`--conf`)**. Les calculs et gradients restent natifs.

Points clés:

- AI engine de graphes autonome (runtime + mémoire + planner),
- registre central d'architectures (vision, NLP, diffusion),
- [18 primitives issues de Primer](./docs/04-Architecture-Internals/14-Layers-And-Ops.md), dont `SquaredReLU`, les réductions et les masques triangulaires, avec gradients et routage CPU/Vulkan/OpenCL,
- outillage intégré (datasets, Viz SFML/Qt/GTK/Web, sérialisation, benchmarks),
- [atelier local d’annotation de datasets multimodaux](./annotator/README.md), avec descriptions de personnages et assistance par vision locale,
- [projection 3D interactive des poids et activations](./docs/02-User-Guide/18-Projection-3D.md), commune aux architectures natives et aux graphes personnalisés,
- approche orientée expérimentation et inspection interne des modèles.

---

## Showcase (EN)

Mímir is a **CPU-first C++ AI Engine**.
You define registered model architectures in C++ or compose prototypes in JavaScript with `Mimir.nn`, then orchestrate training/inference through scripts or JSON-driven runs.

Native DL architectures inherit from `Model`. JavaScript `nn.Module` and
`nn.Sequential` describe a graph validated and executed by native Mímir.
MPK exports the architecture separately from weight checkpoints; graph support
remains partial.

Core strengths:

- autonomous AI runtime and graph execution core,
- architecture registry (vision, NLP, diffusion),
- [18 Primer-inspired primitives](./docs/04-Architecture-Internals/14-Layers-And-Ops.md), including `SquaredReLU`, reductions and triangular masks, with gradients and CPU/Vulkan/OpenCL routing,
- built-in tooling (datasets, visualization, serialization, benchmarking),
- [interactive 3D projections of model weights and activations](./docs/02-User-Guide/18-Projection-3D.md), shared by native architectures and custom graphs,
- research-focused workflow for fast experimentation and deep inspection.

---

## Version technique (FR)

### Positionnement

Mímir n'est pas un clone de PyTorch ou TensorFlow.

Le projet est pensé comme un **AI Engine autonome** :

- architectures du registre en **C++** et prototypage objet en **JavaScript**,
- orchestration en **Lua** ou via les bridges natifs,
- exécution reproductible via **JSON**,
- runtime et outillage intégrés dans un seul engine.

Philosophie:

```text
Architecture
  ↓
C++ / JavaScript nn
  ↓
Registry / Graphe natif
  ↓
Runtime
  ↓
Lua / JavaScript / JSON
  ↓
Entraînement / Inférence / Analyse
```

---

### Architecture générale

```text
        Lua / JavaScript / JSON / CLI
                    │
                    ▼
            API Engine Mímir
                    │
                    ▼
        Registry / Graphe natif
                    │
                    ▼
               Runtime IA
                    │
        ┌───────────┼───────────┐
        ▼           ▼           ▼
      CPU         CUDA        ROCm
```

Schéma visuel (SVG):

![Vue d'ensemble du framework](./docs/graphs/00_framework_overview.svg)

![Exécution CPU-first](./docs/graphs/15_cpu_first_execution.svg)

---

### Quick Start (5 minutes)

Guide complet : **[GET STARTED](./docs/01-Getting-Started/00-GET-STARTED.md)**

```bash
# 1) Installer les dépendances et configurer la compilation Linux
./config.sh --gui NONE

# 2) Compiler le profil sélectionné
cmake --build build --parallel 2

# 3) Vérifier le binaire
./bin/mimir --help

# 4) Smoke test
./bin/mimir --lua scripts/lua/tests/test_serialization_smoke.lua

# 5) Premier modèle
./run_mimir.sh --lua scripts/lua/examples/inspect_vae_conv.lua
```

#### Variante Docker Compose (Alpine)

Pour démarrer sans installer les dépendances C++ localement, construis l'image
puis lance un script depuis le dépôt monté :

```bash
docker compose build
MIMIR_UID="$(id -u)" MIMIR_GID="$(id -g)" \
  docker compose run --rm mimir \
  --lua scripts/lua/templates/template_new_model.lua
```

Autre possibilité, sélectionner le script avec `SCRIPT` et passer ses options
Lua après `--` :

```bash
MIMIR_UID="$(id -u)" MIMIR_GID="$(id -g)" \
SCRIPT=scripts/lua/benchmarks/benchmark_nms.lua \
  docker compose run --rm mimir -- --quick
```

Le conteneur embarque uniquement le binaire et ses bibliothèques ; scripts,
configurations, données et sorties sont dans le dépôt monté. Pour le détail
des options Docker et des exemples, voir [Docker (CPU/headless)](#docker-cpuheadless)
plus bas.

Notes rapides sur `config.sh`:

- Script Bash qui détecte l’OS et le gestionnaire de paquets, propose les dépendances et configure CMake. Le support détecté ne remplace pas une compilation validée sur chaque plateforme.
- Options : `--gui QT`, `--build-type Debug`, `--enable MIMIR_ENABLE_TESTS`,
  `--disable ENABLE_VULKAN`, `--disable ENABLE_OPENCL` et `--non-interactive`.
- `--skip-system-deps` omet l’installation système lorsque les dépendances sont déjà présentes.
- Voir la doc detaillee: `docs/01-Getting-Started/02-Installation.md`.

Notes scripts Lua (cross-plateforme):

- Les scripts doivent utiliser `scripts/lua/modules/fs.lua` pour les opérations fichiers/répertoires (`mkdir_p`, `join`, `dirname`, `list_dir`, `file_exists`).
- Éviter `os.execute("mkdir ...")`, `io.popen("ls ...")`, `test -d`, etc. dans les scripts métier.
- Les appels shell restent réservés aux besoins process externes (ex: ouvrir navigateur, lancer un outil), pas au filesystem applicatif.

#### Composer une architecture en JavaScript

Le bridge JS expose des modules appelables et un `forward` personnalisable :

```js
const net = new nn.Sequential(
  new nn.Linear(3, 8),
  new nn.ReLU(),
  new nn.Linear(8, 2)
).build({ input_shape: [3], seed: 42 });

console.log(net([1, 2, 3]));
net.exportMPK('/tmp/prototype.mpk', { compile: true });
net.save('/tmp/prototype.safetensors');
```

`build()` construit, alloue et initialise le modèle natif. L’export crée
`prototype.mpk` et `prototype.mpk.bin` ; les poids sont sauvegardés séparément.
La composition `nn` utilise FLOAT32, des formes fixes et un modèle actif par
contexte. Le [tutoriel JavaScript](./docs/08-Tuto/18-Tuto-Architecture-JavaScript.md)
couvre les sous-classes, les gradients, l’export et le rechargement ; la
[référence JS](./docs/03-API-Reference/21-JavaScript-API.md) détaille les contrats.

L’exemple complet nécessite Node.js et un binaire compilé avec
`ENABLE_SCRIPTING_JS=ON` sur une plateforme POSIX :

```bash
./run_mimir.sh --js scripts/js/examples/js_architecture.js -- /tmp/prototype.mpk
```

#### Modules Lua réutilisables

Les fichiers de `scripts/lua/modules/` sont chargés avec `dofile`; ils ne sont pas
injectés dans `Mimir` et ne sont pas des bindings C++. Le stub
[`ide/lua/mimir-api.lua`](./ide/lua/mimir-api.lua) décrit à la fois l'API native et les contrats
publics de ces helpers afin que LuaLS/EmmyLua puisse les compléter.

| Module | État | Rôle et contrainte principale |
|---|---|---|
| `args.lua` | actif | Parse la table globale `arg`, normalise `--foo-bar`/`--foo_bar`, applique les overrides et peut initialiser Htop/Viz. Il n'existe pas de `Mimir.Args`. |
| `fs.lua` | actif | Helpers filesystem portables; certaines opérations passent par les commandes natives de l'OS. |
| `checkpoint_resume.lua` | actif, ciblé | Résout un checkpoint `raw_folder` direct ou le dernier `epoch_N`; ne charge pas le modèle. |
| `base_tokenizer.lua` | actif | Charge ou crée le tokenizer partagé via `Mimir.Tokenizer`; exige le binaire Mímir. |
| `causal_lm_tokenizer.lua` | actif | Vérifie vocabulaire, tokens spéciaux et capacité avant un run causal LM. |
| `pipeline_api.lua` | expérimental | Façade registry-first et constructeurs historiques; la disponibilité effective dépend du registre compilé. `pipeline.lua` est son alias de compatibilité. |
| `mpk.lua` / `mpk_layers.lua` | actif, outillage | Lit/écrit/compile MPK et normalise les types de couches; le format écrit est `binary-v4`, les versions historiques sont lecture seule. |
| `help_cli.lua` | actif | Génère l'aide d'un script à partir de ses commentaires et de ses options détectables. |
| `api_ws_server.lua` | expérimental | Serveur HTTP/WebSocket autonome; requiert LuaSocket, et LuaSec lorsque TLS est demandé. |

Exemple minimal, lancé depuis la racine du dépôt :

```lua
local Args = dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
local FS = dofile(ROOTWORK.."/scripts/lua/modules/fs.lua")

local opts = Args.parse(arg)
local out_dir = Args.get_str(opts, "out-dir", "checkpoint/demo")
assert(FS.mkdir_p(out_dir), "création du répertoire impossible")
```

```bash
./bin/mimir --lua mon_script.lua -- --out-dir checkpoint/essai
```

`args.lua` effectue aussi un premier parse lors de son chargement pour fournir
les helpers `opt_*`; appeler ensuite `Args.parse(arg)` est utile seulement si le
script a besoin de la table complète et des arguments positionnels.

### Docker (CPU/headless)

L'image Docker générique est basée sur Alpine Linux et compile Mímir sans
dépendre des instructions CPU de la machine de build. Elle active Lua, OpenMP,
LZ4 et FFmpeg, mais désactive SFML, CUDA, ROCm, Vulkan, OpenCL et les bridges
externes.

L'image runtime contient le binaire Mímir, ses bibliothèques et le lanceur
`run_mimir.sh` ; scripts, configurations, données et sorties sont fournis par
le montage du répertoire du projet dans le service Compose. Tous les lancements
du conteneur passent par ce lanceur afin d'appliquer la configuration runtime.

```bash
docker compose build
docker compose run --rm mimir --version

# Passer le script et ses options directement sur la ligne de commande.
docker compose run --rm mimir \
  --lua scripts/lua/templates/template_new_model.lua

# Ou sélectionner le script avec SCRIPT.
SCRIPT=scripts/lua/templates/template_new_model.lua \
  docker compose run --rm mimir

# Les arguments Lua sont transmis après le séparateur --.
SCRIPT=scripts/lua/benchmarks/benchmark_nms.lua \
  docker compose run --rm mimir -- --quick
```

Compose monte le dépôt dans `/workspace` afin que le binaire puisse accéder
aux scripts et à leurs modules. Les UID/GID par défaut du processus sont 1000 ;
définir `MIMIR_UID` et `MIMIR_GID` pour que les fichiers produits appartiennent
à l'utilisateur hôte approprié.

La configuration JSON peut remplacer `OMP_NUM_THREADS` grâce à sa section
`env`. Les backends GPU nécessitent des images spécialisées avec leurs SDK et
un accès explicite au matériel; ce Dockerfile ne revendique pas ce support.

---

### Modes d'utilisation

Mímir propose plusieurs points d'entrée vers le même moteur natif :

1. **C++** : définition d'architectures, noyau runtime et couches bas niveau.
2. **Scripts Lua, JavaScript, Rust et C#** : entraînement, inférence et outils
   depuis les branches correspondantes de `scripts/`.
3. **JSON (`--conf`)** : exécution reproductible et scénarios paramétrés.
4. **REST** : découverte et appels de l'API depuis un service local authentifié.

La [matrice de maturité](./docs/00-PROJECT-STATUS.md) indique pour chaque
sous-système s'il est actif, partiel, expérimental, placeholder ou en
construction. Elle doit être consultée avant toute revendication de support
GPU, FPGA, modèle externe ou bridge de langage.

Schéma des flux d'exécution (SVG):

![Workflow Lua JSON CLI](./docs/graphs/04_workflow_lua_json_cli.svg)

### CLI essentielle

```bash
./bin/mimir --lua <script.lua>
./bin/mimir --conf <config.json>
./bin/mimir --conf <config.json> --run <task>
./bin/mimir --conf <config.json> --override path.to.key=value
```

#### Mode `--conf`

Charge un fichier JSON et exécute la section `lua.scripts` séquentiellement.

Le runtime injecte automatiquement dans chaque script Lua :

| Variable Lua | Contenu |
|---|---|
| `CONF` | Table Lua contenant l'intégralité du JSON (après overrides) |
| `CONF_PATH` | Chemin absolu du fichier de conf |
| `CONF_DIR` | Répertoire du fichier de conf |
| `arg` | Arguments de script (`lua.scripts[i].args`) |

#### Mode `--run <task>` (avec `--conf`)

Sélectionne une tâche nommée définie dans la section `tasks` du fichier de conf.
Sans `--run`, la section `lua` racine est utilisée (comportement par défaut).

```bash
# Tâche par défaut (section lua racine)
./bin/mimir --conf config.json

# Tâche nommée
./bin/mimir --conf config.json --run train
./bin/mimir --conf config.json --run infer

# Tâche + override à la volée
./bin/mimir --conf config.json --run train --override training.learning_rate=5e-6
```

Si la tâche est introuvable, mimir liste les tâches disponibles avec leur description.

#### Exemple de config `--conf` avec tâches

```json
{
  "lua": {
    "scripts": ["scripts/lua/training/train_vae_conv.lua"]
  },
  "tasks": {
    "train": {
      "description": "Entraînement complet",
      "lua": { "scripts": ["scripts/lua/training/train_vae_conv.lua"] }
    },
    "infer": {
      "description": "Génération d'images",
      "lua": {
        "scripts": [{
          "script": "scripts/lua/inferences/infer_vae_conv_generate.lua",
          "args": ["--num-samples", "16"]
        }]
      }
    }
  },
  "model": {
    "architecture": "vae_conv",
    "image_w": 512, "image_h": 512, "image_c": 3,
    "latent_h": 64, "latent_w": 64, "latent_c": 128,
    "base_channels": 8
  },
  "training": {
    "num_epochs": 35,
    "learning_rate": 1e-5,
    "optimizer": "adamw"
  },
  "visualization": { "enabled": true }
}
```

#### JSON Schema (`--conf`)

Le fichier `configs/conf.schema.json` décrit les principales sections communes ;
les scripts spécialisés définissent leurs champs supplémentaires :

| Section | Rôle |
|---|---|
| `lua` | Scripts Lua par défaut (sans `--run`) |
| `tasks` | Tâches nommées sélectionnables via `--run` |
| `model` | Config architecture — `architecture` détermine les champs valides |
| `training` | Hyperparamètres d'entraînement |
| `dataset` | Chemins et paramètres du dataset |
| `inference` | Paramètres de génération |
| `visualization` | Fenêtre SFML (lue par le runtime C++) |
| `logging` | Affichage console (`show_htop_display`, etc.) |
| `env` | Variables appliquées au processus avant le run; elles remplacent les valeurs héritées du shell |

---

### Workflow modèle (v3.0+)

Cycle moderne recommandé:

1. `Mimir.Model.create(name, cfg)`
2. `Mimir.Model.allocate_params()`
3. `Mimir.Model.init_weights(...)` ou `Mimir.Serialization.load(...)`
4. `Mimir.Model.forward(...)`

`Model.build()` est conservé pour compatibilité legacy, mais **n'est plus requis** dans le flux moderne.

---

### Modèles disponibles

Le registre inclut notamment:

- MLP
- VAE, VAE Conv
- UNet
- Vision Transformer
- ResNet
- VGG16 / VGG19
- MobileNet
- GAN Latent
- Transformer, CausalLM, T5 encodeur et VAEText
- Diffusion / Conditional Diffusion
- composants HF/SDXL : `hf_sdxl_transformer_block`, `hf_clip_text_encoder_1/2`, `hf_vae_decoder`
- introspection externe : `external_safetensors_base` (pas un modèle autonome)

Ces noms ne désignent pas tous un pipeline complet. Les statuts et limites
figurent dans [l’inventaire des architectures](docs/00-PROJECT-STATUS.md#architectures).

---

### Runtime engine et performances

Capacités clés:

- OpenMP
- dispatch SIMD à l’exécution : scalaire, SSE2, AVX/256, AVX2, AVX-512 et variantes FMA/F16C selon le chemin
- détection matérielle au démarrage
- dispatch CPU optimisé
- backends CUDA / ROCm (optionnels, en évolution)
- accélération Vulkan/OpenCL sur certains chemins

L'engine est **CPU-first** et optimisé pour les processeurs modernes.

Les chemins CPU réduisent les copies et allocations du backward, des convolutions
et de l’attention. Vulkan/OpenCL disposent aussi de calculs backward natifs,
sous réserve des formes et budgets acceptés. Voir la
[documentation performance](docs/05-Advanced/01-Performance.md) et les
[benchmarks Colab](docs/05-Advanced/07-Colab-Benchmarks.md) : profils partagés,
mesures distinctes des runtimes GPU, contrôles numériques et mémoire hôte.


---

### Gestion mémoire de l'engine

Mímir intègre son propre système mémoire engine:

- `MemoryGuard`
- `DynamicTensorAllocator`
- spill disque
- compression
- lazy allocation
- éviction LRU

Objectifs:

- limiter les OOM,
- contrôler finement la RAM,
- exécuter des charges dépassant la RAM disponible via offload.

---

### Planner et exécution de graphe engine

Le planner de graphes prend en charge:

- regroupement de graphe et fusion native des chaînes d’activations en forward/backward (CPU, Vulkan, OpenCL, CUDA et ROCm),
- optimisation des durées de vie des tenseurs,
- planification d'allocation des buffers,
- réutilisation mémoire,
- sélection des runtimes et configurations CPU par calibration de latence,
- réutilisation des décisions en cache avec invalidation et recalibration périodique.

Une fusion native est sélectionnée après contrôle de parité exacte et gain
mesuré. Les capacités implémentées et les validations matérielles sont
distinguées dans les pages [Planner](./docs/04-Architecture-Internals/22-Planning.md)
et [Runtimes GPU](./docs/04-Architecture-Internals/21-GPU-Runtimes.md#validation-de-la-fusion-au-28-octobre-2026).

Schémas internes (SVG):

![Runtime graphe](./docs/graphs/07_graph_runtime.svg)

![Sous-système mémoire](./docs/graphs/08_memory_subsystem.svg)

---

### Dataset, visualisation, sérialisation

### Dataset

Loader multimodal intégré (image/texte actuellement, audio/vidéo prévu), avec:

- association automatique des modalités,
- cache dataset,
- hash SHA256,
- lazy loading,
- gestion RAM.

### Visualisation

Interface temps réel (backend SFML, Qt, GTK ou Web choisi à la compilation) pour:

- loss et métriques,
- reconstructions et activations,
- heatmaps et latent,
- progression d'entraînement.

Fonctions Viz actuelles:

- rendu `Blocks / Layers` en mode `HEATMAP` ou `REEL` (`M`),
- palettes heatmap cyclables au clavier (`K`) : `CLASSIC`, `TURBO`, `INFERNO`, `VIRIDIS`,
- palette appliquée à tous les tips de `Blocks / Layers`, sauf les layers `Identity`, avec mise à jour immédiate,
- filtrage des tenseurs de packing final (`out_concat` / `out_pack`) pour éviter les faux aperçus,
- ordre visuel forcé dans `Outputs`: `recon` affiché juste avant `diff/resdiff` quand les deux existent,
- barre de progression globale (epochs) + barre dédiée batch courant (sous la globale),
- couleur de la barre batch pilotée par `batch_time_ms` (rapide=vert, plus lent=orange/rouge),
- graphe nodal interactif du modèle (`N`) avec export PNG complet (`X`), et export de snapshots configurables (`E`),
- vue du graphe du modèle et du planner dans HTOP (`G`),
- gestionnaire de sections par clic droit, pour rouvrir un panneau fermé,
- [vues 3D génériques](docs/02-User-Guide/18-Projection-3D.md) : poids/activations, corrélations, neurones et poids actifs, actualisation optionnelle en temps réel et export PNG/JSON/HTML.

Les connexions du graphe sont routées en lignes orthogonales distinctes :
les embranchements ont des rails dédiés, les connexions simples alignées
utilisent un segment, et les trajets ne passent pas sous les cartes ni ne se
coupent. Les images PNG du graphe sont rendues par tuiles afin de conserver la
topologie entière sans dépasser la limite de texture de rendu.

### Sérialisation

Formats:

- SafeTensors
- RawFolder
- DebugJson

Interop:

- checkpoints externes,
- compatibilité HuggingFace selon chemins supportés.

---

### Outils et tests

Les scripts sont organisés par langage, puis par usage :
`scripts/<langage>/<catégorie>/<nom>`. Lua contient les workflows de modèles ;
les exemples JavaScript, Rust et C# utilisent les bridges natifs. Python et
Bash regroupent les outils de développement et les contrôles ; les sources des
benchmarks C++ sont séparées dans `scripts/cpp/benchmarks/`.

| Besoin | Répertoire |
| --- | --- |
| Entraînement, inférence et modules Lua | `scripts/lua/training/`, `scripts/lua/inferences/`, `scripts/lua/modules/` |
| Exemples des bridges | `scripts/js/examples/`, `scripts/rust/examples/`, `scripts/csharp/examples/` |
| Helpers IDE, documentation et audits | `scripts/python/tools/`, `scripts/python/docs/`, `scripts/python/dev/` |
| Lanceurs et sélection de compilation | `scripts/bash/training/`, `scripts/bash/tools/` |
| Mesures Lua, pilotes Python et benchmarks natifs | `scripts/lua/benchmarks/`, `scripts/python/benchmarks/`, `scripts/cpp/benchmarks/` |

Le [guide des scripts](scripts/README.md) décrit les commandes de chaque
langage. Les points d'entrée Lumen et les outils courants utilisent ces chemins :

```bash
./run_mimir.sh --lua scripts/lua/training/train_lumen_diffusion.lua -- --help
python3 scripts/python/tools/generate_ide_helpers.py --binary ./bin/mimir --check
bash scripts/bash/tools/verify_api_sync.sh
```

Outillage intégré:

- benchmarks,
- inspection d'architectures,
- analyse checkpoints / SafeTensors / DebugJson,
- profils mémoire/runtime,
- génération de rapports (HTML/PDF/Mermaid selon scripts).

Le repo inclut des tests unitaires, smoke tests, tests mémoire/runtime/Lua/registry/sérialisation.

---

### Build et dépendances

Prérequis principaux:

- CMake 3.15+
- compilateur C++17
- Lua 5.3+
- OpenMP optionnel

Build rapide:

```bash
# Bootstrap automatique (installe les dependances puis configure CMake)
./config.sh

# Compilation
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Exemple avec options:

```bash
./config.sh --enable ENABLE_VULKAN --enable ENABLE_OPENCL
```

Installation détaillée (Linux/macOS/Windows, options CMake, troubleshooting):
**[docs/01-Getting-Started/02-Installation.md](./docs/01-Getting-Started/02-Installation.md)**

Mímir peut aussi être compilé comme bibliothèque C++ sans les exécutables CLI :
`MIMIR_BUILD_CLI=OFF` conserve la cible `mimir_core`, statique par défaut ou
partagée avec `BUILD_SHARED_LIBS=ON`. Après installation, un autre projet CMake
utilise `find_package(Mimir CONFIG REQUIRED)` et lie `Mimir::Core`. Le
[guide bibliothèque](./docs/01-Getting-Started/07-Library.md) décrit le build,
l'installation et un programme consommateur natif.

---

### Documentation

- **[Validation de la version 3.7.0](./docs/06-Contributing/08-Release-Validation.md)**

- **[GET STARTED](./docs/01-Getting-Started/00-GET-STARTED.md)**
- **[CLI](./docs/01-Getting-Started/03-CLI.md)**
- **[Bibliothèque C++ et intégration CMake](./docs/01-Getting-Started/07-Library.md)**
- **[Config-driven scripting (`--conf`)](./docs/02-User-Guide/08-Config-Driven-Scripting.md)**
- **[Cycle de vie modèle](./docs/02-User-Guide/02-Model-Lifecycle.md)**
- **[Prototyper une architecture en JavaScript](./docs/08-Tuto/18-Tuto-Architecture-JavaScript.md)**
- **[Packages d’architecture MPK](./docs/02-User-Guide/15-MPK.md)**
- **[API Reference](./docs/03-API-Reference/00-API-Overview.md)**
- **[Doctypes C/C++ : prototypes et contrats du moteur](./docs/09-Doctypes/00-INDEX.md)**
- **[Index complet](./docs/00-INDEX.md)**

---

### Structure du dépôt

- `src/` : coeur C++ (runtime, layers, registry, mémoire)
- `scripts/` : workflows et outils classés par langage (`lua`, `js`, `python`,
  `bash`, `cpp`, `csharp`, `rust`), puis par catégorie ; voir
  [l'arborescence détaillée](scripts/README.md#arborescence).
- `configs/` : exemples de config JSON pour mode `--conf`
- `docs/` : documentation technique
- `ide/` : SDK, déclarations et configurations pour les éditeurs
- `examples/` : applications et démonstrations autonomes
- `bin/mimir` : exécutable CLI

---

## Technical Snapshot (EN)

Mímir is organized as a layered execution stack:

1. C++ model architecture definitions
2. Architecture registry
3. Graph runtime + planner
4. Lua, JavaScript, Rust, C#, JSON and local REST orchestration

Recommended v3.0+ model lifecycle:

1. `Mimir.Model.create(name, cfg)`
2. `Mimir.Model.allocate_params()`
3. `Mimir.Model.init_weights(...)` or `Mimir.Serialization.load(...)`
4. `Mimir.Model.forward(...)`

`Model.build()` remains for backward compatibility but is not required in modern flows.

Main capabilities:

- CPU-first runtime (OpenMP, SIMD, AVX2, FMA)
- optional GPU backends (CUDA/ROCm/Vulkan/OpenCL paths)
- integrated memory stack (`MemoryGuard`, `DynamicTensorAllocator`, spill/compression/LRU)
- multimodal dataset pipeline and selectable SFML/Qt/GTK/Web real-time visualization
- checkpoint/weights interoperability (SafeTensors, RawFolder, DebugJson)

Primary docs entry points:

- [GET STARTED](./docs/01-Getting-Started/00-GET-STARTED.md)
- [CLI](./docs/01-Getting-Started/03-CLI.md)
- [Config-driven scripting (`--conf`)](./docs/02-User-Guide/08-Config-Driven-Scripting.md)
- [JavaScript architecture composition and MPK export](./docs/08-Tuto/18-Tuto-Architecture-JavaScript.md)
- [API Overview](./docs/03-API-Reference/00-API-Overview.md)

---

## Licence

Le framework Mímir est distribué sous la **GNU GPL version 2 uniquement**
(`GPL-2.0-only`). Le texte intégral non modifié se trouve dans
[LICENSE](LICENSE), et la notice du projet dans [COPYRIGHT](COPYRIGHT).

L'usage commercial est permis. La redistribution de sources ou de binaires
doit respecter les conditions de la GPL-2.0, notamment celles concernant
les notices, les modifications et le code source correspondant. Aucune
restriction supplémentaire « non commercial » n'est ajoutée.

Les composants tiers et sous-projets explicitement dotés d'une licence propre
conservent leurs licences et attributions, dont les
[notices des samplers](docs/03-API-Reference/25-Diffusion-Sampling.md), la
[licence de la police Arcade](examples/arcade/baremetal/graphics/font/LICENSE.txt)
et celle des [poids YuNet](examples/faceswap/models/LICENSE.yunet).

Les aides IDE Lua, JavaScript, Rust, C# et REST sont centralisées dans
[`ide/`](./ide/README.md).
Les bridges [JavaScript](./docs/03-API-Reference/21-JavaScript-API.md),
[Rust](./docs/03-API-Reference/23-Rust-API.md) et
[C#](./docs/03-API-Reference/24-CSharp-API.md) utilisent les callbacks natifs
synchrones, dont la sérialisation ONNX pour les graphes pris en charge.
