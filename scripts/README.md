# Scripts Mímir

Les scripts sont rangés par **langage**, puis par **usage** :
`scripts/<langage>/<catégorie>/<nom>`. Lua pilote les modèles natifs Mímir ;
JavaScript, Rust et C# utilisent les bridges du même moteur. Python et Bash
regroupent l'outillage de développement, de documentation et de validation.

## Arborescence

```text
scripts/
├── lua/
│   ├── examples/       # Inspection, configuration, LoRA/DoRA
│   ├── inferences/     # Génération et utilisation des checkpoints
│   ├── training/       # Entraînement et préparation du tokenizer
│   ├── templates/      # Points de départ pour un workflow natif
│   ├── modules/        # Arguments, checkpoints, tokenizer, MPK, Viz
│   ├── tools/          # Inspection, conversion, rapports et MPK
│   ├── tests/          # Tests fonctionnels de l'API Lua
│   ├── benchmarks/     # Mesures avec le moteur natif
│   └── debug/          # Diagnostics ciblés
├── js/
│   ├── examples/       # Bridge et composition nn.Module
│   └── tests/          # Transport et parité du bridge
├── python/
│   ├── tools/          # Helpers IDE, vérification des docs, installation desktop
│   ├── tests/          # Tests d'intégration et de non-régression
│   ├── benchmarks/     # Pilotes de comparaison et workers Colab
│   ├── colab/          # Instantanés de sources et environnement Colab
│   ├── dev/            # Générateurs et audits de développement
│   ├── docs/           # Générateur de diagrammes et manifestes JSON associés
│   ├── ci/             # Contrôles d'intégration continue
│   └── modules/        # Helpers Python partagés
├── bash/
│   ├── tools/          # Sélection de compilation et contrôle API
│   └── training/       # Lanceur de préentraînement VGG16
├── cpp/benchmarks/     # Sources des benchmarks C++ compilés par CMake
├── csharp/examples/    # Exemples .csx pour le bridge C#
└── rust/examples/      # Exemples .rs pour le bridge Rust
```

Les [benchmarks Lua](lua/benchmarks/README.md) et les
[workflows d'inférence](lua/inferences/README.md) ont leur propre guide. Les
manifestes de diagrammes restent à côté de leur générateur dans `python/docs/`.
Les SDK et déclarations pour les éditeurs restent dans [ide/](../ide/README.md).

## Lancer selon le langage

Exécuter les commandes depuis la racine du dépôt avec un binaire
`./bin/mimir` déjà compilé. Les bridges doivent avoir été activés à la
compilation.

| Langage | Point d'entrée | Exemple |
| --- | --- | --- |
| Lua | `mimir --lua` | `./bin/mimir --lua scripts/lua/examples/inspect_vae_conv.lua` |
| JavaScript | `mimir --js` | `./bin/mimir --js scripts/js/examples/bridge_smoke.js` |
| Rust | `mimir --rust` | `./bin/mimir --rust scripts/rust/examples/bridge_smoke.rs` |
| C# | `mimir --csharp` | `./bin/mimir --csharp scripts/csharp/examples/bridge_smoke.csx` |
| Python | Python 3 | `python3 scripts/python/tools/verify_docs.py` |
| Bash | Bash | `bash scripts/bash/tools/verify_api_sync.sh` |
| C++ | Compilation native | Source : `scripts/cpp/benchmarks/benchmark_whole_model.cpp` |

Les cibles de benchmarks C++ sont définies dans `Tests/CMakeLists.txt` ; activer
`MIMIR_ENABLE_TESTS=ON` et `BUILD_TESTING=ON` pour les configurer. Elles restent
exclues de la compilation par défaut. Par exemple :

```bash
cmake --build build --target mimir_bench_whole_model -j2
```

Les outils Python/Bash utilisent leurs propres options ; ils ne sont pas passés
au bridge Lua.

Le séparateur `--` transmet les arguments au script Mímir :

```bash
./bin/mimir --lua scripts/lua/tools/inspect_architectures.lua -- \
  --list vae_conv --params --layers --stats --runtime
./bin/mimir --lua scripts/lua/training/train_vae_conv.lua -- --help
```

Les scripts utilisant `lua/modules/args.lua` proposent une aide CLI. Vérifier
les options du script choisi avant d'entraîner, de convertir ou de lancer une
mesure. `show-graph.lua` dispose de son propre parser : lui transmettre ses
options directement, sans séparateur `--` isolé.

## Choisir un workflow Lua

| Besoin | Point de départ |
| --- | --- |
| Inspecter le registre | `lua/tools/inspect_architectures.lua` |
| Créer un modèle depuis le registre | `lua/templates/template_pipeline_args.lua` |
| Tester le cycle création/sauvegarde/chargement | `lua/tests/test_serialization_smoke.lua` |
| Créer et recharger des adaptateurs | `lua/examples/lora_dora.lua` |
| Entraîner un VAE image ou texte | `lua/training/train_vae_conv.lua`, `train_vae_texte.lua` |
| Entraîner Lumen | `lua/training/train_lumen_diffusion.lua` |
| Générer avec un modèle causal ou Lumen | `lua/inferences/causal_lm_generate.lua`, `lumen_text2img_generate.lua` |
| Encoder, décoder ou éditer une image | `lua/inferences/infer_vae_conv_generate.lua`, `generate_edit_vae_conv.lua` |
| Inspecter ou convertir un checkpoint | `lua/tools/analyze_model.lua`, `convert_checkpoint2safetensor.lua`, `convert_safetensors2raw_folder.lua` |
| Créer, compiler ou inspecter un MPK | `lua/tools/build_mpk.lua`, `compile_mpk.lua`, `load_mpk.lua` |
| Mesurer le moteur | `lua/benchmarks/run_suite.lua` |

Les templates `template_pipeline_*` appellent directement les API natives
`Mimir.Architectures`, `Mimir.Model`, `Mimir.Dataset` et `Mimir.Serialization`.
Le template paramétrable `template_pipeline_args.lua` accepte `--dataset` pour
activer l'entraînement, `--no-train` pour le désactiver et `--save` pour
sauvegarder. Les modules partagés se chargent avec leur nouveau chemin :

```lua
local Args = dofile(ROOTWORK .. "/scripts/lua/modules/args.lua")
local opts = Args.parse(arg)
```

Les modules `pipeline.lua` et `pipeline_api.lua` restent disponibles pour les
workflows qui les utilisent. Les templates ne les chargent pas implicitement.
Le [guide des scripts](../docs/02-User-Guide/10-Examples.md) détaille les
conversions, le MPK et les modules réutilisables.

## Lumen et migration des commandes

Le script d'entraînement Lumen se trouve désormais ici :

```bash
./bin/mimir --lua scripts/lua/training/train_lumen_diffusion.lua -- --help
./bin/mimir --lua scripts/lua/inferences/lumen_text2img_generate.lua -- --help
```

Les scripts ont été déplacés et les références du dépôt utilisent les nouveaux
chemins. Aucun wrapper de compatibilité ne conserve les anciens points
d'entrée. Adapter les commandes personnelles, les configurations externes et les
appels `dofile` qui désignent encore un ancien emplacement. Les noms de fichiers,
les arguments des scripts et les API Mímir restent les mêmes. Les chemins de
datasets, de checkpoints et de sorties ne sont pas déplacés par cette
réorganisation.
Les lanceurs à la racine, notamment `config.sh` et `run_mimir.sh`, conservent leur
emplacement ; les exemples applicatifs autonomes restent dans `examples/`.

## Formatage C/C++

[L'adaptateur Prettier](js/tools/prettier-plugin-cpp.cjs) utilise `clang-format`
avec le style partagé du projet. Installer les dépendances avec `npm ci`, puis
lancer depuis la racine :

```sh
npm run format:cpp
npm run format:cpp:check
npm run test:format:cpp
```

Le pilote `js/tools/format-cpp.mjs` sélectionne les sources sans parcourir les
datasets et checkpoints. Les prérequis, exclusions et réglages de l'éditeur
sont détaillés dans le [guide IDE](../ide/README.md#formater-le-cc-avec-prettier).

## Outils Python et Bash

```bash
# Vérifier les liens de documentation.
python3 scripts/python/tools/verify_docs.py

# Vérifier les stubs et SDK générés contre un binaire Mímir existant.
python3 scripts/python/tools/generate_ide_helpers.py --binary ./bin/mimir --check
bash scripts/bash/tools/verify_api_sync.sh

# Vérifier les diagrammes et leurs manifestes sans les régénérer.
python3 scripts/python/docs/generate_diagrams.py --check

# Afficher les éditeurs configurables sans écrire de fichiers.
python3 scripts/python/tools/configure_ide_workspace.py --print-editors
```

Les autres outils Python couvrent la génération Doctypes, les assets Viz,
l'installation desktop, le packaging IDE, les instantanés Colab et les audits
du runtime. `python/benchmarks/` contient les pilotes multi-framework ; les
sources natives correspondantes se trouvent dans `cpp/benchmarks/`.

`bash/tools/configure_build_target.sh` est chargé par `config.sh` pour choisir
l'architecture et la destination. Le préentraînement VGG16 se lance avec
`scripts/bash/training/pretrain_vgg16_feat.sh` ; il appelle le script Lua situé
dans `lua/training/` et utilise ses variables de configuration. `MIMIR_BIN`
permet de choisir son binaire ou son lanceur.

## Vérification et données

Un test de sérialisation natif constitue un premier contrôle :

```bash
./bin/mimir --lua scripts/lua/tests/test_serialization_smoke.lua
```

Les tests Python, Lua et JavaScript sont séparés dans leurs répertoires
respectifs. Certains lancent des services locaux, un navigateur ou des processus
natifs ; d'autres attendent un binaire ou un backend particulier. Lire leurs
arguments avant de les lancer. Les benchmarks mesurent des durées et ne
remplacent pas les tests de correction.

Les scripts d'entraînement et d'inférence peuvent lire les données et écrire
des checkpoints, CSV, images ou rapports. Choisir les entrées et sorties
explicitement. Les contraintes des checkpoints et de la reprise sont décrites
dans les [guides d'entraînement](../docs/02-User-Guide/04-Training.md) et de
[sérialisation](../docs/02-User-Guide/08-Checkpoints.md).
