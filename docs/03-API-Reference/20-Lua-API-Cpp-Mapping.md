# Correspondance API Lua vers C++

Cette page reflète `LuaScripting::registerAPI()` dans
`src/scriptings/Lua/luaScripting/LuaScripting.cpp`. Les implémentations sont
réparties dans `LuaScriptingModelAndRegistry.cpp`,
`LuaScriptingRuntimeAndViz.cpp`, `LuaScriptingTokenizerDataset.cpp`,
`LuaScriptingGraph.cpp` et `LuaScriptingArchitectureExport.cpp`.

Le stub IDE synchronisé est `ide/lua/mimir-api.lua`.
La section [Doctypes C/C++](../09-Doctypes/00-INDEX.md) explique les prototypes,
les types et la propriété des objets derrière ces appels.

## Modules enregistrés

| Namespace Lua | Surface | Bindings principaux |
| --- | --- | --- |
| `Mimir.Model` | cycle de vie, graphe validé, identité, forward/backward, optimiseur, dtype | `lua_createModel`, `lua_createModelFromGraph`, `lua_modelInstanceId`, `lua_allocateParams`, `lua_forwardPass`, `lua_backwardPass`, `lua_optimizerStep`, `lua_modelDType` |
| `Mimir.Architectures` | registre, configs, informations, dtypes | `lua_archAvailable`, `lua_archDefaultConfig`, `lua_archInfo`, `lua_archDtypes` |
| `Mimir.Layers` | inspection du graphe courant | `lua_layersAvailable`, `lua_layersByType`, filtres `lua_compute*` |
| `Mimir.Serialization` | save/load/détection/DebugJSON/export MPK | `lua_saveCheckpoint`, `lua_loadCheckpoint`, `lua_detectFormat`, `lua_saveEnhancedDebugJson`, `lua_exportArchitectureMpk` |
| `Mimir.Checkpoint` | alias legacy save/load | `lua_saveCheckpoint`, `lua_loadCheckpoint` |
| `Mimir.Tokenizer` | vocabulaire, BPE, tokens spéciaux, analyse | bindings `lua_*Tokenizer`, `lua_*Token`, `lua_*BPE` |
| `Mimir.Dataset` | chargement, accès, séquences | `lua_loadDataset`, `lua_getDataset`, `lua_prepareSequences` |
| `Mimir.Database` | builder de chargement avec cache | `lua_databaseLoad` |
| `Mimir.IO` | image RGB et contrôle des logs | `lua_readImageRGBU8`, `lua_setStdoutLogSuppressed` |
| `Mimir.Memory` | AdvancedRAMManager | `lua_memoryConfig`, `lua_memoryGetStats`, `lua_memoryClear` |
| `Mimir.Guard`, `Mimir.MemoryGuard` | limites et statistiques mémoire | bindings `lua_guard*`, `lua_memoryguard*` |
| `Mimir.Allocator` | allocateur dynamique | `lua_allocatorConfigure`, `lua_allocatorGetStats` |
| `Mimir.Htop` | monitoring asynchrone | bindings `lua_htop*` |
| `Mimir.Viz` | visualisation | bindings `lua_viz*` |
| `Mimir.Distributed` | MPI, rangs et barrière | `lua_distributedInitialize`, `lua_distributedShutdown`, `lua_distributedRank`, `lua_distributedWorldSize`, `lua_distributedIsMainProcess`, `lua_distributedBarrier` |
| `Mimir.Benchmark` | horloge monotone | `lua_benchmarkNow` |

`Mimir.NeuroPulse`, `Mimir.visualiser` et le global `readImageRGBU8` ne sont pas
enregistrés dans l'API actuelle.

## `Mimir.Model`

| Appel Lua | Binding C++ | Contrat synthétique |
| --- | --- | --- |
| `create(name, cfg?)` | `lua_createModel` | construit via le registre ; accepte aussi un chemin `.mpk` ou `.mpk.bin` sans charger les poids |
| `create_empty(name, cfg?)` | `lua_createEmptyModel` | mécanisme bas niveau des tests et imports, pas une voie utilisateur de définition d’architecture |
| `create_from_config(cfg)` | `lua_createModelFromConfig` | choisit l'architecture depuis une config complète |
| `create_from_graph(descriptor)` | `lua_createModelFromGraph` | valide et construit un `ScriptedGraphModel` ; retourne `true` ou `(false, err)` sans remplacer le modèle courant si le graphe est invalide |
| `instance_id()` | `lua_modelInstanceId` | identité de l’instance native courante, non sérialisée ; chaîne ou `(nil, err)` sans modèle actif |
| `build()` | `lua_buildModel` | no-op moderne, retourne le nombre de paramètres |
| `allocate_params()` | `lua_allocateParams` | `(true, count)` ou `(false, err)` |
| `init_weights(method?, seed?)` | `lua_initWeights` | initialise les poids |
| `get_layers()`, `clear_layers()` | `lua_getModelLayers`, `lua_clearModelLayers` | inspection/modification du graphe |
| `push_layer(...)`, `set_layer_io(...)` | `lua_pushLayer`, `lua_setLayerIO` | mécanismes internes/tests/import MPK expérimental ; architecture native définie dans une classe C++ dérivée de `Model` |
| `forward(input, training?)` | `lua_forwardPass` | liste int/float ou tenseurs nommés |
| `backward(gradient)` | `lua_backwardPass` | rétropropagation |
| `zero_grads()`, `get_gradients()` | `lua_zeroGradients`, `lua_getGradients` | gestion des gradients |
| `optimizer_step(lr, type?)` | `lua_optimizerStep` | SGD, Adam, AdamW, Lion, Adafactor, RAdam, NAdam, RMSprop ou LAMB |
| `dtype()`, `dtype(name)` | `lua_modelDType` | lit/fixe le dtype du modèle |
| `set_autocast()`, `set_autocast(dtype)` | `lua_modelAutocast` | lit/fixe le dtype AMP, distinct du stockage |
| `get_config()` | `lua_modelGetConfig` | copie de la configuration courante |
| `causal_lm_prepare_corpus(...)`, `causal_lm_train(...)` | `lua_causalLmPrepareCorpus`, `lua_causalLmTrainCorpus` | corpus/BPE et entraînement natifs du modèle causal |
| `causal_lm_generate(...)`, `causal_lm_chat(...)` | `lua_causalLmGenerate`, `lua_causalLmChat` | génération et conversation natives |
| `causal_lm_reset_memory(...)`, `causal_lm_memory_size(...)` | `lua_causalLmResetMemory`, `lua_causalLmMemorySize` | historique conversationnel |
| `hardware_caps()`, `set_hardware(bool)` | `lua_getHardwareCaps`, `lua_setHardwareAccel` | capacités et activation matérielle |

Les helpers `forward_prompt_image_seed`, `encode_prompt`, `get_optimizer`,
`set_optimizer` et `reset_optimizer_state` ne sont pas enregistrés.

`create_from_graph` est le point d’entrée natif de `nn.Module.build(...)` en
JavaScript. Le descripteur indique formes, couches, connexions et sortie ;
allocation et initialisation restent explicites dans l’API native. Voir
[le tutoriel JS et MPK](../08-Tuto/18-Tuto-Architecture-JavaScript.md).

Les callbacks ont la signature compatible avec l’API C de Lua
`int(lua_State*)` : l’entier retourné compte les résultats empilés.
Ce sont des méthodes statiques privées enregistrées par `LuaScripting`,
pas une ABI C publique générale du moteur. La
[fiche scripting et sérialisation](../09-Doctypes/03-Scripting-Serialization.md)
précise la durée de vie de l’état Lua et les conversions d’erreur.

## `Mimir.Layers`

`Mimir.Layers.available()` retourne les types canoniques de
`LayerRegistry::get_all_supported_types()`. Pour chaque nom retourné, le
runtime crée une fonction d'inspection :

```lua
local types = Mimir.Layers.available()
local convs = Mimir.Layers.Conv2d()
local norms = Mimir.Layers.RMSNorm()
local same = Mimir.Layers.by_type("RMSNorm")
```

Les fonctions lowercase sont des filtres de compatibilité, pas des kernels
appelables depuis Lua :

- `conv2d`, `linear`, `maxpool2d`, `avgpool2d` ;
- `activation`, `batchnorm`, `layernorm`, `attention`.

Elles retournent les layers correspondants du modèle courant.

## `Mimir.IO`

```lua
local decoded, err = Mimir.IO.read_image_rgb_u8("image.png", 256, 256)
assert(decoded, err)
-- decoded = { image = {...}, width = 256, height = 256, channels = 3 }
```

`readImageRGBU8` est l'alias camelCase dans `Mimir.IO`. Les fonctions
`suppress_stdout_logs` et `suppressStdoutLogs` partagent le même binding.

## Sérialisation

| Appel | Binding C++ | Formats/retour |
| --- | --- | --- |
| `Serialization.save(path, format?, options?)` | `lua_saveCheckpoint` | `safetensors`, `raw_folder`, `debug_json`, `onnx` et alias ; `true` ou `(false, err)` |
| `Serialization.load(path, format?, options?)` | `lua_loadCheckpoint` | format explicite, `auto` ou auto-détection si omis ; `true` ou `(false, err)` |
| `Serialization.detect_format(path)` | `lua_detectFormat` | `SAFETENSORS`, `RAWFOLDER`, `DEBUGJSON`, `ONNX` ou `(nil, err)` |
| `Serialization.save_enhanced_debug(path, options?)` | `lua_saveEnhancedDebugJson` | DebugJSON enrichi |
| `Serialization.export_mpk(path, options?)` | `lua_exportArchitectureMpk` | architecture `.mpk`, binaire `.mpk.bin` optionnel ; `true` ou `(false, err)` |

Le chargement ONNX reconstruit les opérations prises en charge ; les limites
du lecteur et de l’export sont distinctes. DebugJSON reste en écriture
seulement. Le [contrat de sérialisation](16-Serialization.md) détaille les
formats et la reconstruction des modèles externes.

`export_mpk` conserve les couches et connexions du modèle courant sans ses
poids. `options.compile=true` produit aussi `<path>.bin` ; une chaîne choisit
un autre chemin `.mpk.bin`. Ce callback utilise les codecs MPK partagés sous
`ROOTWORK` ; MPK n’est pas une valeur de l’enum C++ `CheckpointFormat`.

Les options de chargement effectivement lues sont `load_tokenizer`,
`load_encoder`, `load_optimizer`, `strict_mode`, `validate_checksums`,
`mapping_json`, `tensor_mapping_json`, `apply_model_config`,
et `load_layer_metadata`.

`apply_model_name` et `metadata_only` sont des options C++ de `LoadOptions`,
actuellement non lues par le binding Lua.

## Fonctions et alias globaux

Fonctions : `log`, `read_json`, `write_json`.

Alias de tables : `model`, `architectures`, `tokenizer`, `dataset`, `Memory`,
`MemoryGuard`, `Allocator`, `htop`, `viz`. `Mimir.model` est aussi un alias de
`Mimir.Model`.

Il n'existe pas de global `Mimir.Args` : utilisez
`dofile(ROOTWORK.."/scripts/lua/modules/args.lua")` puis `Args.parse(arg)`.

## Étapes suivantes

- [Vue d'ensemble de l'API](00-API-Overview.md)
- [Doctypes C/C++](../09-Doctypes/00-INDEX.md)
- [Stub EmmyLua](../../ide/lua/mimir-api.lua)
- [`Mimir.IO`](21-IO.md)
