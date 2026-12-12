# Référence : variables d'environnement

Cette page répertorie les variables d'environnement effectivement lues par le
runtime Mímir. Utilisez-la pour configurer le dispatch, les fast-paths et les
limites propres à chaque backend sans recompiler le projet.

## Sur cette page

- [1) Runtime global et dispatch](#1-runtime-global-et-dispatch)
- [Configuration JSON `env`](#configuration-json-env)
- [2) Configuration par backend (CPU/CUDA/ROCM)](#2-configuration-par-backend-cpucudarocm)
- [Sélection SIMD CPU](#sélection-simd-cpu)
- [Accélérations CPU, dtypes et mémoire](#accélérations-cpu-dtypes-et-mémoire)
- [Sessions TPU et FPGA](#sessions-tpu-et-fpga)
- [Préchargement des datasets](#préchargement-des-datasets)
- [3) Vulkan/OpenCL (offload Linear/MatMul + Conv2d/ConvTranspose2d)](#3-vulkanopencl-offload-linearmatmul--conv2dconvtranspose2d)
- [4) Planner et fusion](#4-planner-et-fusion)
- [4.1) Verbose runtime et cartographie planner](#41-verbose-runtime-et-cartographie-planner)
- [5) Bridge scripting (injectées par Mímir)](#5-bridge-scripting-injectées-par-mímir)
- [6) Variables système utilisées](#6-variables-système-utilisées)
- [7) Variables utilisées côté scripts Lua (scripts/)](#7-variables-utilisées-côté-scripts-lua-scripts)
- [8) Non-env (souvent confondu)](#8-non-env-souvent-confondu)
- [9) Références code](#9-références-code)
- [Étapes suivantes](#étapes-suivantes)

> **Attention**
> Une variable inconnue est généralement ignorée. Vérifiez son nom dans cette
> page et dans la source indiquée avant de conclure qu'un backend l'a appliquée.

Conventions :

- Pour les booléens, utilisez préférentiellement `0` ou `1`.
- Dans les parsers principaux (`RuntimeConfig::fromEnv`), les valeurs `0`, `false`, `no`, `off` désactivent; toute autre valeur non vide active.
- Les variables marquées "injectée" sont posées par Mímir pour les bridges, pas destinées à être fixées manuellement dans un usage standard.

## Configuration JSON `env`

Les variables de cette page peuvent être placées dans la section racine `env`
d'un fichier utilisé avec `--conf` ou `--config` :

```json
{
  "env": {
    "OMP_NUM_THREADS": 8,
    "MIMIR_ACCEL_VERBOSE": 1,
    "MIMIR_DISABLE_OPENCL": true
  }
}
```

L'ordre réel est : lecture JSON, application des `--override`, export de `env`,
puis construction/exécution du run. La config a priorité sur le shell. Les
valeurs acceptées sont chaîne, nombre ou booléen. `OMP_NUM_THREADS` déclenche en
plus `omp_set_num_threads()` dans les builds OpenMP.

> **Limitation**
> Une variable consommée avant le chargement de la config ne peut pas modifier
> rétroactivement cette phase. Par exemple, la verbosité du tee de logs est
> choisie au tout début du processus; placez `MIMIR_CONSOLE_VERBOSE=1` dans le
> shell si vous devez modifier ce démarrage précis.

## 1) Runtime global et dispatch

| Variable | Type | Défaut | Effet |
| --- | --- | --- | --- |
| `MIMIR_ACCEL_VERBOSE` | bool | `0` | Active des logs de décision d'accélération (CPU/GPU/offload). |
| `MIMIR_RUNTIME_TRACE` | bool | `0` | Active une trace d'exécution layer-par-layer (backend réellement utilisé, chemin d'appel, taille de sortie). |
| `MIMIR_ALLOCATOR_LOG` | bool | `0` | Émet un résumé des métriques `RuntimeAllocator` en fin de `forward` et `backward` (allocations, total alloué, usage courant/pic, pool scratchpad, fuite potentielle). |
| `MIMIR_ALLOCATOR_LOG_VERBOSE` | bool | `0` | Ajoute le détail des buffers du pool scratchpad (`tag`, taille) quand `MIMIR_ALLOCATOR_LOG=1`. |
| `MIMIR_DISABLE_CPU` | bool | `0` | Désactive explicitement le runtime CPU. |
| `MIMIR_DISABLE_CUDA` | bool | `0` | Désactive explicitement le runtime CUDA. |
| `MIMIR_DISABLE_ROCM` | bool | `0` | Désactive explicitement le runtime ROCm. |
| `MIMIR_DISABLE_VULKAN` | bool | `0` | Désactive le backend Vulkan Compute. |
| `MIMIR_DISABLE_OPENCL` | bool | `0` | Désactive le backend OpenCL Compute. |
| `MIMIR_DISABLE_TPU` | bool | `0` | Désactive la session TPU, même si elle a été demandée. |
| `MIMIR_DISABLE_FPGA` | bool | `0` | Désactive la détection/session FPGA. |
| `MIMIR_ALLOW_SOFTWARE_GPU` | bool | `0` | Autorise `Model` à retenir les devices Vulkan/OpenCL logiciels dans sa sélection automatique ; destinés aux tests, ils ne prouvent pas une exécution sur GPU physique. |

Notes sur les colonnes allocator (quand `MIMIR_ALLOCATOR_LOG=1`) :

- Attribution mémoire par backend sur le forward : `backend_cpu_*`, `backend_vulkan_*`, `backend_cuda_*`, `backend_rocm_*`, `backend_other_*`.
- Les métriques sont disponibles en MB et en bytes (`*_mb`, `*_bytes`) pour éviter les faux zéros sur petits runs.
- Les champs `guard_*` et `dyn_*` reflètent la mémoire globale suivie par `MemoryGuard` et `DynamicTensorAllocator`.

## 2) Configuration par backend (CPU/CUDA/ROCM)

Les suffixes sont lus via `RuntimeConfig::fromEnv("CPU"|"CUDA"|"ROCM")`.
Les défauts d’activation indiqués dans cette table sont ceux appliqués par
l’initialisation de `Model` : une construction directe de `RuntimeConfig` ou
un appel isolé à `fromEnv()` laisse les flags de fast-path à `false` si les
variables correspondantes sont absentes.

### Suffixes supportés

| Suffixe | Type | Défaut | Effet |
| --- | --- | --- | --- |
| `_LINEAR` | bool | `1` | Active fast-path `Linear` sur le backend. |
| `_LINEAR_MIN_OPS` | int | `0` | Seuil minimal d'opérations pour offload `Linear`. |
| `_CONV` | bool | `1` (CUDA/ROCM) | Active fast-path `Conv2d`. |
| `_CONV_MIN_OPS` | int | `0` (CUDA/ROCM) | Seuil minimal d'opérations pour `Conv2d`. |
| `_NORM` | bool | `1` (CUDA/ROCM) | Active fast-path normalisations (`LayerNorm`/`RMSNorm`). |
| `_NORM_MIN_ELEMS` | int | `0` (CUDA/ROCM) | Seuil minimal en nombre d'éléments pour normalisations. |
| `_ATTENTION` | bool | `1` (CUDA/ROCM) | Active fast-path attention (`Self`/`MultiHead`/`Cross`). |
| `_ATTENTION_MIN_OPS` | int | `0` (CUDA/ROCM) | Seuil minimal d'opérations pour attention. |
| `_DEVICE` | int | `0` | Index de device à utiliser pour le backend. |

### Exemples concrets

- CUDA: `MIMIR_CUDA_LINEAR`, `MIMIR_CUDA_CONV`, `MIMIR_CUDA_DEVICE`.
- ROCm: `MIMIR_ROCM_LINEAR`, `MIMIR_ROCM_ATTENTION_MIN_OPS`.
- CPU: `MIMIR_CPU_LINEAR`, `MIMIR_CPU_LINEAR_MIN_OPS`.

Notes CPU:

- Le runtime CPU est le fallback de référence.
- Le code force un comportement spécifique CPU: `MIMIR_CPU_LINEAR` est actif par défaut et `MIMIR_CPU_LINEAR_MIN_OPS` vaut `0` si non défini.

Important:

- Il n'existe pas de variable globale `MIMIR_CUDA=1` ou `MIMIR_ROCM=1` dans le code actuel. L'activation se fait par les flags de fast-path (`MIMIR_CUDA_*`, `MIMIR_ROCM_*`) et les kill-switch `MIMIR_DISABLE_*`.
- Par défaut, les fast-paths sont auto-activés. Pour forcer un mode CPU-only,
  utilisez `MIMIR_DISABLE_CUDA=1`, `MIMIR_DISABLE_ROCM=1`,
  `MIMIR_DISABLE_VULKAN=1`, `MIMIR_DISABLE_OPENCL=1` et `MIMIR_TPU=0`.

### Sélection SIMD CPU

`MIMIR_CPU_ISA` sélectionne une variante disponible dans le build et supportée
par le CPU et son OS :

| Valeur | Sélection |
| --- | --- |
| `auto` ou absence | variante disponible la plus large au départ ; l'autotune peut comparer des ISA admissibles par opération |
| `scalar` | calcul scalaire |
| `sse2` / `sse` | SSE2 |
| `avx` / `avx256` | AVX, vecteurs de 256 bits |
| `avx2` | AVX2 |
| `avx512` / `avx512f` | AVX512 |

Une valeur inconnue ou indisponible est refusée, sans exécuter une instruction
non supportée. La sélection est lue une fois ; définissez-la avant le lancement.
`Model.hardware_caps().simd` permet d'inspecter la variante sélectionnée et les
sous-capacités détectées. Un flag SSE3, AVX512BW ou F16C détecté n'implique pas
un kernel indépendant pour chaque opération du framework.

Avec l'autotune actif, le choix mesuré d'une opération est propagé à ses
workers sans changer l'ISA des autres opérations. Une demande explicite par
`MIMIR_CPU_ISA` est prioritaire et désactive ces comparaisons entre ISA.
L'option CMake existante `ENABLE_SIMD` contrôle la compilation des variantes.

### Accélérations CPU, dtypes et mémoire

| Variable | Valeurs | Défaut | Effet |
| --- | --- | --- | --- |
| `MIMIR_CPU_SHA` | `auto`, `scalar`, `sha` | `auto` | SHA-256 SHA-NI si CPU et build compatibles, sinon scalaire. `sha` indisponible est une erreur ; les empreintes sont identiques. Indépendant de l'ISA AVX choisie. |
| `MIMIR_CPU_LOW_PRECISION` | `auto`, `scalar`, `avx2`, `vnni`, `avx512bf16`, `amx` | `auto` | Sélection des produits natifs I8/BF16/F16 selon dtype, forme, CPU, OS, compilateur et restriction ISA. Ne change pas le dtype du modèle. Un chemin forcé incompatible est refusé. |
| `MIMIR_CPU_HUGEPAGES` | `auto`, `off`, `advise` | `auto` | `auto` et `advise` conseillent `MADV_HUGEPAGE` sous Linux pour les plages intérieures de 2 Mio des allocations admissibles d'au moins 4 Mio. Aucun changement global, aucune garantie de backing effectif. |
| `MIMIR_CPU_ZERO` | `auto`, `libc`, `clzero` | `auto` | `auto` garde `memset` libc. `clzero` est un essai explicite, réservé aux CPU AMD compatibles à lignes de cache de 64 octets ; une demande indisponible est refusée. |
| `MIMIR_CPU_AFFINITY` | `auto`, `none` | `auto` du lanceur | `run_mimir.sh` organise les places physiques avant SMT ; `none` ne fixe pas de placement. Les réglages OpenMP explicites sont conservés. |

Les kernels I8 accumulent exactement en INT64, y compris les valeurs `-128`.
VNNI concerne I8 ; AVX512-BF16 concerne BF16 ; AMX requiert la variante du
dtype, les états de tuiles autorisés par l'OS et la permission du processus.
Les variantes AMX ont été compilées, mais ne sont pas validées matériellement
sur le Ryzen 5 5500U. BF16/F16 utilisent une accumulation FP32 dont l'ordre
SIMD/AMX peut modifier l'arrondi ; F16C est une conversion FP16, pas un
produit matriciel FP16 natif.

Le runtime utilise ces chemins pour `Linear` autocast F16/BF16 et pour le
produit typé I8. En `auto` sur AVX2, l'expansion directe F16/BF16 est limitée
aux grandes projections d'une ligne (`m=1`, `n>=1024`, `k>=64`). Les lots
conservent le produit FP32 packed après arrondi, mesuré plus rapide sur Zen 2.
Le choix low-precision `scalar` n'y désactive donc pas le SIMD du produit FP32.
Le mode `scalar` de cette variable concerne uniquement les kernels réduits ;
utiliser aussi `MIMIR_CPU_ISA=scalar` pour limiter le dispatcher SIMD.

L'API explicite `RuntimeCpuInt4::matmul` accepte uniquement `auto`, `scalar`
ou `avx2` pour `MIMIR_CPU_LOW_PRECISION`. Elle exige des poids INT4 déjà
empaquetés et des échelles par ligne ; aucun modèle n'est automatiquement
quantifié par cette variable.

`bin/mimir_cpu_info --json` expose topologie, CPUID/état OS et sélections.
`--devices` ajoute l'inventaire Vulkan/OpenCL sans demander ROCm. Une capacité
annoncée n'est pas une preuve d'exécution de kernel. Aucun flag ne fournit
actuellement un adaptateur NPU/XDNA, XMX, ACE ou DSA.
Voir les [chemins et limites CPU](../05-Advanced/01-Performance.md#détection-topologie-et-choix-mesurés).

### Sessions TPU et FPGA

| Variable | Défaut | Usage |
| --- | --- | --- |
| `MIMIR_TPU` | désactivé | La valeur exacte `1` demande la session JAX/XLA/PJRT sur un vrai device TPU. Une demande indisponible est une erreur. |
| `MIMIR_TPU_DEVICE` | `0` | Index du device TPU sélectionné par le worker. |
| `MIMIR_TPU_TARGET` | `auto` | Cible `auto`, `TPU-v5e1` ou `TPU-v6e1`, validée par le worker. |
| `MIMIR_TPU_PYTHON` | `python3` | Exécutable Python du worker. |
| `MIMIR_TPU_WORKER` | chemin fourni par le build | Chemin explicite de `src/runtimes/tpu/worker.py`. |
| `MIMIR_FPGA_IO` | actif si le firmware le permet | La valeur exacte `0` désactive le staging dataset et la conversion/contrôle de checkpoints FPGA. |
| `MIMIR_FPGA_ALLOW_RGB_LED` | désactivé | La valeur exacte `1` autorise `Mimir.FPGA.set_rgb_led` pour la LED RGB intégrée de l'iCESugar-Pro. Chaque commande a un bail maximal de 5 s. |
| `MIMIR_FPGA_ALLOW_GPIO` | désactivé | La valeur exacte `1` autorise `Mimir.FPGA.write_gpio` sur les 98 signaux logiques du brochage officiel P2–P6. Sorties LVCMOS33 0/1 uniquement, bail de 1 à 5 s et retour en haute impédance à l'expiration. |
| `MIMIR_FPGA_DEVICE` | tty détecté | Remplacement du chemin tty pour un périphérique identifié par la détection. |
| `MIMIR_FPGA_SYSFS_ROOT` | `/sys/bus/usb/devices` | Racine sysfs utilisée par la détection FPGA. |

La session TPU actuelle utilise un worker POSIX et les dépendances JAX adaptées.
FPGA fournit un chemin d'I/O, de diagnostics et un contrôle hôte borné de la
LED RGB intégrée et des GPIO numériques P2–P6 selon le firmware ; ses couches
neuronales restent sur CPU/GPU. Les sorties LED et GPIO sont refusées par défaut;
les GPIO restent limitées aux signaux du brochage, au niveau 3,3 V et à un bail
de cinq secondes au plus. P1 ne présente aucun signal GPIO dans le brochage
officiel. Les broches d'alimentation 3,3 V/5 V et GND ne sont jamais adressables.
Ces variables ne constituent pas une preuve d'exécution matérielle.
`Model.hardware_caps()` expose les états des sessions.

## 3) Vulkan/OpenCL (offload Linear/MatMul + Conv2d/ConvTranspose2d)

| Variable | Type | Défaut | Effet |
| --- | --- | --- | --- |
| `MIMIR_GPU_SHARED_MEMORY` | `auto` ou `off` | `auto` | Autorise le staging Vulkan par segments directement dans l'arène cohérente mappée sur device intégré admissible ; évite l'arène hôte intermédiaire, sans résidence complète entre couches. OpenCL garde son staging actuel. |
| `MIMIR_VULKAN_LINEAR` | bool | `1` | Active offload `Linear` (et gating MatMul/BatchMatMul du runtime) vers Vulkan. |
| `MIMIR_VULKAN_LINEAR_MIN_OPS` | int | `0` | Seuil minimal d'opérations pour Vulkan `Linear`/MatMul. |
| `MIMIR_VULKAN_CONV` | bool | `1` | Active offload `Conv2d` et `ConvTranspose2d` vers Vulkan. |
| `MIMIR_VULKAN_CONV_MIN_OPS` | int | `0` | Seuil minimal d'opérations pour Vulkan `Conv2d`/`ConvTranspose2d`. |
| `MIMIR_VULKAN_SHADER_DIR` | path | auto | Dossier prioritaire des shaders SPIR-V externes de `VulkanCompute`. |
| `MIMIR_VULKAN_LINEAR_SPV` | path | auto | Chemin explicite du shader SPIR-V `linear_forward.comp.spv` (Linear). |
| `MIMIR_OPENCL_LINEAR` | bool | `1` | Active offload `Linear` (et gating MatMul/BatchMatMul du runtime) vers OpenCL. |
| `MIMIR_OPENCL_LINEAR_MIN_OPS` | int | `0` | Seuil minimal d'opérations pour OpenCL `Linear`/MatMul. |

Notes Vulkan SPIR-V:

- La cible `mimir_shaders` compile les onze shaders externes listés par CMake :
  Linear, opérations pointwise et convolutions 2D. `mimir_core` dépend de cette
  cible : compiler un client SDK ou un test natif produit aussi ces fichiers.
  Les kernels de référence ND/Primer de `PortableRuntime` sont embarqués dans
  le binaire et ne dépendent pas de ce dossier.
- Après `MIMIR_VULKAN_SHADER_DIR`, la recherche sous Linux consulte les dossiers
  `shaders` près de l'exécutable et de son parent, puis `share/mimir/shaders`
  sous son parent. Les anciens chemins relatifs au répertoire courant restent
  disponibles, dont `bin/shaders` et `build/shaders`.
- `MIMIR_VULKAN_LINEAR_SPV` garde la priorité pour le seul shader Linear.
  Définir ces chemins avant le premier calcul, les pipelines étant mis en cache.

## Préchargement des datasets

| Variable | Type | Défaut | Effet |
| --- | --- | --- | --- |
| `MIMIR_DATASET_PREFETCH` | entier | `8` natif ; `10` via `run_mimir.sh` | Nombre fixe d'échantillons anticipés, entre 0 et 256, plus l'échantillon en cours. `0` conserve le chargement synchrone. |
| `MIMIR_DATASET_PREFETCH_BYTES` | octets | `67108864` | Budget de la file de préparation native. `0` désactive l'anticipation. Un élément demandé trop grand peut être préparé seul, sous les contrôles RAM du dataset. |

Ces réglages sont lus à la création du lecteur lazy. Le lanceur actuel force
`MIMIR_DATASET_PREFETCH=10` : une valeur différente exportée dans le shell est
écrasée. Pour désactiver cette anticipation avec ce lanceur, utiliser
`MIMIR_DATASET_PREFETCH_BYTES=0`, dont la valeur est conservée. Les scripts et les bridges
peuvent fournir l'ordre mélangé via `Mimir.Dataset.prefetch(indices)` ; les
boucles natives le fournissent automatiquement. Voir [l'API Dataset](13-Dataset.md#préchargement-en-arrière-plan)
pour les compteurs, les durées de vie et les limites de l'anticipation.

VAEText en mode `all` utilise un cache de tokens sur disque lu par blocs,
réglé par `--text-token-cache-dir` et `--text-token-cache-block-bytes`.
`MIMIR_DATASET_PREFETCH_BYTES` ne borne pas ce cache et ne modifie pas ses
blocs. La file ci-dessus reste utilisée par son parcours historique `sample`.
Voir le [guide VAEText](../02-User-Guide/11-VAEText.md#parcours-complet-et-cache-de-tokens).

## 4) Planner et fusion

Les défauts ci-dessous sont ceux du moteur C++ lorsque les variables sont
absentes. `run_mimir.sh` fournit ses propres valeurs ; elles sont précisées
séparément pour permettre des comparaisons reproductibles.

| Variable | Type | Défaut moteur | Effet |
| --- | --- | --- | --- |
| `MIMIR_ENABLE_PLANNER` | bool | `1` | Active le plan de graphe. La calibration runtime reste indépendante. |
| `MIMIR_PLANNER_FUSION` | bool | valeur de `MIMIR_ENABLE_FUSION`, sinon `1` | Active les fusions du plan, y compris les candidats pointwise natifs. Prioritaire sur l’ancien nom. |
| `MIMIR_ENABLE_FUSION` | bool | `1` | Alias de compatibilité utilisé si `MIMIR_PLANNER_FUSION` est absent. |
| `MIMIR_ENABLE_FUSION_TRAIN` | bool | `1` | Autorise les fusions en entraînement avec conservation du contexte backward. `0` les désactive en entraînement. |
| `MIMIR_PLANNER_DUMP` | bool | `0` | Émet un dump lorsque le plan doit être publié. |
| `MIMIR_PLANNER_MODE` | texte | `cost` | `legacy`, `static` ou `cost`. Le mode `cost` utilise le modèle de coût s’il est actif. |
| `MIMIR_PLANNER_COST_MODEL` | bool | `1` | Autorise le mode `cost` ; avec `0`, une demande `cost` est traitée comme `legacy`. N’arrête pas l’autotuning des opérations. |
| `MIMIR_PLANNER_BUFFER_REUSE` | bool | `1` en mode `cost`, sinon `0` | Autorise la réutilisation de buffers lorsque le chemin runtime peut appliquer le plan. |
| `MIMIR_RUNTIME_AUTOTUNE` | bool | `1` | Mesure les choix d’exécution natifs et les fusions rejouables. Peut comparer plusieurs configurations CPU même avec un seul backend. La valeur exacte `0` désactive les mesures. |
| `MIMIR_RUNTIME_AUTOTUNE_PER_PASS` | entier ou `full` | `1` | Budget de nouvelles signatures mesurées par passage d'entraînement `Model` : entier positif, `0` pour différer les nouvelles sondes, `-1` ou `full` pour une calibration exhaustive dès le premier passage. Les routes en cache restent utilisables. |
| `MIMIR_PLANNER_AUTOTUNE` | bool | `1` | Ancien réglage lu uniquement si `MIMIR_RUNTIME_AUTOTUNE` est absent. Même convention de désactivation par `0`. |
| `MIMIR_PLANNER_CALIBRATION_MAX_BYTES` | octets | mémoire disponible | Plafond explicite des temporaires de calibration, aussi soumis à la mémoire disponible et au `MemoryGuard`. `0` interdit une nouvelle mesure nécessitant des copies. |
| `MIMIR_PLANNER_SCRATCH_BYTES` | octets | cache L2 détecté | Budget de tuilage de la convolution pointwise CPU, également limité par le `MemoryGuard`. |
| `MIMIR_PLANNER_JSON` | path | non défini | Fichier JSON du plan écrit lorsqu’un dump est émis ; le dossier doit être accessible en écriture. |
| `MIMIR_PLANNER_STDOUT` | bool | `0` | Envoie le dump au terminal plutôt qu’au seul fichier de logs. |
| `MIMIR_PLANNER_TERMINAL` | bool | `0` | Alias de `MIMIR_PLANNER_STDOUT`, utilisé lorsque ce dernier est absent. |

Le lanceur `run_mimir.sh` initialise les valeurs suivantes si elles ne sont pas
fournies dans son environnement :

| Variable | Défaut du lanceur |
| --- | --- |
| `MIMIR_PLANNER_MODE` | `cost` |
| `MIMIR_PLANNER_COST_MODEL` | `1` |
| `MIMIR_PLANNER_FUSION`, `MIMIR_ENABLE_FUSION_TRAIN` | `1` |
| `MIMIR_PLANNER_BUFFER_REUSE` | `1` |
| `MIMIR_RUNTIME_AUTOTUNE` | `1` |
| `MIMIR_PLANNER_DUMP` | `0` |
| `MIMIR_PLANNER_JSON` | `.mimir-spill/execution-plan.json` |

Quand l'autotune est activé, le budget par défaut évite les nouvelles sondes
pendant le premier forward/backward d'entraînement et le premier update d'un
optimiseur neuf, puis autorise une signature froide par passage. Les modèles
imbriqués partagent le budget parent. La parité et les mesures restent
nécessaires avant de publier une nouvelle décision ; la durée d'une mesure
individuelle n'est pas plafonnée par ce compteur. L'API de routage directe hors
`Model` garde sa calibration complète, comme la configuration de benchmarks
qui fixe explicitement `MIMIR_RUNTIME_AUTOTUNE_PER_PASS=-1`.

Le lanceur renseigne donc `MIMIR_RUNTIME_AUTOTUNE` et `MIMIR_PLANNER_FUSION`
même si seuls les anciens noms ont été exportés. Avec ce lanceur, utiliser les
noms prioritaires pour désactiver ces fonctions.

La fusion pointwise GPU respecte aussi le réglage `_LINEAR` du backend et
`_LINEAR_MIN_OPS`, comparé ici au nombre d’éléments de la chaîne. Elle reste
soumise aux contrôles de formes, au budget de staging et à la calibration.
Aucun réglage n’impose la sélection d’un kernel fusionné plus lent ou non
conforme. Voir [Planificateur d’exécution](../04-Architecture-Internals/22-Planning.md).

## 4.1) Verbose runtime et cartographie planner

Avec `MIMIR_ACCEL_VERBOSE=1`, le runtime émet au début du forward:

- le matériel/runtime sélectionné en priorité,
- un scan des types de layers demandés par le modèle,
- une cartographie planner (`planner_map`) indiquant, pour chaque layer, la fusion prévue et le chemin d'appel anticipé.

Avec `MIMIR_RUNTIME_TRACE=1`, le runtime ajoute une trace d'exécution réelle layer-par-layer:

- backend effectivement utilisé (`CUDA`, `ROCM`, `CPU_RUNTIME`, `CPU`, `VULKAN`, `OPENCL`, `FUSED_SKIP`),
- chemin d'appel effectif (`runtime_router.dispatchForwardLayer`, `linear_accel_chain`, `cpu_switch_kernel`, etc.),
- taille de sortie produite.

Exemple rapide:

```bash
export MIMIR_ACCEL_VERBOSE=1
export MIMIR_RUNTIME_TRACE=1
./run_mimir.sh --lua scripts/lua/benchmarks/benchmark.lua
```

## 5) Bridge scripting (injectées par Mímir)

### Contrôle bridge + metadata

| Variable | Type | Portée | Description |
| --- | --- | --- | --- |
| `MIMIR_BRIDGE_CMD_FILE` | path | injectée | Fichier de commandes bridge (retour script -> hôte). |
| `MIMIR_BRIDGE_ARCH_INFO_JSON` | json | injectée | Metadata des architectures (nom, description, config). |
| `MIMIR_BRIDGE_DTYPES_JSON` | json | injectée | Liste des dtypes exposés au bridge. |
| `MIMIR_BRIDGE_ARCH_AVAILABLE_JSON` | json | injectée | Liste des architectures disponibles. |
| `MIMIR_BRIDGE_ARCH_CACHE_JSON` | json | injectée | Cache architecture/params côté bridge. |
| `MIMIR_BRIDGE_DTYPES_COUNT` | int | injectée | Nombre de dtypes exposés. |
| `MIMIR_BRIDGE_ARCH_AVAIL_COUNT` | int | injectée | Nombre d'architectures disponibles. |

### Contexte script

| Variable | Type | Portée | Description |
| --- | --- | --- | --- |
| `MIMIR_ARG_JSON` | json | injectée | Arguments script sérialisés (tableau JSON). |
| `MIMIR_CONF_JSON` | json | injectée | Configuration active sérialisée. |
| `MIMIR_CONF_PATH` | string | injectée | Chemin de conf courant (si applicable). |
| `MIMIR_CONF_DIR` | string | injectée | Dossier de conf courant (si applicable). |
| `MIMIR_GLOBAL_NAMESPACE` | string | injectée | Namespace racine exposé au script (ex: `Mimir`). |
| `ROOTWORK` | path | normalisée | Racine de travail explicite, ou répertoire courant si absente ; également exposée comme global Lua. |

### Aliases injectés

| Variable | Type | Portée | Description |
| --- | --- | --- | --- |
| `MIMIR_ALIAS_MODEL` | string | injectée | Alias objet modèle. |
| `MIMIR_ALIAS_ARCHITECTURES` | string | injectée | Alias registre architectures. |
| `MIMIR_ALIAS_TOKENIZER` | string | injectée | Alias tokenizer. |
| `MIMIR_ALIAS_DATASET` | string | injectée | Alias dataset. |
| `MIMIR_ALIAS_MEMORY` | string | injectée | Alias module mémoire. |
| `MIMIR_ALIAS_MEMORY_GUARD` | string | injectée | Alias guard mémoire. |
| `MIMIR_ALIAS_ALLOCATOR` | string | injectée | Alias allocator. |
| `MIMIR_ALIAS_HTOP` | string | injectée | Alias monitoring terminal. |
| `MIMIR_ALIAS_VIZ` | string | injectée | Alias visualisation. |

## 6) Variables système utilisées

| Variable | Type | Défaut | Utilisation |
| --- | --- | --- | --- |
| `TMPDIR` | path | `/tmp` | Emplacement des fichiers temporaires bridge (dont cache `mimir_bridge_arch_cache.json`). |
| `OMP_NUM_THREADS` | entier | CPU logiques autorisés / rangs MPI via le lanceur | Plafond OpenMP ; le routeur peut mesurer des équipes plus petites selon forme et topologie. |
| `OMP_PLACES`, `OMP_PROC_BIND`, `GOMP_CPU_AFFINITY` | placement OpenMP | placement physique avant SMT, `close`, via le lanceur | Les valeurs explicites sont conservées ; pas d'affinité ajoutée automatiquement avec plusieurs rangs MPI. |
| `OMP_WAIT_POLICY` | `active` ou `passive` | `passive` via le lanceur | Attente entre régions OpenMP. `active` est un choix à mesurer pour un run CPU ; peut consommer davantage pendant les attentes. |

## 7) Variables utilisées côté scripts Lua (`scripts/`)

Ces variables ne pilotent pas le runtime C++ directement; elles servent de paramètres d'exécution pour les scripts Lua (training, benchmark, templates, tooling).

### Variables fréquentes (templates/training)

- `MIMIR_ARCH`
- `MIMIR_DATASET`
- `MIMIR_DTYPE`
- `MIMIR_EPOCHS`
- `MIMIR_LR`
- `MIMIR_SEED`
- `MIMIR_INIT`
- `MIMIR_SAVE`
- `MIMIR_RUN`

### Variables benchmark

- `MIMIR_BENCH_MODE`
- `MIMIR_BENCH_ITERS`
- `MIMIR_BENCH_SEQ`
- `MIMIR_BENCH_VOCAB`
- `MIMIR_BENCH_RAM_GB`
- `MIMIR_BENCH_COMPRESS`
- `MIMIR_NMS_BOXES`
- `MIMIR_NMS_CLASSES`
- `MIMIR_NMS_WARMUP`
- `MIMIR_NMS_ITERS`
- `MIMIR_NMS_IOU`
- `MIMIR_NMS_SCORE`
- `MIMIR_NMS_MAX_DETECTIONS`
- `MIMIR_NMS_CLASS_AGNOSTIC`

Les variables `MIMIR_NMS_*` pilotent
`scripts/lua/benchmarks/benchmark_nms.lua`. Ce benchmark fabrique ses boîtes en
mémoire et ne lit aucun dataset.

### Variables tokenizer / SafeTensors externe

- `MIMIR_BASE_TOKENIZER`
- `MIMIR_BASE_TOKENIZER_MAX_VOCAB`
- `MIMIR_REQUIRE_BASE_TOKENIZER`
- `MIMIR_EXTERNAL_SAFETENSORS_INCLUDE`
- `MIMIR_EXTERNAL_SAFETENSORS`
- `MIMIR_MAX_TENSORS`

### Variables système lues par scripts

- `OMP_NUM_THREADS`
- `NO_COLOR`
- `BROWSER`

## 8) Non-env (souvent confondu)

- `MIMIR_STRICT_MODE` n'est pas une variable d'environnement: c'est un macro de compilation (préprocesseur) utilisé par `RuntimeAllocator`.

## 9) Références code

- `src/runtimes/AbstractRuntime.cpp`
- `src/runtimes/cpu/SimdDispatch.cpp`
- `src/runtimes/cpu/CpuHardware.cpp`, `CpuMemory.hpp`, `CpuLowPrecision.cpp`, `CpuInt4.cpp`
- `src/runtimes/cpu/CpuInfo.cpp`, `src/Sha256.cpp`
- `src/Planning/CpuTopology.hpp`, `src/runtimes/portable/PortableDevice.cpp`
- `src/runtimes/tpu/TpuRuntime.cpp`
- `src/runtimes/fpga/FpgaSession.cpp`, `src/runtimes/fpga/FpgaIo.cpp`
- `src/Model.cpp`
- `src/Planning/ExecutionCalibration.cpp`
- `src/Planning/FusionCalibration.cpp`
- `src/Planning/ExecutionPolicy.cpp`
- `run_mimir.sh`
- `src/runtimes/vulkan/VulkanCompute.hpp`
- `src/scriptings/ScriptingBridgeCommon.hpp`
- `src/scriptings/ScriptingBridgeCommon.cpp`
- `src/scriptings/JavaScript/jsScripting/JSScripting.cpp`
- `src/scriptings/CSharp/csharpScripting/CSharpScripting.cpp`
- `src/scriptings/Rust/rustScripting/RustScripting.cpp`

## Étapes suivantes

- [Page précédente : API : `Mimir.IO`](21-IO.md)
- [Index de la documentation](../00-INDEX.md)
- [Revenir à la documentation](../00-INDEX.md)
