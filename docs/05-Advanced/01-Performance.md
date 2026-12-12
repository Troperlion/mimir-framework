# Performance : calcul, copies et mémoire

Cette page décrit les chemins implémentés dans le core. `Model.cpp` orchestre
le graphe, les versions de tenseurs et les gradients ; les calculs des couches
restent dans les runtimes et leur dispatcher. Les signatures C++/Lua et les
formats des modèles existants sont conservés.

## Couverture des fusions natives

Le planificateur peut regrouper les couches compatibles de toutes les familles.
Un groupe logique ne garantit pas un kernel unique : seules les capacités
annoncées par le runtime et effectivement exécutées alimentent le compteur
`kernel_fusion_count`. Les branches, réductions et opérations stochastiques
conservent leurs dépendances et leur état.

`src/runtimes/FusionOperations.hpp` centralise les 24 opérations compatibles
avec les chaînes élémentaires : les onze activations/Identity classiques,
Flatten/Reshape/View sans réorganisation, et les dix opérations unaires Primer.
Ce catalogue est partagé par la sélection du planificateur, CPU, CUDA/HIP,
Vulkan/OpenCL et le compilateur TPU. Le forward et le backward de ces chaînes
restent natifs ; les sorties intermédiaires nécessaires aux gradients sont
conservées. LogAbs et le backward de SqrtAbs rejettent leurs singularités à zéro.
Une étape non finie ne doit pas être cachée par une activation saturante.

Linear suivi d'une chaîne élémentaire dispose d'un épilogue forward CPU,
CUDA/HIP et Vulkan/OpenCL, avec poids et biais dans le programme GPU. Le backward
de Linear garde son chemin habituel pour les gradients des paramètres ; seul
le suffixe élémentaire peut fusionner au backward. Les programmes GPU restent
bornés en mémoire et en travail ; une forme trop grande utilise le chemin
ordinaire. La calibration vérifie la parité exacte et le gain mesuré avant de
sélectionner un candidat : la présence d'un kernel ne force pas son utilisation.

Le runtime TPU transmet une chaîne complète au worker persistant, compilée
par XLA, au lieu d'échanger une requête par activation. Les tests JAX sur CPU
vérifient les formules et le protocole de programme, pas du matériel TPU ni le
nombre de kernels décidé par XLA. Viz les compte séparément dans
`compiled_program_fusion_count` (programmes XLA).

Les épilogues producteurs couvrent désormais Conv1d, Conv2d,
DepthwiseConv2d et ConvTranspose2d ; LayerNorm, RMSNorm, GroupNorm,
InstanceNorm2d et BatchNorm1d/2d ; SelfAttention, MultiHeadAttention et
CrossAttention à deux entrées. `producerFusionForward` conserve les deux
entrées de CrossAttention, dans le routeur, la calibration et les snapshots du
backward. Les variantes hybrides/rotatives de MultiHeadAttention gardent leur
chemin spécialisé.

Sur CPU, les activations sont appliquées lors de l'écriture finale du producteur.
Pour la convolution transposée à accumulation, l'épilogue termine la sortie une
fois les contributions additionnées. Pour l'attention, il termine la projection
de sortie ; les projections Q/K/V et le softmax restent les calculs natifs
habituels. Le scope d'épilogue appartient au thread appelant et son pointeur est
capturé avant les équipes de workers ; il ne modifie aucun autre entraînement.

Sur CUDA/HIP et Vulkan/OpenCL, le programme conserve sur le périphérique les
statistiques de normalisation et les buffers Q/K/V, probabilités et contexte.
La convolution, la transformation affine ou la projection finale et les
activations du suffixe partagent le kernel de sortie. L'attention complète
utilise plusieurs kernels avec leurs dépendances ; elle n'est pas déclarée
comme une attention entière en un kernel. Vulkan/OpenCL soumettent les étapes
en un batch et téléchargent les sorties demandées après l'épilogue. Les IDs
portables existants sont conservés ; les préparations occupent les IDs 85–88.

Le backward des producteurs reste natif et conserve ses gradients de paramètres ;
le suffixe élémentaire peut fusionner au backward. La calibration garde la
sélection mesurée avec parité exacte, sans forcer une régression GPU. Si la
calibration est désactivée, seul le chemin Linear CPU exact préexistant est
sélectionné directement ; les nouveaux producteurs ne sont pas forcés sans
mesure. Les épilogues CPU traitent des blocs SIMD au lieu d'appeler une fonction
pour chaque scalaire. Le buffer brut du producteur est conservé sans recopie
lorsque le backward ou les noms de tenseurs exigent les intermédiaires. Les
tailles, allocations et boucles de préparation GPU sont bornées ; un refus
conserve le dispatch ordinaire.

Quand un candidat est rejeté, `Model` retrouve directement son exécution
ordinaire, sans matérialiser un programme routé supplémentaire et ses sorties.
Ce choix local est restauré après chaque tentative ; les signatures et le
comportement des appels directs existants au routeur restent conservés.

Le backward CPU de CrossAttention ne remet plus à zéro Q, KV, les probabilités,
le contexte, dAtt, dP, dS et dKV avant leur écrasement intégral. Les initialisations
de dQ/dK/dV sont conservées dans le chemin scalaire à accumulation. Le test
`RuntimeTest.ProducerFusion` vérifie les gradients avec un scratch prérempli de
NaN, séparément en scalaire et SIMD.

`RuntimeBench.ExecutionAudit` est un benchmark optionnel : il compare les
médianes de forward et de forward+backward, après chauffe, et vérifie les sorties
et gradients bit à bit. Ses mesures CPU sont locales aux formes et réglages
utilisés ; elles ne constituent pas une accélération garantie pour tous les
modèles ni un benchmark d'optimiseur.

## Poids résidents et copies de travail

Les chemins Linear F32 natifs CUDA/HIP, OpenCL et Vulkan gardent plusieurs jeux
de poids et de biais en mémoire GPU. Chaque réutilisation compare tous les octets
avec un miroir privé : un changement en place, une adresse recyclée ou une
variation de forme ne peut pas produire un poids périmé. Les activations et les
sorties gardent leurs transferts habituels ; les paramètres internes des kernels
Conv/Attention ne sont pas couverts par ce cache. Les poids gelés peuvent en
bénéficier pendant l'entraînement ; des poids mis à jour sont immédiatement
renvoyés au GPU et suspendent temporairement leur admission au cache.

La borne est de 64 Mio de paramètres GPU et autant de miroir hôte par moteur,
réduite selon la limite et la mémoire restante. MemoryGuard réserve les deux
parties avant leur allocation. Une éviction ne libère ni la ressource ni sa
réservation tant qu'un appel la possède encore. Les compteurs de transfert
mesurent les uploads effectués et les octets réellement évités.

Le routeur calibré réutilise deux stages de Layer par thread, avec un stage
local distinct pour les appels imbriqués supplémentaires. Les gradients restent
copiés pour préserver l'annulation d'un backend échoué ; leurs allocations sont
recyclées par échange au commit. Les poids legacy redondants ne sont pas copiés
pour le CpuRuntime natif exact lorsque le bloc unifié est autoritaire. Une garde
de test vérifie la couverture de tous les champs Layer. Les stages inactifs
sont bornés à 1/64 de la limite et comptabilisés par MemoryGuard.

Les anciennes branches indexées par `branch_sources` ne copient plus toutes
les sorties physiques. Le cache ne conserve que les sources et merges utiles,
libère une source après son dernier lecteur et déplace une sortie mergée sans
futur lecteur vers TensorStore. Les tenseurs nommés publics et snapshots du
backward gardent leur sémantique. Le graphe publie `legacy_branch_snapshots` :
`copied_bytes` compte captures et copies publiques indispensables ;
`peak_live_bytes` mesure les capacités retenues par ce cache uniquement, hors
buffer temporaire du merge. Ces compteurs valent zéro en inférence.

Validation ciblée : `RuntimeTest.MemoryTraffic` compare l'ancien algorithme
complet avec les sorties et gradients bit à bit ;
`RuntimeTest.BackwardStaging` couvre échec, exception, réentrance et baisse de
budget. `RuntimeTest.ExactParameterCache` vérifie le cache avec des ressources
de test ; les variantes `RuntimeTest.{VULKAN,OPENCL,CUDA,ROCM}ParameterCache`
vérifient le vrai forward Linear, les mutations, les formes et la parité avec
l'upload ordinaire lorsque le backend est disponible. Un test ignoré avec le
code `77` ne valide pas ce backend. `RuntimeBench.MemoryTraffic` mesure
uniquement ce cache legacy ; `mimir_bench_whole_model` mesure séparément l'API
complète `trainStep`.

Les [règles d'allocation et de durée de vie](../04-Architecture-Internals/18-RuntimeAllocator-And-Scratchpads.md#10-stages-backward-paramètres-gpu-et-snapshots-de-branches)
précisent les budgets, les baux de ressources GPU évincées et la différence
entre réserve inactive des stages et allocations actives.

### Plan prévu et exécution observée

Le JSON du plan expose `buffer_reuse_count` et `buffer_reuse_bytes`, en plus
des tailles logiques, du pic physique prévu, de `buffer_reuse_saved`, des
transferts et du scratch. Le graphe publié après exécution remonte les
réutilisations réellement réalisées par le modèle, y compris les snapshots
d'entrée conservés pour le backward. Une option de planner activée ne suffit
donc pas à démontrer une économie effective.

De même, `kernel_fusion_count` désigne les groupes exécutés par une voie
native de fusion, tandis que `compiled_program_fusion_count` désigne les
programmes transmis au compilateur TPU. Le nombre de groupes logiques du
planner et le nombre de kernels physiques lancés par un pilote ou XLA restent
des mesures différentes. Le test
[PlannerTest.ExecutionUsage](../../Tests/test_planner_execution_usage.cpp)
vérifie ces compteurs sur Linear/activation et sur le chemin d'entraînement
Lumen compact, ainsi que l'identité des sorties et gradients avec les options
désactivées.

Les tests [ProducerFusion](../../Tests/test_producer_fusion.cpp) couvrent les
épilogues des familles convolution, normalisation et attention, les deux
entrées de CrossAttention et les intermédiaires nécessaires au backward.
`RuntimeTest.ProducerProgramReference` vérifie le programme de référence ; les
tests `RuntimeTest.TpuFusionReference` et `TpuProducerFusionReference` utilisent
JAX sur CPU. Les variantes GPU nécessitent chacune un device réellement
utilisable. Leur présence dans CTest et la compilation de leurs sources ne
prouvent pas une exécution CUDA, HIP, Vulkan, OpenCL ou TPU réussie.

## Chemins CPU optimisés

| Opération | Implémentation | Effet et limite |
| --- | --- | --- |
| Linear backward | `src/runtimes/cpu/RuntimeLayerDispatch.hpp` | Réductions par blocs de features contiguës, SIMD et OpenMP selon la charge ; gradients de paramètres accumulés dans le bloc packed. |
| MatMul/BatchMatMul backward | `src/runtimes/cpu/MatMulKernels.hpp` | Réduction SIMD pour dA et colonnes contiguës pour dB ; pas de tampon de transposition. |
| BatchMatMul forward | Même header | Blocs de 24 puis 8 colonnes et reste scalaire ; une région parallèle pour les lignes des lots. |
| Conv2d backward | `src/runtimes/cpu/ConvolutionKernels.hpp` | Réutilisation du tampon im2col pour dCol et accumulation directe de dW ; un scratchpad découpé en trois vues avec deux espacements de 64 octets pour limiter les conflits de cache. |
| Convolution 1×1 | Même header | Chemin CHW direct pour stride 1, padding 0 et certaines formes ; les formes larges gardent le packing. |
| Concat/Stack forward | `src/runtimes/cpu/FlatJoinKernels.hpp` | Entrées empruntées en lecture seule ; une allocation de sortie, sans copies propriétaires de toutes les entrées. |
| SelfAttention/MultiHeadAttention/CrossAttention forward | `src/runtimes/cpu/LayerOps.hpp` | Lecture des projections combinées sans copies Q/K/V complètes ; scores et contexte temporaire par blocs de 128 requêtes. |
| SelfAttention/CrossAttention backward | `src/runtimes/cpu/AttentionBackward.cpp` | Panneaux réutilisés de 64 requêtes, gradients FP32 poursuivis dans le même ordre entre blocs ; stockage temporaire borné par worker. |
| GatedDeltaNet/GatedQueryAttention | `src/runtimes/cpu/HybridAttentionKernels.hpp` | Canaux V vectorisés, têtes ou groupes KV indépendants répartis entre workers ; attention par tuiles de huit requêtes et scratch borné par tête. |

Le bloc d’attention contient toutes les clés de chaque ligne : le softmax et
le masque causal conservent leur sens. Le tampon de scores occupe
`min(128, queries) × keys` flottants, contre `queries × keys` auparavant.
La complexité du calcul reste quadratique. Les projections, le contexte final
et le backward nécessitent encore leurs propres buffers.

Les kernels comportent des seuils OpenMP : augmenter le nombre de threads
n’accélère pas automatiquement les petites matrices. `RuntimeSimd` sélectionne
scalaire, SSE2, AVX/256, AVX2 ou AVX512F selon le build et le support CPU/OS.
Les primitives MatMul de ce dispatcher vectorisent des sorties indépendantes
en conservant l'ordre de réduction et les restes scalaires ; elles désactivent
la contraction FMA implicite. Le mode explicite `fused=true` utilise FMA
également dans les restes et le chemin scalaire. Ces garanties ne doivent pas
être étendues à toute autre réduction du framework sans test numérique.

Sur les voies AVX/AVX2 admissibles, quatre lignes de sortie partagent les mêmes
vecteurs de poids chargés, sans réduction horizontale ni réassociation de
l'accumulateur. Les petites sorties FMA, notamment les têtes à dix classes,
utilisent des lectures/écritures masquées au lieu d'un appel scalaire à
`std::fma` par terme. Le packing des produits transposés garde un scratch de
24 Kio par worker et poursuit l'accumulateur FP32 entre panneaux. AVX512
conserve sa voie plus large existante. Le test
[RuntimeTest.CpuGemmOrdered](../../Tests/test_cpu_gemm_ordered.cpp) compare les
bits à la voie scalaire pour les ISA disponibles, avec/sans FMA, accumulation,
reprise de réduction, dimensions courtes et restes.

L'attention hybride répartit désormais les couples tête/tuile de huit requêtes,
ce qui permet de répartir le travail même avec peu de têtes. L'ordre des tuiles
alterne début et fin de séquence pour équilibrer le masque causal ; les
réductions de chaque ligne restent inchangées. Le tableau de scores est un
scratch réutilisable borné par la tuile. En entraînement, les probabilités
requises par le backward restent conservées : ce changement ne supprime pas
tout stockage quadratique.

### Détection, topologie et choix mesurés

Le binaire portable vérifie les capacités CPUID, l'état SIMD autorisé par l'OS
et les kernels compilés avant tout dispatch spécialisé. Une requête explicite
indisponible est refusée. Il n'est pas nécessaire de changer la commande Lua
d'entraînement pour bénéficier des chemins admissibles en mode `auto`.
L'option CMake existante `ENABLE_SIMD` contrôle les variantes SIMD ; aucun
nouveau commutateur de build n'est nécessaire pour ces chemins CPU.

Le lanceur découvre les CPU autorisés au processus, les cœurs physiques, les
frères SMT et les groupes de cache. Les places OpenMP listent d'abord un thread
par cœur, puis les frères SMT. Par défaut, `OMP_PROC_BIND=false` laisse tous les
CPU autorisés accessibles aux threads de calcul et aux threads enfants
(chargement des données, entraînement, Viz). Un binding explicite comme
`OMP_PROC_BIND=close` reste possible. Le lanceur conserve
les réglages explicites `OMP_NUM_THREADS`, `OMP_PLACES`, `OMP_PROC_BIND` et
`GOMP_CPU_AFFINITY`. `MIMIR_CPU_AFFINITY=none` laisse le placement au runtime.
L'attente OpenMP est passive par défaut pour limiter la consommation entre
travaux CPU, dataset et GPU ; `OMP_WAIT_POLICY=active` reste un choix à mesurer.

Avec `MIMIR_RUNTIME_AUTOTUNE=1`, le routeur peut comparer, par signature
d'opération et par direction, les nombres de workers issus de cette topologie
et plusieurs ISA disponibles. AVX512 n'est donc pas supposé plus rapide
qu'AVX2 ; une variante SSE2 peut aussi convenir aux petites opérations.
Les essais s'effectuent sur des états jetables et doivent passer les contrôles
de parité avant publication. Le choix ISA est limité à l'opération et propagé
à ses workers. `MIMIR_CPU_ISA=scalar|sse2|avx|avx2|avx512` fixe explicitement
l'ISA et empêche cette comparaison entre ISA. Désactiver l'autotune conserve
le dispatch matériel, mais supprime ces mesures de placement.

Les kernels hybrides conservent le mode arithmétique strict `fused=false` et
l'ordre de réduction de chaque sortie. Les gradients partagés sont répartis
par groupe KV ou canal pour éviter les réductions concurrentes. Les tests
comparent bit à bit scalaire/AVX2 et un, deux ou six workers, y compris des
tailles avec reste, des zéros signés et des sous-normaux. Des différences finies
indépendantes couvrent tous les gradients et le préfixe causal.

### Dtypes réduits et calcul entier

`CpuLowPrecision` fournit des produits INT8 signés à accumulation INT64 exacte,
ainsi que BF16/F16 à accumulation FP32. Selon le dtype, le CPU, l'OS et le
compilateur, il utilise AVX2, VNNI, AVX512-BF16 ou AMX. AMX nécessite en plus
les états de tuiles autorisés par Linux et une permission demandée par le
processus. Les variantes AMX INT8/BF16 et FP16 sont compilées seulement si le
compilateur prend en charge leurs intrinsèques ; elles n'ont pas été exécutées
sur le Ryzen 5 5500U de cette campagne.

Le chemin `Linear` en autocast F16/BF16 peut employer ces kernels ; les tenseurs
typés I8 utilisent l'accumulation entière exacte, biais et conversion de sortie
conservant le contrat du tenseur. Les tenseurs flottants typés hors autocast
gardent leur contrat d'accumulation antérieur. F16C accélère la conversion
FP16/FP32 ; sa présence n'implique pas des instructions natives de produit
matriciel FP16. Les réductions de précision mixte suivent les regroupements
SIMD/AMX et peuvent changer l'arrondi FP32 ; la garantie bit à bit des kernels
hybrides stricts ne leur est pas appliquée.

Le mode automatique tient compte de la forme : sur AVX2, les grandes
projections à une seule ligne (`m=1`, `n>=1024`, `k>=64`) emploient l'expansion
F16/BF16 directe. Les formes par lots gardent le produit FP32 packed après
arrondi, mesuré plus rapide sur Zen 2. Un diagnostic low-precision « scalar »
pour cette forme signifie donc que ce kernel réduit est écarté ; le calcul
FP32 du runtime conserve son dispatch SIMD. `MIMIR_CPU_LOW_PRECISION` permet
une comparaison explicite, sans transformer le dtype du modèle.

L'API C++ séparée `RuntimeCpuInt4::matmul` accepte des poids déjà empaquetés
sur quatre bits, deux valeurs par octet, nibble bas d'abord, avec valeur
`q-8` et une échelle positive finie par ligne de sortie. Elle possède un chemin
AVX2/FMA et un repli scalaire, avec activations et accumulation FP32.
Elle ne quantifie pas automatiquement les checkpoints et n'est pas une route
INT4 automatique des modèles ou des scripts d'entraînement.

### Hash et mémoire CPU

Les contrôles SHA-256 des datasets et checkpoints utilisent SHA-NI lorsque
CPUID et le build l'autorisent. Les empreintes restent identiques au chemin
scalaire. Ce chemin XMM est indépendant du choix AVX2/AVX512 ;
`MIMIR_CPU_SHA=scalar` permet une comparaison sans SHA-NI.

`CpuMemory` applique, en modes `auto` et `advise`, un conseil Linux
`MADV_HUGEPAGE` aux seules plages intérieures complètes de 2 Mio des grandes
allocations admissibles, à partir de 4 Mio. Il ne modifie ni les paramètres
système, ni la taille allouée, ni le deleter. Un conseil accepté ne garantit
pas que le noyau fournisse effectivement des pages énormes.
`MIMIR_CPU_HUGEPAGES=off` désactive ce conseil.

La mise à zéro automatique garde `memset` de libc : le test local sur buffers
réutilisés n'a pas justifié son remplacement par CLZERO. Le mode explicite
`MIMIR_CPU_ZERO=clzero` vérifie la capacité AMD et les lignes de cache de
64 octets, ne touche que les octets possédés et conserve les bords scalaires.
Les compteurs d'allocation et `MemoryGuard` restent actifs.

Pour inspecter le matériel exposé et les choix admissibles :

```bash
bin/mimir_cpu_info --json
bin/mimir_cpu_info --json --devices
```

Le second appel interroge aussi les devices Vulkan/OpenCL. Ces diagnostics
distinguent les capacités détectées des kernels disponibles ; ils ne prouvent
pas qu'une couche les a exécutés. Les adaptateurs NPU/XDNA, Intel XMX,
ACE et Intel DSA ne sont pas implémentés. Un nœud `/dev/accel`, une
extension de matrices coopératives ou un flag CPUID ne suffit pas à activer
un backend absent.

## Orchestration et allocations

- Le backward déplace les gradients consommés au lieu de les recopier lorsque
  leur version ne doit plus être conservée. Les branches continuent de sommer
  leurs contributions.
- Pour les couches dont le backward ne lit que les tailles, `Model.cpp` peut
  emprunter un gradient immuable de même taille. Si aucun ne convient, il crée
  un tampon zéro par taille distincte. Il n’emprunte pas une version écrasée
  dans TensorStore.
- Le routeur réutilise les conteneurs de routes forward, mais réévalue type,
  capacité et initialisation. Le backward garde son instantané de routes sur
  la pile pour les six backends usuels.
- `src/runtimes/FiniteCheck.hpp` et `cpu/FiniteCheckDispatch.cpp` classent les
  NaN/Inf via un dispatch SIMD portable avec reste scalaire. Les contrôles
  de finitude et le repli après échec restent actifs.
- Les conversions F32 de `TypedTensor` évitent un remplissage zéro suivi d’une
  copie lorsque les données peuvent être construites directement.

Les scratchpads sont décrits dans
[RuntimeAllocator et scratchpads](../04-Architecture-Internals/18-RuntimeAllocator-And-Scratchpads.md).
Leurs compteurs ne représentent pas le RSS total du processus ni la VRAM.

## Lecture et conversion du dataset

`DatasetPrefetcher` recouvre les lectures, le décodage et la préparation des
prochains échantillons avec le calcul du batch courant. Les buffers de
normalisation sont réutilisés ; leur restitution ne décharge pas les pixels
sur le thread d'entraînement. Les boucles natives et les scripts qui annoncent
leur permutation conservent l'ordre exact des données.

Le lanceur fixe `MIMIR_DATASET_PREFETCH=10` par défaut ; sans variable, le
lecteur natif choisit 8. `MIMIR_DATASET_PREFETCH_BYTES` vaut 64 Mio. Le premier
accès peut attendre et augmenter la file ne rend pas un décodeur plus rapide.
Consulter `Dataset.prefetch_stats()` pour distinguer des données déjà prêtes
(`hits`) des attentes (`waits`, `wait_ms`). Les compteurs de cette file sont
distincts des allocations des tenseurs et du RSS du processus.

Le [guide Dataset](../02-User-Guide/03-Data.md#préparer-les-prochains-échantillons)
montre les réglages et les permutations. Le
[rapport du lecteur](../04-Architecture-Internals/Runtime-Dataset-Prefetch-20261112.md)
compare le temps complet des batches avec huit éléments d'avance, les valeurs
bit à bit et la consommation mémoire sur trois profils synthétiques CPU.

## Entraînement VAE sur CPU sans calibration

Avec `MIMIR_RUNTIME_AUTOTUNE=0`, les étapes natives VAEConv et VAEText
activent un repli CPU propre aux VAE. Les grosses multiplications utilisent
les workers autorisés par `OMP_NUM_THREADS`, les lignes indépendantes et le
grain de travail, sans l'ancien plafond de quatre ; les petites restent
séquentielles pour éviter le coût de création des équipes OpenMP. Une région
OpenMP déjà active conserve un seul worker interne. Chaque worker
conserve l'ordre de réduction de ses produits scalaires. Les convolutions VAE
répartissent leurs tuiles spatiales indépendantes avec un scratch borné par
worker ; les convolutions 1×1 éligibles utilisent directement les plans CHW.
Le nombre de workers est également borné par la mémoire temporaire disponible.

Ce repli est limité à l'étape d'entraînement VAE et restauré à sa sortie.
Les modèles causaux conservent leur politique CPU ; une calibration explicitement
activée garde ses choix mesurés. Le champ de configuration du modèle
`vae_cpu_parallel_matmul=false` permet de comparer au chemin de référence.
Aucun changement de commande d'entraînement n'est nécessaire.

`scripts/python/tests/test_vae_cpu_parallel.py` exécute les scripts officiels avec
`OMP_NUM_THREADS=10`, compare exactement les poids et états d'optimiseur, puis
rapporte les médianes de trois répétitions en alternant l'ordre des variantes.
`MIMIR_VAE_BENCH_LARGE=1` sélectionne le cas plus large ;
`MIMIR_VAE_BENCH_CHANNELS=64` augmente la largeur convolutionnelle.
`MIMIR_VAE_BASELINE=/chemin/vers/mimir` permet de comparer un ancien binaire via
le même lanceur. Préparation et entraînement sont mesurés séparément ; ces
mesures CPU ne valident pas le débit des backends GPU.

## Délai avant la première étape

Quand `MIMIR_RUNTIME_AUTOTUNE=1`, les appels d'entraînement de `Model` ne
rejouent plus toutes les variantes avant la première mise à jour. Le premier
forward, backward et optimizer utilise les routes admissibles existantes sans
nouvelles sondes. À partir des passages suivants, chaque passage peut mesurer
une nouvelle signature ; les décisions déjà en cache restent disponibles.
Une sonde différée conserve la priorité des backends natifs configurés (GPU puis
CPU), avec repli si l'exécution échoue ; elle ne force pas une route CPU non
mesurée. Cela vaut aussi pour les nouvelles longueurs de contexte du dataset.
Les modèles imbriqués partagent le budget du passage parent. Les sondes gardent
leurs états jetables, leurs contrôles de parité et leurs médianes avant de
publier une nouvelle route.

`MIMIR_RUNTIME_AUTOTUNE_PER_PASS` règle ce budget :

- entier positif : nombre maximal de nouvelles signatures par passage (défaut 1) ;
- `0` : aucune nouvelle sonde dans les passages du modèle, caches conservés ;
- `-1` ou `full` : calibration complète dès le premier passage.

Le budget borne le nombre de calibrations, pas leur durée : une très grosse
opération peut encore coûter cher à mesurer. L'API de routage directe reste en
calibration complète ; `configs/benchmarks-config.json` demande explicitement
`-1` pour conserver les mesures de chauffe complètes.

Pour VAEText, les fenêtres des fichiers de validation sont chargées et tokenisées
au premier déclenchement de validation, puis conservées en cache. Les contrôles
SHA-256 des fichiers indexés restent effectués lors de leur lecture. Cela évite
de préparer de grands shards de validation avant la première étape d'entraînement.
Le coût du corpus d'entraînement, de l'apprentissage initial du tokenizer et de
la première validation reste à compter séparément.

Le chemin texte de VAEConv réutilise un tokenizer de base chargé en mode gelé,
sans reparcourir les captions pour réapprendre BPE. Si la base n'a pas pu être
chargée, le tokenizer de secours reste mutable. `--tokenizer-frozen false` conserve la
préparation complète pour un tokenizer mutable. Une étude des fréquences de
labels demandée par `--semantic-label-study true` conserve son scan explicite,
sans changer le vocabulaire ni les règles BPE d'un tokenizer gelé.

Mesures locales du 18 novembre 2026 via `run_mimir.sh`, build Release CPU,
10 threads OpenMP, première étape forward + backward + AdamW :

| Modèle compact | Calibration exhaustive (`full`) | Budget par défaut |
| --- | ---: | ---: |
| MLP 256 → 512, trois couches cachées → 256 | 86,21 ms | 7,66 ms |
| Causal, fenêtre 64, dimension 64, deux blocs | 80,97 ms | 7,96 ms |
| VAEConv RGB 32×32, base 8 | 119,47 ms | 4,84 ms |

La calibration continue pendant les étapes suivantes ; ces chiffres mesurent
le premier pas, pas un gain de débit permanent. Avec VAEText (fenêtre 77,
dimension 16, vocabulaire 31 005, un thread), un holdout synthétique de 11,6 Mo
préparé avant le premier pas donnait 2,66 s depuis le lancement ; sa préparation
à la demande donne 0,35 s avec la même perte de première étape (`11,385490`).
La première validation conserve le coût de préparation de ces fenêtres. Ces
mesures contrôlées ne couvrent pas les temps GPU ni un corpus réel complet.

## Fenêtres texte et inférence compacte

Le parcours VAEText `all` réutilise un cache natif de tokens sur disque et
consomme toutes les fenêtres de chaque shard. Le premier passage vérifie
l'intégrité du fichier puis construit le cache par blocs ; les passages
suivants lisent les tokens déjà préparés. Les fenêtres de validation utilisent
le même mécanisme pour leur préfixe. Le mode historique `sample` reste
compatible avec les anciens checkpoints.

L'encodage est partagé entre cache, validation et inférence. Le script choisit
BPE pour un nouveau run avec tokenizer BPE ; le mode est enregistré dans le
checkpoint. Les anciens runs sans champ `text_tokenization` restent en `words`.
Le cache sépare ces encodages et réutilise les règles BPE et un mémo borné par
flux. Sur une phrase française testée avec le tokenizer local de 31 005 IDs,
la recherche par mots produisait 24 inconnus sur 29 tokens utiles (82,8 %),
contre 0 sur 35 en BPE. Une baisse de CE sur des entrées majoritairement
inconnues ne démontre donc pas une meilleure reconstruction du texte.

Le correctif est couvert par `IntegrationTest.VAETextBPE` (IDs identiques au
binding BPE, cache froid/chaud, validation, parcours sample, reprise exacte et
compatibilité des anciens checkpoints), ainsi que par les tests natifs de
streaming, de prompts et d'import Lumen. Un essai CPU de deux étapes avec un
modèle réduit sur l'index réel `pretraining`, shard `fr-00236.txt`, a donné
`input_unk_ratio=0` aux deux étapes, sans modifier le tokenizer de base.
Cet essai vérifie le chemin d'entrée ; il ne mesure pas la qualité du modèle
après entraînement ni les performances de la configuration complète.

Le curseur d'entraînement et les blocs de tokens validés sont persistés
séparément : le checkpoint de modèle indique le prochain token à entraîner,
et le cache indique la progression de préparation réutilisable. Un arrêt
pendant la préparation ne publie pas de tokens non validés comme une mise à
jour d'optimiseur. Un cache de tokenizer incompatible n'est jamais réutilisé.

En inférence VAEText, une vue empruntée évite de copier le pack complet avant
le bridge Lua. L'option `top_k` effectue la sélection dans le code natif et
réduit le transfert et le JSON de `seq_len * vocab_size` à `seq_len * k`
valeurs, sans modifier le forward ni les valeurs des logits retenus.
Mesures CPU historiques du 18 novembre 2026, vocabulaire 31 005, encodage
`words` : sur un texte
contrôlé de 5,8 Mo, préparer une première fenêtre en tokenisant tout le fichier
prenait 1,206 s ; le lecteur incrémental donne 0,090 s, contrôle SHA-256 complet
inclus, en ne tokenisant que 256 Kio. La même première fenêtre sur cache chaud
prend 1,35 ms sans lecture ni tokenisation de la source. Les 1 600 002 IDs du
fichier ont été comparés identiques au parcours historique complet.
Ces mesures de lecture précèdent le correctif BPE et ne mesurent pas son coût
d'encodage ; elles ne garantissent pas non plus la couverture du vocabulaire.

Pour un VAEText synthétique de fenêtre 128 et dimension 16, l'inférence et
l'export complet de 31 005 logits par position prennent 1,282 s et produisent
110,4 Mo de JSON. Le même forward avec export natif top-5 prend 0,201 s et
produit 41,7 Ko, avec la même reconstruction argmax. Cela mesure le forward et
le coût de transfert/export dans un processus, pas un gain du kernel du modèle.
Le corpus réel complet de 79 Gio et les performances GPU n'ont pas été mesurés
par cette campagne.

Le [guide VAEText](../02-User-Guide/11-VAEText.md) détaille les options,
les budgets de pas, les limites du cache et la reprise.

## Calibration des attentions

Le routeur mesure les variantes admissibles de SelfAttention/CrossAttention
sur des états jetables et vérifie leurs résultats avant de publier un choix.
Les workers CPU et les backends sont choisis pour la géométrie réelle, y
compris les têtes et le masque causal. Les gradients du modèle ne reçoivent
pas les contributions des sondes.

La première utilisation autorisée par le budget paie la préparation et les
mesures de candidats ; les appels suivants réutilisent la décision. Pour des runs courts, comparer aussi
avec `MIMIR_RUNTIME_AUTOTUNE=0`. Le
[rapport de calibration](../04-Architecture-Internals/Runtime-Attention-Policy-20261112.md)
distingue ce démarrage des gains après chauffe, et décrit les copies de
protection qui restent nécessaires.

## Vulkan/OpenCL et entraînement

Vulkan et OpenCL ont des chemins forward **et backward**, avec optimizers
routés selon les capacités disponibles. Ils ne sont pas limités à l’inférence.
Les kernels de référence privilégient la couverture et la conformité numérique ;
les transferts et les limites de travail peuvent rendre le CPU plus rapide.
Une capacité par type ne garantit pas l’acceptation de toute forme.

`MIMIR_GPU_SHARED_MEMORY=auto` permet au staging Vulkan admissible sur GPU
intégré d'assembler les segments directement dans son arène hôte cohérente
mappée. Il supprime l'arène hôte intermédiaire et ses copies supplémentaires ;
les copies entre tenseurs CPU, arène mappée et sorties conservées restent
nécessaires. Ce chemin n'est pas une résidence device complète entre couches.
`off` conserve le staging historique. OpenCL conserve son propre staging et
n'utilise pas encore cette optimisation par segments mappés.

La sélection automatique de `Model` ignore les devices logiciels Vulkan/OpenCL
tels que llvmpipe, sauf `MIMIR_ALLOW_SOFTWARE_GPU=1` pour les essais explicites.
Les moteurs compute, les opérations portables, les losses et les optimizers
partagent une liste stable des périphériques, GPU physiques d'abord. Un index
explicite choisit le même périphérique dans ces chemins ; un index invalide
est refusé.
Un essai sur un tel device valide l'API et les résultats, sans mesurer un GPU
physique. Sur cette machine, le lanceur garde ROCm désactivé par défaut ; aucune
commande de diagnostic ci-dessus ne demande une exécution ROCm.

`RuntimeRouter` choisit une route native admissible ; dans un modèle qui autorise
le repli, un refus peut conduire au CPU. Le microbenchmark Colab vérifie le
runtime effectivement sélectionné et refuse d’attribuer une exécution CPU à
Vulkan/OpenCL. Les budgets de sécurité des kernels portables restent actifs.
Voir [Runtimes GPU](../04-Architecture-Internals/21-GPU-Runtimes.md).

## Sélection du runtime des optimizers

`RuntimeRouter::dispatchOptimizer` compare les runtimes disponibles et compatibles
pour le type d’optimizer, la taille exacte du bloc et les buffers de moments
présents. Il effectue une chauffe puis cinq mesures sur des copies de l’état,
et classe les candidats par médiane. La mesure inclut le coût de l’update réel :
copies de protection, transferts et synchronisation côté device. Un optimizer
CPU peut donc gagner même si les couches du modèle sont calculées sur GPU.

Le choix est amorti par un cache borné à 512 configurations par thread. Il est
réévalué après 1 024 updates réussis pour cette configuration, lors d’une reconfiguration des
runtimes, d’un changement de device/candidats ou après un échec. Les options
Adafactor et la phase RAdam qui changent le travail sont distinguées. Une route
seule ne déclenche pas une compétition inutile.

La calibration ne modifie ni les poids/moments du modèle ni le compteur de pas.
Un échec device ne valide pas son état temporaire ; le routeur essaie le candidat
suivant selon les médianes mesurées. Les audits d’optimizer comptent les updates
réels, pas les essais. Le log `[optimizer]` donne le backend retenu et les temps
médians des candidats sous `candidates_seconds`. Le choix désigne le plus rapide
mesuré, pas une garantie permanente face à des variations instantanées de charge.

## Diagnostics de gradients à la demande

`LiveModelConfig::gradient_diagnostics` est observé par le monitoring. Sans
observateur, le modèle ne demande pas de parcours supplémentaire pour ces
statistiques. Lorsqu’il est activé, une observation est enregistrée par mise à
jour d’optimizer, indépendamment de la fréquence de rafraîchissement de la Viz.

La fenêtre contient les 256 dernières observations de norme avant clipping ;
les couches gelées sont exclues. Le snapshot expose le nombre d’échantillons,
les valeurs non finies, la médiane, le p95, le maximum non tronqué et le taux de
clipping effectif. Le taux tient aussi compte des étapes où le clipping est
désactivé. Il s’agit de diagnostics de gradients, pas d’un indicateur de qualité
ou de convergence à lui seul. `MetricsTest.GradientDiagnostics` couvre la fenêtre
et `ModelTest.LiveConfiguration` couvre l’activation via le contrôle runtime.

## Mesurer et interpréter

Comparer sur la même machine et le même build : dtype, formes, threads,
affinité, nombre d’essais, chauffe et frontière hôte/device doivent être fixes.
Séparer forward, backward seul, étape d’entraînement et inférence complète.
Conserver les sorties, les tolérances et les erreurs numériques avec les temps.

Pour les mécanismes décrits ci-dessus, commencer par les tests CPU et les
contrôles du planner, puis exécuter uniquement les variantes GPU du matériel
visé. Par exemple, après compilation des cibles correspondantes :

```bash
ctest --test-dir build --output-on-failure \
  -R '^(RuntimeTest\.(CpuGemmOrdered|ProducerFusion|ProducerProgramReference|CpuLowPrecision|CpuInt4|HybridCpuAcceleration)|PlannerTest\.(ExecutionUsage|ExecutionPolicy|FusionCalibration)|FrameworkTest\.ExecutionCalibration)$'
```

Cette sélection vérifie les contrats numériques et de routage ; elle ne
produit pas de classement de performances. Les campagnes datées ci-dessous
restent des mesures historiques sur leurs formes et leur matériel. Pour un
nouveau résultat, conserver aussi le commit, les options effectives, les tests
ignorés et les journaux de mesures ; une référence JAX CPU ne vaut pas mesure
de débit TPU.

Le 25 novembre 2026, les kernels hybrides isolés sur Ryzen 5 5500U, AVX2,
six workers, séquence 256, dimension 256, huit têtes et deux groupes KV
(canaux K/V de 32) ont donné les médianes suivantes :

| Couche | Forward avant → après | API backward avant → après |
| --- | ---: | ---: |
| GatedDeltaNet | 5,494 → 4,391 ms | 19,146 → 16,178 ms |
| GatedQueryAttention | 7,578 → 2,937 ms | 17,917 → 14,839 ms |

Neuf paires alternées après deux chauffes ont été exécutées via `run_mimir.sh`,
avec affinité explicite d'un thread par cœur. Sorties et gradients sont
identiques bit à bit à la version de référence. L'API backward inclut la
reconstruction de son état forward ; ces temps n'incluent ni l'optimiseur,
ni le modèle complet, ni Viz et ne prédisent pas le gain d'un entraînement.
Les sources de comparaison et les mesures sont conservées dans
`output/cpu-acceleration-implementation/hybrid/`.

Les mesures CPU locales du 18 octobre 2026, sur Ryzen 5 5500U, GCC 15,
Release et un thread OpenMP, illustrent les gains ciblés :

| Cas isolé | Avant → après | Interprétation |
| --- | --- | --- |
| BatchMatMul backward, M128 K256 N192, batch 2 | 22,27 → 1,91 ms | Comparaison avec l’état déjà optimisé de la passe précédente. |
| BatchMatMul forward, mêmes dimensions | 9,13 → 0,77 ms | Forward CPU isolé, pas une accélération globale du modèle. |
| Concat, huit entrées de 1 048 576 flottants | 42,00 → 21,03 ms ; RSS 125,13 → 93,15 Mio | Allocations pendant l’appel : 10 → 1. |
| SelfAttention, 2 048 tokens, dimension 128, quatre têtes | 323,21 → 263,04 ms ; RSS 32,48 → 14,23 Mio | Forward complet CPU ; scores seuls : 16 → 1 Mio. |

Ces comparaisons utilisent quatre essais alternés avant/après et les médianes
après chauffe. Le RSS est mesuré extérieurement par GNU time. Les étapes MLP
MNIST de contrôle restent pratiquement stables, avec les pertes et sondes de
paramètres comparées identiques ; les gains d’un kernel ne se transfèrent pas
à tous les modèles. Ces chiffres ne mesurent pas CUDA/ROCm ni un GPU Colab.

Pour une procédure réutilisable, voir les
[benchmarks Colab](07-Colab-Benchmarks.md), avec leurs profils, sources embarquées,
validations natives, métriques de mémoire et limites de comparaison.

Les campagnes du 12 novembre 2026 détaillent les
[projections en dimensions 512/1024/2048](../04-Architecture-Internals/Runtime-Dimensions-20261112.md),
le [backward d'attention par blocs](../04-Architecture-Internals/Runtime-Attention-Tiling-20261112.md)
et la [sélection mesurée des variantes](../04-Architecture-Internals/Runtime-Attention-Policy-20261112.md).
Leurs comparaisons conservent les expressions et l'ordre des arrondis
existants ; les limites préexistantes des gradients de biais d'attention
restent décrites dans ces rapports.

## Étapes suivantes

- [Débogage et stabilité numérique](02-Debugging.md)
- [Carte du code source](04-Source-Code-Map.md)
- [Index de la documentation](../00-INDEX.md)

## Audit transversal de latence

[Audit de latence du 20 novembre 2026](../04-Architecture-Internals/Runtime-Latency-Audit-20261120.md) : mesures complètes CPU, comparaison numérique exacte, allocations, calibration du backward et limites par backend.

[Suite de l’audit par runtime](../04-Architecture-Internals/Runtime-Latency-Backends-20261120.md) : forward/backward natifs CPU, OpenCL et Vulkan, contrôles transactionnels SIMD, transport TPU, limites CUDA/HIP et écart RNG restant.

[Objectif VAEConv sous la seconde, 21 novembre 2026](../04-Architecture-Internals/Runtime-VAE-Subsecond-20261121.md) : 713 ms en médiane sur dix étapes CPU natives avec OMP=10 et autocalibration désactivée ; limites Viz et lancement habituel détaillées.

[Poids CPU paginés sur disque](../04-Architecture-Internals/Tensor-Streaming-20261121.md) : sélection automatique sous pression d’allocation, initialisation par fenêtres, pointeurs stables, validation numérique et limites de résidence/VRAM.
