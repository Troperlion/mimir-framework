# Latence forward/backward des runtimes — 20 novembre 2026

Cette passe prolonge l'[audit CPU](Runtime-Latency-Audit-20261120.md).
Les changements retenus portent sur les copies, l'attente et les validations
hôtes. Les formules des kernels, l'ordre des accumulations de gradients et
les séquences aléatoires ne sont pas modifiés.

## Changements retenus

- `RuntimeGradientCommit` utilise le dispatcher SIMD pour les contrôles de
  finitude et une nouvelle prévalidation des additions FP32. Aucun tensor
  intermédiaire n'est alloué pour cette prévalidation. Le contrôle est terminé
  avant toute écriture dans les gradients autoritatifs. Le cas où une addition
  déborde avant qu'un biais séparé ne compense ce débordement reste refusé.
- Les wrappers hôtes CUDA ConvND/séquences causales et HIP ConvND utilisent
  également le dispatcher de finitude. Leurs équivalents OpenCL/Vulkan ont été
  régénérés depuis les sources CUDA. Les shaders et formules mathématiques
  restent inchangés. Le commit commun concerne aussi les gradients retournés
  par les runtimes GPU et TPU.
- Le transport TPU emprunte les paramètres au modèle pendant son échange
  synchrone sous mutex, au lieu de les copier dans un vecteur temporaire à
  chaque forward et backward. Les tailles, l'ordre et les octets envoyés au
  worker restent identiques. Chaque nouvelle requête lit les paramètres actuels,
  y compris après une modification en place ou un changement de taille.
- Une soumission OpenCL groupée se termine par sa dernière lecture bloquante.
  Sur la queue ordonnée existante, cette lecture termine aussi les uploads,
  kernels et lectures précédentes : le `clFinish` supplémentaire est supprimé
  sur le chemin de succès. Tous les chemins d'échec continuent de drainer la queue.

Les prototypes de réutilisation d'arène et de descripteurs Vulkan n'ont pas été
retenus : la baisse d'allocations ne démontrait pas un gain de débit assez stable.
Ils n'ajoutent donc aucune rétention de mémoire à la version finale.

## Gain isolé du commit de gradients

Microbenchmark hôte, en microsecondes, médiane de 30 appels pour chaque taille.
La référence reproduit l'ancien contrôle transactionnel scalaire. Les gradients
et biais finaux sont comparés octet par octet. Il s'agit du coût de ce composant,
pas du temps d'un entraînement entier ni d'une accélération de tous les backends.

| Paramètres | Référence | Candidat | Rapport référence/candidat |
|---:|---:|---:|---:|
| 33 | 0.100 | 0.060 | 1.67× |
| 4099 | 6.803 | 1.092 | 6.23× |
| 262147 | 433.503 | 72.927 | 5.94× |
| 1048579 | 2663.075 | 1348.129 | 1.98× |

## Vérification par backend

| Runtime | Vérification réalisée | Limite |
|---|---|---|
| CPU | 12 cas natifs forward/backward ; sorties et gradients identiques avant/après | Pas une nouvelle campagne exhaustive de modèles complets |
| OpenCL | Même comparaison exacte sur le GPU AMD, transferts et reprises sur erreurs, pertes et neuf optimiseurs | Temps GPU variables ; pas de gain uniforme démontré |
| Vulkan | Même comparaison exacte sur le GPU AMD, transitions simple/batch, tailles et paramètres modifiés, pertes et neuf optimiseurs | Les kernels et synchronisations Vulkan sont conservés |
| CUDA | Validation hôte partagée mise à jour | SDK absent, compilation/exécution CUDA non validées |
| ROCm/HIP | Vérification syntaxique host/device avec `hipcc`, cible `gfx906` | Aucun lancement ROCm ; ni link final ni mesure de débit |
| TPU | Transport simulé : paramètres vides, croissance/réduction, éditions en place et accumulation | Aucun TPU physique ; environnement JAX de référence indisponible |
| FPGA | Détection et validation simulées | Le runtime n'implémente pas encore les appels de couches forward/backward |

Les comparaisons de latence native utilisent **sept processus par variante et
par backend**, en alternant leur ordre. Chaque phase effectue trois appels de
chauffe puis 30 appels mesurés. SiLU, LayerNorm et Conv2d sont testés en croissance
puis en réduction de taille : 256, 4096, 16384, 256 éléments. Chaque exécution
exporte sorties, gradients d'entrée, gradients de paramètres et gradients de
biais. Les empreintes sont identiques entre les deux binaires **pour un même
backend**, ainsi qu'entre répétitions.

Ces benchmarks appellent explicitement le runtime natif, avec vérification de
capacité ; ils ne mesurent pas le planificateur ni le temps complet d'un modèle.
Les temps CPU/GPU ne sont pas extrapolés entre architectures. Sur ce GPU utilisé
par le bureau, les mesures présentent des gains et des écarts dans les deux
sens. Le [rapport JSON complet](Runtime-Latency-Backends-20261120.json) conserve
tous les cas, y compris ceux sans amélioration. Le gain du composant hôte ne
constitue donc pas une promesse de gain global OpenCL/Vulkan.

## Tests et écart de parité restant

**8 tests cœur et 10 tests GPU/transport ciblés passent.** Ils couvrent les NaN,
Inf, débordements à l'intérieur des blocs SIMD, restes non alignés, absence de
modification après refus d'un commit, contrôles VAE/causaux, paramètres TPU
modifiés, alternances de soumissions GPU et reprise après échec.

Le test OpenCL injecte quatre échecs sur les soumissions simples et quatre sur
les soumissions groupées. Les huit chemins sont drainés avant retour ; les
batches réussis n'ajoutent aucun `clFinish`. Les changements de taille et les
transitions entre soumissions simples et groupées sont vérifiés sur les deux GPU.

La grande suite `PortableNativeOps` **n'est pas entièrement verte** : elle
termine 174 sous-cas de parité par backend, puis échoue sur `Reparameterize`.
La référence CPU applique la graine globale 4242 du test, tandis que le wrapper
GPU emploie encore son générateur interne initialisé à 1337. Les sources de ces
générateurs n'ont pas été modifiées pendant cette passe. Aucun alignement des
RNG n'est intégré, car il changerait les valeurs historiques d'entraînement.
Cette limite est distincte des comparaisons avant/après exactes des 12 cas natifs.

## Reproduire

Conserver le binaire du benchmark avant une future modification :

```sh
cmake --build build --target RuntimeBench.BackendDispatch RuntimeBench.GradientCommit -j 4
cp build/Tests/RuntimeBench.BackendDispatch /tmp/mimir-backends-before
```

Après recompilation, sur le GPU AMD de cette machine :

```sh
RUSTICL_ENABLE=radeonsi \
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json \
OMP_NUM_THREADS=10 python3 scripts/python/tests/test_backend_latency.py \
  --baseline /tmp/mimir-backends-before --repeats 7 \
  --backends CPU OPENCL VULKAN CUDA ROCM --output /tmp/mimir-backends.json
./build/Tests/RuntimeBench.GradientCommit
```

Adapter les variables de pilote au matériel ; le script ne force pas de pilote.
Le benchmark marque les runtimes indisponibles séparément et ne lance jamais
ROCm. Les chemins OpenCL/Vulkan nécessitent l'accès au périphérique GPU.

La vérification HIP exécutée est uniquement :

```sh
hipcc -x hip -std=c++17 -nogpulib --offload-arch=gfx906 \
  -DENABLE_ROCM=1 -I src -I src/runtimes/cpu -fsyntax-only \
  src/runtimes/rocm/RocmRuntime.cpp
```

Elle passe avec six avertissements existants `switch-bool`. Elle ne valide
ni l'exécution, ni les performances, ni l'édition de liens d'un build ROCm complet.
