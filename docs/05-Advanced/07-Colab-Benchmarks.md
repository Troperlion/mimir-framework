# Benchmarks Colab : CPU, CUDA, Vulkan, OpenCL et TPU

Le [notebook de comparaison](../../Colab-bench-multi-framework.ipynb) contient
un microbenchmark multi-framework et un benchmark MNIST complet séparé.
Le [notebook de validation](../../Colab-test.ipynb) compile et vérifie les
runtimes, sans produire le même classement. Chaque notebook conserve son
instantané de sources avec un manifeste SHA256 ; vérifier celui du notebook
effectivement chargé avant de reprendre une ancienne session.

## Démarrer une session cohérente

1. Charger la version actuelle du notebook dans Colab et exécuter les cellules
   depuis la configuration, l’extraction des sources et la compilation.
2. Choisir le matériel et les runtimes Mímir dans la configuration. Sur une VM
   GPU, `GPU_CUDA`, `GPU_VULKAN` et `GPU_OPENCL` sélectionnent les runtimes Mímir.
   CUDA est prioritaire : lorsqu'il est actif, Vulkan est désactivé pour éviter
   leur combinaison qui provoque un crash. Les concurrents PyTorch, TensorFlow
   et JAX utilisent CUDA pour cette catégorie de matériel.
3. Exécuter la validation avant les mesures. Un SDK présent ne prouve pas qu’un
   pilote ou un device est utilisable. Un runtime indisponible est consigné ;
   `GPU_REQUIRE_ALL=True` rend son absence bloquante.
4. Conserver le dossier de résultats : manifeste, fixtures, métriques brutes,
   versions, erreurs, CSV, HTML et archive exportée.

`SOURCE_MODE="embedded"` extrait l’instantané dans un dossier dédié. Le mode
`checkout` est une option explicite ; il peut pointer sur une branche distante
plus ancienne que les sources embarquées. Le générateur de maintenance est
`scripts/python/colab/embed_sources.py`. Il synchronise les archives et le helper du
microbenchmark, sans régénérer les kernels du core.

Pour un benchmark CUDA, le notebook impose `GPU_VULKAN=False`,
`MIMIR_GPU_VULKAN=0`, `MIMIR_DISABLE_VULKAN=1` et `-DENABLE_VULKAN=OFF`.
La réparation et les sondes de pilote Vulkan ne sont pas lancées. Les suites
réelle, native et multi-architecture réappliquent cette exclusion après les
réglages de chaque cas ; la matrice ne peut donc pas réactiver Vulkan.

Pour mesurer Vulkan séparément, choisir `GPU_CUDA=False`, `GPU_VULKAN=True`,
puis reprendre la configuration et la compilation. Un ancien cache CMake
activant les deux backends est refusé avant les sondes ou tests GPU ; relancer
uniquement la cellule de mesure avec cet ancien binaire ne suffit pas.

Pour actualiser uniquement le benchmark depuis les sources locales :

```bash
python3 -c "from scripts.python.colab.embed_sources import main; main(notebooks=('Colab-bench-multi-framework.ipynb',))"
```

Cet appel conserve les sorties des cellules et laisse le notebook de validation
inchangé. L'archive doit inclure les nouveaux fichiers CPU, les helpers de
topologie, les benchmarks et leurs tests ; la présence d'un ancien manifeste
ne garantit pas que ces dépendances sont embarquées.

## Benchmark MNIST : matrice optimiseurs et pertes

Le benchmark réel utilise le même MLP FP32 `784 → 128 → ReLU → 10`, avec
paramètres persistants, pour Mímir, PyTorch, TensorFlow/Keras et JAX. Le
[générateur des cellules](../../scripts/python/colab/add_real_benchmark.py), le
[runner natif](../../scripts/cpp/benchmarks/colab_real_model.cpp) et les
[adaptateurs concurrents](../../scripts/python/benchmarks/colab_real_worker.py)
partagent le protocole suivant :

| Facteur | Valeurs |
| --- | --- |
| Optimiseur | `sgd`, `adam`, `adamw`, `lion`, `adafactor`, `radam`, `nadam`, `rmsprop`, `lamb` |
| Perte | `mse`, `mae`, `huber`, `charbonnier`, `gaussian_nll`, `bce`, `ce` |
| `REAL_SWEEP='full'` | Produit complet de 63 paires, pour chaque batch, configuration et essai. |
| `REAL_SWEEP='coverage'` | 15 paires : chaque optimiseur avec MSE, puis Adam avec les six autres pertes. Contrôle de couverture fonctionnelle. |

`REAL_PROFILE='quick'` réduit les données, le nombre d'updates et les essais ;
il ne remplace pas le choix `full`/`coverage`. Le facteur
`CONFIGURATION_PROFILE` multiplie encore cette matrice. La cellule affiche le
nombre de processus avant le lancement ; conserver ces facteurs dans toute
comparaison de durée ou de couverture.

### Équations comparées

Les mêmes poids initiaux, batches et évaluations sont utilisés pour une paire.
MSE, MAE, Huber, Charbonnier, GaussianNLL et BCE sont moyennées sur tous les
éléments du batch et des dix sorties. CE applique le softmax aux logits et
moyenne sur les exemples. BCE ajoute une Sigmoid finale dans chaque modèle ;
elle borne les probabilités à `[1e-7, 1-1e-7]` et son gradient est nul aux
bornes et au-delà. MAE prend une dérivée nulle à l'erreur zéro, y compris dans
les adaptateurs dont l'autodiff choisirait une autre convention.

`REAL_LOSS_PARAMETERS` conserve les paramètres Huber, Charbonnier et l'écart
type fixe de GaussianNLL ; cette dernière ne prédit pas une variance. Le
chemin CE natif appelle la perte/gradient CE, le forward/backward du modèle et
`optimizerStep` explicitement. Les autres pertes utilisent `Model::trainStep`.
Ce cas de classification à dix classes ne constitue pas un benchmark de
VAEText ni une modification du contrat pixel de `Model::trainStep`.

Les [équations communes](../../scripts/python/benchmarks/colab_real_math.py) suivent
les variantes des optimiseurs Mímir. En particulier, Adafactor utilise un
second moment **non factorisé**, le clipping RMS, l'échelle des paramètres et
le pas relatif configurés ; les réductions Adafactor/LAMB regroupent poids et
biais d'une même couche Linear. Les adaptateurs emploient un optimiseur fourni
par leur framework lorsqu'il respecte ce contrat, sinon des équations
explicites sur les tenseurs du framework, sans aller-retour hôte pour chaque
update. Les champs `mode` et `optimizer_implementation` indiquent ce choix : le
tableau ne compare donc pas systématiquement les optimiseurs par défaut des
bibliothèques.

`REAL_OPTIMIZER_PARAMETERS` déclare les paramètres communs ; chaque entrée de
`REAL_OPTIMIZERS` peut les préciser, notamment le taux et la décroissance des
poids. Ce sont des réglages fixes partagés, sans recherche du meilleur taux
pour chaque perte. Changer ces réglages constitue un nouveau protocole à
conserver avec ses résultats.

### Vérification avant mesure et statut de qualité

La [suite](../../scripts/python/benchmarks/colab_real_suite.py) construit une référence
NumPy FP64 indépendante du core natif, à partir des entrées prétraitées FP32.
Elle vérifie prédiction, perte et sondes de paramètres du premier pas, puis
les pertes et sondes de `REAL_VERIFICATION_STEPS` mises à jour successives sur
le même batch. Le défaut et le minimum du notebook sont huit pas, afin de
contrôler les états des optimiseurs et le début de la rectification RAdam.
Les contrôles utilisent `atol=3e-5`, `rtol=4e-4` et refusent les valeurs non
finies. Ils ne comparent pas tous les paramètres d'un entraînement complet.
Poids et états sont réinitialisés avant le travail chronométré.

L'identité du framework/backend, la paire optimiseur/perte, les options du
planner et le nombre exact d'updates sont également vérifiés. Atteindre tôt
`REAL_TARGET_ACCURACY` enregistre un temps observé mais n'arrête pas le travail.
Le seuil `REAL_MIN_TEST_ACCURACY` reste obligatoire pour classer le résultat :

- `ok` : contrôles numériques, travail fixé et qualité satisfaits ;
- `quality_failed` : contrôles numériques réussis, mais seuil de qualité non
  atteint ; les latences valides restent visibles, sans score classé ;
- `incomplete` dans les synthèses : essais absents ou comportant d'autres
  échecs. Les erreurs, délais et OOM restent dans les enregistrements bruts.

`optimizer-loss-coverage.csv` expose la couverture par paire/essai et
`real-pair-leaderboard.csv` conserve un classement par paire. Les graphiques
séparent les pertes : un échec sur MAE ne supprime pas une mesure valide sur
CE. Un classement global exige la couverture complète demandée et au moins
deux concurrents complets ; un cas incomplet n'est jamais une latence nulle.

Les tests [de matrice](../../scripts/python/tests/test_colab_loss_matrix.py) vérifient
63/15 paires et la synchronisation des cellules ; les tests
[mathématiques](../../scripts/python/tests/test_colab_real_math.py) contrôlent les
dérivées par différences finies, CE et les bornes BCE.
[OptimizerAdapters](../../scripts/python/tests/test_colab_optimizer_adapters.py)
compare huit updates des 63 paires sur chaque framework CPU installé, puis le
reset des états. Le test
[natif optionnel](../../scripts/python/tests/test_colab_native_losses.py) exige
`MIMIR_COLAB_REAL_BINARY` et vérifie séparément ces paires dans le moteur Mímir.
Une dépendance manquante ou un test ignoré ne prouve pas sa parité. Ces tests
CPU ne mesurent ni le débit ni la convergence CUDA/TPU ; toute nouvelle
campagne Colab doit conserver ses propres résultats matériels.

## Accélérations CPU et diagnostics natifs

Le notebook configure les accélérations selon le CPU réellement fourni par la
session, sans reprendre les capacités du Ryzen utilisé pour les essais locaux.
Les choix automatiques vérifient l'architecture, l'état autorisé par l'OS, le
compilateur, le format et la forme de l'opération. Une option matérielle forcée
indisponible doit être refusée ; elle ne devient pas une mesure scalaire classée
comme une exécution native de cette option.

Le budget de cœurs est commun aux frameworks. La sélection des CPU autorisés
privilégie un thread par cœur physique avant les frères SMT, puis chaque processus
reçoit le même ensemble d'affinité. Les réglages OpenMP et la liste effective
des CPU sont enregistrés pour permettre la reproduction des mesures.

| Option du notebook → réglage natif | Valeurs utiles | Interprétation |
| --- | --- | --- |
| `CPU_ISA` → `MIMIR_CPU_ISA` | `auto`, `scalar`, ISA disponible | Avec l'autotune actif, `auto` permet la sélection mesurée par opération ; une ISA explicite limite le dispatcher. |
| `CPU_LOW_PRECISION` → `MIMIR_CPU_LOW_PRECISION` | `auto`, `scalar`, chemin compatible | Sélection de kernels I8/BF16/F16 selon les formats et formes ; ne change pas le dtype commun du benchmark. |
| `CPU_SHA` → `MIMIR_CPU_SHA` | `auto`, `scalar`, `sha` | Hachage SHA-256 avec ou sans SHA-NI, sans modifier les empreintes. |
| `CPU_HUGEPAGES` → `MIMIR_CPU_HUGEPAGES` | `auto`, `off`, `advise` | Conseil par allocation aux plages éligibles ; ce n'est pas une garantie de pages énormes effectives. |
| `CPU_ZERO` → `MIMIR_CPU_ZERO` | `auto`, `libc`, `clzero` | `auto` conserve libc ; CLZERO reste un essai explicite sur matériel compatible. |
| `CPU_PROC_BIND` → `OMP_PROC_BIND` | `close`, `spread`, `true`, `false`, `primary` | `OMP_PLACES` est construit depuis l'ensemble de CPU choisi ; comparer les politiques avec le même budget. |
| `CPU_WAIT_POLICY` → `OMP_WAIT_POLICY` | `passive`, `active` | `passive` correspond au défaut actuel du lanceur ; la matrice recommandée propose aussi `active`. |
| `GPU_SHARED_MEMORY` → `MIMIR_GPU_SHARED_MEMORY` | `auto`, `off` | Compare le staging Vulkan en mémoire cohérente mappée quand le device est éligible ; OpenCL conserve son staging actuel. |

La matrice `CONFIGURATION_PROFILE='recommended'` comprend 13 à
17 configurations selon les runtimes validés ; le notebook affiche son nombre
exact. Elle compare les réglages du planner, l'attente active/passive et l'ISA
scalaire, sans modifier les dimensions ni la précision FP32 du classement
commun. Le profil `full` conserve la matrice exhaustive.

Le rapport `real-configuration-leaderboard.csv` conserve un classement distinct
par configuration, avec l'ISA et la politique d'attente. Comparer ces groupes
séparément : la variante scalaire est un contrôle diagnostique. Les contrôles
de couverture et de qualité restent obligatoires ; un groupe incomplet n'a
pas de score global. Le profil `quick` reste un contrôle court avec un seul
essai, pas une preuve de convergence ni de significativité statistique.

Le benchmark utilise `eps=1e-5` pour RMSprop, identique pour tous les frameworks.
Avec les petits gradients de Charbonnier sur MNIST, `1e-8` amplifie les écarts
FP32/FP64 sur plusieurs mises à jour. Ce réglage stabilise la vérification sans
relâcher ses tolérances ; il ne modifie pas le défaut de l'optimiseur du core.
Les options de fusion d'inférence et d'entraînement sont vérifiées séparément.

L'inventaire produit par `mimir_cpu_info` distingue les capacités détectées et
les kernels sélectionnables. Un flag CPUID, une extension Vulkan ou une
bibliothèque installée ne prouve pas l'exécution d'une couche. En particulier,
le sélecteur BF16/F16 retourne `fp32` lorsqu'il choisit l'expansion unique des
opérandes suivie du produit FP32 vectorisé. L'API directe et le runtime AMP
utilisent ce repli, au lieu de décoder les opérandes dans chaque produit
scalaire. Le backend `scalar` reste disponible explicitement. Les GEMV AVX2
avec une réduction d'au moins 64 éléments peuvent utiliser l'expansion directe,
y compris avec moins de 1 024 sorties.

Le champ `isa` conserve les noms du runtime natif, notamment `avx256` et
`avx512f` ; ils correspondent aux options `CPU_ISA='avx'` et `'avx512'`.
Ces noms sont acceptés par l'inventaire et le choix des diagnostics, y compris
sur les CPU des VM CUDA. En cas d'échec de l'inventaire, la cellule affiche
le statut, le code retour, le chemin du journal et sa fin, et conserve ces
informations dans `hardware/hardware.json`.

Le helper `scripts/python/benchmarks/colab_hardware.py` prépare aussi des diagnostics
Mímir seuls : SHA-256, GEMV/GEMM de précision réduite, poids INT4 explicites et
mixers hybrides. `RUN_CPU_ACCEL_BENCH` active cette section et
`CPU_ACCEL_PROFILE='quick'` ou `'standard'` choisit son budget. Ces mesures sont
séparées du classement FP32 commun. Le benchmark BF16/F16 brut compare
explicitement l'expansion AVX2 à un produit FP32 sur données déjà développées ;
il ne prouve pas que le runtime AMP choisit cette expansion pour tous les lots.
Le sélecteur automatique peut conserver son GEMM FP32 packed sur les formes
par lots où ce chemin est plus rapide. INT4
exige des poids déjà empaquetés avec leurs échelles ; le notebook ne quantifie
pas automatiquement les modèles des concurrents. Les variantes réduites et
leurs regroupements d'accumulation possèdent un contrat numérique distinct.
En mode automatique, l'INT4 par lots décode des panneaux bornés une fois par
groupe de lignes et utilise le GEMM FP32 vectorisé (`backend=fp32`), avec
24 Kio de scratch par worker. Le GEMV conserve les produits directs empaquetés.
Le JSON du diagnostic indique le backend retourné par le calcul effectif.
Une variante non compilée ou incompatible est enregistrée comme non exécutée,
avec sa raison, jamais comme une latence nulle.

Le dossier `hardware/hardware.json` conserve l'inventaire natif et
`hardware/hardware.log` sa sortie complète. Chaque dossier
`cpu-acceleration-<id>/` possède un `protocol.json` distinct du protocole FP32,
un `records.json`, un `summary.csv`, ainsi que les JSON et journaux de chaque
essai. Les diagnostics s'exécutent dans des processus CPU isolés avec des
limites de workers, de temps et de mémoire ; les erreurs et cas ignorés restent
dans ces fichiers.

La référence `REFERENCE_ENV` reste strictement CPU, y compris dans une session
CUDA ou TPU : CPU autorisé, demandes TPU désactivées et runtimes GPU masqués.
Les diagnostics CPU utilisent cette isolation ; l'inventaire des devices et les
validations GPU conservent leur environnement séparé. Les tests de gradients,
de topologie, de sélection ISA et de staging précèdent les mesures concernées.

ROCm reste désactivé dans ce protocole Colab. La présence d'HIP ou la compilation
d'une cible telle que `gfx90c` ne suffit pas à rendre les bibliothèques et le
backend Mímir exécutables. Les chemins mesurés restent CPU, CUDA, Vulkan,
OpenCL ou TPU selon le matériel et les validations de la session ; les preuves
Vulkan/OpenCL locales sur AMD ne valident pas ROCm, CUDA NVIDIA ou TPU.

## Choisir le profil du microbenchmark

| Profil | Cas | Usage |
| --- | ---: | --- |
| `portable` | 7 | Formes bornées pour les kernels de référence Vulkan/OpenCL ; choix initial si l’un de ces runtimes est demandé sur GPU. |
| `quick` | 7 | Premier contrôle des chemins CPU/CUDA/TPU et des nouvelles opérations. |
| `standard` | 11 | Matrices plus grandes et attention à 2 048 tokens ; les formes peuvent être refusées par un runtime. |

Les sept familles de base sont Linear, Conv2d, LayerNorm, Linear+SGD,
BatchMatMul forward, BatchMatMul backward et attention causale. Standard ajoute
deux anciens cas larges, un BatchMatMul large et une attention longue.
Les dimensions d’un profil sont identiques pour tous les concurrents : le
notebook ne réduit pas une forme uniquement pour améliorer le score d’un runtime.

Le backward matriciel mesure uniquement dA et dB à partir de A, B et du gradient
de sortie fourni. Tous les adaptateurs calculent ces deux produits, sans forward
ni mise à jour des poids dans ce cas. Linear+SGD suit un autre contrat, avec
forward, perte, backward et mise à jour vérifiés séparément.

## Identités des runtimes et classement

Sur GPU, chaque runtime Mímir activé et validé produit son concurrent :
`mimir-cuda`, `mimir-vulkan`, `mimir-opencl`. Les autres frameworks ne sont pas
dupliqués. Le résultat est accepté seulement si le runtime demandé correspond
au champ retourné et à la sélection native du dispatcher. Un repli CPU n’est
pas une mesure Vulkan/OpenCL valide.

Les kernels portables conservent leurs limites de taille et de travail.
Un gros cas refusé reste incomplet ; il n’est ni remplacé par un plus petit cas
ni compté comme une latence nulle. La note exige une couverture complète et au
moins deux concurrents complets. Elle utilise la moyenne géométrique des ratios
entre meilleure médiane et médiane du concurrent, avec le même poids par cas.

Le protocole microbenchmark est `mimir-colab-micro-v4`. Cette version enregistre
les politiques d'accélération et le placement physique commun aux frameworks ;
ses résultats ne sont pas directement interchangeables avec ceux de v3.
Comparer les notes entre
runs du même protocole, profil, matériel, précision et frontière de mesure.
Le score mesure ces opérations ; il n’évalue pas la qualité générale d’un framework.

## Temps, mémoire et provenance

Les microbenchmarks utilisent FP32 et incluent les entrées/poids depuis l’hôte,
les résultats matérialisés sur l’hôte et leur synchronisation. Imports et
initialisation sont distingués du chemin chaud ; chauffe et essais sont explicites.
Médiane, p95, IQR, débit et erreurs numériques sont conservés.

Le RSS du microbenchmark est obtenu par `/usr/bin/time -f %M`, pour éviter un
pic hérité du processus notebook. Il inclut les imports et allocations hôte du
processus mesuré. Il ne mesure pas la VRAM/HBM et ne participe pas à la note.
La mesure remontée par le worker est aussi conservée pour diagnostic.

Le benchmark MNIST utilise les API de modèle complètes, des poids persistants,
une référence indépendante sur plusieurs mises à jour, un jeu de test séparé
et un seuil de qualité. Ses limites de temps et RSS+swap concernent l’arbre des processus
et sont contrôlées par `scripts/python/benchmarks/colab_real_suite.py`. Les métriques,
le score et les profils MNIST restent séparés de ceux des microbenchmarks.

## Éviter les cellules et sources décalées

Une trace contenant `spec_from_file_location('mimir_colab_micro_suite', ...)`
puis un fichier absent sous `/content/mimir-source-...` indique une ancienne
cellule de chargement. La cellule actuelle embarque `MICRO_SUITE_SOURCE`, écrit
le helper dans le dossier de résultats et le charge sans dépendre d’un fichier
dans REPO. Elle fonctionne même avec un ancien checkout. Cela ne met pas à jour
le binaire : après changement des sources ou du pilote, reprendre l’extraction,
la compilation, puis la validation.

### Shader Vulkan manquant après les tests de pooling

Un échec `GPU forward failed` immédiatement après `GlobalAvgPool2d` correspond
au premier cas `Conv2d`. Les anciens instantanés embarqués construisaient les
clients du benchmark sans leur cible `mimir_shaders` ; le chemin historique ne
cherchait pas non plus dans `build-colab-cuda/shaders`. Les opérations précédentes
utilisent les shaders embarqués de `PortableRuntime` et pouvaient donc passer.

La cellule de validation prépare maintenant les shaders externes et les copie
dans `REPO/bin/shaders` pour les binaires issus de ces anciens instantanés. Pour
réparer une session déjà compilée, exécuter avant de reprendre cette cellule :

```python
run(['cmake','--build',BUILD,'-j',JOBS,'--target','mimir_shaders'],timeout=600)
run(['cmake','-E','copy_directory',BUILD/'shaders',REPO/'bin/shaders'])
RUNTIME_ENV['MIMIR_VULKAN_SHADER_DIR']=str(BUILD/'shaders')
```

Le moteur actuel génère ces fichiers avec les clients natifs et les retrouve
depuis l'exécutable sous Linux. Les nouveaux tests indiquent aussi la couche et
sa géométrie en cas d'échec ; le notebook active `MIMIR_ACCEL_VERBOSE=1` pour la
validation portable. Les échecs numériques ou de forward restent bloquants ;
seule une indisponibilité explicite du runtime peut donner le code `77`.

### Assertion NMS backward must select GPU sous CUDA

Si les calculs CUDA passent puis que le test échoue sur
`NMS backward must select GPU`, vérifier la politique de placement du test.
La calibration automatique peut retenir le CPU pour ce stop-gradient très
court, alors que le test de parité exige explicitement le backend CUDA.
Le mode `MIMIR_PLANNER_MODE=static` seul ne désactive pas cette calibration.

Les tests natifs CUDA, Vulkan et OpenCL utilisent maintenant la même
préparation avec `MIMIR_RUNTIME_AUTOTUNE=0`. Le notebook applique aussi ce
réglage dans le seul environnement de validation CUDA, pour les binaires déjà
compilés. Les calculs, tolérances et assertions de sélection GPU sont conservés ;
l'environnement des mesures garde ses réglages de calibration.

Dans une session existante, remplacer la construction de l'environnement
dans la cellule de validation puis relancer cette cellule :

```python
cuda_validation_env = dict(
    REFERENCE_ENV, MIMIR_DISABLE_CUDA='0',
    MIMIR_RUNTIME_AUTOTUNE='0', MIMIR_PLANNER_MODE='static')
```

Le test de routage utilise des runtimes simulés pour reproduire le choix du CPU
avec calibration, puis le choix CUDA forcé avec le même résultat stop-gradient. Une exécution CUDA
sur le GPU NVIDIA de la session reste nécessaire pour confirmer le passage
complet du validateur matériel.

### Blocage après la dernière ligne CrossAttention

`GPU_NATIVE_PARITY_OK CrossAttention` ne marque pas la fin du processus. Le
test vérifie ensuite l'attention avec des dimensions K/V différentes, le
filtrage NMS des valeurs non finies, la reconfiguration et la fermeture du
runtime. Les nouveaux repères `GPU_NATIVE_STAGE` sont vidés immédiatement
vers le journal avant chacune de ces étapes. `GPU_NATIVE_PARITY_COMPLETE`
n'est écrit qu'après la fermeture et le contrôle de libération du staging.

Le cache de staging ne détient plus le périphérique jusqu'à la destruction
du stockage local au thread : les runtimes et calculs actifs gèrent sa durée
de vie. Cette correction évite d'appeler le pilote depuis une destruction
de cache trop tardive. Elle est validée localement sur AMD ; la résolution
du blocage observé sur NVIDIA doit être confirmée dans la session concernée.

Interrompre la cellule bloquée, charger le notebook mis à jour, puis reprendre
l'extraction des sources, la compilation et la validation. Une session dont
`REPO` pointe encore sur `mimir-source-a2e029f80298b42a` conserve l'ancien moteur.
La seule relance de sa cellule de validation n'applique pas la correction.
Les instantanés sont régénérés sans les exécutables des tests ou les produits
CMake et sans effacer les sorties locales des notebooks.

Après compilation des nouvelles sources, le contrôle final peut être isolé :

```python
probe_env = dict(REFERENCE_ENV, MIMIR_DISABLE_VULKAN='0', MIMIR_ACCEL_VERBOSE='1')
run([BUILD/'Tests/PortableNativeOps', 'VULKAN', '--final-checks'],
    cwd=REPO, env=probe_env, timeout=180)
```

Le lanceur du benchmark affiche un état après 15 secondes sans sortie.
La parité portable a un délai maximal de 180 secondes ; un dépassement
interrompt le processus et rapporte la dernière étape, sans classer le runtime
comme simplement indisponible ni autoriser les mesures GPU.
L'attente après `SIGKILL` est elle aussi bornée à cinq secondes, y compris lors
d'une interruption manuelle. Si le pilote retient encore le processus, le
lanceur signale qu'il faut redémarrer l'environnement avant de reprendre.

### Reprendre après une alerte de provenance de la matrice

Une ancienne cellule enregistrait `colab_config_matrix.py` dans
`provenance['sources']`, puis comparait cet inventaire aux seuls fichiers
`colab_real_*` et `colab_architecture_*`. L'assertion pouvait donc échouer
après les essais sans modification réelle des sources. Le contrôle actuel
inclut aussi les helpers enregistrés par les cellules suivantes et indique
les fichiers manquants, ajoutés ou modifiés.

Si les essais sont terminés et que `REAL_RECORDS` est encore présent dans la
session, vérifier les empreintes dans une cellule séparée, sans relancer
l'entraînement :

```python
paths = {p.name: p for pattern in ('colab_real_*', 'colab_architecture_*')
         for p in real_source.glob(pattern) if p.is_file()}
paths.update({name: real_source / name for name in provenance['sources']})
actual = {name: REAL_SUITE.sha256(path) for name, path in paths.items() if path.is_file()}
assert provenance['sources'] == actual, 'Sources réellement modifiées'
assert REAL_DATA_MANIFEST['files'] == {
    p.name: REAL_SUITE.sha256(p) for p in REAL_DATA.iterdir()
    if p.suffix in {'.u8', '.f32'}
}, 'Données réellement modifiées'
```

Si ces contrôles passent, reprendre la cellule de comparaison d'usage réel
et d'export du rapport. Les résultats et les fichiers de `REAL_DIR` sont
conservés ; la vérification ne modifie pas les empreintes de référence.

## Validation effectuée et limites

Le 18 octobre 2026, les onze cas standard ont passé la référence NumPy sur CPU
dans Mímir, PyTorch, TensorFlow et JAX : 44 comparaisons numériques. Les sept
cas portables ont passé la même validation sur Vulkan/RADV et OpenCL/Rusticl
avec le GPU AMD Radeon Graphics : 14 combinaisons natives. Les cellules de mesure,
classement et export ont également été exécutées pour les deux runtimes séparés.
Les tests de parité du core passent 165 cas par runtime ; les 19 tests Python
Colab passent, dont le chargement du helper sans checkout récent.

Ces essais courts valident le fonctionnement et la précision, pas un classement
publiable. Ils ne prouvent pas l’exécution sur le GPU NVIDIA d’une session Colab,
ni sur TPU. Les traces et tests matériels de la session cible restent nécessaires.

Le 12 novembre 2026, la correction des ressources Vulkan passe les quatre CTest
ciblés (`PortableWorkBudget`, `OPENCLNativeOps`, `VULKANNativeOps`,
`VulkanShaderPaths`), avec 207 cas de parité par backend sur le GPU AMD local.
La compilation du seul client `PortableNativeOps` régénère bien un shader
périmé. Les dix tests Python ciblés de disponibilité GPU, d'environnement et de
configuration Vulkan NVIDIA passent ; ces derniers simulent la configuration
du pilote et ne constituent pas une exécution sur GPU NVIDIA.

Le 13 novembre 2026, la correction de fermeture passe quatorze CTest ciblés sur AMD :
parité native, produits matriciels et fusion pointwise Vulkan/OpenCL,
packing, budget de staging, optimiseurs et pertes CPU/Vulkan/OpenCL.
Les contrôles finaux atteignent la fermeture du
runtime et le marqueur de fin ; cette preuve locale ne vaut pas validation
de la fermeture sur le pilote NVIDIA de Colab.

Le 25 novembre 2026, la reconfiguration des accélérations passe 74 tests Python
(un ignoré faute de frameworks concurrents installés), les 43 CTest de la cellule
de référence avec un build compilé sans GPU et un budget de deux threads, puis
les six diagnostics natifs de la nouvelle cellule CPU. La configuration CMake
de l'archive embarquée est également vérifiée. Les sorties existantes du notebook
sont conservées. Ces vérifications locales utilisent GCC 15 ; GCC 12 et les
exécutions CUDA/TPU de Colab restent à vérifier dans la session cible.

L'exclusion CUDA/Vulkan passe ensuite la suite Python de 87 tests (un ignoré).
Les cas couvrent les anciens flags d'environnement, les profils de la matrice,
le build Vulkan seul et le refus d'un ancien cache compilant les deux backends.
Ces contrôles simulent le routage et ne reproduisent pas le crash sur GPU NVIDIA.

## Vérifier les helpers sans accélérateur

Depuis la racine, avec NumPy et pandas dans l’interpréteur choisi :

```bash
python3 -m unittest discover -s scripts/python/tests -p 'test_colab_*.py'
```

Cette suite a été exécutée localement avec ces dépendances. Sans elles, certains
tests numériques sont ignorés ; un résultat avec skips n’équivaut pas à cette
validation complète. Les tests Python n’exécutent pas les GPU Colab.

- [Performance et limites des gains](01-Performance.md)
- [Runtimes GPU](../04-Architecture-Internals/21-GPU-Runtimes.md)
- [Index](../00-INDEX.md)
