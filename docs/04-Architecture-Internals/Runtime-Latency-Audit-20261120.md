# Audit de latence Mímir — 20 novembre 2026

## Périmètre et méthode

Un inventaire transversal a couvert 331 fichiers C++ et en-têtes de `src`, soit
153 101 lignes lors de l'inventaire. La recherche porte sur les allocations,
copies, synchronisations, mesures d'horloge et logs. La lecture détaillée et les
corrections se concentrent sur les chemins chauds de Model, des runtimes CPU,
du routage, de la calibration, de la fusion et du suivi. Cet inventaire ne vaut
pas une revue manuelle exhaustive de chacune des lignes ni une certification
de performance de tous les modèles et backends.

Les mesures utilisent le lanceur de production `run_mimir.sh`, un Ryzen 5 5500U
(6 cœurs, 12 threads) et `OMP_NUM_THREADS=10`. CUDA, ROCm, OpenCL et Vulkan sont
désactivés explicitement. Le binaire de référence a été conservé avant les
modifications. Les API publiques d'entraînement et d'inférence restent identiques.

Le benchmark complet mesure `Model::trainStep`, l'inférence et les phases
forward, backward et optimiseur. Chaque cas effectue 10 étapes de chauffe,
puis 100 étapes mesurées. Les tableaux donnent la médiane de cinq processus
par variante ; l'ordre ancien/nouveau alterne entre répétitions. Les métriques
à froid, p95, allocations et empreintes sont conservées dans le
[rapport JSON](Runtime-Latency-Audit-20261120.json).

## Corrections retenues

- Le noyau matriciel SIMD utilise six accumulateurs vectoriels indépendants
  avant ses restes de trois et un vecteur. Chaque sortie conserve son ordre
  de réduction ; les versions FMA et multiplication/addition restent distinctes.
- Les conteneurs temporaires de pointeurs, noms et gradients du backward
  réutilisent leur capacité entre couches. Les tensors gardent leurs propriétaires
  et les gradients s'accumulent dans le même ordre.
- Le suivi du modèle compare ses contrôles dans un tableau sur la pile,
  évitant une allocation par publication inchangée. La publication des contrôles
  modifiés reste active, y compris les modifications directes des objets publics.
- Sans calibration et sans route mesurée en cache, les optimiseurs exécutent
  directement la même route CPU prioritaire, avec le même repli en cas d'échec.
  Les buffers transactionnels des backends périphériques sont conservés.
- L'horloge de profilage des couches n'est lue que lorsque ce profilage est actif.
- Les vérifications de finitude restantes du routage abstrait et de la fusion
  utilisent le dispatcher SIMD existant. Les contrôles NaN/Inf restent actifs.
- Les sondes de workers du **backward** sont alternées entre candidats : mesurer
  six fois de suite la même équipe cachait le coût des changements d'équipe
  OpenMP entre opérations réelles. Le nombre de sondes et les contrôles de parité
  restent identiques. Le forward conserve son échantillonnage existant : lui
  appliquer cette alternance faisait régresser les grandes matrices en inférence.

Sur le dense FP32 64×16 à huit paires Linear/SiLU, sans calibration, les
allocations C++ par entraînement passent de 525 à 398. Le backward passe de
163 à 103 allocations et l'étape optimiseur de 68 à 1. Ces compteurs couvrent
`new/new[]` sur le thread appelant, pas les allocations périphériques.

## Mesures complètes

Temps en millisecondes. `autotune` désigne `MIMIR_RUNTIME_AUTOTUNE`.

| autotune | Cas | Entraînement ancien → nouveau | Inférence ancienne → nouvelle |
|---|---|---:|---:|
| 0 | linear | 0.2577 → 0.2486 | 0.0811 → 0.0771 |
| 0 | linear_batch1 | 0.1155 → 0.1145 | 0.0269 → 0.0271 |
| 0 | linear_large | 2.2665 → 2.0550 | 0.5555 → 0.4850 |
| 0 | attention | 0.6002 → 0.5772 | 0.1364 → 0.1227 |
| 0 | linear_f16 | 0.1317 → 0.1271 | 0.0422 → 0.0402 |
| 0 | linear_bf16 | 0.1313 → 0.1271 | 0.0422 → 0.0398 |
| 1 | linear | 1.1410 → 0.2751 | 0.0865 → 0.0806 |
| 1 | linear_batch1 | 0.1949 → 0.1564 | 0.0360 → 0.0356 |
| 1 | linear_large | 2.1036 → 1.8014 | 0.2889 → 0.2460 |
| 1 | attention | 0.6953 → 0.7042 | 0.1427 → 0.1301 |
| 1 | linear_f16 | 0.9821 → 0.1411 | 0.0456 → 0.0432 |
| 1 | linear_bf16 | 0.6517 → 0.1298 | 0.0410 → 0.0402 |

Le dense large utilise 256 features, un batch de 32 et quatre paires de couches.
L'attention utilise 64 features, 16 tokens et quatre paires. Les cas FP16/BF16
utilisent le stockage demandé et les chemins natifs du framework. Neuf autres
cas couvrent SGD, Adam, AdamW, Lion, Adafactor, RAdam, NAdam, RMSProp et LAMB.
Les très petits écarts ne constituent pas une preuve de gain : par exemple,
l'attention avec calibration passe ici de 0,6953 à 0,7042 ms en entraînement,
et l'inférence dense batch 1 sans calibration de 0,0269 à 0,0271 ms.
Les choix issus de la calibration et la charge CPU expliquent une partie de la
variabilité ; les gains sur les petits modèles calibrés ne sont pas constants.

Les scripts officiels VAE sont aussi comparés sur trois répétitions alternées,
avec le même réglage `vae_cpu_parallel_matmul=true` pour les deux binaires :

| Calibration | Modèle | Entraînement ancien → nouveau |
|---|---|---:|
| 0 | VAEConv, 192×192, base 16 | 1304,20 → 1274,48 ms |
| 0 | VAEText, séquence 64, dimension 256 | 1158,11 → 1093,70 ms |
| 1 | VAEConv, même configuration | 3516,74 → 3446,19 ms |
| 1 | VAEText, même configuration | 2026,41 → 2028,93 ms |

Il s'agit du temps natif d'entraînement des petits runs de test, pas du temps
complet de lancement, de tokenisation ou d'écriture du checkpoint.

## Validation numérique et fonctionnelle

Les 15 cas du benchmark complet, dans les deux modes de calibration, vérifient
l'identité octet par octet des sorties finales d'inférence et des poids entraînés
entre les binaires et entre répétitions. Les runs VAE vérifient aussi les tensors
des checkpoints et les états d'optimiseur. Les tests SIMD comparent les calculs
ordonnés aux références scalaires sur les ISA disponibles, avec FMA ou sans FMA,
les dimensions irrégulières, les accumulations, les vues stridées et les restes.

33 tests natifs/intégration ciblés passent : autograd, états de gradients,
optimiseurs, routage, précision, contrôles live, convolutions, attention, VAE et
modèles causaux. Le test de la politique d'exécution reproduit
une équipe rapide à chaud mais lente lors des changements récurrents, pour
protéger la correction de calibration du backward. L'entraînement causal Lua
et la fusion d'entraînement VAEConv sont également validés. Les fichiers
spécifiques du modèle causal et son script gardent leurs empreintes initiales.

## Reproduire

Conserver le benchmark de référence **avant** une future modification :

```sh
cmake --build build --target mimir_bench_whole_model -j 4
cp build/Tests/mimir_bench_whole_model /tmp/mimir-before
```

Après recompilation du candidat :

```sh
OMP_NUM_THREADS=10 python3 scripts/python/tests/test_whole_model_latency.py \
  --baseline /tmp/mimir-before --steps 100 --repeats 5 \
  --output /tmp/mimir-latency-cpu.json
OMP_NUM_THREADS=10 python3 scripts/python/tests/test_whole_model_latency.py \
  --baseline /tmp/mimir-before --steps 100 --repeats 5 --autotune 1 \
  --output /tmp/mimir-latency-tuned.json
```

Le script impose les backends CPU et conserve les autres réglages du lanceur.
Il échoue sur toute différence des valeurs exportées ; il n'impose pas de seuil
universel de performance sur une machine partagée.

## Coûts repérés qui demandent une validation distincte

Les runtimes GPU portent encore des transferts host/device, des buffers de
staging et des points de synchronisation par opération ou par programme.
Les écritures/lectures bloquantes et les drains sur erreur garantissent aussi
la durée de vie des buffers et les mises à jour transactionnelles : ils ne sont
pas supprimés sans preuve sur chaque backend. Aucune mesure GPU n'a été faite
ici ; CUDA et ROCm sont désactivés dans ce build. Les kernels SSE/AVX disponibles
ont été validés sur cette machine, pas l'exécution AVX-512 absente de ce CPU.

Les snapshots d'activations, les copies d'entrées nommées, le staging de pertes,
la publication du graphe, le chargement/tokenisation et les checkpoints restent
à profiler sur les configurations et datasets réels avant des changements plus
invasifs. Aucun résultat de cet audit ne garantit un optimum global ni un gain
sur toutes les architectures et toutes les tailles.
