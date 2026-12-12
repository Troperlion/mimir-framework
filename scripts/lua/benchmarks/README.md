# Benchmarks Lua natifs

Ce dossier contient les benchmarks exécutés en Lua par le moteur natif. Les
[pilotes Python](../../python/benchmarks/) et les
[sources C++](../../cpp/benchmarks/) sont rangés dans leurs propres branches
linguistiques ; voir l'[organisation des scripts](../../README.md).

Depuis la racine du dépôt, avec un binaire `mimir` déjà compilé :

```sh
OMP_NUM_THREADS=2 ./bin/mimir --lua scripts/lua/benchmarks/run_suite.lua -- --suite quick
OMP_NUM_THREADS=2 ./bin/mimir --lua scripts/lua/benchmarks/run_suite.lua -- --suite all
```

La suite par défaut est `core`. `quick` utilise des dimensions et répétitions
réduites pour la validation quotidienne. `core` conserve les charges normales,
`stress` cible l'endurance et `all` les exécute sans doublon. `--quick` reste un
alias de `--suite quick`. Chaque script s'exécute dans un processus séparé.
`--keep-going` poursuit après un échec, puis renvoie une erreur globale.
Un résumé Markdown et les mesures JSON sont écrits dans
`outputs/benchmarks/latest`. `--report-dir PATH` choisit un autre dossier ;
`--unique-run-dir` crée dedans un sous-dossier horodaté (avec suffixe si
un dossier du même nom existe déjà) pour ne pas écraser les
rapports précédents. La configuration `configs/benchmarks-config.json` active
ce comportement pour ses tâches. Elle utilise les mêmes scripts Lua :

```sh
./bin/mimir --conf configs/benchmarks-config.json --run smoke
```

`ROOTWORK` désigne le projet ; `MIMIR_BIN` permet de choisir le binaire enfant.
Les variables `env` du fichier de configuration sont appliquées et héritées.
Aucun dataset n'est utilisé.

| Script | Travail mesuré ou vérifié |
|---|---|
| `benchmark.lua` | Tokenizer, Transformer causal/non causal, sauvegarde/rechargement SafeTensors |
| `benchmark_attention.lua` | Forward VAEConv avec attention spatiale et Transformer sur tokens entiers |
| `benchmark_conv_train.lua` | Vraie couche Conv2d 3×3, backward, AdamW, baisse de MSE |
| `benchmark_complet.lua` | Transformer, ViT, UNet, VAE, ResNet, diffusion, Add multi-entrée, SafeTensors |
| `benchmark_official.lua` | Construction du graphe, allocation et initialisation séparées |
| `benchmark_stress.lua` | Entraînement MLP croissant et créations répétées |
| `benchmark_nms.lua` | Suppression de boîtes synthétiques et validité des indices |
| `dtype_api_smoke.lua` | Setter/getter et rejet d'un dtype invalide |
| `spill_cleanup_smoke.lua` | Spill réellement observé, puis dossier vide après sortie de l'enfant |

Les scripts utilisant `common.lua` acceptent `--ram` (GiB), `--dtype`,
`--no-compress` et `--no-accel` via leur configuration commune, sauf les contrôles
spécialisés dtype/spill. Les forwards acceptent `--iters` et `--warmup` ; les variables
`MIMIR_BENCH_ITERS` et `MIMIR_BENCH_WARMUP` fixent les valeurs par défaut
communes quand l'option CLI correspondante est absente.
`--report rapport.json` ou `--report rapport.md` produit un rapport autonome.
Les paramètres propres à chaque script figurent dans ses commentaires de tête.
Les variables `MIMIR_BENCH_RAM_GB`, `MIMIR_BENCH_ITERS` et `MIMIR_DTYPE`
sont utilisées lorsque l'option CLI correspondante est absente.
Pour régler précisément un benchmark, lancer son script directement :

```sh
./bin/mimir --lua scripts/lua/benchmarks/benchmark_attention.lua -- --warmup 3 --iters 20
./bin/mimir --lua scripts/lua/benchmarks/benchmark_conv_train.lua -- --steps 100
./bin/mimir --lua scripts/lua/benchmarks/benchmark_official.lua -- --safe --iters 2
```

Les durées utilisent `Mimir.Benchmark.now()`, fondé sur l'horloge murale monotone
haute résolution `std::chrono::steady_clock`. Les mesures de forward incluent le
binding, le transfert vers les tables Lua et la synchronisation nécessaire pour
matérialiser les sorties GPU côté hôte. La validation complète est effectuée une
fois hors chronométrage. Les rapports fournissent minimum,
médiane, moyenne, p95, maximum et débit ; privilégier médiane et p95.
NMS exprime son débit par seconde murale. Fixer le nombre de threads, le binaire,
les dimensions et les options pour comparer deux exécutions.

`set_hardware(bool)` contrôle l'accélération des kernels ; il ne sélectionne
pas un backend nommé et ne prouve pas qu'un calcul a été exécuté sur GPU.
Le dtype affiché est la préférence du modèle, pas une preuve de calcul natif
en basse précision. Les compteurs MemoryGuard/Allocator ne sont pas le RSS.
Le pic mémoire reste cumulatif : aucun `MemoryGuard.reset()` n'est exécuté
alors qu'un modèle est vivant. Les répétitions ne prouvent pas l'absence de fuite.

Les profils `safe` et `quick` de construction utilisent des dimensions modestes ;
`--full` et `--extreme` restent explicites. La limite de l'allocateur n'est pas une
limite globale du processus. Le test spill utilise un budget spécifique de 4 MiB,
sans compression, dans un dossier temporaire isolé avec un lanceur POSIX.
Les fichiers temporaires sont nettoyés après succès ; ceux d'un test spill en
échec sont conservés au chemin indiqué. Aucun checkpoint utilisateur n'est écrasé.

## Colab multi-framework

Les pilotes sont désormais dans `scripts/python/benchmarks/`, notamment
`colab_architecture_suite.py` et `colab_real_suite.py`. Leur worker natif
`colab_real_model.cpp` est dans `scripts/cpp/benchmarks/`. Les outils Colab
utilisent ces branches linguistiques. Aucun wrapper ne conserve les anciens
points d'entrée.

`Colab-bench-multi-framework.ipynb` conserve les microbenchmarks (Linear,
Conv2d, normalisation, attention et produits matriciels) et le benchmark
d'entraînement MNIST. Le balayage factoriel des options du lanceur est appliqué
au chemin public `Model.trainStep`, pas au pilote micro qui contourne le planner.
Chaque combinaison reçoit un identifiant stable et les résultats terminés sont
repris après interruption, après validation de leur configuration et de leur
identité.

Le balayage MNIST compare les états de configuration Mímir avec PyTorch,
TensorFlow et JAX sur le même cas et le même matériel. Il mesure actuellement
la famille MLP MNIST et mesure séparément les architectures décrites ci-dessous.
Les résultats d'entraînement MNIST et les résultats d'inférence avant ne doivent
pas être fusionnés ni présentés comme la même mesure.

Le notebook utilise par défaut le profil `recommended`: une configuration de
référence, puis des variations ciblées pour le planner, ses options, le mode OpenMP et les runtimes
GPU validés. Cela représente 12 configurations sur CPU,
13 avec un runtime validé, 15 avec deux et 16 avec trois (contre 1 536 à 12 288
combinaisons exhaustives). Le profil est sélectionnable via
`CONFIGURATION_PROFILE`; choisir `full` conserve le balayage factoriel complet,
y compris toutes les interactions. Le protocole enregistre le profil choisi et
le notebook affiche avant les essais les nombres de configurations et de
processus estimés. Le profil compact réduit les interactions à une seule
variable par comparaison; `full` reste nécessaire pour explorer celles-ci.

### Comparaison d'inférence avant par architecture

`colab_architecture_suite.py` compare huit familles enregistrées par Mímir :
MLP, VGG16, ResNet, VAEConv, Transformer encodeur, Transformer causal, ViT et
U-Net. Chaque framework reçoit la même entrée fixe et les mêmes dimensions de
modèle par cas. Les processus sont lancés séparément et séquentiellement, avec
des limites de temps/mémoire, une affinité et un environnement de périphérique
communs. Le profil rapide exécute trois processus par cas/configuration/framework ;
le profil standard en exécute cinq, avec respectivement 12 et 30 échantillons
chauds par processus. La mesure principale est la latence médiane de forward
synchronisé ; le rapport porte explicitement la mention
« fixed-input forward inference only » et ne mesure ni l'entraînement ni la
convergence.

Le notebook active ce passage séparément avec `RUN_ARCHITECTURE_BENCH=True`.
Il réutilise le profil de configurations choisi pour le benchmark MNIST et
affiche le nombre de processus estimé avant exécution. Le profil complet peut
dépasser le million de processus avec les architectures et essais rapides.
Les résultats terminés sont reprenables,
mais une note comparative n'est fournie que lorsque tous les frameworks ont
couvert les mêmes architectures, configurations, périphériques et répétitions,
et les comptes de paramètres des modèles comparés ne diffèrent pas de plus de
5 %. Une différence de taille empêche le classement. Cette condition vérifie
une partie de la comparabilité, pas l'identité exacte des graphes ni des
initialisations. Les différences de topologie restantes doivent donc être
examinées avant de tirer des conclusions absolues. La variabilité inter-essais
est reportée ; un coefficient de variation supérieur à 10 % est signalé comme
bruité et un nombre d'essais inférieur à trois est signalé comme insuffisant.

Chaque run inclut un protocole JSON versionné avec le matériel, l'affinité, les
versions runtime/framework, les empreintes des sources et du binaire Mímir, le
seed, les options et tous les workloads. Les exports `architecture-trials.csv`
et `architecture-details.csv` exposent les essais bruts et les statistiques ;
`architecture-trials.jsonl` conserve les résultats complets. Le cache de reprise
est invalidé dès que configuration, sources, exécutables, versions, matériel ou
environnement enregistrés diffèrent. Par défaut, le notebook écrit sous le
dossier du run ; `ARCHITECTURE_RUN_DIR` permet un dossier persistant entre
sessions.

Mímir exporte aussi `planning-diagnostics.json` et
`architecture-layer-profile.csv` : comptage d'opérations, affectation runtime,
fusion, mémoire planifiée, et temps mural par couche sur une passe diagnostique
séparée, avec planificateur/fusion désactivés pour ré-exécuter chaque couche.
La sortie de cette passe est comparée à celle du forward mesuré avant de garder
le profil. Ces temps incluent routage et matérialisation, ont une instrumentation
différente des mesures officielles et servent à repérer les zones à profiler ;
ils ne sont pas directement comparables aux latences des autres frameworks.

Le pilote Mímir utilise `ModelArchitectures::create` et l'API publique de
forward. Les adaptateurs concurrents visent des graphes de même famille et les
mêmes dimensions d'entrée/sortie ; les différences de backend et d'opérations
propres aux frameworks restent indiquées dans les résultats. En l'absence de
PyTorch, TensorFlow ou JAX compatibles, leurs essais échouent explicitement et
aucune note inter-framework n'est publiée.
