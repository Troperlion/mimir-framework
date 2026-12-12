# Validation de la version 3.7.0

La version courante est définie dans `VERSION` et lue par CMake. Le
[changelog](../../CHANGELOG.md) décrit les changements de la version 3.7.0.
Les commandes ci-dessous permettent de vérifier le checkout courant.

Les résultats datés de novembre 2026 sont conservés comme historique de
validation. Ils ne constituent pas une nouvelle validation complète de la
version 3.7.0 ; les contrôles de chaque backend et de chaque plateforme doivent
être reproduits sur le commit publié avant d'en annoncer la réussite.

## Reproduire les vérifications des workflows

Les jobs Linux de tests, de compilation croisée Windows et de publication wiki
utilisent explicitement `ubuntu-26.04`. Ce choix suit la
[migration de `ubuntu-latest`](https://github.com/actions/runner-images/issues/14748)
et évite un changement implicite de version lors d'une prochaine migration.
Python 3.12 est installé avec `actions/setup-python` dans ces trois jobs ;
Node.js 22 et .NET 10 restent sélectionnés explicitement dans le job Linux.
La version de Rust reste celle du canal `stable`.

La validation des fichiers de workflow en local ne prouve pas l'exécution sur
l'image hébergée : les installations apt/vcpkg, la compilation et les tests sur
Ubuntu 26.04 seront confirmés par la prochaine exécution GitHub Actions.

Le contrôle statique peut être reproduit avec `actionlint`. Le fichier
`.github/actionlint.yaml` déclare le label officiel `ubuntu-26.04`, absent de la
liste intégrée d'actionlint 1.7.12. Cette déclaration étend uniquement le linter
et ne transforme pas les jobs en runners auto-hébergés.

Le workflow `.github/workflows/unit-tests.yml` compile Linux et effectue une
compilation croisée Windows (MinGW) depuis Linux. Les profils
Linux utilisent `./config.sh` pour installer les dépendances et préparer CMake. Les tests Windows sont compilés mais ne sont pas
exécutés sous Linux. Les runtimes CUDA/ROCm et les interfaces desktop ne sont
pas activés par ces deux profils ; leur validation reste distincte.

### Linux Release

Installer CMake, Ninja, G++, Lua 5.3, LZ4, Node.js 22, le SDK .NET 10 et
Rust (`rustc`), comme indiqué dans le workflow. Les bridges externes
nécessitent leurs exécutables dans `PATH`. Dans ce profil Ubuntu, `config.sh`
utilise apt/sudo ; il détecte aussi d'autres gestionnaires sur les plateformes
prises en charge. `--skip-system-deps` est réservé aux environnements où
elles sont déjà installées.

```bash
./config.sh --gui NONE --non-interactive --build-dir build_ci_linux \
  --generator Ninja --enable MIMIR_ENABLE_TESTS \
  --enable ENABLE_SCRIPTING_JS --enable ENABLE_SCRIPTING_RUST \
  --enable ENABLE_SCRIPTING_CSHARP \
  --disable ENABLE_VULKAN --disable ENABLE_OPENCL
cmake --build build_ci_linux --parallel 2
ctest --test-dir build_ci_linux --output-on-failure --timeout 120 \
  -LE 'TPU|COLAB|JAX'
```

Le workflow exclut les labels `TPU`, `COLAB` et `JAX` du job CTest Linux
général : leurs dépendances et plateformes optionnelles sont validées
séparément. Pour les exécuter localement, configurer explicitement leur
environnement et sélectionner ces labels sans `-LE`.

### Vérifier quel exécutable est utilisé

CTest utilise la cible `mimir` de son build. Le lanceur `run_mimir.sh` utilise
par défaut `./bin/mimir`, qui peut provenir d'une autre configuration locale.
Pour exécuter le même binaire qu'un build séparé, fixer son chemin :

```bash
MIMIR_EXECUTABLE="$PWD/build_ci_linux/bin/mimir" \
  ./run_mimir.sh --lua scripts/lua/examples/inspect_vae_conv.lua
```

Si le cache active JavaScript/Rust mais que la CLI annonce les bridges absents,
comparer le chemin testé avec `MIMIR_RUNTIME_OUTPUT_DIRECTORY` et les options
`ENABLE_SCRIPTING_*` du cache. Un exécutable copié plus récemment depuis un
autre profil peut être considéré à jour par le build courant. Pour le profil
ci-dessus, supprimer seulement cet artefact généré puis rééditer ses liens :

```bash
cmake -E rm -f build_ci_linux/bin/mimir
cmake --build build_ci_linux --target mimir --parallel 2
ctest --test-dir build_ci_linux --output-on-failure --timeout 120 -LE 'TPU|COLAB|JAX'
```

Adapter le chemin si `MIMIR_RUNTIME_OUTPUT_DIRECTORY` a été personnalisé.
Cette procédure conserve les sources, paramètres et checkpoints.

### Windows depuis Linux

Installer MinGW-w64 et les dépendances `lua` et `lz4` du triplet vcpkg
`x64-mingw-dynamic`. Définir `VCPKG_ROOT` vers l’installation vcpkg.

```bash
./config.sh --gui NONE --non-interactive --build-dir build_ci_windows \
  --generator Ninja --enable MIMIR_ENABLE_TESTS \
  --disable ENABLE_SCRIPTING_JS --disable ENABLE_SCRIPTING_RUST \
  --disable ENABLE_SCRIPTING_CSHARP \
  --disable ENABLE_VULKAN --disable ENABLE_OPENCL --disable ENABLE_FFMPEG \
  --cmake-arg -DCMAKE_SYSTEM_NAME=Windows \
  --cmake-arg -DCMAKE_C_COMPILER=x86_64-w64-mingw32-gcc \
  --cmake-arg -DCMAKE_CXX_COMPILER=x86_64-w64-mingw32-g++ \
  --cmake-arg -DCMAKE_RC_COMPILER=x86_64-w64-mingw32-windres \
  --cmake-arg "-DCMAKE_TOOLCHAIN_FILE=$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" \
  --cmake-arg -DVCPKG_TARGET_TRIPLET=x64-mingw-dynamic \
  --cmake-arg -DVCPKG_APPLOCAL_DEPS=OFF
cmake --build build_ci_windows --parallel 2
```

Les bridges synchrones JavaScript/Rust utilisent un transport POSIX et restent
désactivés dans ce profil Windows. Le bridge C# est compilé ; ses tests peuvent
être ignorés si l'interpréteur externe n'est pas détecté.

Vérifier la présence de `build_ci_windows/bin/mimir.exe` et de
`build_ci_windows/Tests/BridgeTest.API.exe`. Ces fichiers prouvent la compilation
croisée, pas leur exécution sur un Windows réel.

## Documentation et notebooks

```bash
python3 scripts/python/tools/verify_docs.py
./scripts/bash/tools/verify_api_sync.sh
python3 -m unittest discover -s scripts/python/tests -p 'test_colab*.py'
python3 scripts/python/tests/test_config_cli.py
```

Les tests Colab distinguent les vérifications statiques de notebook et les tests
nécessitant une exécution native, un GPU ou les dépendances externes. Un test
ignoré n’est pas une preuve d’exécution sur le matériel concerné.

## Vulkan/OpenCL et autres configurations

Un profil supplémentaire avec `ENABLE_VULKAN=ON`, `ENABLE_OPENCL=ON` et
`MIMIR_ENABLE_TESTS=ON` vérifie la compilation des kernels portables et expose
les tests GPU CTest. Un backend sans périphérique disponible peut être ignoré
avec le code CTest 77. Une exécution Vulkan sur un périphérique logiciel ne
prouve pas des performances sur GPU physique.

CUDA requiert un toolkit et une compilation `ENABLE_CUDA=ON`. Une compilation
CPU ou Vulkan/OpenCL ne valide pas le code CUDA. Les backends Qt/GTK/SFML/Web
nécessitent aussi leurs dépendances et leurs tests d’interface propres.

## Publication

Les profils doivent être vérifiés sur le contenu final du commit. Ne pas
annoncer que GitHub Actions est vert avant la fin des jobs distants : les
réseaux, versions des runners, packages et permissions du wiki restent externes
au test local. Le workflow du wiki sérialise les publications de `main` et
`develop` vers le dépôt wiki commun.

Les journaux de validation sont conservés hors des sources ; les données,
checkpoints, builds et le hub local non suivi ne font pas partie de la release.

## Résultats locaux du 12 novembre 2026

La configuration Linux Release a compilé le noyau, l'application et tous les
exécutables de tests, avec OpenMP/SIMD, SFML, FFmpeg, Vulkan/OpenCL et les
bridges JavaScript/Rust/C# activés. La suite CTest complète a ensuite été
exécutée avec deux processus, un thread OpenMP par défaut et ROCm désactivé.

| Contrôle | Résultat |
| --- | --- |
| CTest complet | 198 tests enregistrés : 194 réussis, 4 ignorés, aucun échec ; 150,22 secondes au dernier passage. |
| Lecteur et entraînement | Préchargement borné, RGB, symlinks, annotations et comparaison des checkpoints synchrone/anticipé réussis. |
| Bridges | Commandes CLI et parité native JavaScript/Rust réussies ; C# compilé, sous-test externe ignoré faute de `dotnet-script`/`csi`. |
| Vulkan/OpenCL | Opérations natives, gradients, calibration et contrôles des buffers exécutés ; aucun gain de performance GPU déduit de ce passage. |
| Viz | Tests automatisés de rendu et d'événements exécutés avec l'affichage local SFML ; pas de validation manuelle du bureau. |
| CLI de configuration | 3 tests Python réussis. |
| Documentation et IDE | Liens locaux, synchronisation API/EmmyLua et génération des helpers vérifiés. |

Les quatre tests ignorés sont `RuntimeTest.TPUReconstructionLoss`,
`RuntimeTest.TpuModelTrain`, `RuntimeTest.CUDAPointwiseFusion` et
`RuntimeTest.ROCMPointwiseFusion`. CUDA/ROCm ne sont pas compilés dans ce
profil et aucun TPU physique n'est disponible. Les références Python/JAX
optionnelles ne sont pas enregistrées dans cette configuration. Le résultat
ne valide pas Windows natif ni les workflows GitHub Actions distants.

Le premier passage avait relevé quatre échecs CLI JavaScript/Rust :
`bin/mimir` provenait d'une configuration sans ces bridges, alors que le
noyau et les objets du build courant les activaient. La réédition des liens
de l'exécutable a rétabli les options attendues, puis les 198 tests ont été
relancés. Aucun changement de formule ou d'API n'a été nécessaire pour
corriger cet artefact local.

Les tests utilisent des sockets locaux, des pseudo-terminaux pour l'émulation
FPGA et l'affichage SFML. Ils ont été exécutés hors sandbox des outils, avec
la commande suivante depuis le build à la racine :

```bash
MIMIR_DISABLE_ROCM=1 MIMIR_DISABLE_CUDA=1 MIMIR_TPU=0 \
  OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 \
  RUSTICL_ENABLE=radeonsi CARGO_NET_OFFLINE=true \
  ctest --test-dir . --output-on-failure --parallel 2 \
    --output-junit outputs/ctest/develop-20261112/ctest-final.xml
```

`RUSTICL_ENABLE=radeonsi` correspond au pilote Mesa AMD local ; l'adapter au
périphérique utilisé. Les journaux complets, l'inventaire et les empreintes
des sources sont conservés localement dans
`outputs/ctest/develop-20261112/`. Les exécutables CTest et les fichiers de
build générés sont exclus du commit, ainsi que les exports d'entraînement.


## Résultats locaux du 22 octobre 2026

Ce tableau conserve les preuves datées de cette validation ; ses nombres de
tests, de pages et de fichiers ne sont pas l'inventaire du checkout actuel.
Pour refaire l'inventaire, exécuter les commandes de vérification ci-dessus
et `ctest --test-dir build -N` dans la configuration concernée.

| Profil ou contrôle | Résultat |
| --- | --- |
| Linux Release, C++/Lua et bridges JS/C#/Rust | Compilation réussie ; 108 tests CTest, aucun échec, 4 ignorés. |
| Windows x86-64 MinGW/vcpkg | Compilation réussie ; `mimir.exe` et 95 exécutables de tests produits. Exécution Windows non réalisée localement. |
| Linux Vulkan/OpenCL | Compilation réussie ; 114 tests CTest, aucun échec, 7 ignorés. |
| Qt 6 | `mimir`, hôte desktop et cibles de diagnostics compilés ; 3 tests ciblés réussis. Pas de validation interactive du bureau. |
| CLI `config.sh` | 3 tests réussis, syntaxe Bash et options de configuration contrôlées. |
| Notebooks Colab | 27 tests Python, aucun échec, 3 ignorés ; archive embarquée de 541 fichiers synchronisée. |
| Documentation et API | 100 pages actives et 623 liens locaux vérifiés ; 106 fonctions et 13 modules Lua synchronisés. |
| GitHub workflows | YAML et actionlint valides ; génération du wiki exécutée hors ligne sans push. |

Les périphériques utilisés pour les tests Vulkan/OpenCL sont logiciels
(llvmpipe/Lavapipe). La parité numérique et l’exécution des kernels portables ont
été contrôlées ; aucune accélération sur GPU physique n’est déduite de ces tests.
Les tests ignorés concernent notamment TPU, événements graphiques sans affichage
et certains parcours d’optimizer/perte non disponibles sur ces périphériques.
CUDA n’a pas été compilé faute de `nvcc`. Le profil MSVC du workflow doit encore
être exécuté sur son runner Windows ; les vérifications locales ne remplacent
pas son résultat.

Les compilations locales ont utilisé `./config.sh --skip-system-deps` car les
dépendances étaient déjà installées et sudo nécessitait une authentification.
Les workflows Linux utilisent `./config.sh` avec l’installation des dépendances
activée. L’installation apt a également été vérifiée par les tests du script,
sans mutation système dans les tests.


### Régression MSVC du texte OpenCL embarqué

Le premier job Windows natif de la release a détecté que le préprocesseur MSVC
interprétait des directives contenues dans une chaîne brute OpenCL d’une section
conditionnelle désactivée. Le générateur émet désormais des fragments ordinaires
de 2 Kio, reconstruits dans un stockage stable ; les kernels ne changent pas.
`RuntimeTest.EmbeddedShaderSource` compile ce stockage même sans SDK OpenCL et
compare tous ses octets au fichier `reference.cl`. Les échappements octaux
conservent également les caractères UTF-8 des commentaires et restent indépendants
de la page de codes du compilateur Windows.


Le contrôle du premier job Linux a également détecté cinq sorties de compilation
FPGA présentes dans l’ancienne archive Colab mais absentes du dépôt Git. Les
snapshots embarqués ne contiennent plus ces sorties locales (`.bit`, `.svf` et
netlists générées) ; les sources FPGA versionnées restent disponibles. Le test
vérifie chaque fichier de l’archive contre le checkout, ce qui permet aussi de
régénérer le snapshot depuis un clone propre.


Le job MSVC suivant a permis de corriger la forme GNU `__restrict__` dans le
calcul spectral : le qualificatif est maintenant choisi selon le compilateur.
Le contrôle MSVC initial compile aussi cette unité sans dépendances GPU. Les
tests de pertes de reconstruction sont relancés sur le parcours CPU.

La compilation native a également révélé les appels POSIX `popen`/`pclose`
dans les métadonnées Git des checkpoints. Sous Windows, cette lecture utilise
maintenant `_popen`/`_pclose` et redirige les erreurs vers `NUL` ; Linux conserve
les appels POSIX et `/dev/null`.

### Exécution des tests MSVC

Une fois la compilation native réussie, les tests Windows ont révélé une erreur
réelle de conversion FP16 logicielle : l'exposant non signé transformait le zéro
et les petites valeurs en infinis. Le fallback traite désormais les zéros signés,
les sous-normaux, les infinis/NaN et l'arrondi au plus proche pair. Le nouveau test
`RuntimeTest.SoftwareFP16` vérifie le chemin logiciel sur toutes les valeurs
FP16 finies, même lorsque le compilateur active F16C.

L'affichage htop ignore aussi un descripteur négatif plutôt que de déclencher le
gestionnaire de paramètre invalide du CRT Windows. Les fixtures ferment leur
fichier CSV avant suppression, utilisent des chemins compatibles Windows et
comparent les chemins comme objets `filesystem`. La fixture de masquage emploie
une cible asymétrique afin de ne pas dépendre du générateur aléatoire de la
bibliothèque standard. La fixture de calibration mesure un délai actif borné ;
elle ne dépend plus de la granularité de `sleep_for` sous Windows.

### Téléchargement Lua pour la compilation croisée

Le job MinGW prépare un overlay du port Lua via
`scripts/python/ci/prepare_vcpkg_lua_mirror.py`. L'archive est cherchée d'abord sur le
[miroir officiel PUC-Rio](https://www.lua.org/mirrors.html), puis sur lua.org.
Le SHA-512, la version, les patches et les fichiers CMake du port vcpkg restent
identiques. Le helper refuse une déclaration de téléchargement inattendue ou
sans hash explicite. Il ne désactive ni TLS ni la vérification d'intégrité.
Cela traite l'échec de téléchargement `curl 35 / SSL connect error` observé
dans le job `linux-cross-windows`, avant le démarrage de la compilation native.
La réussite complète du job reste à vérifier sur le runner GitHub.
