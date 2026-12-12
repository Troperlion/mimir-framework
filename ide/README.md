# Helpers IDE Mímir

Tous les stubs et helpers sont centralisés ici. Ils décrivent l'API native de
pilotage ; ils ne remplacent pas le moteur. Ne pas exécuter le stub Lua avec
`dofile` : cela remplacerait les fonctions natives par des fonctions vides.

| Langage | Aide | Serveur / éditeurs |
|---|---|---|
| Lua | `lua/mimir-api.lua` : EmmyLua, signatures, types et documentation | LuaLS, VS Code/VSCodium, Neovim, Emacs, Sublime ; EmmyLua pour JetBrains |
| JavaScript | `javascript/mimir.d.ts` : namespaces, arguments, primitives, retours bruts | TypeScript Language Service, VS Code/VSCodium, WebStorm, Neovim, Emacs, Sublime |
| C# | [SDK et façade générée](csharp/README.md), namespaces et retours Lua complets | SDK .NET 8+, Rider, Visual Studio, service de langage C# |
| Rust | `rust/` : crate std-only, `Value`, `Result`, méthodes des namespaces | rust-analyzer, RustRover/IntelliJ Rust, VS Code/VSCodium, Neovim, Emacs |
| REST | [OpenAPI](rest/openapi.json) et [requêtes HTTP](rest/mimir.http) couvrant chaque fonction | Client HTTP JetBrains, outils OpenAPI et éditeurs HTTP |
| Annotor | `vscode-annotor/` : aperçu d’images, squelettes et annotations dans un onglet | VS Code / VSCodium, [installation locale](vscode-annotor/README.md) |
| MPK | `vscode-mpk/` : extension, schéma et snippets existants | VS Code/VSCodium |

Les fichiers `.luarc.json`, `.vscode/settings.json` et `jsconfig.json` à la racine
référencent ces dossiers. Les recommandations VS Code sont dans
`.vscode/extensions.json`. Les presets versionnés sont sous `vscode/` : copier
les clés utiles dans `.vscode/` si ce dossier est absent ou ignoré par Git.
Les paramètres existants de l'utilisateur sont conservés.

## Configuration par `config.sh`

La configuration de compilation prépare aussi les aides IDE (Python 3.9+).
En lançant `./config.sh` dans un terminal, le tableau propose cinq cases IDE à
la suite des options de compilation : VS Code/VSCodium, JetBrains, Neovim,
Emacs et Sublime Text. Utiliser les flèches et Espace pour choisir les
configurations à préparer. Elles sont toutes présélectionnées par défaut ;
`--ide` et `--no-ide` règlent cette présélection. Sans `whiptail`, le tableau
texte propose de saisir la liste des IDE.

Pour préparer uniquement l’espace de travail, sans CMake ni installation :

```sh
./config.sh --ide-only --ide all
./config.sh --ide-only --ide vscode,jetbrains --build-dir build-debug
```

`--ide` accepte `all` (défaut), `none`, ou une liste de `vscode`, `jetbrains`,
`neovim`, `emacs`, `sublime`. `vscodium`, `clion`, `idea` et `jetbrain` sont
également acceptés. `--ide none` ou `--no-ide` présélectionne aucun IDE ; sans
menu interactif, cette étape est désactivée. `--non-interactive` applique
directement la liste fournie.
Une configuration de compilation normale active aussi
`CMAKE_EXPORT_COMPILE_COMMANDS` ; la base C++ est produite par CMake avec les
[générateurs Makefiles ou Ninja](https://www.jetbrains.com/help/clion/compilation-database.html).
`--ide-only` référence cette base mais ne la génère pas.

Les réglages JSON/JSONC existants, leurs commentaires et les tâches personnelles
sont conservés. Une nouvelle exécution complète les clés manquantes et met à jour
les chemins précédemment générés tant qu’ils n’ont pas été personnalisés.
Les fichiers texte personnels comme `.clangd` sont conservés avec un message.
Les configurations locales et leur suivi sont dans `.mimir/ide/`.
Aucun plugin ni serveur de langage n’est installé automatiquement.

- **VS Code / VSCodium** : ouvrir `Mimir.code-workspace` ou le dossier racine.
  Les recommandations et tâches « Mímir » sont ajoutées à `.vscode/`.
- **JetBrains / CLion / IDEA / WebStorm** : les bibliothèques Lua/JavaScript et
  les configurations d’exécution sont dans `.idea/`. Les modules `.idea/*.iml`
  existants sont raccordés aux bibliothèques. Installer EmmyLua pour Lua ; si le
  projet n’a pas de module, rattacher `Mimir Lua` dans Structure du projet.
  CLion utilise le projet CMake ; attacher `ide/rust/Cargo.toml` dans un IDE Rust.
  Les tâches communes nécessitent le plugin Shell Script et Python.
- **Neovim** : charger explicitement `:luafile .mimir/ide/neovim.lua`.
- **Emacs** : charger explicitement `.mimir/ide/emacs.el` avec `M-x load-file`.
- **Sublime Text** : ouvrir `Mimir.sublime-project` ; installer LSP et ses clients.

Les configurations partagent les mêmes outils, également utilisables en terminal :

```sh
python3 scripts/python/tools/ide_tool.py build
python3 scripts/python/tools/ide_tool.py check-api
python3 scripts/python/tools/ide_tool.py generate-api
python3 scripts/python/tools/ide_tool.py annotor
python3 scripts/python/tools/ide_tool.py package-vscode
python3 scripts/python/tools/ide_tool.py install-vscode
```

La génération/vérification utilise le binaire natif compilé (cache CMake puis
`build/bin` et `bin`), sans exécuter les stubs. Annotor démarre sur
`http://127.0.0.1:8080` et nécessite PHP ; arrêter avec Ctrl+C.
L’empaquetage des extensions MPK et Annotor fonctionne hors ligne. Leur
installation ne se produit que lorsque `install-vscode` est lancé explicitement.
Les icônes restent configurables séparément dans `vscode-mimir-icons/`.

## Formater le C/C++ avec Prettier

Le projet utilise **Prettier - Code formatter** (`esbenp.prettier-vscode`) pour
le C/C++. Comme Prettier ne fournit pas de parseur C/C++ natif,
[l'adaptateur local](../scripts/js/tools/prettier-plugin-cpp.cjs) délègue ces
fichiers à `clang-format`. La même configuration est utilisée dans VS Code
et en ligne de commande.

Depuis la racine du dépôt, installer la version verrouillée de Prettier :

```sh
npm ci
./config.sh --ide-only --ide vscode
npm run format:cpp
npm run format:cpp:check
npm run test:format:cpp
```

Les presets activent Prettier et le formatage à la sauvegarde pour les langages
`c` et `cpp`. Le générateur conserve les choix personnels déjà définis : si un
autre formateur est sélectionné localement, choisir **Prettier - Code formatter**
dans « Format Document With… » pour ces langages. L'extension découvre
[le plugin déclaré dans la configuration](../.prettierrc.json) et utilise
`./node_modules/prettier`.

L'adaptateur cherche `clang-format` dans `PATH`, les commandes versionnées de
14 à 23, puis le binaire fourni par l'extension Microsoft C/C++ installée.
`CLANG_FORMAT` ou l'option Prettier `clangFormatExecutable` permettent de choisir
explicitement l'exécutable. Aucun chemin propre à une machine n'est enregistré
dans les presets. Le résultat dépend de la version de `clang-format` ; le
formatage initial a été réalisé avec la version 23.1.1.

Le [style C/C++](../.clang-format) impose quatre espaces et une limite de
100 colonnes. Il conserve l'ordre des inclusions, le contenu des chaînes et les
commentaires. La commande CLI sélectionne les sources du projet et exclut les
données, checkpoints, bibliothèques tierces et produits de compilation selon
[les exclusions Prettier](../.prettierignore). Pour cibler un fichier :

```sh
npm run format:cpp -- src/Model.cpp
npm run format:cpp:check -- src/Model.cpp
```

## Installer dans un éditeur

Pour JavaScript, [nn.d.ts](javascript/nn.d.ts) décrit `Mimir.nn` et l’alias
`nn` : modules appelables, couches, construction et export MPK. Le fichier
généré `mimir.d.ts` le référence ; les API natives `Model.create_from_graph`
et `Serialization.export_mpk` sont générées depuis le registre commun.

- **VS Code / VSCodium** : ouvrir la racine du dépôt, installer les extensions
  recommandées. LuaLS et JavaScript découvrent les fichiers de configuration ;
  rust-analyzer charge `ide/rust/Cargo.toml`. Pour l'extension MPK, voir
  [son installation](vscode-mpk/README.md).
- **JetBrains** : ajouter `ide/lua` aux bibliothèques EmmyLua ; le service
  TypeScript utilise les déclarations incluses par `jsconfig.json`. Pour Rust,
  attacher `ide/rust/Cargo.toml`. Aucun plugin JetBrains propriétaire n'est fourni.
- **Neovim 0.11+** : installer les trois serveurs de langage puis charger
  `neovim/mimir.lua`. Ce fichier utilise les API LSP intégrées.
- **Emacs / Eglot** : installer les serveurs et les modes de langage, charger
  `emacs/mimir.el`, puis lancer `M-x eglot` dans le projet.
- **Sublime Text / LSP** : ouvrir `Mimir.sublime-project` avec les clients
  Lua, TypeScript et Rust installés. La découverte Lua/JS utilise les fichiers
  de configuration à la racine. Pour Rust, ouvrir aussi le projet Cargo sous
  `ide/rust` si le client ne découvre pas les crates imbriquées.

Les configurations sont fournies et contrôlées syntaxiquement ; l'interface de
chaque éditeur n'est pas testée automatiquement.

## Scripts Rust et analyse statique

Le CLI accepte des instructions Rust ou un fichier complet avec `fn main` et
injecte le module `mimir`. Les namespaces s'utilisent par exemple ainsi :

```rust
let cfg = Architectures::default_config(&["basic_mlp".into()])?;
Model::create(&["basic_mlp".into(), cfg])?;
```

Les arguments sont une liste de `Value`, les résultats un `Result<Value>`.
`Value::Null` permet de sauter un argument optionnel. La méthode générique
`mimir::call("Model.forward", &args)` expose aussi les futures fonctions du
registre. Les fermetures des builders possèdent `.call()` et `.results()`.

Un fragment d'instructions seul n'est pas une unité de compilation pour
rust-analyzer. Utiliser le [fichier complet d'exemple](rust/example.rs) pour
l'analyse statique, ou créer un projet Cargo dépendant de `mimir-ide` par chemin :

```toml
[dependencies]
mimir-ide = { path = "../mimir/ide/rust" }
```

Dans ce projet, `use mimir_ide as mimir;` permet de vérifier le code ; son
exécution native doit passer par le bridge Mímir. La crate ne télécharge aucune
dépendance. L'exemple contenant son module local s'exécute aussi directement :
`./bin/mimir --rust ide/rust/example.rs`. Les crates avec attributs initiaux
`#![...]` peuvent importer le SDK injecté par `use mimir::*;`.

## Régénération et contrôle

Depuis la racine, avec un binaire à jour :

```sh
python3 scripts/python/tools/generate_ide_helpers.py
python3 scripts/python/tools/generate_ide_helpers.py --check
bash scripts/bash/tools/verify_api_sync.sh
cargo check --offline --all-targets --manifest-path ide/rust/Cargo.toml
dotnet build ide/csharp/Mimir.csproj --configfile ide/csharp/NuGet.Config
```

Le générateur interroge le registre Lua réel, y compris les closures dynamiques
`Layers`. Il conserve les annotations Lua écrites à la main, ajoute les fonctions
manquantes et génère les déclarations JS, les méthodes Rust avec leurs retours
bruts, le SDK C#, les descriptions REST et `api-manifest.json`. Les champs de configuration extensibles et certains retours
JS conservent un type ouvert ; les déclarations ne prétendent pas décrire une
structure plus stricte que l'API native.

Les déclarations JavaScript de sérialisation incluent les formats, dont `onnx`,
et les champs `SaveOptions` / `LoadOptions` issus des annotations Lua. Le
manifest et les méthodes Rust sont régénérés depuis le registre natif compilé.
Les modules Lua applicatifs, comme `pipeline.lua`, ne deviennent pas des modules
JavaScript/Rust/C# : les bridges partagent l’API C++ de pilotage.

Le [contrat commun](../docs/03-API-Reference/27-Bridge-Parity.md) détaille les
arguments optionnels, les résultats multiples, les valeurs spéciales et
l'exécution du serveur REST. Les stubs Lua et TypeScript servent à l'analyse
statique ; les clients Rust et C# générés effectuent les appels natifs réels.
