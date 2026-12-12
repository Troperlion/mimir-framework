# Bridge JavaScript

Pour un parcours complet de la définition des couches au rechargement du
modèle, suivre le [tutoriel architecture JavaScript et export MPK](../08-Tuto/18-Tuto-Architecture-JavaScript.md).

Le bridge demande un binaire compilé avec `ENABLE_SCRIPTING_JS=ON` sur POSIX.
Il utilise Node.js avec l’option `--import` (validé avec Node.js 22.22.1).
Il expose la surface native enregistrée par le bridge de référence :
`Mimir.Model`, `Architectures`, `Layers`, `Tokenizer`, `Dataset`, `Database`,
`Memory`, `MemoryGuard`, `Allocator`, `Htop`, `Viz`, `Serialization`, `Benchmark`
et les autres fonctions de `Mimir`. Ces fonctions sont découvertes dans le
registre natif et exécutées par leurs callbacks C++, dans un état Lua privé.
L’API objet `Mimir.nn`, propre au bridge JS, compose les graphes de prototypes.
Lua reste une dépendance du moteur.

```sh
./run_mimir.sh --js scripts/js/examples/bridge_smoke.js
```

Chaque appel est synchrone et exécuté immédiatement dans le processus Mímir.
Les sorties et erreurs proviennent des callbacks natifs ; aucun cache de paramètres
ni traitement différé après la fin du script. Le contexte JS conserve modèle,
tokenizer, dataset et moniteur entre exécutions. Le contexte Lua préexistant est
restauré après l'exécution. Chaque exécution lance une nouvelle VM Node.js : les
variables JS et le cache des modules ne persistent pas entre exécutions.
Les exécutions JS, Rust et C# sont sérialisées par un transport natif commun ; l'utilisation
concurrente des singletons Lua/JS depuis plusieurs threads n'est pas supportée.

## Sur cette page

- [Conventions](#conventions)
- [Composer une architecture](#composer-une-architecture-en-javascript)
- [Exporter en MPK](#export-mpk-par-appel-natif)
- [Sérialisation ONNX et import automatique](#sérialisation-onnx)
- [Configuration](#configuration)
- [Transport et limites](#transport-et-limites)
- [Validation](#validation)

## Conventions

- `arg[0]` : chemin du script, puis les arguments utilisateur. En CLI JS,
  `--` placé immédiatement après le chemin est consommé comme séparateur.
- `CONF`, `CONF_PATH`, `CONF_DIR` : configuration injectée par `setSystemConfig`
  ou le mode `--conf` ; valeurs par défaut `{}`, `''`, `''`.
- Aliases historiques : `model`, `architectures`, `tokenizer`, `dataset`, `Memory`,
  `MemoryGuard`, `Allocator`, `htop`, `viz`. Les namespaces sont également exposés
  directement (`Model`, `Tokenizer`, etc.).
- Tableaux JS / tableaux typés : tables natives indexées à partir de 1. Les tableaux
  de sortie JS sont indexés à partir de 0. Les `Buffer` Node sont acceptés comme
  tableaux de bytes. Les `Float32Array` et `Float64Array` préservent leur type
  flottant natif, y compris avec des valeurs entières. Les indices métier transmis explicitement
  (par exemple `Dataset.get(1)`) conservent le contrat Lua.
- Un retour natif : valeur JS ; plusieurs retours : tableau de valeurs ; aucun
  retour : `undefined`. `nil` devient `null`.
- Les erreurs natives levées et les retours `nil, message` / `false, message`
  deviennent des exceptions JS. `fonction.results(...args)` permet de récupérer
  tous les retours bruts, y compris ces tuples d'erreur.
- Les fonctions retournées par les builders (`Database.load(...).cache(...)`)
  restent appelables pendant l'exécution du script.
- Compatibilité JS : `Architectures.create` reste un alias de `Model.create` ;
  `Architectures.dtypes()` conserve les aliases sous forme de tableaux de chaînes.
- `loadScript()` exécute le fichier original, avec son `import.meta.url`, sa
  résolution des imports, son éventuel hashbang et les conventions Node.js
  ESM/CommonJS. Le bridge est préchargé depuis un module temporaire distinct ;
  le répertoire du script peut être en lecture seule.
- `executeScript(code)` utilise un module temporaire à côté de `scriptPath()`
  (ou dans le répertoire courant) pour conserver la résolution relative des imports.
  Pour cette forme inline, le répertoire doit être inscriptible.

```js
const cfg = Mimir.Architectures.default_config('basic_mlp');
Mimir.Model.create('basic_mlp', cfg);
Mimir.Model.allocate_params();
Mimir.Model.init_weights('he', 42);
console.log(Mimir.Model.total_params());

try {
  Mimir.Architectures.default_config('inconnue');
} catch (error) {
  console.error(error.message);
}
```

## Composer une architecture en JavaScript

`Mimir.nn` et son alias `nn` permettent de définir des objets appelables dans
le script. Les calculs, paramètres, gradients et optimiseurs appartiennent au
moteur Mímir. Aucun moteur de calcul JS supplémentaire n’est utilisé.

```js
class Network extends nn.Module {
  constructor() {
    super();
    this.hidden = new nn.Linear(3, 8);
    this.relu = new nn.ReLU();
    this.output = new nn.Linear(8, 2);
  }
  forward(x) {
    return this.output(this.relu(this.hidden(x)));
  }
}

const net = new Network().build({ input_shape: [3], name: 'prototype', seed: 42 });
console.log(net(new Float32Array([1, 2, 3])));
net.exportMPK('/tmp/prototype.mpk', { compile: true });
net.save('/tmp/prototype.safetensors');
```

La composition séquentielle s’écrit aussi :

```js
const net = new nn.Sequential(
  new nn.Linear(3, 8), new nn.ReLU(), new nn.Linear(8, 2)
).build({ input_shape: [3] });
net.zeroGrad();
const prediction = net([1, 2, 3]);
net.backward([prediction[0] - 1, prediction[1]]);
net.step(0.001, 'adamw');
net.eval();
console.log(net([1, 2, 3]));
```

`build` appelle une fois `forward` avec un tenseur symbolique, puis transmet
le graphe à `Model.create_from_graph`. La validation native déduit les nombres
de paramètres et contrôle formes, connexions et opérateurs. L’allocation et
l’initialisation suivent automatiquement (`allocate: false` ou `init: false`
permettent de les différer ; `module.allocate({init: 'xavier', seed: 42})`
termine une allocation différée). Sans `input_shape`, une première couche `Linear`
peut déduire une entrée vectorielle. `toGraph(options)` produit le descripteur
sans créer de modèle natif.

Les modules comprennent `Linear`, `Conv2d`, `Flatten`, `Reshape`, `LayerNorm`,
`RMSNorm`, `ReLU`, `LeakyReLU`, `GELU`, `SiLU`, `Sigmoid`, `Tanh`, `Softmax`,
`LogSoftmax`, `Dropout`, `Identity`, `Add`, `Multiply` et `Concat`. Les tenseurs
symboliques exposent aussi `.add(other)`, `.mul(other)` et `.reshape(...)`.
Le descripteur est contrôlé à nouveau côté natif ; une couche inconnue est
refusée avant remplacement du modèle courant.

La composition `nn` utilise FLOAT32. `Conv2d` accepte CHW ou NCHW avec batch 1,
`groups=1` et des paramètres spatiaux identiques sur les deux axes. `Concat`
requiert une concaténation contiguë sans réorganisation des lignes ; les formes
hors contrat sont refusées. `GELU` utilise l’approximation tanh.

Les formes sont fixes. Les boucles et branches JS se déroulent pendant la
construction ; les conditions dépendant de valeurs numériques d’un tenseur
ne constituent pas du contrôle de flux natif. L’arithmétique JS comme `x + y`
n’est pas tracée : utiliser les opérations `nn`. Les modules paramétrés ne
peuvent pas être réutilisés deux fois dans un même graphe. Le bridge possède
un modèle natif courant : construire ou charger un autre modèle rend les
anciens objets JS inactifs, et leurs appels lèvent une erreur explicite.

## Export MPK par appel natif

`net.exportMPK(path, options)` appelle directement
`Mimir.Serialization.export_mpk(path, options)`. Le chemin source doit finir
par `.mpk`. L’option `compile: true` produit également `<path>.bin` ;
`compile: '/tmp/other.mpk.bin'` choisit le chemin binaire. Les options `name`,
`description` et `author` renseignent le package.

```js
Serialization.export_mpk('/tmp/prototype.mpk', { compile: true, name: 'prototype' });
Model.create('/tmp/prototype.mpk.bin');
Model.allocate_params();
Serialization.load('/tmp/prototype.safetensors');
console.log(Model.forward(new Float32Array([1, 2, 3]), false));
```

MPK contient l’architecture et ses métadonnées ; les poids sont sauvegardés
séparément avec `save`. Les scripts de modules et de compilation MPK du
framework doivent être accessibles sous `ROOTWORK`. Le rechargement du graphe
valide les opérateurs pris en charge par `custom_graph`.

L’exemple complet est [js_architecture.js](../../scripts/js/examples/js_architecture.js) :

```sh
./run_mimir.sh --js scripts/js/examples/js_architecture.js -- /tmp/prototype.mpk
```

## Sérialisation ONNX

Le namespace `Serialization` est celui du moteur natif. `save(path, format, options)`
et `load(path, format, options)` transmettent les formats et options sans conversion
vers une implémentation JavaScript. Le format `"onnx"` exporte un graphe d’inférence ;
`detect_format(path)` renvoie `"ONNX"` pour un fichier `.onnx` et `load(path)` le
reconnaît automatiquement. Les autres formats restent `"safetensors"`,
`"raw_folder"` et `"debug_json"` (ce dernier en écriture seulement).

L’exemple [bridge_onnx.js](../../scripts/js/examples/bridge_onnx.js) construit un
petit graphe compatible, exporte ses poids, les relit et exécute une prédiction :

```sh
./run_mimir.sh --js scripts/js/examples/bridge_onnx.js -- /tmp/model.onnx
```

```js
Serialization.save('/tmp/model.onnx', 'onnx');
Model.create_empty('restored');
Serialization.load('/tmp/model.onnx');
console.log(Model.forward(new Float32Array([1, 2, 3]), false));
```

L’export ONNX reste limité aux graphes séquentiels FLOAT32 de rang 2,
`Linear`/`Gemm`, `ReLU`, `Sigmoid` et `Tanh`, opset 13. Le `basic_mlp` du registre
contient d’autres opérateurs ; sa présence dans le registre ne garantit pas son
export ONNX. Les opérateurs hors de ce périmètre et les options
`save_optimizer: true` / `load_optimizer: true` provoquent une exception native.
Les retours bruts restent accessibles avec `Serialization.save.results(...)`.
Utiliser SafeTensors ou RawFolder pour conserver les états de reprise.
Voir [le contrat de sérialisation](16-Serialization.md#export-onnx).

### Reconstruction automatique à la lecture

`Serialization.load` peut charger sans création préalable d’un modèle.
Le lecteur ONNX reconstruit les opérations et branches prises en charge depuis
le graphe déclaré ; le lecteur SafeTensors utilise les noms, formes et une
configuration d’architecture lorsqu’elle est nécessaire. Le rapport d’import
est accessible via `Model.get_config().import_report`. Les limites du lecteur
sont distinctes de celles de l’export séquentiel ; voir
[la reconstruction des modèles externes](16-Serialization.md#import-automatique-de-modèles-externes).

## Configuration

Le mode `--conf` accepte `js.script` ou `js.scripts`, également dans `run.js` ou
une tâche sélectionnée par `--run`, selon les mêmes conventions de sélection
que les tâches existantes. Les chemins de scripts restent relatifs au répertoire
courant, comme pour Lua.

```json
{"js":{"scripts":[{"script":"scripts/js/examples/bridge_smoke.js","args":["example"]}]}}
```

## Transport et limites

Node.js communique avec le processus C++ via un canal POSIX dédié, distinct de
stdin/stdout/stderr. Les arguments ne passent ni par un shell ni par des variables
d'environnement globales. L'implémentation actuelle cible les plateformes POSIX.

Les helpers IDE sont centralisés dans [ide/javascript](../../ide/javascript/mimir.d.ts) ; voir [la configuration des éditeurs](../../ide/README.md).

Le [transport commun](27-Bridge-Parity.md) conserve les `BigInt` signés 64 bits,
NaN, les infinis, le zéro négatif, les chaînes binaires explicites et les fonctions
natives retournées. Les tables vides deviennent `[]` ; les tables mixtes ou
clairsemées deviennent des `Map`. `MimirBridge.call/results` appelle une méthode
par chemin et `MimirBridge.bytes` construit une chaîne d'octets. Les callbacks JS,
objets cycliques, symboles, `DataView` et userdata ne constituent pas des arguments
supportés. La profondeur des valeurs est limitée à 64.
La parité concerne les API de pilotage natives, pas la bibliothèque standard Lua
ni les modules applicatifs `.lua`. Les appels volumineux ont le coût de copie JSON.

## Validation

Les tests `BridgeTest.API` vérifient les résultats synchrones, les erreurs, les
aliases, les arguments Unicode, la configuration, le tokenizer, les builders et
la conservation des contextes, le forward/backward, les aller-retours RawFolder
et ONNX avec égalité des prédictions natives, le refus des options optimiseur et
opérateurs ONNX non pris en charge sans écraser un fichier existant,
les lectures de dataset RGB/texte/cache, les fichiers en lecture seule et CommonJS.
`BridgeTest.JSConf` vérifie les entrées CLI `js`, `run.js`, `--run`, le séparateur
`--`, l’identité du script et les hashbangs ;
`BridgeTest.JSSmoke` exécute l’exemple existant. Ils ne constituent pas une validation graphique
de tous les backends Viz ni de toutes les architectures.

`BridgeTest.JSArchitecture` couvre les modules objet, `Sequential`, les branches,
le backward et un pas SGD natifs, le refus des graphes invalides, l’allocation
différée et les rechargements MPK source/binaire avec poids SafeTensors. Les
tests natifs `ModelTest.ScriptedGraph` et `SerializationTest.ArchitectureMPK`
vérifient aussi des gradients exacts et la conservation des fichiers lors
d’un échec de compilation MPK.
