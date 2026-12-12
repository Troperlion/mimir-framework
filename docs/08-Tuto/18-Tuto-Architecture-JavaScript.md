# Composer une architecture en JavaScript et l’exporter en MPK

Ce tutoriel construit un modèle dans le script avec `nn.Module`, exécute un
pas d’apprentissage natif et recharge son architecture MPK avec ses poids.
Il utilise des vecteurs synthétiques et ne nécessite aucun dataset.

## Prérequis et premier lancement

Utilisez un binaire Mímir compilé avec `ENABLE_SCRIPTING_JS=ON` sur une
plateforme POSIX, ainsi que Node.js compatible avec `--import`. Le bridge est
validé avec Node.js 22.22.1. Pour choisir le profil de compilation, consultez
[l’installation](../01-Getting-Started/02-Installation.md).

Depuis la racine du dépôt, lancez l’[exemple fourni](../../scripts/js/examples/js_architecture.js) :

```bash
./run_mimir.sh --js scripts/js/examples/js_architecture.js -- /tmp/prototype.mpk
```

Le script produit trois fichiers et affiche une prédiction à deux valeurs :

| Fichier | Contenu |
| --- | --- |
| `/tmp/prototype.mpk` | Architecture MPK source. |
| `/tmp/prototype.mpk.bin` | Même architecture compilée en conteneur MPK binaire. |
| `/tmp/prototype.mpk.safetensors` | Poids et métadonnées du checkpoint natif. |

Le lanceur accepte `MIMIR_EXECUTABLE=/chemin/vers/mimir` pour sélectionner un
binaire issu d’un autre répertoire de compilation. Mímir injecte `nn`,
`Mimir`, `Model`, `Serialization` et `arg` dans le script ; `arg[1]` est le
premier argument après le chemin du script et le séparateur `--`.

## Définir un module et entraîner ses paramètres

Enregistrez ce script dans `/tmp/prototype.js` :

```js
class Network extends nn.Module {
  constructor() {
    super();
    this.hidden = new nn.Linear(3, 8);
    this.activation = new nn.ReLU();
    this.output = new nn.Linear(8, 2);
  }

  forward(x) {
    return this.output(this.activation(this.hidden(x)));
  }
}

const net = new Network().build({
  input_shape: [3], name: 'prototype', seed: 42
});
const input = new Float32Array([1, 2, 3]);

net.train();
net.zeroGrad();
const prediction = net(input);
net.backward([prediction[0] - 1, prediction[1] + 1]);
net.step(0.001, 'adamw');

net.eval();
console.log(net(input));

const archive = arg[1] || '/tmp/prototype.mpk';
net.exportMPK(archive, { compile: true, name: 'Prototype JS' });
net.save(archive + '.safetensors');

Model.create(archive + '.bin');
Model.allocate_params();
Serialization.load(archive + '.safetensors');
console.log(Model.forward(input, false));
```

```bash
./run_mimir.sh --js /tmp/prototype.js -- /tmp/prototype.mpk
```

Les deux prédictions affichées doivent être identiques après rechargement.
Le gradient fourni à `backward` correspond à la perte
`0.5 * ((prediction[0] - 1) ** 2 + (prediction[1] + 1) ** 2)`.
Le script calcule ce gradient de sortie ; Mímir propage ensuite les gradients
dans les couches et met à jour leurs paramètres. Un seul pas sur cet exemple
valide le cycle technique, sans établir la qualité d’un modèle entraîné.

`zeroGrad()` se place avant le forward d’entraînement. `train()` et `eval()`
choisissent le mode des prochains appels ; les appels numériques à `net(...)`
et à `net.forward(...)` exécutent le modèle natif après `build()`.

## Utiliser Sequential et les branches

Pour une succession de couches, la construction s’écrit :

```js
const net = new nn.Sequential(
  new nn.Linear(3, 8),
  new nn.ReLU(),
  new nn.Linear(8, 2)
).build({ input_shape: [3], seed: 42 });
```

Les connexions se composent dans `forward` avec les opérations symboliques :

```js
class Residual extends nn.Module {
  constructor() {
    super();
    this.projection = new nn.Linear(3, 3);
    this.activation = new nn.Tanh();
  }

  forward(x) {
    return this.activation(this.projection(x)).add(x);
  }
}

const residual = new Residual().build({ input_shape: [3] });
console.log(residual([1, 2, 3]));
```

Les tenseurs symboliques disposent de `.add`, `.mul`, `.reshape` et `.view`.
`nn.cat(inputs, axis)` construit une concaténation prise en charge ;
`nn.ModuleList` conserve une liste de sous-modules à parcourir dans `forward`.
L’arithmétique JavaScript `x + y` ne décrit pas une addition de tenseurs.

## Cycle de construction et appels natifs

```text
Objets JS et forward symbolique
  → Model.create_from_graph(descriptor)
  → ScriptedGraphModel : validation des formes, couches et connexions
  → allocation et initialisation des paramètres natifs
  → forward / backward / optimiseur du moteur Mímir
```

`build()` trace une fois `forward`. Les boucles et conditions JS sont évaluées
à ce moment ; le graphe résultant reste fixe pendant l’exécution numérique.
Un descripteur invalide est refusé avant remplacement du modèle courant.

| Appel JS | Fonctionnement |
| --- | --- |
| `net.toGraph({input_shape: [3]})` | Retourne le descripteur sans remplacer le modèle natif. |
| `net.build({input_shape: [3], init: 'xavier', seed: 42})` | Construit, alloue et initialise le modèle. |
| `net.build({input_shape: [3], allocate: false})` | Construit seulement l’architecture ; l’export MPK est déjà possible. |
| `net.allocate({init: 'xavier', seed: 42})` | Termine une allocation différée. |
| `net.build({input_shape: [3], init: false})` | Construit et alloue ; les poids peuvent ensuite être chargés. |
| `net.exportMPK(path, options)` | Appelle `Mimir.Serialization.export_mpk(path, options)`. |
| `net.save(path, format, options)` | Appelle la sérialisation native des poids. |

## Exporter et recharger l’architecture

`compile: true` écrit `<path>.bin` en plus du fichier `.mpk`.
`compile: '/tmp/other.mpk.bin'` choisit un chemin binaire différent.
`name`, `author` et `description` renseignent les métadonnées du package.

Le MPK transporte la description d’architecture. Il ne contient pas les poids
appris ni l’état de l’optimiseur. `Model.create(path)` accepte la source `.mpk`
et le binaire `.mpk.bin`, puis `Model.allocate_params()` réserve les poids avant
`Serialization.load(...)`. Le rechargement peut utiliser le MPK sans le script
JS d’origine, avec les opérateurs validés de `custom_graph`.

Le bridge possède un modèle natif courant. Après `Model.create(...)`, utiliser
les appels `Model.*` sur le modèle restauré ; l’objet JS de l’ancienne instance
refuse les appels devenus obsolètes. Les modules MPK du framework doivent être
accessibles sous `ROOTWORK` lors des exports et lectures.

## Périmètre pris en charge

- La composition `nn` utilise FLOAT32 et des formes fixes, avec une entrée et
  une sortie. Les conditions dépendant des valeurs d’un tenseur ne sont pas tracées.
- Deux appels d’un même sous-module paramétré dans un graphe sont refusés ;
  le partage de poids n’est pas pris en charge par ce composeur.
- `Conv2d` accepte CHW ou NCHW avec batch 1, `groups=1` et une géométrie uniforme
  sur les deux axes. Les opérations élémentaires exigent des formes identiques.
- `Concat` nécessite une concaténation contiguë sans réorganisation des lignes.
  `GELU` utilise l’approximation tanh.

La [référence JavaScript](../03-API-Reference/21-JavaScript-API.md) liste les
couches et méthodes disponibles. Les tests `BridgeTest.JSArchitecture`,
`ModelTest.ScriptedGraph` et `SerializationTest.ArchitectureMPK` couvrent ce
parcours, les gradients et les échecs d’export. La validation CPU ne constitue
pas une preuve d’exécution sur chaque backend GPU.

## Étapes suivantes

- [Contrat de définition des architectures](../07-Devs/08-Architecture-Contract.md)
- [Packages MPK et outils associés](../02-User-Guide/15-MPK.md)
- [Sérialisation et checkpoints](../03-API-Reference/16-Serialization.md)
- [Catalogue des tutoriels](00-INDEX.md)
