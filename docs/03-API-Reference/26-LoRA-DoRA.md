# Adaptateurs LoRA et DoRA

Mímir peut créer, entraîner, sauvegarder et charger des adaptateurs natifs sur
un modèle déjà construit et initialisé. Les poids du modèle de base et ses
biais restent fixes ; l'optimiseur met à jour les facteurs de l'adaptateur.
Le calcul et la sérialisation utilisent les composants C++ de Mímir.

## Choisir une méthode

Pour une matrice de base `W0[out, in]`, LoRA apprend `A[rank, in]` et
`B[out, rank]`. La matrice effective est `W0 + (alpha / rank) * B * A`.
`A` est initialisé aléatoirement et `B` à zéro : la création ne change donc
pas la sortie initiale du modèle. La méthode suit
[LoRA, Hu et al.](https://arxiv.org/abs/2106.09685).

DoRA apprend en plus une magnitude par ligne de sortie. La direction
`V = W0 + (alpha / rank) * B * A` est normalisée, puis multipliée par cette
magnitude : `W[row] = magnitude[row] * V[row] / max(norm(V[row]), 1e-12)`.
La magnitude initiale conserve la matrice de base ; la dérivée de la norme
est prise en compte dans le backward. Voir
[DoRA, Liu et al.](https://arxiv.org/abs/2402.09353).

## Cycle Lua

Charger d'abord le checkpoint de base habituel, puis créer l'adaptateur.
Le [cycle d'entraînement](../02-User-Guide/04-Training.md) reste le même :
`zero_grads`, `forward`, `backward`, `optimizer_step`.

```lua
-- Le modèle de base est déjà construit et ses poids sont chargés.
assert(Mimir.Model.create_adapter({
  type = "lora", -- ou "dora"
  rank = 8,
  alpha = 16,
  target_modules = {"q_proj", "v_proj"},
  seed = 42,
}))

local info = assert(Mimir.Model.adapter_info())
print(info.type, info.trainable_params, info.base_params)

-- Entraîner avec forward/backward/optimizer_step, puis :
assert(Mimir.Model.save_adapter("adapters/task.safetensors", {
  save_optimizer = true,
}))

-- Restaurer le modèle de base exact avant de charger un autre adaptateur.
assert(Mimir.Model.unload_adapter())
assert(Mimir.Model.load_adapter("adapters/task.safetensors", {
  load_optimizer = true,
}))
```

L'[exemple complet](../../scripts/lua/examples/lora_dora.lua) entraîne une petite
projection, sauvegarde ses facteurs et les recharge. Il fonctionne sans dataset :

```sh
./bin/mimir --lua scripts/lua/examples/lora_dora.lua lora adapter-lora.safetensors
./bin/mimir --lua scripts/lua/examples/lora_dora.lua dora adapter-dora.safetensors
```

## Outil de création, inspection et fusion

L'[outil `model_adapter.lua`](../../scripts/lua/tools/model_adapter.lua) accepte un
checkpoint de base SafeTensors ou RawFolder. `create` enregistre un adaptateur
initial sans effet sur la prédiction : **cette commande ne l'entraîne pas**.
Utiliser ensuite la boucle Lua décrite ci-dessus pour apprendre ses facteurs.
`info` charge la base et l'adaptateur puis affiche leur description JSON.
`merge` écrit une copie du modèle avec les poids effectifs, sans état optimiseur.

```sh
./bin/mimir --lua scripts/lua/tools/model_adapter.lua -- --action create \
  --base base.safetensors --adapter task.safetensors \
  --type dora --rank 8 --alpha 16 --target-modules q_proj,v_proj

./bin/mimir --lua scripts/lua/tools/model_adapter.lua -- --action info \
  --base base.safetensors --adapter task.safetensors

./bin/mimir --lua scripts/lua/tools/model_adapter.lua -- --action merge \
  --base base.safetensors --adapter task.safetensors --out merged.safetensors
```

| Option | Description |
| --- | --- |
| `--action create\|info\|merge` | Opération obligatoire. |
| `--base CHEMIN` | Checkpoint de base exact ; obligatoire pour les trois actions. Format détecté automatiquement. |
| `--adapter FICHIER` | Sortie de `create`, entrée de `info` et `merge` ; obligatoire. |
| `--type lora\|dora` | Méthode de `create` ; défaut `lora`. |
| `--rank ENTIER` | Rang strictement positif de `create` ; défaut `4`. |
| `--alpha NOMBRE` | Échelle `alpha/rank` de `create` ; défaut `4`. |
| `--seed ENTIER` | Graine d'initialisation de `create` ; défaut `42`. |
| `--target-modules NOM1,NOM2` | Noms exacts ou suffixes, séparés par des virgules ; `create` sélectionne toutes les matrices compatibles si absent. |
| `--out CHEMIN` | Checkpoint fusionné de `merge` ; obligatoire, distinct de la base et de l'adaptateur. |
| `--format safetensors\|raw_folder` | Format de `--out` ; défaut `safetensors`. |
| `--help`, `-h` | Aide complète, sans charger de modèle. |

Les options de création sont réservées à `create`, celles de sortie à `merge`.
L'outil utilise les poids de la base et les facteurs du fichier indiqués ; il
ne les réinitialise pas lors d'une inspection ou d'une fusion.

## Fonctions Lua et options

| Fonction | Résultat et effet |
| --- | --- |
| `create_adapter(options)` | Retourne `true`, ou `false, erreur`. Crée un adaptateur et réinitialise l'optimiseur. |
| `adapter_info()` | Retourne `{active, type, trainable_params, base_params, modules}`, ou `nil, erreur`. |
| `save_adapter(path, options)` | Écrit les facteurs en SafeTensors natif ; `save_optimizer` vaut `false` par défaut. |
| `load_adapter(path, options)` | Vérifie la base puis charge les facteurs ; `load_optimizer` vaut `false` par défaut. |
| `unload_adapter()` | Retire les facteurs, restaure les matrices de base et réinitialise l'optimiseur. |
| `merge_adapter()` | Conserve les matrices effectives dans le modèle, retire les facteurs et réinitialise l'optimiseur. |

`rank` est un entier strictement positif, `alpha` est positif et fini et règle l'échelle de la mise
à jour, et `seed` rend l'initialisation reproductible. Les valeurs par défaut
sont `type="lora"`, `rank=4`, `alpha=4`, `seed=42`.
`target_modules` contient des noms exacts ou des suffixes de noms de layers.
Sans cette option, Mímir sélectionne les matrices compatibles.
Une cible absente ou incompatible est signalée au lieu d'être ignorée.

Les matrices des layers `Linear`, `Embedding`, des convolutions compatibles
et des projections d'attention compactées peuvent être adaptées. Les matrices
d'un layer compacté apparaissent séparément dans `info.modules`.
Les paramètres liés, les préfixes gelés et les géométries incompatibles font
l'objet de vérifications au moment de la création.
Pour un modèle causal dont `lm_head` partage les embeddings, cibler les
projections d'attention ou le propriétaire `causal_lm/token_embedding`.
Le propriétaire adapté est partagé par toutes ses utilisations ; cibler
directement son alias `lm_head` est refusé avec le nom du propriétaire.

## Sauvegarde, chargement et fusion

Un fichier d'adaptateur contient les géométries, les facteurs `A`/`B`, les
magnitudes DoRA et une empreinte SHA-256 du modèle de base. Il ne contient pas
une copie des poids de base. Le chargement exige la même architecture et les
mêmes poids de base ; une base ayant seulement les mêmes dimensions ne suffit
pas. Les contrôles sont effectués avant l'installation de l'adaptateur.

Avec `save_optimizer=true`, les moments et l'état du scheduler sont conservés
pour reprendre l'entraînement avec `load_optimizer=true`. Sans cette option,
le chargement commence avec un nouvel optimiseur. Ces états concernent les
facteurs et magnitudes, pas les poids de base.

Le format est un **adaptateur SafeTensors natif Mímir**. Un conteneur
SafeTensors seul ne garantit pas la compatibilité avec les noms de tenseurs,
mappings et conventions d'un adaptateur PEFT ou d'une autre bibliothèque.
Le chargeur natif ne promet pas cet import générique.

Un checkpoint complet ne peut pas être chargé ou sauvegardé avec un adaptateur
actif. Pour obtenir un modèle autonome destiné à l'inférence, fusionner d'abord :

```lua
assert(Mimir.Model.merge_adapter())
assert(Mimir.Serialization.save("task-merged.safetensors", "safetensors", {
  save_optimizer = false,
}))
```

La fusion remplace la base de l'instance par ses poids adaptés. Conserver le
checkpoint de base d'origine et le fichier d'adaptateur si un retrait ultérieur
est nécessaire. Un checkpoint fusionné se charge ensuite par les
[API de sérialisation habituelles](02-Serialization.md).

## API C++

```cpp
model.createAdapters({{"type", "dora"}, {"rank", 8}, {"alpha", 16.0f},
                      {"target_modules", {"q_proj", "v_proj"}}, {"seed", 42}});
// model.forwardPass(...), backwardPass(...), optimizerStep(...)
std::string error;
if (!model.saveAdapter("task.safetensors", true, &error))
    throw std::runtime_error(error);
model.clearAdapters(false); // restaurer la base ; true fusionnerait les poids
if (!model.loadAdapter("task.safetensors", true, &error))
    throw std::runtime_error(error);
```

Après création, retrait ou fusion, utiliser un nouvel `Optimizer` C++ pour
éviter de réutiliser les moments d'une autre configuration de paramètres.
La couche Lua gère cette réinitialisation pour son optimiseur interne.

## Portée actuelle et vérification

Une instance reçoit un seul ensemble d'adaptateurs à la fois. Le dropout
d'adaptation et l'entraînement distribué sur plusieurs rangs ne sont pas pris
en charge. Les kernels de forward/backward continuent à utiliser les matrices
effectives denses ; leur composition et la projection des gradients sur les
facteurs sont effectuées côté hôte. Les gradients denses et une copie de la
base adaptée sont conservés. Un petit rang réduit le nombre de paramètres
optimisés et la taille du fichier d'adaptateur ; cette version ne garantit pas une réduction de
la mémoire de travail ni du coût de calcul du backward.

Le [test Lua de bout en bout](../../scripts/lua/tests/test_lora_dora.lua) vérifie
les deux méthodes : initialisation sans effet, apprentissage, sauvegarde,
retrait, rechargement, reprise exacte de l'étape suivante et fusion.

Les tests C++ vérifient aussi les gradients par différences finies, les
convolutions et les projections d'attention, les embeddings partagés,
la reprise d'AdamW et le refus atomique des fichiers corrompus :

```sh
ctest --test-dir build --output-on-failure \
  -R '^(ModelTest\.(LowRankAdapters|AdapterTargets)|LuaTest\.LowRankAdapters)$'
```

La validation effectuée pour cet ajout utilise le runtime CPU. Elle ne
constitue pas une mesure de qualité sur un dataset réel ni une validation
matérielle des backends GPU et firmware.
