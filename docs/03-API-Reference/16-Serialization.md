# `Mimir.Serialization`

Trouver rapidement le contrat API réel et les paramètres utilisables.

**Public concerné :** Développeur et utilisateur intermédiaire/avancé.

> **Prérequis**
>
> Connaître les commandes de base de Mímir.


Source : `src/scriptings/Lua/luaScripting/LuaScripting.cpp` et `src/Serialization/*`.

Cette page définit les options et les limites des lecteurs et writers. Pour
choisir un artefact et suivre le cycle minimal, commencer par
[sauvegarde et chargement](02-Serialization.md).

## Sur cette page

- [Formats](#formats)
- [Types numériques sur disque](#dtype-stockage-sur-disque)
- [Reconstruction de modèles externes](#import-automatique-de-modèles-externes)
- [Export ONNX](#export-onnx)
- [Vérifications ciblées](#vérification-de-limport-externe)

## Formats

- `safetensors` (alias: `st`)
- `raw_folder` (alias: `raw`, `folder`)
- `debug_json` (alias: `debug`, `json`)
- `onnx` (alias: `ONNX`)

Les packages `.mpk` sont gérés séparément par `scripts/lua/modules/mpk.lua` et le
chargeur de modèles. Cette alternative expérimentale, encore partielle pour la
production, décrit une architecture/configuration sans transporter les poids. Voir
[MPK : packages d’architecture](../02-User-Guide/15-MPK.md).

## `export_mpk(path, options?) -> true | (false, err)`

Exporte les couches, connexions et métadonnées du modèle courant en `.mpk`,
sans poids ni état d’entraînement. `options.compile=true` produit aussi
`<path>.bin` ; une chaîne choisit un chemin `.mpk.bin`. Les options `name`,
`author` et `description` renseignent le package. Cet appel natif utilise
les modules MPK sous `ROOTWORK` et est disponible dans tous les bridges.
Les fichiers source et binaire sont préparés et vérifiés avant publication.
L’export ne remplace pas le modèle courant.

En JavaScript, `module.exportMPK(...)` appelle cette fonction. Les graphes
scriptés pris en charge se reconstruisent via `Model.create(path.mpk)` ou
`Model.create(path.mpk.bin)`, puis leurs poids sont chargés séparément. Voir
[l’exemple de composition JS](21-JavaScript-API.md#export-mpk-par-appel-natif).

## `save(path: string, format?: string="safetensors", opts?: table) -> bool | (false, err)`

Options (principales) :

- `save_tokenizer=true`, `save_encoder=true` (bool)
- `save_optimizer=false` (bool) : nécessaire pour restaurer les moments et le
  compteur optimiseur lors d'une reprise complète.
- `include_git_info=true`, `include_checksums=false` (bool)
- `debug_max_values=100` (int) : limite historique du format DebugJSON.
- `training_state` (table) : état de boucle ajouté à `model_config.training_state`.

La table d'options de `save` occupe le **troisième** argument : utilisez
`save(path, "safetensors", options)` ; la forme `save(path, options)` ne la lit pas.

Options DebugJson “enhanced” (v1.4) :

- `include_gradients` (bool)
- `include_optimizer_state` (bool)
- `include_activations` (bool)
- `include_weight_deltas` (bool)
- `max_values_per_tensor` (int)

`custom_metadata` et `save_dataset_info` existent en C++ dans `SaveOptions`, mais
ne sont pas lus par le binding Lua `save`.

## DType (stockage sur disque)

Le `dtype` du modèle participe au choix du dtype des tenseurs lors de
`save()`. Le dtype effectivement utilisé en calcul dépend ensuite du runtime et
de l'opération ; consultez `Architectures.dtypes()` pour les types reconnus.

- Source : `Model.default_dtype` (exposé via `Mimir.Model.dtype()`).
- Valeurs usuelles : `"float16"`, `"bfloat16"`, `"float32"`, `"float64"`.

Règles :

- `save()` (SafeTensors/RawFolder) convertit les tenseurs float du modèle en fonction de `Model.default_dtype`.
- `load()` convertit les tenseurs vers la représentation attendue par le
  modèle et **réapplique** `model_config.dtype` s'il est présent dans les
  métadonnées.

### Conformité SafeTensors

Les fichiers produits suivent le format SafeTensors officiel :

- longueur du header encodée sur 8 octets little-endian ;
- header UTF-8 commençant par `{`, complété uniquement avec des espaces ;
- `__metadata__` est strictement une map chaîne-vers-chaîne. L’option
  `custom_metadata` est validée puis stockée comme chaîne JSON canonique ;
- dtypes canoniques, formes et offsets vérifiés sans overflow ;
- buffer entièrement indexé, contigu, sans trou, chevauchement ou octet final
  non référencé ;
- tenseurs scalaires (`shape=[]`) et vides acceptés.

Le lecteur rejette les anciens fichiers Mímir dont `__metadata__` contient des
nombres ou objets JSON non conformes. Ils doivent être réexportés avec une
version corrigée du writer.

Bon pattern :

- mettre `cfg.dtype` dans la config passée à `Mimir.Model.create(...)`.
- ou appeler `Mimir.Model.dtype("float16")` après `create()` si vous voulez forcer un override.

## `load(path: string, format?: string|"auto", opts?: table) -> bool | (false, err)`

- Si `format` absent : auto-détection.

Options :

- `load_tokenizer=true`, `load_encoder=true`, `load_optimizer=false`
- `strict_mode=true`
- `validate_checksums=true`
- `apply_model_config=true` : applique la configuration enregistrée.
- `mapping_json` (chemin), alias `tensor_mapping_json` : mapping des tenseurs externes.
- `load_layer_metadata` : applique les métadonnées des couches aux graphes préconstruits (défaut : `true`). Pour importer les poids d'un VAE complet dans son décodeur seul, utiliser `false` avec `apply_model_config=false` et construire auparavant le décodeur depuis la configuration du checkpoint. Un graphe vide conserve sa reconstruction automatique depuis les métadonnées disponibles.

`load(path, options)` est accepté si le format est omis ; avec un format explicite,
utilisez le troisième argument. `apply_model_name` et `metadata_only` sont des
options C++ non exposées par ce binding Lua.

Les assets tokenizer/encodeur chargés sont resynchronisés dans le contexte Lua.
La topologie doit rester compatible : le chargement n'est pas une conversion
automatique entre deux architectures. Les scripts de reprise reconstruisent
d'abord la configuration et conservent l'état de boucle approprié au modèle.

RawFolder strict contrôle aussi la couverture de tous les blocs de paramètres,
les doublons et la cohérence forme/dtype/taille des fichiers. Les poids partagés
restent pris en charge. Une erreur de chargement RawFolder ou SafeTensors
restaure l’état du modèle destinataire, y compris ses poids, métadonnées,
tokenizer, encoder et moments d’optimiseur. Le journal de restauration utilise
un fichier temporaire pour les gros buffers ; l’espace temporaire requis peut
donc atteindre leur taille totale. Une impossibilité de créer ou de remplir ce
journal provoque un échec avant modification des paramètres.

Les writers RawFolder et SafeTensors contrôlent les erreurs de flux avant de
publier leur résultat. SafeTensors remplace le fichier final par renommage après
écriture complète, en conservant les permissions d’un fichier existant. Les
liens symboliques de sortie continuent de désigner leur fichier cible. Ces
contrôles ne promettent pas une durabilité complète des renommages lors d’une
coupure électrique.

## `detect_format(path: string) -> string | (nil, err)`

Retourne : `SAFETENSORS`, `RAWFOLDER`, `DEBUGJSON`, `ONNX`.

## `save_enhanced_debug(path: string, opts?: table) -> bool | (false, err)`

Écrit un JSON d’inspection (stats + options avancées).

Depuis v1.3, le dump contient aussi `framework_state` avec un snapshot au moment du dump.
La v1.4 ajoute des sections aux périmètres explicites :

- `metadata` : version du format/framework, date de création, commit Git disponible ;
- `model` : identité, dtype, dimensions et nombre logique de paramètres ;
- `export_metrics` : éléments référencés et uniques, poids partagés, octets runtime
  et octets selon le dtype sérialisé. Ces compteurs excluent explicitement
  tokenizer, encodeur et optimiseur ;
- les statistiques de tenseurs comptent séparément les valeurs finies, zéros,
  `NaN`, `+Inf` et `-Inf`. Les échantillons non finis sont représentés par
  `null` afin que le fichier reste un JSON valide.

Le snapshot `framework_state` expose :

- runtime/backends (`cpu`, `cuda`, `rocm`, `opencl`, `vulkan`) + flags de config,
- capacités CPU (`avx2`, `fma`, `f16c`, `bmi2`),
- état mémoire (`MemoryGuard`, `DynamicTensorAllocator`, `AdvancedRAMManager`),
- registre de layers supportés,
- état modèle (dtype par défaut, params, layers, model_config, etc.).

## Import automatique de modèles externes

`load` peut désormais créer le modèle courant et reconstruire son graphe sans
appel préalable à `Model.create`, sans allocation ni initialisation manuelles :

```lua
local ok, err = Mimir.Serialization.load("model.onnx")
if not ok then error(err) end
local output, forward_err = Mimir.Model.forward({0.25, -0.5, 1.5}, false)
if not output then error(forward_err) end
local config = Mimir.Model.get_config()
print(config.import_report.source)
```

La même entrée accepte `.safetensors`. L’entrée doit correspondre aux dimensions
du modèle. JavaScript, Rust et C# utilisent ce même lecteur natif. En C++, le
lecteur reconstruit directement les couches d’un `Model` vide ou remplace la
topologie existante pour un import externe :

```cpp
Model model;
Mimir::Serialization::LoadOptions options;
options.format = Mimir::Serialization::detect_format(path);
std::string error;
bool ok = Mimir::Serialization::load_checkpoint(model, path, options, &error);
```

Les poids sont convertis en FLOAT32 pour l’exécution native. Un rapport dans
`Model.get_config().import_report` décrit les opérations et l’origine de la
reconstruction. Un échec conserve la topologie, les poids et la configuration
précédents ; un nouveau modèle courant n’est publié qu’après réussite complète.
Les plans d’exécution sont invalidés après un remplacement réussi.

### ONNX : reconstruction du graphe déclaré

ONNX contient les opérations, connexions, attributs et initialiseurs. Le lecteur
traduit ce graphe vers les couches natives, trie ses dépendances et conserve les
branches, au lieu de deviner l’architecture à partir des seuls poids.

Périmètre du lecteur :

- IR 4 à 14, opsets standards 7 à 27, une entrée et une sortie flottantes ;
- `Gemm` avec poids constants, transposition B, alpha/beta et biais constant ;
  `MatMul` avec matrice constante ou deux matrices de rang 2 compatibles ;
- `Add`, `Mul`, `Sub`, `Div` et branches résiduelles. `Add` accepte les broadcasts
  représentables par un suffixe plat ; les autres opérations exigent des formes
  identiques ;
- `Conv` 2D : NCHW, batch fixé à 1, noyau carré OIHW, groupe 1,
  strides/dilations uniformes et padding symétrique explicite ;
- `BatchNormalization` en inférence, `MaxPool`, `AveragePool` sans padding et
  `GlobalAveragePool`, dans les géométries natives prises en charge ;
- `Flatten`, `Reshape` avec forme entière constante, `Transpose` de matrices,
  `Concat` lorsque l’axe correspond à une concaténation plate exacte ;
- `Identity`, `Relu`, `Sigmoid`, `Tanh`, `Abs`, `Exp`, `Sin`, `Cos`, `Softplus`,
  `Softsign`, `LeakyRelu` et `Softmax`/`LogSoftmax` sur le dernier axe ;
- constantes FLOAT/FLOAT16/BFLOAT16/DOUBLE et entiers INT32/INT64 pour les formes.
  Les données externes ONNX peuvent être lues sous le répertoire du modèle,
  avec vérification des plages d’octets et refus des chemins sortants.

Une opération ou un attribut non traduisible est refusé avec le nom du nœud et
son opérateur. Les graphes de contrôle, fonctions locales, opérateurs de domaine
personnalisé, tensors creux et architectures quantifiées ne sont pas pris en
charge. Le lecteur n’invente pas d’opération pour remplacer un opérateur absent.

Le rapport ONNX indique `architecture_source="declared_graph"`, les versions,
les noms/formes d’entrée et sortie et les correspondances nœuds/couches natives.
Référence : [concepts du format ONNX](https://onnx.ai/onnx/intro/concepts.html).

### SafeTensors : détection depuis noms, formes et configuration

SafeTensors stocke des tensors et des métadonnées, sans graphe obligatoire.
Une matrice ne révèle pas à elle seule une activation, un ordre d’exécution ou
une branche. Le lecteur distingue donc une interprétation inférée et un graphe
explicitement déclaré, sans prétendre retrouver les opérations absentes du
fichier. Voir [la spécification SafeTensors](https://github.com/safetensors/safetensors#format).

- Une affine unique reconnaissable (`weight`/`bias`, `fc.weight`,
  `linear.weight`, etc.) est reconstruite comme `Linear`. Le rapport indique
  `confidence="inferred"`, `source="weights_only"` et l’hypothèse affine seule ;
  aucune activation finale n’est supposée. Une matrice sans biais au nom ambigu,
  par exemple `word_embeddings.weight`, exige un type déclaré.
- Plusieurs matrices exigent une configuration qui déclare les activations et
  l’ordre, ou un graphe explicite. L’ordre numérique (`fc2` avant `fc10`) n’est
  utilisé que pour une famille séquentielle déclarée. Aucun ReLU implicite
  n’est ajouté aux poids seuls.
- La configuration est recherchée dans les chaînes JSON des métadonnées
  `architecture`, `model_config`, `config`, puis dans `<poids>.json`,
  `architecture.json` et `config.json` à côté du fichier.

Exemple de `config.json` pour un MLP à clés `fc1.weight`, `fc1.bias`,
`fc2.weight`, `fc2.bias` :

```json
{
  "model_type": "mlp",
  "layer_order": ["fc1", "fc2"],
  "hidden_act": "relu"
}
```

Un graphe explicite peut décrire les couches sans dépendre de noms de famille :

```json
{
  "layers": [
    {"name":"projection", "type":"Linear", "weight":"dense.weight", "bias":"dense.bias"},
    {"name":"activation", "type":"ReLU"}
  ]
}
```

Les types pris en charge sont `Linear`/`Dense`, `Conv2d` avec géométrie déclarée,
`Flatten`, `Identity`, `ReLU`, `Sigmoid`, `Tanh`, `SiLU` et GELU avec approximation
`tanh` explicitement déclarée. `GELU` exact est refusé : le calcul natif ne doit
pas être substitué silencieusement. Pour Dense, `weight_layout="in_out"`
transpose une matrice de type `kernel` ; le défaut des `weight` est `out_in`.
Conv2d exige OIHW carré, `groups=1`, `input_height`/`input_width` fixes et des
valeurs scalaires pour stride, padding et dilation.

Tous les tensors doivent être consommés et les formes/biais doivent correspondre.
Les familles complexes non reconnues, shards, graphes ambigus et paramètres
supplémentaires sont refusés. Les imports préconstruits à noms exacts et
`mapping_json` gardent leur fonctionnement ; `load_layer_metadata=false`
conserve explicitement la topologie existante. Les checkpoints Mímir avec
métadonnées d’architecture complètes se reconstruisent aussi depuis un modèle vide.

## Export ONNX

`CheckpointFormat::Onnx` (C++) et `"onnx"` (Lua) écrivent un fichier protobuf
ONNX IR 8, opset 13. L’export reste limité aux graphes séquentiels FLOAT32
`Linear`/`Gemm`, `ReLU`, `Sigmoid` et `Tanh` ; les capacités du lecteur sont plus
larges. Aucune bibliothèque ONNX/protobuf n’est requise à l’exécution native.

```lua
local ok, err = Mimir.Serialization.save("model.onnx", "onnx")
if not ok then error(err) end
```

ONNX transporte ici l’inférence, sans tokenizer, encoder, configuration native
complète ni état d’entraînement. Les options optimiseur sont refusées. Conserver
SafeTensors/RawFolder natifs pour les reprises. L’export publie atomiquement son
fichier temporaire validé. `detect_format` renvoie `"ONNX"` pour `.onnx`.

Les templates et exemples ONNX restent dans `scripts/lua/templates/template_onnx.lua`
et les exemples `bridge_onnx` sous `scripts/js/examples/`, `scripts/rust/examples/` et `scripts/csharp/examples/`. Le module `pipeline.lua` transmet aussi les
formats et options à l’API native avec `pipe:save` / `pipe:load`.

## Vérification de l’import externe

```bash
cmake --build build --target SerializationTest.ExternalSafeTensors SerializationTest.ExternalOnnx SerializationTest.ExternalTransaction
ctest --test-dir build -R 'SerializationTest.(External|Onnx|LoadTransaction)' --output-on-failure
# Optionnel : numpy, onnx et onnxruntime ; aucun PyTorch nécessaire.
python3 scripts/python/tests/test_external_model_import.py --binary ./bin/mimir
```

## Étapes suivantes

- [Cycle de sauvegarde et choix du format](02-Serialization.md)
- [Architecture JavaScript et export MPK](../08-Tuto/18-Tuto-Architecture-JavaScript.md)
- [Prototypes C++ de sérialisation](../09-Doctypes/03-Scripting-Serialization.md)
- [Index de la documentation](../00-INDEX.md)
