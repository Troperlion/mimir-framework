# Bridge C#

Le bridge C# appelle les mêmes callbacks natifs que Lua, JavaScript et Rust.
Chaque appel est synchrone : le moteur retourne son résultat réel avant que le
script continue. Le manifeste natif expose `Mimir.Model`, `Architectures`,
`Serialization`, `Tokenizer`, `Dataset`, `Database`, `Layers`, `Memory`, `Viz`
et les autres namespaces enregistrés. Les anciens résultats en cache et
commandes différées sont remplacés par ce transport commun.

## Exécution

Le runtime nécessite un SDK .NET 8 ou plus récent dans `PATH`, sur POSIX.
`dotnet-script`, `csi` et des packages NuGet ne sont pas nécessaires. Le bridge
compile un projet temporaire avec les références locales du SDK, puis l’exécute.
La compilation fait donc partie du temps de lancement.

Le [SDK IDE](../../ide/csharp/README.md) fournit aussi une façade `MimirApi`
générée depuis ce même registre. Elle donne la complétion des namespaces et des
méthodes, avec des appels natifs réels et des variantes `Results` conservant les
tuples Lua. La façade est également injectée dans les scripts C#.

```sh
./bin/mimir --csharp scripts/csharp/examples/bridge_smoke.csx
./bin/mimir --csharp scripts/csharp/examples/bridge_onnx.csx
```

Les fichiers `.csx` contiennent des instructions C# de premier niveau ; les
`using` initiaux sont acceptés. Les directives Roslyn `#r` / `#load`, références à des
packages externes et bibliothèques supplémentaires ne sont pas chargés.

```csharp
var config = Architectures.default_config("basic_mlp");
config.input_dim = 4;
config.hidden_dim = 8;
config.output_dim = 2;
Model.create("basic_mlp", config);
Model.allocate_params();
Model.init_weights("he", 42);
var prediction = Model.forward(new float[] {1, 0, 1, 0}, false);
Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(prediction));
```

## Valeurs et erreurs

- Les namespaces, objets et fonctions sont dynamiques. Un seul résultat devient
  une valeur C# ; plusieurs résultats deviennent `object[]` ; aucun résultat ou
  `nil` devient `null`.
- Les tableaux retournés sont des `List<object>`. Les objets offrent les accès
  `.champ`, `["champ"]` et `IDictionary<string, object>`. Les entiers sont lus
  comme `long`, les nombres flottants comme `double`.
- Les options acceptent des objets anonymes et dictionnaires. Les tableaux
  `float[]` / `double[]` préservent leur nature flottante, même pour `{1,0}`.
  Les indices métier, par exemple `Dataset.get(1)`, conservent le contrat Lua.
- Une erreur native ou un retour `nil, message` / `false, message` lève
  `InvalidOperationException`. `fonction.results(...)` donne tous les retours
  bruts, sans transformer ces tuples en exception. Les fermetures retournées
  par les builders restent appelables durant l’exécution.

```csharp
try {
    Serialization.save("model.onnx", "onnx", new {save_optimizer=true});
} catch (InvalidOperationException error) {
    Console.Error.WriteLine(error.Message);
}
```

## Sérialisation

`Serialization.save(path, format, options)` et `Serialization.load(...)`
transmettent directement les arguments à l’API native. Les formats sont
`"safetensors"`, `"raw_folder"`, `"debug_json"` en écriture et `"onnx"`.
`Serialization.load(path)` détecte le format ;
`Serialization.detect_format(path)` renvoie notamment `"ONNX"`.

L’export ONNX couvre les graphes séquentiels FLOAT32 de couches `Linear`
(`Gemm`), `ReLU`, `Sigmoid` et `Tanh`, opset 13. Le modèle `basic_mlp` du registre
contient des opérateurs supplémentaires : utiliser l’exemple `bridge_onnx.csx`
pour un graphe pris en charge. ONNX transporte l’inférence, sans tokenizer,
optimiseur ni état de reprise. Les opérateurs hors périmètre et les options
optimiseur sont refusés explicitement. Les limites complètes sont dans
[la référence de sérialisation](16-Serialization.md).

## Configuration et contexte

`arg[0]` contient le chemin logique du script, puis les arguments utilisateur.
Le séparateur CLI `--` est consommé. `CONF`, `CONF_PATH`, `CONF_DIR` et
`ROOTWORK` sont injectés. Les aliases `Model`, `model`, `Architectures`,
`architectures`, `Tokenizer`, `Dataset`, `MemoryGuard`, `Allocator`, `Htop`,
`htop`, `Viz`, `viz` et `Serialization` sont disponibles directement.

```json
{"csharp":{"scripts":[{"script":"scripts/csharp/examples/bridge_smoke.csx","args":["exemple"]}]}}
```

Le mode `--conf` accepte aussi `csharp.script`, `run.csharp` et les blocs de
`tâches` sélectionnés avec `--run` (clé JSON `tasks`). Les chemins sont relatifs
au répertoire courant. Le modèle, tokenizer et dataset persistent entre scripts
d’un même contexte C# ; les variables C# ne persistent pas. Le contexte Lua
préexistant est restauré après l’exécution, y compris après erreur.

Les trois bridges externes partagent un verrou de transport. Les appels directs
concurrents aux singletons Lua restent hors contrat. Les données passent par
JSON sur un socket local dédié, distinct de stdin/stdout/stderr ; les gros
tenseurs ont donc un coût de copie. Les userdata et callbacks C# injectés dans
Lua ne sont pas pris en charge. NaN, les infinis et le zéro négatif sont conservés ;
la profondeur ne doit pas dépasser 64. Aucun fichier n’est écrit dans le répertoire
source du script ; les fichiers temporaires sont nettoyés après exécution.

Sur Windows, utiliser `ENABLE_SCRIPTING_CSHARP=OFF`, comme pour JS et Rust : le
transport utilise `socketpair` / `posix_spawn`. Le bridge n’est pas une sandbox.

## Validation

`BridgeTest.CSharpParity` vérifie les résultats natifs, les prédictions ONNX
avant/après relecture, les erreurs, les résultats bruts, le tokenizer, les
fermetures natives et la conservation des contextes. `BridgeTest.CSharpConf`
vérifie configuration, tâches et arguments CLI ; `BridgeTest.CSharpSmoke`
exécute l’exemple natif. Ces tests ne valident pas le rendu des interfaces Viz.

### Reconstruction automatique à la lecture

`Serialization.load` peut charger sans création préalable d’un modèle.
Le lecteur ONNX reconstruit les opérations et branches prises en charge depuis
le graphe déclaré ; le lecteur SafeTensors utilise les noms, formes et une
configuration d’architecture lorsqu’elle est nécessaire. Le rapport d’import
est accessible via `Model.get_config().import_report`. Les limites du lecteur
sont distinctes de celles de l’export séquentiel ; voir
[la reconstruction des modèles externes](16-Serialization.md#import-automatique-de-modèles-externes).
