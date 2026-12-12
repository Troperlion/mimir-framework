# Contrat commun des bridges et stubs IDE

Lua constitue le registre de référence. JavaScript, Rust, C# et REST découvrent
ce registre et appellent les mêmes fonctions natives dans un contexte propre à
leur runtime : modèle, optimiseur, tokenizer, dataset et configuration persistent
entre appels. Les calculs ne sont pas réimplémentés dans les clients.

## Interfaces disponibles

| Bridge | Exécution | Aide IDE |
| --- | --- | --- |
| Lua | `./bin/mimir --lua script.lua` | [EmmyLua](../../ide/lua/mimir-api.lua) |
| JavaScript | `./bin/mimir --js script.mjs` | [TypeScript](../../ide/javascript/mimir.d.ts) et [composition nn](../../ide/javascript/nn.d.ts) |
| Rust | `./bin/mimir --rust script.rs` | [crate std-only](../../ide/rust/Cargo.toml) |
| C# | `./bin/mimir --csharp script.csx` | [SDK et façade](../../ide/csharp/README.md) |
| REST | `./bin/mimir --rest 8765` | [OpenAPI](../../ide/rest/openapi.json) et [requêtes HTTP](../../ide/rest/mimir.http) |

Les bridges externes et REST nécessitent un OS POSIX. Node.js, `rustc` ou un
SDK .NET 8+ est requis pour son langage respectif. Le serveur REST utilise le
runtime C++/Lua et ne nécessite pas ces compilateurs externes.

Les options CMake sont `ENABLE_SCRIPTING_JS`, `ENABLE_SCRIPTING_RUST`,
`ENABLE_SCRIPTING_CSHARP` et `ENABLE_SCRIPTING_REST`. Le menu de `config.sh`
expose ces choix. Les firmwares conservent leur runtime Lua natif ; ils ne
lancent pas de processus Node/.NET/rustc ni de serveur HTTP.

## Noms, arguments et résultats

Chaque méthode du [manifeste](../../ide/api-manifest.json) conserve son nom et
ses arguments positionnels Lua. Les alias globaux, `CONF`, `CONF_PATH`,
`CONF_DIR`, `ROOTWORK` et `arg` sont disponibles dans les langages externes.
`arg[0]` contient le script et `arg[1]` le premier argument utilisateur.
Les indices propres aux API, comme `Dataset.get(1)`, restent ceux de Lua ;
les listes retournées utilisent l'indexation habituelle du langage client.

Une option omise conserve sa valeur native par défaut. Pour sauter une position,
utiliser `null` en JS/C#/JSON et `Value::Null` en Rust. Les appels C# dynamiques
et les listes `params object[]` suivent les mêmes positions ; une liste explicite
permet de distinguer un unique argument `null` d'une liste d'arguments nulle.

Les appels usuels JS/C#/Rust conservent leur convention de commodité : une
valeur unique est renvoyée directement, plusieurs valeurs forment une liste,
et `nil/false, message` devient une exception ou un `Err`. Pour conserver
exactement tous les retours Lua, y compris les `nil` finaux, utiliser :

| Client | Retours Lua complets |
| --- | --- |
| JS | `Model.load_adapter.results(path, options)` ou `MimirBridge.results("Model.load_adapter", path, options)` |
| Rust | `Model::load_adapter::results(&[path.into(), options])?` |
| C# dynamique | `Model.load_adapter.results(path, options)` |
| SDK C# | `api.Model.Results.load_adapter(path, options)` |
| REST | Le tableau `results` de la réponse HTTP |

Une erreur levée par Lua reste une erreur de transport native ; elle n'est pas
confondue avec un tuple de statut `false, message`. Les objets d'inspection
retournés sont des instantanés ; modifier une copie dans un client ne configure
pas le modèle. Utiliser les méthodes natives de configuration.

## Valeurs transportées

Le protocole conserve les entiers Lua signés 64 bits : `BigInt` en JS, `long`
en C# et `Value::Number` en Rust. JS demande un `BigInt` pour un entier hors
plage sûre de `Number`. Les tableaux flottants explicites gardent leur type,
même si leurs éléments valent `1` ou `0`.

Les chaînes UTF-8, les NUL, NaN, les infinis et le zéro négatif sont conservés.
Pour une chaîne d'octets non UTF-8, utiliser `MimirBridge.bytes(...)`,
`MimirBinary.Bytes(...)` ou `Value::Bytes(...)`. Un `Buffer`/`byte[]` ordinaire
reste un tableau numérique pour préserver les appels existants.

Les tables Lua mixtes ou clairsemées deviennent des `Map` JS, des `MimirTable`
C# ou des `Value::Table` Rust. Leurs clés numériques, booléennes et textuelles
restent distinctes. Une table Lua vide est représentée comme une liste vide.
Les fonctions natives retournées, comme `Database.load(...).cache`, restent
appelables et peuvent être transmises à une autre fonction native. Leurs handles
sont valides uniquement dans la session qui les a créés.

## Serveur REST

```sh
./config.sh --target native --arch host --enable ENABLE_SCRIPTING_REST
cmake --build build --parallel
./bin/mimir --rest 8765
# Choisir automatiquement un port libre et borner les requêtes :
./bin/mimir --rest 0 --rest-max-request-bytes 67108864
```

Le serveur écoute sur `127.0.0.1`. La ligne `MIMIR_REST_READY` fournit le port
réel et un jeton Bearer. `MIMIR_REST_TOKEN` permet de fournir un jeton stable.
Le jeton de démarrage est écrit sur le terminal, hors des journaux du framework.

`GET /health` vérifie le service. `GET /api` découvre les namespaces et la
session. `GET /api`, les appels et l'arrêt exigent `Authorization: Bearer <jeton>` :

```http
POST /call/Model/create_empty
Authorization: Bearer <jeton>
Content-Type: application/json

{"args":["http_model",{"dtype":"float32"}]}
```

La forme générique est `POST /call` avec
`{"path":"Model.create_empty","args":["http_model",{}]}`. Un handle retourné
peut être appelé avec `{"function":123,"args":[]}`. Les résultats sont
`{"results":[...]}` ; une exception native utilise `{"error":"..."}`.
`POST /shutdown` arrête le service. Les appels sont séquentiels : un appel
bloquant d'entraînement conserve son comportement Lua. Adapter le délai du
client à la durée du calcul demandé.

`--rest-max-request-bytes` vaut 67108864 par défaut, avec un minimum de 256.
Le protocole utilise `Content-Length` ; les requêtes chunked sont refusées.
`--rest PORT --conf config.json` expose aussi cette configuration dans `CONF`.
Le mode `--conf` accepte une section `rest`, `run.rest` ou une tâche contenant
`rest`, avec `port` et `max_request_bytes`.

## Génération et vérification

```sh
python3 scripts/python/tools/generate_ide_helpers.py --binary ./bin/mimir
python3 scripts/python/tools/generate_ide_helpers.py --binary ./bin/mimir --check
ctest --test-dir build --output-on-failure -R '^BridgeTest\.'
cargo test --offline --all-targets --manifest-path ide/rust/Cargo.toml
dotnet build ide/csharp/Mimir.csproj --configfile ide/csharp/NuGet.Config
```

Les tests utilisent des modèles et fichiers synthétiques : entraînement,
sérialisation, reprise LoRA/DoRA exacte, erreurs, contextes, handles et valeurs
spéciales. Une validation de bridge confirme le chemin d'appel natif ; elle ne
constitue pas une validation des fenêtres graphiques ni des backends GPU.
