# Contrat du système de scripting

## Statut

Cette page est la specification officielle du contrat de scripting que tous les bridges doivent respecter.

Source de verite d'implementation:

- Lua: `src/scriptings/Lua/luaScripting/LuaScripting.cpp`
- Contrat commun des bridges: `src/scriptings/ScriptingContext.hpp`
- Transport natif synchrone JS/Rust/C# : `src/scriptings/NativeBridge.cpp`
- Session et codec communs à tous les bridges : `src/scriptings/NativeBridgeSession.cpp`
- Service HTTP REST : `src/scriptings/REST/RestScripting.cpp`
- Utilitaires et compatibilité des commandes historiques : `src/scriptings/ScriptingBridgeCommon.cpp`

## Contrat obligatoire

Un bridge conforme doit exposer les elements suivants, dans le meme esprit que Lua.
Le [contrat des valeurs et les stubs IDE](27-Bridge-Parity.md) décrit les appels
bruts, les représentations par langage et le serveur REST. Le
[manifeste généré](../../ide/api-manifest.json) donne la liste exhaustive des
fonctions réellement enregistrées, y compris les adaptateurs LoRA/DoRA.

### Variables globales

- `Mimir`
- `arg`
- `CONF`
- `CONF_PATH`
- `CONF_DIR`

### Namespaces

- `Model`
- `Dataset`
- `Tokenizer`
- `Memory`
- `Architectures`
- `Viz`
- `Serialization`
- `Layers`, `Database`, `Allocator`, `MemoryGuard`, `Htop`

### Regles d'usage

- `Mimir` est le namespace racine public.
- `arg` doit contenir le chemin du script en position `0`, puis les arguments utilisateurs.
- `CONF`, `CONF_PATH` et `CONF_DIR` doivent etre disponibles pendant toute l'execution du script.
- Les namespaces exposes doivent rester stables et nommes de facon consistente entre les bridges.
- Un bridge peut offrir des raccourcis, mais il ne doit pas masquer le contrat principal.

## Cycle de vie

L'ordre attendu pour la creation et l'utilisation d'un modele est:

```text
Model.create()
↓
allocate_params()
↓
init_weights()
↓
forward()
↓
train()
```

### Regles de cycle de vie

- `Model.create()` doit preparer l'architecture et ses metadonnees.
- `allocate_params()` doit reserver les parametres avant toute initialisation.
- `init_weights()` doit initialiser les poids apres allocation.
- `forward()` ne doit pas supposer des parametres non alloues.
- `train()` doit fonctionner uniquement sur un modele deja initialise.

## Contrat des architectures

- Le graphe DL natif est défini en C/C++ dans une classe dérivée de `Model`.
- Les scripts et JSON configurent et exécutent les architectures du registre.
- JavaScript permet aussi de composer la topologie avec `Mimir.nn.Module` et
  `nn.Sequential`. La construction transmet un descripteur à
  `Model.create_from_graph` ; validation, calculs et gradients restent natifs.
- `Serialization.export_mpk(path, options)` exporte l’architecture courante via
  le moteur, depuis tous les bridges. Les poids sont sauvegardés séparément.
- MPK transporte une description d’architecture sans les poids ; sa prise en
  charge reste partielle et expérimentale.
  Voir le [contrat de définition](../07-Devs/08-Architecture-Contract.md).
- Les architectures sont decouvrables via `Architectures`.
- Les definitions d'architecture doivent etre deterministes.
- Une architecture valide doit pouvoir etre reconstruite a partir de sa configuration.
- Le bridge ne doit pas inventer de comportement implicite hors contrat.

## Sérialisation et erreurs

Les bridges externes exposent le registre natif sans catalogue d’opérateurs
séparé. `Serialization.save/load` acceptent les formats et options de l’API Lua,
dont `onnx` pour les graphes pris en charge. ONNX sert à l’inférence ; les
checkpoints natifs conservent les états de reprise.

Les appels sont synchrones : les valeurs retournées proviennent du moteur, sans
compteurs en cache ni relecture différée de commandes. Les erreurs natives et
les tuples `nil, message` / `false, message` deviennent des exceptions JS/C# ou
`Err` en Rust. Un accès aux retours bruts reste disponible.

Les limites propres aux runtimes sont décrites dans les références
[JavaScript](21-JavaScript-API.md), [Rust](23-Rust-API.md) et
[C#](24-CSharp-API.md).
Le serveur REST conserve directement tous les retours dans `results`, y compris
les `nil` finaux ; une exception Lua utilise le champ `error`.

## Priorite d'implementation

1. Lua reste la reference fonctionnelle.
2. Les autres bridges doivent converger vers ce contrat.
3. Toute divergence doit etre consideree comme un ecart a documenter ou a corriger.

## Étapes suivantes

- [Page précédente : API Lua - vue d’ensemble](00-API-Overview.md)
- [Index de la documentation](../00-INDEX.md)
- [Page suivante : Layers](01-Layers.md)
