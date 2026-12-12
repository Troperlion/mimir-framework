# Organisation du dépôt

Trouver vite où modifier selon le besoin (scripts, modèle, runtime, docs).

**Public concerné :** Débutant qui découvre le dépôt.

> **Prérequis**
>
> Aucun prérequis technique fort.


Repères utiles pour naviguer vite.

## Répertoires

- `src/` : moteur C++ (Model, couches, backends, sérialisation et bridges).
- `scripts/` : workflows et outils classés par langage, puis par usage
  (`scripts/<langage>/<catégorie>/<nom>`).
- `ide/` : SDK, stubs, déclarations et intégration des éditeurs.
- `examples/` : applications et démonstrations autonomes.
- `docs/` : guides, références API, internals, tutoriels et Doctypes.
- `docs/docs_archive/` : ancienne documentation conservée à titre historique.
- `checkpoint/` / `checkpoints/` : checkpoints produits localement.
- `build/` : build CMake (généré).
- `shaders/` : shaders (si backends GPU/compute activés).

## Fichiers clefs (source de vérité)

- API Lua : `src/scriptings/Lua/luaScripting/LuaScripting.cpp`
- Cycle de vie et exécution du graphe : `src/Model.cpp`
- Routage et calcul des opérations : `src/runtimes/RuntimeRouter.cpp`, `src/runtimes/*`
- Métadonnées et déclaration des layers : `src/Layers.hpp`, `src/LayerTypes.hpp`
- Architectures natives : `src/Models/`, classes C++ dérivées de `Model`
- Graphes scriptés validés : `src/Models/ScriptedGraphModel.cpp`
- Composition objet JS : `src/scriptings/JavaScript/jsScripting/NNBootstrap.hpp`
- Registre des architectures : `src/Models/Registry/ModelArchitectures.cpp`
- Sérialisation : `src/Serialization/*`
- CLI : `src/main.cpp`

La [section Doctypes](../09-Doctypes/00-INDEX.md) explique les prototypes et
relations entre ces classes. Le [catalogue](../09-Doctypes/catalogue/index.md)
est généré depuis les sources du moteur, de ses tests et de son outillage ;
les commandes de régénération sont données dans son index.

## Scripts importants

Choisir d'abord le langage, puis la catégorie :

| Langage | Répertoires et usages |
| --- | --- |
| Lua | `scripts/lua/examples/`, `training/`, `inferences/`, `templates/`, `modules/`, `tools/`, `tests/`, `benchmarks/`, `debug/` |
| JavaScript | `scripts/js/examples/` pour les bridges et `nn.Module`, `scripts/js/tests/` pour leurs contrôles |
| Python | `scripts/python/tools/`, `tests/`, `benchmarks/`, `dev/`, `docs/`, `colab/`, `ci/`, `modules/` |
| Bash | `scripts/bash/tools/` et `scripts/bash/training/` |
| C++ | `scripts/cpp/benchmarks/`, compilé avec les cibles CMake correspondantes |
| C# | `scripts/csharp/examples/`, exécuté avec `mimir --csharp` |
| Rust | `scripts/rust/examples/`, exécuté avec `mimir --rust` |

Les manifestes JSON des diagrammes restent à côté de leur générateur dans
`scripts/python/docs/`. Les README des benchmarks et de l'inférence se trouvent
dans leurs catégories Lua. Les lanceurs racine `config.sh` et `run_mimir.sh`
conservent leur emplacement.

Depuis la racine du dépôt :

```bash
./run_mimir.sh --lua scripts/lua/training/train_lumen_diffusion.lua -- --help
python3 scripts/python/tools/verify_docs.py
bash scripts/bash/tools/verify_api_sync.sh
```

Les scripts ont été déplacés sans wrappers de compatibilité. Mettre à jour les
commandes personnelles et les appels `dofile` qui utilisaient les anciens
emplacements. Les arguments et API restent identiques. Les dossiers de données,
checkpoints et sorties ne font pas partie de cette réorganisation.

Voir le [guide des scripts](../../scripts/README.md), les
[benchmarks Lua](../../scripts/lua/benchmarks/README.md) et les
[recettes d'inférence](../../scripts/lua/inferences/README.md).

## Étapes suivantes

- [Page précédente : CLI (binaire `mimir`)](03-CLI.md)
- [Index de la documentation](../00-INDEX.md)
- [Page suivante : Smoketest (5 minutes)](05-Smoketest.md)
