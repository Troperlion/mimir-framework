# Étendre un bridge ou ajouter un frontend

Un bridge relie un langage ou un protocole au moteur C++ de Mímir. Ce tutoriel
montre comment ajouter une fonction native accessible depuis les bridges,
puis créer un frontend JSON Lines qui réutilise le registre et les calculs
natifs. JSON Lines signifie une requête JSON par ligne.

## Sur cette page

- [Choisir son niveau](#choisir-son-niveau)
- [1. Observer le contrat existant](#1-observer-le-contrat-existant)
- [2. Ajouter un callback natif](#2-ajouter-un-callback-natif)
- [3. Écrire un frontend JSON Lines](#3-écrire-un-frontend-json-lines)
- [4. Relier le frontend au lanceur](#4-relier-le-frontend-au-lanceur)
- [5. Vérifier la parité et les erreurs](#5-vérifier-la-parité-et-les-erreurs)

## Choisir son niveau

| Niveau | Atelier | Critère de réussite |
| --- | --- | --- |
| Débutant, utilisateur | Appeler `Model.total_params` en Lua | Distinguer une fonction du moteur et son transport |
| Intermédiaire, C++/Lua | Ajouter `parameter_summary` dans le registre des callbacks | Obtenir la même information depuis Lua et un bridge activé |
| Avancé, intégration | Compiler le frontend JSON Lines complet | Six appels partagent un même modèle de 17 paramètres |
| Expert, mainteneur | Ajouter build, CLI, configuration et tests | Contextes isolés, retours fidèles et erreurs contrôlées |

`parameter_summary`, `JsonLineScripting` et une éventuelle option `--jsonl`
sont des extensions à écrire pendant l'atelier. Elles ne sont pas des
fonctionnalités déjà installées. Lisez d'abord [le script Lua](03-Tuto-Coder-Script.md)
et [le contrat des langages](../07-Devs/05-Scripting-System-Contract.md).

## 1. Observer le contrat existant

Créez `/tmp/inspecter_bridge.lua` :

```lua
assert(Mimir.Model.create('basic_mlp', {
    input_dim = 2, hidden_dim = 4, hidden_layers = 1,
    output_dim = 1, dropout = 0,
}))
assert(Mimir.Model.total_params() == 17)
print('BRIDGE_EXISTANT_OK', Mimir.Model.total_params())
```

```bash
./run_mimir.sh --lua /tmp/inspecter_bridge.lua
./run_mimir.sh --help
```

Ce script ne demande ni poids alloués ni dataset pour compter les paramètres.
Consultez l'aide du **binaire compilé** : les frontends optionnels dépendent
de `ENABLE_SCRIPTING_JS`, `ENABLE_SCRIPTING_RUST`,
`ENABLE_SCRIPTING_CSHARP` et `ENABLE_SCRIPTING_REST`. Lua reste la référence
qui enregistre les fonctions du moteur. Une option CMake activée demande
ensuite une reconstruction ; elle ne transforme pas un ancien binaire.

| Élément | Source à lire | Rôle |
| --- | --- | --- |
| Interface d'un moteur de script | `src/scriptings/ScriptingRuntime.hpp` | Arguments, chargement, exécution et enregistrement |
| API native | `src/scriptings/Lua/luaScripting/LuaScripting.cpp` et fichiers voisins | Fonctions réellement exposées sous `Mimir` |
| État d'un frontend | `src/scriptings/ScriptingContext.hpp` | Modèle, optimiseur, tokenizer, dataset et monitor |
| Session commune | `src/scriptings/NativeBridgeSession.hpp` et `.cpp` | Conversion des valeurs, appel natif, restauration du contexte |
| Transport vers un sous-processus | `src/scriptings/NativeBridge.hpp` et `.cpp` | Canal dédié, lancement du client et gestion de sa fin |
| Frontends existants | `src/scriptings/JS/`, `Rust/`, `CSharp/`, `REST/` | Adaptation au langage et au protocole |

Dans `NativeBridge::ApiSession`, une requête possède `path` et `args` :

```json
{"path":"Model.total_params","args":[]}
```

Une réussite renvoie `{"results":[17]}`. Un callback Lua peut renvoyer plusieurs
valeurs : leur ordre et les positions `false` ou `nil` sont conservés dans le
tableau `results`. Une exception native ou un chemin invalide produit
`{"error":"..."}`. Un résultat Lua `nil, "raison"` reste un résultat à deux
valeurs ; le client peut ensuite le présenter comme une exception. En JS,
les helpers `.results(...)` permettent de lire les retours bruts.

Les buffers binaires, les grands entiers, les nombres non finis, les tables
mixtes et les fonctions utilisent les conventions de conversion de
`NativeBridgeSession.cpp`. Reprendre uniquement les types JSON ordinaires
ne suffit pas pour garantir la parité complète. Les handles de fonctions sont
liés à une session ; il faut les redécouvrir après sa fermeture.

## 2. Ajouter un callback natif

L'exercice ajoute une lecture du nombre de paramètres et du nombre de layers,
sans allocation de poids. Dans `LuaScripting.cpp`, après les includes, ajoutez
`#include <limits>` puis cette fonction libre :

```cpp
static int parameterSummary(lua_State *L) {
    if (lua_gettop(L) != 0) {
        lua_pushnil(L);
        lua_pushliteral(L, "parameter_summary expects no arguments");
        return 2;
    }
    auto &ctx = LuaContext::getInstance();
    if (!ctx.currentModel) {
        lua_pushnil(L);
        lua_pushliteral(L, "no active model");
        return 2;
    }
    const auto count = ctx.currentModel->totalParamCount();
    const auto layers = ctx.currentModel->getLayers().size();
    const auto maximum = static_cast<std::size_t>(std::numeric_limits<lua_Integer>::max());
    if (count > maximum || layers > maximum) {
        lua_pushnil(L);
        lua_pushliteral(L, "summary exceeds Lua integer range");
        return 2;
    }
    lua_createtable(L, 0, 2);
    lua_pushinteger(L, static_cast<lua_Integer>(count));
    lua_setfield(L, -2, "params");
    lua_pushinteger(L, static_cast<lua_Integer>(layers));
    lua_setfield(L, -2, "layers");
    return 1;
}
```

Le modèle appartient au contexte actif. Le callback emprunte sa référence
pour l'appel et ne stocke aucun pointeur global supplémentaire. La limite
`lua_Integer` est contrôlée avant la conversion du nombre de paramètres.

Dans `LuaScripting::registerAPI()`, repérez la création de la table `Model` et
l'enregistrement de `total_params`. Pendant que cette table est au sommet de
la pile Lua, ajoutez :

```cpp
lua_pushcfunction(L, parameterSummary);
lua_setfield(L, -2, "parameter_summary");
```

La fonction libre reste privée au fichier grâce à `static` ; aucune nouvelle
déclaration dans `LuaScripting.hpp` n'est nécessaire. Une méthode statique de
la classe conviendrait aussi, à condition d'ajouter sa déclaration.

Recompilez la cible qui contient ce fichier, puis testez dans une **nouvelle**
exécution :

```lua
local missing, reason = Mimir.Model.parameter_summary()
assert(missing == nil and reason == 'no active model')
assert(Mimir.Model.create('basic_mlp', {
    input_dim = 2, hidden_dim = 4, hidden_layers = 1,
    output_dim = 1, dropout = 0,
}))
local summary = assert(Mimir.Model.parameter_summary())
assert(summary.params == 17 and summary.layers == 4)
local rejected, message = Mimir.Model.parameter_summary(1)
assert(rejected == nil and message == 'parameter_summary expects no arguments')
```

Le premier appel exige un contexte sans modèle. Ne le placez pas à la suite
d'un autre script qui en aurait déjà créé un.

Les frontends qui découvrent le registre via `ApiSession` voient la fonction
native sans recoder le calcul. La requête correspondante est
`{"path":"Model.parameter_summary","args":[]}`. Les déclarations IDE et les
façades typées doivent aussi suivre : ajoutez la documentation/signature dans
`ide/lua/mimir-api.lua`, puis utilisez le générateur avec le binaire modifié :

```bash
python3 scripts/python/tools/generate_ide_helpers.py --binary ./bin/mimir
python3 scripts/python/tools/generate_ide_helpers.py --binary ./bin/mimir --check
ctest --test-dir build --output-on-failure -R 'LuaTest.ApiBasics|BridgeTest.API|BridgeTest.IDEHelpers'
```

Le générateur met à jour plusieurs fichiers IDE : examinez leur diff avant de
les intégrer. Les tests existants vérifient le socle ; ajoutez les trois cas
ci-dessus à vos tests pour couvrir spécifiquement le nouveau callback.

**Exercice intermédiaire :** ajoutez un champ `allocated`, définissez précisément
sa signification, puis comparez sa valeur avant et après `allocate_params`.
La quantité de paramètres déclarés et la mémoire réellement allouée sont deux
mesures différentes.

## 3. Écrire un frontend JSON Lines

Ce frontend est un petit exécutable autonome. Il lit un fichier de requêtes,
garde une session native pendant leur exécution et écrit les réponses dans
un fichier distinct des logs. Il traite des appels du moteur ; il n'interprète
pas un nouveau langage généraliste.

Créez `bridge_jsonl.cpp` dans un dossier de travail :

```cpp
#include "scriptings/ScriptingRuntime.hpp"
#include "scriptings/NativeBridgeSession.hpp"
#include "scriptings/Lua/luaScripting/LuaScripting.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

class JsonLineScripting final : public ScriptingRuntime {
    LuaScripting native_;
    ScriptingContext context_;
    std::ostream &replies_;
    json conf_ = json::object();
    std::string conf_path_, conf_dir_;
public:
    explicit JsonLineScripting(std::ostream &replies) : replies_(replies) {
        context_.suppress_stdout_logs = true;
    }
    void setArgs(const std::string &path, const std::vector<std::string> &args) override {
        cacheArgs(path, args);
    }
    void setSystemConfig(const json &conf, const std::string &path, const std::string &dir) {
        conf_ = conf; conf_path_ = path; conf_dir_ = dir;
    }
    void registerAPI() override {} // ApiSession borrows the registered native API.
    bool loadScript(const std::string &path) override {
        std::ifstream stream(path);
        if (!stream) { replies_ << json{{"error", "unable to open script"}} << '\n'; return false; }
        std::ostringstream text; text << stream.rdbuf();
        if (scriptPath().empty()) setArgs(path, {});
        return executeScript(text.str());
    }
    bool executeScript(const std::string &code) override {
        try {
            NativeBridge::ApiSession session(native_, context_, scriptPath(), scriptArgs(),
                                              conf_, conf_path_, conf_dir_);
            replies_ << json{{"globals", session.globals()}, {"session", session.id()}} << '\n';
            std::istringstream input(code);
            std::string line;
            while (std::getline(input, line)) {
                if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
                const json reply = session.call(json::parse(line));
                replies_ << reply << '\n';
                if (reply.contains("error")) return false;
            }
            return true;
        } catch (const std::exception &error) {
            replies_ << json{{"error", error.what()}} << '\n';
            return false;
        }
    }
};

int main(int argc, char **argv) {
    if (argc != 3) { std::cerr << "usage: tutoriel_jsonl script.jsonl replies.jsonl\n"; return 2; }
    std::ofstream replies(argv[2], std::ios::out | std::ios::trunc);
    if (!replies) return 2;
    JsonLineScripting runtime(replies);
    runtime.setArgs(argv[1], {});
    return runtime.loadScript(argv[1]) ? 0 : 1;
}
```

Le constructeur de `LuaScripting` enregistre déjà l'API native. Ici,
`registerAPI()` n'a donc pas de travail supplémentaire. `setSystemConfig`
fournit la même configuration aux appels que les frontends existants. La
session rétablit le contexte précédent lorsqu'elle sort du bloc C++.

Le verrou de `ApiSession` sérialise l'accès à l'état natif partagé pendant sa
durée de vie. Cet exemple ne prouve pas l'exécution parallèle de plusieurs
modèles. Un serveur plus élaboré doit gérer explicitement la durée des sessions,
les limites de taille des requêtes et l'annulation.

### Compiler avec le moteur commun

`NativeBridgeSession.cpp` n'est ajouté au core actuel que lorsqu'au moins
un bridge optionnel est activé. Pour lier ce programme à une installation de
Mímir, construisez et installez un core contenant cette session. Sur POSIX,
une possibilité est d'activer `ENABLE_SCRIPTING_REST=ON` dans une configuration
de développement existante. Cette option compile le frontend REST ; elle ne
lance pas de serveur automatiquement.

Dans le dossier de l'exercice, ajoutez :

```cmake
cmake_minimum_required(VERSION 3.16)
project(atelier_bridge LANGUAGES CXX)
find_package(Mimir CONFIG REQUIRED)
add_executable(tutoriel_jsonl bridge_jsonl.cpp)
target_compile_features(tutoriel_jsonl PRIVATE cxx_std_17)
target_link_libraries(tutoriel_jsonl PRIVATE Mimir::Core)
```

```bash
cmake -S /tmp/atelier-bridge -B /tmp/atelier-bridge/build \
  -DCMAKE_PREFIX_PATH=/chemin/installation/mimir
cmake --build /tmp/atelier-bridge/build -j2
```

Adaptez les deux chemins à votre installation. Une erreur de lien portant sur
`NativeBridge::ApiSession` indique d'abord qu'il faut vérifier la présence de
sa source dans le core lié. Quand vous ajouterez votre propre option CMake,
étendez aussi la condition commune qui sélectionne cette source.

### Envoyer six appels natifs

Créez `appels.jsonl` avec ces six lignes :

```jsonl
{"path":"Model.create","args":["basic_mlp",{"input_dim":2,"hidden_dim":4,"hidden_layers":1,"output_dim":1,"dropout":0}]}
{"path":"Model.set_hardware","args":[false]}
{"path":"Model.allocate_params","args":[]}
{"path":"Model.init_weights","args":["xavier",42]}
{"path":"Model.forward","args":[[0.1,-0.2],false]}
{"path":"Model.total_params","args":[]}
```

```bash
OMP_NUM_THREADS=1 /tmp/atelier-bridge/build/tutoriel_jsonl \
  /tmp/atelier-bridge/appels.jsonl /tmp/atelier-bridge/reponses.jsonl
```

Le programme écrase son fichier de réponses : choisissez une destination
réservée à cet exercice. La première ligne contient le manifeste des globals
et l'identifiant de session ; les six suivantes contiennent les réponses.
`allocate_params` peut renvoyer plusieurs résultats : ne supposez pas que toutes
les réponses ont exactement une valeur.

Contrôlez le fichier sans imprimer le manifeste complet :

```python
import json, math
from pathlib import Path
rows = [json.loads(line) for line in
        Path('/tmp/atelier-bridge/reponses.jsonl').read_text().splitlines()]
assert len(rows) == 7
assert 'Mimir' in rows[0]['globals'] and 'CONF' in rows[0]['globals']
assert rows[-1]['results'] == [17]
output = rows[-2]['results'][0]
assert len(output) == 1 and math.isfinite(output[0])
print('BRIDGE_JSONL_TUTORIEL_OK')
```

Le script force le CPU avec `set_hardware(false)`. La valeur numérique de la
sortie dépend de l'initialisation et du core ; les contrôles portent sur sa
forme, sa finitude et les 17 paramètres. L'exemple a été compilé contre une
archive CPU Mímir existante et `NativeBridgeSession.cpp`, puis exécuté avec
ces six requêtes. Le callback de la section 2 a également été vérifié dans
un petit hôte Lua natif. Cela ne constitue pas un test de tous les transports
optionnels ni d'un package installé reconstruit.

## 4. Relier le frontend au lanceur

Pour transformer l'exercice en fonctionnalité du framework, suivez le chemin
réel de `JSScripting` et de `src/main.cpp` :

1. Déplacez la classe et son implémentation dans `src/scriptings/JSONL/`.
   Retirez le `main()` du fichier de la bibliothèque.
2. Ajoutez une option `ENABLE_SCRIPTING_JSONL`, ses sources conditionnelles et
   une définition `MIMIR_ENABLE_SCRIPTING_JSONL` aux cibles concernées.
   Incluez cette option dans les conditions communes des sources et tests de
   `NativeBridgeSession`.
3. Dans `src/main.cpp`, ajoutez l'aide, le parsing de `--jsonl` et l'exécution
   conditionnelle. Définissez séparément le chemin de script et la destination
   des réponses, puis appelez `setArgs` et `setSystemConfig` avant le chargement.
4. Ajoutez une clé de configuration et la validation de ses types dans le
   chemin `--conf`, ainsi que les tâches nommées si vous les prenez en charge.
   `CONF` doit recevoir la configuration complète ; le choix de tâche règle
   le lancement. Gardez les chemins relatifs cohérents avec les autres bridges.
5. Mettez à jour le menu de compilation, les helpers IDE si nécessaires et les
   tests. Un build avec l'option désactivée doit rester valide.

Pour un vrai langage exécuté dans un processus enfant, étudiez plutôt
`NativeBridge::execute`. Il fournit un canal JSON séparé des sorties du script
et lance le programme avec un tableau d'arguments. Reprenez ce mécanisme pour
les chemins contenant des espaces et la gestion du code de sortie. Une
concaténation de commandes shell ne remplace pas ce transport.

Le frontend REST est un autre cas : `RestScripting::serve` s'active explicitement,
écoute sur `127.0.0.1` et utilise un jeton Bearer. Il expose les appels natifs.
Le serveur Web de Viz expose l'interface d'affichage : une modification de
l'un ne crée pas une route dans l'autre.

## 5. Vérifier la parité et les erreurs

| Cas | Vérification |
| --- | --- |
| Même modèle, même seed, mêmes entrées | Comparer les sorties Lua et celles du nouveau frontend |
| Retour `nil, message` ou `false, message` | Conserver les deux positions, même si le client les convertit ensuite en exception |
| JSON invalide ou `Model.inconnue` | Réponse `error`, code de sortie non nul, aucune continuation silencieuse |
| Deux instances et deux modèles différents | Chaque contexte retrouve son modèle, son optimiseur et son tokenizer |
| Fonction renvoyée par l'API | Handle utilisable dans sa session, rejeté après sa fermeture |
| Arguments et configuration | Vérifier `arg`, `CONF`, `CONF_PATH`, `CONF_DIR` et chemins avec espaces |
| Mutation ou entraînement | Comparer les paramètres et le compteur d'optimiseur, pas uniquement une loss |
| Client interrompu | Ressources libérées, processus enfant terminé et erreur remontée |

Ajoutez un test dans `Tests/CMakeLists.txt` lorsque le nouveau frontend existe,
puis construisez-le avant de le lancer avec CTest. Les tests existants utiles
sont `BridgeTest.API`, `BridgeTest.LuaJsonValues`, `BridgeTest.NativeSession`
et, selon les options compilées, `BridgeTest.JSLuaParity`,
`BridgeTest.RustParity`, `BridgeTest.CSharpParity` et `BridgeTest.RESTParity`.
`ctest -N --test-dir build` permet d'identifier ceux qui sont réellement présents.

**Exercice avancé :** comparez deux pas d'optimisation en Lua et JSON Lines avec
les mêmes tenseurs. Comparez les poids après chaque pas.

**Exercice expert :** ajoutez un retour contenant un grand entier, un buffer
binaire et une fonction native. Vérifiez le codec aller/retour, le rejet d'un
handle provenant d'une autre session et la restauration des contextes après
une exception. N'annoncez la parité d'un transport qu'après son propre test.

## Étapes suivantes

- [Configuration et tâches](10-Tuto-Installation-Configuration.md)
- [Développer une interface HTOP/Viz](21-Tuto-Modifier-HTOP-Viz.md)
- [Référence JavaScript](../03-API-Reference/21-JavaScript-API.md)
- [Contrat commun des langages](../07-Devs/05-Scripting-System-Contract.md)
