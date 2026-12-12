# Ajouter un modèle

Ce tutoriel décrit le chemin réellement utilisé par `basic_mlp` : définir une
classe dérivée de `Model`, construire son graphe, convertir sa configuration
JSON et l'enregistrer dans `ModelArchitectures`. Dans cette voie native, la
classe C++ définit le graphe ; Lua et JSON configurent et pilotent le modèle.
Le [tutoriel JavaScript](18-Tuto-Architecture-JavaScript.md) décrit le prototypage
avec `nn.Module`, et MPK conserve une architecture séparément de ses poids. Voir le
[contrat des architectures](../07-Devs/08-Architecture-Contract.md).

> **Prérequis**
>
> Le projet doit compiler et `./bin/mimir --lua
> scripts/lua/tools/inspect_architectures.lua -- -a` doit fonctionner.

## Sur cette page

- [Choisir son niveau](#choisir-son-niveau)
- [Définir la classe et le graphe](#étape-1--définir-la-configuration)
- [Enregistrer l’architecture](#étape-5--enregistrer-larchitecture)
- [Tester sa classe avant intégration](#atelier-autonome--tester-sa-classe-avant-intégration)
- [Ajouter les tests](#étape-7--ajouter-les-tests)

## Choisir son niveau

| Niveau | Travail demandé | Résultat attendu |
| --- | --- | --- |
| Débutant | Lire `BasicMLPModel` et identifier classe, config et factory | Expliquer qui définit le graphe et qui lance le run |
| Intermédiaire | Ajouter la classe et ses trois couches ci-dessous | Passe avant avec dimensions cohérentes |
| Avancé | Relier la configuration JSON, le registre et les checkpoints | Même topologie avant et après sauvegarde/relecture |
| Expert | Ajouter objectifs, gradients et tests négatifs propres au modèle | Erreurs contrôlées et validation numérique ciblée |

## Sources de vérité

- `src/Models/MLP/BasicMLPModel.hpp`
- `src/Models/MLP/BasicMLPModel.cpp`
- `src/Models/Registry/ModelArchitectures.cpp`
- `src/Model.hpp`
- `src/Layers.hpp`
- `Tests/test_registry_cfg_from_config.cpp`
- `Tests/test_registry_create_from_config.cpp`
- `Tests/test_registry_aliases.cpp`

Les noms utilisés ci-dessous sont illustratifs. Les fichiers `MySimpleModel.*`
ne sont pas fournis : vous devez les créer.

## Étape 1 — Définir la configuration

Créez `src/Models/MyDomain/MySimpleModel.hpp` sur le modèle de
`BasicMLPModel.hpp` :

```cpp
#pragma once

#include "Model.hpp"

class MySimpleModel : public Model {
public:
    struct Config {
        int input_dim = 64;
        int hidden_dim = 128;
        int output_dim = 16;
    };

    MySimpleModel();
    void buildFromConfig(const Config& cfg);
    static void buildInto(Model& model, const Config& cfg);

private:
    Config cfg_;
};
```

`buildInto` est un helper statique appartenant à la classe dérivée. Il centralise
la description du graphe et est appelé par `buildFromConfig` sur cette instance.
Il ne dispense pas d'hériter de `Model`. C'est le pattern employé par
`BasicMLPModel`.

## Étape 2 — Construire le graphe

Dans `src/Models/MyDomain/MySimpleModel.cpp`, reproduisez le contrat réel de
`Model::push` et des champs de `Layer` :

```cpp
#include "MySimpleModel.hpp"
#include <stdexcept>

MySimpleModel::MySimpleModel() {
    setModelName("MySimpleModel");
    setHasEncoder(false);
}

void MySimpleModel::buildFromConfig(const Config& cfg) {
    if (cfg.input_dim <= 0 || cfg.hidden_dim <= 0 || cfg.output_dim <= 0) {
        throw std::invalid_argument("MySimpleModel: dimensions must be positive");
    }
    cfg_ = cfg;
    buildInto(*this, cfg_);
}

void MySimpleModel::buildInto(Model& model, const Config& cfg) {
    model.getMutableLayers().clear();
    model.setModelName("MySimpleModel");
    model.modelConfig["type"] = "my_simple_model";
    model.modelConfig["input_dim"] = cfg.input_dim;
    model.modelConfig["hidden_dim"] = cfg.hidden_dim;
    model.modelConfig["output_dim"] = cfg.output_dim;

    model.push(
        "my_simple/fc1",
        "Linear",
        static_cast<size_t>(cfg.input_dim) * cfg.hidden_dim + cfg.hidden_dim
    );
    if (auto* layer = model.getLayerByName("my_simple/fc1")) {
        layer->inputs = {"__input__"};
        layer->output = "my_simple/hidden";
        layer->in_features = cfg.input_dim;
        layer->out_features = cfg.hidden_dim;
        layer->use_bias = true;
    }

    model.push("my_simple/gelu", "GELU", 0);
    if (auto* layer = model.getLayerByName("my_simple/gelu")) {
        layer->inputs = {"my_simple/hidden"};
        layer->output = "my_simple/activated";
    }

    model.push(
        "my_simple/out",
        "Linear",
        static_cast<size_t>(cfg.hidden_dim) * cfg.output_dim + cfg.output_dim
    );
    if (auto* layer = model.getLayerByName("my_simple/out")) {
        layer->inputs = {"my_simple/activated"};
        layer->output = "x";
        layer->in_features = cfg.hidden_dim;
        layer->out_features = cfg.output_dim;
        layer->use_bias = true;
    }
}
```

Les points importants sont factuels :

- `push(name, type, params_count)` attend un nom de type reconnu par
  `LayerRegistry` dans `src/LayerTypes.hpp` ;
- les entrées et sorties sont des noms de tenseurs ;
- `__input__` est l'entrée conventionnelle et `x` la sortie principale ;
- pour `Linear`, le nombre de paramètres avec biais vaut
  `in_features * out_features + out_features`.

**Vérification intermédiaire :** pour `input_dim=64`, `hidden_dim=128` et
`output_dim=16`, les formes successives sont `[64]`, `[128]`, `[128]`, `[16]`.
Les deux blocs de poids contiennent respectivement `64*128+128` et
`128*16+16` paramètres. Les calculs de `Linear` et `GELU` sont exécutés par les
runtimes ; la classe décrit leur composition.

## Étape 3 — Ajouter les sources à CMake

Ajouter les `.cpp` au dépôt ne suffit pas. Incluez
`src/Models/MyDomain/MySimpleModel.cpp` dans la liste de sources qui construit
`mimir_core` dans `CMakeLists.txt`, à côté des autres modèles.

Une erreur de lien sur le constructeur ou `buildFromConfig` indique
généralement que le `.cpp` n'est pas compilé dans la cible.

## Étape 4 — Convertir la configuration JSON

`ModelArchitectures.cpp` possède déjà le helper interne `jget`. Ne redéfinissez
pas un second template du même nom dans ce fichier. Ajoutez seulement les deux
fonctions propres au modèle :

```cpp
static MySimpleModel::Config mySimpleCfgFromJson(const json& cfg) {
    MySimpleModel::Config out;
    out.input_dim = jget<int>(cfg, "input_dim", out.input_dim);
    out.hidden_dim = jget<int>(cfg, "hidden_dim", out.hidden_dim);
    out.output_dim = jget<int>(cfg, "output_dim", out.output_dim);
    return out;
}

static json mySimpleDefaultConfigJson() {
    MySimpleModel::Config defaults;
    return json{
        {"input_dim", defaults.input_dim},
        {"hidden_dim", defaults.hidden_dim},
        {"output_dim", defaults.output_dim},
    };
}
```

Ajoutez également l'include de `MySimpleModel.hpp`.

## Étape 5 — Enregistrer l'architecture

Dans `Registry::ensureBuiltinsRegistered()`, ajoutez :

```cpp
entries_.emplace(
    "my_simple_model",
    Entry{
        "my_simple_model",
        "Minimal two-layer MLP",
        mySimpleDefaultConfigJson(),
        [](const json& cfg) -> std::shared_ptr<Model> {
            auto model = std::make_shared<MySimpleModel>();
            model->buildFromConfig(mySimpleCfgFromJson(cfg));
            return model;
        },
    }
);
```

N'affectez pas `modelConfig` une seconde fois dans la lambda. Après la factory,
`Registry::create` attache la configuration JSON fusionnée au modèle et
propage aussi `dtype`.

## Étape 6 — Compiler et inspecter

```bash
cmake --build build -j2

./bin/mimir --lua scripts/lua/tools/inspect_architectures.lua -- \
  --list my_simple_model --params --layers --stats
```

L'inspection doit montrer trois layers et deux blocs de paramètres `Linear`.

## Atelier autonome — Tester sa classe avant intégration

Pour isoler la classe du binaire principal, copiez les deux premiers blocs C++
dans un dossier de travail, sous les noms `MySimpleModel.hpp` et
`MySimpleModel.cpp`. Ajoutez ce `modele_main.cpp` :

```cpp
#include "MySimpleModel.hpp"
#include "Models/Registry/ModelArchitectures.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
int main() {
    using namespace ModelArchitectures;
    Registry::instance().registerArchitecture(Entry{
        "my_simple_model", "MLP du tutoriel",
        json{{"input_dim", 64}, {"hidden_dim", 128}, {"output_dim", 16}},
        [](const json& cfg) -> std::shared_ptr<Model> {
            auto model = std::make_shared<MySimpleModel>();
            model->buildFromConfig({cfg.at("input_dim").get<int>(),
                                    cfg.at("hidden_dim").get<int>(),
                                    cfg.at("output_dim").get<int>()});
            return model;
        }
    });
    auto model = ModelArchitectures::create("my_simple_model",
        json{{"input_dim", 4}, {"hidden_dim", 8}, {"output_dim", 2}});
    if (!dynamic_cast<MySimpleModel*>(model.get()) || model->totalParamCount() != 58)
        throw std::runtime_error("classe ou nombre de parametres incorrect");
    model->allocateParams();
    model->initializeWeights("xavier", 1337);
    const std::vector<float> input{0.1f, 0.2f, 0.3f, 0.4f};
    const auto output = model->forwardPass(input, false);
    if (output.size() != 2 || !std::isfinite(output[0]) || !std::isfinite(output[1]))
        throw std::runtime_error("sortie invalide");
    std::cout << "TUTORIAL_MODEL_OK params=58 outputs=2\n";
}
```

La méthode publique `registerArchitecture` permet ici un enregistrement local
au processus de test. L'entrée ne devient disponible dans `bin/mimir` qu'après
l'intégration des étapes 3 à 5. Les valeurs par défaut du registre sont
fusionnées avec les overrides `4 → 8 → 2` ; les deux couches linéaires comptent
`4*8+8 + 8*2+2 = 58` paramètres.

Avec une installation de développement Mímir contenant son package CMake,
ajoutez ce `CMakeLists.txt` dans le même dossier :

```cmake
cmake_minimum_required(VERSION 3.16)
project(atelier_modele LANGUAGES CXX)
find_package(Mimir CONFIG REQUIRED)
add_executable(tutoriel_modele MySimpleModel.cpp modele_main.cpp)
target_compile_features(tutoriel_modele PRIVATE cxx_std_17)
target_link_libraries(tutoriel_modele PRIVATE Mimir::Core)
```

```bash
cmake -S /tmp/atelier-modele -B /tmp/atelier-modele/build \
  -DCMAKE_PREFIX_PATH=/chemin/installation/mimir
cmake --build /tmp/atelier-modele/build -j2
OMP_NUM_THREADS=1 /tmp/atelier-modele/build/tutoriel_modele
```

Adaptez `/tmp/atelier-modele` à votre dossier et le préfixe à l'installation
réelle. Le résultat attendu est `TUTORIAL_MODEL_OK params=58 outputs=2`.
Ce contrôle exécute la factory, l'allocation et le forward natif ; il ne valide
pas encore le backward ni la reprise du nouveau modèle. Il emploie des erreurs
C++ explicites, actives aussi dans une compilation Release.

Le code de la classe et du programme a été compilé et exécuté contre une
archive CPU Mímir existante. Le package installé constitue une autre façon
de le lier et doit être disponible pour utiliser la recette CMake ci-dessus.

## Étape 7 — Ajouter les tests

Les tests du registre sont répartis entre
`Tests/test_registry_cfg_from_config.cpp`,
`Tests/test_registry_create_from_config.cpp` et
`Tests/test_registry_aliases.cpp`. Ils sont déclarés par
`Tests/CMakeLists.txt`. Vérifiez au minimum :

1. la présence de `my_simple_model` dans `ModelArchitectures::available()` ;
2. les valeurs de la configuration par défaut ;
3. la création avec overrides ;
4. le nombre et le câblage des layers ;
5. un cycle allocation, initialisation et passe avant ;
6. une sauvegarde/relecture si le modèle doit être sérialisable.

```bash
ctest --test-dir build --output-on-failure -R RegistryTest
```

## Exercices après intégration

- **Intermédiaire :** changez les dimensions via la configuration autorisée,
  sans ajouter ni recâbler de couches dans le script Lua. Comparez le nombre
  de paramètres attendu et celui du modèle.
- **Avancé :** entraînez sur une petite fixture synthétique, sauvegardez puis
  rechargez un checkpoint avec la même topologie. Comparez une sortie connue.
- **Expert :** ajoutez un cas de dimension invalide, une vérification des
  gradients et un test de sauvegarde/relecture. Modifiez la topologie dans la
  classe C++, puis vérifiez qu'une reprise incompatible est rejetée.

Ces exercices supposent que vous avez effectivement ajouté et compilé
`MySimpleModel` ; les fichiers pédagogiques ne sont pas installés par cette page.

## Erreurs fréquentes

> **Attention**
> `Model.create()` construit déjà le graphe via la factory du registre.
> `Model.build()` est conservé comme no-op de compatibilité dans le chemin
> moderne ; ne construisez pas le graphe une seconde fois depuis Lua.

- Graphe défini dans un script Lua plutôt que dans la classe dérivée.
- MPK utilisé comme garantie de compatibilité ou de production : son chargement
  reste expérimental et doit être validé sur la configuration concernée.
- Type de layer absent de `LayerRegistry`.
- Mauvais `params_count` pour un layer entraînable.
- Sortie d'un layer différente de l'entrée attendue par le suivant.
- Source `.cpp` absente de la cible CMake.
- Config par défaut et parser JSON utilisant des noms différents.

## Étapes suivantes

- [Coder un script Lua](03-Tuto-Coder-Script.md)
- [Ajouter une opération](05-Tuto-Ajouter-Op.md)
- [Guide du registre](../07-Devs/03-Config-And-Registry.md)
