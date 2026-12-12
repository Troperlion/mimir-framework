# Écrire et intégrer un runtime

Cet atelier construit un runtime CPU qui exécute `Add`, ses deux gradients et
un refus propre. Vous le faites ensuite sélectionner par le véritable routeur
Mímir et vérifiez le repli vers `CpuRuntime`. La dernière partie explique ce qui
change pour ajouter un backend matériel durable au framework.

Aucun dataset ni checkpoint n'est nécessaire. L'exemple ne demande aucun GPU :
`TEACHING_CPU` effectue ses additions sur le processeur, sans revendiquer une
accélération. Il s'agit de code à créer pendant l'atelier, pas d'un backend
livré avec Mímir.

## Sur cette page

- [Choisir son niveau](#choisir-son-niveau)
- [1. Suivre une opération existante](#1-suivre-une-opération-existante)
- [2. Écrire un runtime CPU complet](#2-écrire-un-runtime-cpu-complet)
- [3. Compiler et vérifier son routage](#3-compiler-et-vérifier-son-routage)
- [4. Passer du prototype au backend intégré](#4-passer-du-prototype-au-backend-intégré)
- [5. Porter le calcul vers du matériel](#5-porter-le-calcul-vers-du-matériel)
- [Exercices et critères de passage](#exercices-et-critères-de-passage)
- [Dépanner](#dépanner)

## Choisir son niveau

| Niveau | Prérequis | Travail | Vous avez réussi lorsque… |
| --- | --- | --- | --- |
| Découverte | Lire une fonction C++ et un vecteur | Partie 1, puis lecture du test | Vous distinguez graphe, capacité et exécution. |
| Intermédiaire | Classes, héritage, compilation C++17 | Parties 2–3 | Le routeur sélectionne votre objet, les valeurs et les gradients sont corrects. |
| Avancé | Tests numériques et durée de vie des ressources | Partie 4 | Le backend est initialisé, configurable et intégré sans perdre le CPU de secours. |
| Expert | API du périphérique et kernels | Partie 5 | Les traces et mesures prouvent l'exécution sur le matériel annoncé. |

Un [modèle natif](02-Tuto-Ajouter-Modele.md) décrit les couches et leurs liens.
Un runtime exécute leurs opérations. Un nouveau runtime n'ajoute pas, à lui
seul, un nouveau type de layer ; cet autre travail est traité dans
[l'atelier des opérations](05-Tuto-Ajouter-Op.md).

## 1. Suivre une opération existante

1. Ouvrez [AbstractRuntime.hpp](../../src/runtimes/AbstractRuntime.hpp) :
   repérez `initialize`, `forwardLayer`, `backwardLayer` et les requêtes de
   capacité. Une capacité est un engagement du backend pour une opération.
2. Dans [CpuRuntime.cpp](../../src/runtimes/cpu/CpuRuntime.cpp), suivez
   `forwardLayer` vers `RuntimeLayerDispatch::cpu_forward_layer`.
3. Dans [RuntimeLayerDispatch.hpp](../../src/runtimes/cpu/RuntimeLayerDispatch.hpp),
   trouvez `case LayerType::Add`, puis sa passe arrière. Pour `y=a+b`, un
   gradient amont `g` produit `da=g` et `db=g`.
4. Dans [RuntimeRouter.cpp](../../src/runtimes/RuntimeRouter.cpp), repérez la
   requête de capacité, le calcul dans une sortie temporaire et
   `selected_runtime`. Ce dernier identifie l'objet qui a exécuté le calcul.

L'ordre standard est ROCm, CUDA, Vulkan, OpenCL, TPU si sa session est fournie,
puis CPU. La calibration peut affiner le choix selon la politique active ;
notre test impose `MIMIR_PLANNER_MODE=static` pour isoler le contrat.

`Unsupported` signifie que le backend refuse. `HostFallback` décrit un chemin
hôte d'un autre backend ; ce n'est pas une preuve de kernel GPU. `Native`
signifie ici « implémenté par ce runtime » : notre runtime est bien **CPU**.
`NativeOptimized` ne doit pas servir à annoncer une optimisation non mesurée.

## 2. Écrire un runtime CPU complet

Créez `Tests/test_tutorial_runtime.cpp` avec le bloc complet ci-dessous.
Il contient la classe et son programme de vérification. Il n'est pas présent
avant que vous réalisiez cette étape.

Le contrat choisi est volontairement petit : deux vecteurs FLOAT32 de même
longueur, une sortie, aucun poids et des résultats finis. Les vecteurs vides
sont acceptés. Une forme invalide, une valeur non finie ou un dépassement
numérique retourne `false`. Le résultat est construit dans `staged`, puis
publié en une seule fois.

```cpp
#include "Layers.hpp"
#include "runtimes/AbstractRuntime.hpp"
#include "runtimes/RuntimeRouter.hpp"
#include "runtimes/cpu/CpuRuntime.hpp"
#include <stdexcept>
#include <cmath>
#include <iostream>
#include <limits>

static void require(bool condition) {
    if (!condition) throw std::runtime_error("tutorial contract failed");
}

using Values = std::vector<float>;
using Inputs = std::vector<const Values *>;
using Outputs = std::vector<Values>;

// Ce runtime effectue réellement son calcul sur le CPU.
class TeachingAddRuntime final : public AbstractRuntime {
    bool ready_ = false;
    bool valid(const Inputs &x, const Layer &layer) const {
        if (!ready_ || config_.disabled || layer.type_enum != LayerType::Add ||
            layer.getWeightsSize() != 0 || x.size() != 2 || !x[0] || !x[1] ||
            x[0]->size() != x[1]->size()) return false;
        for (const auto *v : x)
            for (float value : *v) if (!std::isfinite(value)) return false;
        return true;
    }
public:
    const char *name() const override { return "TEACHING_CPU"; }
    bool initialize(const RuntimeConfig &cfg) override {
        config_ = cfg;
        return ready_ = !cfg.disabled;
    }
    void shutdown() override { ready_ = false; }
    bool isInitialized() const override { return ready_; }
    bool supportsForwardLayerType(LayerType t) const override { return t == LayerType::Add; }
    bool supportsBackwardLayerType(LayerType t) const override { return t == LayerType::Add; }
    bool linearForward(const float *, const float *, const float *, float *, int, int, int) override {
        return false;
    }
    RuntimeCapabilityLevel queryForwardOperationCapability(
        const Layer &layer, const Inputs &x, bool) const override {
        return valid(x, layer) ? RuntimeCapabilityLevel::Native : RuntimeCapabilityLevel::Unsupported;
    }
    RuntimeCapabilityLevel queryBackwardOperationCapability(
        const Layer &layer, const Inputs &x, const Inputs &g, bool) const override {
        if (!valid(x, layer) || g.size() != 1 || !g[0] || g[0]->size() != x[0]->size())
            return RuntimeCapabilityLevel::Unsupported;
        for (float value : *g[0])
            if (!std::isfinite(value)) return RuntimeCapabilityLevel::Unsupported;
        return RuntimeCapabilityLevel::Native;
    }
    bool forwardLayer(const Inputs &x, Outputs &y, const Layer &layer, bool training) override {
        if (!runtimeCapabilityIsNative(queryForwardOperationCapability(layer, x, training))) return false;
        Outputs staged(1, Values(x[0]->size()));
        for (size_t i = 0; i < staged[0].size(); ++i) {
            staged[0][i] = (*x[0])[i] + (*x[1])[i];
            if (!std::isfinite(staged[0][i])) return false;
        }
        y.swap(staged);
        return true;
    }
    bool backwardLayer(const Inputs &x, const Inputs &g, Outputs &dx,
                       Layer &layer, bool training) override {
        if (!runtimeCapabilityIsNative(queryBackwardOperationCapability(layer, x, g, training)))
            return false;
        Outputs staged{*g[0], *g[0]};
        dx.swap(staged);
        return true;
    }
};

int main() {
    TeachingAddRuntime teaching;
    RuntimeConfig cfg;
    require(teaching.initialize(cfg));
    Layer add;
    add.type = "Add";
    add.type_enum = LayerType::Add;
    Values a{1, 2, -1}, b{3, -2, 4}, gradient{.5f, -1, 2};
    Inputs input{&a, &b};
    Outputs output;
    AbstractRuntime *selected = nullptr;

    auto &router = RuntimeRouter::instance();
    router.setActivators({}, {}, {}, {}, {});
    // Remplacement CPU isolé dans ce programme de test.
    router.setRuntimes(nullptr, nullptr, nullptr, nullptr, &teaching);
    require(router.dispatchForwardLayer(input, output, add, true, &selected));
    require(selected == &teaching && output == Outputs({{4, 0, 3}}));
    Outputs gradients;
    require(router.dispatchBackwardLayer(input, {&gradient}, gradients, add, true, &selected));
    require(selected == &teaching && gradients == Outputs({gradient, gradient}));

    Outputs sentinel{{99}};
    Values shorter{1};
    require(!teaching.forwardLayer({&a, &shorter}, sentinel, add, false));
    require(sentinel == Outputs({{99}})); // Le refus direct ne publie rien.
    Values huge{std::numeric_limits<float>::max()};
    require(!teaching.forwardLayer({&huge, &huge}, sentinel, add, false));
    require(sentinel == Outputs({{99}}));

    CpuRuntime cpu;
    require(cpu.initialize(cfg));
    Layer relu;
    relu.type = "ReLU";
    relu.type_enum = LayerType::ReLU;
    // Route locale ordonnée : le runtime didactique refuse ReLU, le CPU accepte.
    require(AbstractRuntime::dispatchForwardLayer({&teaching, &cpu}, {&a},
                                                 output, relu, false, &selected));
    require(selected == &cpu && output == Outputs({{1, 2, 0}}));
    teaching.shutdown();
    require(AbstractRuntime::dispatchForwardLayer({&teaching, &cpu}, input,
                                                 output, add, false, &selected));
    require(selected == &cpu && output == Outputs({{4, 0, 3}}));
    router.setRuntimes(nullptr, nullptr, nullptr, nullptr, nullptr);
    std::cout << "TUTORIAL_RUNTIME_OK forward backward refus fallback selected_runtime\n";
}
```

La méthode `linearForward` refuse explicitement les matrices : implémenter
`Add` ne lui donne pas le droit d'annoncer un support Linear. Les requêtes
par opération vérifient les formes, au-delà des votes par famille de layer.
`initialize` conserve `RuntimeConfig` et respecte `disabled`.

Le test place le runtime dans l'emplacement **CPU** du routeur, dans un
processus isolé ; il ne le déguise pas en Vulkan. Les essais suivants utilisent
la surcharge de dispatch avec une liste ordonnée de runtimes pour prouver le
repli sur le vrai `CpuRuntime`. Le test désinstalle son pointeur du singleton
avant de détruire les objets.

Le refus direct conserve le vecteur sentinelle `{99}`. Le routeur, lui, vide sa
sortie au début de la requête et interroge chaque backend avec un temporaire :
ne demandez pas que l'ancienne sortie d'une requête routée soit conservée.

## 3. Compiler et vérifier son routage

Prérequis : les dépendances natives CPU sont installées et votre checkout
compile déjà. Les commandes suivantes supposent que vous avez ajouté le
fichier précédent. Elles ne téléchargent pas de dataset.

Ajoutez à [Tests/CMakeLists.txt](../../Tests/CMakeLists.txt), où
`mimir_add_test` est défini :

```cmake
mimir_add_test(RuntimeTest.TutorialAdd test_tutorial_runtime.cpp)
```

Configurez et construisez uniquement le test :

```bash
./config.sh --target native --gui NONE --no-ide --non-interactive \
  --skip-system-deps --build-dir build-tutorial \
  --enable MIMIR_ENABLE_TESTS --disable ENABLE_VULKAN --disable ENABLE_OPENCL \
  --disable ENABLE_CUDA --disable ENABLE_ROCM --disable MIMIR_AUTO_DETECT_GPU_BACKENDS
cmake --build build-tutorial --target RuntimeTest.TutorialAdd --parallel 2
MIMIR_RUNTIME_AUTOTUNE=0 MIMIR_PLANNER_MODE=static OMP_NUM_THREADS=1 \
  ctest --test-dir build-tutorial -V -R '^RuntimeTest\.TutorialAdd$'
```

Le test doit sortir avec le code `0` et afficher :

```text
TUTORIAL_RUNTIME_OK forward backward refus fallback selected_runtime
```

Le marqueur signifie que les contrôles du programme ont passé : sortie
`[4,0,3]`, deux gradients égaux au gradient amont, refus sans publication et
sélection effective du runtime de secours. Les contrôles restent actifs dans
une compilation `Release`, car ils n'utilisent pas `assert` et `NDEBUG`.

Le bloc C++ a été compilé et exécuté contre une archive native CPU du checkout,
y compris avec `-DNDEBUG`. Cela valide le prototype et ses appels de routage ;
les commandes CMake exigent toujours les ajouts indiqués dans votre arbre.

## 4. Passer du prototype au backend intégré

Pour garder un backend CPU partiel, préférez d'abord enrichir `CpuRuntime` ou
ses kernels : remplacer globalement le CPU par notre objet ferait refuser
toutes les opérations qu'il ne connaît pas. Notre remplacement isolé sert au
test, pas à l'entraînement d'une architecture complète.

Pour une nouvelle famille matérielle, procédez dans cet ordre :

1. Déplacez la classe dans `src/runtimes/<backend>/` et définissez son identité,
   ses options de périphérique et la propriété de ses allocations.
2. Ajoutez ses sources et dépendances conditionnelles dans `CMakeLists.txt`.
   Une option désactivée doit laisser compiler et lier le projet sans son SDK.
3. Ajoutez une identité à `RuntimeKind` si la famille n'existe pas. Vérifiez ses
   conversions et usages, au lieu de détourner un nom GPU existant.
4. Étendez les emplacements de `RuntimeRouter::setRuntimes`, ses activateurs et
   sa priorité si vous ajoutez une septième famille. Les deux surcharges
   actuelles représentent six emplacements, dont la session TPU ; il n'existe
   pas de `registerRuntime` générique à appeler.
5. Reliez l'objet et sa durée de vie à l'initialisation du framework dans
   `Model.cpp`, en gardant les autres runtimes et le CPU de secours.
6. Ajoutez les tests d'initialisation, d'échec matériel, de changement de
   configuration et d'arrêt. Ensuite seulement, activez le backend pour un
   modèle enregistré et contrôlez `selected_runtime`.

Si vous fournissez un runtime GPU **statique bare metal**, le contrat local de
[fournisseur statique](../../src/runtimes/baremetal/README.md) fournit une autre
intégration par factory `AbstractRuntime*`. Vérifiez son statut de publication
et son ABI ; ce mécanisme ne remplace pas l'écriture du pilote matériel.

## 5. Porter le calcul vers du matériel

Gardez les validations et le contrat du prototype, puis remplacez sa boucle
par des allocations, transferts et lancements de kernels du périphérique.
`true` exige une opération terminée et une sortie entièrement disponible selon
le contrat du routeur ; un lancement asynchrone encore en échec ne suffit pas.

Comparez trois choses séparément :

| Contrôle | Preuve recherchée |
| --- | --- |
| Résultats et gradients | Oracle CPU, erreurs absolues/relatives, différences finies sur de petites tailles |
| Routage | Objet sélectionné, runtime initialisé, refus et repli explicites |
| Performance | Transferts, synchronisation, échauffement, médiane et mémoire sur le périphérique réel |

Commencez par un seul kernel et une forme bornée. N'annoncez pas une capacité
pour toute une famille si seuls certains cas fonctionnent. Ne remplacez pas un
kernel manquant par une boucle CPU en conservant une étiquette « GPU natif ».
Un benchmark global sans preuve du backend choisi ne valide pas ce port.

## Exercices et critères de passage

| Niveau | Exercice | Vérification |
| --- | --- | --- |
| Intermédiaire | Ajouter les cas vide, pointeur nul et NaN au programme | Réponses cohérentes au contrat ; refus direct sans mutation |
| Avancé | Ajouter `Subtract` avec ses gradients | Pour `a-b`, `da=g` et `db=-g` ; le CPU de secours reste disponible |
| Avancé | Tester `RuntimeConfig.disabled=true` | Initialisation refusée, aucun calcul et aucun pointeur choisi vers ce runtime |
| Expert | Porter une opération sur le matériel visé | Même oracle et gradients ; traces de sélection et mesures propres à ce matériel |

Pour `Subtract`, modifiez ensemble les votes, les requêtes de capacité et les
passes avant/arrière. Changer seulement le `switch` de calcul laisse le
routeur ignorer votre implémentation.

## Dépanner

| Symptôme | Point à examiner |
| --- | --- |
| Runtime jamais sélectionné | Objet vivant et initialisé, capacité de l'opération, formes et politique du routeur |
| Sortie correcte mais CPU sélectionné | Votre backend a refusé ou échoué ; le résultat seul ne prouve pas la route |
| Gradient absent | Vote backward, nombre des gradients d'entrée et formes du gradient amont |
| Lien impossible SDK désactivé | Sources, macros ou bibliothèques ajoutées sans condition CMake |
| Test CTest introuvable | Fichier et ligne `mimir_add_test` réellement ajoutés, puis CMake reconfiguré |

## Étapes suivantes

- [Ajouter un type de layer et ses gradients](05-Tuto-Ajouter-Op.md)
- [Créer une architecture native](02-Tuto-Ajouter-Modele.md)
- [Référence des runtimes](../07-Devs/04-Runtime-Development.md)
- [Mesurer planner, mémoire et runtimes](15-Tuto-Memoire-Performances-Runtimes.md)
