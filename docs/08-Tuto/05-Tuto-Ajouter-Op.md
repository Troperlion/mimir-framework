# Ajouter une opération de layer : TutorialCube

Cet atelier ajoute une opération unaire `y=x³`, sa dérivée et ses tests dans
le chemin CPU natif. Vous partez du registre de types, raccordez le dispatcher,
puis utilisez ce layer dans une classe de modèle. Vous apprenez aussi pourquoi
un kernel correct ne suffit pas à garantir export, routage GPU ou entraînement.

`TutorialCube` est un nom d'atelier : **ce type n'est pas livré dans le
framework**. Les modifications ci-dessous sont celles que vous devez faire
dans votre branche. `Square`, `SquaredReLU` et `Multiply` existent déjà ; nous
utilisons un nom distinct pour éviter de les remplacer.

Aucun dataset, checkpoint externe ni GPU n'est nécessaire. Il faut connaître
les vecteurs C++, savoir recompiler Mímir et comprendre qu'un gradient amont
est la dérivée de la loss par rapport à la sortie du layer.

## Sur cette page

- [Choisir son niveau](#choisir-son-niveau)
- [1. Définir les valeurs et gradients attendus](#1-définir-les-valeurs-et-gradients-attendus)
- [2. Déclarer le type et son nom](#2-déclarer-le-type-et-son-nom)
- [3. Ajouter le calcul avant CPU](#3-ajouter-le-calcul-avant-cpu)
- [4. Ajouter le calcul arrière CPU](#4-ajouter-le-calcul-arrière-cpu)
- [5. Exécuter un test numérique complet](#5-exécuter-un-test-numérique-complet)
- [6. Brancher le layer dans une classe de modèle](#6-brancher-le-layer-dans-une-classe-de-modèle)
- [7. Vérifier les autres contrats du moteur](#7-vérifier-les-autres-contrats-du-moteur)
- [Exercices et dépannage](#exercices-et-dépannage)

## Choisir son niveau

| Niveau | Travail | Critère de passage |
| --- | --- | --- |
| Découverte | Partie 1 et trace de `Multiply` | Expliquer la différence entre sortie, gradient amont et gradient d'entrée |
| Intermédiaire | Parties 2–5 | Le type est reconnu et les calculs CPU passent leurs tests |
| Avancé | Parties 6–7 | Une classe enregistrée exécute le layer, rétropropage et retrouve ses sorties après relecture |
| Expert | Extension matérielle et planner | Capacités exactes, parité CPU/GPU, routage vérifié et export explicitement pris en charge |

## 1. Définir les valeurs et gradients attendus

Notre opération ne possède aucun paramètre entraînable. Elle reçoit un seul
vecteur FLOAT32, conserve sa longueur et produit un seul vecteur. Les vecteurs
vides sont valides. Une entrée non finie, une mauvaise arité ou un résultat
qui dépasse FLOAT32 sont refusés.

Pour chaque élément :

\[
y_i=x_i^3,\qquad
\frac{\partial L}{\partial x_i}=3x_i^2\,g_i,
\quad g_i=\frac{\partial L}{\partial y_i}.
\]

Avec `x=[-2,-0.5,0,1.5]` et `g=[0.5,-1,2,0.25]`, vous devez obtenir :

| Valeur | Résultat |
| --- | --- |
| Sortie `y` | `[-8,-0.125,0,3.375]` |
| Gradient d'entrée `dx` | `[6,-0.75,0,1.6875]` |
| Poids et gradients de poids | Aucun |

Pour comprendre une opération binaire existante, trouvez `Multiply` dans
[RuntimeLayerDispatch.hpp](../../src/runtimes/cpu/RuntimeLayerDispatch.hpp).
Ses deux gradients sont `da=g*b` et `db=g*a`. Notre opération possède une seule
entrée ; retourner deux gradients ici serait une erreur de contrat.

## 2. Déclarer le type et son nom

Dans [LayerTypes.hpp](../../src/LayerTypes.hpp), faites **quatre ajouts**.
Les blocs suivants sont des extraits à insérer, pas des fichiers complets.

1. Ajoutez la valeur à la fin de `enum class LayerType`, juste avant `UNKNOWN`.
   Cela conserve les identités numériques des types déjà présents :

```cpp
    TutorialCube,
    UNKNOWN
```

2. Ajoutez cette entrée à la table de `LayerRegistry::string_to_type` :

```cpp
        {"TutorialCube", LayerType::TutorialCube},
```

3. Ajoutez à `LayerRegistry::type_to_string` :

```cpp
    case LayerType::TutorialCube:
        return "TutorialCube";
```

4. Ajoutez `"TutorialCube"` à la liste renvoyée par
   `LayerRegistry::get_all_supported_types`.

Vous n'avez besoin d'aucun champ supplémentaire dans `Layer`, puisque
l'opération est sans poids et sans option. Si vous ajoutez ensuite une option
comme un exposant configurable, définissez sa valeur par défaut, sa validation
et sa sérialisation ; ne réutilisez pas un champ sans rapport avec ce calcul.

**À vérifier :** `string_to_type("TutorialCube")` doit donner votre enum et
`type_to_string` doit rendre le même nom. L'alias minuscule n'est pas ajouté
automatiquement : ajoutez-le à `normalize_type` seulement si vous le souhaitez.

## 3. Ajouter le calcul avant CPU

Le fichier
[RuntimeLayerDispatch.hpp](../../src/runtimes/cpu/RuntimeLayerDispatch.hpp)
contient la fonction inline `RuntimeLayerDispatch::cpu_forward_layer`.

Insérez le bloc suivant **avant son `outputs.clear()` générique**, après les
chemins spécialisés précédents. À cet endroit, `x` est déjà la référence à
la première entrée, initialisée par la fonction. Ne placez pas le bloc dans
une autre fonction ni dans le dispatcher GPU.

```cpp
    if (layer.type_enum == LayerType::TutorialCube) {
        if (inputs.size() != 1 || !inputs[0] || layer.getWeightsSize() != 0)
            return false;
        std::vector<std::vector<float>> staged(1, std::vector<float>(x.size()));
        for (size_t i = 0; i < x.size(); ++i) {
            if (!std::isfinite(x[i])) return false;
            staged[0][i] = x[i] * x[i] * x[i];
            if (!std::isfinite(staged[0][i])) return false;
        }
        outputs.swap(staged);
        return true;
    }
```

La fonction crée un temporaire et ne remplace `outputs` qu'après le dernier
contrôle. Un retour `false` conserve donc la sentinelle utilisée par le test.
Placer le bloc après le `outputs.clear()` ferait échouer cette propriété.
La multiplication peut déborder même si l'entrée est finie : le second
`isfinite` contrôle le résultat du calcul.

Les votes CPU actuels acceptent tous les types de l'intervalle
`[Conv2d, UNKNOWN)`. Le type ajouté avant `UNKNOWN` entre donc dans cet
intervalle ; il faut impérativement livrer son calcul avant **et** arrière
dans le même changement. N'ajoutez pas de capacité GPU pour ce layer CPU.

## 4. Ajouter le calcul arrière CPU

Dans `RuntimeLayerDispatch::cpu_backward_layer`, insérez ce bloc **avant le
`grad_inputs.clear()` générique**. Le chemin accepte exactement un gradient
de sortie, de même longueur que l'entrée.

```cpp
    if (layer.type_enum == LayerType::TutorialCube) {
        if (inputs.size() != 1 || !inputs[0] || grad_outputs.size() != 1 ||
            !grad_outputs[0] || layer.getWeightsSize() != 0 ||
            inputs[0]->size() != grad_outputs[0]->size()) return false;
        const auto &x = *inputs[0];
        const auto &dy = *grad_outputs[0];
        std::vector<std::vector<float>> staged(1, std::vector<float>(x.size()));
        for (size_t i = 0; i < x.size(); ++i) {
            if (!std::isfinite(x[i]) || !std::isfinite(dy[i])) return false;
            staged[0][i] = 3.f * x[i] * x[i] * dy[i];
            if (!std::isfinite(staged[0][i])) return false;
        }
        grad_inputs.swap(staged);
        return true;
    }
```

Le calcul multiplie bien par le gradient amont `dy`. Il ne remet pas les poids
à jour : c'est le rôle de l'optimiseur, traité dans
[l'atelier des optimiseurs](19-Tuto-Ajouter-Optimiseur.md).
Pour une opération avec paramètres, les gradients de poids devraient être
accumulés selon le stockage de `Layer` ; ce besoin n'existe pas pour le cube.

## 5. Exécuter un test numérique complet

Créez `Tests/test_tutorial_cube.cpp` avec le programme suivant. Comme le type
n'est pas fourni, il ne compilera qu'après les ajouts des parties 2–4.
Les vérifications restent actives même sous `-DNDEBUG`.

```cpp
#include "Layers.hpp"
#include "runtimes/cpu/CpuRuntime.hpp"
#include <stdexcept>
#include <cmath>
#include <iostream>
#include <limits>

static void require(bool condition) {
    if (!condition) throw std::runtime_error("tutorial contract failed");
}

int main() {
    Layer layer;
    layer.type = "TutorialCube";
    layer.type_enum = LayerRegistry::string_to_type(layer.type);
    require(layer.type_enum == LayerType::TutorialCube);
    require(LayerRegistry::type_to_string(layer.type_enum) == layer.type);
    CpuRuntime cpu;
    require(cpu.initialize(RuntimeConfig{}));
    std::vector<float> x{-2.f, -.5f, 0.f, 1.5f}, dy{.5f, -1.f, 2.f, .25f};
    std::vector<std::vector<float>> output, gradient;
    require(cpu.forwardLayer({&x}, output, layer, true));
    require(output == std::vector<std::vector<float>>({{-8.f, -.125f, 0.f, 3.375f}}));
    require(cpu.backwardLayer({&x}, {&dy}, gradient, layer, true));
    require(gradient == std::vector<std::vector<float>>({{6.f, -.75f, 0.f, 1.6875f}}));

    auto objective = [&]() {
        std::vector<std::vector<float>> y;
        require(cpu.forwardLayer({&x}, y, layer, true));
        double loss = 0.;
        for (size_t i = 0; i < x.size(); ++i) loss += double(y[0][i]) * dy[i];
        return loss;
    };
    const float h = 1e-3f;
    for (size_t i = 0; i < x.size(); ++i) {
        const float original = x[i];
        x[i] = original + h; const double plus = objective();
        x[i] = original - h; const double minus = objective();
        x[i] = original;
        const double numerical = (plus - minus) / (2 * h);
        require(std::fabs(numerical - gradient[0][i]) < 3e-3);
    }

    const std::vector<std::vector<float>> sentinel{{99.f}};
    output = sentinel;
    require(!cpu.forwardLayer({&x, &x}, output, layer, false));
    require(output == sentinel);
    auto invalid = x; invalid[0] = std::numeric_limits<float>::quiet_NaN();
    require(!cpu.forwardLayer({&invalid}, output, layer, false));
    require(output == sentinel);
    invalid[0] = std::numeric_limits<float>::max();
    require(!cpu.forwardLayer({&invalid}, output, layer, false));
    require(output == sentinel);
    std::vector<float> wrong_gradient{1};
    gradient = sentinel;
    require(!cpu.backwardLayer({&x}, {&wrong_gradient}, gradient, layer, true));
    require(gradient == sentinel);
    std::vector<float> empty;
    require(cpu.forwardLayer({&empty}, output, layer, false));
    require(output.size() == 1 && output[0].empty());
    require(cpu.backwardLayer({&empty}, {&empty}, gradient, layer, true));
    require(gradient.size() == 1 && gradient[0].empty());
    std::cout << "TUTORIAL_CUBE_OK forward backward differences_finies refus empty\n";
}
```

Le test ne dérive pas une loss MSE implicite. Il définit explicitement
`L(x)=somme(cube(x)[i]*dy[i])`, puis approche chaque dérivée avec un pas
`h=1e-3`. La tolérance absolue `3e-3` est choisie pour ces petites valeurs en
FLOAT32 ; elle ne constitue pas un seuil universel pour toute architecture.

Ajoutez à [Tests/CMakeLists.txt](../../Tests/CMakeLists.txt) :

```cmake
mimir_add_test(RuntimeTest.TutorialCube test_tutorial_cube.cpp)
```

Reconfigurez, compilez et lancez le test après vos modifications de source :

```bash
./config.sh --target native --gui NONE --no-ide --non-interactive \
  --skip-system-deps --build-dir build-tutorial \
  --enable MIMIR_ENABLE_TESTS --disable ENABLE_VULKAN --disable ENABLE_OPENCL \
  --disable ENABLE_CUDA --disable ENABLE_ROCM --disable MIMIR_AUTO_DETECT_GPU_BACKENDS
cmake --build build-tutorial --target RuntimeTest.TutorialCube --parallel 2
OMP_NUM_THREADS=1 ctest --test-dir build-tutorial -V -R '^RuntimeTest\.TutorialCube$'
```

Le résultat attendu est le code `0` et :

```text
TUTORIAL_CUBE_OK forward backward differences_finies refus empty
```

Ce chemin a été vérifié dans une copie temporaire des en-têtes et du
`CpuRuntime.cpp` du checkout : le type, les conversions et les deux blocs ont
été insérés, compilés et exécutés avec ce test. Les sources du framework de
travail n'ont pas reçu `TutorialCube`. Cette validation porte sur le contrat
CPU ; elle ne prétend pas intégrer ce type aux modèles, exports et GPU à votre
place.

## 6. Brancher le layer dans une classe de modèle

Suivez le [tutoriel de classe native](02-Tuto-Ajouter-Modele.md), puis ajoutez
cet extrait dans sa méthode de construction. Le tenseur
`"example/preactivation"` doit réellement être produit par une couche
précédente de cette même architecture.

```cpp
model.push("example/cube", "TutorialCube", 0);
if (auto *layer = model.getLayerByName("example/cube")) {
    layer->inputs = {"example/preactivation"};
    layer->output = "x";
}
```

`params_count` vaut zéro. Recompilez tout le framework après un changement
d'enum ; ne mélangez pas une ancienne bibliothèque avec les nouveaux en-têtes.
Le script Lua ou le fichier JSON sélectionne ensuite votre classe enregistrée
et sa configuration. Il n'a pas à reconstruire cette topologie native.

Le test précédent ne remplace pas un test de modèle. Ajoutez une petite
architecture enregistrée avec un Linear avant le cube, faites `forward`,
`backward`, puis une mise à jour. Vérifiez que le gradient atteint les poids du
Linear et qu'un checkpoint rechargé retrouve la même sortie.

Pour un simple test à un seul cube, les valeurs doivent être exactement celles
de la partie 1. Le cube n'a aucun poids à apprendre ; un apprentissage ne peut
être observé que dans ses couches entraînables voisines.

## 7. Vérifier les autres contrats du moteur

| Surface | Action nécessaire ou contrôle |
| --- | --- |
| Autograd de modèle | Vérifier le nombre de gradients, les branches et l'accumulation dans le modèle complet |
| Formes et mémoire | Conserver la longueur ; vérifier les tailles calculées et les buffers du plan sur votre graphe |
| Sérialisation native | `LayerMetadata.hpp` reconstruit `type_enum` à partir de `type` ; tester le nom et un vrai aller-retour du modèle |
| Attributs supplémentaires | Les ajouter aux champs lus/écrits dans `src/Serialization/LayerMetadata.hpp` s'ils apparaissent dans une variante |
| ONNX et MPK | Examiner les mappings propres aux formats ; le support natif ne crée pas un mapping d'export automatiquement |
| Backends GPU | Laisser `Unsupported`/le repli tant que kernels et gradients ne sont pas implémentés et testés |
| Planner et fusion | Garder le chemin ordinaire comme référence ; étendre règles et identifiants seulement pour un chemin fusionné réellement pris en charge |
| Viz | Ajouter éventuellement le type aux candidats de capture de `Model.cpp` ; une vignette n'est pas requise pour le calcul |
| Bridges | Un modèle enregistré peut utiliser le layer sans nouveau wrapper ; une API directe de l'opération exige son contrat et ses adaptateurs |

N'insérez pas arbitrairement ce type dans les codes d'opérations portables ou
la table `RuntimePrimer` : cela annoncerait un kernel qui n'existe pas. Pour
un port matériel, suivez le [tutoriel runtime](04-Tuto-Modifier-Ou-Ajouter-Runtime.md)
et prouvez séparément les résultats, gradients et le runtime sélectionné.

Une fois le test d'atelier réussi, les tests existants suivants donnent des
points de contrôle ciblés, à construire dans le même arbre si nécessaire :

```bash
cmake --build build-tutorial --target AutogradTest.Numerical \
  AutogradTest.RuntimeDispatch AutogradTest.ModelRuntime --parallel 2
OMP_NUM_THREADS=1 ctest --test-dir build-tutorial --output-on-failure \
  -R '^AutogradTest\.(Numerical|RuntimeDispatch|ModelRuntime)$'
```

Ils contrôlent leurs cas déjà enregistrés. Pour couvrir votre cube dans un
modèle, ajoutez explicitement son cas au test : faire passer une suite qui ne
l'appelle jamais ne valide pas l'extension.

## Exercices et dépannage

| Niveau | Exercice | Résultat attendu |
| --- | --- | --- |
| Découverte | Recalculer `dx` avec un gradient amont tout à `1` | `[12,0.75,0,6.75]` |
| Intermédiaire | Tester un gradient contenant NaN et un layer avec des poids | `false` ; aucun gradient partiel publié |
| Avancé | Placer le cube sur deux branches qui rejoignent une somme | Le gradient du producteur additionne les contributions des branches |
| Expert | Ajouter un kernel et son backward sur un GPU choisi | Parité numérique et preuve de sélection sur ce matériel, pas seulement compilation |

| Problème | Cause à rechercher |
| --- | --- |
| `TutorialCube` reste `UNKNOWN` | Conversion chaîne→enum manquante ou ancien binaire encore utilisé |
| Le forward marche, aucun gradient n'arrive | Branche backward absente, mauvais nom d'entrée ou mauvais nombre de gradients |
| Gradient trois fois trop petit/grand | Dérivée `3*x²*dy` et convention de réduction de la loss |
| Les sorties changent lors d'un refus | Bloc placé après un `clear` ou publication du résultat avant la validation finale |
| Un export échoue alors que le CPU calcule | Mapping du format non ajouté ; ce n'est pas le même contrat |

## Étapes suivantes

- [Créer le modèle qui emploie le layer](02-Tuto-Ajouter-Modele.md)
- [Écrire le runtime de son calcul](04-Tuto-Modifier-Ou-Ajouter-Runtime.md)
- [Comprendre l'autograd natif](../04-Architecture-Internals/13-Autograd-Gradients.md)
- [Référence des layers](../04-Architecture-Internals/14-Layers-And-Ops.md)
