# Utiliser puis ajouter un optimiseur

Un optimiseur transforme les gradients en une mise à jour des poids. Cet
atelier commence par SGD déjà disponible, puis ajoute un algorithme pédagogique
`sign_sgd` au chemin natif C++ de Mímir. Il ne faut pas confondre calculer un
nouveau gradient, ajouter un optimiseur et modifier le scheduler du taux
d’apprentissage : ces opérations interviennent à des endroits différents.

## Choisir son parcours

| Niveau | Prérequis | Travail et preuve de réussite |
| --- | --- | --- |
| 1 — Utilisateur | Lancer un script Lua | Entraîner un petit MLP avec SGD, sans dataset |
| 2 — Développeur | Lire un tableau de flottants et une boucle C++ | Retrouver poids, gradients, moments et compteur de pas |
| 3 — Extension CPU | Modifier un enum et un `switch` | Ajouter `sign_sgd`, vérifier sa formule et ses refus |
| 4 — Maintenance moteur | Sérialisation et runtimes | Reprendre exactement un checkpoint et empêcher un backend de calculer le mauvais algorithme |

Le niveau 1 fonctionne avec Mímir existant. **`sign_sgd` n’est pas livré** : les
niveaux suivants expliquent les modifications que vous devez réaliser sur une
branche de travail. Aucun appel de cet algorithme n’est censé réussir avant
son intégration complète.

## Sur cette page

- [1. Faire une mise à jour observable](#1-faire-une-mise-à-jour-observable)
- [2. Suivre une mise à jour dans le moteur](#2-suivre-une-mise-à-jour-dans-le-moteur)
- [3. Définir et tester SignSGD](#3-définir-et-tester-signsgd)
- [4. Relier le nouvel algorithme au modèle](#4-relier-le-nouvel-algorithme-au-modèle)
- [5. Conserver une reprise exacte](#5-conserver-une-reprise-exacte)
- [6. Étendre les autres runtimes](#6-étendre-les-autres-runtimes)
- [7. Vérifier l’intégration](#7-vérifier-lintégration)

## 1. Faire une mise à jour observable

Prérequis : un binaire utilisable par `./run_mimir.sh`. Depuis la racine,
enregistrez ce script dans `/tmp/mimir-tuto-optimiseur.lua` :

```lua
assert(Mimir.Model.create("basic_mlp", {
    input_dim = 2, hidden_dim = 4, output_dim = 1, hidden_layers = 1
}))
assert(Mimir.Model.set_hardware(false))
assert(Mimir.Model.allocate_params())
assert(Mimir.Model.init_weights("xavier", 1337))
local input = {__input__ = {1.0, -1.0}}
local initial
for step = 1, 8 do
    assert(Mimir.Model.zero_grads())
    local y, err = Mimir.Model.forward(input, true)
    assert(y, tostring(err))
    assert(#y == 1)
    local d = y[1] - 0.25
    initial = initial or d*d
    assert(Mimir.Model.backward({2*d}))
    local ok, why = Mimir.Model.optimizer_step(0.01, "sgd")
    assert(ok, tostring(why))
    print(string.format("step=%d mse=%.6f", step, d*d))
end
local final = assert(Mimir.Model.forward(input, false))
assert((final[1] - 0.25)^2 < initial)
print("TUTORIAL_OPTIMIZER_SGD_OK")
```

```bash
OMP_NUM_THREADS=1 MIMIR_RUNTIME_AUTOTUNE=0 \
  ./run_mimir.sh --lua /tmp/mimir-tuto-optimiseur.lua
```

Vous devez voir huit valeurs de MSE puis `TUTORIAL_OPTIMIZER_SGD_OK`. La MSE est
ici calculée dans le script pour rendre sa dérivée `2*d` explicite ; les couches,
le backward et la mise à jour des paramètres sont ceux de Mímir. Ce petit cas
vérifie la mécanique d’apprentissage, pas la généralisation sur des données.

Essayez `adamw` dans **une nouvelle exécution complète**. La fonction Lua
`optimizer_step` conserve l’optimiseur sérialisé du modèle : le nom passé au
premier appel le crée ; changer seulement cette chaîne au milieu d’un run ne
reconstruit pas son état. Pour changer d’algorithme, recréez explicitement le
modèle et son optimiseur, ou définissez une politique de transfert d’état.

## 2. Suivre une mise à jour dans le moteur

Ouvrez ces fichiers dans cet ordre :

1. `src/scriptings/Lua/luaScripting/LuaScriptingRuntimeAndViz.cpp` :
   `lua_optimizerStep` crée ou réutilise l’état et appelle le modèle.
2. `src/Model.hpp` : `OptimizerType`, `Optimizer::MomentBlock`,
   `usesFirstMoment`, `usesSecondMoment` et les paramètres du scheduler.
3. `src/Model.cpp` : `Model::optimizerStep` applique les changements de
   configuration, restaure l’état nommé, calcule le taux effectif et incrémente
   `opt.step` **une seule fois**, avant de parcourir les blocs entraînables.
4. `src/runtimes/optimizers/OptimizerDispatch.hpp` :
   `RuntimeOptimizerRequest` transporte les pointeurs des poids, gradients,
   moments actifs et le taux effectif pour un bloc.
5. `src/runtimes/optimizers/OptimizerDispatch.cpp` :
   `RuntimeRouter::dispatchOptimizer` sélectionne le runtime.
6. `src/runtimes/optimizers/OptimizerHost.cpp` : `optimizerHostStep` contient
   la référence CPU. `AbstractRuntime` fournit l’adaptateur CPU qui l’appelle.

Les blocs gelés ou sans gradient ne sont pas mis à jour. Le backend ne doit
ni réappliquer le scheduler, ni incrémenter `opt.step` par bloc, ni effacer les
gradients. La boucle d’entraînement appelle `zero_grads` au début du pas suivant.

Un moment est un historique par paramètre, par exemple la moyenne des gradients
pour Adam. Ses pointeurs RAM ne sont pas des identifiants persistants : la
sérialisation utilise des blocs nommés, leurs tailles et leurs positions.

## 3. Définir et tester SignSGD

Le nouvel algorithme utilise uniquement le signe du gradient :

\[
w_i^{t+1}=w_i^t-\eta_t\,\operatorname{sign}(g_i^t),\qquad
\operatorname{sign}(0)=0.
\]

Il ne possède ni moment, ni biais de correction, ni weight decay. Le taux
`eta_t` est celui déjà calculé par `Model::optimizerStep`.

Avant de toucher au moteur, créez `/tmp/sign_sgd_reference.cpp` :

```cpp
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

void signSgdStep(std::vector<float>& w,
                 const std::vector<float>& g, float lr) {
    if (w.size() != g.size() || !std::isfinite(lr) || lr < 0)
        throw std::invalid_argument("invalid sign_sgd request");
    for (size_t i = 0; i < w.size(); ++i)
        if (!std::isfinite(w[i]) || !std::isfinite(g[i]))
            throw std::invalid_argument("nonfinite sign_sgd input");
    for (size_t i = 0; i < w.size(); ++i) {
        const float sign = float((g[i] > 0) - (g[i] < 0));
        w[i] -= lr * sign;
    }
}

int main() {
    std::vector<float> w{1, -2, 3}, g{0.25f, -0.5f, 0};
    signSgdStep(w, g, 0.1f);
    assert(std::abs(w[0] - 0.9f) < 1e-6f);
    assert(std::abs(w[1] + 1.9f) < 1e-6f);
    assert(w[2] == 3);
    auto scaled = std::vector<float>{1, -2, 3};
    signSgdStep(scaled, {25, -50, 0}, 0.1f);
    assert(scaled == w); // Le signe, pas l’amplitude, décide de la mise à jour.
    const auto before = w;
    bool refused = false;
    try {
        signSgdStep(w, {1, std::numeric_limits<float>::quiet_NaN(), 0}, 0.1f);
    } catch (const std::invalid_argument&) { refused = true; }
    assert(refused && w == before); // Aucun début de mise à jour avant le refus.
    auto full = before, resumed = before;
    for (float lr : {0.1f, 0.05f, 0.025f, 0.0125f})
        signSgdStep(full, g, lr);
    for (float lr : {0.1f, 0.05f}) signSgdStep(resumed, g, lr);
    const auto snapshot = resumed;
    resumed = snapshot;
    for (float lr : {0.025f, 0.0125f}) signSgdStep(resumed, g, lr);
    assert(full == resumed);
    std::cout << "SIGN_SGD_REFERENCE_OK\n";
}
```

```bash
c++ -std=c++17 -O2 /tmp/sign_sgd_reference.cpp -o /tmp/sign_sgd_reference
/tmp/sign_sgd_reference
```

Le résultat est `SIGN_SGD_REFERENCE_OK`. La copie en mémoire vérifie la propriété
mathématique de reprise d’un algorithme sans moments ; **elle ne teste pas le
format de checkpoint de Mímir**, qui sera couvert à l’étape 5.

## 4. Relier le nouvel algorithme au modèle

Effectuez les modifications suivantes sur votre branche :

| Fichier | Modification à réaliser |
| --- | --- |
| `src/Model.hpp` | Ajouter `SIGN_SGD = 9` après `LAMB = 8`, sans renuméroter les anciens identifiants |
| `src/Model.hpp` | Exclure `SIGN_SGD` de `usesFirstMoment()` et `usesSecondMoment()` |
| `src/Model.cpp` | Ajouter `sign_sgd` à `optimizerTypeFromString` et `optimizerTypeName` |
| `src/runtimes/optimizers/OptimizerHost.cpp` | Autoriser l’identifiant 9 dans `optimizerRequestValid` et ajouter son `case` |
| `src/Serialization/CheckpointState.hpp` | Accepter le nom et le nouvel identifiant à la lecture ; vérifier les métadonnées et les moments actifs |
| `Tests/CMakeLists.txt` | Enregistrer un test natif propre au nouvel algorithme |

Les deux méthodes d’état doivent maintenant retourner `false` pour ce type.
Ajoutez `&& type != OptimizerType::SIGN_SGD` aux conditions existantes ; ne
remplacez pas la logique particulière d’Adafactor, Lion ou RMSProp.

Dans `optimizerHostStep`, ajoutez ce bloc au `switch (opt.type)` :

```cpp
case OptimizerType::SIGN_SGD: {
    if (!std::isfinite(effective_lr) || effective_lr < 0)
        throw std::invalid_argument("invalid sign_sgd learning rate");
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(weights[i]) || !std::isfinite(r.gradients[i]))
            throw std::invalid_argument("nonfinite sign_sgd input");
    optimizerForEach(n, workers, [&](size_t i) {
        const float sign = float((r.gradients[i] > 0) - (r.gradients[i] < 0));
        weights[i] -= effective_lr * sign;
    });
    break;
}
```

Ce bloc réutilise les variables et `optimizerForEach` déjà déclarés dans ce
fichier. Ne copiez pas `signSgdStep` comme second moteur de mise à jour. Le
nom textuel canonique doit être exactement `sign_sgd` dans les deux conversions.

La méthode Lua passe par le parseur natif : il n’est pas nécessaire d’ajouter
une seconde implémentation numérique Lua. Recherchez aussi les listes fixes de
noms dans les aides, validations JSON et bridges que vous distribuez ; leurs
énumérations doivent accepter le nouvel identifiant sans inventer un alias
supplémentaire.

## 5. Conserver une reprise exacte

Dans `CheckpointState.hpp`, la borne numérique actuelle s’arrête à `LAMB`.
Mettez-la à jour pour votre nouvel identifiant. Le champ `name` doit lui aussi
être relu par `optimizerTypeFromString`.

`sign_sgd` ne sauvegarde pas de tenseurs `m` ou `v`. Vérifiez
`active_moments`, `state_sizes`, `state_layout` et `parameter_layout` plutôt que
de fabriquer des moments nuls. Les champs `eps`, `beta2` et `weight_decay`
actuellement écrits selon des conditions par type ne décrivent pas cet
algorithme : excluez-le de ces conditions. Gardez `step` et tous les paramètres
du scheduler, car ils déterminent le prochain taux effectif.

Le test de reprise du moteur doit comparer deux chemins à partir des mêmes
poids et des mêmes gradients :

1. quatre mises à jour successives ;
2. deux mises à jour, sauvegarde native avec optimiseur, recréation du modèle,
   rechargement, puis les deux dernières mises à jour.

Comparez tous les poids et `step`. Ajoutez un scheduler non constant : oublier
le compteur peut passer inaperçu avec un taux fixe. Ne réinitialisez pas les
poids après le chargement. Un ancien lecteur ne connaissant pas l’identifiant
9 doit le refuser explicitement, plutôt que le relire comme Adam.

## 6. Étendre les autres runtimes

Commencez par un **nouvel optimiseur CPU seulement**. Les backends ont un vote
`supportsOptimizer()` global, pas un vote par algorithme : élargir seulement
`optimizerRequestValid` à 9 ne garantit pas que leurs kernels le comprennent.
Avant tout lancement ou empaquetage device, ajoutez un refus de la requête :

```cpp
if (request.optimizer && request.optimizer->type == OptimizerType::SIGN_SGD)
    return false;
```

Contrôlez `CudaRuntime::optimizerStep`, le chemin `MimirRocmOptimizer::run`,
`portableOptimizer` utilisé par Vulkan/OpenCL et `TpuRuntime::optimizerStep`.
Le refus laisse le routeur essayer le CPU. Un kernel qui ignore le nouvel
identifiant mais retourne `true` pourrait conserver les poids inchangés et
être considéré, à tort, comme un succès.

Pour annoncer ensuite une exécution device, ajoutez le cas dans le corps
arithmétique `body` de `scripts/python/dev/generate_optimizer_kernels.py`,
puis adaptez le worker TPU selon les backends visés. Leurs empaquetages passent par
`optimizerParameters`, `optimizerPack`, `OptimizerDeviceLayout` et
`optimizerCommit`. Réutilisez le layout sans moments de SGD ; ne modifiez pas
les offsets des anciens algorithmes sans adapter tous les consommateurs.
Régénérez les kernels CUDA/HIP, OpenCL, Vulkan et leurs données embarquées avec
`python3 scripts/python/dev/generate_optimizer_kernels.py` ; cette commande exige
`glslangValidator` et `spirv-val`. Les fichiers `.cl`, `.comp`, `.cuh` et
`OptimizerShaderData.hpp` sont des sorties dérivées : conservez la modification
dans le générateur pour qu’une régénération ne l’efface pas.

La calibration du routeur travaille sur des copies jetables et peut exécuter
plusieurs essais : le candidat n’a pas le droit de modifier l’optimiseur,
son compteur, des fichiers ou un état global caché pendant ses essais. Une
mise à jour live n’est validée qu’après réussite complète du candidat.

## 7. Vérifier l’intégration

Enregistrez, par exemple, votre futur test dans `Tests/CMakeLists.txt` :

```cmake
mimir_add_test(ModelTest.SignSgd test_sign_sgd.cpp)
```

Le fichier est à créer. Il doit exercer `Model::optimizerStep` et le routeur,
pas uniquement la fonction mathématique de l’étape 3. Vérifiez le nom du
runtime sélectionné, le cas zéro, les non-finis, un bloc gelé, les tailles non
multiples de SIMD et la reprise native.

Après configuration avec `MIMIR_ENABLE_TESTS=ON`, les tests existants sont :

```bash
cmake --build build --target RuntimeTest.OptimizerDispatch \
  RuntimeTest.OptimizerSelection ModelTest.ExtendedOptimizers \
  LRDecayTest.Warmup LRDecayTest.Boundaries --parallel 2
ctest --test-dir build --output-on-failure \
  -R '^(RuntimeTest\.(OptimizerDispatch|OptimizerSelection)|ModelTest\.ExtendedOptimizers|LRDecayTest\.(Warmup|Boundaries))$'
```

Ces tests ne connaissent pas votre nouveau type tant que vous n’ajoutez pas
ses cas. Étendez les boucles bornées aux neuf types existants et ajoutez votre
test `ModelTest.SignSgd` au run. Aucun résultat CPU ne valide les kernels GPU.

**Exercices :** comparer SignSGD et SGD avec des gradients de même signe mais
d’amplitudes différentes ; ajouter un gradient nul ; restaurer le compteur
incorrectement et expliquer pourquoi le scheduler révèle l’erreur.

## Validation de cet atelier

Le script Lua du niveau 1 et le programme de référence ont été exécutés sans
dataset ; leurs marqueurs ont été obtenus. L’intégration fictive `sign_sgd`
n’a pas été ajoutée au framework : les patchs moteur, le checkpoint natif de
ce nouveau type et ses kernels device restent le travail du lecteur.

## Étapes suivantes

- [Ajouter une loss de reconstruction](20-Tuto-Ajouter-Loss-Reconstruction.md)
- [Écrire une opération et son backward](05-Tuto-Ajouter-Op.md)
- [Modifier ou ajouter un runtime](04-Tuto-Modifier-Ou-Ajouter-Runtime.md)
- [Checkpoints et reprise](../02-User-Guide/08-Checkpoints.md)
