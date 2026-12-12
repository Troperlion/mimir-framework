# Modifier ou ajouter un backend

Implémenter ou modifier des briques techniques sans casser le contrat global.

**Public concerné :** Développeur framework (C/C++/runtime/scripting).

> **Prérequis**
>
> Comprendre le registre d'architectures et les conventions I/O.


Ce chapitre explique comment modifier un runtime existant ou en ajouter un nouveau.

## Sur cette page

- [Etat des runtimes de scripting](#etat-des-runtimes-de-scripting)
- [1. Contrat runtime](#1-contrat-runtime)
- [2. Modifier un runtime existant](#2-modifier-un-runtime-existant)
- [3. Ajouter un nouveau runtime](#3-ajouter-un-nouveau-runtime)
- [4. Conventions de qualite](#4-conventions-de-qualite)
- [5. Tuning via variables d'environnement](#5-tuning-via-variables-denvironnement)
- [6. Matrice de validation minimale](#6-matrice-de-validation-minimale)
- [7. Erreurs frequentes](#7-erreurs-frequentes)
- [8. Demo metier - fast-path sur Add avec fallback propre](#8-demo-metier---fast-path-sur-add-avec-fallback-propre)
- [9. Demo metier - toggles runtime pour rollout progressif](#9-demo-metier---toggles-runtime-pour-rollout-progressif)
- [10. Definition de done pour un nouveau runtime](#10-definition-de-done-pour-un-nouveau-runtime)
- [Étapes suivantes](#étapes-suivantes)

## Etat des runtimes de scripting

- Lua reste la reference fonctionnelle pour le scripting metier.
- Les runtimes JS, C# et Rust servent de couches de transition et de validation progressive.
- Ils ne doivent pas etre presents comme des remplacements complets de Lua tant que la parite n'est pas atteinte.

## 1. Contrat runtime

Le contrat de base est dans `src/runtimes/AbstractRuntime.hpp`.

Methodes centrales :

- `initialize(const RuntimeConfig&)`
- `shutdown()`
- `isInitialized()`
- `linearForward(...)`
- `forwardLayer(...)`
- `backwardLayer(...)` et les variantes `*WithContext(...)` pour les états
  capturés au forward (par exemple les masques de dropout)
- `queryForwardCapability(...)` / `queryBackwardCapability(...)`, puis les
  votes par opération qui vérifient formes, flags et limites numériques

Et la config runtime est harmonisee par `RuntimeConfig::fromEnv(...)`.

## 2. Modifier un runtime existant

Exemple: optimiser CPU/CUDA/ROCM sur une op donnee.

Checklist :

1. Garder la signature du contrat intacte.
2. Ajouter des gardes sur shapes/dtypes.
3. Retourner `false` si la capa n'est pas supportee (pour fallback).
4. Instrumenter (verbose) sans bruit excessif.
5. Verifier par tests de non-regression.

## 3. Ajouter un nouveau runtime

Procedure type :

1. Creer un dossier backend dans `src/runtimes/<backend>/`.
2. Implementer une classe derivee de `AbstractRuntime`.
3. Brancher `initialize/shutdown/isInitialized`.
4. Implémenter les entrées requises par l'interface et annoncer uniquement les
   capacités réellement calculées ; une méthode non couverte retourne `false`.
5. Ajouter la config env (`RuntimeConfig::fromEnv` conventions).
6. Integrer le backend au build (CMake) et au chemin d'initialisation runtime.
7. Fournir le backend à `RuntimeRouter` et vérifier `selected_runtime` dans les
   tests. Un vote `HostFallback` ne constitue pas une exécution native du backend.

## 4. Conventions de qualite

- Correction d'abord, optimisation ensuite.
- Fallback explicite et deterministic.
- Pas d'hypothese cachee sur layout sans check.
- Messages d'erreur actionnables.

## 5. Tuning via variables d'environnement

Le pattern general est :

- kill switch backend,
- opt-in par type d'op,
- seuil minimal d'operations,
- index de device,
- mode verbose.

Objectif : activer progressivement les fast-paths sans regressions.

## 6. Matrice de validation minimale

1. Build debug + release.
2. Test unite op cible (exactness).
3. Test graph simple `forwardLayer`.
4. Test fallback quand op non supportee.
5. Test numerique (ecart tolere) vs CPU reference.

## 7. Erreurs frequentes

- retourner `true` alors que la sortie n'est pas complete,
- ecrire hors bornes sur buffers de sortie,
- melanger conventions NCHW/NHWC sans conversion,
- ignorer l'etat `isInitialized`.

## 8. Demo metier - fast-path sur Add avec fallback propre

Exemple conceptuel dans `forwardLayer(...)` :

```cpp
bool MyRuntime::forwardLayer(
	const std::vector<const std::vector<float>*>& inputs,
	std::vector<std::vector<float>>& outputs,
	const Layer& layer,
	bool training) {
	if (!isInitialized()) return false;
	if (layer.type_enum != LayerType::Add) return false;
	if (inputs.size() != 2 || !inputs[0] || !inputs[1]) return false;

	const auto& a = *inputs[0];
	const auto& b = *inputs[1];
	if (a.size() != b.size()) return false;

	outputs.resize(1);
	outputs[0].resize(a.size());
	for (size_t i = 0; i < a.size(); ++i) outputs[0][i] = a[i] + b[i];
	return true;
}
```

Lecture metier :

1. Si le runtime ne sait pas faire, il retourne `false` sans casser le run.
2. Si les shapes ne matchent pas, il refuse proprement.
3. En succes, il produit une sortie complete et deterministic.

La boucle de cet exemple est un kernel hôte pédagogique. Pour un runtime GPU,
la remplacer par un lancement device avant de déclarer `Native` ; déclarer
ce code hôte comme une accélération GPU serait incorrect. Les calculs restent
dans le runtime, jamais dans `Layers.hpp`.

### Programmes de fusion pointwise

Pour ajouter ou modifier une fusion, implémenter dans le runtime les hooks
`queryPointwiseFusionCapability()`, `pointwiseFusionForward()` et
`pointwiseFusionBackward()`. Déclarer `NativeOptimized` uniquement lorsque le
kernel correspondant est compilé, que le runtime est initialisé et que la
chaîne est supportée ; le défaut d’`AbstractRuntime` est `Unsupported`.

Le forward peut restituer tous les intermédiaires avec `retain=true`.
Le backward utilise les entrées sauvegardées de chaque étape. Un refus de
programme ou de snapshot doit laisser les buffers de sortie du demandeur
inchangés. Les contrôles du routeur et la calibration de fusion comparent la
chaîne complète au chemin ordinaire, avec parité exacte et mesure de latence.

Les kernels GPU partagés résident dans `src/runtimes/PointwiseFusionKernels.cuh` ;
les adaptateurs Vulkan/OpenCL utilisent `PortablePointwiseFusion.hpp`. Toute
modification du source partagé doit être suivie de la régénération portable et
de la validation SPIR-V. Une bibliothèque HIP détectée sans compilation HIP ne
suffit pas à annoncer une fusion native ROCm.

Les tests directs sont regroupés dans `Tests/test_gpu_pointwise_fusion.cpp` ;
les décisions et leur cache sont vérifiés par `Tests/test_fusion_calibration.cpp`.
Les états `graph_fused` et `kernel_fused` ont des sens différents : voir
[le planner](../04-Architecture-Internals/22-Planning.md) et
[les capacités et validations GPU](../04-Architecture-Internals/21-GPU-Runtimes.md#fusion-native-des-chaînes-pointwise).

## 9. Demo metier - toggles runtime pour rollout progressif

```bash
export MIMIR_ACCEL_VERBOSE=1
export MIMIR_RUNTIME_TRACE=1
export MIMIR_CUDA_LINEAR=1
export MIMIR_CUDA_LINEAR_MIN_OPS=0
./bin/mimir --lua scripts/lua/benchmarks/benchmark.lua
```

But metier :

- activer un fast-path progressivement,
- observer son impact,
- garder une marche arriere immediate via variables d'environnement,
- verifier le backend reellement selectionne a l'execution (trace layer-par-layer).

En pratique:

- `MIMIR_ACCEL_VERBOSE=1` donne une vue "plan/decision" (materiel choisi, scan layers, cartographie planner).
- `MIMIR_RUNTIME_TRACE=1` donne la vue "execution reelle" (backend effectif et call path par layer).

## 10. Definition de done pour un nouveau runtime

1. Build propre avec backend active/desactive.
2. Test de correction numerique vs reference CPU.
3. Test de fallback (retour `false`) sur op non supportee.
4. Logs exploitables en mode verbose.
5. Pas de regression sur scripts de smoke existants.
6. Si le runtime est un bridge de scripting non-Lua, documenter explicitement les APIs non encore supportees.

## Étapes suivantes

- [Page précédente : Config Et Registre D'Architectures](03-Config-And-Registry.md)
- [Index de la documentation](../00-INDEX.md)
- [Page suivante : Contrat API Scripting Inter-Langages](05-Scripting-System-Contract.md)
