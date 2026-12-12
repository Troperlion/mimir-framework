# Sampling de diffusion natif

Mímir sépare le **sampler** (intégration de la trajectoire) du **scheduler**
(choix des niveaux de bruit). Aucun paquet Python n'est requis à l'exécution.
Le catalogue statique C++ est la source de découverte pour les outils Lua.

Sources : [registre et résolution](../../src/Sampling/Registry.cpp),
[algorithmes](../../src/Sampling/Diffusion.cpp) et
[adaptateur Lumen](../../src/Models/Diffusion/LumenLatentDiffusionModel.cpp).

## Découverte sans modèle

```sh
./bin/mimir --lua scripts/lua/tools/inspect_architectures.lua -- --samplers --schedulers
./bin/mimir --lua scripts/lua/tools/inspect_architectures.lua -- --sampling --json
```

```lua
local catalog = assert(Mimir.Sampling.catalog())
for _, entry in ipairs(catalog.samplers) do
  print(entry.name, entry.stochastic, entry.max_order, entry.requirement)
end
local selected = assert(Mimir.Sampling.select({
  sampler="DPM++ 2M SDE", scheduler="Karras", steps=30
}))
local sigmas = assert(Mimir.Sampling.schedule(selected, {
  diffusion_steps=1000, beta_start=0.00085, beta_end=0.012
}))
```

L'inspecteur ne contient aucune liste de noms de samplers ou schedulers.
`catalog()` renvoie `samplers`, `schedulers`, `defaults` et `model_config_keys`.
Chaque entrée décrit son contrat, son ordre ou ses paramètres.
Les noms inconnus et les paramètres invalides sont refusés.

| Appel Lua | Résultat et effet |
| --- | --- |
| `Mimir.Sampling.catalog()` | Catalogue statique, sans créer de modèle. |
| `Mimir.Sampling.select(config?, overrides?)` | Options résolues et canonicalisées ; n'affecte pas le modèle courant. |
| `Mimir.Sampling.schedule(config?, vp?)` | Tableau des sigmas décroissants, avec zéro terminal ; ne génère pas d'image. |
| `Mimir.Sampling.configure(options)` | Fusionne les options avec la sélection du modèle courant et renvoie la configuration effective. |

Ces appels renvoient `(nil, erreur)` en cas d'échec. `configure` nécessite un
modèle courant ; les trois autres fonctions n'exigent ni poids ni allocation.
Le second argument de `schedule` accepte `diffusion_steps`, `beta_start` et
`beta_end`, avec les défauts `1000`, `0.00085` et `0.012`.

## Configuration du modèle et sélection par le moteur

Dans la configuration effective d'un modèle :

```json
{
  "sampler": "dpmpp_2m_sde",
  "scheduler": "karras",
  "sampling": {"steps": 30, "eta": 1.0, "noise_scale": 1.0, "rho": 7.0}
}
```

Pour les fichiers `configs/lumen_*.json`, ce bloc appartient à `lumen_diffusion`.
Pour un appel `Mimir.Model.create(name, cfg)`, il appartient directement à `cfg`.
`cfg.sampler` et `cfg.scheduler` sont des arguments ordinaires de création,
également présents dans les `Config` C++ de Lumen, Diffusion, CondDiffusion et
SD35. Le bloc optionnel `sampling` ne sert qu’aux paramètres numériques.
Le registre valide et canonicalise la sélection ; elle est conservée dans
`model_config` et les checkpoints. Lumen la consulte à la génération, y compris
pendant la validation. Le moteur de sampling distribue vers l'algorithme choisi ;
le `RuntimeRouter` des couches continue à choisir les calculs CPU/GPU du débruiteur.
Les anciens checkpoints sans sélection explicite utilisent DDIM / Normal.
Les champs directs `sampler` et `scheduler` sont prioritaires sur un éventuel
ancien regroupement dans `sampling`.

```lua
local cfg=assert(Mimir.Architectures.default_config("lumen_diffusion"))
cfg.sampler="dpmpp_2m_sde"
cfg.scheduler="karras"
assert(Mimir.Model.create("lumen_diffusion",cfg))
-- Après allocation et chargement des poids, le moteur utilise ces choix.
```

```lua
-- Mettre à jour la sélection du modèle courant et la conserver au prochain save.
assert(Mimir.Sampling.configure({sampler="heun"}))
-- Remplacer uniquement certains réglages pour un appel, sans modifier le modèle.
local pixels,w,h,c = Mimir.Model.lumen_text2img("un paysage",42,30,5,{
  sampler="dpmpp_2m_sde", scheduler="karras"
})
```

Les arguments `seed` et `steps` de `lumen_text2img` restent prioritaires pour cet
appel. `configure` fusionne les options avec le bloc existant.
`select` résout une configuration sans modèle courant ; il ne charge aucun poids.

| Option résolue | Défaut | Contraintes |
| --- | --- | --- |
| `sampler`, `scheduler` | `ddim`, `normal` | Noms ou alias du catalogue natif. |
| `steps` | `30` | Entier de `1` à `100000`. |
| `order` | `4` | Entier de `1` à `4` ; les méthodes d'ordre maximal 3 limitent leur historique à 3. |
| `seed` | `1337` | Entier non négatif ; les flottants au-delà de la précision entière exacte sont refusés. |
| `eta`, `noise_scale` | `1`, `1` | Nombres finis, positifs ou nuls. |
| `rho` | `7` | Nombre fini strictement positif, utilisé par Karras. |
| `beta_alpha`, `beta_beta` | `0.6`, `0.6` | Nombres finis strictement positifs, utilisés par Beta. |

Les arguments d'appel surchargent les valeurs du modèle. Dans une
configuration complète d'architecture, seuls `sampler` et `scheduler` sont
lus directement à la racine ; les autres options appartiennent à `sampling`.
Pour une table d'options passée à `select` ou `schedule`, ces paramètres
peuvent aussi être fournis directement. Les pas de sampling sont distincts
des timesteps d'entraînement ; les grilles continues permettent plus de pas
de génération que de timesteps d'entraînement.

```sh
./bin/mimir --lua scripts/lua/inferences/lumen_text2img_generate.lua -- \
  --checkpoint checkpoint/lumen-causal/final --prompt "un paysage" \
  --sampler dpmpp_2m_sde --scheduler karras --steps 30 --headless
```

Le panneau d'inférence Lumen expose aussi les sélecteurs Sampler et Scheduler.
Chaque clic passe au nom suivant du catalogue natif, sans liste copiée dans le
contrôleur. La réinitialisation restaure les choix du lancement. Un remplacement
CLI d'un seul champ conserve l'autre champ et les paramètres numériques du modèle.
`sampling.steps` fixe le nombre de pas proposé ; en son absence, le script propose
30 pas (indépendamment du nombre de timesteps d'entraînement).

Le script accepte aussi `--sampler-eta`, `--sampler-noise` et
`--scheduler-rho`. Une option absente conserve la valeur du checkpoint ;
les défauts ci-dessus s'appliquent seulement si le modèle n'en définit pas.
Le panneau conserve ces réglages numériques pendant le changement du sampler
ou du scheduler. La graine et le nombre de pas du panneau remplacent ceux
des options résolues pour chaque génération.

Pour remplacer la sélection en validation : `--validation-sampler` et
`--validation-scheduler`. Les options non remplacées sont héritées du modèle. Un changement de méthode ou
de paramètres à la reprise réinitialise la référence du feedback de validation,
pour éviter de comparer des scores issus de protocoles différents.

## Interface statique C++ pour d'autres modèles

```cpp
#include "Sampling/Registry.hpp"
using namespace Mimir::Sampling;
VPSchedule vp(1000, .00085, .012);
auto catalog = Registry::catalog();
auto selected = Registry::resolve(model.modelConfig);
auto sigmas = Diffusion::schedule(vp, selected);

// VE : x = x0 + sigma*epsilon ; le callback renvoie x0.
Denoiser denoiser = [&](const Tensor& x, double sigma) {
    // Adapter ici le forward du modèle à ce contrat.
    return predict_clean(x, sigma);
};
auto result = Router::generate(latent_values, vp, denoiser, model.modelConfig);
// Ou gérer soi-même le bruit initial et utiliser les enums typés :
Options options;
options.sampler = Sampler::DPMpp2MSDE;
options.scheduler = Scheduler::Karras;
auto schedule = Diffusion::schedule(vp, options);
auto output = Diffusion::sample(
    Diffusion::noise(latent_values, schedule.front(), options.seed),
    schedule, denoiser, options);
```

Pour un modèle VP prédisant epsilon, l'entrée du forward est
`x / sqrt(1 + sigma*sigma)` et le résultat propre est `x - sigma*epsilon`.
`VPSchedule::timestep` et `sigma` interpolent en log-sigma. Lumen utilise des
embeddings temporels continus aux points intermédiaires des solveurs.
Un autre modèle doit appeler ce routeur avec son propre adaptateur : ajouter ces
arguments à une architecture dépourvue de boucle de diffusion ne crée pas cette boucle.

## Algorithmes et contrats numériques

Samplers : Euler, Euler ancestral, Heun, LMS (ordre 1–4), DDIM, DDPM, DPM2,
DPM2 ancestral, DPM++ 2M, DPM++ 2M SDE (midpoint), DPM++ 3M SDE,
DPM++ 2S ancestral, UniPC (bh1, ordre 1–3), LCM, DEIS (tAB, ordre 1–3),
IPNDM (ordre 1–4), RES Multistep (ordre 2).

Schedulers : Karras (`rho`), Exponential, Normal, Beta (`beta_alpha`, `beta_beta`),
SGM Uniform, Simple, DDIM Uniform. Chaque grille descend strictement jusqu'à zéro.
Les schedulers discrets suppriment les doublons : le nombre effectif de pas peut
différer du nombre demandé. DDIM Uniform commence au dernier point de sa
sous-grille, qui peut précéder le dernier timestep d'entraînement.

- DDIM utilise eta=0. Euler et DDIM sont mathématiquement équivalents dans ces
  coordonnées VE pour un même débruiteur et une même grille.
- `eta` contrôle les variantes ancestrales et SDE ; `noise_scale` multiplie le
  bruit injecté (également DDPM et LCM).
- Les SDE utilisent des incréments gaussiens indépendants sur les intervalles
  disjoints de log-sigma. Le callback `NoiseSampler` permet un bruit externe,
  notamment des incréments browniens cohérents entre plusieurs grilles.
- La graine rend un appel reproductible dans le même environnement. Le RNG natif
  n'est pas celui de PyTorch : aucun accord bit à bit avec ComfyUI n'est annoncé.
- LCM suppose un débruiteur entraîné/distillé pour la cohérence ; choisir son nom
  ne distille pas un checkpoint epsilon classique.
- Aucune borne artificielle n'est appliquée aux latents intermédiaires. NaN/Inf,
  sorties de taille incorrecte et grilles non décroissantes sont rejetés.

## Vérification et références

`DiffusionTest.Sampling` teste les 119 combinaisons, les graines, le bruit réel des
variantes stochastiques, les cas limites et la convergence sur une ODE analytique.
Quatorze vecteurs scalaires indépendants viennent de l'évaluation des fonctions
publiques k-diffusion/ComfyUI avec le même débruiteur et un bruit fixé, pour comparer
les équations indépendamment des RNG. Les tests de découverte Lua vérifient le
dispatch depuis la configuration, les remplacements et la reprise du checkpoint.

Commandes de vérification ciblée depuis la racine du projet, après compilation :

```bash
ctest --test-dir build --output-on-failure -R '^DiffusionTest\.Sampling$'
./run_mimir.sh --lua scripts/lua/tests/test_diffusion_catalog.lua
```

Les [tests numériques](../../Tests/test_diffusion_sampling.cpp),
[vecteurs de référence](../../Tests/diffusion_reference_values.hpp) et
[tests du catalogue Lua](../../scripts/lua/tests/test_diffusion_catalog.lua)
vérifient les équations et l'intégration. Ils ne mesurent pas la qualité
perceptuelle d'un checkpoint ni son adéquation à un dataset réel.

Références : [k-diffusion](https://github.com/crowsonkb/k-diffusion/blob/master/k_diffusion/sampling.py),
[ComfyUI samplers](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/k_diffusion/sampling.py),
[ComfyUI schedulers](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/samplers.py),
[UniPC](https://github.com/wl-zhao/UniPC),
[DEIS](https://arxiv.org/abs/2204.13902),
[RES](https://arxiv.org/abs/2308.02157).
Les notices MIT des références
[k-diffusion](../licenses/k-diffusion-MIT.txt) et
[UniPC](../licenses/UniPC-MIT.txt) sont conservées dans la documentation.
