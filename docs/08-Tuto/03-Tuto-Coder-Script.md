# Écrire un script Lua

Ce tutoriel construit un modèle `basic_mlp` avec la Pipeline API actuelle,
sans dataset. Il explique aussi la séparation entre les arguments du binaire
et ceux du script.

La topologie reste définie par `BasicMLPModel`, une classe C++ dérivée de
`Model`. La Pipeline API choisit et pilote cette architecture ; elle n’est pas
un langage de définition du graphe. Pour composer directement des couches dans
un script, suivre le [tutoriel JavaScript et MPK](18-Tuto-Architecture-JavaScript.md).
Le format MPK transporte l’architecture sans les poids et reste expérimental. Voir le
[contrat des architectures](../07-Devs/08-Architecture-Contract.md).

| Niveau | Travail | Vérification |
| --- | --- | --- |
| Débutant | Lancer le script registry-first | Reconnaître architecture, configuration et sortie. |
| Intermédiaire | Passer une option et sauvegarder | Retrouver la valeur effective et le checkpoint. |
| Avancé | Brancher une configuration JSON reproductible | Rejouer le même modèle sans écrire de couches dans le script. |

## Sur cette page

- [Comprendre les arguments](#étape-2--comprendre-les-arguments)
- [Construire depuis le registre](#étape-3--construire-depuis-le-registre)
- [Écrire une boucle d’apprentissage](#étape-5--écrire-une-vraie-petite-boucle-dapprentissage)
- [Lire une configuration JSON](#étape-6--passer-du-script-à-un-fichier-de-configuration)
- [Exercices et critères de passage](#exercices-et-critères-de-passage)

## Sources de vérité

- `scripts/lua/modules/args.lua`
- `scripts/lua/modules/pipeline.lua`
- `scripts/lua/modules/pipeline_api.lua`
- `scripts/lua/templates/template_pipeline_args.lua`
- `src/scriptings/Lua/luaScripting/`

`pipeline.lua` est un module de compatibilité qui retourne actuellement
`pipeline_api.lua`. La logique de la Pipeline API se trouve donc dans ce
dernier fichier.

## Étape 1 — Choisir le bon point de départ

- `template_new_model.lua` montre l'API `Mimir.*` de bas niveau ;
- `template_pipeline_only.lua` montre les appels natifs avec options par environnement ;
- `template_pipeline_args.lua` montre `args.lua` et les appels natifs depuis le registre ;
- `template_onnx.lua` montre export, relecture et inférence ONNX.

Pour une nouvelle architecture présente dans le registre, préférez
`P.FromRegistry`. Cela évite de modifier `pipeline_api.lua` uniquement pour
ajouter un constructeur spécialisé.

## Étape 2 — Comprendre les arguments

La forme de lancement est :

```bash
./bin/mimir --lua chemin/script.lua -- arguments_du_script
```

Le premier `--` termine les options de `mimir`. `args.lua` analyse ensuite la
table globale `arg`.

```lua
local Args = dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
local opts = Args.parse(arg) or {}

local arch = Args.get_str(opts, "arch", "basic_mlp")
local seed = Args.get_int(opts, "seed", 1337)
local save = Args.get_str(opts, "save", nil)
```

`Args.get_bool` comprend les formes `--flag` et `--no-flag`.
`Args.apply_overrides` applique les occurrences
`--override chemin.valeur=contenu`.

## Étape 3 — Construire depuis le registre

Ce script utilise uniquement des méthodes présentes dans
`pipeline_api.lua` :

```lua
local Args = dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
local P = dofile(ROOTWORK.."/scripts/lua/modules/pipeline.lua")

local opts = Args.parse(arg) or {}
local arch = Args.get_str(opts, "arch", "basic_mlp")

local pipe, err = P.FromRegistry(arch)
if not pipe then
    error("FromRegistry: " .. tostring(err))
end

local ok, cfg_or_err = pipe:loadDefaultConfig(arch)
if ok == false then
    error("loadDefaultConfig: " .. tostring(cfg_or_err))
end

local patch = {
    input_dim = Args.get_int(opts, "input-dim", 16),
    hidden_dim = Args.get_int(opts, "hidden-dim", 32),
    output_dim = Args.get_int(opts, "output-dim", 8),
    hidden_layers = Args.get_int(opts, "layers", 2),
}

ok, cfg_or_err = pipe:patchConfig(patch)
if ok == false then
    error("patchConfig: " .. tostring(cfg_or_err))
end

pipe.config.init = Args.get_str(opts, "init", "xavier")
pipe.config.seed = Args.get_int(opts, "seed", 1337)

local params_or_err
ok, params_or_err = pipe:build()
if ok == false then
    error("build: " .. tostring(params_or_err))
end

local save = Args.get_str(opts, "save", nil)
if save and save ~= "" then
    local save_err
    ok, save_err = pipe:save(save)
    if ok == false then
        error("save: " .. tostring(save_err))
    end
end

print("Modèle construit, paramètres:", params_or_err)
```

`pipe:build()` appelle actuellement :

1. `Mimir.Model.create` ;
2. la sélection du dtype si configuré ;
3. `Mimir.Model.allocate_params` ;
4. `Mimir.Model.init_weights`.

## Étape 4 — Utiliser le template fourni

Le template utilise directement le registre, sans wrapper pipeline. Les flags
spécifiques ne modifient la configuration que lorsqu’ils sont fournis :

```bash
./bin/mimir --lua scripts/lua/templates/template_pipeline_args.lua -- --help

./bin/mimir --lua scripts/lua/templates/template_pipeline_args.lua -- \
  --from-registry \
  --arch basic_mlp \
  --no-train \
  --save /tmp/mimir_script_tutorial.safetensors
```

`--arch` choisit l’architecture ; `--override` applique les valeurs de
configuration. `--from-registry` est désormais implicite. Les templates
conservent les erreurs natives et n’ajoutent ni logger ni fonctions de
compatibilité.

## Étape 5 — Écrire une vraie petite boucle d’apprentissage

**Niveau intermédiaire.** Une seule paire synthétique suffit pour suivre la
chaîne sortie → objectif → gradient → backward → optimiseur. Ce n’est pas un
jeu de validation et sa loss ne mesure pas une capacité de généralisation.

Créez un dossier de travail, puis enregistrez le script complet ci-dessous dans
`/tmp/mimir-ateliers-progressifs/apprendre.lua` :

```bash
mkdir -p /tmp/mimir-ateliers-progressifs
```

```lua
local Args = dofile(ROOTWORK .. '/scripts/lua/modules/args.lua')
local FS = dofile(ROOTWORK .. '/scripts/lua/modules/fs.lua')
local opts = Args.parse(arg) or {}
local configuration = type(CONF) == 'table' and CONF or {}
local cfg = configuration.model or {
  input_dim = 4, hidden_dim = 8, hidden_layers = 1,
  output_dim = 2, dropout = 0,
}
assert(cfg.input_dim == 4 and cfg.output_dim == 2, 'cet exercice exige 4 entrees et 2 sorties')
local steps = Args.get_int(opts, 'steps', configuration.steps or 8)
local destination = Args.get_str(opts, 'out', configuration.out or '/tmp/mimir-ateliers-progressifs/direct')
assert(steps >= 1 and steps <= 100, 'steps doit etre entre 1 et 100')
local checkpoint = FS.join(destination, 'checkpoint')
assert(not FS.exists(checkpoint), 'choisir une autre sortie : checkpoint deja present')
assert(FS.mkdir_p(destination))
assert(Mimir.Model.create('basic_mlp', cfg))
assert(Mimir.Model.set_hardware(false))
assert(Mimir.Model.allocate_params())
assert(Mimir.Model.init_weights('xavier', 1337))
local input, target = {0.1, 0.2, 0.3, 0.4}, {0.25, -0.5}
local function mse(prediction)
  local sum = 0
  for i = 1, #target do sum = sum + (prediction[i] - target[i]) ^ 2 end
  return sum / #target
end
local before = mse(assert(Mimir.Model.forward(input, false)))
for step = 1, steps do
  assert(Mimir.Model.zero_grads())
  local prediction = assert(Mimir.Model.forward(input, true))
  local gradient = {}
  for i = 1, #target do gradient[i] = 2 * (prediction[i] - target[i]) / #target end
  assert(Mimir.Model.backward(gradient))
  assert(Mimir.Model.optimizer_step(0.01, 'adamw'))
end
local reference = assert(Mimir.Model.forward(input, false))
local after = mse(reference)
assert(after == after and after < math.huge, 'loss non finie')
assert(Mimir.Serialization.save(checkpoint, 'raw_folder', {
  save_optimizer = true, save_tokenizer = false, save_encoder = false,
}))
assert(Mimir.Model.create('basic_mlp', cfg))
assert(Mimir.Model.set_hardware(false))
assert(Mimir.Model.allocate_params())
assert(Mimir.Serialization.load(checkpoint, 'raw_folder', {
  strict_mode = true, load_optimizer = true, load_tokenizer = false, load_encoder = false,
}))
local restored = assert(Mimir.Model.forward(input, false))
for i = 1, #reference do assert(math.abs(reference[i] - restored[i]) < 1e-6) end
print('SCRIPT_ATELIER_OK', steps, before, after, checkpoint)
```

Depuis la racine du dépôt :

```bash
OMP_NUM_THREADS=1 MIMIR_RUNTIME_AUTOTUNE=0 ./run_mimir.sh \
  --lua /tmp/mimir-ateliers-progressifs/apprendre.lua
```

Le marqueur `SCRIPT_ATELIER_OK` donne le nombre d’étapes, les losses avant/après
et le checkpoint. Dans le test CPU de cet exemple, huit étapes ont fait passer
la MSE de `0.1310393` à `0.0102638`. Ces valeurs sont un repère de ce run,
pas une garantie bit à bit entre compilateurs et matériels. Le contrôle dur
est la sortie finie et le rechargement à `1e-6` près. La dérivée
`2 * (prediction - target) / 2` est celle de la MSE moyenne sur deux sorties ;
le backward des couches et AdamW sont exécutés dans le moteur C++.

Le script refuse de remplacer un checkpoint existant. Pour le relancer :

```bash
./run_mimir.sh --lua /tmp/mimir-ateliers-progressifs/apprendre.lua -- \
  --steps 3 --out /tmp/mimir-ateliers-progressifs/essai-2
```

Ne réinitialisez pas les poids après `Serialization.load`. Charger les poids
et l’optimiseur ne restaure pas automatiquement une boucle applicative arbitraire :
il reste à enregistrer vos compteurs, RNG et position de données pour une reprise
complète. Les [tests de reprise](12-Tuto-Entrainement-Validation-Reprise-Inference.md)
traitent ce cas séparément.

## Étape 6 — Passer du script à un fichier de configuration

**Niveau autonome.** Le même fichier lit `CONF.model`, `CONF.steps` et `CONF.out`
lorsqu’il est lancé avec `--conf`. Les arguments `--steps` et `--out` restent
prioritaires parce que notre code les lit après les valeurs de configuration.
Ce choix vient du script, pas d’une règle universelle du framework.

Le [tutoriel configuration](10-Tuto-Installation-Configuration.md#6-piloter-le-script-par-tâches-json)
fournit le JSON complet et une tâche courte. Comparez les artefacts des deux
lancements avant de changer de modèle.

La méthode `pipe:train(dataset_path, epochs, lr)` charge réellement le chemin
via `Mimir.Dataset.load`. Ne l’appelez pas pour un simple test de construction.
`pipe:infer` du wrapper `FromRegistry` utilise le chemin historique à entrée
chaîne ; le `Model.forward` numérique de l’atelier possède un contrat différent.

## Exercices et critères de passage

| Niveau | Modification | Contrôle |
| --- | --- | --- |
| Débutant | Passer de huit à trois étapes dans un nouveau dossier | Le marqueur annonce `3` et le checkpoint existe |
| Intermédiaire | Remplacer la cible tout en gardant deux valeurs | Réécrire et expliquer la dérivée de la MSE ; sortie et gradient gardent deux éléments |
| Autonome | Piloter la même exécution par `--conf` et `--run` | Relever la configuration effective et comparer les sorties avec la même seed |
| Développeur | Ajouter une option de script, la vérifier et l’afficher | Une mauvaise valeur échoue avant allocation et ne crée aucun checkpoint |

## Règles de robustesse

- Vérifiez les couples `(ok, erreur)` retournés par l'API.
- Ne supposez pas qu'une option est disponible : lancez `--help`.
- Utilisez `scripts/lua/modules/fs.lua` plutôt que des commandes shell pour les
  opérations de fichiers portables.
- Sauvegardez seulement après un `build` ou un chargement réussi.
- N'initialisez jamais de nouveau les poids après le chargement d'un
  checkpoint.

## Étapes suivantes

- [Du registre au checkpoint](08-Tuto-Registre-Pipeline-Checkpoint.md)
- [Scripting Lua](../02-User-Guide/06-Lua-Scripting.md)
- [Référence de `Mimir.Model`](../03-API-Reference/10-Model.md)
