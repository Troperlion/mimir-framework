# Inférence

Exécuter une inférence propre depuis un modèle créé ou chargé.

**Public concerné :** Débutant à intermédiaire.

> **Prérequis**
>
> Avoir un checkpoint ou une config d'architecture.

## Diagramme d'explication

![Pipeline d'inférence](../graphs/12_inference_pipeline.svg)

Cette page se concentre sur l’inférence **via l’API Lua**.

Voir aussi:

- [API `Mimir.Model`](../03-API-Reference/10-Model.md)
- [Cycle de vie du modèle](02-Model-Lifecycle.md)

## Le chemin “normal”: `Mimir.Model.forward(..., training=false)`

L’inférence consiste à appeler `Mimir.Model.forward(input, false)`.

Points importants:

- Passe `training=false` en inférence pour éviter les comportements “train” (ex: dropout si activé par l’architecture).
- Le `forward()` Lua renvoie typiquement une **table de floats** (vecteur aplati), pas un objet Tensor.
- Utilise de préférence un input en **map** (`{ __input__ = ... }`) pour rester compatible avec les modèles multi-input.

### Pré-requis (runtime)

Dans la plupart des scripts, on configure d’abord:

- `Mimir.MemoryGuard.setLimit(gio)` (protection OOM)
- `Mimir.Allocator.configure({ max_ram_gb=..., enable_compression=true })`
- `Mimir.Model.set_hardware(true)` (si dispo)

Exemples : `scripts/lua/examples/example_conf_inference.lua` et
`scripts/lua/inferences/vae_text_logits.lua`.

### Exemple: charger un checkpoint puis faire un forward

```lua
-- 1) Runtime (optionnel mais recommandé)
pcall(Mimir.MemoryGuard.setLimit, 10)
pcall(Mimir.Allocator.configure, {

  max_ram_gb = 10.0,
  enable_compression = true,
})
pcall(Mimir.Model.set_hardware, true)

-- 2) Créer/build/allouer le modèle (la config doit matcher le checkpoint)
local cfg, err = Mimir.Architectures.default_config("transformer")
assert(cfg, err)
cfg.seq_len = 64
cfg.vocab_size = 2000

assert(Mimir.Model.create("transformer", cfg))
-- Model.build() n'est plus nécessaire (v3.0+: network construit automatiquement)
assert(Mimir.Model.allocate_params())

-- 3) Charger les poids
local ok_load, load_err = Mimir.Serialization.load("checkpoints/mon_model.safetensors", "safetensors")
assert(ok_load ~= false, load_err)

-- 4) (Optionnel) charger tokenizer associé
if Mimir.Tokenizer and Mimir.Tokenizer.load then

  pcall(Mimir.Tokenizer.load, "checkpoints/mon_model/tokenizer.json")
end

-- 5) Forward (inférence)
local ids = {}
for i = 1, cfg.seq_len do ids[i] = 1 end
local neutral = {}
for i = 1, cfg.d_model do neutral[i] = 0.0 end
local out, ferr = Mimir.Model.forward({__input__ = ids, mag = neutral, mod = neutral}, false)
assert(out, ferr)
print("out_len=", #out)
```

## Entrées: liste vs map

Pour les entrées numériques, l’API accepte deux formes :

- liste: `{1,2,3}` ou `{0.1, 0.2}`
- map: `{ __input__ = {...}, text_ids = {...} }`

Recommandation:

- utilise la forme map même pour un seul input: ça évite de casser vos scripts si vous changez de modèle.

## VAEText : prompt naturel, logits et export compact

Après chargement d'un checkpoint VAEText et de son tokenizer, une entrée texte
naturel est acceptée directement :

```lua
local logits, err = Mimir.Model.forward("Le chat dort sur le canapé.", false)
assert(logits, err)
```

Le résultat contient `seq_len * vocab_size` logits bruts, dans l'ordre position
puis token. Il décrit la reconstruction du prompt fourni ; VAEText ne prédit
pas ici le prochain token d'une réponse conversationnelle. Les prompts vides
ou dépassant la fenêtre du checkpoint sont refusés.

Pour éviter de transférer et d'écrire tous les logits, demander le top-k natif :

```lua
local compact, err = Mimir.Model.forward("Le chat dort.", false, {top_k = 5})
assert(compact, err)
-- compact.positions[position].token_ids : IDs zéro-basés
-- compact.positions[position].logits : logits bruts correspondants
print(compact.reconstruction)
```

`top_k` doit être un entier entre 1 et `vocab_size`. La sélection native conserve
les valeurs des logits retenus et la même reconstruction argmax que l'export
complet. Le cache LRU de VAEText conserve seulement les IDs de prompts, avec
une limite de 32 entrées et 256 Kio ; il est invalidé si le tokenizer change.
Les logits sont recalculés avec les poids actuels.

Le script fourni reconstruit l'architecture et charge le tokenizer depuis un
checkpoint RawFolder :

```bash
./run_mimir.sh --lua scripts/lua/inferences/vae_text_logits.lua -- \
  --checkpoint checkpoint/vae_text_windows/final \
  --prompt "Le chat dort sur le canapé." \
  --top-k 5 --out /tmp/vae_text_top5.json --no-viz
```

Sans `--top-k`, le JSON contient la liste complète `logits`, ainsi que
`reconstruction_ids` et `reconstruction`. Avec `--top-k`, le format est
`position_major_top_k` et les valeurs sont rangées dans `positions`. Utiliser
la même topologie et le même tokenizer que pendant l'entraînement. Voir le
[guide VAEText](11-VAEText.md#prompt-naturel-et-logits) pour le contrat complet.

## Génération (LLM)

Pour des Transformers causaux (GPT-style):

- le framework peut exécuter un forward causal (`causal=true` côté config)
- une génération “token par token” performante nécessite généralement un **KV-cache** (prefill + decode)

Le chemin natif fourni est `scripts/lua/inferences/causal_lm_generate.lua`. Il
reconstruit `causal_lm` depuis les métadonnées de son checkpoint RawFolder ou
SafeTensors natif, charge le tokenizer associé et appelle les fonctions
`Mimir.Model.causal_lm_generate` ou `causal_lm_chat`.

```bash
./run_mimir.sh --lua scripts/lua/inferences/causal_lm_generate.lua -- \
  --checkpoint checkpoints/causal_demo/final \
  --prompt "Explique la différence entre hypothèse et preuve." \
  --max-new-tokens 64 --temperature 0.8
```

Le prompt est transmis complet, ou lu avec `--prompt-file`. La longueur du
graphe s'adapte au contexte et au budget de nouveaux tokens, sans plafond égal
à la fenêtre d'entraînement. Il n'y a pas encore de KV-cache : chaque token
recalcule le forward et le coût augmente avec la longueur. Le
[guide causal](12-Transformer-GPT.md#générer-du-texte) décrit le chat, sa mémoire,
les balises et l'arrêt EOS.

### `Mimir.Model.infer(prompt)` (legacy)

`Mimir.Model.infer(prompt: string) -> string|nil` est un chemin historique.

- utile pour certaines démos
- pas recommandé comme base “production”
- n’implique pas automatiquement une boucle d’échantillonnage moderne (sampling + cache)

## Étapes suivantes

- [Page précédente : Entraînement](04-Training.md)
- [Index de la documentation](../00-INDEX.md)
- [Page suivante : Scripting Lua](06-Lua-Scripting.md)
