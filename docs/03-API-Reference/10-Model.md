# `Mimir.Model`

Trouver rapidement le contrat API réel et les paramètres utilisables.

**Public concerné :** Développeur et utilisateur intermédiaire/avancé.

> **Prérequis**
>
> Connaître les commandes de base de Mímir.


`Mimir.Model` pilote le modèle courant : création depuis le registre, allocation
des poids, forward/backward et entraînement. Le graphe natif est défini en
C/C++ dans une classe dérivée de `Model`, ou composé en JavaScript avec
[`nn.Module` et `nn.Sequential`](21-JavaScript-API.md#composer-une-architecture-en-javascript).
MPK est l'alternative expérimentale, encore partielle pour la production ; les
bindings bas niveau de manipulation de couches servent aux tests et aux imports.

> **Note :** Mímir ne gère qu'un seul modèle actif à la fois par contexte. Toutes les fonctions de ce module opèrent sur ce modèle global.

Sources C++ : [enregistrement des fonctions](../../src/scriptings/Lua/luaScripting/LuaScripting.cpp)
et [implémentation des appels](../../src/scriptings/Lua/luaScripting/LuaScriptingModelAndRegistry.cpp).

---

## Sur cette page

- [Cycle de vie d'un modèle](#cycle-de-vie-dun-modèle)
- [Création et construction](#création-et-construction)
- [Paramètres (poids)](#paramètres-poids)
- [Exécution (forward / backward)](#exécution-forward--backward)
- [Entraînement haut-niveau](#entraînement-haut-niveau)
- [API native du modèle causal](#api-native-du-modèle-causal)
- [API native Lumen et entraînement vision](#api-native-lumen-et-entraînement-vision)
- [Recon-Loss supportées (état actuel)](#recon-loss-supportées-état-actuel)
- [DType (précision des poids)](#dtype-précision-des-poids)
- [AMP et calcul distribué](#amp-et-calcul-distribué)
- [Matériel](#matériel)
- [Exemple complet (nouveau modèle)](#exemple-complet-nouveau-modèle)
- [API legacy](#api-legacy)
- [Calibration par feedback de validation](#calibration-par-feedback-de-validation)
- [Voir aussi](#voir-aussi)
- [Étapes suivantes](#étapes-suivantes)

## Cycle de vie d'un modèle

Avant tout appel à `forward()` ou `train()`, le modèle doit passer par ces étapes dans l'ordre :

| Étape | Appel | Rôle |
| ---: | --- | --- |
| 1 | `Mimir.Model.create(type, cfg)` | Enregistre le type et fusionne la config ; **construit aussi le réseau automatiquement (v3.0+)** |
| 2 | `Mimir.Model.allocate_params()` | Alloue les blocs de poids en mémoire |
| 3 | `Mimir.Model.init_weights(method, seed)` OU `Mimir.Serialization.load(path)` | Initialise/charge les poids |
| 4 | `Mimir.Model.forward(input, training)` | Exécute le forward pass |

> **Avertissement :** appeler `forward()` avant `allocate_params()` produit un comportement indéfini. Les étapes 1 à 3 sont obligatoires.

Détails du cycle de vie : [docs/02-User-Guide/02-Model-Lifecycle.md](../02-User-Guide/02-Model-Lifecycle.md).

---

## Création et construction

### `Mimir.Model.create_from_graph(descriptor)`

Construit un modèle `custom_graph` avec des couches et connexions explicites.
Le descripteur contient `name`, `config`, `input_shape`, `outputs` et `layers`.
Chaque couche indique `name`, `type`, `params`, `inputs` et `output` ; le moteur
déduit son nombre de paramètres et contrôle les formes et références.
La sortie unique doit désigner un tenseur existant. Une erreur laisse le modèle
courant intact. Allocation et initialisation restent des étapes séparées.

Ce point d’entrée est partagé par les bridges ; `nn.Module.build(...)` fournit
la composition objet JS et appelle ensuite allocation et initialisation.
Les formes sont fixes, les opérateurs sont ceux du contrat `custom_graph`
décrit dans l’API JS. `Serialization.export_mpk(...)` conserve ce graphe pour
un rechargement via `Model.create(path)`.

`Model.instance_id()` renvoie une identité de l’instance native courante.
Elle n’est pas sauvegardée dans les checkpoints et permet aux objets JS de
refuser les appels lorsqu’un autre modèle est devenu actif.

### `Mimir.Model.create(name, cfg?)`

```
Mimir.Model.create(name: string, cfg?: table) -> true | (false, string)
```

Enregistre l'architecture `name` comme modèle courant et fusionne `cfg` avec la configuration par défaut de cette architecture. **Construit automatiquement le graphe en v3.0+** (l'appel à `build()` est legacy/no-op).

**Paramètres :**

- `name` — nom canonique de l'architecture (ex: `"causal_lm"`, `"transformer"`, `"vae_conv"`, `"diffusion"`). Voir [la liste complète](./11-Architectures.md).
- `cfg` *(optionnel)* — table Lua de surcharge de config. Les clés non spécifiées conservent leurs valeurs par défaut.

**Retour :** `true` en cas de succès, ou `(false, message_erreur)`.

**Exemple :**

```lua
-- Créer un Transformer avec des dimensions réduites
local ok, err = Mimir.Model.create("transformer", {
    seq_len    = 8,
    d_model    = 32,
    num_layers = 2,
    num_heads  = 4,
    mlp_hidden = 64,
    vocab_size = 128,
    output_dim = 16,
})
assert(ok, err)
```

Un chemin existant terminé par `.mpk` ou `.mpk.bin` est également accepté : le
package est décodé, vérifié puis créé via le registre. Ce chemin expérimental
ne charge pas les poids d'un checkpoint.

Pour `causal_lm`, `tie_word_embeddings=true` (défaut) partage la matrice
d'embedding avec la tête de sortie ; `false` alloue une tête indépendante.
L'[importeur Lua Llama](../02-User-Guide/16-Import-External-Llama.md) utilise
ce réglage pour respecter la configuration HF et écrit les poids séparément
du MPK. Le tokenizer HF reste externe ; la passe native accepte ses IDs
sans les réindexer.

`create_from_config(full_config) -> (true, architecture) | (false, err)` sélectionne
le modèle à partir d'une configuration complète. `get_config() -> table | (nil, err)`
retourne une copie de `modelConfig` ; modifier cette table ne reconfigure pas le
modèle courant.

---

### `Mimir.Model.build()` (legacy — no-op en v3.0+)

```
Mimir.Model.build() -> (true, nb_params: int) | (false, string)
```

**Depuis v3.0:** cette fonction est un **no-op** — le modèle est déjà construit lors de `create()`. Cette fonction existe uniquement pour compatibilité avec les scripts legacy.

Historiquement, elle instanciait le graphe de layers à partir du type et de la config enregistrés par `create()`. Maintenant, cette construction se fait **automatiquement dans `create()`**.

**Retour :** `(true, nombre_total_de_paramètres)` ou `(false, message_erreur)` (invariant; nombre toujours disponible après `create()`).

```lua
-- Mode ancien (ne pas utiliser pour nouveaux scripts)
local ok, nb = Mimir.Model.build()
assert(ok, nb)

-- Mode moderne (recommandé)
-- Le réseau est déjà prêt après create() ci-dessus
```

---

## Paramètres (poids)

### `Mimir.Model.allocate_params()`

```
Mimir.Model.allocate_params() -> (true, total: int) | (false, string)
```

Alloue les blocs de mémoire pour tous les poids du modèle. Après cet appel, les poids existent en mémoire mais contiennent des valeurs non initialisées.

```lua
local ok, total = Mimir.Model.allocate_params()
assert(ok, total)
-- Vient ensuite init_weights() ou Serialization.load()
```

---

### `Mimir.Model.init_weights(method?, seed?)`

```
Mimir.Model.init_weights(method?: string = "he", seed?: int = 0) -> true | (false, string)
```

Initialise les poids selon la méthode spécifiée. À appeler uniquement pour un **nouveau** modèle — pour reprendre un entraînement, utilisez `Mimir.Serialization.load()` à la place.

**Méthodes disponibles :**

| Méthode | Description |
|---|---|
| `"he"` | He (Kaiming) — recommandé pour ReLU et variantes |
| `"xavier"` | Xavier/Glorot — recommandé pour tanh/sigmoïd |

```lua
assert(Mimir.Model.init_weights("he", 42))  -- seed 42 pour reproductibilité
```

---

### `Mimir.Model.total_params()`

```
Mimir.Model.total_params() -> int
```

Retourne le nombre total de paramètres scalaires du modèle. Pour estimer la
taille brute, multipliez par `bytes` du dtype correspondant, disponible via
`Mimir.Architectures.dtypes()`.

---

## Exécution (forward / backward)

### `Mimir.Model.forward(input, training?, options?)`

```
Mimir.Model.forward(input: table, training?: bool = true)
    -> table<float> | (nil, string)
Mimir.Model.forward(prompt: string, training?: bool = false, options?: {top_k: int})
    -> table<float> | table | (nil, string)  -- forme texte réservée à vae_text
```

Exécute le forward pass du modèle. Les entrées en tableau ont deux formes :

**Forme liste** — pour un seul tenseur d'entrée :

```lua
local out = Mimir.Model.forward({0.1, 0.2, 0.3}, false)
```

**Forme map** — pour les entrées nommées (multi-input) :

```lua
local out = Mimir.Model.forward({
    __input__ = float_tensor,
    text_ids  = int_ids,
}, false)
```

Toutes les clés chaîne associées à un tableau sont transmises comme tenseurs
nommés en `float`, à l'exception de `text_ids` qui conserve le chemin entier.
Cela permet notamment d'appeler un graphe NMS avec `boxes`, `scores` et
`classes`.

Dans une liste, des valeurs toutes entières sélectionnent le chemin des IDs ;
dans une map, seule la clé `text_ids` conserve le type entier. Respectez le
contrat du modèle : `t5` et `vae_text` attendent `text_ids`, tandis que
`causal_lm` et `transformer` utilisent `__input__` pour leurs IDs. Le modèle
`transformer` est un encodeur avec une sortie de taille `output_dim`, pas une
tête de génération de logits `seq_len*vocab_size`.
Son graphe lit aussi `mag` et `mod`, chacun de taille `d_model`. La forme map
doit les fournir explicitement, avec des zéros si vous ne les utilisez pas.

> **Conseil :** privilégiez toujours la forme **map**, même pour un seul tenseur d'entrée. Elle rend vos scripts compatibles avec les architectures multi-input sans modification.

**Le flag `training`** contrôle plusieurs comportements :
- `true` — active le dropout, accumule les statistiques de normalisation, autorise le backward
- `false` — désactive le dropout, utilise les statistiques figées (BatchNorm), et peut activer certains fast-paths GPU supplémentaires (ex: Conv2d)

```lua
-- Inférence
local output, err = Mimir.Model.forward({ __input__ = ids }, false)
assert(output, err)

-- Training
local output = Mimir.Model.forward({ __input__ = ids }, true)
```

---

### Prompt naturel VAEText et export top-k

Avec le modèle courant `vae_text`, `forward` accepte aussi une chaîne :

```lua
local logits, err = Mimir.Model.forward("Le chat dort.", false)
assert(logits, err)
local compact, compact_err = Mimir.Model.forward("Le chat dort.", false, {top_k = 5})
assert(compact, compact_err)
```

La chaîne déclenche une inférence déterministe sur la moyenne latente. Elle
utilise le tokenizer du modèle, sans enrichir son vocabulaire. Cette forme ne
change pas l'encodage enregistré : `text_tokenization="bpe"` applique les
sous-mots BPE ; `"words"` conserve les recherches de mots entiers. Un checkpoint
sans ce champ reste en `words` pour préserver ses poids et ses IDs. Elle ne
prépare pas de backward, même si un flag `training=true` est fourni ; utiliser
`false` explicitement. Les chaînes vides et les prompts dépassant `seq_len`
tokens, balises BOS/EOS incluses lorsqu'elles existent, sont refusés.

Sans `top_k`, le résultat est une liste de `seq_len * vocab_size` logits bruts,
à plat dans l'ordre position puis identifiant du token. La forme à entrées
nommées conserve la sortie complète du graphe VAE, avec ses statistiques
latentes et têtes auxiliaires. Les logits correspondent à la reconstruction
du prompt fourni.

`top_k` doit être un entier compris entre 1 et `vocab_size`. La sélection est
calculée nativement avant le transfert vers Lua. La table renvoyée contient :

| Champ | Contenu |
| --- | --- |
| `seq_len`, `vocab_size`, `top_k` | Dimensions et nombre de candidats par position |
| `layout`, `task` | `"position_major_top_k"`, `"reconstruction"` |
| `positions[i].token_ids` | `top_k` IDs zéro-basés, classés par logit décroissant ; égalités départagées par ID croissant |
| `positions[i].logits` | Les logits bruts correspondants, sans softmax |
| `reconstruction_ids` | Un ID argmax par position |
| `reconstruction` | Texte décodé depuis ces IDs |

Les tableaux Lua et `positions` sont indexés à partir de 1 ; les IDs de tokens
restent zéro-basés. Le cache LRU natif retient l'encodage d'au plus 32 prompts,
pour 256 Kio de texte et d'IDs. Il est invalidé si le tokenizer ou le mode
`text_tokenization` change.
Les logits sont recalculés avec les poids courants à chaque appel.

Pour exporter ces résultats en JSON, voir
[`vae_text_logits.lua`](../../scripts/lua/inferences/vae_text_logits.lua) et le
[guide VAEText](../02-User-Guide/11-VAEText.md#prompt-naturel-et-logits).
Ce script ajoute `reconstruction_active_ids` et `reconstruction_active`, limités
aux positions de contenu du prompt, hors PAD/BOS/EOS, et affiche cette vue dans
le terminal. Les logits, positions et champs `reconstruction_ids` /
`reconstruction` conservent leurs `seq_len` positions complètes ; les slots PAD
ne possèdent pas de cible de reconstruction supervisée.

---

### `Mimir.Model.backward(grad_out)`

```
Mimir.Model.backward(grad_out: table<float>) -> true | (false, string)
```

Exécute la passe backward (rétropropagation). `grad_out` est le gradient de la loss par rapport à la sortie du modèle — il doit avoir la même taille que la sortie de `forward()`.

> **Note :** dans les scripts haut-niveau (`Model.train()`), `backward()` est appelé automatiquement. Utilisez cette fonction uniquement si vous écrivez une boucle d'entraînement manuelle.

---

### `Mimir.Model.optimizer_step(learning_rate, optimizer?)`

```
Mimir.Model.optimizer_step(learning_rate: number, optimizer?: string = "adamw")
    -> true | (false, string)
```

Applique une étape SGD, Adam, AdamW, Lion, Adafactor, RAdam, NAdam, RMSprop
ou LAMB. L'état de l'optimiseur est conservé entre les appels et peut être
inclus dans un checkpoint.

Le nom d'optimiseur est pris en compte lors de la création de son état. Passer
un autre nom aux appels suivants ne remplace pas l'état déjà chargé ou créé.
`get_gradients() -> table<float> | (nil, err)` expose les gradients aplatis dans
l'ordre des couches, poids puis biais pour chaque couche.

---

### `Mimir.Model.zero_grads()`

```
Mimir.Model.zero_grads() -> true | (false, string)
```

Remet à zéro tous les gradients accumulés. À appeler au début de chaque step d'entraînement manuel, avant `forward()`.

---

## Entraînement haut-niveau

### `Mimir.Model.train(epochs, lr)`

```
Mimir.Model.train(epochs: int, lr: number)
    -> (true, step_global: int) | (false, string)
```

Lance la boucle d'entraînement complète. Le comportement exact dépend de
l'architecture : des chemins dédiés vivent dans `LuaScriptingModelAndRegistry.cpp`
et les contrats natifs `trainStep`. Le step VAE est implémenté dans
`src/Models/VAETraining.cpp`.

**Prérequis :** le dataset doit être chargé avant cet appel (`Mimir.Dataset.load()`).

```lua
Mimir.Dataset.load("dataset_2/")
assert(Mimir.Model.train(50, 1e-4))
```

> **Note :** si le processus reçoit `Ctrl+C` pendant l'entraînement, Mímir effectue un checkpoint d'interruption propre avant de terminer (si `cfg.checkpoint_dir` est défini).

### Parcours texte VAEText

`Model.train()` lit ces champs dans le `modelConfig` de `vae_text` :

| Champ | Défaut et contrat |
| --- | --- |
| `text_context_version` | `3` pour un nouveau modèle : requêtes latentes apprises et décodeur à attention croisée sur `z`. Les versions `1` et `2` conservent leur graphe historique |
| `decoder_causal` | `false` en version 3 : reconstruction parallèle. Les versions 1 et 2 utilisent leur valeur sauvegardée, ou `true` si elle est absente |
| `text_mask_warmup_steps` | `1000` pour un nouveau modèle version 3 : le ratio de masquage croît de zéro jusqu'à `text_mask_ratio`. `0` applique immédiatement le ratio demandé |
| `posterior_warmup_steps` | `3000` pour un nouveau modèle version 3 : l'entraînement utilise d'abord `z=mu`, puis autorise le bruit latent si `stochastic_latent=true` |
| `posterior_noise_warmup_steps` | `1000` pour un nouveau modèle version 3 : après la période déterministe, l'écart type du bruit augmente progressivement jusqu'à sa valeur complète. `0` l'active immédiatement à la fin de cette période |
| `text_window_mode` | `"sample"` si absent dans l'API native ; le script officiel choisit `"all"` pour un nouveau run |
| `text_tokenization` | `"words"` si absent dans l'API native ; `"bpe"` exige un tokenizer BPE. Le script officiel résout `--text-tokenization auto` selon le tokenizer chargé pour un nouveau run et sauvegarde le résultat |
| `steps_per_epoch` | `0` : une passe complète sur toutes les fenêtres ; entier positif : budget de mises à jour par époque, curseur conservé à l'époque suivante |
| `text_token_cache_dir` | `<checkpoint_dir>/token-cache` ; le script utilise `<out-dir>/token-cache` ou le dossier `--output-model` |
| `text_token_cache_block_bytes` | `262144` octets ; bloc natif entre 1 et 16 Mio, option du script au moins 64 octets |
| `autosave_every_steps` | `0` : sauvegardes en pas désactivées ; positif : checkpoints `step_N` en mode `all` |
| `text_window_trace` | `false` ; `true` écrit `text_windows.jsonl` pour inspecter les fenêtres |
| `validate_every_steps` | `0` si absent dans la boucle native, `100` dans le script officiel ; positif : cadence de validation en pas optimiseur |
| `validate_items` | `8` : nombre maximal de fenêtres fixes évaluées, réparties entre les sources de validation disponibles |
| `validate_window_stride_tokens` | `8 * seq_len` : distance entre deux fenêtres d'une même source ; doit être au moins `seq_len` |

Les trois warmups ci-dessus sont sauvegardés et repris avec leur compteur
optimiseur. Un ancien checkpoint sans ces champs conserve la valeur `0` ;
leur absence ne lui applique pas le curriculum des nouveaux modèles. Le
masquage effectif et l'amplitude du bruit sont publiés sous
`text_mask_ratio_effective` et `posterior_noise_scale_effective`. La validation
et l'inférence de reconstruction utilisent toujours la moyenne latente, sans
masquage. La version décrit la topologie : la changer ne convertit pas des
poids existants. Utiliser un nouveau dossier et `--resume false` pour entraîner
la version 3 plutôt que reprendre un checkpoint 1 ou 2.

Le mode `all` consomme toutes les fenêtres d'un fichier texte brut avant de
passer au suivant, sans mélanger fichiers et splits. La dernière fenêtre est
complétée par PAD. BOS/EOS sont ceux du fichier tokenisé. Le cache incrémental
persiste les tokens déjà préparés et contrôle les sources indexées avant leur
utilisation ; voir [le contrat Dataset](13-Dataset.md#cache-de-fenêtres-vaetext).
Les captions d'annotations passent par le mode historique `sample`. Les deux
parcours, la validation et les prompts utilisent le même `text_tokenization`.
Les métriques `input_tokens`, `input_unk_tokens` et `input_unk_ratio` comptent
les entrées propres avant masquage, hors PAD/BOS/EOS ; le ratio est entre 0 et 1.

Les fenêtres de validation sont préparées au premier passage de validation,
après une mise à jour, puis réutilisées. Une source peut fournir plusieurs
fenêtres aux offsets `0`, `validate_window_stride_tokens`, puis leurs multiples,
dans la limite de sa longueur et du budget `validate_items`. Le mode `all`
ne tokenise que le préfixe nécessaire à ces fenêtres et conserve le curseur
d'entraînement. Le bilan `validation_metrics.jsonl` indique
`window_protocol="fixed_stride_v1"`, `window_stride_tokens`, ainsi que
`token_offset` et `active_tokens` pour chaque fenêtre. La source vient du split
de validation indexé ou du holdout de fichiers ; `validate_holdout=false`
permet explicitement une mesure sur les fichiers d'entraînement.

Le checkpoint conserve `training_state.completed_epochs`, `global_step` et
`training_state.text_windows` : identité du corpus/tokenizer, `data_pass`,
`file_position`, `token_offset`, `epoch_step` et métadonnées des sources.
L'ordre des fichiers est déterminé par la seed et la passe du corpus. Le
curseur désigne le prochain token à entraîner. Charger les poids seuls ne
reconstitue pas ce parcours ; utiliser le script officiel avec `--resume` et
son checkpoint tokenizer/optimiseur. Les anciens checkpoints sans mode restent
en `sample` et `words`, et une reprise refuse les changements de parcours,
d'encodage ou de budget. Passer un ancien run en BPE exige un nouveau run.

Sans budget de pas connu (`all`, `steps_per_epoch=0`), la boucle exige
`decay_strategy="none"` ; le script le configure par défaut et n'invente pas
un nombre de pas depuis le nombre de fichiers. Un warmup explicite reste
possible. Le [guide VAEText](../02-User-Guide/11-VAEText.md#parcours-complet-et-cache-de-tokens)
donne les commandes et les limites de reprise.

## API native du modèle causal

Ces méthodes exigent le modèle courant `causal_lm`. La préparation, le sampler,
la validation et la génération sont implémentés par `CausalLMModel` ; le script
d'entraînement configure ces méthodes natives.

| Appel | Retour et rôle |
| --- | --- |
| `causal_lm_prepare_corpus(path, tokenizer_path="", bpe_merges=1000, seed=1337)` | `(true, stats)` ou `(false, err)` ; prépare le corpus et son tokenizer **avant allocation** |
| `causal_lm_train(steps, lr, seed=1337)` | `(true, completed)` ou `(false, err)` ; `steps` est la cible globale de pas optimiseur, `completed` le nombre effectué pendant cet appel |
| `causal_lm_generate(prompt, opts?)` | texte ou `(nil, err)` ; génération autorégressive |
| `causal_lm_chat(message, memory_path="", opts?)` | texte ou `(nil, err)` ; conversation avec historique géré par le modèle |
| `causal_lm_reset_memory(memory_path="")` | `true` ou `(false, err)` |
| `causal_lm_memory_size(memory_path="")` | nombre de tours ou `(nil, err)` |

Les statistiques de préparation comprennent `samples`, `tokens`, `dataset_samples`,
`validation_samples`, `validation_tokens`, `validation_holdout`, `validation_source`,
`vocab_size`, `vocab_capacity`, `bpe_merges`, `tokenizer_reused` et
`tokenizer_bpe_updated`. Charger un tokenizer déjà étudié ne demande pas à lui
seul un nouvel apprentissage de merges. Les modes de reconstruction explicite
restent configurables dans le [guide causal](../02-User-Guide/12-Transformer-GPT.md#tokenizer).

Options de génération : `max_new_tokens=128`, `top_k=40`, `temperature=0.8`,
`top_p=0.95`, `seed=1337`, `stop_id=-1`, `use_memory=true`, `system_prompt=""`, `use_system_prompt=true`,
`raw_prompt=false`, `thinking=true` et `max_thinking_tokens=32`.
Avec `trace_tokens=true`, les deux méthodes renvoient `(texte, nil, trace)` :
`trace.prompt` contient les IDs effectifs, `trace.generated` les tokens émis,
et `trace.steps` les diagnostics natifs. Chaque pas donne `prompt_length`,
`logits_position` (base 0), `selected_token_id`, `control_phase` et
`forced_control`. Le premier pas fournit aussi `first_step_logits_min`,
`first_step_logits_max`, `first_step_top10_ids` et
`first_step_top10_probabilities`. Une frontière forcée est signalée explicitement.
`raw_prompt` ignore formatage, mémoire et contraintes de contrôle ; le BOS reste
ajouté. L'inférence ne modifie pas le tokenizer.

Pour un index, la préparation lit tous les documents des profils et splits afin
de compléter le vocabulaire, en conservant les IDs et fusions BPE existants.
Les compteurs `tokenizer_scan_documents`, `tokenizer_scan_bytes` et
`tokenizer_scan_scope` sont accessibles via `Mimir.Model.get_config()`.
Les poids apprennent uniquement sur le `train` du profil sélectionné.
Le `control_template` résolu depuis l'index est sauvegardé dans le checkpoint.
Le contexte d'inférence s'adapte au prompt et au budget de génération ; sa taille
reste soumise à la mémoire et au coût du calcul. `seq_len` définit la fenêtre
d'entraînement, sans promettre un contexte physiquement illimité.

L'entraînement publie la cross-entropy, la perplexité et la précision du prochain
token dans les moniteurs. La validation se configure notamment avec
`validate_every_steps` et `validate_items`. Pour la reprise, utilisez le script
officiel qui reconstruit la topologie du checkpoint, charge tokenizer et état
optimiseur puis conserve son compteur global ; un simple rechargement des poids
ne restaure pas à lui seul la boucle Lua.

## API native Lumen et entraînement vision

Les appels `lumen_*` ci-dessous exigent un modèle courant `lumen_diffusion`
construit, alloué et initialisé ou rechargé. Ils n'exécutent pas la boucle Lua
complète : sélection des données, tokenizer, calibration, ordre des exemples,
validation, feedback et sauvegardes restent gérés par
[`train_lumen_diffusion.lua`](../../scripts/lua/training/train_lumen_diffusion.lua).
Le [guide Lumen](../02-User-Guide/04-Training.md#lumen--partitions-et-descriptions)
décrit ce parcours et ses règles de reprise.

| Appel | Retour |
| --- | --- |
| `lumen_train_step(image, prompt, seed, learning_rate, optimizer?, options?)` | `stats` ou `(nil, err)` ; une mise à jour native. |
| `lumen_validate_step(image, prompt, seed, options?)` | `stats` ou `(nil, err)` ; évaluation sans mise à jour des poids. |
| `lumen_text2img(prompt, seed?, steps?, guidance?, sampling?)` | `(pixels, width, height, channels)` ou `(nil, err)`. |
| `conditioning_prompt(caption, annotation?)` | Contexte texte ou `(nil, err)` ; aucun modèle courant nécessaire. |
| `vision_train_step(input, target, options?)` | `stats` ou `(nil, err)` ; contrat `trainStep` du modèle de vision courant. |

### Images et pas d'entraînement Lumen

`image` est un tableau Lua contigu de valeurs finies dans `[0,255]`, arrondies
en octets par le binding, de taille `image_w * image_h * image_c`. La disposition
est HWC, avec la géométrie effective du VAE. Le binding n'effectue ni
redimensionnement ni conversion des canaux. `Dataset.get().image` fournit du
RGB : pour un décodeur à un ou quatre canaux, le script d'entraînement adapte
explicitement les données avant l'appel. `prompt` est une chaîne obligatoire,
éventuellement vide ; `seed` et `learning_rate` sont également requis.

`optimizer` est une chaîne, par défaut `"adamw"`. Pour fournir le sixième
argument en conservant ce défaut, passer explicitement `nil` en cinquième
position. La table d'options ne remplace pas l'argument optimiseur :

```lua
local stats, err = Mimir.Model.lumen_train_step(
    image, item.text or "", 42, 1e-4, nil, {
      annotation = item.annotation,
      mask = item.mask,
      text_only = true,
      lr_warmup_steps = 100,
      lr_decay_strategy = "none",
    })
assert(stats, err)
print(stats.loss, stats.learning_rate)
```

| Options du sixième argument | Effet |
| --- | --- |
| `annotation` | Métadonnées structurées conservées par le chargeur. |
| `mask` | Tableau d'octets en niveaux de gris, de taille `image_w * image_h`, pour la pondération spatiale. |
| `bbox_loss_weight` | Intensité des pondérations des régions et relations ; le texte de contexte reste indépendant de cette valeur. |
| `text_only` | Utilise uniquement la caption primaire ou alternative retenue si elle est non blanche ; les objectifs spatiaux restent actifs. |
| `drop_conditioning` | Utilise le contexte texte vide pour ce pas. |
| `lr_warmup_steps`, `lr_decay_strategy` | Configure le warmup et la décroissance appliqués par l'optimiseur natif. |
| `lr_base`, `lr_min`, `lr_total_steps`, `lr_decay_rate`, `lr_decay_steps` | Paramètres du calendrier LR, également conservés dans la configuration du modèle. |
| `epoch`, `total_epochs`, `batch`, `total_batches`, `completed_steps`, `loss_sum_before` | Informations de progression destinées au moniteur. |

Les captions alternatives sont sélectionnées de façon reproductible selon
la graine, sans modifier le texte source. Les statistiques comprennent `loss`,
`mse`, `mse_unweighted`, `epsilon_zero_mse`, `epsilon_rms`, `epsilon_cosine`,
`context_tokens`, `bbox_count`, `mask_pixels`, `skeleton_region_count`,
`relation_count`, `relation_loss`, `grad_norm`, `grad_max_abs`, `timestep`,
`text_only_conditioning` et `stop_requested`. Le pas d'entraînement ajoute
`learning_rate` (valeur réellement appliquée) et `requested_learning_rate`
(avant scheduling natif, après une éventuelle surcharge LIVE).
`loss` suit `prediction_type` : bruit en mode epsilon, latent propre calibré
en mode sample. Voir les [objectifs et conditionneurs](11-Architectures.md#lumen_diffusion-avec-causallm-préentraîné).

La calibration manuelle du VAE utilise `lumen_begin_vae_calibration()`
(`true` ou `(false, err)`), puis `lumen_add_vae_calibration_image(image)` pour
chaque image et `lumen_finish_vae_calibration()` (`stats` ou `(nil, err)`).
L'entraîneur officiel effectue ces étapes sur sa partition train.

### Validation, génération et contexte

`lumen_validate_step` accepte `annotation`, `mask` et `bbox_loss_weight`, ainsi
que `sample_steps`, `guidance`, `sampler` et `scheduler`. Ces quatre réglages
de génération sont enregistrés dans `modelConfig.validation_*` et réutilisés
par les validations suivantes. Les défauts natifs sans configuration sont
`min(30, diffusion_steps)` pas et une guidance de `1` ; le script officiel
fournit ses propres valeurs explicites.

La validation mesure à la fois le débruitage et une génération complète depuis
du bruit indépendant. Elle fournit `reconstruction_mae` et
`reconstruction_mse` pour le contexte annoté. Lorsqu'une description existe,
`has_text_description=true` et `text_reconstruction_mae` /
`text_reconstruction_mse` mesurent également la caption seule, avec la même
graine. Les statistiques de gradients et les champs de reconstruction exposés
par la table commune ne doivent pas être interprétés comme des mesures faites
à chaque pas d'entraînement : ils appartiennent aux chemins qui les calculent.

Pour `lumen_text2img`, les défauts positionnels sont `seed=1337`, `steps=30` et
`guidance=5`. Le cinquième argument surcharge le sampler, le scheduler et leurs
paramètres numériques pour cet appel, en héritant du modèle pour les champs
absents. Les valeurs positionnelles de graine et de pas, y compris leurs
défauts, sont prioritaires sur `sampling.seed` et `sampling.steps`. Un `nil`
permet de conserver une valeur positionnelle par défaut sans déplacer la table :

```lua
local pixels, width, height, channels = Mimir.Model.lumen_text2img(
    "une forêt au bord d'une rivière", nil, 30, nil,
    {sampler="dpmpp_2m_sde", scheduler="karras"})
assert(pixels, width) -- width contient le message en cas d'échec.
```

`pixels` contient les octets entrelacés HWC de l'image générée. Les quatre
valeurs de succès sont distinctes : les bridges doivent conserver tous les
résultats pour lire la géométrie. Voir les
[options et contraintes de sampling](25-Diffusion-Sampling.md).

`conditioning_prompt(caption, annotation)` construit le contexte natif à partir
du texte fourni et des champs structurés disponibles : entités, régions,
squelettes, relations, attributs, identité, OCR, éclairage et composition.
Il ne tokenise pas et n'invente pas de description pour les champs manquants.
L'annotation peut être omise ou valoir `nil`, auquel cas la caption est
renvoyée telle quelle. La sélection des alternatives est effectuée par le pas
Lumen, pas par ce helper. Voir les [annotations de dataset](13-Dataset.md).

### Pas de vision générique

`vision_train_step(input, target, options?)` prend deux tableaux de flottants
déjà préparés selon les conventions du modèle. `options.learning_rate` vaut
`1e-4` par défaut, `options.optimizer` vaut `"adamw"`. La table accepte aussi
`annotation`, `loss_weights` et `text_ids` lorsque le contrat du modèle les
prend en charge. La table de retour fournit `loss`, `grad_norm`,
`grad_max_abs` et les métriques propres au modèle. Une architecture dépourvue
de contrat compatible produit une erreur.

Pour `Gan_Style`, les entrées sont les images source et style en CHW RGB,
normalisées par le script dans `[-1,1]`. Les options supplémentaires
`real_label` et `grad_clip_norm` actualisent les réglages du modèle. Les
pondérations spatiales génériques ne sont pas prises en charge par ce GAN.
Les [contrats GAN](11-Architectures.md#gan-et-discriminateurs) décrivent
l'alternance G/D et ses statistiques ; les valeurs d'entrée ne sont pas
interchangeables avec les octets HWC des appels Lumen.

## Recon-Loss supportées (état actuel)

Le paramètre `modelConfig.recon_loss` est interprété selon le chemin d'entraînement (VAE, diffusion, VAEText, etc.).

### Noms supportés (généraux)

| Valeur `recon_loss` | Alias | Disponibilité | Notes |
| --- | --- | --- | --- |
| `mse` | `l2` | générale | défaut dans la plupart des chemins |
| `mae` | `l1` | générale | erreur absolue moyenne |
| `bce` | - | reconstruction de pixels | binary cross-entropy, cibles dans `[0,1]` ; incompatible avec les logits de tokens VAEText |
| `huber` | - | générale | `delta` configurable |
| `smoothl1` | `smooth_l1` | générale | équivalent Huber |
| `charbonnier` | - | générale | robuste, `eps` configurable |
| `gaussian_nll` | `nll_gaussian`, `gaussian-nll` | générale | NLL gaussienne |

### Noms supportés (spécifiques)

| Valeur `recon_loss` | Disponibilité | Notes |
| --- | --- | --- |
| `ce` | VAEText à logits | cross-entropy par token, moyennée sur les positions non PAD |
| `cross_entropy` | VAEText | alias de `ce` |
| `cross-entropy` | VAEText | alias de `ce` |
| `xent` | VAEText | alias court |

`ce` consomme des logits bruts de forme `seq_len × vocab_size` et une liste
d'IDs entiers ; elle calcule un log-softmax stable et son gradient, sans
one-hot dense. La loss et son gradient passent par le routeur commun de pertes
(`RuntimeLossGrad::text_cross_entropy` / opération `CrossEntropy`). Le runtime
retenu dépend des capacités disponibles et de sa politique de sélection ;
choisir CE ne force pas un backend GPU.

Les menus Recon-Loss de Viz et de htop ainsi que l'éditeur de configuration
affichent `ce` pour une tête de logits VAEText. Les alias sont normalisés vers
`ce`, y compris en entrée de la CLI `--recon-loss`. Les pertes de pixels ne
sont pas proposées à cette tête. Les configurations Lua/JavaScript/Rust
utilisent le même champ `recon_loss` et la même validation native.

Le CSV historique du moniteur nomme encore `mse` sa colonne de reconstruction,
même lorsque la loss sélectionnée est CE. Avec `recon_loss=ce` explicitement
présent dans les métadonnées ou `show-graph --recon-loss ce`, le rapport lit
cette colonne comme une CE et l'étiquette `Reconstruction (ce)`.

### Hyperparamètres associés

Selon le type choisi, ces clés de config peuvent s'appliquer :

- `huber_delta` (ou `smoothl1_delta`, `smoothl1_beta`)
- `charbonnier_eps`
- `nll_sigma` (ou `gaussian_nll_sigma`)

### Important

- Certains chemins internes publient `recon_loss_type` avec des valeurs comme `bce_logits` pour l'affichage/monitoring; ce label peut être émis même si la clé `recon_loss` n'est pas utilisée telle quelle dans la config.
- Une tête de logits VAEText exige `ce` : une perte de pixels telle que `bce`
  est refusée avant le calcul des gradients. Le chemin de reconstruction de
  pixels refuse également `ce`, car il ne possède ni IDs de classes ni axe
  vocabulaire. Ces incompatibilités ne se replient pas vers `mse`.

---

## DType (précision des poids)

### `Mimir.Model.dtype(dtype?)`

```
Mimir.Model.dtype()             -> string
Mimir.Model.dtype(dtype: string) -> (true, dtype) | (false, string)
```

Lit ou fixe le **dtype par défaut** du modèle. Ce dtype est utilisé notamment lors de la sérialisation pour déterminer le format de stockage des poids.

Dtypes et alias acceptés :

- flottants : `float32`/`float`/`f32`, `float16`/`f16`/`fp16`,
  `bfloat16`/`bf16`, `float64`/`double`/`f64` ;
- signés : `int8`, `int16`, `int32`, `int64` et alias `i8` à `i64` ;
- non signés : `uint8`, `uint16`, `uint32`, `uint64` et alias `u8` à `u64` ;
- booléen : `bool`/`b1`.

La liste autoritative est accessible avec `Mimir.Architectures.dtypes()`.

Accessible aussi via l'alias **`Mimir.model.dtype`** (lowercase) :

```lua
-- Lire le dtype courant
local dt = Mimir.model.dtype()
print("dtype:", dt)  -- ex: "float32"

-- Changer le dtype (impact sur la sérialisation)
local ok, err = Mimir.model.dtype("float16")
assert(ok, err)
```

> **Note :** vous pouvez aussi définir `cfg.dtype = "float16"` lors de `Model.create()`. Dans ce cas, le dtype est propagé automatiquement sans appel explicite à cette fonction.

---

## AMP et calcul distribué

`set_autocast() -> string` lit le dtype de calcul autocast ;
`set_autocast(dtype) -> (true, dtype) | (false, err)` accepte `float32`, `float16`
et `bfloat16` (et leurs alias flottants). Les deux derniers nécessitent un build
avec `ENABLE_AMP=ON`. Ce réglage est distinct du dtype de stockage des poids ;
la couverture numérique dépend du runtime et de l'opération.

`Mimir.Distributed` expose `initialize()`, `shutdown()`, `rank()`, `world_size()`,
`is_main_process()` et `barrier()`. Les opérations de cycle de vie/barrière
retournent `true` ou `(false, err)` ; les accesseurs retournent un entier ou un
booléen. `initialize` exige `ENABLE_MPI=ON` et une implémentation MPI C++ ; il ne
lance pas d'autres processus. Utilisez le lanceur MPI pour un groupe de plusieurs
rangs. Sans initialisation, les accesseurs décrivent le rang local 0 de taille 1.

`Mimir.Benchmark.now() -> number` fournit l'horloge monotone en secondes utilisée
par les scripts de mesure.

## Matériel

### `Mimir.Model.hardware_caps()`

```
Mimir.Model.hardware_caps() -> table
```

Retourne une table de capacités matérielles : flags CPU `avx2`, `fma`, `f16c`,
`bmi2`, sous-table `simd` avec l'ISA sélectionnée et les variantes SSE/AVX/AVX512,
ainsi que les états `tpu` et `fpga`. Ces états décrivent une détection/session,
sans certifier que chaque couche du modèle s'exécute sur ce matériel.

```lua
local caps = Mimir.Model.hardware_caps()
print(caps.avx2, caps.fma, caps.f16c, caps.bmi2)
```

---

### `Mimir.Model.set_hardware(enabled)`

```
Mimir.Model.set_hardware(enabled: bool) -> true
```

Active ou désactive les optimisations matérielles CPU (SIMD, etc.). Désactiver peut être utile pour déboguer des résultats numériques.

---

## Exemple complet (nouveau modèle)

```lua
-- 1. Configuration
local cfg = {
    seq_len    = 8,
    d_model    = 32,
    num_layers = 2,
    num_heads  = 4,
    mlp_hidden = 64,
    vocab_size = 128,
    output_dim = 16,
    causal     = true,
}

-- 2. Cycle de vie
assert(Mimir.Model.create("transformer", cfg))
local nb_params = Mimir.Model.total_params()
print(string.format("%.2f M paramètres", nb_params / 1e6))

assert(Mimir.Model.allocate_params())
assert(Mimir.Model.init_weights("he", 0))

-- 3. Forward (inférence)
local ids = {}
for i = 1, cfg.seq_len do ids[i] = math.random(0, cfg.vocab_size - 1) end

local zeros = {}
for i = 1, cfg.d_model do zeros[i] = 0.0 end
local output, err = Mimir.Model.forward({
    __input__ = ids, mag = zeros, mod = zeros,
}, false)
assert(output, err)
assert(#output == cfg.output_dim)
print(string.format("Sortie : %d flottants", #output))
```

---

## API legacy

### `Mimir.Model.infer(prompt)`

```
Mimir.Model.infer(prompt: string) -> string | nil
```

Chemin historique avec résultats de remplacement dans certains cas, sans
contrat de génération autorégressive. Pour le causal, utilisez
`causal_lm_generate` ou `causal_lm_chat` ; pour les autres modèles, utilisez
`forward()` avec leur contrat d'entrée.

---

## Calibration par feedback de validation

Les chemins de validation de `Model.train()` peuvent ajuster le learning rate
effectif. Le contrôleur VAE possède une politique dédiée, distincte du feedback
générique décrit ci-dessous. Ce réglage n'active pas la validation et ne
s'applique pas automatiquement à toute boucle d'entraînement. Voir
[Entraînement — Calibration](../02-User-Guide/04-Training.md#calibration-par-feedback-de-validation).

### Paramètres dans `modelConfig`

| Paramètre | Type | Défaut | Description |
| --- | --- | --- | --- |
| `val_feedback_enabled` | bool | `true` | Active le mécanisme quand ce chemin effectue une validation |
| `val_reward_factor` | float | `1.05` | Multiplicateur LR si amélioration |
| `val_penalty_factor` | float | `0.70` | Multiplicateur LR si dégradation |
| `val_lr_scale_min` | float | `0.10` | Borne inférieure du multiplicateur cumulé |
| `val_lr_scale_max` | float | `1.50` | Borne supérieure du multiplicateur cumulé |
| `val_improve_thresh` | float | `0.001` | Seuil d'amélioration relative minimale pour déclencher la récompense |
| `val_feedback_min_steps` | int | `0` | Steps d'entraînement avant activation |

**Comment fonctionne le multiplicateur :**

Un facteur `val_lr_scale` (initialement `1.0`) est appliqué en permanence au learning rate :

```
lr_effectif = lr_base × val_lr_scale
```

Le premier point initialise la référence. Ensuite, le feedback générique
récompense une amélioration relative dépassant `val_improve_thresh`, pénalise
une dégradation dépassant ce seuil et ne change rien sur un plateau. La
récompense borne le facteur par `val_lr_scale_max` et la pénalité par
`val_lr_scale_min`. Le contrôleur VAE prend aussi en compte la reconstruction
et le KL ; sa politique n'est pas résumée par cette seule comparaison.

```lua
-- Exemple : feedback agressif
local cfg = {
    val_feedback_enabled   = true,
    val_reward_factor      = 1.10,   -- +10 % LR si amélioration
    val_penalty_factor     = 0.65,   -- -35 % LR si dégradation
    val_lr_scale_min       = 0.05,   -- LR ne descend jamais en dessous de 5 % du LR de base
    val_lr_scale_max       = 2.00,
    val_improve_thresh     = 0.005,  -- l'amélioration doit être > 0.5 %
    val_feedback_min_steps = 200,    -- attendre 200 steps avant d'activer
}
```

---

## Voir aussi

- [Cycle de vie d'un modèle](../02-User-Guide/02-Model-Lifecycle.md)
- [Entraînement](../02-User-Guide/04-Training.md)
- [Architectures disponibles](./11-Architectures.md)
- [Sérialisation](./16-Serialization.md)

## Étapes suivantes

- [Page précédente : Sérialisation (save/load) — résumé](02-Serialization.md)
- [Index de la documentation](../00-INDEX.md)
- [Page suivante : API : `Mimir.Architectures`](11-Architectures.md)
