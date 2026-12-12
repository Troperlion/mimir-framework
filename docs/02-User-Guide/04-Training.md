# Entraînement

Lancer un entraînement fiable avec checkpoints et mémoire maîtrisée.

**Public concerné :** Intermédiaire (mais guidé pas à pas).

> **Prérequis**
>
> Comprendre la différence entre entraînement from scratch et reprise.

## Sur cette page

- [Diagramme d'explication](#diagramme-dexplication)
- [Les deux styles d'entraînement](#les-deux-styles-dentraînement)
- [Workflow recommandé étape par étape](#workflow-recommandé-étape-par-étape)
- [VAEText : fenêtres, cache et budget de pas](#vaetext--fenêtres-cache-et-budget-de-pas)
- [Calibration par feedback de validation](#calibration-par-feedback-de-validation)
- [Références](#références)
- [Étapes suivantes](#étapes-suivantes)

## Diagramme d'explication

![Pipeline d'entraînement](../graphs/11_training_pipeline.svg)


Ce guide couvre le workflow complet pour entraîner un modèle Mímir : de la configuration mémoire jusqu'au checkpoint final. Il présente les deux styles disponibles — **haut-niveau** (recommandé pour la plupart des cas) et **boucle manuelle** (pour les entraînements personnalisés).

> **Conseil :** si vous démarrez un nouvel entraînement, commencez par copier le script le plus proche de votre cas dans `scripts/lua/training/` et adaptez les paramètres. C'est la façon la plus fiable de ne pas manquer une étape subtile.

---

## Les deux styles d'entraînement

### Style haut-niveau : `Mimir.Model.train(epochs, lr)`

Le plus simple. Mímir gère lui-même la boucle, le dataset, la validation et les checkpoints. Ce chemin est notamment utilisé par les workflows VAE. Les scripts causal,
T5, Lumen et détecteur possèdent leurs propres entrées de boucle ; consultez
le script de la tâche plutôt que de les remplacer par `Model.train`.

```lua
Mimir.Dataset.load("dataset_2/")
assert(Mimir.Model.train(100, 1e-4))
```

L'implémentation exacte de la boucle dépend de l'architecture. Par exemple, VAEConv calcule reconstruction + KL. La fonction `lua_trainModel` construit un `TrainStepRequest` générique dans `src/scriptings/Lua/luaScripting/LuaScriptingModelAndRegistry.cpp`. Les overrides VAE délèguent leurs calculs spécialisés à `VAETraining`, dans `src/Models/VAETraining.cpp`.

### Style boucle manuelle

Pour les cas où vous devez contrôler précisément chaque étape :

```lua
for epoch = 1, epochs do
    for _, batch in ipairs(dataset) do
        Mimir.Model.zero_grads()
        local output = Mimir.Model.forward(batch.input, true)
        local grad = compute_grad(output, batch.target)  -- votre fonction
        Mimir.Model.backward(grad)
        Mimir.Model.optimizer_step(learning_rate, "adamw")
    end
end
```

> **Note :** la boucle manuelle nécessite que vous calculiez vous-même les gradients de la loss. Pour les architectures complexes (diffusion, VAE), la boucle haut-niveau est beaucoup plus simple car elle intègre les spécificités numériques de chaque modèle.

`optimizer_step` exige le learning rate en premier argument. Le second argument
optionnel vaut `"adamw"` par défaut. Les valeurs acceptées sont `"sgd"`,
`"adam"`, `"adamw"`, `"lion"`, `"adafactor"`, `"radam"`, `"nadam"`,
`"rmsprop"` et `"lamb"`.

Le nom Lua exact est `zero_grads()`. Le nom C++ correspondant est `Model::zeroGradients()`.

---

## Workflow recommandé étape par étape

### 1 — Configurer la mémoire

Cette étape est fortement recommandée avant toute autre. Elle évite les crashs OOM silencieux et active la compression mémoire pour les grands datasets.

```lua
-- Limiter l'utilisation RAM à 10 Go (adapté à votre machine)
pcall(Mimir.MemoryGuard.setLimit, 10)

-- Configurer l'allocateur dynamique
pcall(Mimir.Allocator.configure, {
    max_ram_gb         = 10.0,
    enable_compression = true,
})

-- Activer les optimisations matérielles CPU
pcall(Mimir.Model.set_hardware, true)
```

> **Note :** les appels sont enveloppés dans `pcall()` car ces fonctionnalités sont optionnelles (elles peuvent ne pas être compilées dans certains builds). `pcall` garantit que le script continue même si elles ne sont pas disponibles.

---

### 2 — Charger le tokenizer (si nécessaire)

Certaines architectures texte, comme Transformer, nécessitent un tokenizer. Si vous partez de zéro, créez-en un simple :

```lua
-- Tokenizer minimal pour les tests
Mimir.Tokenizer.create(8192)  -- vocab_size
```

Pour un entraînement sérieux, chargez le tokenizer de base préentraîné :

```lua
-- Recommandé pour les modèles texte
local tok = dofile(ROOTWORK .. "/scripts/lua/modules/base_tokenizer.lua")
assert(tok.load_base({path = "checkpoint/base_tokenizer/tokenizer.json", require = true}))
```

> **Avertissement :** si vous chargez un checkpoint existant à l'étape 5, le tokenizer sera restauré automatiquement depuis le checkpoint (si `save_tokenizer = true` était activé lors de la sauvegarde). Dans ce cas, ne chargez pas un tokenizer séparé pour éviter les conflits de vocab.

---

### 3 — Charger le dataset

```lua
Mimir.Dataset.load("dataset_2/")
```

Le loader indexe récursivement le dossier et associe les modalités par chemin
relatif sans extension. Le cache d'indexation du dataset est optionnel ;
`Dataset.load(dir)` seul ne l'active pas. Il est distinct du cache de tokens
utilisé par le parcours VAEText `all`, décrit ci-dessous.

Pour les modèles texte-seul (legacy) :

```lua
Mimir.Dataset.prepare_sequences(cfg.seq_len)
```

Voir [docs/02-User-Guide/03-Data.md](03-Data.md) pour les détails et limitations.

---

### 4 — Créer, construire et allouer le modèle

```lua
local cfg = {
    image_w      = 64,
    image_h      = 64,
    image_c      = 3,
    latent_h     = 8,
    latent_w     = 8,
    latent_c     = 4,
    base_channels = 16,
}

assert(Mimir.Model.create("vae_conv", cfg))
-- Model.build() n'est plus nécessaire (v3.0+: network construit automatiquement)

assert(Mimir.Model.allocate_params())
```

---

### 5 — Initialiser ou reprendre

**Nouveau modèle :**

```lua
assert(Mimir.Model.init_weights("he", 0))
```

**Reprise d'un entraînement :**

```lua
local ok, err = Mimir.Serialization.load("checkpoint/vae_conv_run1/final", "raw_folder", {
    load_optimizer = true,
    load_tokenizer = true,
    strict_mode = true,
})
assert(ok, err)
print("Checkpoint chargé")
```

---

### 6 — Lancer l'entraînement

```lua
assert(Mimir.Model.train(100, 1e-4))
```

---

### 7 — Sauvegarder

```lua
local ok, err = Mimir.Serialization.save("checkpoint/vae_conv_run1/final", "raw_folder", {
    save_optimizer = true,
    save_tokenizer = true,
})
assert(ok, err)
```

---

## VAEText : fenêtres, cache et budget de pas

Le script `scripts/lua/training/train_vae_texte.lua` active `--text-window-mode all`
pour les nouveaux runs. Il entraîne toutes les fenêtres successives de chaque
fichier, avec padding à la dernière fenêtre. Il ne mélange ni les fichiers ni
les splits. Le nombre de fichiers ne représente donc plus le nombre de mises
à jour d'une époque.

```bash
./run_mimir.sh --lua scripts/lua/training/train_vae_texte.lua -- \
  --dataset-index /chemin/dataset.index.json --dataset-profile pretraining \
  --base-tokenizer checkpoint/base_tokenizer/tokenizer.json \
  --out-dir checkpoint/vae_text_windows --text-window-mode all \
  --seq-len 128 --d-model 128 --layers 2 --heads 4 \
  --mlp-hidden 256 --latent-tokens 8 --proj-dim 64 \
  --epochs 10 --steps-per-epoch 2000 --autosave-every-steps 1000
```

`--steps-per-epoch 2000` définit ici une époque de 2 000 fenêtres entraînées.
Le curseur continue à la fenêtre suivante à l'époque suivante, sans repartir
au début du shard. Avec `--steps-per-epoch 0` (défaut), une époque parcourt le
corpus complet ; son nombre de pas est découvert progressivement. Dans ce cas,
le script utilise par défaut `--decay-strategy none`, sans warmup automatique ;
un warmup explicite reste possible.

Le cache de tokens est construit progressivement dans `<out-dir>/token-cache`.
Le premier accès vérifie le SHA-256 d'un fichier indexé puis tokenise les blocs
nécessaires. Les lectures suivantes réutilisent les IDs sans charger le texte
entier en mémoire. `--text-token-cache-dir` change sa destination. Ce cache est
un artefact de préparation : il ne remplace pas les poids, les moments de
l'optimiseur ou le curseur sauvegardés dans le checkpoint.

`--autosave-every-steps N` écrit des checkpoints `step_N` ; zéro le désactive
par défaut. Sur un grand corpus, une cadence en pas permet de reprendre avant
la fin d'une passe complète. Les anciens checkpoints sans mode de fenêtres
conservent le mode historique `sample` ; un nouveau run est nécessaire pour
passer à `all`.

Lors d’une reprise, `--out-dir` désigne le run source ; `--output-model` peut
choisir un autre dossier pour les nouveaux checkpoints et journaux. Le chargement
restaure le curseur, l’optimiseur et les contrôles d’identité du dataset tout en
conservant cette nouvelle destination. Le checkpoint source reste inchangé.

Conserver `--hw true` pour les optimisations CPU. Dans ce script, `--cpu-only`
désactive aussi les chemins SIMD ; pour un run CPU accéléré, désactiver les
backends GPU via les variables `MIMIR_DISABLE_*` appropriées au build.

Le [guide VAEText](11-VAEText.md) détaille les profils, l'intégrité du cache,
les objectifs de contenu et les options de validation. Le
[guide des checkpoints](08-Checkpoints.md#reprise-vaetext-au-milieu-dun-shard)
décrit la reprise du prochain token.

## Calibration par feedback de validation

La boucle Lua haut niveau peut ajuster le learning rate effectif à partir de
la validation. Ces paramètres appartiennent à son `modelConfig` ; ils ne sont
pas une politique universelle de tous les scripts. Ce contrôle ne remplace pas
une évaluation indépendante.

### Le principe

Un multiplicateur `val_lr_scale` (initialement `1.0`) est appliqué en permanence au learning rate :

```
lr_effectif = lr_base × val_lr_scale
```

Après chaque validation, Mímir compare la métrique courante (lower is better) au meilleur résultat historique :

- **Amélioration suffisante** (`métrique < meilleur × (1 - val_improve_thresh)`) → **récompense** : `val_lr_scale × val_reward_factor`
- **Dégradation supérieure au seuil** par rapport au meilleur résultat →
  **pénalité** : `val_lr_scale × val_penalty_factor`
- **Plateau** dans la tolérance → facteur inchangé. Le premier point initialise
  la référence ; une métrique négative ou non finie est ignorée.

Le multiplicateur est ensuite clampé dans `[val_lr_scale_min, val_lr_scale_max]` pour éviter les valeurs extrêmes.

**Illustration :**

```
Epoch  1 : val_loss = 0.45  → premier point         → val_lr_scale = 1.000
Epoch  2 : val_loss = 0.42  → amélioration de 6.7 %  → val_lr_scale = 1.050
Epoch  3 : val_loss = 0.43  → dégradation de 2.4 %   → val_lr_scale = 0.735
Epoch  4 : val_loss = 0.41  → amélioration de 2.4 %  → val_lr_scale = 0.772
```

### Paramètres

| Paramètre | Défaut | Description |
| --- | --- | --- |
| `val_feedback_enabled` | `true` | Active le contrôle dans la boucle haut niveau ; `false` le désactive |
| `val_reward_factor` | `1.05` | Facteur de récompense (+5 % LR) |
| `val_penalty_factor` | `0.70` | Facteur de pénalité (−30 % LR) |
| `val_lr_scale_min` | `0.10` | Plancher du multiplicateur (LR ne descend jamais en dessous de 10 %) |
| `val_lr_scale_max` | `1.50` | Plafond du multiplicateur |
| `val_improve_thresh` | `0.001` | L'amélioration doit dépasser 0.1 % pour déclencher la récompense |
| `val_feedback_min_steps` | `0` | Nombre de steps avant activation (0 = immédiat) |

Pour VAEConv, le contrôleur dédié `src/training/VaeValidationFeedback.hpp`
compare la reconstruction et reçoit aussi la KL. Avec `val_kl_feedback_enabled`
et un bêta positif, il peut faire évoluer `kl_beta` selon la zone de KL visée
et les décisions de validation. Un réglage LIVE actif empêche cet ajustement
KL automatique. Le CSV ne constitue pas une garantie que chaque paramètre
interne de ce contrôleur y est sérialisé.

### Exemple de configuration

```lua
local cfg = {
    -- Validation
    validate_every_epochs = 5,

    -- Feedback de calibration
    val_feedback_enabled   = true,
    val_reward_factor      = 1.08,   -- +8 % LR si la validation s'améliore
    val_penalty_factor     = 0.75,   -- -25 % LR si elle se dégrade
    val_lr_scale_min       = 0.05,   -- ne jamais descendre en dessous de 5 % du LR de base
    val_lr_scale_max       = 2.00,
    val_improve_thresh     = 0.005,  -- récompense uniquement si amélioration > 0.5 %
    val_feedback_min_steps = 100,    -- laisser le modèle chauffer 100 steps avant d'activer
}
```

> **Conseil :** commencez avec les valeurs par défaut (`val_reward_factor = 1.05`, `val_penalty_factor = 0.70`). Elles sont conservatives. Si le training oscille, augmentez `val_feedback_min_steps` ou réduisez `val_reward_factor`.

> **Avertissement :** un `val_penalty_factor` trop faible (ex: `0.3`) peut faire chuter le LR effectif très rapidement sur quelques epochs de validation consécutives mauvaises, ce qui peut bloquer l'entraînement. Préférez des valeurs entre `0.60` et `0.85`.

---

## Références

- API complète : [docs/03-API-Reference/10-Model.md](../03-API-Reference/10-Model.md)
- Format des datasets : [docs/02-User-Guide/03-Data.md](03-Data.md)
- Checkpoints : [docs/02-User-Guide/08-Checkpoints.md](08-Checkpoints.md)
- Scripts d'exemple : `scripts/lua/training/`, `scripts/lua/examples/`
- VAEText, fenêtres et cache de tokens : [guide VAEText](11-VAEText.md)
- VAEConv, latent et prior appris : [docs/02-User-Guide/14-VAEConv.md](14-VAEConv.md)

## Étapes suivantes

- [Page précédente : Données / datasets](03-Data.md)
- [Index de la documentation](../00-INDEX.md)
- [Page suivante : Inférence](05-Inference.md)

## Sélection commune des datasets

Tous les scripts de `scripts/lua/training/` acceptent un index natif et un profil :

```bash
OMP_NUM_THREADS=10 ./run_mimir.sh --lua scripts/lua/training/train_vae_conv.lua -- \
  --dataset-index /chemin/dataset/dataset.index.json \
  --dataset-profile annotations
```

`--dataset-index` accepte le fichier ou son dossier. Sans `--dataset-profile`, le profil `default_profile` est choisi. `--dataset-split train` est facultatif ; les partitions `validation` et `test` ne sont jamais sélectionnables comme source d’entraînement par ces options. Les mécanismes de validation propres aux modèles restent inchangés.

Les anciens arguments restent acceptés. Un ancien dossier contenant un index utilise celui-ci ; un dossier sans index conserve son chargement historique. Les index incompatibles, profils inconnus et options sans valeur sont signalés. Les chemins d’index et les anciens arguments de source sont des alternatives ; VAEText conserve sa priorité historique entre alias.

| Script | Ancienne sélection conservée | Formats d’index |
|---|---|---|
| `train_vae_conv.lua` | `--dataset-root` | `annotated_images_v1` |
| `pretrain_vgg16_feat.lua` | `--dataset-root` | `annotated_images_v1` |
| `train_vgg16_tags_multilabel.lua` (VGG16/VGG19) | `--dataset-root` | `annotated_images_v1` |
| `train_face_recognition_mimir.lua` | `--dataset-root` | `annotated_images_v1`, avec identités exploitables |
| `train_medical_detector.lua` | `--dataset-root` | `annotated_images_v1`, avec annotations de détection |
| `train_lumen_diffusion.lua` | `--dataset` ; `--dataset-root` est aussi accepté | `annotated_images_v1`, images avec ou sans textes/annotations de conditionnement |
| `train_gan_style.lua` | `--source-root` et `--style-root` | Deux sélections indépendantes `annotated_images_v1` |
| `train_vae_texte.lua` | `--corpus`, `--context-dir`, `--dataset-root` | `plain_utf8`, `causal_dialogue_v1` |
| `train_causal_lm.lua` | `--corpus`, `--text-path` ; `--dataset-root` et `--context-dir` sont aussi acceptés | `plain_utf8`, `causal_dialogue_v1` |
| `train_t5.lua` | `--corpus`, `--text-path` ; `--dataset-root` et `--context-dir` sont aussi acceptés | `plain_utf8` |
| `prepare_tokenizer_dataset.lua` | `--dataset-root`, avec ses alias historiques | `plain_utf8`, `annotated_images_v1` |

Pour le GAN, `--dataset-index` et `--dataset-profile` désignent le domaine source. Les options explicites sont `--source-index`, `--source-profile`, `--style-index` et `--style-profile`. `--style-split train` sélectionne sa partition de style. L’inférence historique `--input` / `--input-root` reste disponible.

L'entraînement natif `Gan_Style` moyenne les gradients réels et synthétiques avant
une seule mise à jour du discriminateur. Les nouveaux runs utilisent
`--real-label 0.9` (cibles réelles adoucies), `--grad-clip-norm 5` (borne L2
indépendante sur les mises à jour G/D) et `--flip-probability 0.5` (retournements
horizontaux indépendants des domaines). Mettre ces deux dernières options à zéro
les désactive ; `--real-label 1` rétablit les cibles réelles dures.
Les domaines sont remélangés à chaque passage quand leurs tailles diffèrent.
Le fichier `gan_state.txt` v2 conserve ces réglages. Les états v1 restent lisibles
avec leurs réglages historiques ; les options explicites ci-dessus peuvent les
remplacer à la reprise. La reprise reste reproductible à une frontière d'époque.


Pour les scripts utilisant une configuration JSON, la sélection peut être placée dans `dataset.index`, `dataset.profile` et `dataset.split`. Les anciens champs `dataset.root` et `dataset.text_path` restent disponibles. Les options CLI surchargent la configuration ; les overrides structurés `--dataset.index=...` / `--dataset.profile=...` conservent leur priorité.

Le lanceur `pretrain_vgg16_feat.sh` accepte les options CLI communes et les variables `DATASET_INDEX`, `DATASET_PROFILE`, `DATASET_SPLIT`. En leur absence, il conserve `DATASET_ROOT`. Une source CLI remplace celle de l’environnement.

Le préparateur de tokenizer évite l’ancien cache de scan de dossier quand un index est sélectionné. Un profil `plain_utf8` utilise par défaut une seule modalité ; les anciens datasets image+texte conservent leur défaut de deux modalités. La préparation spécialisée du causal continue d’utiliser son propre parcours des profils et son cache natif : sa politique de vocabulaire et ses règles de changement de profil ne sont pas modifiées. La reprise stricte VAEText et les checkpoints historiques restent pris en charge.

T5 conserve son objectif et son chemin historique pour un fichier texte unique. Avec un index, il compose uniquement les textes du `train` sélectionné, après validation native des références. Les profils de médias génériques `annotated_media_v1` ne deviennent pas automatiquement des données d’entraînement : choisir un profil compatible avec le modèle.

### Lumen : partitions et descriptions

Lumen utilise par défaut tous les items du split train (`--item-type all`).
Les images non annotées sont entraînées avec un conditionnement texte vide.
Le choix est également configurable via `training.item_type` :

| Option | Items d'entraînement |
| --- | --- |
| `--item-type all` | Tous les items, annotés ou non (défaut). |
| `--item-type annoted` | Uniquement les items annotés. |
| `--item-type no-annoted` | Uniquement les items sans annotation. |
| `--item-type described` | Uniquement les items avec une description primaire ou alternative non vide. |

Pour entraîner Lumen seulement sur les images décrites, ajouter
`--item-type described` à la commande. Le filtre utilise la caption primaire
(`captions.primary`, exposée par le chargeur dans `item.text`, ou le texte
d'un sidecar historique) et les `captions.alternatives`. Les descriptions vides
ou composées d'espaces sont exclues ; un masque, une boîte, une identité ou des
tags seuls ne suffisent pas. Avec ce mode, la validation exige aussi une
description non vide. Les alternatives distinctes sont sélectionnées de façon
reproductible selon la graine du pas. `--text-only-probability 1` règle
séparément la fréquence du conditionnement texte seul et peut être combiné
avec ce filtre ; son défaut est `0.5`.

Le filtre utilise les annotations sources avant les options de supervision,
et s'applique aussi au tokenizer et à la calibration VAE. Les splits
validation/test restent réservés ; `max_items` et le holdout explicites restent
applicables. Dans les autres modes, la validation reste limitée aux items
annotés, même avec `--item-type no-annoted`. Le holdout préserve au moins un item d'entraînement
éligible. Un filtre sans résultat produit une erreur. La sélection est
sauvegardée dans le checkpoint et restaurée à la reprise ; une surcharge CLI
contradictoire est refusée.

Le filtre et la supervision sont deux choix distincts : `--no-annotations`
conserve la sélection des sources, mais retire leurs annotations du contexte.
Un item décrit uniquement par ses alternatives reste alors sélectionné avec
une caption primaire vide.

La taille des images de Lumen suit celle du **décodeur VAE utilisé**, canaux
compris. Le script lit les dimensions image et latentes du checkpoint VAE avant
de charger/redimensionner le dataset. Les valeurs `--image-w`, `--image-h` et
`--image-c` ne redimensionnent pas ce décodeur : ses dimensions sont prioritaires.
La génération native et les fichiers exportés utilisent cette même géométrie,
y compris pour un VAE produisant des images rectangulaires.

### Lumen : annotations et validation

La configuration `training.annotations` contrôle séparément les annotations
utilisées par Lumen, avec tous les champs activés par défaut :

```json
"training": {
  "annotations": {
    "enabled": true,
    "relations": true,
    "masks": true,
    "skeletons": true,
    "tracks": true
  }
}
```

`masks` contrôle les masques raster et les polygones ; les boîtes englobantes
restent disponibles. `skeletons` contrôle les points et liens des squelettes.
`tracks` contrôle les identifiants `track` utilisés dans le conditionnement texte
des entités. `relations` contrôle les relations du contexte et de l'objectif.
`enabled: false` désactive l'ensemble des annotations et masques, en conservant
les images et leur caption primaire. Aucun champ manquant n'est inventé et les
fichiers du dataset restent intacts.

Les mêmes choix s'appliquent à l'hydratation du tokenizer, à l'entraînement,
à la validation et aux annotations affichées dans Viz. Surcharges CLI :
`--annotations`, `--annotation-relations`, `--annotation-masks`,
`--annotation-skeletons`, `--annotation-tracks`, avec un booléen, ou leur variante
`--no-...`. Par exemple : `--no-annotation-masks --no-annotation-tracks`.

`prepare_lumen.lua` et l'entraînement sauvegardent ces choix dans
`model_config.annotation_training`. À la reprise, la politique du checkpoint est
restaurée ; une surcharge CLI contradictoire est refusée pour conserver le même
objectif. Les checkpoints historiques correspondent à tous les champs activés.
Les audits enregistrent les annotations disponibles et la supervision effective
séparément ; l'inclusion des items non annotés dépend de `item_type`.

La validation Lumen sélectionne des items annotés : caption non vide,
masque raster ou contenu d'annotation (entités, relations, squelette, suivi,
identité, OCR, etc.). Un JSON vide ou limité aux métadonnées d'image ne suffit
pas. Avec `--item-type described`, seule une caption primaire ou alternative
non blanche rend un item éligible. Les choix sont faits sur les données sources, avant les options
`training.annotations`. Un split de validation explicite reste isolé ; sans
split dédié, seuls les items éligibles retenus pour le holdout sont retirés du
train. Les autres images restent entraînables selon le filtre `item_type`. En
l'absence d'items éligibles disponibles, la validation est désactivée pour ce run.
Les indices retenus sont sauvegardés et vérifiés à la reprise.

L'évaluation distingue le diagnostic de débruitage d'une vraie génération.
Les métriques de bruit comparent une prédiction au bruit cible à un timestep
déterminé. La reconstruction évaluée part au contraire d'un bruit gaussien
indépendant et parcourt le sampler complet ; l'image cible sert à la mesure,
sans fournir de features du décodeur à la génération. Si une description est
disponible, Lumen évalue aussi la caption seule, avec la même graine et sans
les champs structurés. Quand son contexte est identique au contexte annoté,
une seule génération suffit aux deux mesures.

Par défaut, le score de validation utilise la MAE de génération. Lorsque des
descriptions existent, il donne le même poids à la MAE moyenne texte seul et
à la MAE moyenne avec annotations. L'EMA de ce score pilote les récompenses
et pénalités sur les pas suivants : première mesure de référence, récompense
après amélioration suffisante, pénalité après plateau ou régression répétés.
Deux validations au même pas ne cumulent pas les adaptations. Ce feedback
ne modifie pas les poids durant l'évaluation.

| CLI | Défaut du script / effet |
| --- | --- |
| `--validation-items` | `4`, maximum d'items éligibles ; `0` désactive la validation. |
| `--validation-every-steps`, `--validation-every-epochs` | `100` et `1` ; `0` désactive l'intervalle concerné. |
| `--validation-holdout` | `true` sans split dédié ; réserve les items et garde au moins un item train éligible. |
| `--validation-sample-steps`, `--validation-guidance` | `30` et `1` pour la génération de validation. |
| `--validation-sampler`, `--validation-scheduler` | Héritent de la sélection du modèle, avec surcharge par champ. |
| `--validation-feedback`, `--validation-feedback-min-steps` | `true` et `0`. |
| `--validation-ema-alpha`, `--validation-improve-threshold` | `0.25` et `0.001` d'amélioration relative minimale. |
| `--validation-reward-factor`, `--validation-penalty-factor` | `1.05` et `0.70`. |
| `--validation-lr-scale-min`, `--validation-lr-scale-max` | Bornes `0.10` et `1.50` du facteur de LR. |
| `--validation-penalty-patience`, `--validation-max-penalties` | `2` validations sans amélioration ; `0` désactive l'arrêt après un nombre de pénalités. |
| `--validation-save-best` | `true`, publie `validation_best` lors d'une nouvelle référence si le feedback est actif. |
| `--validation-epsilon-weight`, `--validation-reconstruction-weight` | `0` et `1` ; pondèrent la loss native et la MAE de génération. |

Les valeurs de la configuration JSON remplacent ces défauts. Le nom historique
`validation-epsilon-weight` et la métrique `last_validation_epsilon_mse`
désignent la loss native de l'objectif courant : epsilon en mode `epsilon`,
latent propre en mode `sample`, avec les pondérations spatiales actives.
`last_validation_epsilon_mse_unweighted` reste le diagnostic epsilon sans
pondération, y compris en mode `sample`. Un changement de protocole de sampling
en reprise réinitialise la référence du feedback, sans réinitialiser le modèle.

### Lumen : objectif et conditionneur causal

Le graphe Lumen version 7 normalise chaque token du contexte texte projeté avant
les attentions croisées. Chaque vecteur de timestep par bloc est également
normalisé, puis multiplié par un coefficient apprenable par canal avant son
addition aux patches. Les branches self-attention, cross-attention et MLP de
chaque bloc possèdent un coefficient apprenable par canal, partagé entre les
patches. `lumen_diffusion.residual_gate_init` règle leur valeur initiale
(défaut `0.1`, valeur finie dans `]0, 1]`). Cette initialisation s'applique aussi
avec `init_weights("xavier")`, `"he"` ou `"normal"`. Les positions des patches
sont apprenables. Le mode historique `prediction_type=epsilon` conserve la MSE
de prédiction du bruit.

Les configurations `lumen_diffusion.json` et `lumen_causal.json` sélectionnent
désormais `prediction_type=sample` (graphe v8) : la tête apprend directement le
latent propre normalisé du VAE gelé. Le bruit gaussien et le timestep restent
les entrées du diffuseur, avec le prompt. La tête démarre à zéro ; le sampler
reçoit directement son estimation du latent propre à chaque étape. Le décodeur
reçoit ce latent après inversion de la calibration (`latent / vae_scale +
vae_shift`). Ce chemin évite de reconstruire le latent propre en divisant une
erreur de prédiction epsilon par un signal très faible. Les diagnostics epsilon
restent disponibles via la conversion `(latent_bruité - signal * prédiction) /
bruit`, mais la `loss` optimise la MSE du latent propre.

`--prediction-type sample|epsilon` choisit cet objectif pour un **nouveau run**.
Une reprise conserve obligatoirement le type enregistré ; un ancien checkpoint
sans ce champ reste en epsilon. Les poids d'une tête epsilon ne sont pas
interprétés comme des latents propres. Pour utiliser le nouveau mode, démarrer
dans un nouveau dossier avec `--resume 0 --prediction-type sample`. Le VAE et
le conditionneur préentraînés restent réutilisables.

Les scripts d'entraînement et d'inférence migrent les checkpoints de graphe
antérieur à la version 7 vers le graphe corrigé : les poids existants sont conservés,
les nouvelles normalisations démarrent avec gamma=1 et beta=0, et les nouveaux
coefficients démarrent à `residual_gate_init`. La migration change la fonction
du débruiteur ; elle nécessite de poursuivre l'apprentissage et ne garantit pas
une meilleure image immédiatement. Les sauvegardes suivantes utilisent la
version 7 pour epsilon, ou 8 pour sample. Les checkpoints déjà en version 7
ou 8 se rechargent en mode strict. Les
moments existants de l'optimiseur restent associés à leurs paramètres par nom.

`--text-causal-trainable true` adapte aussi le conditionneur causal préentraîné
et les blocs de réflexion activés avec la loss Lumen ; ils sont gelés par
défaut. L'initialisation conserve leurs poids, et la reprise restaure les
poids adaptés depuis le checkpoint Lumen. Le VAE reste gelé. La tête de
vocabulaire du causal n'est pas importée : cet entraînement n'ajoute pas
d'objectif de génération de texte. Voir les
[paramètres et commandes du conditionneur](../03-API-Reference/11-Architectures.md#lumen_diffusion-avec-causallm-préentraîné).

### Lumen : taux d'apprentissage et vérification

Le moteur applique seul le warmup et la décroissance du taux d'apprentissage.
Le script lui transmet le LR de base multiplié par le feedback de validation ;
le CSV, Viz et `stats.learning_rate` rapportent le LR réellement appliqué.
`stats.requested_learning_rate` conserve la valeur fournie avant scheduling.
Le scheduler LR historique implicite (cosine sur 1000 updates) est remplacé à
la reprise, sans réinitialiser les poids, les moments ni le compteur de steps.

Options LR (champs équivalents dans `training`) :

| CLI | Champ JSON | Valeur par défaut / comportement |
|---|---|---|
| `--lr` | `learning_rate` | `1e-4` avant feedback et scheduling |
| `--lr-decay` | `lr_decay_strategy` | `none` ; choix `none`, `cosine`, `linear`, `step`, `exponential` |
| `--warmup-steps` | `warmup_steps` | `100`, montée linéaire appliquée une seule fois ; alias `--lr-warmup-steps` |
| `--lr-total-steps` | `lr_total_steps` | horizon global pour cosine/linear ; calculé selon les updates restantes et la progression reprise si absent ; horizon sauvegardé conservé |
| `--lr-min` | `lr_min` | 10 % du LR de base ; le feedback redimensionne aussi ce plancher |
| `--lr-decay-rate` | `lr_decay_rate` | `0.95`, facteur pour step/exponential |
| `--lr-decay-steps` | `lr_decay_steps` | `100`, intervalle pour step/exponential |

Les diagnostics `epsilon_zero_mse`, `epsilon_rms` et `epsilon_cosine` indiquent
respectivement l'erreur d'une prédiction de bruit nulle, l'amplitude du bruit
prédit et son alignement avec le bruit cible. Ils complètent la MSE epsilon :
une MSE proche de la référence nulle ne prouve pas un débruitage appris. La tuile
de validation C indique une génération depuis du bruit et son nombre de pas ;
le timestep des diagnostics A/B ne décrit pas cette génération complète.

`ModelTest.LumenDenoiserLearning` vérifie un apprentissage natif borné sur deux
images synthétiques avec plusieurs bruits et timesteps, sous Adam et Lion.
Ce test contrôle les gradients, l'usage du conditionnement, des bruits inédits
et la sauvegarde/relecture. `LuaTest.LumenLearningRate` contrôle le vrai chemin
Lua de warmup et de scheduling au-delà de 1000 updates.
`ModelTest.LumenGenerationLearning` et `ModelTest.LumenGenerationLion` exigent
en plus une génération depuis des bruits inédits, pour deux prompts distincts,
avec DDIM, Euler, Heun, DPM++ 2M et DPM++ 2M SDE. Le contrat du décodeur VAE,
la calibration et la sauvegarde/relecture du mode sample sont vérifiés dans
`ModelTest.LumenDiffusionStructure`. Ces tests ne mesurent
pas la qualité de génération sur un dataset réel.

Le test autonome
[`test_lumen_description_selection.py`](../../scripts/python/tests/test_lumen_description_selection.py)
génère ses images, annotations, mini-VAE, CausalLM et tokenizers sous `/tmp`,
avec les backends GPU désactivés. Il vérifie les descriptions primaires et
alternatives, les exclusions, la validation externe, le holdout, la priorité
CLI/configuration, la reprise et l'absence de fuite des splits réservés dans
le vocabulaire Transformer. Les tests
[Annotator](../../scripts/python/tests/test_lumen_annotator.py),
[fine-tuning causal](../../scripts/python/tests/test_lumen_causal_training.py) et
[reprise Lumen](../../scripts/python/tests/test_lumen_checkpoint_resume.py)
complètent ces vérifications sur des fixtures synthétiques.

Validation : `python3 scripts/python/tests/test_training_dataset_selection.py` couvre chaque point d’entrée, les anciens dossiers, les domaines GAN, le lanceur shell et des entraînements natifs miniatures. Les tests de reprise VAEText/causal/GAN et T5→Lumen complètent cette couverture.

### Inférence Lumen et checkpoints déplacés

```bash
./run_mimir.sh --lua scripts/lua/inferences/lumen_text2img_generate.lua -- \
  --checkpoint checkpoint/lumen-causal/final --prompt "une forêt au bord d'une rivière" \
  --sampler dpmpp_2m_sde --scheduler karras --steps 30 --guidance 5 \
  --seed 1337 --out lumen-output.ppm --headless
```

Le script résout un checkpoint publié directement ou depuis un dossier de run
contenant `final`, `step_*` ou `epoch_*`. Les options `--vae-checkpoint`,
`--text-causal-checkpoint`, `--text-vae-checkpoint` et `--text-t5-checkpoint`
remplacent les chemins de ses composants lorsqu'ils ont été déplacés.
Les composants doivent conserver une architecture compatible avec les poids
Lumen ; `--tokenizer` doit correspondre à son vocabulaire entraîné. La géométrie
et le type de prédiction restent ceux du checkpoint.

Sans `--headless`/`--no-viz`, un panneau Viz disponible permet d'éditer prompt,
graine, nombre de pas, guidance et fichier PPM, et de sélectionner sampler et
scheduler depuis le catalogue natif. La génération démarre au clic
**Générer** ; **Fermer** annule le panneau sans produire d'image. Le prompt
accepte le collage UTF-8 multiligne avec Ctrl+V, via `wl-paste` sous Wayland
ou `xclip`/`xsel` sous X11. Sans affichage utilisable, le script conserve la
génération unique en ligne de commande. Les options numériques de sampling,
leurs valeurs par défaut et les limites des algorithmes figurent dans la
[référence sampling](../03-API-Reference/25-Diffusion-Sampling.md).

### Replis CPU de Lumen sans calibration

Avec `MIMIR_RUNTIME_AUTOTUNE=0`, Lumen réutilise la politique CPU bornée du
framework pour les grandes projections et les mixers de tokens. Le budget
OpenMP du lanceur reste la limite ; les petits calculs et les régions déjà
parallèles restent sériels. `lumen_cpu_parallel_matmul=false` dans la configuration
du modèle permet de comparer au chemin sériel. Quand la calibration est active,
les choix mesurés du routeur restent prioritaires. Ce réglage est indépendant de Viz.
