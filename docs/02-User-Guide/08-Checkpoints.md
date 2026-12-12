# Checkpoints et reprise d’entraînement

Sauvegarder, charger et reprendre sans perdre d'état utile.

**Public concerné :** Débutant à intermédiaire.

> **Prérequis**
>
> Avoir un modèle en mémoire (créé ou entraîné).

## Diagrammes d'explication

![Sérialisation des checkpoints](../graphs/09_serialization_checkpoint.svg)

![Inspection et export](../graphs/10_inspection_export.svg)

![Flux d'analyse de checkpoint](../graphs/25_checkpoint_analysis_flow.svg)


## Deux APIs existent

- `Mimir.Serialization.*` : API “moderne” (recommandée)
- `Mimir.Checkpoint.*` : legacy (dépréciée, alias)

## Sauvegarder

```lua
local ok, err = Mimir.Serialization.save("checkpoint/run1", "raw_folder", {
  save_optimizer = true,
  save_tokenizer = true,
  save_encoder = true,
  include_checksums = true,
  include_git_info = true,
})
assert(ok, err)
```

Note dtype : le dtype de stockage (f16/bf16/f32/f64) est contrôlé par `cfg.dtype` (recommandé) ou par `Mimir.Model.dtype("...")`. Lors d’un `load()`, si le checkpoint contient `model_config.dtype`, il est réappliqué au runtime.

Formats disponibles :

- `safetensors`
- `raw_folder`
- `debug_json`

Pour RawFolder et SafeTensors, les écritures passent par un emplacement
temporaire. Les erreurs d’écriture, de flush et de fermeture sont vérifiées
avant la publication ; une sauvegarde qui échoue à cette étape conserve le
checkpoint précédent. Les vérifications FPGA éventuelles ont également lieu
avant son remplacement. Les fichiers de données sont synchronisés avant
publication ; cela ne constitue pas une garantie complète contre une coupure
électrique pendant les renommages de répertoires.

## Charger

Auto-détection :

```lua
local ok, err = Mimir.Serialization.load("checkpoint/run1")
assert(ok, err)
```

Options utiles :

- `strict_mode` : rend les mismatches de shapes/clefs plus stricts.
- `validate_checksums` : vérifie les SHA256 si présents.

En mode strict, RawFolder exige tous les blocs de poids attendus, en tenant
compte des poids partagés, et vérifie la cohérence entre forme, dtype, taille
déclarée et taille du fichier. Une erreur de chargement restaure les poids,
la configuration, les assets et l’optimiseur précédents. Cette restauration
utilise un journal temporaire sur disque : prévoir de l’espace pour les poids,
embeddings et moments courants. Les gros buffers sont parcourus par blocs,
sans ajouter de travail aux steps d’entraînement.

## Reprise (resume)

Bon pattern :

- garder un dossier fixe `out_dir`
- écrire dans des sous-dossiers `_interrupt_*` en cas de Ctrl+C
- reprendre via `scripts/lua/modules/checkpoint_resume.lua`

`checkpoint_resume.lua` sélectionne un candidat RawFolder. Il prend d'abord
le sous-dossier `epoch_*` au numéro le plus élevé, puis le compare aux dossiers
`step_*` ou `step-*` triés numériquement, au sous-dossier `final` et à la racine.
Quand `model/training.json` expose `step` ou `loop.global_step`, la comparaison
retient la progression la plus élevée parmi ces candidats. À progression
égale ou absente, un candidat parcouru plus tard remplace le précédent :
`final`, puis la racine, peuvent donc remplacer une sauvegarde périodique.

Les répertoires `.writing-*` et `.previous-*` sont exclus. Un candidat RawFolder
doit présenter un manifeste et une architecture lisibles, ainsi que ses fichiers
référencés ; les layouts historiques SafeTensors restent reconnus. Les noms
périodiques acceptés sont ancrés (`epoch_0001`, `step_00000001`, avec suffixe
`_stop` éventuel). Le chargement effectif vérifie ensuite les formes et les
empreintes : le résolveur ne remplace pas ce contrôle d’intégrité.

Les scripts d'entraînement qui sauvegardent un résultat final utilisent
généralement `<out-dir>/final`. Passer ce dossier directement à un loader ou au
script d'inférence évite toute ambiguïté ; le résolveur est destiné à la reprise
depuis le dossier de run.

## État de reprise VAEConv et validation

Les nouveaux checkpoints VAEConv mémorisent `training_state.vae_loop`, version
1 : partition train/holdout, ordre et curseur de l’échantillon ou de la frame,
RNG séparés de l’entraînement et de la validation, feedback LR/KL et historique
de préparation du backbone. Cet état est enregistré aux sauvegardes périodiques,
à l’arrêt et dans le résultat final. La reprise contrôle les sources et la seed
avant de restaurer cet état. Les checkpoints anciens restent chargeables ; un
état adaptatif ou RNG absent ne peut pas être reconstitué exactement.

Un VAEConv conditionné enregistre son tokenizer dans `final/` et dans l’export
SafeTensors. La reprise utilise ses IDs et ses règles BPE, sans substitution par
un tokenizer de base. Un ancien export conditionné dépourvu de cet asset est
refusé explicitement ; utiliser un checkpoint complet du même entraînement.

Le vocabulaire, le BPE et les statistiques sémantiques VAE sont préparés sur le
train uniquement ; Lumen suit également sa partition train pour l’hydratation.
Modifier seulement le texte du holdout ne doit pas changer le tokenizer préparé.
La validation VAE applique les mêmes poids de masques que l’entraînement, y
compris sans bbox et avec une pondération bbox nulle.

## Reprise VAEText au milieu d'un shard

Le script `scripts/lua/training/train_vae_texte.lua` sauvegarde le parcours `all`
dans `model_config.training_state.text_windows` : passe du corpus, position du
fichier, offset du prochain token et nombre de fenêtres déjà traitées dans
l'époque. Le checkpoint conserve aussi les poids, les moments, le scheduler
et le compteur d'optimiseur. L'ordre des fichiers dépend de la seed et de la
passe ; le masquage et le tirage latent dépendent de la seed et du pas.

```bash
./run_mimir.sh --lua scripts/lua/training/train_vae_texte.lua -- \
  --out-dir checkpoint/vae_text_windows \
  --base-tokenizer checkpoint/base_tokenizer/tokenizer.json \
  --resume true --epochs 1
```

Le résolveur retrouve les sauvegardes `step_N`, `epoch_*` et `final` du run.
Un chemin direct comme `--out-dir checkpoint/vae_text_windows/step_1000`
sélectionne un checkpoint précis. `--epochs` indique le nombre d'époques à
exécuter lors de cet appel, avec la fin de l'époque interrompue en premier ;
ce n'est pas un objectif absolu depuis le début du run.

La source, le profil, le tokenizer, le mode de fenêtres, le budget
`steps_per_epoch` et la seed doivent rester compatibles avec le checkpoint.
Les options non précisées sont reprises lorsqu'elles sont mémorisées par le
script. Les anciens checkpoints sans mode enregistré restent en `sample` :
une fenêtre par fichier et par époque. Changer de mode exige un nouveau run.

Le cache `<out-dir>/token-cache` est séparé du checkpoint. Ses blocs validés
peuvent être plus avancés que l'apprentissage ; seul le curseur du checkpoint
indique le prochain token à entraîner. Si le cache a disparu, il est reconstruit
à partir de la source et du tokenizer compatibles, puis le curseur est rejoint.
Si la source change, le cache est invalidé et les contrôles d'intégrité du
fichier indexé restent actifs.

`--autosave-every-steps 1000` active les sauvegardes intermédiaires ; le défaut
est zéro. Conserver aussi `--autosave-every-epochs 1` pour sauvegarder en fin
d'époque. Avec `--steps-per-epoch N`, le curseur continue après les N mises à
jour : la nouvelle époque ne repart pas au début du shard. Avec zéro, une
époque parcourt le corpus jusqu'à sa fin. Voir le
[guide VAEText](11-VAEText.md#parcours-complet-et-cache-de-tokens).

## Étapes suivantes

- [Page précédente : Tokenizer & ConditioningEncoder](07-Tokenizer-Encoder.md)
- [Index de la documentation](../00-INDEX.md)
- [Page suivante : Mode `--conf`: Config-Driven Scripting](08-Config-Driven-Scripting.md)

### ONNX

L’export et la lecture ONNX sont accessibles via le format `"onnx"`.
L’export couvre les graphes séquentiels Linear, ReLU, Sigmoid et Tanh en
FLOAT32 (opset 13). Le lecteur reconstruit les graphes externes pris en charge,
avec connexions et branches. SafeTensors peut aussi reconstruire une architecture
externe à partir des poids et de sa configuration déclarée. ONNX ne contient
pas ici les états de reprise. Voir [le contrat ONNX et ses exemples](../03-API-Reference/16-Serialization.md#import-automatique-de-modèles-externes).
