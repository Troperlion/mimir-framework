# Modèle causal decoder-only

Mímir fournit deux architectures texte distinctes :

- `transformer`, un Transformer avec embedding interne recevant des IDs de
  tokens dans `__input__`, avec des vecteurs flottants `mag` et `mod` de
  dimension `d_model`, puis une sortie globale de `output_dim` valeurs ;
- `causal_lm`, un modèle de langage decoder-only recevant des identifiants de
  tokens et produisant `seq_len * vocab_size` logits.

Pour entraîner un LLM causal, utilisez `causal_lm`.

## Architecture `causal_lm`

Le builder natif se trouve dans `src/Models/NLP/CausalLMModel.cpp`. Il assemble :

- embeddings de tokens ;
- RMSNorm pré-attention et pré-MLP ;
- en version 3, alternance de mémoire causale `GatedDeltaNet` et d’attention
  complète `GatedQueryAttention` : trois blocs récurrents pour un bloc complet
  par défaut ; le dernier bloc est toujours complet si le groupe est raccourci ;
- `GatedDeltaNet` : projections Q/K/V, convolution causale depthwise interne,
  normalisation L2 Q/K, décroissance et mise à jour delta apprises, RMSNorm
  avec porte SiLU et projection de sortie ;
- attention complète : GQA, RMSNorm Q/K par tête, RoPE partiel et porte sigmoid
  appliquée avant la projection de sortie ;
- les versions 1/2 conservent l’attention causale historique RoPE/GQA ;
- branche locale additionnelle optionnelle RMSNorm → convolution causale 1D
  par canal → SiLU → projection résiduelle ;
- bloc SwiGLU avec deux projections et une couche native `SwiGLU` à deux entrées ;
- connexions résiduelles ;
- RMSNorm final ;
- tête LM partageant les poids de l'embedding.

Configuration principale :

| Clé | Rôle |
| --- | --- |
| `vocab_size` | Capacité demandée ; après préparation, le graphe utilise le vocabulaire effectivement composé |
| `seq_len` | Longueur du contexte d'entraînement |
| `d_model` | Dimension cachée |
| `num_layers` | Nombre de blocs decoder |
| `num_heads` | Nombre de têtes de requête |
| `num_kv_heads` | Nombre de têtes clé/valeur ; doit diviser `num_heads` |
| `mlp_hidden` | Largeur intermédiaire SwiGLU |
| `causal_arch_version` | 3 sur les nouveaux modèles ; 1/2 pour les topologies historiques |
| `full_attention_interval` | Espacement des blocs d’attention complète, 4 par défaut |
| `attention_head_dim` | Dimension des têtes complètes ; 0 dérive `d_model / num_heads` |
| `partial_rotary_factor` | Fraction RoPE par tête ; 0,25 par défaut, paire minimale pour les petits modèles |
| `linear_num_key_heads`, `linear_num_value_heads` | Têtes Q/K et V de GatedDeltaNet ; 0 dérive les nombres GQA |
| `linear_key_head_dim`, `linear_value_head_dim` | Dimensions K/V internes ; 0 dérive `d_model / num_heads` |
| `linear_conv_kernel` | Convolution causale interne GatedDeltaNet, 4 par défaut |
| `local_conv_kernel` | Convolution additionnelle héritée, désactivée par défaut en v3 |
| `local_conv_dilation` | Espacement entre les positions du noyau, 1 par défaut |
| `fused_swiglu` | `true` : couche native ; `false` : SiLU puis Multiply, pour comparaison ou reprise historique |
| `padding_idx` | Identifiant PAD |
| `norm_eps` | Epsilon RMSNorm |
| `rope_theta` | Base des fréquences RoPE |
| `dtype` | Dtype du modèle |

La configuration fournie est `configs/causal_lm.json` et le script
d'entraînement est `scripts/lua/training/train_causal_lm.lua`.

La version 3 est une variante texte réduite inspirée de la famille hybride
[Qwen3.5/3.8](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json).
Elle utilise uniquement les couches et gradients natifs Mímir. Ce n’est pas un
import des poids Qwen, ni une reproduction de ses composants multimodaux/MTP.
Les nouveaux mélangeurs disposent d’un forward et backward natifs sur CPU,
Vulkan, OpenCL, CUDA et ROCm/HIP. Les projections, normalisations, portes,
convolutions, attention causale et récurrence DeltaNet ainsi que leurs adjoints
sont calculés sur le périphérique sélectionné. Les gradients des têtes KV
partagées sont réduits sans atomiques flottantes. La version GPU utilise des
intermédiaires FP32, y compris avec un stockage du modèle en float16.
Le routage vérifie les dimensions et une borne conservatrice de mémoire
(64 millions de flottants pour les entrées, poids et intermédiaires) ; les
géométries dépassant cette borne sont refusées avant lancement et peuvent
être prises en charge par un autre runtime. Ces kernels privilégient la
correction ; aucun gain de débit n’est annoncé. Les chemins d’attention sont
activés par défaut à l’initialisation du modèle ; `MIMIR_VULKAN_ATTENTION=0`,
`MIMIR_OPENCL_ATTENTION=0`, `MIMIR_CUDA_ATTENTION=0` ou
`MIMIR_ROCM_ATTENTION=0` permettent de désactiver le backend concerné.
Le cache incrémental KV/récurrent persistant n’est pas implémenté. Une génération recalcule le préfixe causal, sans réutiliser d’état
d’une autre conversation. Les projections/FFN existants conservent leur routage.

`configs/causal_lm.json` et `configs/causal_lm_francais_mix.json` activent la
version 3 pour les nouvelles créations. Un checkpoint chargé conserve sa version,
ses dimensions et ses poids ; il n’est jamais converti automatiquement en v3.
Changer de famille d’architecture exige un nouvel entraînement. Les branches
latentes et de révision Mímir restent optionnelles et indépendantes de cette base.
La qualité conversationnelle dépend du préentraînement et d’un affinage sur des
dialogues : changer l’architecture ne fournit pas les compétences d’un modèle
conversationnel préentraîné.

## Lancer l'entraînement

Le corpus est un fichier texte local ou un `dataset.index.json`, choisi par `--corpus` ou par
`dataset.text_path` dans la configuration. Aucun téléchargement automatique
n'est effectué. Choisissez aussi les sorties pour isoler chaque run :

```bash
./run_mimir.sh --lua scripts/lua/training/train_causal_lm.lua -- \
  --corpus /chemin/corpus.txt \
  --tokenizer checkpoints/causal_demo/tokenizer.json \
  --checkpoint-dir checkpoints/causal_demo \
  --steps 1000 \
  --lr 3e-4
```

Les options sont analysées par `scripts/lua/modules/args.lua`. Les raccourcis
principaux sont `--vocab-size`, `--seq-len`, `--d-model`, `--layers`,
`--heads`, `--kv-heads`, `--mlp-hidden`, `--dtype`, `--steps`, `--lr`,
`--causal-arch-version`, `--full-attention-interval`, `--attention-head-dim`,
`--partial-rotary-factor`, `--linear-conv-kernel`, `--linear-key-heads`,
`--linear-value-heads`, `--linear-key-head-dim`, `--linear-value-head-dim`,
`--local-conv-kernel`, `--local-conv-dilation`, `--fused-swiglu`,
`--optimizer`, `--amp`, `--amp-dtype`, `--ddp`, `--save-every` et
`--checkpoint-dir`.

### Corpus indexé et mémoire bornée

Avec un index, le modèle lit par défaut le profil choisi en streaming natif :

```bash
./run_mimir.sh --lua scripts/lua/training/train_causal_lm.lua -- \
  --conf configs/causal_lm_francais_mix.json \
  --corpus /chemin/dataset-lm-causal/dataset.index.json \
  --dataset-profile discussion \
  --dataset-block-bytes 262144 \
  --dataset-steps-per-block 64 \
  --checkpoint-dir checkpoints/causal_discussion \
  --tokenizer checkpoints/causal_discussion/tokenizer.json
```

`pretraining` utilise les mêmes blocs pour le grand corpus général. Le modèle
ne précharge pas tous les fichiers et n'écrit pas de cache global de tokens.
Il vérifie le SHA-256 d'un fichier lors de son premier accès, puis surveille
sa taille et sa date de modification. Un bloc contient au plus la taille
choisie, avec une extension bornée pour finir le dialogue ou le mot en cours.
Les limites sont 1 Kio à 16 Mio par bloc, et 1 à 1 000 000 pas par bloc.
Après le dernier fichier, la lecture reprend au début. Les epochs restent
le nombre de pas configuré ; elles ne signifient pas un parcours exhaustif des documents.

Avant chaque lancement sur un index, **tous les documents de tous les profils
et de tous les splits** (`train`, `validation`, `test`) sont lus pour compléter
le tokenizer. Les fichiers partagés sont dédupliqués par chemin physique ; leur
taille et leur SHA-256 sont contrôlés. Le parcours utilise des buffers bornés,
sans charger le dataset entier en mémoire. Les compteurs
`tokenizer_scan_documents`, `tokenizer_scan_bytes` et `tokenizer_scan_scope`
permettent de vérifier ce parcours, même en reprise et en mode non streaming.

À neuf, la lecture complète précède l’étude BPE : les fréquences des tokens
normalisés sont accumulées sur tous les documents uniques de tous les profils
et splits. Après vérification de tous les fichiers, les symboles de base et
les fusions sont appris sur ces fréquences globales, sans échantillonnage.
La mémoire dépend des tokens distincts et des statistiques de paires, et non
d’une copie du corpus entier. Une barre en bas du terminal indique les octets
traités et le nombre de fichiers ; sans terminal interactif, des lignes de
progression sont émises sans codes ANSI. La ligne réservée est libérée à la fin
ou en cas d’erreur.
Avec un tokenizer existant, ce parcours conserve ses identifiants et ses fusions
BPE : aucune nouvelle étude BPE. La capacité peut croître pour couvrir les
nouveaux éléments. Un mot est représenté par ses sous-mots ; tous les mots
ne deviennent pas des tokens entiers. La validation et le test participent au
**vocabulaire uniquement** : les fenêtres, pertes et mises à jour des poids
respectent toujours le profil sélectionné et son split `train`. Les epochs
ne constituent toujours pas un parcours exhaustif d'entraînement.

Les cibles sont indexées par plages compactes. Chaque fenêtre reste dans
son exemple : le padding remplace les tokens d'une conversation voisine.
Les réponses de l'assistant sont supervisées ; le système, l'utilisateur et
l'historique restent du contexte. Les buffers d'entrée sont réutilisés.

Les checkpoints enregistrent le fichier courant, sa position, la taille du
bloc, le nombre de pas par bloc et la version du sampler. Le tirage des fenêtres
en streaming dépend du seed et du pas global, sans rejouer tous les pas précédents.
Une reprise sur le même profil refuse un index modifié ou une autre taille/cadence de blocs.
`--force` exige un checkpoint. Le parcours global décrit ci-dessus ajoute
les unités de tokenisation manquantes à la fin du vocabulaire. Les identifiants
existants et toutes les fusions BPE sont conservés ; aucune étude BPE n'est faite.
Le profil choisi continue de gouverner les mises à jour des poids. Si nécessaire, les
matrices d'embeddings et de sortie liée gagnent des lignes, sans modifier les
lignes existantes. Les moments d'optimiseur existants sont conservés et les
moments des nouvelles lignes commencent à zéro. Le tokenizer source reste
intact ; le tokenizer enrichi est sauvegardé dans les checkpoints de sortie.

L'option autorise aussi un index modifié : le compteur global reste conservé,
tandis que le curseur repart
au début du corpus. La nouvelle identité de l'index est enregistrée dans le
checkpoint suivant. Cette permission doit être fournie à chaque changement ;
elle n'est pas héritée d'un checkpoint. Les contrôles de topologie, de BPE,
de taille/cadence des blocs et de cohérence de reprise restent actifs.
`resident_corpus_bytes` décrit les buffers de données, sans les poids,
activations, tokenizer ou buffers temporaires de vérification des fichiers.

`--dataset-streaming 0` conserve le chemin en mémoire du profil complet, avec
les limites déclarées dans l'index. Les anciens checkpoints indexés sans
état de streaming conservent ce mode en reprise. Le split de validation externe
remplace le holdout interne ; la validation n'est jamais ajoutée aux cibles
d'entraînement et le test reste réservé.

### Changer de profil depuis un checkpoint

Un `--dataset-profile` différent du profil sauvegardé démarre automatiquement
une nouvelle phase à partir des poids du checkpoint :

```bash
./run_mimir.sh --lua scripts/lua/training/train_causal_lm.lua -- \
  --corpus /chemin/dataset-lm-causal/dataset.index.json \
  --resume-from checkpoints/pretraining/final \
  --dataset-profile dialogues \
  --checkpoint-dir checkpoints/dialogues_phase \
  --steps 2000 --epochs 3 --lr 0.0001
```

La topologie et le tokenizer du checkpoint sont conservés et vérifiés. Le
curseur du nouveau profil repart du début. L'optimiseur, sa planification et
les compteurs d'epoch/pas sont réinitialisés pour cette phase ; les paramètres
d'entraînement courants s'appliquent. `--epochs` est donc le nombre d'epochs
de la nouvelle phase. La provenance est enregistrée dans `finetune_from`.

Le dossier de sortie doit être nouveau pour préserver les checkpoints de la
phase précédente. Sans `--checkpoint-dir`, le script propose automatiquement
le dossier source suffixé par le nouveau profil et refuse de l'écraser s'il
existe déjà.

Avec le même profil, `--resume-from` conserve l'optimiseur et le curseur
sauvegardés ; `--epochs` reste le total cible, selon la reprise stricte habituelle.

Les overrides structurés ont la priorité finale :

```bash
./run_mimir.sh --lua scripts/lua/training/train_causal_lm.lua -- \
  --corpus /chemin/vers/corpus.txt \
  --no-amp --no-ddp \
  --override model.num_layers=8 \
  --override model.num_kv_heads=2
```

AMP et DDP restent désactivés par défaut. L'autocast CPU couvre les couches
Linear; DDP exige un build avec MPI (`-DENABLE_MPI=ON`).

## Tokenizer

Au démarrage, le script délègue la préparation à
`CausalLMModel::prepareTrainingCorpus`, avant l'allocation des paramètres :

1. charge le tokenizer indiqué s'il existe ;
2. ajoute les balises de contrôle nécessaires et vérifie la couverture du
   corpus, y compris les contextes enrichis ;
3. pour un index neuf, compte tous les documents avant d’apprendre le BPE ;
   pour un index avec tokenizer, complète les unités absentes sans réétude ;
   hors index, conserve l’étude historique de couverture du corpus ;
4. sauvegarde le vocabulaire et les règles BPE ensemble, puis vérifie les
   tokens spéciaux, le PAD et les identifiants du corpus.

Un tokenizer chargé qui couvre déjà ces textes est réutilisé sans deuxième
étude BPE, même si `--bpe-merges` a changé. Un JSON illisible ou des IDs spéciaux
invalides provoquent une erreur explicite. Hors reprise, un vocabulaire qui
dépasse la capacité demandée peut être recomposé depuis le corpus.

Hors index, la capacité demandée borne la composition initiale. Pour un index,
le parcours global peut agrandir le vocabulaire. Avant l'allocation,
le modèle reconstruit son graphe avec la taille du vocabulaire effectif et
conserve la capacité dans `tokenizer_capacity`. Un mot absent est représenté
par ses sous-mots BPE ; il n'est pas nécessaire d'ajouter chaque mot entier.
Si le corpus contient encore des `<UNK>` après composition, la préparation
échoue. Le nombre maximal de merges à apprendre se règle avec
`tokenizer.bpe_merges` ou `--bpe-merges` (défaut : 1000).

Le corpus doit produire plus de `seq_len` tokens.

Pour les conversations structurées avec `Système:`, `Utilisateur:` et
`Assistante:`, les questions et l'historique restent visibles comme contexte,
mais la perte est calculée uniquement sur la réponse de l'assistante et son
token de fin. Les dialogues à plusieurs tours prennent le dernier tour de
l'assistante comme cible. Les corpus texte sans ces marqueurs gardent le mode
classique où tous les tokens sont des cibles.

Les fichiers de corpus locaux sont des données d'entraînement, pas des modèles
préentraînés. Leur présence ne garantit ni la justesse des réponses, ni une
capacité de raisonnement fiable. Évaluez ces propriétés sur des exemples
indépendants après entraînement.

### Séquences et balises de contrôle

La préparation native encadre les exemples avec `<BOS>` et `<EOS>` et normalise
les marqueurs de dialogue vers `<SYSTEM>`, `<USER>` et `<ASSISTANT>`.
`<CONTEXT>`, `</CONTEXT>`, `<REFLECT>` et `<FINAL>` sont aussi des tokens
spéciaux atomiques.
Ils séparent les contenus appris et pilotent le format ; leur nom ne crée pas
à lui seul un processus de réflexion.

`seq_len`, également exposé par `--train-window`, reste la taille des fenêtres
de calcul d'entraînement. Les documents longs ne deviennent pas un seul
forward sans limite : la boucle échantillonne des fenêtres dans le flux encadré
et applique son masque de cibles. L'inférence adapte sa longueur au prompt
complet et au budget de génération ; son coût mémoire reste limité par les
ressources disponibles, notamment pour l'attention quadratique.

## Boucle Lua bas niveau

```lua
local cfg, cfg_err = Mimir.Architectures.default_config("causal_lm")
assert(cfg, cfg_err)
cfg.vocab_size = 256
cfg.seq_len = 16
cfg.d_model = 32
cfg.num_layers = 1
cfg.num_heads = 4
cfg.num_kv_heads = 2
cfg.mlp_hidden = 64

assert(Mimir.Model.create("causal_lm", cfg))
assert(Mimir.Model.allocate_params())
assert(Mimir.Model.init_weights("xavier", 42))

local ids = {}
for i = 1, cfg.seq_len do ids[i] = (i - 1) % cfg.vocab_size end
local logits, err = Mimir.Model.forward({ __input__ = ids }, true)
assert(logits, err)
assert(#logits == cfg.seq_len * cfg.vocab_size)
```

Ce bloc illustre seulement le forward bas niveau. Le script officiel appelle
`Mimir.Model.causal_lm_prepare_corpus(...)`, puis
`Mimir.Model.causal_lm_train(...)`. Le dataset, le masque des cibles, la
cross-entropy, le backward, l'optimiseur, la validation et la mémoire de
conversation sont implémentés dans la classe C++ `CausalLMModel`.

## Validation et reprise

### Templates de contrôle déclarés par l'index

L'index peut déclarer un catalogue `control_templates`, puis chaque profil
sélectionne son `control_template`. Le modèle résout cette référence et sauvegarde
l'objet complet dans `model_config.control_template` du checkpoint. L'inférence
utilise donc le template du modèle sans relire le dataset.

```json
{
  "control_templates": {
    "plain": {"name": "plain", "tokens": []},
    "dialogue": {
      "name": "dialogue",
      "tokens": ["<SYSTEM>", "<USER>", "<CONTEXT>", "</CONTEXT>", "<REFLECT>", "<ASSISTANT>", "<FINAL>"]
    },
    "reflection": {"name": "reflection", "tokens": ["<REFLECT>", "<FINAL>"]}
  },
  "profiles": {
    "discussion": {
      "format": "causal_dialogue_v1",
      "control_template": "dialogue",
      "splits": {"train": [], "validation": [], "test": []}
    }
  }
}
```

Cet extrait montre les déclarations ; les fichiers des splits restent à fournir.
Un objet inline dans `control_template` est également accepté. `plain` conserve
le texte naturel sans encadrement de contrôle. `dialogue` prépare les rôles de
conversation et supervise la réponse. Si `<REFLECT>` est placé avant
`<ASSISTANT>`, il est ajouté au préfixe avant la génération assistant.
`reflection` attend des exemples de la forme
`contexte<REFLECT>contenu de réflexion<FINAL>réponse finale` ; les deux contenus
de sortie sont supervisés, et la génération commence après `<REFLECT>`.

L'ordre des tokens autorise uniquement des transitions vers l'avant entre les
rôles de sortie `reflect`, `assistant`, `final`. Les balises d'entrée et les
autres tokens spéciaux sont masqués pendant la génération, avec EOS comme arrêt
global. Après `final`, aucun retour à une autre phase n'est autorisé. La réponse
texte renvoie le contenu final ; si une génération de réflexion s'arrête avant
`<FINAL>`, aucun contenu de réflexion n'est présenté comme réponse finale.
La trace conserve tous les tokens tirés et indique `[DEBUG] control_phase`.
`--raw-prompt` contourne cet encadrement et ce contrôle.

Pour des balises différentes, donner un nom, un `mode` parmi `plain`, `dialogue`,
`reflection`, et une correspondance de rôles, par exemple :

```json
{"name":"analyse","mode":"reflection","tokens":["<THINK>","<ANSWER>"],
 "roles":{"reflect":"<THINK>","final":"<ANSWER>"}}
```

Les déclarations inconnues, dupliquées, incompatibles avec le format ou dont
l'ordre obligatoire est invalide sont refusées. Les balises sont enregistrées
comme tokens spéciaux ; lors d'une reprise forcée ou d'une transition explicite
de profil, les balises manquantes sont ajoutées sans modifier les anciens IDs
ni apprendre de fusions BPE. Sans déclaration, le comportement historique est
conservé. Un changement de déclaration change l'identité de l'index et utilise
donc `--force` pour une reprise sur le même profil.

La validation est activée par défaut toutes les 100 étapes, sur au plus huit
items, avec un holdout de 10 %. Les options communes permettent notamment
`--validate-every-steps`, `--validate-items`, `--validate-holdout-frac` et
`--validate-holdout-items`. Les conversations sont séparées par exemple ; avec
un seul texte ou un seul exemple exploitable, la préparation tente une
séparation des tokens cibles. Le champ `validation_source` indique si le
résultat provient d'un holdout indépendant ou des données d'entraînement.
La validation utilise des forwards sans backward ni mise à jour des poids,
et publie cross-entropy, perplexité et précision du prochain token.

```bash
./run_mimir.sh --lua scripts/lua/training/train_causal_lm.lua -- \
  --corpus /chemin/corpus.txt \
  --checkpoint-dir checkpoints/causal_demo --resume true --steps 2000
```

`--steps` désigne le total visé, y compris les étapes déjà effectuées. Le
résolveur cherche les RawFolder `step-*`/`step_*`, `final` et la racine ;
`--resume-from /chemin/checkpoint` sélectionne un checkpoint précis.
La reprise restaure la topologie, le tokenizer, l'état optimiseur, la seed et
la partition de validation. Elle conserve les tokens existants et le BPE ;
le parcours global peut ajouter des unités en fin de vocabulaire. Les options
incompatibles restent refusées. DDP exige aussi le même nombre de
processus. Un nouveau corpus ou une nouvelle topologie demande un autre run.

## Générer du texte

L'inférence autoregressive réexécute le forward sur le contexte à chaque token
(pas encore de KV-cache). Le script reconstruit la topologie sérialisée du
checkpoint RawFolder ou SafeTensors natif (`--format safetensors`). Pour un
RawFolder, il utilise son tokenizer sauvegardé par défaut :

```bash
./run_mimir.sh --lua scripts/lua/inferences/causal_lm_generate.lua -- \
  --conf configs/causal_lm.json \
  --checkpoint checkpoints/causal_demo/final \
  --prompt "Explique les réseaux de neurones" \
  --max-new-tokens 100 --temperature 0.8 --top-k 40 --top-p 0.95
```

Pour une conversation au clavier, lancez le mode interactif :

```bash
./run_mimir.sh --lua scripts/lua/inferences/causal_lm_generate.lua -- \
  --conf configs/causal_lm.json \
  --checkpoint checkpoints/causal_demo/final \
  --memory-file checkpoints/causal_demo/conversation_memory.json \
  --interactive --max-new-tokens 96
```

Le chat conserve les tours en JSON et les réinjecte dans le contexte complet,
sans les tronquer à la fenêtre d'entraînement. Par défaut le chemin dépend de
`training.checkpoint_dir` dans la configuration de lancement, avec un repli
historique vers `checkpoints/lina_chat` ; fournissez `--memory-file` pour le
lier explicitement au run. `/memory` affiche le nombre de tours,
`/reset` efface la mémoire et `--no-memory` désactive le stockage. Pour choisir
un autre emplacement, passez `--memory-file /chemin/vers/memoire.json`. Le
fichier contient le texte des conversations en clair : évitez d'y saisir des
informations sensibles.

Le rôle et les consignes viennent du corpus et de `--system-prompt` (ou
`chat.system_prompt` dans la configuration), sans personnage imposé par la
classe. En conversation, le modèle reçoit ces consignes et l'historique, puis
s'arrête sur EOS, l'ID d'arrêt choisi ou le budget de tokens. Pour transmettre
un prompt multiligne complet, utilisez `--prompt-file /chemin/prompt.txt`.

`--no-system-prompt` (ou `--system-prompt ""`) désactive la section système,
y compris les consignes par défaut du checkpoint. `--raw-prompt` transmet
directement le texte tokenisé, avec le BOS requis, sans rôles, consignes,
historique ni enrichissement du contexte. Ce mode fonctionne aussi avec
`--prompt-file` et `--interactive` ; chaque message interactif est alors indépendant.
La trace des tokens reste affichée dans ces modes.

La trace `[DEBUG]` affiche la longueur du prompt effectif (BOS inclus), la
position des logits dans la séquence (base zéro) et le token sélectionné à chaque
pas. Au premier pas, elle affiche aussi les logits min/max et les dix meilleurs
IDs par logit, avec leurs probabilités effectives après température, top-k et
top-p. Les IDs exclus du tirage ont une probabilité nulle ; en greedy, le meilleur
ID a une probabilité de 1. Sans token demandé, seuls le prompt et sa longueur
sont disponibles.

`--temperature 0` active le décodage greedy. `--stop-id` ajoute un identifiant
d'arrêt ; EOS arrête également la génération. Le modèle fournit une architecture causale
decoder-only courante ; cela ne reproduit ni les poids, ni les données, ni les
capacités propriétaires de Claude Opus. La qualité dépend du corpus, du
tokenizer, de la taille du modèle et de l'entraînement réalisé.

## Mélange local causal et SwiGLU natif

Chaque nouveau bloc applique après l’attention une convolution depthwise sur les
tokens, avec une disposition `[T,C]`. Pour un canal `c`, son résultat est
`y[t,c] = somme_i w[c,i] * x[t - i*dilation,c]` ; les positions négatives valent
zéro. Le token courant est inclus et aucun token futur n’est lu. Une projection
réinjecte ce signal par une connexion résiduelle avant le bottleneck latent.
Le nombre de paramètres du filtre est `d_model * local_conv_kernel`, indépendant
de la longueur du prompt. La branche ajoute aussi une RMSNorm et une projection
de `d_model` vers `d_model`.

Ce choix vise l’apprentissage de motifs locaux entre tokens. Il s’inspire de
l’usage de convolutions depthwise dans [Primer](https://arxiv.org/abs/2109.08668),
avec ici une branche résiduelle distincte de l’attention. Ce n’est pas une
reproduction de cette architecture ; son effet sur la qualité se mesure avec la
validation et le corpus du modèle.

La couche native `SwiGLU` reçoit les deux projections `gate` et `up` et calcule
directement `SiLU(gate) * up`. Elle remplace les deux opérations précédentes sans
ajouter de paramètres, et fournit un gradient pour chacune des entrées. Le
contrat est celui des [variantes GLU](https://arxiv.org/abs/2002.05202). Le chemin
composite reste disponible avec `--no-fused-swiglu`.

Les nouvelles opérations ont des kernels CPU et Vulkan pour le forward et le
backward. La séquence est déduite du buffer à chaque appel ; `seq_len` reste une
fenêtre d’entraînement, sans plafond supplémentaire pour l’inférence. Les tips
Viz montrent `/local_conv`, `/local_residual` et `/swiglu` ; les métriques du modèle
publient aussi le noyau, la dilatation et le choix de SwiGLU.

Pour un nouveau run, ajouter par exemple à la commande d’entraînement :

```bash
--local-conv-kernel 3 --local-conv-dilation 1 --fused-swiglu \
--resume false --checkpoint-dir checkpoints/causal_local_v2
```

Les checkpoints historiques sans ces champs sont reconstruits avec
`local_conv_kernel=0` et `fused_swiglu=false`. Une reprise conserve ces choix et
refuse une CLI ou un override incompatible. Le script d’inférence reconstruit
la topologie depuis le checkpoint, même si la configuration de lancement décrit
un autre modèle. Il utilise par défaut le tokenizer du checkpoint RawFolder.

## Bottleneck latent causal

Le modèle `causal_lm` inclut par défaut un bottleneck latent contextuel dans
chaque bloc. Après l’attention causale, chaque position est comprimée dans un
code appris (`d_model → latent_dim → d_model`), puis cette mise à jour est
réinjectée avant le bloc SwiGLU. Le code reçoit donc le contexte causal déjà
assimilé par l’attention, sans accès aux tokens futurs, et son apprentissage
est guidé par la perte de prédiction du prochain token.

Sans `latent_dim` explicite, sa dimension vaut `min(128, d_model / 2)` (au
moins 1). `--latent-dim 0` désactive la branche; une valeur positive choisit
sa largeur. Ce chemin ajoute une représentation utile à la composition du
contexte, mais ne garantit pas à lui seul une meilleure compréhension ou un
raisonnement fiable : ces qualités dépendent aussi des données et de
l’évaluation.

Une configuration de départ utilisant le corpus français et un latent de 128
dimensions est disponible dans `configs/causal_lm_francais_mix.json`. Elle
réduit aussi `mlp_hidden` à 512 pour compenser une partie des paramètres du
chemin latent.

Quand la Viz est active, le modèle publie des repères sur les embeddings, les
sorties d’attention causale, les codes latents, leur réinjection résiduelle,
les sorties des blocs et les logits. Une vignette texte affiche le contexte
fourni, les propositions top-1 par position, leur accord avec le token suivant
visible et la marge entre les deux logits les plus élevés. La couleur montre
cette marge; elle ne représente pas une probabilité. La configuration française
limite la capture aux couches repérées et réserve 48 vues afin de garder les
étapes latentes visibles dans l’interface.

```bash
./run_mimir.sh --conf configs/causal_lm_francais_mix.json
```

## AMP et entraînement distribué

Les scripts `train_causal_lm.lua` et `train_t5.lua` acceptent `--amp` et
`--amp-dtype bfloat16` ou `float16`. Ce chemin exige un build avec
`-DENABLE_AMP=ON`. L'autocast actuellement disponible arrondit
les entrées et poids des couches Linear en précision réduite, avec accumulation
et gradients en `float32`. Ces couches sont exécutées par le runtime CPU; les
autres opérations restent en `float32`. Cela active le chemin mixte, sans
promettre d'accélération GPU ni de réduction mémoire sur les tenseurs du graphe.

DDP utilise les collectives MPI. Configurez et compilez Mímir avec MPI, puis
lancez plusieurs processus avec le même fichier de configuration :

```bash
cmake -S . -B build -DENABLE_MPI=ON
cmake --build build -j
mpirun -n 4 ./run_mimir.sh --conf configs/causal_lm_francais_mix.json \
  --override training.ddp=true
```

Le lanceur peut aussi préparer MPI et répartir les threads OpenMP par rang :

```bash
./run_mimir.sh --mpi-ranks 2 --lua scripts/lua/training/train_causal_lm.lua -- \
  --conf configs/causal_lm_francais_mix.json --ddp
```

`--mpi-ranks` (alias `--mpi` et `--ddp-ranks`) lance les processus ; `--ddp`
active séparément les collectives du modèle. Le lanceur refuse un MPI imbriqué.

Le runtime diffuse les poids du processus 0 au premier forward et moyenne les
gradients avant chaque mise à jour. Les scripts ci-dessus échantillonnent des
fenêtres différentes par rang et réservent l'écriture du tokenizer et des
checkpoints au processus 0. Sans build MPI, `--ddp` échoue avec un message
indiquant l'option CMake requise.

## Limites actuelles

- La boucle native entraîne par fenêtres échantillonnées, sans batching.
- Pas encore de KV-cache : chaque token généré recalcule tout le contexte.
- `Mimir.Model.infer()` reste un chemin historique ; utiliser
  `causal_lm_generate.lua` pour générer avec `causal_lm`.

## Étapes suivantes

- [Tokenizer et encodeur](07-Tokenizer-Encoder.md)
- [Entraînement](04-Training.md)
- [API `Mimir.Model`](../03-API-Reference/10-Model.md)

### Texte causal dans la Viz et réflexion bornée

La carte texte montre l'entrée effective et le **rendu Top-1 du passage** : les
argmax réellement calculés aux positions supervisées. Les cibles sont affichées
séparément. Ce rendu avec contexte fourni ne mesure pas une génération autonome.
Le zoom regroupe ces informations en sections nommées (entrée, Top-1, cibles,
accord et marge). Les résumés génériques d'images et de reconstruction restent
sur les tips ordinaires ; les métriques globales restent dans leur panneau.

Dans **Generated / Validation**, les validations affichent leur prompt de
conditionnement, une vraie génération autorégressive gloutonne et la référence.
Les paramètres du modèle `validation_preview_items` (2 par défaut, plafond 8),
`validation_preview_tokens` (48, plafond 256) et `validation_generate_preview`
permettent d'en régler le coût. Le contexte du preview est borné à la fenêtre
entraînée ; une troncature est signalée. Les métriques de validation continuent
de porter sur toutes les cibles sélectionnées, indépendamment de ces previews.

Un template peut déclarer les balises demandées avec leur orthographe exacte :

```json
"thinking": {
  "version": 1,
  "name": "thinking",
  "mode": "reflection",
  "tokens": ["<thincking>", "</thincking>"],
  "roles": {"reflect": "<thincking>", "final": "</thincking>"}
}
```

Un profil de réflexion sélectionne alors `"control_template": "thinking"` et ses
exemples contiennent le prompt, `<thincking>`, le texte de réflexion,
`</thincking>` puis la réponse finale. Il faut entraîner ce format : déclarer les
balises n'ajoute aucune connaissance ni capacité de raisonnement aux poids.

La boucle réutilise les tokens générés comme contexte causal. Avec un dialogue
qui déclare REFLECT avant ASSISTANT, la génération commence dans REFLECT puis
avance vers ASSISTANT ou FINAL. Les retours à une phase précédente sont interdits.
La réflexion est bornée à 32 tokens par défaut, dans le budget total des nouveaux
tokens et avec une place réservée à la réponse. Si elle atteint cette limite,
le contrôleur insère la prochaine frontière déclarée : la trace expose
`forced_control=true`. Le texte de réflexion est visible dans les tokens et la
Viz ; l'API de réponse renvoie le texte après la frontière de réponse.

```bash
./run_mimir.sh --lua scripts/lua/inferences/causal_lm_generate.lua -- \
  --checkpoint checkpoint/causal_lm/final --prompt "Calcule 17 + 25" \
  --max-new-tokens 96 --max-thinking-tokens 24
```

`--thinking false` laisse le dialogue commencer à ASSISTANT ; un template de mode
`reflection` conserve sa phase déclarée. `--raw-prompt` continue de bypasser le
formatage et les contraintes de contrôle. Les anciens checkpoints sans template
conservent leur ancien chemin d'inférence.

### Options des scripts causaux

Les aides explicites des deux scripts sont accessibles sans lire le dataset
ni charger les poids :

```bash
./run_mimir.sh --lua scripts/lua/training/train_causal_lm.lua -- --help
./run_mimir.sh --lua scripts/lua/inferences/causal_lm_generate.lua -- --help
```

Pour afficher les générations de validation dans la Viz :

```bash
./run_mimir.sh --lua scripts/lua/training/train_causal_lm.lua -- \
  --corpus /datasets/dataset-lm-causal --dataset-profile pretraining \
  --checkpoint-dir checkpoints/causal --tokenizer checkpoints/causal/tokenizer.json \
  --steps 2000 --epochs 5 --validate-every-steps 100 --validate-items 8 \
  --validation-generate-preview --validation-preview-items 2 \
  --validation-preview-tokens 48 --viz
```

`--no-validation-generate-preview` coupe les previews sans couper les métriques
de validation. `--validation-preview-items` accepte 0 à 8 ;
`--validation-preview-tokens` accepte 1 à 256 (valeurs bornées nativement).
Le bilan de préparation indique le nombre de documents uniques et d'octets lus
par le tokenizer, puis le profil réellement utilisé pour l'entraînement.

L'inférence conserve le tokenizer du checkpoint et ne relit pas le dataset :

```bash
./run_mimir.sh --lua scripts/lua/inferences/causal_lm_generate.lua -- \
  --checkpoint checkpoints/causal/final --prompt-file prompt.txt \
  --raw-prompt --no-system-prompt --temperature 0 --no-viz
```

En mode formaté, `--no-thinking` démarre directement à ASSISTANT pour un dialogue
qui déclare REFLECT avant ASSISTANT. Un template de mode `reflection` garde sa
phase déclarée. Les valeurs `chat.thinking` et `chat.max_thinking_tokens` de la
configuration fournissent les défauts, avec priorité aux flags CLI. Le budget
`--max-new-tokens` comprend réflexion, frontières et réponse finale. La trace
conserve les sauts de ligne échappés, les IDs émis et les frontières forcées ;
la réponse texte finale reste séparée de cette trace complète.

### Tokenisation multi-thread du dataset

`--tokenizer-threads 0` sélectionne automatiquement jusqu'à 8 workers CPU
(défaut). `--tokenizer-threads N` fixe leur nombre entre 1 et 64, par processus.
La même valeur peut être définie dans `training.tokenizer_threads`. Cette option
s'applique à la découverte globale, avant l'entraînement, y compris en reprise.

Les blocs de texte sont découpés aux frontières de mots, puis les workers
calculent leurs fréquences pour une nouvelle étude BPE, ou normalisent leurs
tokens pour compléter un tokenizer existant. Ils lisent un snapshot immuable ;
la réduction des fréquences et les ajouts au vocabulaire sont effectués dans
l'ordre de soumission. La taille de la file est limitée à deux blocs par worker.
Les IDs et les règles BPE restent identiques entre un et plusieurs workers.
La lecture disque et les contrôles SHA-256 restent séquentiels. La sélection
des fusions dépend des statistiques de l’étape précédente ; les mises à jour
des mots à l’intérieur de chaque étape sont parallélisées. La barre de progression suit les octets effectivement traités et
intégrés, et `tokenizer_scan_threads` enregistre le nombre de workers utilisé.

```bash
./run_mimir.sh --lua scripts/lua/training/train_causal_lm.lua -- \
  --corpus /datasets/dataset-lm-causal --dataset-profile pretraining \
  --checkpoint-dir checkpoints/causal --tokenizer checkpoints/causal/tokenizer.json \
  --tokenizer-threads 8 --steps 2000 --epochs 5
```

### Tampon disque, mémoire et reprise de la préparation

La préparation native du tokenizer sauvegarde automatiquement son état dans
`<checkpoint-dir>/tokenizer-preparation.buffer`. Relancer la même commande
réutilise la dernière sauvegarde compatible, sans avoir à fournir `--resume`
si aucun checkpoint de poids n'existe encore. Les IDs déjà attribués et les
rangs des fusions BPE sont conservés.

Pendant le parcours d'un dataset indexé, les fréquences des blocs terminés sont
écrites dans `tokenizer-preparation.buffer.counts`, puis libérées de la RAM.
Il n'y a plus de dictionnaire global de fréquences qui grossit pendant toute
la lecture. Le journal contient des blocs triés ; la réduction finale se fait
sur disque, par passes d'au plus 32 flux, avec deux fichiers `.merge0/.merge1`
de travail. Le dictionnaire consolidé n'est chargé qu'au début de l'étude BPE,
puis libéré dès que les mots BPE sont préparés, avant l'indexation des paires.
Le vocabulaire actif, les mots BPE et l'index des paires restent nécessaires en
RAM : le tampon ne rend pas l'étude entière indépendante de la taille du lexique.
Prévoir de l'espace disque pour le journal et les deux fichiers de réduction.
Ils sont supprimés après validation du snapshot final ; le tokenizer terminé
reste dans le tampon pour permettre la reprise sans ces fichiers de travail.

Le tampon enregistre le curseur du document, les comptages validés sur disque,
le vocabulaire et les fusions terminées. L'intervalle par défaut est de 30 secondes,
aux frontières cohérentes de blocs ou de fusions ; les changements de phase
sont aussi sauvegardés. Après interruption, le dernier travail non sauvegardé
est recalculé. Pour un document partiellement lu, le préfixe est relu uniquement
pour son SHA-256, sans le tokeniser ni le compter à nouveau. Une réduction externe
interrompue est reconstruite depuis le journal, sans relire le texte du dataset.

Les fichiers sont synchronisés avant publication du curseur. Le snapshot est
remplacé atomiquement ; une écriture tuée laisse l'ancien snapshot utilisable.
La partie du journal postérieure au dernier curseur validé est tronquée à la
reprise, pour éviter de compter deux fois un bloc. Un verrou système évite
deux rédacteurs simultanés et est libéré même après `SIGKILL`. En DDP, chaque
rang possède son tampon. Les fichiers de préparation restent séparés du
tokenizer final et des checkpoints de poids.

L'index, les fichiers (tailles, checksums déclarés, dates de modification), le
tokenizer de départ, le corpus de préparation et les paramètres doivent être
compatibles. Un tampon obsolète ou dont le checksum est invalide est ignoré
avec un message ; des comptages de journal corrompus sont signalés avant BPE.

```bash
./run_mimir.sh --lua scripts/lua/training/train_causal_lm.lua -- \
  --corpus /datasets/dataset-lm-causal --dataset-profile pretraining \
  --checkpoint-dir checkpoint/causal --tokenizer checkpoint/causal/tokenizer.json \
  --tokenizer-cache-seconds 30 --tokenizer-threads 8 --bpe-threads 8
```

`--tokenizer-cache-path <fichier>` déplace le tampon et son journal.
`--tokenizer-cache-seconds 0` sauvegarde après chaque bloc/fusion, avec plus
d'écritures disque. `--no-tokenizer-cache` désactive cette reprise et le
déchargement des fréquences vers le journal. Pour repartir sans le tampon,
supprimer le snapshot une fois le processus arrêté ; le journal sera réinitialisé.

### Étude BPE multi-thread et progression

`--bpe-threads N` règle les workers de l'étude BPE (1 à 64 ; 0 : automatique,
jusqu'à 8). Sans ce flag, une étude sur un index suit `--tokenizer-threads`.
Le réglage JSON équivalent est `training.bpe_threads`. Le nombre effectif est
affiché au démarrage de l'étude et enregistré dans `tokenizer_bpe_threads`
pour les datasets indexés.

Les workers préparent les mots et réappliquent les règles existantes. À chaque
nouvelle fusion, ils calculent les changements des mots concernés en parallèle.
Le thread principal réduit les différences de fréquences et met à jour l'index
des paires ; seules les paires modifiées sont mises à jour. Les égalités de
fréquences gardent le même départage lexical. Les règles, leurs rangs et les IDs
sont identiques avec un ou plusieurs workers.

La barre en bas du terminal affiche **BPE préparation** (mots), **BPE indexation**
(mots) puis **BPE étude** (fusions apprises / budget). Les sorties redirigées
reçoivent des lignes de progression sans ANSI. Si les paires sont épuisées ou
la capacité atteinte avant le budget demandé, le compteur final conserve le
nombre réel de fusions apprises. Les lignes réservées sont libérées à la fin
ou sur erreur.

```bash
./run_mimir.sh --lua scripts/lua/training/train_causal_lm.lua -- \
  --corpus /datasets/dataset-lm-causal --dataset-profile pretraining \
  --checkpoint-dir checkpoints/causal --tokenizer checkpoints/causal/tokenizer.json \
  --tokenizer-threads 8 --bpe-threads 8 --bpe-merges 5000 --steps 2000 --epochs 5
```

Cette étude intervient après la découverte complète du dataset pour un nouveau
tokenizer. La reprise et `--force` conservent le BPE existant sans le réétudier.


### Bilan fixe de pré-entraînement causal

Chaque validation conserve CE, perplexité et précision du token suivant. Le
script causal charge aussi `configs/causal_validation_probes_fr.json` : une
petite batterie fixe de complétions à choix multiples, adaptée au modèle de
base avant instruction tuning. `--validation-probes /chemin/batterie.json`
remplace cette batterie ; `--validation-probes ""` la désactive. Le contenu est
embarqué dans la configuration des checkpoints.

Chaque entrée contient `id`, `category`, `prompt`, `choices` et `answer`
(indice à partir de zéro). Les catégories acceptées sont `knowledge`,
`reformulation`, `concept`, `generalization` et `memorization`. Le modèle
choisit la suite ayant la meilleure log-vraisemblance moyenne par token de
réponse. Chaque catégorie publie son nombre de tests, sa précision et le
niveau du hasard. Un test trop long ou contenant des tokens inconnus est
signalé comme ignoré, sans tronquer son énoncé. La batterie générique ne
mesure pas la couverture du dataset : remplacer ses faits par des faits
vérifiés présents dans le corpus et conserver les reformulations et situations
inédites hors entraînement. Les tests conceptuels avec définition fournie
mesurent l'application en contexte, pas la restitution d'une connaissance.

Pour sonder la mémorisation, ajouter des complétions `memorization` issues de
passages effectivement entraînés et les comparer à leurs reformulations.
En leur absence, le bilan affiche « non mesurée ». Le score de continuation
du holdout ne constitue pas une mesure de mémorisation. La déduplication des
documents entre entraînement et validation reste à contrôler dans les données.

Les générations gloutonnes fixes servent également à mesurer le pourcentage
de bigrammes de tokens déjà rencontrés dans la même réponse et la longueur du
préfixe exact retrouvé dans la référence, rapportée à la longueur comparable.
Les documents sans prompt utilisent un préfixe fixe du document plutôt que BOS
seul. Ces générations et la batterie sont évaluées sans backward. Leurs
métriques sont produites même sans Viz ; désactiver les générations supprime
les mesures de répétition et de continuation, mais conserve CE et la batterie.

Le panneau Generated affiche le bilan et les générations. Les références et
paramètres se déplient au clic. Chaque validation écrit aussi une ligne dans
`<checkpoint_dir>/validation_metrics.jsonl`, avec le step, la loss du batch
courant, les métriques et les résultats détaillés des tests. Comparer les mêmes
tests au fil des validations ; un petit score agrégé ne prouve pas une
compréhension générale. Les tests inconnus ou ignorés ne comptent pas comme
réussis ou échoués.

Les poids du modèle causal sont sauvegardés à la fin de chaque époque et dans
`final` à la fin du run (y compris un arrêt demandé). L'ancien `--save-every`
est accepté pour compatibilité mais ne déclenche plus de checkpoint par step.


La batterie `pretraining-fr-2026-11-17-v1` contient 40 tests : 10 faits,
10 reformulations appariées, 8 applications de concepts avec règle fournie,
8 transferts et 4 préférences pour des continuations exactes. Elle échantillonne
la géographie, l’algèbre linéaire et l’addition en C à partir de dix documents
référencés dans le split `train` du profil `pretraining`. Chaque test conserve
les offsets, le titre et les empreintes du passage source. Les positions des
bonnes réponses sont équilibrées dans chaque catégorie (deux choix, hasard à
50 %). Les énoncés et distracteurs sont rédigés pour l’évaluation ; les quatre
continuations `memorization` sont vérifiées exactement dans leurs sources.

L’audit `configs/causal_validation_probes_fr.audit.json` consigne les empreintes,
les décomptes et la vérification avec le tokenizer du run causal : aucun token
inconnu et au plus 44 tokens d’entrée pour une fenêtre de 77. Cet audit porte
sur ce tokenizer précis. Il ne certifie ni le parcours effectif de chaque
source par le curseur d’entraînement, ni l’absence des nouveaux énoncés dans
l’ensemble du corpus. Les quatre tests de mémorisation mesurent une préférence
parmi deux suites, pas une restitution libre mot pour mot.

Un nouveau run utilise cette batterie par défaut. Une reprise conserve sa
batterie embarquée : pour adopter explicitement cette version, ajouter
`--validation-probes configs/causal_validation_probes_fr.json` à la commande
de lancement. Changer de batterie démarre une nouvelle série de comparaison ;
les scores agrégés de deux versions différentes ne sont pas directement
comparables.


### Warmup du modèle causal

Sur un run neuf, la boucle causale active un warmup linéaire de 3 % du nombre
cible d’étapes (`steps × epochs`), arrondi au supérieur et plafonné à 2 000.
Pour un run de plusieurs étapes, il reste au moins une étape après le warmup ;
un run d’une seule étape n’a pas de warmup. `--warmup-steps 500` fixe une durée
explicite et `--warmup-steps 0` le désactive. Le même réglage est disponible via
`training.warmup_steps` dans la configuration JSON.

Avec une durée W, les W premières mises à jour utilisent respectivement
`LR_base / W`, `2 × LR_base / W`, …, `LR_base`. Le scheduler de décroissance
prend ensuite le relais (cosinus par défaut). La LR effective de chaque mise à
jour est publiée dans les métriques et affichée sous `lr=` dans les logs.

Le compteur global, la durée du warmup et le scheduler sont sauvegardés avec
l’optimiseur. Une reprise du même run poursuit cette progression et ne
redémarre pas le warmup au début d’une époque. Un ancien checkpoint sans
warmup conserve son scheduler sauvegardé ; le défaut automatique s’applique
aux nouveaux optimiseurs.


### Récompenses et pénalités de validation

Chaque question évaluée reçoit une récompense pour une bonne réponse ou une
pénalité pour une erreur. Le barème par défaut est `+1 / -1`. Un test ignoré
reçoit zéro et ne compte pas dans la moyenne des questions évaluées.

Les générations reçoivent deux pénalités supplémentaires : la fraction de
bigrammes de tokens déjà rencontrés dans cette réponse, et une pénalité de 1
si la réponse est vide après exclusion des tokens spéciaux (dont les balises,
BOS/EOS, PAD et UNK). La répétition est évaluée sur les tokens de contenu ; une
réponse d’un seul token n’a pas de bigrammes. Chaque pénalité de génération
est moyennée sur les générations évaluées, ce qui donne le même poids à chaque
exemple, indépendamment de sa longueur.

Le score total est : moyenne des récompenses de questions, moins moyenne des
pénalités d’erreur, moins moyenne des pénalités de répétition, moins moyenne
des pénalités de réponse vide. Ce score est distinct de la CE et de la
perplexité. Il ne mesure pas automatiquement les hallucinations et n’ajoute
aucun apprentissage par renforcement : il ne modifie ni la loss, ni les
poids, ni le scheduler.

Les quatre coefficients sont finis et positifs ou nuls, à 1 par défaut :

- `--validation-reward-correct N` (`training.validation_reward_correct`) ;
- `--validation-penalty-incorrect N` (`training.validation_penalty_incorrect`) ;
- `--validation-penalty-repetition N` (`training.validation_penalty_repetition`) ;
- `--validation-penalty-empty N` (`training.validation_penalty_empty`).

Zéro désactive la composante correspondante. Le bilan Generated, les logs et
`validation_metrics.jsonl` exposent le score et chaque composante. Le JSON
conserve aussi les coefficients et les récompenses/pénalités par question et
par génération. En l’absence de toute question évaluée et de génération, le
score est non mesuré (`null`) ; il n’est pas remplacé par une réussite. Les
indicateurs `probe_component_available` et `generation_component_available`
précisent les composantes effectivement mesurées. Comparer des scores exige
la même batterie, le même barème et les mêmes réglages de génération.


### Renforcement natif du modèle causal

L’option `--rl` active `reinforce_choice_v1`, un bandit contextuel REINFORCE
sur des complétions proposées. Il s’agit d’une mise à jour effective des poids,
distincte du barème de validation. Cette première version apprend à choisir
parmi deux à huit réponses ; elle n’échantillonne pas une réponse libre et
n’implémente ni PPO, ni un modèle de récompense appris.

```bash
./run_mimir.sh --lua scripts/lua/training/train_causal_lm.lua -- \
  --corpus /chemin/dataset.index.json --dataset-profile pretraining \
  --checkpoint-dir checkpoints/causal_rl --tokenizer checkpoint/causal/tokenizer.json \
  --rl --rl-every-steps 10 --rl-scale 0.1 --viz
```

Par défaut, une étape sur dix est une mise à jour RL et les neuf autres restent
des mises à jour CE sur le corpus. `--rl-every-steps 1` sélectionne le
renforcement à chaque étape ; `--no-rl` conserve l’entraînement CE. Le réglage
est disponible via `training.rl_enabled`, `training.rl_every_steps` et
`training.rl_scale`. Une seule mise à jour d’optimiseur est comptée par étape :
les époques, checkpoints, warmup et scheduler continuent d’utiliser le compteur
global existant. Les étapes RL consomment une place dans ce budget, sans ajouter
une seconde mise à jour cachée. Le curseur du corpus suit ce même budget.

`--rl-examples fichier.json` charge un jeu d’entraînement dédié et implique
`--rl`, sauf désactivation explicite. Le défaut est
`configs/causal_reinforcement_train_fr.json` : douze exemples éditoriaux fondés
sur les documents du split train du corpus de pré-entraînement. Chaque entrée
contient `id`, `prompt`, `choices`, `answer` (indice à partir de zéro), et peut
préciser `split: "train"`. Ce jeu est embarqué dans le checkpoint. Les réponses
sont tokenisées avec EOS ; tout exemple inconnu ou trop long est refusé avant
la première mise à jour. La tokenisation des prompts RL ne doit pas reproduire
un prompt de la batterie de validation. Cette vérification détecte les copies
exactes après tokenisation, sans garantir l’absence de recouvrements sémantiques
ou de doublons dans les corpus fournis.

Pour chaque exemple, le modèle calcule la CE moyenne des tokens de chacune des
réponses. La politique catégorielle est `softmax(-CE)` sur ces choix. Une action
est réellement échantillonnée dans cette distribution. Son avantage est sa
récompense moins l’espérance de récompense des choix sous la politique courante,
utilisée comme baseline détachée. L’objectif est
`-rl_scale × avantage × log(probabilité du choix échantillonné)`. Le backward
inclut le gradient de normalisation de tous les choix. Chaque CE et son gradient
proviennent du même forward d’entraînement ; les gradients par choix sont
conservés puis combinés avant le clipping et l’étape d’optimiseur natifs. Le coût
comprend un forward/backward et un tampon de gradients par choix. La baseline
n’est pas un critique appris. Référence : [Williams, REINFORCE (1992)](https://doi.org/10.1007/BF00992696).

Le barème RL utilise ses propres coefficients, indépendants de la validation :
`--rl-reward-correct`, `--rl-penalty-incorrect`, `--rl-penalty-repetition` et
`--rl-penalty-empty` (défaut 1). Il reprend la récompense de correction et les
pénalités de bigrammes répétés et de réponse sans contenu. EOS et les balises
sont exclus du contenu évalué. Une réponse vide peut être proposée comme choix
pour apprendre à la pénaliser : son action est représentée par EOS. Avec un
barème entièrement nul, le gradient de politique est nul ; la décroissance des
poids ou les moments d’un optimiseur déjà actif peuvent néanmoins agir.

Les métriques `rl_reward`, `rl_advantage`, `rl_policy_loss`, `rl_entropy` et
`rl_correct_probability` décrivent les mises à jour. Le champ de loss CE reste
la CE de la réponse sélectionnée, et ne doit pas être confondu avec l’objectif
RL ni avec une amélioration de récompense. Les décisions et leurs probabilités
avant mise à jour sont écrites dans
`<checkpoint_dir>/reinforcement_metrics.jsonl`. Generated reçoit le choix
échantillonné, la réponse attendue et sa récompense. Les validations restent
sans backward et ne servent pas de données RL.

La reprise conserve les compteurs RL, l’optimiseur et une empreinte du jeu, du
barème et de la cadence. Modifier cette politique lors d’une reprise RL active
est refusé ; démarrer une nouvelle phase pour changer ces éléments. Le tirage
est déterminé par la graine et le step global. Les tests CPU vérifient un gain
de probabilité sur un exemple synthétique, le barème nul et la reprise exacte
avec SGD et AdamW. Ils ne constituent pas une mesure de qualité sur le corpus
réel ni une validation matérielle des autres backends.


### REINFORCE sur générations libres

`--rl --rl-mode free` sélectionne `reinforce_free_v1`. La politique échantillonne
ses propres tokens, plutôt qu’un indice parmi des réponses proposées. Le mode
`choice` reste le défaut pour préserver les runs existants. Exemple d’options
à ajouter à la commande causale :

```bash
--rl --rl-mode free --rl-every-steps 10 --rl-scale 0.1 --rl-max-new-tokens 16
```

Le jeu par défaut est `configs/causal_reinforcement_free_train_fr.json` : douze
prompts et références d’entraînement, distincts des prompts de validation.
Chaque entrée comporte `id`, `prompt`, `reference` et éventuellement
`split: "train"`. Un fichier au format à choix peut également servir : seule
sa réponse attendue définit la référence, sans contraindre la génération à ces
choix. Les références vides, inconnues, trop longues pour la fenêtre ou
inaccessibles dans le budget de génération sont refusées avant entraînement.
Le budget effectif est borné par la place disponible dans la fenêtre ; aucun
préfixe de prompt n’est supprimé. EOS peut terminer naturellement la réponse ;
il n’est pas imposé en fin de budget.

La distribution est un softmax à température 1 sur les tokens de contenu
connus et EOS, en excluant les tokens spéciaux de contrôle, PAD/BOS/UNK et les
IDs inutilisés. Il n’y a ni top-k, ni top-p, ni token forcé. Le gradient utilise
exactement cette même distribution restreinte : les tokens exclus ont un
gradient de sortie nul. Pour chaque token, un forward d’entraînement sert à la
fois au tirage et au backward de `-log p(token)`. Les gradients de la trajectoire
sont additionnés, puis multipliés par l’avantage détaché une fois la récompense
connue. Il n’y a pas de replay susceptible de changer des masques stochastiques.
Le coût est un forward/backward par token échantillonné, un tampon de gradients
agrégés, et les forwards de la génération gloutonne de baseline.

Le signal de qualité est `0.5 × correspondance_exacte + 0.5 × F1_ordonné`.
La F1 ordonnée repose sur la plus longue sous-séquence commune des tokens de
contenu et de référence : elle respecte l’ordre, pénalise les ajouts et les
omissions, mais ne juge pas la sémantique. La récompense vaut le coefficient de
bonne réponse multiplié par cette qualité, moins le coefficient d’erreur
multiplié par son complément, moins les pénalités de répétition et de vide.
EOS est inclus dans la trajectoire différentiée mais exclu de la comparaison
de contenu. Le barème `--rl-reward-correct` et les trois `--rl-penalty-*`
s’appliquent aussi au mode libre.

La baseline est la récompense d’une génération gloutonne de la politique
courante, calculée avant le tirage (principe de [Self-critical Sequence
Training](https://arxiv.org/abs/1612.00563)). L’avantage est la récompense échantillonnée
moins cette baseline, et l’objectif est
`-rl_scale × avantage × somme(log p(tokens échantillonnés))`. Une trajectoire
ayant la même récompense que la baseline ne produit aucun gradient de
politique. Il s’agit d’un apprentissage avec récompense lexicale vérifiable,
sans modèle de jugement sémantique, sans PPO et sans référence KL figée. La
récompense ne certifie donc ni véracité générale ni compréhension.

Le journal `reinforcement_metrics.jsonl` contient les tokens tirés et leurs
log-probabilités, la génération gloutonne, les deux évaluations, l’avantage,
la norme du gradient et l’arrêt EOS ou le budget atteint. La loss affichée est
la NLL conditionnelle moyenne des tokens échantillonnés ; `rl_policy_loss` est
l’objectif réellement optimisé. Les métriques `rl_exact_match`,
`rl_ordered_token_f1` et `rl_generated_tokens` complètent le bilan.

Pour passer d’un checkpoint RL à choix au mode libre, utiliser explicitement
`--rl-new-phase`. Cette option efface uniquement l’empreinte de politique et
remet à zéro le compteur d’updates RL de la phase, tout en conservant poids,
optimiseur, step global et scheduler. Elle ne relance pas le warmup. Le passage
à un autre mode charge son jeu par défaut si aucun jeu n’est explicitement
fourni. Un fichier personnalisé ou embarqué est sinon conservé. Si le budget
d’entraînement précédent est épuisé, augmenter également le total d’époques
cible. Une reprise sans cette option exige la même politique et le même budget
de génération et retrouve les mêmes trajectoires.


### Révision contextuelle et décision apprise

Les configurations `causal_lm.json` et `causal_lm_francais_mix.json` activent
`model.reflection_steps = 2`. Chaque étape, avant la normalisation finale,
calcule une proposition `Linear → SiLU → Linear` sur le contexte causal,
puis une porte `sigmoid(Linear(contexte))` par dimension. L'état devient
`contexte + porte * proposition`. Les paramètres des deux branches reçoivent
les gradients de la prédiction du prochain token, en entraînement supervisé
comme dans les chemins de renforcement existants. Ils participent aussi à
l'inférence, sans dépendre de marqueurs textuels de réflexion.

`--reflection-steps 0..8` règle le nombre d'étapes à la création ; zéro les
désactive. L'API native garde zéro par défaut. Les checkpoints enregistrent ce
champ et leurs poids ; une reprise conserve leur topologie et refuse une
valeur CLI incompatible. Les anciens checkpoints restent sans ces modules.
Viz expose les propositions, les portes de décision et les états révisés.

Ces modules sont des révisions latentes apprises, sans supervision explicite
de raisonnement ni sélection d'actions externes. Ils augmentent le calcul et
le nombre de paramètres. Une amélioration des réponses doit être établie par
une comparaison entraînée avec/sans modules sur les mêmes données et sondes
de validation ; l'architecture seule ne la garantit pas.


### Couverture du corpus, validation répartie et renforcement sur référence

Les nouveaux entraînements indexés utilisent `dataset_sampling=stratified` :
chaque cycle visite tous les fichiers `train`, dans un ordre déterministe, avec
une position différente dans chaque fichier aux cycles suivants. Le poids est
égal par fichier, pas proportionnel au nombre d'octets : les petits compléments
spécialisés sont ainsi plus présents que dans une lecture séquentielle. Ce
choix ne garantit pas que chaque token du corpus sera entraîné. Le nombre de
mises à jour par bloc passe à 16 par défaut pour les nouveaux runs ; les
checkpoints conservent leur valeur. `sequential` garde l'ancien parcours.
L'intégrité SHA-256 reste vérifiée à la première visite de chaque fichier.

`validation_sampling=stratified` prépare des fragments fixes répartis entre
les fichiers du split `validation`, avec plusieurs positions dans les grands
fichiers, plutôt qu'un préfixe unique concaténé. La sélection est indépendante
du pas et de la graine d'entraînement. Les petits fichiers ne sont pas dupliqués
pour atteindre artificiellement `validate_items`. Le rapport JSON enregistre
les curseurs, le nombre réel d'items et les cibles évaluées. Les fragments ne
traversent pas les fichiers ; en dialogue, ils commencent à une frontière de
paragraphe. `prefix` conserve l'ancien jeu de validation. Changer de sélection
change la mesure : ne pas comparer directement les scores avant/après.

Avec `rl_mode=free`, `rl_accuracy_first=true` active
`reinforce_free_accuracy_v2`. Un avantage positif est supprimé si la réponse
n'est pas exacte et n'améliore pas son recouvrement ordonné avec la référence
par rapport à la réponse gloutonne. Moins répéter ne suffit donc plus pour
renforcer une réponse fausse. `rl_reference_weight` (défaut 1, plage 0..10)
ajoute une entropie croisée sur la réponse de référence et EOS, sans superviser
le prompt. Les gradients de référence et de politique sont combinés dans une
seule mise à jour de l'optimiseur. La référence doit appartenir au split train ;
ce signal apprend ces exemples et ne prouve pas leur généralisation. Les
rapports distinguent avantage brut/effectif, perte sur référence et perte de
politique. Le mode v1 reste disponible avec `--rl-accuracy-first false`.

Une reprise ordinaire préserve le sampler, le jeu de validation et la politique
RL historiques. Pour appliquer ces changements à une sauvegarde existante,
ajouter explicitement les options suivantes à la commande de reprise et choisir
un nouveau dossier de sortie :

```sh
--dataset-sampling stratified --dataset-steps-per-block 16 \
--validation-sampling stratified --validate-items 100 \
--rl-accuracy-first true --rl-reference-weight 1 --rl-new-phase
```

`--rl-new-phase` conserve poids, moments AdamW et scheduler, mais démarre une
nouvelle phase de politique RL. Le nouveau sampler conserve le pas global et
sélectionne un bloc déterministe à ce pas. Ces options ne modifient pas les
checkpoints sources et n'affectent pas un processus d'entraînement déjà lancé.
Les époques continuent de désigner `steps_per_epoch` mises à jour, sans compter
un parcours complet du corpus.

Validation ciblée : `ModelTest.CausalCorpusCoverage`,
`scripts/python/tests/test_causal_corpus_coverage.py` et
`scripts/python/tests/test_causal_reinforcement.py` vérifient la visite des fichiers,
la diversité des fragments réservés, le signal sur référence et l'identité des
poids/moments après interruption puis reprise.


Dans Viz, la section **MÉTRIQUES DU MODÈLE** affiche le template effectif du
dataset : nom, mode, profil, format, balises et rôles déclarés. Pour un profil
`plain`, elle indique explicitement l'absence de balises. Un ancien checkpoint
sans déclaration est identifié comme `legacy (non déclaré)`. Les lignes longues
reviennent à la ligne et restent accessibles dans le panneau défilant.


### Tokens atomiques et tokens de contrôle

Le tokenizer historique classe la ponctuation, les contractions françaises
(`l'`, `d'`, `qu'`) et les retours à la ligne parmi les tokens spéciaux afin de
les préserver comme unités atomiques. Ce statut ne signifie pas qu'il s'agit
de balises de conversation. La génération causale et les récompenses utilisent
maintenant une distinction dédiée : seuls les tokens spéciaux enregistrés sous
la forme `<...>` sont considérés comme contrôles. Les signes `<` et `>` seuls
restent du texte. Les règles de transition du template continuent de bloquer
les rôles interdits et les tokens réservés ; EOS garde son rôle d'arrêt.

La ponctuation, les contractions et les retours à la ligne restent donc
accessibles à la génération et sont conservés dans les références et les
scores de répétition du renforcement. Le format du tokenizer, les IDs et les
fusions BPE ne changent pas. Les checkpoints SFT et l'inférence existants sont
compatibles. Pour reprendre une ancienne phase RL, `--rl-new-phase` est requis,
car le domaine des actions et des récompenses a changé ; poids, moments de
l'optimiseur et scheduler sont conservés. Les rapports RL libres indiquent
`content_token_policy=control_only_v2`.


### Accumuler plusieurs fenêtres par mise à jour

`--gradient-accumulation-steps 4` traite quatre fenêtres natives avant une seule
mise à jour de l'optimiseur. Le défaut reste 1 (comportement historique) ; la
plage autorisée est 1..64. Les gradients et la perte sont moyennés par le nombre
réel de tokens supervisés, pas par le nombre de fenêtres : une fenêtre avec un
seul token de réponse ne reçoit pas le même poids qu'une fenêtre qui en contient
77. Le clipping intervient sur le gradient agrégé. Les statistiques de gradient
ne sont calculées qu'à la dernière fenêtre, plutôt que rescannées pour chacune.

Les activations sont réutilisées d'une fenêtre à la suivante. Seuls les petits
buffers d'IDs/cibles/masques des fenêtres sont conservés, sans créer une copie
du modèle ou des moments AdamW par fenêtre. L'optimiseur, le scheduler et les
époques continuent de compter des mises à jour : 2 000 pas avec accumulation 4
représentent jusqu'à 8 000 fenêtres supervisées. Le LR n'est pas multiplié
automatiquement. Une mise à jour prend davantage de temps ; comparer le débit
en tokens supervisés/seconde et les validations, pas seulement les pas/seconde.

Les métriques Viz exposent `gradient_accumulation_steps`,
`supervised_microbatches`, `supervised_tokens_per_update`,
`last_microbatch_active_tokens` et `supervision_density_pct`. Les aperçus du
passage courant représentent la dernière fenêtre ; `active_tokens` agrège toute
la mise à jour. Une faible densité révèle une forte proportion de contexte non
supervisé. Les étapes RL restent individuelles et conservent leur cadence en
mises à jour.

Le compteur et le mode d'accumulation sont enregistrés dans le checkpoint.
Une reprise ordinaire conserve ce mode, y compris 1 pour les anciens fichiers.
Un changement exige l'option CLI explicite et enregistre le pas de transition,
sans réinitialiser poids, moments ou scheduler. L'échantillonnage à accumulation
multiple est déterministe à partir du pas global et de l'indice de fenêtre ;
les sauvegardes interviennent après une mise à jour complète, jamais au milieu
d'une accumulation.

Les tests `ModelTest.CausalGradientAccumulation` et
`scripts/python/tests/test_causal_corpus_coverage.py` vérifient la somme indépendante
des gradients, la pondération des réponses de tailles différentes, les poids
partagés, et l'identité des poids/moments AdamW après reprise. Pour un petit
benchmark CPU sur la topologie et les poids d'un checkpoint réel :

```sh
OMP_NUM_THREADS=1 MIMIR_RUNTIME_AUTOTUNE=0 \
MIMIR_DISABLE_VULKAN=1 MIMIR_DISABLE_OPENCL=1 \
MIMIR_DISABLE_CUDA=1 MIMIR_DISABLE_ROCM=1 \
./build/Tests/ModelTest.CausalGradientAccumulation CHEMIN_DU_CHECKPOINT
```

Ce benchmark compare 16 fenêtres à accumulation 1 et 4 sur un texte synthétique,
après chargement des poids et échauffement ; il ne sauvegarde pas de poids et
ne mesure pas le débit du dataset réel ni celui des accélérateurs.
