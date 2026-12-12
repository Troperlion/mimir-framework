# VAEText

VAEText reconstruit un texte naturel à travers un latent variationnel et produit
des logits par position. Ce guide décrit le parcours complet des fenêtres du
corpus, le cache de tokens, les checkpoints et l'inférence de reconstruction.
L'objectif principal combine cross-entropy (CE), KL et prédiction du contenu
depuis le latent ; des corrélations annotées peuvent compléter cet apprentissage.

Un corpus texte et un tokenizer de base compatible sont nécessaires. VAEText
reconstruit le prompt fourni ; il ne prédit pas une réponse conversationnelle
comme un modèle causal.

## Sur cette page

- [Entraîner](#entraîner)
- [Choisir la loss de reconstruction](#choisir-la-loss-de-reconstruction)
- [Corpus, index et profils](#corpus-index-et-profils)
- [Qualité du texte source](#qualité-du-texte-source)
- [Tokenisation BPE et anciens checkpoints](#tokenisation-bpe-et-anciens-checkpoints)
- [Parcours complet et cache de tokens](#parcours-complet-et-cache-de-tokens)
- [Warmup et reprise](#warmup-et-reprise)
- [Validation et bilan de reconstruction](#validation-et-bilan-de-reconstruction)
- [Architecture, contexte et contenu du texte](#contexte-et-contenu-du-texte)
- [Preuve d'apprentissage mesurée](#preuve-dapprentissage-mesurée)
- [Renforcement et corrélations annotées](#renforcement-et-corrélations-annotées)
- [Prompt naturel et logits](#prompt-naturel-et-logits)
- [Décodage et sampling](#décodage-et-sampling)
- [Conditionnement textuel de Lumen](#conditionnement-textuel-de-lumen)
- [Journal CSV des métriques](#journal-csv-des-métriques)
- [Compat checkpoint](#compat-checkpoint)
- [Visualisation](#visualisation)

## Entraîner

Exécuter depuis la racine du dépôt, après compilation de `mimir`. Cet exemple
CPU utilise un modèle compact et des époques budgétées ; il constitue un point
de départ, pas un optimum mesuré pour toutes les machines. Remplacer les
chemins et vérifier le nom du profil dans le manifeste.

```bash
OMP_NUM_THREADS=10 \
MIMIR_DISABLE_ROCM=1 MIMIR_DISABLE_CUDA=1 \
MIMIR_DISABLE_VULKAN=1 MIMIR_DISABLE_OPENCL=1 \
MIMIR_RUNTIME_AUTOTUNE=1 MIMIR_RUNTIME_AUTOTUNE_PER_PASS=1 \
./run_mimir.sh --lua scripts/lua/training/train_vae_texte.lua -- \
  --dataset-index "/chemin/dataset.index.json" --dataset-profile discussion \
  --base-tokenizer checkpoint/base_tokenizer/tokenizer.json \
  --out-dir checkpoint/vae_text_v3 --resume false \
  --text-tokenization auto \
  --text-window-mode all --epochs 10 --steps-per-epoch 2000 \
  --autosave-every-steps 1000 --autosave-every-epochs 1 \
  --seq-len 128 --d-model 128 --layers 2 --heads 4 \
  --mlp-hidden 256 --latent-tokens 32 --proj-dim 64 \
  --text-architecture-version 3 \
  --contextual-encoding true --encoder-causal false --decoder-causal false \
  --text-mask-ratio 0.15 --text-mask-warmup-steps 1000 \
  --posterior-warmup-steps 3000 --posterior-noise-warmup-steps 1000 --content-weight 0.1 \
  --enable-context-heads false --enable-conditional-encoder false \
  --recon-loss ce --kl-beta 0.001 --kl-warmup-steps 1000 \
  --optimizer adamw --lr 1e-4 --grad-clip-norm 1 \
  --mem-gb 16 --alloc-gb 16 --hw true \
  --validate-every-steps 500 --validate-items 8 --log-every 10 \
  --no-viz --no-htop
```

Les dix époques ci-dessus représentent **20 000 mises à jour**, en poursuivant
le curseur du corpus entre les époques ; elles ne garantissent pas dix passes
complètes du dataset. `--steps-per-epoch 0 --decay-strategy none` parcourt chaque
fichier jusqu'à la fin avant de terminer une époque.

Le script écrit `starttrain.json`, les checkpoints périodiques `step_N`, les
checkpoints d'époque et le checkpoint final `final/`. La validation utilise
le split réservé du manifeste quand il existe. Les logs `[vae_text/windows]`
annoncent le mode et le budget ; `[vae_text/token-cache]` indique les hits de
cache et les octets lus pour vérifier l'intégrité.

Le tokenizer chargé reste gelé. Les têtes auxiliaires désactivées dans cet
exemple ne sont pas nécessaires à la CE de reconstruction et à l'objectif de
contenu du latent. Une validation conceptuelle ou thématique nécessite des
triplets annotés, comme indiqué dans la section dédiée.

Pour conserver SIMD en exécutant sur CPU, laisser `--hw true` et désactiver les
backends GPU par leur environnement. `--cpu-only` règle aussi le commutateur
d'accélération matérielle CPU à `false`. En version 3, le décodeur lit les
tokens latents par attention croisée, avec des matrices de projection de
taille proportionnelle à `d_model²`. Le coût des scores dépend de
`seq_len × latent_tokens`. Les versions 1 et 2 conservent leur projection
initiale dense d'environ `latent_tokens × seq_len × d_model²` poids.
La tête de vocabulaire reste proportionnelle à `d_model × vocab_size`.
Les 32 tokens latents pour 128 positions de cet exemple limitent la compression
à un facteur quatre. Réduire ce nombre économise du calcul, mais rend la
reconstruction fidèle plus difficile ; ce réglage doit être évalué sur la validation.

Choisir un dossier de sortie neuf pour un nouveau modèle. Pour reprendre ce
run, conserver le tokenizer de base et le dossier de sortie :

```bash
./run_mimir.sh --lua scripts/lua/training/train_vae_texte.lua -- \
  --out-dir checkpoint/vae_text_v3 --resume true --epochs 2 \
  --base-tokenizer checkpoint/base_tokenizer/tokenizer.json --no-viz --no-htop
```

`--epochs 2` ajoute ici deux époques au compteur restauré. La source, le profil,
la topologie, la tokenisation, le mode de fenêtres, la seed et le budget sont repris depuis le
checkpoint ; leur changement incompatible est refusé. Pour reprendre un
checkpoint précis, donner son dossier à `--out-dir`, et utiliser
`--output-model` pour enregistrer dans un autre dossier.

## Choisir la loss de reconstruction

Le décodeur VAEText enregistré produit des logits pour chaque token. Utiliser
`--recon-loss ce` ; `cross_entropy`, `cross-entropy` et `xent` sont des alias
normalisés vers `ce`. Les cibles sont les IDs du texte propre avant masquage,
et les positions PAD sont exclues de la moyenne. Le routeur de pertes calcule
la cross-entropy et son gradient sur un runtime compatible.

La sélection Recon-Loss de Viz, de htop et de l'éditeur de configuration
conserve `ce` pour cette topologie. Les pertes d'image (`bce`, `mse`, etc.)
sont refusées : comparer des logits de vocabulaire aux embeddings n'est pas
un objectif de reconstruction de tokens. Une petite loss obtenue avec une
telle configuration ne démontre pas la qualité du texte reconstruit.

Un ancien run enregistré avec une perte incompatible est refusé par le
lanceur lorsqu'il reprend ce réglage. Démarrer un nouveau run avec `ce` et
contrôler les métriques de validation ; charger des poids entraînés avec un
autre objectif ne les répare pas.

## Corpus, index et profils

Le script accepte `--corpus chemin` pour un fichier texte, un répertoire ou un
index JSON. `--dataset-index chemin/dataset.index.json` sélectionne explicitement
un manifeste ; ces deux options sont exclusives. Les anciens `--dataset-root`
et `--context-dir` restent disponibles. Un répertoire contenant
`dataset.index.json` utilise automatiquement cet index.

```bash
./run_mimir.sh --lua scripts/lua/training/train_vae_texte.lua -- \
  --dataset-index /chemin/dataset.index.json --dataset-profile pretraining \
  --base-tokenizer /chemin/base_tokenizer.json --out-dir checkpoint/vae_pretraining
```

Sans `--dataset-profile`, le profil `default_profile` est utilisé. Seuls les
formats textuels `plain_utf8` et `causal_dialogue_v1` sont acceptés. VAEText
reconstruit le texte tel qu'il est fourni ; il ne transforme pas les marqueurs
de dialogue en un objectif causal. Le tokenizer de base reste gelé : cette
sélection ne lance pas d'apprentissage BPE.

L'entraînement utilise uniquement `train`. Si le manifeste possède un split
`validation` non vide, il fournit les évaluations (`source=indexed_validation`)
sans réserver de fichiers supplémentaires dans `train`. Le split `test` reste
exclu. Sans split de validation, la réserve de fichiers existante s'applique.
Un fichier corpus unique ne permet pas de constituer cette réserve indépendante.
Les chemins, tailles et empreintes des fichiers sont contrôlés par le chargeur
natif ; les contenus sont chargés à la demande, sans concaténer le corpus.

Les checkpoints mémorisent la source, le profil et l'identité du manifeste.
`--resume` reprend la sélection sauvegardée si elle n'est pas précisée.
Changer de profil, de source ou de manifeste requiert un nouveau run ; les
anciens checkpoints sans ces métadonnées continuent d'être acceptés.

## Qualité du texte source

Un encodage BPE correct préserve les mots du corpus ; il ne corrige pas un
document OCR ni ne transforme des listes ou un dictionnaire en prose naturelle.
Le nom d'un profil `pretraining` ne garantit pas une sélection de français
courant. Vérifier ses sources et des extraits avant de lancer un long run.

Dans l'index `dataset-lm-causal` inspecté le 18 novembre 2026, le profil
`pretraining` inclut des livres anciens OCRisés et des documents multilingues.
Le shard `train/fr-00236.txt`, sélectionné en premier avec la seed du run
observé, commence par un dictionnaire turc-français de R. Youssouf, tome 2,
daté de 1888. Les fragments et erreurs affichés dans « Texte reçu » sont déjà
présents dans la source, même lorsque `input_unk_ratio=0`.

Pour démarrer l'apprentissage de prompts conversationnels français avec cet
index, le profil `discussion` fournit des échanges quotidiens, OpenAssistant
français et French Instruct, avec des splits de validation et de test séparés.
Conserver les options du modèle et de l'index, puis remplacer :

```bash
--dataset-profile discussion \
--out-dir checkpoint/vae_text_discussion \
--resume false \
--text-tokenization bpe \
--csv-path checkpoint/vae_text_discussion/loss_history.csv
```

Ce choix change le corpus ; il ne reprend pas les poids du run précédent.
Le profil `pretraining-start` est un autre échantillon plus petit de Wikipédia
et de livres, mais sa taille réduite ne garantit pas une qualité homogène.
Le parcours `all` découpe des fenêtres fixes de tokens : les limites peuvent
tomber au milieu d'une phrase ou traverser une frontière de document dans un
shard concaténé. Il n'effectue ni filtrage de qualité ni segmentation sémantique.

## Tokenisation BPE et anciens checkpoints

Pour un nouveau run, `--text-tokenization auto` (défaut) choisit `bpe` si le
tokenizer chargé a le BPE activé, sinon `words`. `--text-tokenization bpe` ou
`words` impose le choix ; `bpe` exige un tokenizer BPE. Le mode résolu est
sauvegardé dans `model_config.text_tokenization`. L'entraînement, les fenêtres
du cache, la validation et `Mimir.Model.forward(prompt, false)` utilisent tous
ce mode. Le tokenizer reste gelé : encoder en BPE n'en réapprend pas les fusions.

Le mode `words` cherche des mots entiers dans le vocabulaire. Un tokenizer BPE
peut ne contenir que leurs sous-mots : utiliser alors `words` transforme ces
mots en `<UNK>`, même si le BPE sait les représenter. Les logs
`[vae_text/tokenizer]` indiquent le mode. `input_unk_ratio` mesure la proportion
de tokens inconnus de l'entrée propre, hors PAD/BOS/EOS ; le journal
`[vae_text/contexte]` l'affiche en pourcentage sous `UNK_entrée`. Ce comptage
précède le masquage et ne confond donc pas les `<UNK>` du corpus avec ceux
ajoutés volontairement par `--text-mask-ratio`.

Une reprise conserve le mode sauvegardé. Un ancien checkpoint sans
`text_tokenization` reste en `words`, y compris avec un tokenizer BPE, afin de
préserver ses cibles et son curseur. Un changement explicite incompatible est
refusé ; un avertissement explique le risque de `<UNK>` en mode words/BPE.
Si l'entrée propre apparaît principalement en `<UNK>` à cause de ce décalage,
démarrer un nouveau modèle dans un autre dossier avec les mêmes options de
dataset et de modèle, en remplaçant les options de sortie/reprise par :

```bash
--out-dir checkpoint/vae_text_bpe --resume false --text-tokenization bpe
```

Conserver l'ancien checkpoint permet de l'inspecter séparément. Les caches
words et BPE sont distincts même lorsqu'ils partagent un répertoire : leurs IDs
ne sont pas réinterprétés. Le texte reste dépendant de la couverture du
tokenizer ; des caractères absents peuvent encore produire `<UNK>` en BPE.

## Parcours complet et cache de tokens

| Option | Défaut du script | Effet |
| --- | --- | --- |
| `--text-window-mode` | `all` pour un nouveau run | `all` parcourt les fenêtres successives ; `sample` conserve une fenêtre par fichier/époque. |
| `--steps-per-epoch` | `0` | `0` : corpus entier ; entier positif : budget de fenêtres avec curseur continu. |
| `--text-token-cache-dir` | dossier de sortie + `/token-cache` | Emplacement du cache réutilisable des IDs. |
| `--text-token-cache-block-bytes` | `262144` | Taille de lecture source, entre 64 octets et 16 Mio pour ce script. |
| `--autosave-every-steps` | `0` | Cadence des checkpoints `step_N` ; `0` désactive cette cadence. |
| `--autosave-every-epochs` | `1` | Cadence des checkpoints d'époque. |
| `--text-window-trace` | `false` | Écrit les fichiers, offsets, IDs, mode de tokenisation et `input_unk_ratio` des fenêtres dans `text_windows.jsonl` pour diagnostiquer le parcours. |

La trace est facultative et peut devenir volumineuse ; les logs et le curseur
restent disponibles sans enregistrer tous les IDs.

Les nouveaux entraînements utilisent `--text-window-mode all`. Chaque fichier
est parcouru jusqu'à sa dernière fenêtre de `seq_len` tokens, avec padding
uniquement à la fin du fichier. Les fenêtres ne traversent pas les frontières
des fichiers ou des splits. BOS/EOS restent ceux du fichier tokenisé ; ils ne
sont pas rajoutés à chaque fenêtre. Le corpus complet n'est ni concaténé ni
matérialisé en RAM.

Le cache natif `TextTokenCache` stocke les IDs int32 par blocs sur disque dans
`<out-dir>/token-cache`, ou `<output-model>/token-cache` lorsque ce dossier de
sortie est précisé. `--text-token-cache-dir` permet de partager ou déplacer
ce cache ; `--text-token-cache-block-bytes` règle le bloc de lecture (256 Kio par
défaut, maximum 16 Mio). Le premier accès à un fichier indexé vérifie son
SHA-256 complet en lecture séquentielle, puis tokenise seulement les blocs
nécessaires aux fenêtres demandées. Les époques suivantes réutilisent les IDs
sans relire ni retokeniser le texte inchangé.

La clé inclut le tokenizer, le mode de tokenisation et l'empreinte attendue ; taille, dates de
modification/changement et identité du fichier invalident le cache si la source
change. Chaque bloc de tokens possède aussi un SHA-256. Une corruption du cache
est refusée explicitement. Le cache partiellement construit conserve son offset
source, son état lexical et son nombre de tokens validés ; une interruption ne
force pas à retokeniser le préfixe déjà enregistré. L'état actif contient un
bloc de texte, un bloc de tokens et l'index des blocs du fichier ; un token
lexical isolé de plus de 16 Mio est refusé. Le cache peut être supprimé hors
entraînement pour libérer de l'espace ; il sera reconstruit à la prochaine lecture.
Les fichiers `.tokens`, `.json` et `.lock` sont distincts des poids et moments
d'optimiseur : conserver le checkpoint reste nécessaire pour reprendre
l'apprentissage. La taille du cache disque augmente avec les tokens préparés.
Le mode `all` lit ses blocs à la demande ; `MIMIR_DATASET_PREFETCH_BYTES` règle
la file historique de datasets, pas la taille de ce cache.

Avec `--steps-per-epoch 0` (défaut), une époque correspond à une passe complète
du corpus. Son nombre de fenêtres est découvert progressivement : le compteur
de fichiers n'est plus utilisé comme faux nombre de pas. Sans horizon connu,
le script utilise une LR constante (`--decay-strategy none`), avec warmup
explicite possible. `--steps-per-epoch N` définit des époques de N mises à jour :
le curseur poursuit les fenêtres suivantes à l'époque suivante, sans revenir au
début des shards. Ce budget permet aussi un horizon de scheduler déterminé.

```bash
./run_mimir.sh --lua scripts/lua/training/train_vae_texte.lua -- \
  --dataset-index /chemin/dataset.index.json --dataset-profile pretraining \
  --base-tokenizer checkpoint/base_tokenizer/tokenizer.json \
  --out-dir checkpoint/vae_text_windows --text-window-mode all \
  --epochs 10 --steps-per-epoch 2000 --autosave-every-steps 1000
```

Les checkpoints mémorisent la passe du corpus, l'ordre des fichiers, le fichier
courant, l'offset du prochain token et le nombre de fenêtres de l'époque.
`--resume` reprend le prochain pas, y compris au milieu d'un shard ; le masquage
et le tirage latent sont déterminés par la seed et l'étape d'optimiseur. Une
source, un tokenizer ou une tokenisation incompatibles sont refusés. `--autosave-every-steps N`
active les checkpoints périodiques `step_N` ; sa valeur par défaut est zéro.
Sur un grand corpus, activer une cadence en pas évite d'attendre la fin d'une
passe complète pour disposer d'un checkpoint.

Les anciens checkpoints sans `text_window_mode` enregistré conservent le parcours historique
`sample` : une fenêtre tirée par fichier et par époque. `--text-window-mode sample`
reste disponible explicitement. Un changement de mode sur une reprise est
refusé ; démarrer un nouveau run pour adopter le parcours complet. Le mode
`all` traite les fichiers texte bruts ; les annotations multimodales restent
sur leur chemin de lecture spécialisé.

## Warmup et reprise

Quand le nombre de mises à jour est connu (`sample`, ou `all` avec
`--steps-per-epoch N > 0`), les nouveaux runs utilisent un warmup linéaire de
3 % des étapes cibles, arrondi au supérieur, plafonné à 2 000 et limité au
budget moins une étape. Un run d'une étape n'a pas de warmup.

En mode `all` sans budget, le nombre de fenêtres reste inconnu au lancement :
l'auto-warmup est désactivé par défaut et le decay doit être `none`. Un warmup
de durée explicite reste possible. `--warmup-steps N` (alias
`--lr-warmup-steps N`) fixe sa durée ; zéro le désactive. `--auto-warmup false`
permet de conserver le défaut sans warmup. La LR effective du passage est
publiée sous `learning_rate` et affichée dans les logs sous `lr=`.

Les reprises VAEText conservent le scheduler, le warmup, les moments et le
compteur sérialisés. Le warmup n’est pas redémarré ; un argument de durée ne
remplace pas celle du checkpoint. La topologie reste celle du modèle sauvegardé,
y compris pour les anciens VAEText et les encodeurs importés par Lumen.

## Validation et bilan de reconstruction

Le script active la validation toutes les 100 étapes et en fin d’époque.
`--validate-every-steps 0` la désactive. Le holdout réserve au moins un fichier
texte, avec une fraction de 1 % par défaut, sans vider l’entraînement.
`--validate-holdout-items N`, `--validate-holdout-frac F` et `--validate-items N`
contrôlent respectivement la réserve et le nombre de fenêtres évaluées. Les
fichiers réservés sont retirés du sampler d’entraînement et leurs chemins sont
conservés dans les checkpoints. Au moins deux fichiers sont nécessaires ;
sinon la validation est signalée comme non mesurée. La déduplication du contenu
entre fichiers reste à assurer dans le dataset. `--validate-holdout false`
évalue une source d’entraînement explicitement étiquetée comme telle.

Les fenêtres de validation sont préparées au premier déclenchement de validation,
puis réutilisées : aucun fichier holdout n'est chargé ou tokenisé avant la
première étape uniquement pour préparer la validation. Le contrôle SHA-256 reste
actif lors du chargement des fichiers indexés.

Chaque fichier évalué utilise une fenêtre fixe de `seq_len` tokens, au début du
texte, puis d'autres fenêtres espacées si le budget `--validate-items N` le
permet. Cette option limite le nombre de **fenêtres**, et non le nombre de
fichiers : un seul fichier de validation peut fournir cinq fenêtres distinctes.
Le budget est partagé entre les sources sélectionnées. Les offsets sont
`0`, `S`, `2S`, etc., avec `S=8*seq_len` par défaut ;
`--validate-window-stride-tokens S` permet de changer cet espacement, au moins
égal à `seq_len`. Les fenêtres proches de la fin reçoivent du padding ; celles
dont l'offset dépasse la fin sont ignorées, sans dupliquer une référence.

Les fenêtres restent identiques entre les évaluations et lors d'une reprise
qui conserve le stride. Leur préparation est différée jusqu'à la première
validation puis leurs IDs sont réutilisés. Le cache natif ne prépare que le
préfixe nécessaire aux offsets demandés, pas l'ensemble d'un gros shard.
Le bilan ne couvre donc pas automatiquement toutes les fenêtres d’un long
document. `window_protocol`, `window_stride_tokens` et les `token_offset` de
chaque échantillon rendent cette couverture explicite dans le rapport JSON.
La reconstruction utilise l’entrée
propre et la moyenne latente en mode inférence, sans masquage ni tirage du
latent, et sans backward. La validation ne modifie ni les poids ni les
gradients d’entraînement.

Les mesures sont la CE de reconstruction, la perplexité correspondante,
l’accord token par token hors PAD, la KL moyenne non pondérée et, si la tête
existe, la CE de distribution des tokens prédite depuis `mu`. Cette dernière
reste distincte des anciennes têtes d’empreintes lexicales. Le bilan mesure
une reconstruction depuis un texte fourni ; il ne constitue pas un test de
connaissances ou de génération causale libre.

Le barème donne par défaut +1 par token correctement reconstruit et -1 par
erreur, puis retire les pénalités de répétition et de sortie sans contenu.
Les moyennes de correction/erreur sont pondérées par le nombre de tokens ;
les pénalités de génération sont moyennées par fenêtre. Les coefficients
`--validation-reward-correct`, `--validation-penalty-incorrect`,
`--validation-penalty-repetition` et `--validation-penalty-empty` sont à 1 par
défaut. Ce score reste évaluatif et ne crée pas d’apprentissage par renforcement.

Les résultats détaillés sont écrits dans `<out-dir>/validation_metrics.jsonl`
(ou dans `--output-model` lorsqu’il est fourni), publiés dans les métriques et
affichés dans Generated. `--validation-preview-items N` contrôle le nombre de
reconstructions affichées (défaut 2, de 0 à 8) ; le bilan reste présent même à
zéro. Les références restent repliables et complètes pour la fenêtre évaluée.

## Contexte et contenu du texte

Les nouveaux entraînements activent `contextual_encoding=true` et la version
3, sélectionnable avec `--text-architecture-version 3` (alias
`--text-context-version`). La version de topologie est sauvegardée sous
`text_context_version`. Les versions 1 et 2 conservent leur architecture
historique lors d'une reprise ; choisir une autre version exige un nouveau run.
L'encodeur conserve les positions et une attention bidirectionnelle,
indépendante du choix causal du décodeur. L'ordre des mots peut ainsi modifier
le latent, même lorsque le vocabulaire de deux descriptions est identique.

| Version | Chemin principal |
| --- | --- |
| 1 | Architecture historique, sans positions contextuelles ni tête de contenu |
| 2 | Encodeur positionnel, moyenne globale des états, projection vers le latent et décodeur dense |
| 3 | Encodeur positionnel, requêtes latentes apprises et décodeur à attention croisée sur le latent |

En version 3, `latent_tokens` désigne des vecteurs latents distincts de
`d_model` composantes. Des requêtes apprises lisent les états de l'encodeur
par `CrossAttention`, puis une projection partagée calcule `mu` et
`logvar` pour chaque token latent. La reconstruction ne dépend plus d'une
unique moyenne globale de `d_model` composantes.

Le décodeur possède une requête apprise pour chaque position de sortie. Ces
requêtes lisent `z` par attention croisée, puis des blocs de contexte et de
lecture du latent produisent les logits du vocabulaire. Le choix par défaut
`decoder_causal=false` permet une reconstruction parallèle ; l'entrée
du décodeur reste exclusivement le latent, sans accès direct aux embeddings
source ni aux tokens propres cibles.
Les requêtes latentes et les requêtes initiales du décodeur sont normalisées
avant leur attention croisée. Une normalisation finale précède également la
tête de vocabulaire ; ces étapes font partie de la topologie version 3.

```mermaid
flowchart LR
  I["Texte et positions<br/>seq_len × d_model"] --> E["Encodeur bidirectionnel"]
  E --> R["Requêtes latentes<br/>CrossAttention"]
  R --> M["mu et logvar<br/>latent_tokens × d_model"]
  M --> Z["z"]
  Z --> D["Requêtes de sortie<br/>CrossAttention et contexte"]
  D --> O["Logits<br/>seq_len × vocab_size"]
```

Le graphe conserve les noms `vae_text/mu`, `vae_text/logvar` et
`vae_text/reparam`, ainsi que l'ordre du pack de sortie. L'encodeur importé
par Lumen peut donc conserver ses tokens latents et leur projection. Le
décodeur autonome `vae_text_decode` utilise la même lecture de `z` lorsqu'il
est reconstruit avec la version 3.

Choisir `--text-architecture-version 3 --resume false` et un nouveau dossier
`checkpoint/vae_text_v3` pour adopter ce graphe. Reprendre un checkpoint
1 ou 2 conserve son graphe et ses poids ; ajouter une option de version ne
convertit pas l'ancien modèle.

Pendant l'entraînement, `--text-mask-ratio 0.15` remplace une partie des tokens
par le token inconnu, sans modifier les cibles de reconstruction ni les PAD.
Au moins un token non PAD reste visible. La corruption est déterminée par la
seed et l'étape d'optimisation ; elle n'est pas appliquée en inférence.
En version 3, `--text-mask-warmup-steps 1000` fait croître progressivement ce
ratio depuis zéro. `--posterior-warmup-steps 3000` utilise d'abord la moyenne
latente déterministe. `--posterior-noise-warmup-steps 1000` augmente ensuite
progressivement l'écart type de l'échantillonnage demandé, de zéro à sa valeur
complète ; le bruit ne passe donc pas brutalement de zéro à un.
Ces périodes permettent d'abord d'apprendre la reconstruction propre.
Un warmup de bruit nul active son écart type complet dès la fin de la période
déterministe. Mettre les deux warmups du posterior à zéro reproduit son
activation immédiate historique ; un warmup de masquage nul applique directement
le ratio demandé. Les valeurs sauvegardées sont reprises par défaut ; les modifier
explicitement change la trajectoire d'apprentissage.
`--content-weight 0.1` ajoute une cross-entropy sur la distribution des tokens
présents dans le texte propre, prédite directement depuis `mu`. Cet objectif
supervise le latent que Lumen consomme, sans dépendre des têtes auxiliaires.

Les anciennes têtes « semantic », « thematic » et « dialog » restent des
prédicteurs d'empreintes lexicales/bigrammes ; leurs noms ne prouvent pas une
compréhension sémantique. Elles sont désactivées par défaut sur les nouveaux
modèles. Dans les versions contextuelles, elles passent par la reconstruction
latente et ne lisent plus directement le texte cible. La capacité à reconstruire
des phrases et des relations d'ordre doit être mesurée sur des textes distincts.
Ces objectifs et ce graphe ne démontrent pas une capacité de raisonnement
général ni une connaissance du monde.

Les tips Viz identifient les embeddings, positions, blocs de contexte,
requêtes et tokens latents, lectures du latent dans le décodeur, `mu`,
log-variance, reconstruction et prédiction du vocabulaire. La vignette
« Texte / entrée et reconstruction » affiche le texte propre, l'entrée masquée,
la reconstruction et l'accord token par token (vert/rouge). L'aperçu est limité
à 128 tokens. Les logs exposent `contenu_ce`, `tokens_masqués` et `UNK_entrée`,
calculé sur l'entrée propre avant masquage. Les captures sont
transmises à Viz dès le premier pas, puis à la cadence `viz_taps_every_steps`
(ou `viz_every_steps`, sinon `log_every`). Le script réserve 64 vignettes par
défaut et privilégie les tips enregistrés ; `--viz-registered-tips-only false`
permet de capturer aussi les couches intermédiaires non enregistrées.

Pour un nouvel entraînement destiné à Lumen, ajouter ou conserver :

```bash
--contextual-encoding true --encoder-causal false \
--text-mask-ratio 0.15 --content-weight 0.1
```

La reprise garde la topologie du checkpoint. Pour bénéficier des positions et
de la tête de contenu avec un ancien modèle, démarrer dans un nouveau dossier
avec `--resume false`. Les anciens checkpoints restent sur leur graphe historique.

## Preuve d'apprentissage mesurée

Le contrôle natif `ModelTest.VAETextLearning` apprend une reconstruction réelle,
en comparant les IDs prédits aux tokens de contenu hors PAD/BOS/EOS. Les
phrases utilisent quatre noms et trois verbes, avec des changements de sujet,
d'objet et de relation. Trente phrases reçoivent des gradients ; six
combinaisons restent réservées à la validation. Cette validation sert également
à choisir l'arrêt : il s'agit d'un contrôle d'apprentissage, pas d'une estimation
indépendante de généralisation au français courant.

Mesure CPU du 19 novembre 2026 avec le tokenizer BPE gelé du dépôt
(`vocab_size=31005`), `seq_len=32`, `d_model=64`, une couche, quatre têtes et
huit tokens latents :

| Mesure | Résultat |
| --- | --- |
| Mode d'entraînement | CE, contenu 0,1, KL 0,001, masquage 10 %, posterior stochastique |
| Curriculum | Masquage et KL sur 1 000 étapes ; posterior déterministe 3 000 étapes, puis montée du bruit sur 1 000 |
| Mises à jour | 6 200, dont les 2 200 dernières avec bruit complet |
| Accuracy des tokens de contenu, entraînement / validation | 100 % / 100 % |
| CE moyenne de validation, initiale / finale | 10,340845 / 0,011927 |
| Rechargement dans un processus Lua neuf | Six phrases exactes ; différence de CE inférieure à 1e-6 |

La mesure d'inférence reconstruit depuis `mu`, comme la validation normale.
Par exemple, `le chat aide le lapin.` et `le chien aide le chat.` sont
reconstruits exactement. Les logits complets et le top-k natif concordent
après rechargement. Les requêtes latentes sont entraînables, et un autre test
vérifie que le décodeur ne reçoit les informations de l'encodeur que par `z`.

L'artefact local de contrôle, avec poids, moments AdamW, tokenizer,
phrases et rapports, est conservé sous
`checkpoint/vae_text_v3_reconstruction_proof/`. Son `README.md` donne les
commandes de reproduction. Il ne remplace pas un préentraînement général sur
le corpus de l'utilisateur et ne démontre pas un raisonnement général.

Le test CTest ordinaire utilise un petit vocabulaire pour rester rapide. Pour
reproduire le contrôle avec le tokenizer réel et le VAE complet :

```bash
MIMIR_DISABLE_ROCM=1 MIMIR_DISABLE_CUDA=1 \
MIMIR_DISABLE_OPENCL=1 MIMIR_DISABLE_VULKAN=1 \
MIMIR_RUNTIME_AUTOTUNE=0 OMP_NUM_THREADS=2 \
MIMIR_VAE_TEXT_LEARNING_TOKENIZER="$PWD/checkpoint/base_tokenizer/tokenizer.json" \
MIMIR_VAE_TEXT_LEARNING_VARIATIONAL=1 MIMIR_VAE_TEXT_LEARNING_EXACT=1 \
MIMIR_VAE_TEXT_LEARNING_REPORT_DIR=/tmp/vae_text_v3_new_probe \
./build/Tests/ModelTest.VAETextLearning
```

## Renforcement et corrélations annotées

`--reinforce-weight 0.05` active REINFORCE sur les tokens de reconstruction.
Chaque position hors PAD échantillonne une action selon ses logits : récompense
+1 si le token correspond à la référence, -1 sinon. La baseline est la récompense
attendue exacte `2*p(token_cible)-1`, traitée sans gradient. Le gradient de politique
est ajouté à la CE, au contenu et à la KL avant la même étape d'optimiseur.
Les métriques `reinforce_policy_loss` et `reinforce_reward` décrivent ce passage.
Zéro (défaut) désactive cette option. Ce signal récompense la reconstruction,
pas une compréhension conceptuelle non annotée.

Pour affiner les concepts et les thèmes, fournir des triplets humains séparés
entre `train` et `validation`, comme dans
`configs/vae_text_correlation_probes_fr.json`. Chaque objet contient `kind`
(`concept` ou `theme`), `anchor`, `positive` et `negative`, en texte naturel.
Inclure des paraphrases et des contre-exemples difficiles (inversion des rôles,
négation, changement de thème). Les exemples fournis sont pédagogiques et ne
constituent pas un benchmark sémantique.

```bash
./run_mimir.sh --lua scripts/lua/training/train_vae_texte.lua -- \
  --corpus /chemin/textes --base-tokenizer /chemin/tokenizer.json \
  --out-dir checkpoint/vae_text_correlations --resume false \
  --correlation-probes configs/vae_text_correlation_probes_fr.json \
  --correlation-weight 0.1 --correlation-margin 0.2 \
  --reinforce-weight 0.05 --validate-every-steps 100
```

À chaque étape, la perte contrastive supervisée sur `mu` vaut
`max(0, marge - cos(ancre, positif) + cos(ancre, négatif))`, moyennée sur
les triplets. Les trois branches transmettent leurs gradients à l'encodeur.
La reconstruction et la KL restent entraînées. Cette option exige `dropout=0`.
Les annotations doivent tenir dans `seq_len` et être reconnues par le tokenizer ;
les triplets dont deux textes deviennent identiques après tokenisation sont refusés.
Les ensembles train/validation ne peuvent pas partager de fenêtre tokenisée.
La séparation avec le corpus de reconstruction et les doublons sémantiques reste
à assurer lors de la préparation des données.

Le bilan `validation_metrics.jsonl` ajoute `correlation`, avec pour chaque
concept/thème les similarités positive/négative, la perte et `margin_satisfied`.
Ces évaluations ne modifient ni les poids ni les gradients. Elles suivent la
cadence de validation de reconstruction : fournir au moins deux fichiers texte
ou un split de validation indépendant. Sans annotations, aucune validation
conceptuelle ou thématique n'est inventée. Les annotations et coefficients sont
sérialisés dans la configuration du checkpoint.

## Prompt naturel et logits

`Mimir.Model.forward("Le chat dort sur le canapé.", false)` accepte directement
un prompt naturel pour `vae_text`. Le tokenizer du modèle reste gelé. Le résultat
contient uniquement les logits bruts, à plat, dans l'ordre position puis token :
`seq_len * vocab_size` valeurs. Les statistiques latentes restent disponibles par
l'ancienne interface à entrées nommées. Les prompts vides ou dépassant `seq_len`
sont refusés ; découper les textes longs en fenêtres.

```bash
./run_mimir.sh --lua scripts/lua/inferences/vae_text_logits.lua -- \
  --checkpoint checkpoint/vae_text_trained \
  --prompt "Le chat dort sur le canapé." --out /tmp/vae_text_logits.json
```

Pour exporter seulement les meilleurs tokens par position :

```bash
./run_mimir.sh --lua scripts/lua/inferences/vae_text_logits.lua -- \
  --checkpoint checkpoint/vae_text_trained --prompt "Le chat dort." \
  --top-k 5 --out /tmp/vae_text_top5.json
```

Le top-k est calculé nativement avant le transfert vers Lua : la sortie contient
`positions[].token_ids` (IDs zéro-basés) et `positions[].logits` (valeurs brutes),
ainsi que `reconstruction_ids` et `reconstruction`. Le mode complet reste le
défaut et ajoute la même reconstruction par argmax. Un cache LRU de tokenisation
limité à 32 prompts et 256 Kio évite les réencodages identiques dans un processus
persistant ; il est invalidé si le tokenizer ou `text_tokenization` change. Les logits ne sont pas
mis en cache et reflètent toujours les poids actuels. Les prompts trop longs
sont refusés dès qu'un token dépasse la fenêtre, sans construire leurs IDs entiers.

L'exporteur conserve ces sorties complètes et ajoute `reconstruction_active_ids`
et `reconstruction_active` pour les positions de contenu du prompt, hors
PAD/BOS/EOS. Le terminal affiche cette reconstruction active : les positions
complétées par PAD n'ont pas de cible supervisée et peuvent produire des tokens
arbitraires. Ce filtrage respecte le mode BPE ou words enregistré dans le checkpoint.

Il s'agit de logits de reconstruction du prompt fourni. Le VAE ne devient pas
un modèle de réponse conversationnelle ou de prédiction du prochain token.

## Décodage et sampling

Le script `scripts/lua/inferences/vae_text_logits.lua` réalise déjà le parcours
prompt → logits et reconstruit le texte par argmax. `--top-k N` réduit l'export
aux N meilleurs logits bruts par position ; ce réglage ne réalise pas un
tirage aléatoire et n'applique pas de température.

Le registre fournit aussi `vae_text_decode`, qui transforme un latent fourni
en logits de taille `seq_len × vocab_size`. Pour un sampler de latent externe,
appliquer la politique de sélection souhaitée puis décoder les IDs avec le
tokenizer du checkpoint. Inspecter les deux graphes avant de les composer :

```bash
./bin/mimir --lua scripts/lua/tools/inspect_architectures.lua -- \
  --list vae_text --params --layers

./bin/mimir --lua scripts/lua/tools/inspect_architectures.lua -- \
  --list vae_text_decode --params --layers
```

## Conditionnement textuel de Lumen

Préparer un dossier de fichiers `.txt` contenant des phrases, descriptions et paragraphes
naturels correspondant au domaine visuel ciblé. Les annotations techniques ne remplacent
pas ce corpus. Chaque passage reconstruit ses propres tokens ; pour les longs fichiers,
le mode `all` parcourt les fenêtres successives ; le mode historique `sample`
tire une fenêtre de `seq_len` tokens à chaque visite. Aucun corpus n'est téléchargé automatiquement.

```bash
./run_mimir.sh --lua scripts/lua/training/train_vae_texte.lua -- \
  --context-dir /chemin/contextes_naturels \
  --out-dir checkpoint/vae_text_trained \
  --base-tokenizer checkpoint/base_tokenizer/tokenizer.json \
  --seq-len 256 --d-model 256 --latent-tokens 32 --epochs 5

./run_mimir.sh --lua scripts/lua/training/train_lumen_diffusion.lua -- \
  --dataset /chemin/images_et_captions \
  --vae-checkpoint checkpoint/vae_conv_trained \
  --text-vae-checkpoint checkpoint/vae_text_trained \
  --out checkpoints/lumen_diffusion --epochs 10
```

Le tokenizer du VAEText est conservé sans ajout de vocabulaire par Lumen.
Son mode `text_tokenization` est importé comme `text_vae_tokenization` : les
captions, les prompts et les limites d'annotations utilisent le même encodage
BPE ou par mots que l'encodeur entraîné. Les checkpoints sans ce champ
conservent l'encodage historique par mots.
L'encodeur et sa projection `mu` sont gelés ; les tokens latents déterministes
alimentent une projection entraînable puis les attentions croisées du DiT.
Les poids importés sont inclus dans les checkpoints Lumen.
La longueur de texte est celle du VAEText : les prompts plus longs sont tronqués.
Conserver les checkpoints sources pour reconstruire le modèle, comme pour le VAE image.
La reprise d'un ancien Lumen conserve son encodeur historique ; pour un nouvel
entraînement avec cet encodeur, utiliser explicitement `--text-conditioning transformer`.
En mode historique `sample`, `--natural-context-windows false` rétablit la
sélection du début des textes du VAEText.

Lumen peut également être conditionné par l'encodeur T5 natif. Les deux
encodeurs externes sont mutuellement exclusifs ; voir le
[guide T5 pour Lumen](16-T5.md#conditionnement-de-lumen) pour le workflow
T5 et ses limites.

## Journal CSV des métriques

Utiliser un chemin de fichier explicite, par exemple :

```bash
--csv-path checkpoint/vae_text/loss_history.csv
```

Si le moniteur reçoit un dossier existant (ou un chemin terminé par `/`),
il utilise automatiquement `loss_history.csv` dans ce dossier. L'historique
existant est relu et les nouvelles mesures y sont ajoutées.

## Compat checkpoint

Tout sampler externe doit lire la configuration du checkpoint et refuser les
overrides incompatibles de `seq_len`, `vocab_size`, `d_model`, `latent_tokens` ou
tokenizer, ainsi que de `text_tokenization`.
C’est volontaire : changer `seq_len` après entraînement casse souvent les shapes.

## Visualisation

La carte PROMPT de la Viz affiche la fenêtre propre de tokens utilisée dans le
passage courant, décodée sans BOS/EOS/PAD, plutôt que le fichier source entier.
Les IDs affichés et les tips conservent les informations du passage et de son
masquage. Cela évite de transférer les shards de centaines de Mo vers le rendu
interactif. Les cartes texte conservent leur mise en lignes entre les images et
ne dessinent que les lignes visibles ; leur contenu reste accessible au scroll.

Le rendu commun à toutes les architectures construit au plus 64 lignes par
carte et par rafraîchissement, puis poursuit aux rafraîchissements suivants.
Cela concerne aussi les références et détails de Generated, sans couper le
texte. Les sorties scalaires et vectorielles disposent d’un aperçu de tenseur ;
les convolutions 1D, 3D et 4D participent également aux captures génériques.
La vue du graphe se recentre sur un nœud si sa zone visible est vide, y compris
pour les grands graphes ramifiés.
Le test `VizTest.ArchitectureRegistry` parcourt le registre effectif, y compris
les architectures MPK, et vérifie le rendu de leurs graphes sans allouer leurs
poids. Ce contrôle de présentation ne remplace pas un entraînement de chaque
architecture ni les validations propres aux moteurs graphiques et matériels.

## Étapes suivantes

- [Page précédente : Scripts et outils Lua](10-Examples.md)
- [Index de la documentation](../00-INDEX.md)
- [Page suivante : Tutoriel : Transformer causal (GPT-style)](12-Transformer-GPT.md)
