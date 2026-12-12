# Inférence native des modèles en Lua

Les scripts de ce dossier se trouvent dans `scripts/lua/inferences/`. Exécuter
les commandes depuis la racine du dépôt avec un binaire `./bin/mimir` déjà
compilé. Les modules partagés sont dans `scripts/lua/modules/` ; voir
l'[organisation des scripts](../../README.md).

Les commandes et configurations personnelles doivent utiliser ces nouveaux
chemins ; aucun wrapper de compatibilité ne conserve les anciens points
d'entrée.

Les chemins ci-dessous sont des exemples à remplacer par vos checkpoints.
Les scripts Lumen et VAEConv proposent `--help` ou `-h` sans charger de modèle.
Les arguments requis de VAEText sont indiqués dans la section correspondante.

| Script | Usage |
| --- | --- |
| [causal_lm_generate.lua](causal_lm_generate.lua) | Génération et chat avec un modèle causal natif |
| [imported_llama_forward.lua](imported_llama_forward.lua) | Forward ou génération d'IDs avec un Llama importé |
| [vae_text_logits.lua](vae_text_logits.lua) | Reconstruction d'un prompt et export des logits VAEText |
| [lumen_text2img_generate.lua](lumen_text2img_generate.lua) | Génération d'image conditionnée par du texte |
| [infer_vae_conv_generate.lua](infer_vae_conv_generate.lua) | Encodage et décodage VAEConv |
| [generate_edit_vae_conv.lua](generate_edit_vae_conv.lua) | Édition d'image avec Viz ou en mode headless |
| [generate_detect_medical_anomalies.lua](generate_detect_medical_anomalies.lua) | Inférence du détecteur médical |

## Llama importé : passe native et génération d'IDs

L'outil Lua `scripts/lua/tools/convert_external_safetensors.lua` produit une
architecture MPK et des poids SafeTensors séparés depuis un Llama HF compatible.
`imported_llama_forward.lua` permet ensuite une passe native ou une génération
gloutonne avec les **IDs du tokenizer d'origine** :

```sh
./bin/mimir --lua scripts/lua/inferences/imported_llama_forward.lua -- \
  --architecture exports/llama/architecture.mpk \
  --weights exports/llama/weights.safetensors \
  --ids-json prompt_ids.json --out logits.json --max-new-tokens 8
```

La sortie JSON contient les logits et les IDs ; le décodage en texte nécessite
le tokenizer HF d'origine. Voir le [guide d'import](../../../docs/02-User-Guide/16-Import-External-Llama.md)
pour les restrictions de cette première version.

## VAEText : prompt naturel vers logits de reconstruction

```sh
./bin/mimir --lua scripts/lua/inferences/vae_text_logits.lua -- \
  --checkpoint checkpoint/vae_text_windows/final \
  --prompt "Le chat dort sur le canapé." \
  --top-k 5 --out /tmp/vae_text_top5.json --no-viz
```

Le script charge l'architecture et le tokenizer d'un checkpoint RawFolder.
`--checkpoint`, `--prompt` et `--out` sont requis. Le prompt doit tenir dans
`seq_len`, avec les tokens de début et de fin ajoutés par le tokenizer.
Il s'agit d'une reconstruction du prompt, sans génération autorégressive.

Sans `--top-k`, l'export `position_major` contient la liste aplatie `logits`
de taille `seq_len * vocab_size`. `--top-k N` demande un entier de 1 à
`vocab_size` et sélectionne les meilleurs logits dans le code natif, avant le
transfert vers Lua. L'export `position_major_top_k` contient alors
`positions[].token_ids` (IDs zéro-basés) et `positions[].logits` (valeurs brutes).
Les deux formats incluent `reconstruction_ids` et `reconstruction`, obtenus par
argmax avec le tokenizer du checkpoint.

Pour un processus d'inférence persistant, VAEText garde un cache LRU des IDs
de prompts (32 entrées, 256 Kio maximum), invalidé si le tokenizer change.
Les logits sont toujours recalculés. Voir le
[guide VAEText](../../../docs/02-User-Guide/11-VAEText.md#prompt-naturel-et-logits)
pour les options d'entraînement, le parcours des fenêtres et la reprise.

## Lumen : texte vers image

L'entraînement correspondant se trouve dans
`scripts/lua/training/train_lumen_diffusion.lua`. L'aide des deux points
d'entrée utilise les nouveaux chemins :

```sh
./bin/mimir --lua scripts/lua/training/train_lumen_diffusion.lua -- --help
./bin/mimir --lua scripts/lua/inferences/lumen_text2img_generate.lua -- --help
```

Pour générer depuis un checkpoint existant :

```sh
./bin/mimir --lua scripts/lua/inferences/lumen_text2img_generate.lua -- \
  --checkpoint checkpoints/lumen_diffusion \
  --vae-checkpoint checkpoint/mon_vae \
  --prompt "un paysage de montagne au lever du soleil" \
  --seed 1337 --steps 30 --guidance 5 --out outputs/lumen.ppm
```

Le checkpoint Lumen doit être au format `raw_folder`. Le script récupère son
`model_config` et son `tokenizer/tokenizer.json`. Le vocabulaire est utilisé tel
quel, sans apprentissage pendant l'inférence. `--tokenizer` permet de préciser
le fichier correspondant à l'entraînement si celui-ci a été déplacé.
Le VAEConv utilisé doit correspondre à celui de l'entraînement ; son chemin
sauvegardé est utilisé si `--vae-checkpoint` est omis. Les options qui changent
la configuration du modèle entraîné sont refusées.

Sans checkpoint Lumen, `--allow-untrained` autorise un débruiteur aléatoire
pour vérifier le parcours technique ; il faut aussi fournir une échelle latente
positive avec `--vae-scale`. Sa sortie ne valide pas la qualité du modèle.

## VAEConv : image vers latent, puis latent vers image

```sh
./bin/mimir --lua scripts/lua/inferences/infer_vae_conv_generate.lua -- \
  --encode --checkpoint checkpoint/mon_vae \
  --input image.ppm --output outputs/image.raw

./bin/mimir --lua scripts/lua/inferences/infer_vae_conv_generate.lua -- \
  --decode --checkpoint checkpoint/mon_vae \
  --input outputs/image.raw --output outputs/reconstruction.ppm
```

L'entrée image est un PPM RGB P3 ou P6, avec une profondeur maximale de 8 bits.
Elle est redimensionnée aux dimensions du checkpoint, sauf avec `--no-resize`.
L'encodage écrit la moyenne latente `mu` en float32 little-endian, ordre CHW,
sans en-tête. Le décodage exige exactement `latent_w × latent_h × latent_c × 4`
octets et produit un PPM RGB. Utiliser le même checkpoint pour les deux étapes.
Le décodeur autonome ne dispose pas des connexions de saut provenant de l'image
encodée ; elles sont remplacées par des zéros lorsque le modèle en utilise.

Avec `raw_folder`, les dimensions et la configuration proviennent du checkpoint,
et la normalisation du décodeur est déduite des couches sérialisées pour les
anciens checkpoints. Le chargement du décodeur est partiel : les poids de
l'encodeur présents dans le checkpoint complet ne sont pas utilisés.
Un SafeTensors natif contenant `model/architecture_json` fournit aussi la
configuration au script. Pour un ancien export sans ces métadonnées,
`--config chemin/config.json` doit fournir la configuration correspondante.

Le résolveur de checkpoints accepte aussi un dossier parent de run contenant
des sous-dossiers `epoch_*`, `step_*` ou `final`, puis choisit un candidat selon
la progression sauvegardée.

## VAEConv : édition interactive d'image

```sh
./bin/mimir --lua scripts/lua/inferences/generate_edit_vae_conv.lua -- \
  --checkpoint checkpoint/mon_vae \
  --input photo.ppm --output outputs/edition.ppm
```

Compiler un backend Viz actif (`SFML`, `QT`, `GTK` ou `WEB`). L'éditeur affiche
la source et le résultat, avec des boutons pour décaler un canal latent,
mélanger avec la source, réinitialiser et enregistrer. **H** présente l'aide et
le backend utilisé. Le checkpoint doit être au format `raw_folder` ; les images
peuvent être en PNG/JPEG/BMP ou PPM RGB, avec export en PPM. Avec `--headless`, le script calcule et enregistre une fois :
`--strength 0.2 --channel 1 --mix 0.8` règle l'édition sans interface.

Le module `scripts/lua/modules/viz_ui.lua` permet de réutiliser les callbacks dans
un autre script. Voir [l'API Viz](../../../docs/03-API-Reference/15-Viz-Htop.md#scènes-et-événements-pilotés-en-lua)
pour les panneaux, boutons et événements disponibles.
