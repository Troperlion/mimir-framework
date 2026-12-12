# Convertir un Llama externe en modèle natif Mímir

Le convertisseur est un outil **Lua**, exécuté par Mímir. Il lit une configuration
Hugging Face et des poids SafeTensors locaux. Il ne charge aucun code distant,
ne dépend pas de Python/PyTorch/TensorFlow et ne lit pas de fichiers pickle.

Un MPK décrit uniquement l'architecture. Les valeurs des poids restent dans un
**autre fichier**, `weights.safetensors`. Le format SafeTensors stocke des
tenseurs ; leur présence ne suffit pas à retrouver les opérations du modèle.
L'adaptateur doit connaître la configuration et les conventions de calcul.
Voir les [spécifications SafeTensors](https://github.com/huggingface/safetensors#format)
et l'[implémentation de référence Llama](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py).

## Conversion

Compiler d'abord le binaire courant, notamment pour prendre en charge les têtes
de sortie Llama indépendantes des embeddings :

```bash
cmake --build build --target mimir -j3

./run_mimir.sh --lua scripts/lua/tools/convert_external_safetensors.lua -- \
  --in /chemin/llama-hf --inspect-only

./run_mimir.sh --lua scripts/lua/tools/convert_external_safetensors.lua -- \
  --in /chemin/llama-hf --out exports/llama --seq-len 128 --compile
```

Le dossier source doit contenir `config.json` et `model.safetensors`, ou
`model.safetensors.index.json` avec les shards correspondants. `--in` accepte
aussi directement le fichier de poids ou son index ; `--config` permet alors
de fournir la configuration ailleurs. Le téléchargement et l'acceptation de la
licence du modèle restent à effectuer séparément.

La destination doit être un **nouveau dossier**. Les sources ne sont pas
modifiées. L'outil vérifie les tenseurs avant l'écriture, travaille dans un
dossier temporaire voisin puis publie le résultat seulement après succès.
Une progression en pourcentage et en octets accompagne la copie.
Ne pas modifier les fichiers source pendant la conversion.

Les fichiers produits sont :

| Fichier | Contenu |
| --- | --- |
| `architecture.mpk` | Configuration et graphe natifs, sans valeurs de poids |
| `architecture.mpk.bin` | MPK compilé facultatif, également sans poids |
| `weights.safetensors` | Blocs de paramètres natifs, distincts du MPK |
| `source-config.json` | Configuration HF d'origine |
| `report.json` | Correspondances des tenseurs, transformations et vérifications |
| `original-*` | Fichiers du tokenizer et de génération présents, copiés sans modification |

`--inspect-only` vérifie la configuration, les en-têtes et le mapping sans
écrire de résultat ni allouer le modèle. Pour une tête liée présente en double,
il compare aussi les octets des deux tenseurs. `--validate-native` ajoute le
chargement strict des poids dans le modèle natif ; cela nécessite assez de RAM
pour le **modèle complet en FP32**. Cette vérification prouve le chargement,
elle ne compare pas à elle seule les prédictions au modèle source.

## Compatibilité de cette première version

| Source | Prise en charge |
| --- | --- |
| HF `model_type=llama`, `LlamaForCausalLM`, poids de disposition PyTorch | Oui, avec les restrictions ci-dessous |
| F32, F16, BF16, F64 | Octets conservés pendant la conversion ; lecture native en FP32 |
| Attention multi-têtes et GQA | Oui |
| Embeddings et tête de sortie liés ou indépendants | Oui |
| RoPE complet, non redimensionné, activation SiLU, RMSNorm | Oui |
| RoPE redimensionné (notamment Llama 3 avec scaling), RoPE partiel | Refus explicite |
| Quantification, biais d'attention/MLP, fenêtre glissante, `head_dim` personnalisé | Refus explicite |
| Stable Diffusion complet, graphes TensorFlow/ONNX, autres familles LLM | Adaptateurs non implémentés ; aucune compatibilité annoncée |

Le runtime calcule en FP32, y compris lorsque la source utilise F16/BF16/F64.
Il ne promet donc pas une égalité bit à bit avec l'exécution source dans une
autre précision. Les configurations demandant du code de modèle personnalisé
(`auto_map`) sont refusées.

Le mapping contrôle les noms **et les formes**. Les tenseurs inconnus sont
refusés, y compris les anciens buffers RoPE sérialisés : ils ne sont pas ignorés.
Un bloc d'attention natif regroupe Q, K, V et O ; ces quatre tenseurs doivent
avoir le même dtype. Les lignes de Q et K sont réordonnées pour passer du RoPE
HF par demi-vecteurs au RoPE natif par paires adjacentes. Les autres matrices
conservent leur disposition de sortie × entrée. Si une configuration déclare
une tête liée et fournit aussi `lm_head.weight`, ses octets doivent être
identiques à ceux des embeddings.

Les adaptations natives ajoutent `tie_word_embeddings` à `causal_lm` et
complètent les paramètres de graphe exportés vers MPK. La valeur par défaut
reste `true` pour les modèles Mímir existants. L'import HF utilise la valeur
source, `false` par défaut chez Llama. Le graphe importé désactive les extensions
Mímir de convolution locale et de projection latente.

## Exécuter avec les identifiants du tokenizer d'origine

`--ids-json` désigne un **fichier à créer**, pas un fichier livré avec le modèle.
Il ne faut pas y passer `tokenizer_config.json` : celui-ci décrit le tokenizer,
pas le prompt. Pour Llama 2 avec `tokenizer.model`, l'outil suivant crée les IDs :

```bash
.venv/bin/python -m pip install sentencepiece
./run_mimir.sh --lua scripts/lua/tools/encode_sentencepiece_prompt.lua -- \
  --tokenizer-model exports/llama/original-tokenizer.model \
  --prompt "Bonjour, présente-toi en quelques phrases." \
  --out exports/llama/prompt_ids.json
```

Ce petit outil Lua appelle Python/SentencePiece uniquement pour la tokenisation
d'origine, sans PyTorch ni exécution du modèle externe. Le convertisseur et
l'inférence Mímir n'ont pas cette dépendance. `--python` sélectionne l'interpréteur.
Le BOS est ajouté par défaut, pas le EOS, conformément à la configuration
Llama 2 usuelle ; utiliser `--no-add-bos` ou `--add-eos` si la configuration du
modèle l'exige. `--prompt-file` accepte un texte UTF-8 à la place de `--prompt`.
L'outil ne fabrique aucun template de chat et ne gère pas les tokens ajoutés
hors du modèle SentencePiece. Pour ces cas, employer le tokenizer HF complet.

Le tokenizer HF n'est **pas converti** en tokenizer Mímir. Ne pas réapprendre un
BPE ni réindexer le vocabulaire : cela romprait la correspondance entre tokens
et poids. Les fichiers `original-*` sont des ressources d'origine, pas des
assets tokenizer natifs prêts à charger.

Le script de vérification accepte une liste JSON d'identifiants générés par le
tokenizer d'origine, avec son traitement BOS/EOS approprié. Par exemple,
`prompt_ids.json` contient `[1, 15043, 29892]`, uniquement si ces IDs existent
dans le vocabulaire du modèle choisi :

```bash
./run_mimir.sh --lua scripts/lua/inferences/imported_llama_forward.lua -- \
  --architecture exports/llama/architecture.mpk \
  --weights exports/llama/weights.safetensors \
  --ids-json prompt_ids.json --out logits.json --max-new-tokens 8
```

La sortie contient les IDs du prompt, les nouveaux IDs obtenus par choix du
logit maximal, tous les IDs et les logits de la dernière passe. Il faut utiliser
le tokenizer d'origine pour décoder les IDs en texte. `--eos-id` permet un arrêt
sur un token particulier. `logits_input_length` indique la longueur de l'entrée
effectivement évaluée pour ces logits, notamment lors d'un arrêt sur EOS.
Le script recalcule le contexte à chaque pas, sans
cache KV, jusqu'à la fenêtre native `--seq-len` définie à la conversion.
Il couvre une séquence sans padding ni masque externe, avec des positions
consécutives commençant à zéro ; il ne fournit pas une interface de chat HF.

## Vérifier la conversion

```bash
python3 scripts/python/tests/test_external_llama_conversion.py
```

Python sert uniquement au test : génération de petites fixtures déterministes,
calcul scalaire indépendant de Llama et comparaison aux logits natifs.
Le test couvre le RoPE sur plusieurs positions, GQA, une ligne d'embedding PAD
non nulle, les têtes liées et indépendantes, les shards, F16/BF16 et les deux
formes du MPK. Il vérifie aussi les octets des poids transformés et les refus
des configurations non prises en charge. Cela ne constitue pas une validation
d'un grand modèle préentraîné ou d'un pipeline Stable Diffusion réel.
