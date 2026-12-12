# Mímir · Try's Material Icons

48 icônes SVG originales sur une grille 24 × 24, conçues pour l'explorateur à
16 px et inspirées de `rafapaulin.try-material-icon-theme` : 18 icônes de
fichiers et 15 dossiers, chacun avec ses variantes fermée et ouverte.
Le « M » vert reprend la marque Mímir. Les couleurs distinguent architectures,
poids, datasets, tokenizer/BPE, checkpoints, tampons, entraînement, inférence,
validation, runtimes et Viz. Les SVG ont un fond transparent, sans police externe.

Voir [la planche](preview.svg) et le dossier [icons](icons).

## Installer dans VS Code

Le pack installable conserve les icônes et associations de votre thème Material
actuellement installé et y ajoute celles de Mímir. Il ne modifie ni l'extension
Material d'origine ni les paramètres de l'éditeur. Une sélection de thème
reste nécessaire après installation :

```bash
python3 ide/vscode-mimir-icons/build_theme.py
code --install-extension ide/vscode-mimir-icons/dist/mimir-material-icons-1.0.2.vsix --force
```

Dans la palette (`Ctrl+Maj+P`), ouvrir **Préférences : Thème d'icônes de fichiers**
et sélectionner **Mímir · Try's Material Icons**. Revenir au thème Material
précédent annule ce choix. Aucun code d'extension ne s'exécute : le pack contient
uniquement un manifeste, un thème JSON et des ressources SVG.

Le générateur utilise en priorité l'installation locale
`rafapaulin.try-material-icon-theme`, puis `pkief.material-icon-theme`.
`--base-extension /chemin/extension` permet une autre installation.
L'installation Material fournit les icônes générales C++, Python, Lua, Git, etc.
Elles sont recopiées dans le VSIX avec leur licence, afin que le pack reste
autonome. Le fichier `NOTICE.json` du package précise leur provenance et version.
Le pack n'est pas publié sur une marketplace et n'est pas affilié à Material.

## Associations Mímir

| Élément | Icône |
| --- | --- |
| `*.mpk`, `architecture.json`, `_archi/` | Graphe violet |
| `*.mpk.bin` | Architecture avec éclair |
| `*.debug.json` (insensible à la casse) | Accolades JSON bleues et débogage orange |
| Scripts `train*.*` | Courbe d'apprentissage rouge |
| Scripts `generate*.*` | Lecture bleue |
| `rawfolder/`, `raw_folder/`, `raw-folder/`, `final/`, `manifest.json` | Archive RawFolder ambrée |
| `*.safetensors`, `weights.safetensors`, `exports/` | Grille de tenseurs cyan |
| `checkpoint/`, `checkpoints/`, `model.safetensors` | Sauvegarde verte |
| `dataset/`, `datasets/`, `corpus/`, `dataset.index.json` | Données et index turquoise |
| `tokenizer/`, `tokenizer.json`, `tokenizer.model` | Pièces de tokens jaunes |
| `merges.txt`, `*.bpe` | Fusion orange |
| `*.buffer`, `.mimir-spill/`, journaux de comptages | Reprise corail |
| `training/`, `train/`, `pretraining/` | Courbe d'apprentissage rouge |
| `inferences/`, `inference/` | Lecture bleue |
| `validation/`, `evaluation/` | Bouclier avec validation |
| `Models/`, `mimir-model-hub/` | Réseau vert |
| `runtimes/`, `cpu/`, `cuda/`, `vulkan/`, `opencl/`, `rocm/`, `fpga/` | Puce indigo |
| `viz/` | Écran violet |
| `snapshots/` | Sauvegarde gris bleu |
| Racine `tensor-2` ou `mimir` | Dossier avec marque Mímir |

Les associations VS Code par nom s'appliquent à tous les dossiers/fichiers du
même nom dans les espaces de travail utilisant ce thème. Les langues et les
autres noms conservent leur association Material. Les variantes claires et à
contraste élevé reçoivent également les associations Mímir.

RawFolder est un dossier contenant notamment `manifest.json`, `model/` et
`tensors/`, pas une extension obligatoire. Un thème d'icônes VS Code associe
les icônes aux noms et suffixes ; il ne peut pas détecter un RawFolder par son
contenu. Les noms usuels ci-dessus sont reconnus. Pour un autre nom de dossier,
le constructeur inspecte aussi les répertoires `checkpoint`, `checkpoints`,
`exports` et `snapshots` du projet (quatre niveaux, sans parcourir les tenseurs).
Il reconnaît les manifestes `format=mimir_raw_checkpoint` et ajoute les noms
réels des dossiers, par exemple `step_00010000` ou `epoch_0001`. Ces noms sont
figés dans le pack : reconstruire le VSIX pour couvrir de nouveaux noms.
`--rawfolder-root /chemin/checkpoints` permet d'autres emplacements (répétable).
On peut aussi ajouter un nom à `FOLDERS['rawfolder']` dans `build_theme.py`.
Les exports `nom.Debug.json` sont reconnus par le suffixe composé
`debug.json`, insensible à la casse, sans changer l'icône de tous les JSON.
Les anciens alias `.debugjson` et `.debug_json` ne sont plus associés à DebugJSON.

Les motifs de scripts sont `train*.*` et `generate*.*`, par exemple
`train_vae.lua`, `training.py` et `generate_image.lua`. Les anciens cas particuliers
`causal_lm_generate.lua` et `imported_llama_forward.lua` ne sont plus ciblés :
leur nom ne commence pas par `generate`. La règle `.debug.json` reste prioritaire
pour un nom tel que `train_model.debug.json`.

Le format natif des thèmes VS Code n'accepte pas les globs dans `fileNames`.
Le constructeur développe donc ces motifs en noms exacts à partir des sources
du projet, sans parcourir les dépendances, builds ou corpus. Reconstruire et
réinstaller le pack pour de nouveaux noms. `--script-root /chemin/sources`
permet d'autres arbres à inspecter (répétable). Les règles ne changent pas le
langage associé au fichier ni sa coloration syntaxique.

## Modifier / régénérer

```bash
python3 ide/vscode-mimir-icons/generate_icons.py
python3 ide/vscode-mimir-icons/build_theme.py
rsvg-convert ide/vscode-mimir-icons/preview.svg -o ide/vscode-mimir-icons/preview.png
```

Les glyphes et la planche sont générés par `generate_icons.py`. Les associations
sont dans `build_theme.py`. Les ressources Mímir suivent la GPL-2.0-only du dépôt,
recopiée dans le VSIX sous `LICENSE.mimir.txt`, avec la notice du projet dans
`COPYRIGHT.mimir.txt`. La licence du thème d'origine
est conservée séparément sous `LICENSE.material.txt`.

Format : [VS Code — File Icon Theme](https://code.visualstudio.com/api/extension-guides/file-icon-theme).

