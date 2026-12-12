# Générer un rapport et savoir ce qu'il démontre

Ce tutoriel produit un rapport HTML, Markdown et texte à partir d'un petit
entraînement Mímir natif. Vous apprenez ensuite à lire les courbes, le graphe,
les tenseurs et l'état de l'optimiseur, puis à vérifier les fichiers qui les
alimentent. Les données synthétiques permettent de suivre toutes les étapes
sans télécharger ni parcourir un dataset.

## Sur cette page

- [Débutant : créer une expérience de huit pas](#débutant--créer-une-expérience-de-huit-pas)
- [Générer les trois formats du rapport](#générer-les-trois-formats-du-rapport)
- [Lire les courbes et la validation](#lire-les-courbes-et-la-validation)
- [Intermédiaire : inspecter le modèle et son checkpoint](#intermédiaire--inspecter-le-modèle-et-son-checkpoint)
- [Avancé : vérifier les artefacts et leur provenance](#avancé--vérifier-les-artefacts-et-leur-provenance)
- [Expert : exporter pendant un entraînement](#expert--exporter-pendant-un-entraînement)
- [Diagnostiquer un rapport incomplet](#diagnostiquer-un-rapport-incomplet)

## Débutant : créer une expérience de huit pas

Les commandes partent de la racine du dépôt. Un exécutable Mímir avec le bridge
Lua doit être compilé ; utilisez le lanceur `./run_mimir.sh` pour retrouver
l'environnement du projet. Les sorties de cet atelier vont dans un répertoire
temporaire neuf. Le script ne lit aucun dataset existant.

```bash
export MIMIR_REPORT_DIR="$(mktemp -d /tmp/mimir-rapport.XXXXXX)"
cat > "$MIMIR_REPORT_DIR/mini.lua" <<'LUA'
local dir = assert(os.getenv("MIMIR_REPORT_DIR"), "MIMIR_REPORT_DIR absent")
assert(Mimir.Model.create("basic_mlp", {
    input_dim=4, hidden_dim=8, output_dim=3, hidden_layers=1,
    dropout=0, dtype="float32", optimizer="sgd", recon_loss="mse",
}))
assert(Mimir.Model.set_hardware(false))
assert(Mimir.Model.allocate_params())
assert(Mimir.Model.init_weights("xavier", 51))
local input, target = {0.2,-0.1,0.7,0}, {0.3,-0.2,0.1}
local csv = assert(io.open(dir .. "/metrics.csv", "w"))
csv:write("step,opt_step,loss,mse,lr,val_step,val_loss,val_mse\n")
local function mse(output, expected)
    local sum = 0
    for i=1,#expected do sum = sum + (output[i]-expected[i])^2 end
    return sum/#expected
end
for step=1,8 do
    assert(Mimir.Model.zero_grads())
    local output = assert(Mimir.Model.forward(input, true))
    local loss, gradient = mse(output, target), {}
    for i=1,#target do gradient[i] = 2*(output[i]-target[i])/#target end
    assert(Mimir.Model.backward(gradient))
    assert(Mimir.Model.optimizer_step(0.01, "sgd"))
    csv:write(string.format("%d,%d,%.9g,%.9g,0.01,,,\n",
                            step, step, loss, loss))
    if step % 4 == 0 then
        -- Exemple distinct, jamais donné à backward : notre mini-holdout.
        local check = assert(Mimir.Model.forward({0.1,0.2,0.6,0.1}, false))
        local val = mse(check, {0.25,-0.1,0.15})
        csv:write(string.format("%d,%d,,,0.01,%d,%.9g,%.9g\n",
                                step, step, step, val, val))
    end
end
csv:close()
assert(Mimir.Serialization.save(dir .. "/final", "raw_folder", {
    save_optimizer=true, save_tokenizer=false, save_encoder=false,
}))
print("TUTORIAL_REPORT_CHECKPOINT_OK steps=8")
LUA
OMP_NUM_THREADS=1 ./run_mimir.sh --lua "$MIMIR_REPORT_DIR/mini.lua"
```

Vous devez obtenir `TUTORIAL_REPORT_CHECKPOINT_OK steps=8`, quatre couches et
67 paramètres. Huit forwards d'entraînement alimentent huit backward et huit
pas SGD. Les évaluations aux pas 4 et 8 utilisent `training=false` et ne
mettent pas à jour l'optimiseur.

Le CSV est volontairement écrit par cet atelier pour rendre chaque ligne
lisible. Dans un entraînement habituel, `AsyncMonitor` produit le CSV commun :
voir [Modifier HTOP et Viz](21-Tuto-Modifier-HTOP-Viz.md). Ne faites pas écrire
deux producteurs aux schémas différents dans le même fichier.

```text
$MIMIR_REPORT_DIR/
├── mini.lua
├── metrics.csv
└── final/
    ├── manifest.json
    ├── model/
    │   ├── architecture.json
    │   └── training.json
    └── tensors/basic_mlp/
        ├── fc1_weights.bin
        ├── fc1_weights.json
        ├── out_weights.bin
        └── out_weights.json
```

`final` est le checkpoint de reprise, au format RawFolder. Le CSV est
l'historique de l'expérience. Aucun de ces fichiers n'est encore un rapport.

## Générer les trois formats du rapport

Vérifiez les options dans les aides locales si vous travaillez sur une autre
révision :

```bash
./run_mimir.sh --lua scripts/lua/tools/show-graph.lua --help
./run_mimir.sh --lua scripts/lua/tools/analyze_model.lua -- --help-script
```

`show-graph.lua` possède son propre parseur : placez ses options **directement
après le chemin du script**, sans séparateur `--` isolé. `analyze_model.lua`
utilise le parseur commun et accepte le séparateur, comme les autres exemples
Lua de la documentation.

```bash
OMP_NUM_THREADS=1 ./run_mimir.sh --lua scripts/lua/tools/show-graph.lua \
  --csv "$MIMIR_REPORT_DIR/metrics.csv" \
  --checkpoint "$MIMIR_REPORT_DIR/final" \
  --model basic_mlp --optimizer sgd --recon-loss mse \
  --validate-holdout true --validate-holdout-items 1 \
  --strict-context --no-interactive \
  --out "$MIMIR_REPORT_DIR/rapport.html" \
  --out-text "$MIMIR_REPORT_DIR/rapport.{md,txt}"
```

Les accolades sont entre guillemets : le script développe lui-même
`rapport.{md,txt}` en deux sorties. Le journal annonce **8 steps
d'entraînement, 2 lignes val exclues**. Les nouveaux fichiers sont :

| Fichier | Usage |
| --- | --- |
| `rapport.html` | Courbes interactives, tableaux, inspection JSONDEBUG et six vues 3D |
| `rapport.md` | Texte, tableaux et graphes SVG intégrés pour un lecteur Markdown compatible |
| `rapport.txt` | Lecture dans un terminal, tableaux et résumés sans rendu graphique |
| `rapport.html.debug.json` | Snapshot d'inspection extrait du checkpoint sélectionné |

`--strict-context` empêche le recours à un checkpoint global ou aux préférences
UI. Nous fournissons aussi explicitement le CSV, le checkpoint et les labels.
Cette option ne prouve pas qu'un CSV et un checkpoint proviennent du même run :
c'est à vous de sélectionner la bonne paire et de comparer leurs pas.
`--validate-holdout` décrit le protocole ; cette option ne lance aucune évaluation.
Les deux mesures de validation ont été calculées dans `mini.lua`.

Pour ouvrir le résultat sous Linux :

```bash
xdg-open "$MIMIR_REPORT_DIR/rapport.html"
```

Le HTML contient les données du rapport et le rendu des vues 3D. Ses graphiques
de métriques chargent Chart.js et son plugin depuis jsDelivr : prévoyez un accès
réseau ou des dépendances locales adaptées pour ces courbes. Les rapports texte
et les graphes SVG intégrés au Markdown ne demandent pas ces CDN ; leur affichage
dépend des capacités de votre lecteur Markdown.

## Lire les courbes et la validation

Commencez par le contexte en tête du rapport : modèle `basic_mlp`, optimiseur
`sgd`, reconstruction `mse`, chemins du CSV et du checkpoint. Une belle courbe
du mauvais run reste une mauvaise base de diagnostic.

### Distinguer une ligne de CSV d'un pas d'entraînement

Lisez les données originales :

```bash
cat "$MIMIR_REPORT_DIR/metrics.csv"
```

Le fichier contient dix lignes de données : huit mises à jour et deux
observations de validation. Les colonnes vides signifient « non mesuré sur
cette ligne ». Elles ne signifient pas zéro. Au pas 4, vous voyez par exemple :

```csv
4,4,0.130497158,0.130497158,0.01,,,
4,4,,,0.01,4,0.0393549892,0.0393549892
```

Les valeurs numériques peuvent légèrement varier selon le build. La première
ligne est un pas d'entraînement ; la seconde est son évaluation. L'optimiseur
reste au pas 4 pendant cette évaluation. Le rapport regroupe ces événements
avec `opt_step`, conserve la première observation de chaque cycle pour
l'entraînement et extrait `val_loss` séparément. `val_step` porte le pas auquel
le point de validation se rapporte.

`step` est le repère du journal. `opt_step` compte les mises à jour de
l'optimiseur. Ils coïncident ici, mais peuvent différer avec l'accumulation de
gradients, la reprise ou plusieurs observations par mise à jour. Une epoch est
un passage défini par la boucle d'entraînement ; notre script n'en journalise
pas, d'où `Epochs : 0` dans ce petit exemple.

### Lire la loss, la reconstruction et le taux

Dans la section « Métriques », `loss` et « Reconstruction (mse) » ont huit
points. Ils sont égaux ici parce que l'objectif est uniquement la MSE. Une
exécution de référence passe d'environ `0.1408` à `0.1181` en huit pas. Cela
montre que l'objectif de ce seul exemple d'entraînement a baissé.

Un modèle plus complexe peut ajouter KL, alignement, termes spatiaux ou
régularisation : sa loss totale n'est alors pas sa reconstruction seule. Le
label `--recon-loss` doit correspondre à ce qui a réellement été calculé. Dans
certains journaux historiques, la colonne `mse` transporte la reconstruction
sélectionnée même si celle-ci est L1 ou CE ; le label et la configuration
permettent de l'interpréter. Changer ce label ne recalcule pas les valeurs.

`lr` vaut `0.01` dans le CSV de l'atelier car nous journalisons le taux demandé.
L'état sérialisé peut contenir un `lr_current` légèrement différent à cause du
scheduler de l'optimiseur. Dans le CSV commun du monitor, cherchez
`learning_rate`. Vérifiez toujours quel taux votre producteur enregistre.

### Lire l'écart de validation

La section « Validation » présente les pas 4 et 8, avec `Val loss`, `Train loss`
et leur différence `Écart = validation - entraînement`. Le point de validation
est rapproché de la loss d'entraînement disponible la plus proche ; dans cet
atelier les pas sont identiques.

L'écart est négatif sur cette exécution : le second exemple synthétique est
plus facile pour ce modèle. Cela ne démontre ni une fuite de données ni une
bonne généralisation. Deux évaluations d'un seul exemple servent à apprendre
le format ; une conclusion sur la qualité demande un véritable jeu de
validation indépendant et un protocole répété.

Les statistiques et courbes affichent les valeurs numériques disponibles.
Pour une rupture, une valeur extrême ou un segment absent, retournez aux lignes
du CSV. Un graphe rendu n'ajoute pas les observations manquantes et une moyenne
ne révèle pas à elle seule une instabilité ponctuelle.

## Intermédiaire : inspecter le modèle et son checkpoint

Utilisez l'analyseur natif pour lire le graphe et les tenseurs :

```bash
OMP_NUM_THREADS=1 NO_COLOR=1 ./run_mimir.sh \
  --lua scripts/lua/tools/analyze_model.lua -- \
  --in "$MIMIR_REPORT_DIR/final" --graph-format table --top-tensors 8
```

Vous devez retrouver `BasicMLPModel`, le type `basic_mlp`, quatre couches et
67 paramètres. Le graphe suit :

```text
__input__ → Identity → Linear 4→8 → GELU → Linear 8→3 → x
```

Le premier Linear possède `4×8+8=40` paramètres ; le second
`8×3+3=27`. Identity et GELU n'ont pas de paramètres. Un graphe correct prouve la
composition chargée ; il ne dit pas si les poids ont appris une tâche utile.

Les tenseurs RawFolder regroupent ici poids et biais dans des blocs plats
`[40]` et `[27]`, pour un total de 268 octets en F32. L'inspection JSONDEBUG peut
les représenter séparément comme une matrice `[8,4]` et un biais `[8]`. Consultez
`shape_inferred` : certaines formes sont déduites des métadonnées de couche.
Ne comptez pas ces deux représentations comme des paramètres supplémentaires.

Pour obtenir un graphe textuel Mermaid :

```bash
NO_COLOR=1 ./run_mimir.sh --lua scripts/lua/tools/analyze_model.lua -- \
  --in "$MIMIR_REPORT_DIR/final" --graph-format mermaid --max-layers 20
```

`--graph-out chemin.svg` ajoute un export image qui demande Mermaid CLI `mmdc`
installé ; le JPG demande aussi ImageMagick. Ces dépendances ne sont pas
nécessaires pour l'analyse console ou les formats de rapport ci-dessus.

### Distinguer architecture, poids et optimiseur

| Élément | Où le lire | Question à laquelle il répond |
| --- | --- | --- |
| Architecture | `final/model/architecture.json`, « Détail de toutes les couches » | Quelles opérations, connexions, dimensions et configuration ont été sauvées ? |
| Poids | `final/tensors/...bin`, métadonnées voisines, `layers[].tensors` du JSONDEBUG | Quelles valeurs et quel dtype sont présents ? Y a-t-il des non-finis ? |
| Optimiseur | `final/model/training.json`, `optimizer` du JSONDEBUG | Quel algorithme, quel pas et quels états ont été sérialisés ? |
| Boucle de training | `model_config.training_state` si le producteur la sauvegarde | Où reprendre epoch, curseur, planning et autres états spécifiques ? |
| Historique | `metrics.csv` | Quelles mesures ont été observées au fil des pas ? |

Ici `optimizer.step` doit valoir 8. `active_moments` est vide pour le SGD sans
moments utilisé dans cette expérience ; cela n'indique pas une sauvegarde Adam
réussie. Le petit script n'enregistre pas de `training_state.loop` : l'état de
l'optimiseur ne remplace pas un protocole complet de reprise d'un dataset.

### Lire les six vues 3D

Dans « Vues 3D et JSONDEBUG du modèle », ouvrez chaque volet. Le fichier contient
les clés suivantes :

| Clé | Lecture attendue |
| --- | --- |
| `structural` | Vecteurs, termes et activations disponibles dans la capture |
| `correlations` | Corrélations effectivement observées ; leur absence doit rester explicite |
| `neurons` | Répartition et organisation des neurones |
| `live_weights` | Poids capturés ; variations seulement si une référence antérieure existe |
| `organic` | Présentation organique des mêmes données de réseau |
| `heatspots` | Variations de poids disponibles dans la capture |

Six volets présents ne signifient pas six séries de mesures disponibles. Le
chargement du checkpoint pour ce rapport ne refait ni forward ni entraînement.
Des activations, gradients, corrélations ou variations temporelles non
sauvegardés peuvent être absents. Cherchez les messages d'absence et les champs
de provenance ; une vue vide ne doit pas être interprétée comme une activité
nulle de la machine ou du modèle.

## Avancé : vérifier les artefacts et leur provenance

Le chargement RawFolder de
[report_artifacts.lua](../../scripts/lua/modules/report_artifacts.lua) utilise
`validate_checksums=true`, restaure les métadonnées et l'optimiseur, puis exporte
un DebugJSON d'inspection. Il n'initialise pas de nouveaux poids. Pour vérifier
également les fichiers de cet atelier avec la bibliothèque standard Python :

```bash
python3 - <<'PY'
import csv, hashlib, json, math, os, pathlib, re
root = pathlib.Path(os.environ["MIMIR_REPORT_DIR"])
rows = list(csv.DictReader((root / "metrics.csv").open()))
train = [r for r in rows if r["loss"] != ""]
valid = [r for r in rows if r["val_loss"] != ""]
assert len(train) == 8 and len(valid) == 2
assert [int(r["opt_step"]) for r in train] == list(range(1, 9))
assert [int(r["val_step"]) for r in valid] == [4, 8]
assert all(math.isfinite(float(r["loss"])) for r in train)
assert all(math.isfinite(float(r["val_loss"])) for r in valid)
manifest = json.loads((root / "final/manifest.json").read_text())
for entry in manifest["tensor_index"]:
    meta = json.loads((root / "final" / entry["json_file"]).read_text())
    raw = (root / "final" / entry["bin_file"]).read_bytes()
    assert meta["checksum_algo"] == "sha256"
    assert hashlib.sha256(raw).hexdigest() == meta["checksum"]
html = (root / "rapport.html").read_text()
match = re.search(r'<script type="application/json" id="model-debug-data">(.*?)</script>',
                  html, re.S)
assert match, "Snapshot absent du HTML"
embedded = json.loads(match.group(1))
dump = json.loads((root / "rapport.html.debug.json").read_text())
assert embedded["model_config"] == dump["model_config"]
assert dump["model_config"]["type"] == "basic_mlp"
assert dump["num_layers"] == 4 and dump["total_params"] == 67
assert dump["optimizer"]["step"] == 8
assert dump["optimizer"]["name"] == "sgd"
for layer in dump["layers"]:
    for tensor in layer.get("tensors", []):
        assert not tensor["stats"]["has_non_finite"]
assert {v["key"] for v in dump["visualizations_3d"]} == {
    "structural", "correlations", "neurons", "live_weights", "organic", "heatspots"}
for suffix in ("html", "md", "txt"):
    assert (root / ("rapport." + suffix)).stat().st_size > 0
print("REPORT_OK train=8 validation=2 optimizer_step=8 views=6 hashes=OK")
PY
```

Ce contrôle valide la présence des artefacts, leur cohérence élémentaire et
l'intégrité des blocs de poids de notre expérience. Les checksums SHA-256 des
fichiers RawFolder ne sont pas les champs `weight_checksum` / `bias_checksum`
du DebugJSON : ces derniers sont des empreintes numériques rapides, pouvant
être échantillonnées, destinées à l'inspection.

Dans le JSONDEBUG, lisez aussi `metadata.inspection_only`,
`tensor_values_truncated`, `max_values_per_tensor` et, pour chaque tenseur,
`sample_size`, `total_elements`, `truncated` et `stats`. La liste de valeurs
affichée peut être partielle même si les statistiques décrivent davantage
d'éléments. Le DebugJSON d'inspection ne remplace pas le checkpoint RawFolder
pour une reprise fidèle.

Le commit et la version enregistrés décrivent l'exécutable qui a produit le
fichier. Ils peuvent différer du checkout actuellement ouvert si le binaire
n'a pas été recompilé. Conservez la commande, le seed, la configuration,
l'historique brut et le checkpoint avec le rapport pour rendre l'expérience
reproductible.

## Expert : exporter pendant un entraînement

Dans un entraînement avec Viz, le panneau de commandes propose « Générer le
rapport HTML », puis « Régénérer le rapport HTML » après succès. La configuration
effective fournit notamment `checkpoint_dir`, le type de modèle, l'optimiseur,
la reconstruction et le chemin du CSV. Le suivi doit avoir reçu des mesures.

Le chemin existant est `AsyncMonitor::configureGraphReport(model_config)` puis
son worker de rapport. Il sauvegarde l'historique courant dans
`<modèle>_graph_metrics.csv` et produit, dans le répertoire du checkpoint,
`<modèle>_graph_report.html`, `.md` et `.log`. Pendant un entraînement actif, une
demande `LiveModelConfig::requestReportExport` attend une capture par le thread
propriétaire du modèle ; la fenêtre ne lit pas directement ses poids pendant
leur mise à jour.

Si vous écrivez votre propre boucle C++, liez le même `runtimeConfiguration()`
au monitor et continuez de servir `applyRuntimeOptimizerConfiguration(optimizer)`
aux frontières des pas. Sinon une demande d'export peut rester en attente.
Le test existant vérifie ce chemin avec un petit modèle et un état au pas 7 :

```bash
cmake --build build --target ModelTest.LiveConfiguration -j2
ctest --test-dir build --output-on-failure -R '^IntegrationTest.LiveGraphReport$'
```

Utilisez le répertoire CMake configuré pour vos tests à la place de `build`.
Le test vérifie les six vues et le pas capturé sans modifier les poids ni le
compteur d'optimiseur. Il ne valide pas à lui seul un clic dans chaque backend.

Pour produire un rapport à partir d'un snapshot d'inspection déjà choisi,
remplacez `--checkpoint` par `--debug-json` dans la commande de génération :

```bash
./run_mimir.sh --lua scripts/lua/tools/show-graph.lua \
  --csv "$MIMIR_REPORT_DIR/metrics.csv" \
  --debug-json "$MIMIR_REPORT_DIR/rapport.html.debug.json" \
  --model basic_mlp --optimizer sgd --recon-loss mse \
  --strict-context --no-interactive \
  --out "$MIMIR_REPORT_DIR/depuis-snapshot.html"
```

Le rapport utilise ce snapshot tel qu'il a été capturé ; il ne le complète pas
avec des activations nouvelles. Pour surveiller un CSV en cours de production,
`--watch --watch-interval 2` régénère le rapport quand il change et ouvre le
navigateur. La fréquence de régénération ne rend pas plus récent un checkpoint
qui n'a pas été sauvegardé.

## Diagnostiquer un rapport incomplet

| Observation | Vérification et correction |
| --- | --- |
| Mauvais modèle ou mauvais label | Relire les chemins affichés, fournir `--csv`, `--checkpoint`, `--model`, `--optimizer`, `--recon-loss` et `--strict-context` ; comparer les pas |
| Courbe de validation absente | Chercher des valeurs numériques `val_loss` et `val_step` dans le CSV ; activer une vraie évaluation dans le producteur si elle manque |
| Une case est vide ou vaut `-` | L'information n'a pas été fournie ou reconnue ; revenir au fichier brut, sans remplacer cette absence par zéro |
| Graphe du modèle absent | Fournir le checkpoint choisi ou un DebugJSON valide ; un CSV seul ne décrit pas l'architecture |
| Vues 3D sans corrélations ou deltas | Vérifier les observations disponibles et leur provenance ; le chargement statique n'invente pas de série temporelle |
| Courbes HTML absentes, tableaux présents | Vérifier le chargement de Chart.js et du plugin CDN dans la console du navigateur |
| JSON mal formé | Vérifier avec `python3 -m json.tool chemin.json`, puis réexporter depuis la source ; ne pas corriger les mesures à la main pour obtenir un graphe |
| Erreur de checksum d'un checkpoint | Retrouver la copie saine ou réexporter ; ne pas désactiver la validation pour tirer une conclusion sur les poids corrompus |
| Export image Mermaid en échec | Vérifier `mmdc`, et ImageMagick pour le JPG ; l'analyse console reste disponible |

Un rapport sert à examiner des faits enregistrés. La présence d'un HTML, de
six volets ou d'une courbe décroissante ne prouve pas la qualité du modèle,
l'absence de fuite de données ou l'utilisation d'un accélérateur. Pour ces
questions, ajoutez des évaluations et des traces runtime adaptées à la tâche.

## Étapes suivantes

- [Entraîner, valider, reprendre et inférer](12-Tuto-Entrainement-Validation-Reprise-Inference.md).
- [Lire les métriques dans HTOP et Viz](14-Tuto-Viz-Metriques-Diagnostic.md).
- [Modifier le producteur et le rendu des métriques](21-Tuto-Modifier-HTOP-Viz.md).
