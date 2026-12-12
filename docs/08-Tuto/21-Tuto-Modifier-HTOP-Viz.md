# Modifier HTOP et Viz, du premier affichage au contrôle interactif

Ce tutoriel apprend à configurer les interfaces de suivi, puis à ajouter une
métrique et un réglage utilisables dans HTOP et Viz. Vous commencez en Lua sans
modifier le framework ; les ateliers suivants s'adressent aux développeurs C++.
Le fil conducteur est la mesure de l'amplitude des sorties d'un modèle.

## Sur cette page

- [Débutant : lancer un suivi reproductible](#débutant--lancer-un-suivi-reproductible)
- [Intermédiaire : publier une métrique commune](#intermédiaire--publier-une-métrique-commune)
- [Avancé : ajouter un réglage dans C / configuration](#avancé--ajouter-un-réglage-dans-c--configuration)
- [Expert : modifier le rendu et les événements](#expert--modifier-le-rendu-et-les-événements)
- [Vérifier la modification](#vérifier-la-modification)

## Débutant : lancer un suivi reproductible

Travaillez depuis la racine du dépôt avec un exécutable déjà compilé. Pour Viz,
choisissez un backend graphique dans `./config.sh`, puis recompilez : voir
[Installation et configuration](10-Tuto-Installation-Configuration.md). HTOP
utilise un terminal interactif ; une redirection de stdout ne remplace pas un
terminal. Un build `NONE` peut utiliser HTOP et les CSV, mais n'ouvre pas Viz.

Créez un répertoire temporaire, puis ce petit entraînement natif. Aucun dataset
n'est nécessaire. La pause ralentit volontairement la démonstration pour laisser
le temps de manipuler les commandes de l'interface.

```bash
export MIMIR_UI_DIR="$(mktemp -d /tmp/mimir-ui.XXXXXX)"
export MIMIR_UI_SCRIPT="$MIMIR_UI_DIR/suivi.lua"
cat > "$MIMIR_UI_SCRIPT" <<'LUA'
local dir = assert(os.getenv("MIMIR_UI_DIR"))
local mode = os.getenv("MIMIR_UI") or "htop"
assert(mode == "htop" or mode == "viz" or mode == "both" or mode == "off")
local steps = tonumber(os.getenv("MIMIR_UI_STEPS")) or 200
assert(Mimir.Model.create("basic_mlp", {
    input_dim=4, hidden_dim=8, output_dim=3, hidden_layers=1,
    dropout=0, dtype="float32", optimizer="sgd", recon_loss="mse",
}))
assert(Mimir.Model.set_hardware(false))
assert(Mimir.Model.allocate_params())
assert(Mimir.Model.init_weights("xavier", 51))
local ok, warning = Mimir.Htop.create({
    enable_htop = mode == "htop" or mode == "both",
    enable_viz = mode == "viz" or mode == "both",
    csv = true, csv_path = dir .. "/metrics.csv",
    viz_config = {visualization={enabled=true,
        window_title="Atelier Mímir", window_width=1280, window_height=720}},
})
assert(ok, warning)
if warning then io.stderr:write(warning .. "\n") end
local input, target = {0.2,-0.1,0.7,0}, {0.3,-0.2,0.1}
local sum = 0
for step=1,steps do
    assert(Mimir.Model.zero_grads())
    local output = assert(Mimir.Model.forward(input, true))
    local loss, gradient = 0, {}
    for i=1,#target do
        local delta = output[i] - target[i]
        loss = loss + delta*delta/#target
        gradient[i] = 2*delta/#target
    end
    assert(Mimir.Model.backward(gradient))
    assert(Mimir.Model.optimizer_step(0.01, "sgd"))
    sum = sum + loss
    assert(Mimir.Htop.update({epoch=1, total_epochs=1,
        batch=step, total_batches=steps, loss=loss, avg_loss=sum/step,
        mse=loss, lr=0.01, params=Mimir.Model.total_params(),
        opt_type="sgd", opt_step=step, recon_loss_type="mse"}))
    if mode ~= "off" then os.execute("sleep 0.05") end
end
print("SUIVI_OK steps=" .. steps .. " csv=" .. dir .. "/metrics.csv")
LUA
MIMIR_UI=htop OMP_NUM_THREADS=1 ./run_mimir.sh --lua "$MIMIR_UI_SCRIPT"
```

Le modèle comporte quatre couches et 67 paramètres. Vous devez voir la progression
des batches, la loss, la reconstruction et le pas de l'optimiseur. Le CSV contient
des mesures effectivement calculées par la boucle ; `lr=0.01` est ici le taux
demandé à l'optimiseur. Un éventuel scheduler peut ajuster son taux effectif.

Pour ouvrir la fenêtre ou les deux interfaces, relancez le même script :

```bash
MIMIR_UI=viz OMP_NUM_THREADS=1 ./run_mimir.sh --lua "$MIMIR_UI_SCRIPT"
MIMIR_UI=both OMP_NUM_THREADS=1 ./run_mimir.sh --lua "$MIMIR_UI_SCRIPT"
```

Chaque relance réinitialise ce petit modèle. Utilisez un nouveau `MIMIR_UI_DIR`
si vous voulez conserver des historiques distincts.

Dans HTOP ou Viz, appuyez sur **C** pour ouvrir la configuration. Sélectionnez
un champ modifiable, validez avec **Entrée**, saisissez sa valeur, puis **Entrée**
pour soumettre. **Échap** annule la saisie. Les paramètres structurels en lecture
seule, comme une dimension de couche, demandent une reconstruction du modèle.
Les champs effectivement proposés dépendent du modèle et de l'optimiseur.
Essayez `grad_clip_norm=1` : une valeur acceptée devient effective au passage
suivant du thread d'entraînement, pas au moment où le clavier est lu.

La configuration `viz_config.visualization` règle la fenêtre. Elle ne modifie
ni la topologie ni l'optimiseur. Dans les scripts qui utilisent le parseur
commun [args.lua](../../scripts/lua/modules/args.lua), `--htop`, `--viz`,
`--no-htop`, `--no-viz`, `--csv` et `--csv-path` jouent ce rôle. Ces arguments
ne sont pas automatiquement interprétés par le petit script ci-dessus.

## Intermédiaire : publier une métrique commune

Nous ajoutons `tutorial_output_rms`, la racine de la moyenne des carrés des
sorties. Une RMS élevée indique une forte amplitude ; elle ne mesure ni la
justesse d'une prédiction ni la qualité d'un modèle.

Le chemin existant est le suivant :

```mermaid
flowchart LR
  T[Thread entraînement : sortie du modèle] --> M[AsyncMonitor : copie des métriques]
  M --> H[HtopDisplay : rendu terminal]
  M --> V[Visualizer : panneau métriques]
  C[Clavier / souris] --> Q[LiveModelConfig : demande en attente]
  Q --> T
```

Dans [AsyncMonitor.hpp](../../src/AsyncMonitor.hpp),
`AsyncMonitor::Metrics::model_metrics` contient les valeurs numériques et
`model_metric_text` les informations textuelles. `updateMetrics(const Metrics&)`
publie une observation complète. `updateModelMetrics(values, text, replace_prefix)`
fusionne seulement les cartes additionnelles sous mutex. Les workers prennent
ensuite la copie `local_metrics = metrics_` sous ce même mutex, puis passent
la carte à `HtopDisplay::update(...)`,
puis à `Visualizer::setModelMetrics(...)` et `setModelMetricText(...)`.

Ajoutez cette fonction à votre producteur C++, avec les includes indiqués.
Le code est un **extrait à intégrer** à une boucle existante : `output` doit être
la sortie du forward que vous souhaitez observer.

```cpp
#include "AsyncMonitor.hpp"
#include <cmath>
#include <vector>

void publishTutorialRms(AsyncMonitor& monitor, const std::vector<float>& output) {
    if (output.empty()) return;
    double squares = 0;
    for (float value : output) {
        if (!std::isfinite(value)) return;
        squares += double(value) * double(value);
    }
    const double rms = std::sqrt(squares / double(output.size()));
    if (std::isfinite(rms)) {
        monitor.updateModelMetrics(
            {{"tutorial_output_rms", rms}},
            {{"Atelier / unité", "Amplitude des sorties ; sans unité"}});
    }
}
```

Appelez-la sur le thread propriétaire du modèle après son forward :

```cpp
// Extrait : model, monitor et input appartiennent déjà à votre boucle.
const auto output = model.forwardPass(input, true);
publishTutorialRms(monitor, output);
```

Si votre boucle utilise déjà `updateMetrics(metrics)`, préférez remplir
`metrics.model_metrics["tutorial_output_rms"] = rms` avant cet appel. Une
observation complète suivante remplace la carte précédente ; alterner des
publications complètes qui omettent la clé ferait disparaître la mesure.
Les contrôles de finitude ci-dessus évitent d'introduire un NaN dans les vues.

Le panneau « MÉTRIQUES DU MODÈLE » de Viz affiche la clé sans modification
supplémentaire du rendu. HTOP ajoute les mesures numériques hors télémétrie
machine à ses signaux et à la vue complète des métriques. Pour une étiquette
compacte, ajoutez seulement cet alias dans la lambda `short_name` de
[HtopDisplay.hpp](../../src/HtopDisplay.hpp), avant son `return name` :

```cpp
if (name == "tutorial_output_rms")
    return std::string("out.rms");
```

Conservez la clé complète dans les données. Le tableau complet doit permettre
de la retrouver si la vue synthétique manque de place. Une nouvelle mesure ne
doit pas supprimer les barres de progression, la loss et les statistiques
centrales pour tenir dans un petit terminal.

**Persistance.** La carte de mesures personnalisées ne devient pas
automatiquement une colonne du CSV commun. Son schéma est défini dans
[MetricsHistory.hpp](../../src/MetricsHistory.hpp). Pour un export numérique
durable, ajoutez explicitement la colonne et ses chemins lecture/écriture, ou
écrivez un CSV dédié avec son pas d'optimiseur. Les captures JSONL de
[TrainingCapture.hpp](../../src/viz/TrainingCapture.hpp) sont un autre support :
elles enregistrent des observations et projections échantillonnées, avec leur
provenance. Leur dernier échantillon de métriques peut différer du pas de la
projection ; ce ne sont pas des checkpoints de reprise.

## Avancé : ajouter un réglage dans C / configuration

Nous ajoutons un entier `tutorial_display_stride` : `1` publie la mesure à chaque
pas, `4` la publie tous les quatre pas. Ce réglage concerne l'observation ; la
boucle continue à entraîner le modèle à chaque pas.

### Déclarer le type et les bornes

Dans `Model::publishRuntimeConfiguration(Optimizer*)` de
[ModelRuntimeConfig.cpp](../../src/ModelRuntimeConfig.cpp), les helpers locaux
`live`, `number` et `boolean` déclarent les champs éditables. Ajoutez après
`grad_clip_norm` cet **extrait de modification** :

```cpp
live("tutorial_display_stride",
     modelConfig.value("tutorial_display_stride", 1),
     Owner::Model, 1, 1000, "Direct; entier de 1 a 1000");
```

Le fallback `1` préserve le type entier JSON. Le helper `number` normalise les
nombres en flottants : il convient aux taux et coefficients, mais perdrait ici
la validation « entier seulement ». `LiveModelConfig::request` rejette alors
`0`, `1001` et `1.5`, avant toute modification effective.

L'état lu par la publication doit être inclus dans sa logique d'invalidation.
Ici il réside dans `modelConfig`, déjà comparé par le cache de publication.
Un état externe à cette configuration demanderait d'adapter ce cache.

### Appliquer la demande au bon moment

Le menu utilise `RuntimeConfigEditor` pour mettre une valeur en attente.
`request(...)` ne touche pas aux poids. Le thread d'entraînement appelle
`Model::applyRuntimeConfiguration(Optimizer*)` ; son traitement de
`Owner::Model` écrit déjà les clés acceptées dans `modelConfig`.

Voici l'intégration à la **boucle C++ existante**, avant son forward. Pour un
entraînement qui appelle déjà `applyRuntimeOptimizerConfiguration(optimizer)`,
conservez cet appel : il inclut le traitement du propriétaire modèle.

```cpp
// Initialisation : partager le même objet avec les deux interfaces.
model.publishRuntimeConfiguration();
monitor.bindRuntimeConfiguration(model.runtimeConfiguration());

// À la frontière entre deux pas, sur le thread d'entraînement :
model.applyRuntimeConfiguration();
const int stride = model.modelConfig.value("tutorial_display_stride", 1);
const auto output = model.forwardPass(input, true);
if (step % stride == 0)
    publishTutorialRms(monitor, output);
```

Cette intégration ne nécessite aucun widget spécialisé : C expose le nouveau
champ dans les deux éditeurs. Après compilation, choisissez `4`, puis vérifiez
que la valeur effective et l'actualisation de `out.rms` changent aux frontières
des pas. Une ancienne valeur visible entre deux publications est attendue ;
affichez aussi un pas de capture si cette fraîcheur doit être explicite.
Si vous publiez une structure `Metrics` complète à chaque pas, reportez-y la
dernière RMS calculée, y compris aux pas où vous ne la recalculez pas.

Pour un réglage ayant un effet sur une couche, modifier `modelConfig` peut être
insuffisant. Ajoutez son effet réel au traitement de
`Model::applyRuntimeConfiguration`, comme les champs de dropout ou de NMS
existants, et vérifiez-le sur le calcul. Un changement de dimension reste en
lecture seule tant qu'aucune reconstruction sûre n'est implémentée.

`Owner::Training` et `Owner::Optimizer` ont leurs propres consommateurs :
`AsyncMonitor::syncRuntimeConfigurationEdits()` pour les réglages de boucle,
`Model::applyRuntimeOptimizerConfiguration(Optimizer&)` pour l'optimiseur.
Ajouter un champ à l'écran sans l'appliquer chez son propriétaire ne suffit pas.
Le callback de `LiveModelConfig::apply` s'exécute sous mutex : n'y rappelez ni
`snapshot()`, ni `publish()`, ni une autre méthode de ce même objet.

## Expert : modifier le rendu et les événements

Une métrique générique se modifie dans le chemin partagé. Un backend est
l'adaptateur qui ouvre la fenêtre, dessine la scène et traduit les événements.
Il est indépendant du runtime CPU, CUDA ou Vulkan utilisé pour calculer le modèle.

| Surface | Rendu / hôte | Entrées et points à modifier |
| --- | --- | --- |
| HTOP | `HtopDisplay.hpp`, cellules et budget de lignes du terminal | `AsyncMonitor::processHtopKey`, `RuntimeConfigEditor` ; vérifier petits terminaux et défilement |
| Viz SFML | `viz/backends/SfmlVizWindow.cpp`, fenêtre et primitives SFML | `VizWindow::pollEvent()` livre les événements au contrôleur commun |
| Viz QT | `QtVizWindow.cpp` → `SoftwareVizWindow`, scène partagée, hôte `QtDesktop.cpp` | transport de l'hôte puis traduction dans `SoftwareVizWindow::pollEvent()` |
| Viz GTK | `GtkVizWindow.cpp` → `SoftwareVizWindow`, scène partagée, hôte `GtkDesktop.cpp` | même contrat d'événements ; vérifier notamment le texte saisi et le focus |
| Viz WEB | `WebVizWindow.cpp` → `SoftwareVizWindow`, `WebHost.cpp`, `WebPage.hpp` | événements navigateur traduits vers le même contrat |
| NONE | aucun Viz | garder la compilation et le suivi sans fenêtre fonctionnels |

Le panneau modèle est dessiné dans
[Visualizer.cpp](../../src/Visualizer.cpp), à partir de
`current_model_metrics_` et `current_model_metric_text_`. Il utilise
`MimirViz::layoutMetricsTableRow` de
[ModelMetricsTable.hpp](../../src/viz/ModelMetricsTable.hpp), avec des mesures
de la vraie police, pour répartir largeur des clés, largeur des valeurs et
hauteur des lignes. Le texte passe par le découpage UTF-8 de
[MeasuredTextWrap.hpp](../../src/viz/MeasuredTextWrap.hpp).

Pour changer l'espacement, commencez par cette fonction de layout ; conservez
une largeur suffisante des deux colonnes et le contenu complet. Pour ajouter
une commande, cherchez son traitement dans `Visualizer.cpp`, puis son
équivalent terminal dans `AsyncMonitor::processHtopKey`. Les caractères saisis
dans l'éditeur doivent rester des caractères : une touche C entrée dans une
valeur ne doit pas déclencher une seconde ouverture de menu.

Les renderers de scène des hôtes QT/GTK/WEB sont dans
[`src/viz/renderers`](../../src/viz/renderers). Leurs primitives, le découpage
du texte et le contrat de `VizWindow.hpp` doivent rester cohérents. Une
modification du panneau commun ne demande pas de recréer trois panneaux
spécifiques aux toolkits.

## Vérifier la modification

### Sans fenêtre

Vous pouvez vérifier le producteur Lua et son export sans serveur graphique :

```bash
export MIMIR_UI_DIR="$(mktemp -d /tmp/mimir-ui-check.XXXXXX)"
MIMIR_UI=off MIMIR_UI_STEPS=8 OMP_NUM_THREADS=1 \
  ./run_mimir.sh --lua "$MIMIR_UI_SCRIPT"
head -n 3 "$MIMIR_UI_DIR/metrics.csv"
```

Le journal doit contenir `SUIVI_OK steps=8`. Vérifiez les colonnes `loss`,
`mse`, `opt_step` et les huit observations. Ce passage prouve le calcul et
l'enregistrement, pas le rendu d'une fenêtre.

Le dépôt contient des tests qui couvrent les frontières utiles. Sur un build
CMake configuré avec les tests, compilez puis lancez :

```bash
cmake --build build --target ModelTest.LiveConfiguration \
  VizTest.ModelMetricsTable VizTest.HtopLayout MetricsTest.AsyncHistory -j2
ctest --test-dir build --output-on-failure \
  -R '^(ModelTest.LiveConfiguration|VizTest.ModelMetricsTable|VizTest.HtopLayout|MetricsTest.AsyncHistory)$'
```

Adaptez `build` au répertoire CMake réellement configuré. Un test marqué
« skipped » n'a pas validé la fonctionnalité ; certains tests terminal
retournent 77 si leur environnement ne permet pas de créer le pseudo-terminal.

Pour votre nouvelle option, complétez
[test_live_model_config.cpp](../../Tests/test_live_model_config.cpp) : soumettez
`4`, vérifiez que la valeur effective reste à `1` avant consommation, appelez le
consommateur du propriétaire, puis vérifiez `4`. Soumettez aussi `0` et `1.5` et
attendez un refus. Vérifiez enfin le nombre de publications de la métrique avec
les strides `1` et `4` : cela teste son effet, pas seulement la présence d'une
ligne dans le menu.

Pour un changement de tableau, complétez
[test_model_metrics_table.cpp](../../Tests/test_model_metrics_table.cpp) avec
une clé longue et un texte accentué. Les largeurs 180, 492 et 900 doivent
préserver tout le texte sans chevauchement. Le test
[test_htop_layout.cpp](../../Tests/test_htop_layout.cpp) vérifie, via un
pseudo-terminal, les bornes d'écriture et la présence des informations centrales.

### Dans un vrai terminal et une fenêtre

Après les tests automatiques, relancez `MIMIR_UI=both` : redimensionnez le
terminal et la fenêtre, cherchez la mesure complète, ouvrez C, saisissez une
valeur valide puis invalide, et vérifiez Entrée/Échap ainsi que le défilement.
Répétez sur les backends réellement concernés. Une vérification du layout avec
une largeur de caractères simulée ne valide ni les polices réelles, ni le
focus, ni les raccourcis d'un environnement de bureau.

## Étapes suivantes

- [Observer et diagnostiquer un entraînement](14-Tuto-Viz-Metriques-Diagnostic.md).
- [Générer et lire un rapport hors entraînement](22-Tuto-Generer-Lire-Rapports.md).
- [Créer une opération de layer](05-Tuto-Ajouter-Op.md) si votre mesure dépend
  d'une nouvelle sortie calculée par le modèle.
