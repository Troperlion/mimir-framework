<?php require __DIR__ . '/config.php'; ?>
<!doctype html>
<html lang="fr">

<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <meta name="csrf-token" content="<?= htmlspecialchars($_SESSION['csrf']) ?>">
    <link rel="shortcut icon" href="/assets/mimir.svg" type="image/x-svg">
    <title>MIMIR / FILESYSTEM</title>
    <link rel="stylesheet" href="assets/style.css">
    <script defer src="assets/skeleton-links.js"></script>
    <script defer src="assets/overlays.js"></script>
    <script defer src="assets/skeleton-model.js"></script>
    <script defer src="assets/cursors.js"></script>
    <script defer src="assets/dataset-browser.js"></script>
    <script defer src="assets/app.js?v=<?= (int) filemtime(__DIR__ . '/assets/app.js') ?>"></script>
</head>

<body>
    <header>
        <div><div class="page-breadcrumb"><img src="assets/mimir.svg" alt="" aria-hidden="true"><span id="page-breadcrumb" class="eyebrow">MIMIR / FILESYSTEM</span></div>
            <h1>Atelier d’annotation</h1>
        </div>
        <div class="row header-actions"><button id="manage-dataset" type="button" hidden>Ouvrir un autre dataset</button><button id="convert-png" type="button" class="primary" disabled>Convertir en PNG</button><span id="status" class="badge">Ouvrez un dataset</span></div>
    </header>
    <div id="dataset-setup">
        <details id="create-dataset">
            <summary>Créer un dataset et importer des médias</summary>
            <form id="create-form">
                <label for="dataset-type">Quel type de dataset voulez-vous composer ?</label><select id="dataset-type" required>
                    <option value="" selected disabled>Choisir un type…</option>
                    <option value="text">Texte</option>
                    <option value="image">Images</option>
                    <option value="video">Vidéo</option>
                    <option value="audio">Audio</option>
                    <option value="mixed">Mixte (plusieurs types de médias)</option>
                </select>
                <div id="image-format-options" hidden><label for="image-format">Traitement des PNG/JPEG importés</label><select id="image-format">
                        <option value="original">Automatique : PNG/JPEG conservés, autres images en PNG</option>
                        <option value="png">Convertir les PNG/JPEG en PNG</option>
                        <option value="jpeg">Convertir les PNG/JPEG en JPEG (fond blanc)</option>
                    </select>
                    <p class="hint">Les autres formats d’image sont automatiquement convertis en PNG à l’import et au scan. La conversion conserve les dimensions. Les masques gardent leur format original pour préserver leurs valeurs. Les fichiers sources restent intacts.</p>
                </div>
                <label for="dataset-parent">Dossier parent (existant et accessible)</label>
                <div class="row"><input id="dataset-parent" placeholder="/chemin/vers/mes-datasets" required><button id="browse-parent" type="button">Parcourir…</button></div><label for="dataset-name">Nom du dataset</label><input id="dataset-name" placeholder="mon-dataset" required pattern="[\p{L}\p{N}][\p{L}\p{N} ._-]{0,99}" title="Nom simple sans séparateur de chemin">
                <div class="import-pickers"><label>Choisir des médias ou métadonnées<input id="import-files" type="file" accept=".jpg,.jpeg,.png,.webp,.bmp,.gif,.tif,.tiff,.avif,.heic,.heif,.ppm,.pgm,.pnm,.tga,.ico,.txt,.md,.csv,.mp4,.webm,.mov,.mkv,.wav,.mp3,.ogg,.flac,.m4a,.json,.mimir-meta" multiple></label><label>Choisir un dossier de dataset<input id="import-folder" type="file" accept=".jpg,.jpeg,.png,.webp,.bmp,.gif,.tif,.tiff,.avif,.heic,.heif,.ppm,.pgm,.pnm,.tga,.ico,.txt,.md,.csv,.mp4,.webm,.mov,.mkv,.wav,.mp3,.ogg,.flac,.m4a,.json,.mimir-meta" multiple webkitdirectory directory></label></div>
                <p class="hint">Les images, annotations JSON et le résumé Mímir du dossier sont copiés avec leurs sous-dossiers. Les images déjà composées pré-remplissent les boîtes et classes dans Annoter. Les fichiers identiques sont ignorés; rien n’est écrasé. Un index Mímir des images, annotations et masques est créé automatiquement.</p>
                <div class="row"><button id="create-submit" class="primary">Créer et importer</button><progress id="import-progress" max="1" value="0" hidden></progress><span id="import-status" aria-live="polite"></span></div>
            </form>
        </details>
        <dialog id="directory-dialog" aria-labelledby="directory-title">
            <h2 id="directory-title">Sélectionner un dossier</h2>
            <div class="directory-header"><strong id="directory-current"></strong><button id="directory-up" type="button">↑ Parent</button></div>
            <div id="directory-list" class="directory-list"></div>
            <div class="row"><button id="directory-select" class="primary" type="button">Choisir ce dossier</button><button id="directory-cancel" type="button">Annuler</button></div>
        </dialog>
        <form id="open"><label for="root">Dossier racine du dataset à ouvrir ou modifier</label>
            <div class="row"><input id="root" placeholder="/chemin/vers/dataset" required><button id="browse-root" type="button">Choisir un dossier…</button><button>Ouvrir / rescanner</button><button id="repair" type="button">Réparer ce dataset</button></div>
            <p class="hint">La conversion s’applique au dataset ouvert, y compris aux JPEG. Les originaux sont conservés ; les masques et les liens symboliques gardent leur format.</p>
        </form>
    </div>
    <section id="png-conversion" aria-label="Conversion des images en PNG" hidden>
        <div class="row between"><strong id="png-conversion-title">Conversion en PNG</strong><button id="png-conversion-cancel" type="button" hidden>Arrêter après cette image</button></div>
        <progress id="png-conversion-progress" max="1" value="0" aria-label="Progression de la conversion PNG"></progress>
        <p id="png-conversion-status" role="status" aria-live="polite"></p>
        <p id="png-conversion-counts"></p>
        <p id="png-conversion-current" class="hint"></p>
        <p id="png-conversion-preserved" class="hint" hidden></p>
        <ul id="png-conversion-errors" hidden></ul>
    </section>
    <div id="message" role="status" aria-live="polite"></div>
    <section aria-label="Préremplissage en série">
        <button id="batch-list" type="button">Lister les éléments non annotés</button>
        <div id="batch-panel" hidden>
            <p id="batch-summary"></p>
            <label for="batch-limit">Nombre d’images par lancement</label>
            <input id="batch-limit" type="number" min="1" step="1" value="10">
            <button id="batch-start" type="button">Préremplir avec Ollama en série</button>
            <button id="batch-stop" type="button" hidden>Arrêter après cette image</button>
            <p class="hint">Les images sont traitées une par une et les suggestions sauvegardées automatiquement, à vérifier. Les autres médias sont listés mais exclus de l’analyse visuelle. Les JSON existants sont conservés.</p>
            <progress id="batch-progress" max="1" value="0"></progress>
            <p id="batch-status" role="status" aria-live="polite"></p>
            <ol id="batch-items" style="max-height:18rem;overflow:auto"></ol>
        </div>
    </section>
    <div id="ollama-progress" role="status" aria-live="polite" hidden>
        <span class="spinner" aria-hidden="true"></span><span id="ollama-progress-label"></span>
        <button id="cancel-ollama" type="button">Annuler la requête</button>
    </div>
    <details id="warnings" hidden>
        <summary>Fichiers à vérifier</summary>
        <pre></pre>
    </details>
        <nav id="page-navigation" aria-label="Pages du dataset">
            <button id="page-files" type="button" aria-selected="true">Fichiers</button>
            <button id="page-annotation" type="button" aria-selected="false">Annotation</button>
            <button id="page-config" type="button" aria-selected="false">Configuration</button>
        </nav>
    <section id="workspace" hidden>
        <section id="filesystem-page" aria-label="Navigation des fichiers">
            <aside id="dataset-browser" aria-label="Fichiers du dataset">
                <div class="row between">
                    <h2>Fichiers</h2>
                </div>
                <label for="dataset-search">Rechercher</label><input id="dataset-search" type="search" placeholder="Nom ou chemin…">
                <label for="dataset-kind">Type de ressource</label><select id="dataset-kind">
                    <option value="">Tous les types</option>
                    <option value="image">Images</option>
                    <option value="video">Vidéos</option>
                    <option value="audio">Audio</option>
                    <option value="text">Textes</option>
                </select>
                <nav id="dataset-breadcrumb" aria-label="Dossiers du dataset"></nav>
                <p id="dataset-browser-status" class="hint" role="status"></p>
                <table>
                    <thead>
                        <tr>
                            <th>Ressource</th>
                            <th>Type</th>
                            <th>État</th>
                            <th>Taille</th>
                        </tr>
                    </thead>
                    <tbody id="dataset-files"></tbody>
                </table>
                <div id="dataset-pages" class="row"><button id="dataset-previous" type="button">Précédent</button><span id="dataset-page"></span><button id="dataset-next" type="button">Suivant</button></div>
                <details class="media-tools">
                    <summary>Outils du média</summary>
                    <fieldset id="overlay-controls">
                        <legend>Calques visibles</legend>
                        <div class="overlay-options">
                            <label class="check"><input id="overlay-all" type="checkbox" checked>Afficher tous les tracés</label>
                            <label class="check"><input id="overlay-boxes" type="checkbox" checked>Boîtes</label><label class="check"><input id="overlay-masks" type="checkbox" checked>Masques</label><label class="check"><input id="overlay-skeletons" type="checkbox" checked>Squelettes et attaches</label><label class="check"><input id="overlay-faces" type="checkbox" checked>Maillages du visage</label><label class="check"><input id="overlay-relations" type="checkbox" checked>Relations</label><label class="check"><input id="overlay-labels" type="checkbox" checked>Libellés</label>
                        </div>
                        <div id="overlay-legend" aria-label="Légende des couleurs"></div>
                    </fieldset>
                    <div class="zoom-toolbar" role="group" aria-label="Zoom de l’image">
                        <button id="zoom-out" type="button" aria-label="Dézoomer">−</button><output id="zoom-level">100 %</output><button id="zoom-in" type="button" aria-label="Zoomer">+</button><button id="zoom-reset" type="button">Ajuster</button>
                    </div>
                </details>
            </aside>
        </section>
        <section id="annotation-page" aria-label="Page d’annotation" hidden>
            <div class="progress"><span id="counter"></span><span id="counts"></span><progress id="progress" max="100" value="0"></progress></div>
            <nav id="workspace-navigation" aria-label="Navigation des médias"><button id="prev">← Précédente</button><button id="undo" type="button" disabled>Annuler</button><button id="redo" type="button" disabled>Rétablir</button><button id="detect-media" type="button">Détecter et préremplir</button><button id="save" class="primary">Sauvegarder</button><button id="save-next" class="primary">Sauvegarder et suivante →</button><button id="next">Suivante →</button><button id="unannotated">Image non annotée suivante</button><button id="last">Dernière annotation</button></nav>
            <main>
                <section class="viewer" aria-label="Média central">
                    <div class="viewer-title"><strong id="filename"></strong><span id="dimensions"></span></div>
                    <pre id="text-preview" hidden></pre><button id="annotate-selection" type="button" hidden>Annoter le texte sélectionné</button><video id="video-preview" controls preload="metadata" hidden></video><audio id="audio-preview" controls preload="metadata" hidden></audio>
                    <div id="stage">
                        <div id="stage-content"><img id="image" alt="Image du dataset à annoter" draggable="false"><canvas id="canvas" tabindex="0" aria-label="Dessiner, sélectionner, déplacer et redimensionner les boîtes, masques et points de squelette des entités"></canvas></div><span id="cursor-hint" aria-hidden="true" hidden></span>
                        <div id="image-analysis-overlay" aria-hidden="true" hidden><span class="image-analysis-sweep"></span><span class="image-analysis-label"><span class="spinner"></span>Analyse Ollama en cours…</span></div>
                    </div>
                    <p class="hint">Glisser : créer une boîte · Cliquer : sélectionner · Glisser une boîte : déplacer · Poignées : redimensionner · Suppr : supprimer.</p>
                </section>
                <section class="editor" aria-label="Édition des annotations">
                    <div class="editor-tabs" role="tablist" aria-label="Sections d’annotation">
                        <button id="editor-tab-description" type="button" role="tab" aria-controls="editor-panel-description" aria-selected="true">Description</button>
                        <button id="editor-tab-entities" type="button" role="tab" aria-controls="editor-panel-entities" aria-selected="false" tabindex="-1">Entités</button>
                        <button id="editor-tab-relations" type="button" role="tab" aria-controls="editor-panel-relations" aria-selected="false" tabindex="-1">Relations</button>
                        <button id="editor-tab-context" type="button" role="tab" aria-controls="editor-panel-context" aria-selected="false" tabindex="-1">Contexte</button>
                    </div>
                    <div id="editor-panel-description" class="editor-tab-panel" role="tabpanel" aria-labelledby="editor-tab-description">
                        <fieldset class="editor-fields" aria-label="Champs d’annotation">
                        <div class="panel">
                            <h2>Identification</h2>
                            <label for="identity-name">Personnage ou personnalité reconnue</label><input id="identity-name" placeholder="Nom complet, si reconnu avec confiance">
                            <label for="identity-work">Œuvre ou contexte</label><input id="identity-work" placeholder="Anime, manga, film ou rôle public">
                            <p class="hint">Renseignez l’identité et l’œuvre uniquement si elles sont reconnues avec confiance.</p>
                            <label for="character-species">Espèce</label><input id="character-species" placeholder="Humaine, animale, mythologique ou fantastique">
                            <label for="character-locomotion">Catégorie de locomotion ou appui</label><input id="character-locomotion" placeholder="Plantigrade, digitigrade, ongligrade, quadrupède…">
                            <label for="character-anatomy">Description anatomique visible</label><textarea id="character-anatomy" rows="4" placeholder="Silhouette, membres, pieds ou sabots, queue, ailes, poitrine, organes génitaux visibles…"></textarea>
                        </div>
                        <div class="panel">
                            <h2>Description naturelle</h2><label for="caption">Description principale</label><textarea id="caption" rows="5" placeholder="Si vous reconnaissez le personnage, nommez-le ainsi que son œuvre, puis décrivez les éléments visibles…"></textarea><label for="alternatives">Descriptions alternatives (une par ligne)</label><textarea id="alternatives" rows="2"></textarea>
                            <p id="media-info" class="hint"></p>
                        </div>
                        <div id="temporal-editor" class="panel" hidden>
                            <h2>Segments / transcription</h2>
                            <p>Début et fin en secondes. Écoutez ou visionnez le média, puis ajoutez une annotation.</p><button id="add-segment" type="button">+ Segment à la position courante</button>
                            <div id="segments"></div>
                        </div>
                        </fieldset>
                    </div>
                    <div id="editor-panel-entities" class="editor-tab-panel" role="tabpanel" aria-labelledby="editor-tab-entities" hidden>
                        <fieldset class="editor-fields" aria-label="Champs d’annotation">
                        <div class="panel">
                            <h2>Simulation des attaches</h2><label class="check"><input id="simulate-links" type="checkbox"> Vérifier les liens squelette → entité</label>
                            <p class="hint">Estimation géométrique à partir des points, boîtes et masques : elle aide à vérifier le placement, sans reconnaître le contenu de l’image. Les racines vérifient aussi l’attache à l’entité propriétaire.</p><label for="link-tolerance">Tolérance (% de la diagonale de l’image)</label><input id="link-tolerance" type="number" min="0" max="10" step="0.5" value="3">
                            <div id="link-results" aria-live="polite"></div>
                        </div>
                        <div class="panel annotation-toolbar">
                            <h2>Outils d’annotation</h2>
                            <div class="row"><button id="draw" type="button">Nouvelle boîte</button><button id="draw-mask" type="button">Masque de décor</button><button id="draw-mask-points" type="button">Contour par points</button><button id="draw-ocr" type="button">Zone OCR</button><button id="remove-box" type="button">Supprimer la sélection</button></div>
                            <div class="row track-tools"><label for="track-identity">Identité suivie</label><select id="track-identity" aria-label="Identité suivie">
                                    <option value="">Choisir une identité suivie</option>
                                </select><button id="draw-track-occurrence" type="button">Tracer une occurrence</button></div>
                            <p class="hint">Les identités suivies sont partagées entre les images du dataset.</p><datalist id="track-identities"></datalist>
                        </div>
                        <div class="panel">
                            <div class="row between">
                                <h2>Entités</h2><button id="add-entity">+ Entité</button>
                            </div>
                            <div id="entities"></div>
                        </div>
                        </fieldset>
                    </div>
                    <div id="editor-panel-relations" class="editor-tab-panel" role="tabpanel" aria-labelledby="editor-tab-relations" hidden>
                        <fieldset class="editor-fields" aria-label="Champs d’annotation">
                        <div class="panel">
                            <div class="row between">
                                <h2>Attributs</h2><button id="add-attribute">+ Attribut</button>
                            </div>
                            <div id="attributes"></div>
                        </div>
                        <div class="panel">
                            <div class="row between">
                                <h2>Relations</h2><button id="add-relation">+ Relation</button>
                            </div>
                            <div id="relations"></div>
                        </div>
                        </fieldset>
                    </div>
                    <div id="editor-panel-context" class="editor-tab-panel" role="tabpanel" aria-labelledby="editor-tab-context" hidden>
                        <fieldset class="editor-fields" aria-label="Champs d’annotation">
                        <div class="panel">
                            <h2>Éclairage et composition</h2><label for="light-description">Éclairage</label><textarea id="light-description" rows="2"></textarea><label for="light-source">Source</label><input id="light-source"><label for="light-target">Cible</label><input id="light-target"><label for="composition">Composition</label><textarea id="composition" rows="2"></textarea>
                        </div>
                        <div class="panel">
                            <h2>Vérification</h2><label class="check"><input id="caption-verified" type="checkbox"> Description vérifiée</label><label class="check"><input id="relations-verified" type="checkbox"> Relations vérifiées</label>
                        </div>
                        </fieldset>
                    </div>
                </section>
            </main>
        </section>
                    <section id="configuration-page" aria-label="Configuration des agents" hidden>
                        <div class="panel">
                            <h2>Agents locaux</h2>
                            <p>Réglages conservés dans cette session du navigateur, communs aux datasets ouverts.</p>
                            <label class="check"><input id="agent-vision" type="checkbox"> Agent de vision et préremplissage</label>
                            <label class="check"><input id="agent-ocr" type="checkbox"> Reconnaissance du texte dans les images (OCR)</label>
                            <label class="check"><input id="agent-pose" type="checkbox"> Assistance de positionnement du squelette</label>
                            <label for="agent-url">Adresse du service Ollama local</label><input id="agent-url" placeholder="http://127.0.0.1:11434">
                            <label for="agent-model">Modèle de vision</label><select id="agent-model" required></select>
                            <button id="agent-model-refresh" type="button">Actualiser les modèles Ollama</button>
                            <p id="agent-model-status" class="hint" role="status" aria-live="polite"></p>
                            <label for="agent-resize-height">Hauteur maximale des images pour Ollama (pixels)</label><input id="agent-resize-height" type="number" min="1" max="1024" step="1" required>
                            <p class="hint">Proportions conservées, sans agrandir les petites images. La largeur reste limitée à 1024 pixels ; la hauteur peut donc être inférieure à la valeur choisie pour les images très larges.</p>
                            <label for="agent-context">Contexte initial (tokens)</label><input id="agent-context" type="number" min="1024" max="65536">
                            <label for="agent-timeout">Délai maximal (secondes)</label><input id="agent-timeout" type="number" min="10" max="600">
                            <label for="agent-system-prompt">Prompt système du préremplissage</label>
                            <textarea id="agent-system-prompt" rows="8" maxlength="16000" placeholder="Consignes envoyées au modèle pour le préremplissage."></textarea>
                            <p class="hint">Les consignes par défaut du préremplissage sont affichées et modifiables. Un prompt personnalisé est aussi utilisé pour l’assistance de pose. Cliquez sur Appliquer les réglages pour les enregistrer dans l’index du dataset.</p>
                            <label for="agent-temperature">Température</label><input id="agent-temperature" type="number" min="0" max="2" step="0.05">
                            <p class="hint">Un modèle doit être installé dans Ollama. L’OCR utilise Tesseract. Le contexte peut être augmenté une fois automatiquement en cas de dépassement.</p>
                            <button id="agent-save" type="button">Appliquer les réglages</button>
                            <button id="agent-reload" type="button">Recharger les réglages</button>
                            <p id="agent-status" role="status" aria-live="polite"></p>
                        </div>
                    </section>
    </section>
</body>

</html>