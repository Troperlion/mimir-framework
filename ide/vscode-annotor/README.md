# Annotor — aperçu d’items dans VS Code

Cette extension ajoute un **éditeur dans l’onglet central**, à la place de l’aperçu
d’image pour l’item choisi. Elle fonctionne localement et sans serveur PHP.

## Utilisation

1. Ouvrir une image ou son JSON Annotor.
2. Cliquer sur l’icône **œil** dans la barre de titre de l’éditeur (la rangée
   d’actions en haut à droite de l’onglet), ou lancer **Annotor : Visualiser cet item**.
3. Autre accès : clic droit dans l’explorateur, ou **Ouvrir avec… → Annotor — Item
   et annotations**.

Les éditeurs habituels restent les choix par défaut. L’extension ne change pas
les associations de fichiers ni les paramètres de l’utilisateur. Le bouton
**JSON** revient à l’éditeur de texte ; **Actualiser** relit les fichiers.

## Deux pages séparées

- **Fichiers** est la page dédiée à la navigation dans un dataset : filtres,
  recherche, dossiers et ouverture des items.
- **Annotation** est la page dédiée à la consultation du média, des calques et
  des entités. Le bouton **Fichiers** permet de choisir un `dataset.index.json`.
- Depuis **Fichiers**, **Annoter un fichier** ouvre un item dans la page
  **Annotation**. Les deux pages sont des onglets distincts et restent utilisables
  côte à côte.

Les commandes **Annotor : Ouvrir la page Fichiers** et
**Annotor : Ouvrir la page Annotation** sont également disponibles dans la palette
de commandes. La mise en page s’adapte aux panneaux étroits de VS Code ; les filtres,
la recherche et la liste de fichiers restent accessibles sur petit écran.

## Affichage

- Images : boîtes, polygones/masques image, squelettes `points/parent/edges`, points
  nommés, repères main/pied et flèches de direction, maillage facial et relations.
- Rôles et identités suivies : mêmes couleurs et géométrie de présentation que
  dans Annotor, via les helpers partagés `overlays.js` et `skeleton-model.js`.
- Calques masquables, visibilité par entité, sélection et données complètes d’une
  entité. Les positions `null` restent **non placées** ; rien n’est inventé.
- Zoom et ajustement au panneau. Les coordonnées restent normalisées sur le média
  entier, avec son vrai rapport largeur/hauteur.
- Média centré dans le panneau central, outils et calques dans le panneau latéral
  gauche, informations d’annotation dans le panneau droit. Les panneaux latéraux
  défilent indépendamment ; Résumé, Entités et Relations sont regroupés en onglets.
- Textes UTF-8 : surbrillance des `text_span`, dont les indices sont des caractères
  Unicode et non des octets ou unités UTF-16.
- Audio/vidéo : lecteur local et segments temporels cliquables. Les codecs et
  certains formats d’image (TIFF/HEIC, notamment) dépendent du moteur de VS Code ;
  si le décodage échoue, les annotations restent consultables.
- Description, alternatives, attributs, relations, composition et qualité.
- Si le sidecar contient une identité reconnue dans `identity.name` et, le cas
  échéant, son œuvre dans `identity.work`, celles-ci sont mises en évidence dans
  l’onglet Résumé. Cette information reste facultative.

Le JSON doit être un item Annotor natif contenant `captions` et `entities`.
Un JSON ordinaire n’est pas assimilé à une annotation. Sans JSON voisin, seul le
média est montré ; aucun fichier n’est créé. L’exemple fourni fonctionne depuis
`examples/personnage_exemple.jpg` **ou** `examples/personnage_exemple.json`.

L’aperçu est en **lecture seule**. Les modifications du JSON, y compris les
changements non enregistrés dans l’éditeur, se reflètent dans l’aperçu. Les médias
et masques sont surveillés. Aucun déplacement de point, réécriture, conversion,
serveur, téléchargement ou interprétation des descriptions n’est effectué.

## Installation locale

```sh
python3 ide/vscode-annotor/build_vsix.py
code --install-extension ide/vscode-annotor/dist/annotor-viewer-1.0.0.vsix --force
```

Si la commande n’apparaît pas encore, lancer **Développeur : Recharger la fenêtre**.
L’extension `mimir-local.annotor-viewer` ne dépend d’aucune autre extension.
Pour le développement : VS Code avec
`--extensionDevelopmentPath=/chemin/vers/ide/vscode-annotor`.

## Limites et données locales

Le média est résolu via `image` ou le nom du JSON voisin, selon la convention
Annotor `photo.jpg ↔ photo.json`. Les références relatives à la racine d’un dossier
ouvert sont aussi acceptées. Une référence vers un autre média n’est pas appliquée
à l’image ouverte. Les chemins lexicaux des liens symboliques sont conservés.
Les URL distantes et les chemins sortant des dossiers ouverts ou de celui de
l’item sont refusés. Les ressources webview sont limitées aux fichiers locaux
résolus ; les textes sont construits avec `textContent`, sous une CSP restrictive.
Les JSON et textes sont limités respectivement à 16 et 4 Mio, avec erreur explicite
au-delà. Les formats du composeur `boxes/normalized` demandent d’abord un import
par Annotor. L’extension n’effectue aucune réparation silencieuse.

## Validation

```sh
cd ide/vscode-annotor
npm test
node tests/browser.cjs
```

Les tests de modèle couvrent le vrai exemple, les positions nulles/directions,
les liens symboliques, les chemins contenant `%`, les racines locales, les textes
Unicode, l’absence d’écriture et les références invalides. Le test Chrome utilise
le même rendu qu’une webview. Le test d’hôte VS Code est lancé avec un profil et
un dossier d’extensions temporaires (`tests/extension-host.cjs`).

API de référence : [Custom Editors](https://code.visualstudio.com/api/extension-guides/custom-editors)
et [Webviews](https://code.visualstudio.com/api/extension-guides/webview).

La GPL-2.0-only du dépôt et sa notice `COPYRIGHT` sont incluses dans le VSIX.
Les copies des deux helpers Annotor
sont synchronisées par `build_vsix.py` ; les sources originales ne sont pas modifiées.

## Gestionnaire de dataset

Ouvrir `dataset.index.json` affiche automatiquement **Annotor — Gestionnaire de
dataset** dans l’éditeur central. Si une association personnelle force le JSON,
utiliser **Ouvrir avec… → Annotor — Gestionnaire de dataset**, ou l’icône œil.

La vue parcourt uniquement les fichiers indexés : profils, partitions,
arborescence des dossiers, recherche par nom/chemin et pagination de 100 entrées.
Les dossiers et fichiers sont regroupés séparément dans la liste.
Cliquer sur un fichier ouvre son aperçu dans un onglet à côté du gestionnaire ;
le bouton **JSON** ouvre le fichier d’annotations référencé. **Index JSON**
permet de consulter la source, et **Actualiser** recharge l’index. Les modifications
non enregistrées et les changements du fichier sont également pris en compte.

Le gestionnaire est en lecture seule : aucune suppression, copie, modification
ou réécriture du dataset. Les références sont résolues relativement au dossier
contenant l’index, sans parcours récursif du disque ; les liens symboliques
conservent leurs chemins lexicaux. Un fichier absent est signalé à l’ouverture.
