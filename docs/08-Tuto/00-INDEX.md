# Tutoriels et parcours de maîtrise

Les tutoriels couvrent l’utilisation du framework et l’extension de son moteur.
Choisissez un niveau et un objectif, puis suivez les étapes, leurs vérifications
et les exercices. Chaque atelier précise ses besoins en données, checkpoints,
compilation et matériel. Les ateliers d’extension commencent par un exemple
utilisable, puis distinguent le travail intermédiaire, avancé et expert.

## Règle de définition des architectures

Les architectures du registre sont écrites en C/C++ dans une classe dérivée
de `Model`. JavaScript permet aussi de composer un prototype avec `nn.Module`
ou `nn.Sequential`, puis de construire son graphe natif. Lua et JSON
sélectionnent, configurent et exécutent les modèles. MPK transporte
l’architecture sans les poids ; sa prise en charge des graphes reste partielle. Le
[contrat des architectures](../07-Devs/08-Architecture-Contract.md) s’applique à
tous les parcours.

## Choisir son niveau

| Niveau | Point de départ | Résultat visé |
| --- | --- | --- |
| 1 — Découverte | Vous savez ouvrir un terminal. | Lancer et inspecter un modèle enregistré sans dataset. |
| 2 — Pratique | Vous savez modifier une option. | Préparer des données, entraîner, valider, reprendre et inférer. |
| 3 — Autonomie | Vous savez gérer un checkpoint et lire une loss. | Reproduire et comparer les runs, leurs ressources et leurs métriques. |
| 4 — Développement de modèles | Vous connaissez C++ et les formes de tenseurs. | Ajouter une classe dérivée de `Model` et vérifier ses gradients. |
| 5 — Expertise moteur | Vous savez développer un backward ou un kernel. | Étendre les runtimes et prouver leur conformité numérique. |

Votre niveau peut varier selon le sujet. Les
[parcours détaillés](../01-Getting-Started/06-Learning-Paths.md) proposent des
critères de passage et des exercices.

## Parcours guidés

### Niveau 1 — Du terminal au checkpoint

1. [Installer et configurer Mímir](10-Tuto-Installation-Configuration.md).
2. [Comprendre le framework en trois étapes](01-Cours-Framework-3-Etapes.md).
3. [Écrire un script Lua et entraîner sur des données synthétiques](03-Tuto-Coder-Script.md).
4. [Passer du registre au checkpoint sans dataset](08-Tuto-Registre-Pipeline-Checkpoint.md).

Vous avez terminé lorsque vous distinguez architecture C++, configuration,
script de run et poids sauvegardés. Le script de l’atelier 03 rend une mise
à jour observable sans dataset ; l’atelier 10 transforme ses choix en fichier
de configuration réutilisable.

### Prototyper directement en JavaScript

Le [tutoriel 18 — Architecture JavaScript](18-Tuto-Architecture-JavaScript.md)
montre comment composer des couches dans un script, écrire un `forward`,
calculer les gradients natifs et exporter un MPK source ou binaire. Les poids
sont sauvegardés séparément, puis rechargés avec l’architecture.
La [référence JS](../03-API-Reference/21-JavaScript-API.md) décrit les couches,
les formes fixes et les limites de cette API FLOAT32.

### Niveau 2 — Un apprentissage observable

1. [Préparer les données et le tokenizer](11-Tuto-Donnees-Tokenizer.md).
2. [Entraîner, valider, reprendre et inférer](12-Tuto-Entrainement-Validation-Reprise-Inference.md).
3. [Observer et diagnostiquer un run](14-Tuto-Viz-Metriques-Diagnostic.md).
4. [Choisir une famille de modèles](13-Tuto-Familles-De-Modeles.md).
5. Essayer un [optimiseur existant](19-Tuto-Ajouter-Optimiseur.md) et comparer
   les [losses de reconstruction](20-Tuto-Ajouter-Loss-Reconstruction.md),
   en suivant seulement leurs premiers niveaux.

Vous avez terminé lorsque vous retrouvez les entrées, le tokenizer, les
métriques train/validation et le checkpoint d’un même run.

### Niveau 3 — Reproduire et comparer

1. [Rejouer le cycle d’apprentissage](12-Tuto-Entrainement-Validation-Reprise-Inference.md)
   avec un seul changement de configuration.
2. [Mesurer mémoire, performances et routage](15-Tuto-Memoire-Performances-Runtimes.md).
3. [Étudier les profils de compilation, AMP et DDP](16-Tuto-Compilation-Portabilite-AMP-DDP.md).
4. [Générer un rapport et lire ses preuves](22-Tuto-Generer-Lire-Rapports.md).
5. [Configurer le suivi HTOP/Viz](21-Tuto-Modifier-HTOP-Viz.md).
6. [Automatiser scripts, exports et vérifications](17-Tuto-Scripting-Exports-Tests-Contribution.md).

Vous avez terminé lorsque vous distinguez backend compilé, initialisé, annoncé
comme natif et réellement utilisé par une opération.

### Niveau 4 — Ajouter une architecture native

1. Lire le [contrat de définition](../07-Devs/08-Architecture-Contract.md).
2. [Ajouter une classe dérivée de Model](02-Tuto-Ajouter-Modele.md).
3. Étudier [couches, formes et connexions](../07-Devs/02-Building-Models-And-Layers.md).
4. [Suivre le contrat d’une opération et de son backward](05-Tuto-Ajouter-Op.md).
5. [Valider un VAEConv et son prior sans dataset](07-Tuto-VAEConv-Sans-Dataset.md).
6. Ajouter une [loss de reconstruction](20-Tuto-Ajouter-Loss-Reconstruction.md)
   ou un [optimiseur](19-Tuto-Ajouter-Optimiseur.md) avec son oracle numérique.

Vous avez terminé lorsque votre classe est créée par le registre, que les
gradients atteignent ses paramètres et qu’un checkpoint recharge ses résultats.

### Niveau 5 — Étendre le moteur

1. [Modifier ou ajouter un runtime](04-Tuto-Modifier-Ou-Ajouter-Runtime.md).
2. [Implémenter et tester une opération](05-Tuto-Ajouter-Op.md).
3. [Mesurer planner, mémoire et kernels](15-Tuto-Memoire-Performances-Runtimes.md).
4. [Vérifier les configurations matérielles et distribuées](16-Tuto-Compilation-Portabilite-AMP-DDP.md).
5. [Modifier une métrique ou une commande HTOP/Viz](21-Tuto-Modifier-HTOP-Viz.md).
6. [Étendre un bridge ou en ajouter un](23-Tuto-Etendre-Ajouter-Bridge.md).
7. [Préparer les tests et la contribution](17-Tuto-Scripting-Exports-Tests-Contribution.md).

Un résultat CPU ne valide pas un GPU. Une compilation AMP/DDP ne prouve pas que
le run les utilise. Les tutoriels séparent les preuves propres à chaque
environnement.

## Couverture des demandes et progression

Chaque ligne mène à un résultat concret. Vous pouvez lire le premier niveau
sans réaliser immédiatement l’extension avancée. Les types et algorithmes
pédagogiques à ajouter sont signalés dans leur atelier ; ils ne sont pas des
fonctionnalités déjà disponibles.

| Sujet et atelier | Débutant | Intermédiaire | Avancé / expert |
| --- | --- | --- | --- |
| [Utiliser Mímir — 08](08-Tuto-Registre-Pipeline-Checkpoint.md) | Créer et inspecter un modèle | Allouer, exécuter et sauvegarder | Expliquer les artefacts et vérifier la reprise |
| [Écrire un script — 03](03-Tuto-Coder-Script.md) | Exécuter un petit entraînement synthétique | Lire les arguments et contrôler les gradients | Orchestrer reprise, métriques et erreurs |
| [Écrire une configuration — 10](10-Tuto-Installation-Configuration.md) | Lancer avec les valeurs choisies | Déplacer les options dans JSON | Vérifier priorités, environnement et reproductibilité |
| [Créer un modèle depuis une classe — 02](02-Tuto-Ajouter-Modele.md) | Lire la configuration d’une classe enregistrée | Construire la topologie C++ | Enregistrer, entraîner et recharger la classe |
| [Écrire un runtime — 04](04-Tuto-Modifier-Ou-Ajouter-Runtime.md) | Suivre Add et ses gradients | Exécuter un runtime CPU par le routeur | Intégrer la famille et prouver le port matériel |
| [Ajouter une opération — 05](05-Tuto-Ajouter-Op.md) | Calculer sortie et gradient attendus | Implémenter TutorialCube sur CPU | Intégrer autograd, modèle, formats et runtimes |
| [Ajouter un optimiseur — 19](19-Tuto-Ajouter-Optimiseur.md) | Observer SGD sur un petit MLP | Suivre état, scheduler et dispatch | Ajouter SignSGD, checkpoint et refus device |
| [Ajouter une loss de reconstruction — 20](20-Tuto-Ajouter-Loss-Reconstruction.md) | Choisir MSE, MAE ou Huber | Vérifier un gradient natif | Ajouter LogCosh, réduction, sélecteurs et port device |
| [Modifier HTOP/Viz — 21](21-Tuto-Modifier-HTOP-Viz.md) | Configurer le suivi | Publier une métrique commune | Relier réglage, rendu et événements |
| [Générer et lire un rapport — 22](22-Tuto-Generer-Lire-Rapports.md) | Produire HTML, Markdown et texte | Lire courbes, graphe et checkpoint | Vérifier provenance et export pendant le run |
| [Étendre ou ajouter un bridge — 23](23-Tuto-Etendre-Ajouter-Bridge.md) | Exécuter une API disponible | Suivre arguments, résultat et erreur | Relier le contrat natif, les adaptateurs et leurs tests |

## Trouver un atelier par aspect

| Aspect | Atelier | Référence |
| --- | --- | --- |
| Installation, CLI, configuration JSON et `env` | [10 — Installation](10-Tuto-Installation-Configuration.md) | [CLI](../01-Getting-Started/03-CLI.md) |
| Modèle, registre et cycle de vie | [08 — Registre au checkpoint](08-Tuto-Registre-Pipeline-Checkpoint.md) | [02 — Classe native](02-Tuto-Ajouter-Modele.md) |
| Lua, arguments et scripts | [03 — Script Lua](03-Tuto-Coder-Script.md) | [17 — Automatisation](17-Tuto-Scripting-Exports-Tests-Contribution.md) |
| Composition objet JS, gradients et export MPK | [18 — Architecture JavaScript](18-Tuto-Architecture-JavaScript.md) | [API JavaScript](../03-API-Reference/21-JavaScript-API.md) |
| Texte, images, audio, vidéo, annotations | [11 — Données](11-Tuto-Donnees-Tokenizer.md) | [Données et formats](../02-User-Guide/03-Data.md) |
| BPE, vocabulaire et contexte | [11 — Tokenizer](11-Tuto-Donnees-Tokenizer.md) | [Tokenizer et encodeur](../02-User-Guide/07-Tokenizer-Encoder.md) |
| Loss, gradients, optimiseur et validation | [12 — Apprentissage](12-Tuto-Entrainement-Validation-Reprise-Inference.md) | [Autograd](../04-Architecture-Internals/13-Autograd-Gradients.md) |
| Optimiseurs, moments, scheduler et reprise | [19 — Ajouter un optimiseur](19-Tuto-Ajouter-Optimiseur.md) | [Checkpoints](../02-User-Guide/08-Checkpoints.md) |
| Reconstruction, réduction et dérivée de loss | [20 — Ajouter une loss](20-Tuto-Ajouter-Loss-Reconstruction.md) | [Autograd](../04-Architecture-Internals/13-Autograd-Gradients.md) |
| Reprise, checkpoints et inférence | [12 — Apprentissage](12-Tuto-Entrainement-Validation-Reprise-Inference.md) | [Checkpoints](../02-User-Guide/08-Checkpoints.md) |
| Causal LM, Transformer, T5 et VAE texte | [13 — Familles](13-Tuto-Familles-De-Modeles.md) | [Guide causal](../02-User-Guide/12-Transformer-GPT.md) |
| Vision, VAEConv, convolutions 2D/3D/4D | [07 — VAEConv](07-Tuto-VAEConv-Sans-Dataset.md) | [13 — Familles](13-Tuto-Familles-De-Modeles.md) |
| Diffusion, Lumen et conditionnement | [13 — Familles](13-Tuto-Familles-De-Modeles.md) | [Diffusion](../02-User-Guide/13-Diffusion.md) |
| Viz, Htop, tips et projection 3D | [14 — Observation](14-Tuto-Viz-Metriques-Diagnostic.md) | [Projection 3D](../02-User-Guide/18-Projection-3D.md) |
| Configuration et extension de HTOP/Viz | [21 — Modifier HTOP/Viz](21-Tuto-Modifier-HTOP-Viz.md) | [14 — Observation](14-Tuto-Viz-Metriques-Diagnostic.md) |
| Rapports HTML, Markdown, texte et provenance | [22 — Générer et lire un rapport](22-Tuto-Generer-Lire-Rapports.md) | [17 — Automatisation](17-Tuto-Scripting-Exports-Tests-Contribution.md) |
| RAM, allocator et scratchpads | [15 — Mémoire](15-Tuto-Memoire-Performances-Runtimes.md) | [Gestion mémoire](../02-User-Guide/09-Memory.md) |
| Planner, calibration, fusion, benchmarks | [15 — Performances](15-Tuto-Memoire-Performances-Runtimes.md) | [Planner](../04-Architecture-Internals/22-Planning.md) |
| CPU/SIMD, Vulkan, OpenCL, CUDA et ROCm | [15 — Runtimes](15-Tuto-Memoire-Performances-Runtimes.md) | [16 — Compilation](16-Tuto-Compilation-Portabilite-AMP-DDP.md) |
| AMP, dtypes et DDP/MPI | [16 — AMP et DDP](16-Tuto-Compilation-Portabilite-AMP-DDP.md) | [Variables d’environnement](../03-API-Reference/22-Environment-Variables.md) |
| Layers et parité numérique | [05 — Opération](05-Tuto-Ajouter-Op.md) | [Contrats des ops](../04-Architecture-Internals/14-Layers-And-Ops.md) |
| Nouveaux backends et dispatcher | [04 — Runtime](04-Tuto-Modifier-Ou-Ajouter-Runtime.md) | [Développement runtime](../07-Devs/04-Runtime-Development.md) |
| SafeTensors, RawFolder, DebugJSON et bridges | [17 — Scripting et exports](17-Tuto-Scripting-Exports-Tests-Contribution.md) | [Scripting](../03-API-Reference/00-Scripting-Contract.md) |
| API de langage et ajout de bridge | [23 — Étendre ou ajouter un bridge](23-Tuto-Etendre-Ajouter-Bridge.md) | [Contrat de scripting](../03-API-Reference/00-Scripting-Contract.md) |
| MPK expérimental | [09 — Explorer MPK](09-Tuto-Creer-MPK.md) | [Format et limites](../02-User-Guide/15-MPK.md) |
| Tests, documentation, CI et contribution | [17 — Vérifier et contribuer](17-Tuto-Scripting-Exports-Tests-Contribution.md) | [Contribution](../06-Contributing/01-Contributing.md) |

Les fonctions partielles, dont certains chemins TPU/FPGA, les bridges optionnels
et les architectures placeholders, sont abordées avec leur statut réel dans la
[carte de maturité](../00-PROJECT-STATUS.md).

## Utiliser chaque atelier

1. Vérifier les prérequis et la disponibilité des données ou du matériel.
2. Lancer le cas minimal et conserver configuration et sorties.
3. Comparer au résultat attendu, puis réaliser les exercices.
4. Modifier un paramètre à la fois et expliquer l’effet observé.
5. Consulter la référence liée pour adapter l’atelier à son propre projet.

Les cas sans dataset valident le fonctionnement, pas la qualité d’un modèle
entraîné. Les recettes d’installation et les longues sessions d’entraînement
doivent être choisies pour votre environnement.

## Étapes suivantes

- [Installation et première configuration](10-Tuto-Installation-Configuration.md)
- [Parcours détaillés par niveau](../01-Getting-Started/06-Learning-Paths.md)
- [Index général](../00-INDEX.md)
