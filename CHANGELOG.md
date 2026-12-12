# Changelog

Toutes les modifications notables du Mímir Framework sont documentées ici.

Le format est basé sur [Keep a Changelog](https://keepachangelog.com/fr/1.0.0/),
et ce projet adhère au [Semantic Versioning](https://semver.org/lang/fr/).

## [Non publié]

### Bare metal : profils, consoles et fournisseurs statiques

- Questionnaire matériel dans `config.sh`, profil `hardware.json`, choix CPU,
  interfaces, pilotes et chemin facultatif du périphérique externe.
- Console série interactive, menu TUI et console Lua du vrai Mímir ; terminal
  framebuffer logiciel sur PC, avec entrées PS/2 ou HID UEFI.
- Archives GPU statiques du développeur vérifiées par architecture ELF,
  symboles et SHA256 ; factories `AbstractRuntime`, disponibilité `Model` et
  routage natif, sans activation automatique des SDK GPU de l'hôte.
- Pilote e1000 PC avec ARP, IPv4, ICMP et console UDP ; possibilité de fournir
  des archives réseau freestanding pour la cible. Aucun TCP/DHCP/Wi-Fi/SSH
  dans le pilote intégré ; console UDP réservée à un réseau isolé.
- Écriture externe PC BIOS/UEFI facultative après compilation, confirmation
  exacte du chemin et relecture SHA256 ; aucune écriture en configuration
  non interactive. Les sorties BSP ARM/RISC-V/Pi restent des fichiers à intégrer.
- Validation QEMU BIOS/UEFI avec menu, Lua, entraînement, gradients, AdamW et
  checkpoint ; lien et routage des fournisseurs testés avec une implémentation
  simulée, sans validation GPU physique. Voir le [guide bare metal](docs/01-Getting-Started/08-Baremetal.md).

### Arcade baremetal : lisibilité et entrées des PC portables

- Rendu à la résolution physique du framebuffer, police embarquée de 48 pixels
  avec filtrage de couverture et coordonnées souris alignées sur le rendu.
- Démarrage UEFI 64 bits conservant les services du firmware ; clavier USB HID
  avec vrais appuis/relâchements et combinaisons, souris boot et pointeurs HID
  génériques, hubs, protocoles Simple/AbsolutePointer pour les touchpads exposés
  par le firmware.
- Sélection GOP native par EDID avec `--video-mode auto`, préférence explicite
  possible ; adresse, pitch et format RGB du mode réellement actif utilisés.
- Allocation explicite des arènes UEFI, déplacement des modules, application
  statique liée à 32 Mio et restauration du contexte processeur lors des appels
  au firmware. Le chemin BIOS/PS2 reste disponible.
- Profils clavier `fr` (AZERTY) et `us`, préférence de résolution configurable,
  tests graphiques et scénarios QEMU USB avec contrôleur PS/2 désactivé.
- Clavier interne et interfaces clavier USB utilisables ensemble, y compris
  avec un récepteur composite ; agrégation des touches et boutons maintenus,
  prise en charge explicite du contrôleur i8042 après arrêt de ses pilotes EFI.
- Sauvegardes temporaires en RAM si aucun disque IDE compatible n'est disponible,
  avec message explicite dans l'interface ; initialisation d'un disque inconnu
  toujours refusée.
- Validation QEMU : souris/hub/tablette USB, Arcade réel en 2560×1600 et sortie
  Échap, dix vues BIOS ; sonde de 128 polls vérifiant XMM/YMM, x87, MXCSR,
  FS/GS et registres non volatils autour des appels EFI. Voir les
  [tests baremetal](examples/arcade/baremetal/tests/README.md).

### Formatage C/C++ avec Prettier

- Adaptateur local Prettier pour C/C++ et CUDA, fondé sur `clang-format`,
  avec Prettier 3.7.4 verrouillé dans les dépendances de développement.
- Style partagé : quatre espaces, 100 colonnes, ordre des inclusions et
  contenu des chaînes conservés ; dépendances tierces et sorties générées exclues.
- Commandes `npm run format:cpp`, `format:cpp:check` et `test:format:cpp` ;
  presets VS Code et génération IDE configurés pour Prettier en C/C++.
- Sources C/C++ du projet reformatées ; tests sur macros, chaînes embarquées,
  inférence du langage, CLI et idempotence. Voir le [guide IDE](ide/README.md).

### Réorganisation des scripts par langage

- Déplacement vers `scripts/{lua,js,python,bash,cpp,csharp,rust}/`, puis par
  catégorie ; conservation des noms, arguments et API des scripts.
- Regroupement des manifestes JSON avec leur générateur dans
  `scripts/python/docs/` ; guides des benchmarks et de l'inférence conservés
  dans leurs catégories Lua.
- Actualisation des références du dépôt, des lanceurs, des configurations,
  des outils et de la documentation. Les anciens chemins ne disposent pas de
  wrappers de compatibilité ; les commandes personnelles doivent être adaptées.
- Nouveau point d'entrée d'entraînement Lumen :
  `scripts/lua/training/train_lumen_diffusion.lua`. L'arborescence et les
  commandes Python/Bash sont décrites dans le [guide des scripts](scripts/README.md).

### Correction de la licence

- Remplacement du texte personnalisé de `LICENSE` par le texte intégral
  standard GPL-2.0 ; choix `GPL-2.0-only` déclaré dans `COPYRIGHT`.
- Suppression des restrictions d'usage commercial et des mentions de double
  licence dans les notices actuelles. Les licences et attributions propres aux
  composants tiers restent conservées.
- Synchronisation des notices distribuées avec les extensions IDE, les
  installations CMake et les instantanés Colab.

État de développement au **2026-12-12**, après la version 3.7.0. Les résultats
historiques des versions ci-dessous ne constituent pas une revalidation des
nouveaux chemins matériels. Les commandes et limites actuelles sont regroupées
dans l'[état du projet](docs/00-PROJECT-STATUS.md).

### Compilation native, statique et firmware

- Sélecteur architecture/destination dans `config.sh`, avec choix interactif,
  tableau `--print-targets`, options CLI et profils Linux croisés. Les choix
  d'IDE restent intégrés au parcours natif.
- Construction du cœur Mímir C++/Lua autonome sur PC x86_64 BIOS/UEFI,
  ARM64 et RISC-V 64, avec formats de démarrage, runtime embarqué, scripts
  inclus explicitement et stockage persistant selon le BSP.
- Profils Raspberry Pi 3/4/5 et matrice des appareils. Les validations QEMU
  documentées restent distinctes du matériel physique ; Pi 5 reste en
  compilation seule et les téléphones Huawei/Samsung demandent un BSP précis.
- Arcade propose aussi une compilation Linux statique et un backend logiciel
  pour les images de démarrage. Voir les [formats et limites](firmware/README.md)
  et le [constructeur Arcade autonome](examples/arcade/baremetal/README.md).

### Adaptateurs LoRA et DoRA

- Création, entraînement, inspection, sauvegarde/chargement SafeTensors,
  fusion et retrait d'adaptateurs via les six méthodes `Mimir.Model.*adapter*`.
  Les matrices compatibles du modèle de base peuvent rester gelées.
- Gradients et paramètres des adaptateurs intégrés à l'optimiseur natif ;
  reprise de l'état, validation des cibles et de la topologie, gestion des
  matrices renommées par les imports.
- Exemples Lua et tests de gradients, de fusion, de sérialisation et de reprise
  dans la [référence LoRA/DoRA](docs/03-API-Reference/26-LoRA-DoRA.md).

### Bridges et aides IDE

- Session native commune à JS, Rust, C# et REST, fondée sur le registre Lua :
  modèle, optimiseur, tokenizer, dataset et configuration conservés entre appels.
  Alias, arguments optionnels et retours Lua complets sont exposés aux clients.
- Transport des entiers signés 64 bits, NaN/infinis/zéro négatif, chaînes UTF-8
  avec NUL, chaînes binaires, tables mixtes et fonctions natives retournées.
  Contrôles de session, de profondeur et récupération après requête invalide.
- SDK Rust sans dépendances externes, SDK C# compilable et façade des méthodes,
  déclarations JavaScript et stubs Lua régénérés depuis l'API native.
- Bridge REST effectivement compilable : serveur local `--rest PORT`, jeton
  Bearer, découverte de l'API, appels et arrêt. OpenAPI et requêtes HTTP IDE
  générées avec les autres helpers ; voir le [contrat commun](docs/03-API-Reference/27-Bridge-Parity.md).
- Correction des helpers JSON Lua pour conserver les entiers et les NUL des
  chaînes et clés ; nettoyage des contextes avant la fermeture du processus.

### Lumen, descriptions et annotations partielles

- Conditionnement CausalLM avec réflexion, option de fine-tuning causal
  `--text-causal-trainable`, VAE gelé et reprise des composants sauvegardés.
  Graphes et migrations documentés séparément pour les prédictions `epsilon`
  et `sample` ; dimensions de sortie issues du décodeur VAE chargé.
- Sélection `--item-type all|annoted|no-annoted|described`. Le mode `described`
  exige une description primaire ou alternative non vide, y compris pour la
  validation. Tokenizer, calibration, ordre d'entraînement et reprise utilisent
  la sélection correspondante ; les splits validation/test restent réservés.
- Acceptation des annotations volontairement partielles, des captions primaires
  vides et des alternatives. Masques, squelettes, suivi, relations, identité et
  contexte descriptif sont audités sans inventer les champs absents.
- Options indépendantes pour les supervisions d'annotation, conservées dans les
  checkpoints. Préparation de tokenizer, choix du conditionnement texte seul,
  reprise stricte et transfert explicite vers un nouveau dataset.
- Warmup et décroissance LR natifs, horizon lié au run, feedback de validation
  avec lissage, patience, récompenses et pénalités sur les pas suivants.
- Validation par génération depuis du bruit avec annotations et texte seul,
  métriques de reconstruction et de prédiction distinguées. Les noms historiques
  des métriques epsilon en mode `sample` sont expliqués dans le
  [guide d'entraînement](docs/02-User-Guide/04-Training.md).
- Inférence CLI/Viz : composants déplacés, collage UTF-8, annulation et contrôles
  des paramètres de génération ; tests natifs sur fixtures synthétiques.

### Registre de diffusion et entraînement GAN

- Registre commun de 17 samplers et 7 schedulers : catalogue, sélection,
  configuration et calendrier via `Mimir.Sampling`. Routage par les modèles de
  diffusion, paramètres sauvegardés et surcharges CLI/Viz de génération.
- Contrats numériques, options des variantes DPM/UniPC et limites de compatibilité
  dans la [référence Sampling](docs/03-API-Reference/25-Diffusion-Sampling.md).
  Notices des adaptations [UniPC](docs/licenses/UniPC-MIT.txt) et
  [k-diffusion](docs/licenses/k-diffusion-MIT.txt) ajoutées.
- GanStyle moyenne les gradients réel/faux du discriminateur avant une mise à
  jour ; cibles adoucies, clipping, augmentation et état d'entraînement v2
  rétrocompatible sont reliés au script et aux tests natifs.

### Runtimes, mémoire et planification

- Fusions producteur/activation étendues aux convolutions, normalisations et
  attentions, avec conservation des deux entrées CrossAttention. Les programmes
  TPU/XLA et les fusions pointwise ont des compteurs distincts.
- Stages backward réutilisables et transactionnels, budgets et réservations
  inactives ; cache exact des poids/biais Linear F32 pour CUDA/HIP/OpenCL/Vulkan.
  Les baux actifs survivent à l'éviction sans rendre les paramètres obsolètes.
- Snapshots legacy limités aux branches utiles et libérés au dernier lecteur ;
  statistiques de transferts et de trafic mémoire exposées pour les contrôles.
- GEMM CPU ordonné avec poids partagés entre quatre lignes, gestion des restes
  FMA et ordre des réductions conservé ; attention hybride par tête et tuile.
- Suppression du plafond VAE de quatre workers, réutilisation des grands
  scratchpads et respect de l'affinité CPU héritée dans le lanceur.
- Routage différé conservant la priorité des backends natifs configurés pendant
  l'attente de calibration ; diagnostics BF16/F16/INT4 distinguant le backend
  effectivement exécuté. Ces chemins ne garantissent pas un gain universel.

### Viz, Htop et identité desktop

- Icône commune SVG/PNG, cache embarqué et installation des ressources desktop ;
  identité de fenêtre cohérente dans les hôtes SFML/Qt/GTK concernés.
- Vue des composants et métriques d'usage, budgets et exécution dans Viz/Htop,
  navigation des valeurs complètes, pagination et détails des branches.
- Optimisation des payloads texte et des rafraîchissements asynchrones ;
  affichage des nouvelles métriques Lumen et contrôles de validation.

### Annotator et Arcade

- Paramètres d'assistance et préremplissage en lots de l'annotateur, traitements
  des médias et tests de navigation actualisés ; les sidecars restent la source
  des annotations partielles documentées dans le [guide Annotator](annotator/README.md).
- Arcade regroupe dix jeux avec apprentissage natif, modèle partagé, styles
  de joueurs et parcours de self-play. Règles des jeux de plateau, Reversi,
  locomotion, vues et tests ont été actualisés ; voir les
  [modes et commandes](examples/arcade/README.md).

### Benchmarks, inventaires et publication

- Benchmark Colab : neuf optimiseurs et sept pertes, matrice complète de 63
  paires ou smoke de couverture de 15 paires ; vérification sur huit updates,
  reset avant mesure, état et provenance conservés. Une qualité échouée ne
  participe pas au classement des performances ; rapports séparés par paire.
- Références mathématiques des pertes et adaptateurs d'optimiseur, contrôle des
  sources embarquées, des politiques CPU, des backends réellement exécutés et
  de la reprise du benchmark.
- Catalogue des types C++ régénéré, références des architectures et inventaires
  actualisés. Fixtures d'interopérabilité, ressources graphiques et shaders
  versionnés accompagnent les chemins correspondants.
- Liens de fichiers internes et configurations rendus relatifs au projet,
  références historiques cassées corrigées, vérification étendue aux Markdown
  actifs de tout le dépôt, y compris exemples et IDE.
- Fichier `LICENSE` révisé et notices tierces conservées près des fonctionnalités
  concernées ; les textes de licence versionnés restent les références.
- Les tests synthétiques, builds, preuves CPU et éventuels contrôles matériels
  restent distingués ; aucune nouvelle validation physique GPU/TPU ou carte
  embarquée n'est déduite d'un simple build.

## [3.7.0] - 2026-12-03

### Exemples interactifs et simulation

- Nouvelle suite Arcade de neuf jeux, avec agents Mímir, entraînement et reprise
  adaptés aux jeux ; certaines parties proposent le jeu humain, le self-play ou
  l'interaction avec Ollama.

### Intégration native et modèles externes

- Package CMake installable pour lier Mímir comme bibliothèque C++ via
  `find_package(Mimir CONFIG REQUIRED)` et `Mimir::Core`.
- Nouveau bridge de scripting C# à appels natifs synchrones, ainsi que lecture
  et export ONNX pour les graphes et opérateurs pris en charge.
- Import de modèles Llama externes à partir de configurations et poids
  SafeTensors vers l'architecture native ; les familles et formats non pris en
  charge sont refusés ou signalés explicitement.

### Entraînement causal avec récompenses

- Ajout de parcours de renforcement natif pour les modèles causaux, dont
  l'apprentissage sur réponses de référence et sur générations échantillonnées,
  avec métriques de récompense, d'avantage et de politique.
- Les récompenses lexicales vérifiables ne certifient ni la véracité générale
  ni la compréhension ; ces parcours ne mettent pas en œuvre PPO ni un modèle
  de récompense appris.

### Métadonnées descriptives des personnages

- L'annotateur peut enregistrer l'espèce reconnue, la catégorie de locomotion
  observable (plantigrade, digitigrade, ongligrade, etc.) et une description
  anatomique explicite limitée aux parties visibles. Les suggestions restent
  vérifiables et ne doivent pas déduire l'anatomie cachée.

### Calcul CPU basse précision

- Dispatch CPU pour les produits matriciels I8, BF16 et F16 selon les
  instructions compatibles, la forme et l'environnement ; les chemins forcés
  incompatibles sont refusés. INT8 utilise une accumulation entière exacte,
  BF16/F16 une accumulation FP32 ; le dtype du modèle n'est pas modifié.

### Géométrie des poids actifs dans la Viz 3D

- Rendu des synapses par coefficient vérifié, positions distinctes pour les
  coefficients parallèles et provenance des coordonnées dans les noyaux.
- Tips multidimensionnels avec composition 3D calibrée sur la sortie réelle,
  proportions conservées et volumes séparés pour le quatrième axe des Conv4D.
- Les positions de la vue « Poids actifs (DL) » suivent les profils signés,
  amplitudes RMS et variations réellement capturées, avec profondeur du graphe
  conservée et rapprochement borné des seules liaisons pondérées vérifiées.
- Interpolation par identité stable, pause et export des coordonnées affichées ;
  les ancrages topologiques et les paramètres du modèle restent intacts.
- Export JSON/HTML des mesures et de leur portée, avec relecture interpolée
  des captures compatibles, sans mouvement autonome sur une capture fixe.

### Parcours VAEText, reprise et inférence

- Nouvelle architecture VAEText v3 : tokens latents structurés, requêtes
  normalisées et décodeur par attention sur le latent, sans bypass encodeur.
  Initialisation correcte des normalisations, matrices d'attention et biais.
- Préapprentissage sans bruit puis montée progressive du bruit et du masquage ;
  validation de plusieurs fenêtres espacées par fichier avec offsets visibles.
  Les reprises v1/v2 conservent leur topologie et leurs anciens réglages.
- Contrôle d'apprentissage natif avec le tokenizer BPE de 31 005 tokens :
  reconstruction exacte de 30 phrases d'entraînement et de six combinaisons
  de validation après 6 200 mises à jour en mode VAE complet ; vérification
  après rechargement. Ce petit corpus ne mesure pas un raisonnement général.
- Sélection de la reconstruction `ce` dans Viz, htop et la configuration live,
  avec alias communs et conservation du choix lors des réglages LR/KL.
  Routage CE multiclasse explicite, validation des IDs et dimensions, et refus
  des pertes pixel incompatibles avec les logits VAEText avant entraînement.
- Correction de la recherche de mots entiers dans les vocabulaires BPE,
  qui produisait des entrées dominées par `<UNK>` : encodage BPE cohérent entre
  entraînement, cache, validation, prompts et encodeur VAEText importé par Lumen.
  Mode sauvegardé et taux d'inconnus sur les entrées propres ; anciens runs
  préservés, nouveau run requis pour changer d'encodage.
- Parcours de toutes les fenêtres des fichiers texte pour les nouveaux runs,
  avec cache natif de tokens sur disque, lecture progressive, contrôles SHA-256
  et réutilisation des blocs déjà préparés.
- Budget de mises à jour par époque, curseur de reprise au milieu d'un shard,
  checkpoints en pas et tirages latents/masquage déterminés par l'étape.
  Les anciens checkpoints conservent le parcours historique `sample`.
- Prompts naturels vers logits, cache borné des IDs de prompts et export top-k
  natif facultatif ; reconstruction décodée depuis les IDs argmax.
- Calibration runtime amortie entre passages d'entraînement, avec cache des
  décisions, contrôles numériques et mode exhaustif conservé pour les benchmarks.
- Guides [VAEText](docs/02-User-Guide/11-VAEText.md) et
  [performances](docs/05-Advanced/01-Performance.md) actualisés ; mesures CPU sur
  cas contrôlés, sans extrapolation à l'entraînement complet du grand corpus.

### Routage des tests natifs CUDA

- Préparation commune des tests de parité CUDA/Vulkan/OpenCL, avec calibration
  runtime désactivée pendant la vérification du backend natif demandé.
- Correction de l'assertion `NMS backward must select GPU` lorsque la politique
  mesurée préfère le CPU ; calculs et contrôles de parité conservés.
- Environnement de validation CUDA des notebooks corrigé pour les binaires
  existants, sans modifier les réglages des benchmarks.

### Fermeture des runtimes portables

- Cache de périphériques Vulkan/OpenCL à références faibles, avec conservation
  des buffers et pipelines par les runtimes et calculs actifs ; libération à
  leur fermeture avant la destruction du stockage local au thread.
- Étapes finales des tests natifs tracées, mode `--final-checks` et marqueur
  de fin après le contrôle de libération du staging.
- Instantanés Colab actualisés, exclusion des produits de build et conservation
  des sorties locales. État des commandes silencieuses et diagnostic d'étape
  lors d'un dépassement du délai de validation portable.

### Ressources Vulkan des clients natifs

- Génération des shaders externes lors de la compilation de `mimir_core` et de
  ses clients, puis recherche depuis l'exécutable sous Linux ou le dossier
  explicite `MIMIR_VULKAN_SHADER_DIR`.
- Préparation des shaders dans le benchmark Colab, compatible avec les anciens
  instantanés embarqués ; correction de l'échec Conv2d après les tests de pooling.
- Contrôle des chemins et parité native depuis un dossier vide ; diagnostic
  de la couche et de sa géométrie lors d'un échec de forward.

### Préparation anticipée des datasets

- File native bornée pour lire, décoder, redimensionner et préconvertir les
  prochains échantillons pendant le calcul du modèle. Buffers de conversion
  réutilisés et déchargement confié au producteur après consommation.
- Intégration dans `Dataset.get`, les entraînements VAEConv/VAEText,
  VGG16Feat/VGG16/VGG19, le détecteur médical et l'ordre mélangé/restauré de
  Lumen. Tokenizer figé pour le producteur, tirages aléatoires conservés sur
  le thread d'entraînement.
- `Dataset.prefetch(indices, load_image)` et `Dataset.prefetch_stats()`
  accessibles depuis Lua, JavaScript et Rust, avec helpers centralisés dans
  `ide/`. Les permutations acceptent les indices entiers restaurés depuis JSON.
- Profondeur configurable via `MIMIR_DATASET_PREFETCH` : 10 dans le lanceur,
  8 dans le lecteur natif sans variable ; budget cible de 64 Mio via
  `MIMIR_DATASET_PREFETCH_BYTES`. Une valeur nulle désactive l'anticipation.
- Comparaisons bit à bit des checkpoints et mesures CPU documentées dans
  le [rapport du lecteur](docs/04-Architecture-Internals/Runtime-Dataset-Prefetch-20261112.md),
  avec les limites concernant les accès imprévus et les vidéos en streaming.

### Projections, attention et contrôles CPU

- GEMM par blocs pour les projections et gradients de grandes dimensions,
  en conservant l'ordre des réductions FP32 et les politiques FMA existantes.
- Backward SelfAttention/CrossAttention par blocs réutilisables, avec
  accumulateurs poursuivis entre blocs et contrôle des budgets mémoire.
- Calibration des workers et backends d'attention dans le routeur Model,
  avec validation numérique avant publication et restauration des gradients
  après les sondes. Coût de première utilisation et mesures après chauffe
  distingués dans le [rapport de calibration](docs/04-Architecture-Internals/Runtime-Attention-Policy-20261112.md).
- Dispatch SIMD portable des contrôles NaN/Inf ; suppression de copies et
  synchronisations redondantes ciblées dans OpenCL, ROCm et le worker TPU.
  Les preuves CPU, GPU exécutés, compilation HIP et référence CPU/JAX sont
  séparées dans les [rapports de performance](docs/05-Advanced/01-Performance.md).

### Export des graphes 3D

- Bouton **Exporter 3D** et raccourci `X` dans la vue 3D, pour les modes poids,
  corrélations du corpus, répartition des neurones et poids actifs.
- Dossier local avec image PNG, données JSON et HTML interactif autonome hors
  ligne ; conservation de la caméra, du seuil, des valeurs et métadonnées de
  la dernière projection affichée.
- Export de l'échantillon affiché sans relire le modèle ni lancer de forward ;
  les poids actifs sont figés à la capture exportée pendant que l'entraînement
  continue.

### Évolution des poids dans la vue 3D

- Mode facultatif **Poids actifs (DL)** : valeurs réelles des coefficients,
  signe, amplitude et variation entre captures dans une disposition
  topologique stable du réseau courant.
- Correspondances fiables rendues comme liens pondérés ; coefficients sans
  correspondance synaptique certaine identifiés par couche et indice.
- Échantillonnage stable borné à 2 048 coefficients ; rendu limité à 4 096
  points, 2 048 liens pondérés et 1 024 flux structurels de contexte.
- Capture aux points sûrs après les mises à jour d’optimiseur, sans forward
  supplémentaire ni chargement de bloc froid. Activation de **Temps réel**,
  cadence bornée et invalidation des références au changement de mode/modèle.

### Répartition du réseau dans la vue 3D

- Mode facultatif **Répartition des neurones**, commun aux graphes natifs :
  unités et canaux disposés par profondeur de graphe, avec les dépendances
  réellement déclarées et les opérations de largeur inconnue identifiées.
- Capture bornée à 4 096 points et 8 192 liens structurels agrégés ; les totaux
  connus et l’échantillonnage sont distingués, sans inventer d’intensité de poids.
- Inspection des couches et unités, rotation, zoom et actualisation manuelle
  ou **Temps réel**, sans forward supplémentaire. Ce mode est exclusif des
  corrélations du corpus et désactivé par défaut.

### Corrélations internes dans la vue 3D

- Mode facultatif **Corrélations du corpus**, commun aux architectures natives :
  capture des activations après les forwards réels, regroupement des séquences
  avec exclusion du padding et des canaux spatiaux selon leur géométrie.
- Fenêtre bornée, coefficients de Pearson en double précision avant l’ACP,
  liens positifs/négatifs filtrables et inspection des composantes internes.
  Collecte, projection et provenance entraînement/inférence sont distinguées.
- Calcul asynchrone sur copies, activation désactivée par défaut, effacement et
  invalidation au changement de modèle ou de schéma. Aucun forward supplémentaire.

### Illustrations de la documentation

- Régénération des 29 schémas SVG avec sources traçables, descriptions
  accessibles, typographie commune et mise en page adaptée à leurs pages.
- Correction des cycles allocation/initialisation/chargement, des branches
  d’entraînement et de validation et de la distinction entre référence CPU,
  capacités annoncées et backend effectivement sélectionné.
- Schémas d’architecture conformes au contrat C++ dérivé de `Model`, avec
  MPK expérimental et placeholders signalés. Structures VGG16/VGG19 distinctes,
  VAEConv configurable et comparaison qualitative sans anciens chiffres de dumps.
- Manifestes éditables et générateur reproductible ; archive SVG actualisée
  à partir des mêmes contenus et documentation de leur contexte d’utilisation.

### Tutoriels et contrat des architectures

- Parcours organisés en cinq niveaux, de la découverte à l’expertise moteur,
  avec une matrice des aspects couverts et huit ateliers supplémentaires.
- Ateliers sur installation/configuration, données/tokenizer, apprentissage et
  reprise, familles de modèles, Viz/diagnostic, mémoire/performances,
  compilation/AMP/DDP, scripting/exports/tests/contribution.
- Règle de définition clarifiée : graphe DL en C/C++ dans une classe dérivée
  de `Model`. Lua et JSON pilotent ces classes. MPK est l’autre voie,
  expérimentale et pas entièrement exploitable en production.
- Exemples de topologie Lua remplacés par des classes C++ dans les guides de
  couches ; bindings bas niveau documentés comme mécanismes internes/tests/import.

### Primitives Primer et couverture des opérations

- Ajout de 18 types : `SquaredReLU`, `Square`, `SqrtAbs`, `Exp`, `LogAbs`,
  `Abs`, `ReciprocalNoNan`, `Sign`, `Sin`, `Cos`, `Maximum`, `Minimum`,
  `ReduceSum`, `ReduceMean`, `ReduceMin`, `ReduceMax`, `ReduceProd` et
  `LowerTriangular`. Les identifiants des types existants sont conservés.
- Forward/backward CPU et kernels générés Vulkan/OpenCL, avec contrôles de
  dimensions, domaines, finitude et budgets de travail. Le routeur conserve
  un repli CPU explicite, notamment pour les subnormaux FP32 non garantis sur
  GPU. CUDA/ROCm restent en repli hôte pour ces nouveaux types.
- Types accessibles aux graphes C++ et Lua/MPK, filtres d’inspection
  `Mimir.Layers`, formes de réduction dans le planner et métadonnées complètes
  dans les checkpoints RawFolder/SafeTensors.
- Documentation des gradients aux égalités, des singularités de `SqrtAbs` et
  `LogAbs`, du produit réduit avec facteurs nuls et du masque multiplicatif
  `LowerTriangular`. L’ajout de ces primitives ne modifie pas les topologies
  des modèles existants.

## [3.6.0] - 2026-10-22

### Performances, Viz et benchmarks

- CPU : backward Linear/MatMul vectorisé, forward BatchMatMul par blocs,
  temporaires de convolution réutilisés, copies Concat/Stack supprimées et
  attention par blocs de 128 requêtes. API et modèles existants conservés.
- Routage : réutilisation des conteneurs avec rafraîchissement des capacités,
  contrôle NaN/Inf conservé ; scratchpads non initialisés explicites.
- Viz Qt/GTK : événements et focus reliés au flux commun, rendu des scènes
  actualisées et caches de textures encodées/décodées.
- Colab : sources embarquées synchronisées, helper de mesure autonome,
  identités distinctes CUDA/Vulkan/OpenCL et profil portable borné commun aux
  frameworks ; RSS externe et résultats MNIST séparés des microbenchmarks.
- Documentation : procédures Colab, limites de mesure, chemins forward/backward
  Vulkan/OpenCL et contrats d’initialisation des scratchpads actualisés.

### Routage, optimizers et compatibilité

- Planification `cost` par défaut et calibration forward/backward sur copies
  de travail, avec contrôle numérique, médiane de cinq mesures et budget mémoire.
  Les opérations non rejouables conservent leur parcours normal.
- Optimizers : sélection empirique du runtime, caches invalidés lors des changements
  de configuration, états compacts et sauvegarde canonique des moments actifs.
- Kernels portables : exécution parallèle par opération, buffers réutilisés,
  géométrie de convolution partagée et constantes séquentielles interpolées.
- Conversions typées F16/BF16/F32 par blocs et publication des contrôles runtime
  évitée lorsque leur état effectif n’a pas changé.
- Diagnostics optionnels des gradients : médiane, p95, maximum et taux de clipping
  sur les 256 dernières mises à jour, exposés au monitoring.
- Régressions ciblées : calibration, reprise des optimizers, tenseurs typés,
  kernels CPU/portables et limites des annotations de l’interface.
- `config.sh` : sélection explicite du backend Viz, répertoire de build séparé
  et options `--enable` / `--disable` pour les profils CI reproductibles.
  Les workflows Linux installent et configurent via `./config.sh`.

### Corrections de validation

- Le cache des routes forward conserve le rejet d’un runtime ayant échoué,
  jusqu’au rafraîchissement explicite des routes.
- Les tests de priorité et de parité de kernels sont indépendants de la
  calibration des vitesses ; les tests dédiés continuent de vérifier le choix mesuré.
- Les espacements d’alignement sont inclus dans le budget de scratch convolution.
- La compilation croisée n’importe plus les chemins Cairo du système hôte.
  Le bridge JavaScript POSIX reste désactivé sur Windows, tandis que les bridges
  C#/Rust utilisent les en-têtes de processus adaptés à cette plateforme.

- Les sources OpenCL embarquées sont encodées par fragments C++ courts, sans
  chaînes brutes ni directives imbriquées visibles au préprocesseur MSVC. Un test
  indépendant du SDK GPU vérifie leur identité octet par octet.

- Le qualificatif d’aliasing du calcul spectral utilise la forme MSVC ou GNU
  selon le compilateur, sans modifier les opérations numériques.

### Validation et publication

- Documentation des nouvelles options de calibration et de la procédure de
  validation de version.
- Compilations GitHub limitées à deux tâches concurrentes pour borner la mémoire.
- Publications du wiki sérialisées entre `develop` et `main` pour éviter les
  conflits de push vers leur dépôt wiki commun.

## [3.5.0] - 2026-10-01

### ✨ Ajouté — CLI `--run <task>` et JSON Schema `--conf`

- **`--run <task>`** : nouvel argument CLI pour sélectionner une tâche nommée depuis la section `tasks` d'un fichier `--conf`.
  - `mimir --conf config.json --run train` exécute `tasks.train.lua.scripts`.
  - Si la tâche est introuvable, liste les tâches disponibles avec leur description.
  - Compatible avec `--override` : les overrides s'appliquent sur le JSON complet avant la résolution de tâche.
- **Section `tasks`** dans les fichiers `--conf` : chaque tâche est un objet `{ description, lua: { scripts: [...] } }`. Sans `--run`, la section `lua` racine est utilisée (rétrocompatibilité totale).
- **`configs/conf.schema.json`** : schéma JSON Schema draft-07 complet pour les fichiers `--conf`.
  - Toutes les architectures du registre documentées (24 architectures) avec leurs champs exacts issus des exports `exports/architectures_dumpjson/`.
  - Discriminant `if/then/allOf` par `architecture` pour l'autocomplétion IDE.
  - Nouvelles sections : `tasks`, `logging`, `env`.
- **`vae_conv-config.json`** : exemple de conf complet avec `_doc` inline, section `tasks` (train / resume / infer) et toutes les sections documentées.

### 🧾 Documentation

- Scripts Lua: documentation du support `--help` unifie pour les scripts executables (`scripts/` et `examples/`), avec description et options detectees.
- Mise à jour de la documentation `DebugJson` vers **enhanced v1.3**.
- Ajout de la documentation du bloc `framework_state` (runtime/backends, mémoire, registre layers, état modèle) dans :
  - `docs/03-API-Reference/16-Serialization.md`
  - `docs/03-API-Reference/02-Serialization.md`
  - `docs/05-Advanced/02-Debugging.md`
  - `docs/04-Architecture-Internals/15-Serialization-Internals.md`
  - `docs/05-Advanced/04-Source-Code-Map.md`
  - `docs/03-API-Reference/20-Lua-API-Cpp-Mapping.md`
- Stub API Lua (`mimir-api.lua`) aligné sur `DebugJson v1.3`.

## [3.1.0] - 2026-07-01

### ✨ Ajouté — Nouveaux modèles HuggingFace / SDXL

- **`hf_clip_text_encoder_1` / `hf_clip_text_encoder_2`** : encodeurs texte CLIP/OpenCLIP
  exécutables pour checkpoints HuggingFace/PyTorch (SDXL `conditioner.embedders.*`).
- **`hf_sdxl_transformer_block`** : bloc transformer SDXL exécutable (SelfAttention,
  CrossAttention, FeedForward).
- **`hf_vae_decoder`** : décodeur VAE SDXL exécutable (`first_stage_model.decoder`).
- **`external_safetensors_base`** : base non-exécutable reflétant exactement les clés
  d'un checkpoint safetensors externe.
- Scripts d'inférence associés dans `scripts/lua/inferences/` (encodeurs HF, VAE decoder,
  bloc transformer, base safetensors, `ponyxl_ddpm_text2img_hf_vae`) et entraînement
  direct `ponyxl_ddpm_direct_train.lua` (script historique).
- Tests unitaires runtime math (`attention`, `conv2d`, `linear`, `norms`) et smoke
  `external_safetensors_base`.

### ✨ Ajouté — Introspection du registre d'architectures

- **`Mimir.Architectures.info([name])`** : lit toutes les infos du registry
  (`name`, `description`, `config`). Sans argument → liste complète ; avec un nom
  → entrée unique (ou `(nil, err)`). Seul accesseur exposant le champ `description`.
  - Binding C++ : `LuaScripting::lua_archInfo`.
- **`Mimir.Architectures.dtypes()`** : liste les dtypes pris en charge par le
  framework (`name`, `aliases`, `bytes`, `kind`), sourcés depuis `src/DType.hpp`.
  - Binding C++ : `LuaScripting::lua_archDtypes`.
- **Outil `scripts/lua/tools/inspect_architectures.lua`** (anciennement
  `test_list_archi_conf.lua`) : CLI d'inspection avec sorties en
  tableaux colorés — `-a/--show-archs` (archis + dtypes), `-l <arch> -p`
  (paramètres + dtype par défaut), `-d/--dtypes`. Parsing via `scripts/lua/modules/args.lua`.

### ⚡ Performance

- **Fast-paths GPU** Conv2d / Norm / Attention dans les runtimes CUDA et ROCm.

### 🐛 Correctifs

- **Sérialisation** : correction du round-trip dtype (SafeTensors / RawFolder).
- **Stub EmmyLua (`mimir-api.lua`)** : réparation de l'en-tête corrompu — restauration
  de la déclaration `Mimir`, du bloc `@field`, des alias de base
  (`int`/`float`/`bool`/`bytes`/`TokenId`/`TokenIds`) et des alias `ModelType`/
  `ArchitectureName`, étendus avec les nouvelles architectures HF.

### 📝 Documentation

- Réécriture de la documentation (style MDN/Laravel) : introductions, callouts,
  exemples progressifs ; ajout du feedback de calibration.

## [3.0.1] - 2026-05-25

### 🐛 Correctifs

- **`Visualizer`** : ajout du membre manquant `live_ui_inited_` dans `Visualizer.hpp` — corrige une erreur de compilation avec `ENABLE_SFML=ON`.

## [3.0.0] - 2026-05-25

### 🚀 Montée de version majeure — API enrichie, nouveaux templates et robustesse

Cette version consolide les apports des sessions de développement de mai 2026 :
nouveau module I/O, helpers PonyXL-DDPM, robustesse dtype, nouveaux templates Lua
et mise à jour complète du stub EmmyLua.

#### Ajouté

- **`Mimir.IO` — Nouveau module** (I/O images)
  - `Mimir.IO.read_image_rgb_u8(path)` : charge une image et retourne ses pixels RGB u8 sous forme de table Lua `{R, G, B, …}`
  - Alias global `readImageRGBU8(path)` pour les scripts compacts
  - Documentation dédiée : `docs/03-API-Reference/21-IO.md`

- **`Mimir.Model.create_from_config(full_cfg)`**
  - Crée un modèle depuis une config complète (ex. : table `CONF` injectée par le mode CLI `--conf`)
  - Résout l'architecture depuis `full_cfg.architecture` (fallback `type`, puis `model.architecture|model.type`)
  - Retourne `(true, arch)` ou `(false, err)`

- **`Mimir.Model.dtype()` / `Mimir.Model.dtype(name)`**
  - Getter/setter de la préférence dtype du modèle (`"float32"`, `"float16"`, …)
  - Alias `Mimir.model` (lowercase) exposé globalement → `Mimir.model.dtype(...)` fonctionne

- **Helpers PonyXL-DDPM**
  - `ponyxl_ddpm_train_step(batch, lr, opts?)` — step d'entraînement complet
  - `ponyxl_ddpm_validate_step(batch)` — step de validation
  - `ponyxl_ddpm_viz_reconstruct_step(batch)` — forward pour visualisation
  - `ponyxl_ddpm_text2img(prompt, steps?, seed?)` — génération image depuis texte
  - `ponyxl_ddpm_set_vae_scale(scale)` / `ponyxl_ddpm_get_vae_scale()` — facteur d'échelle VAE
  - `ponyxl_ddpm_vae_mu_moments(input)` — moments μ du VAE encoder

- **Nouveaux templates Lua**
  - `scripts/lua/templates/template_pipeline_only.lua` : démarrage minimal via `pipeline_api.lua`, sans args
  - `scripts/lua/templates/template_pipeline_args.lua` : `args.lua` + `pipeline_api.lua` (CLI-driven)

- **Détection hardware au démarrage** (`bin/mimir --help`)
  - Affichage des optimisations CPU disponibles : AVX2, FMA, F16C, BMI2
  - Détection runtime CUDA / ROCm (compilé + disponible)

#### Modifié

- **`scripts/lua/modules/pipeline_api.lua`** — `apply_model_dtype()` robuste
  - Supporte `Mimir.model.dtype` (v3.0+) **et** `Mimir.Model.dtype` (rétrocompat)
  - Gestion silencieuse si ni l'un ni l'autre n'est disponible

- **`scripts/lua/templates/template_new_model.lua`** — mise à jour
  - Architecture par défaut : `vae_conv` (nom canonique du registre)
  - Fallback auto sur `Mimir.Architectures.available()[1]` si l'archi n'est pas trouvée
  - `apply_dtype()` robuste (supporte les deux chemins)
  - `vocab_size` / `max_vocab` harmonisés
  - Tokenizer conditionnel (NLP uniquement, non initialisé pour les archis image)
  - `Mimir.Allocator.get_stats()` à la place de `print_stats()` (non bloquant)

- **`mimir-api.lua`** — stub EmmyLua complet (130+ fonctions, 15 modules)
  - Ajout de toutes les nouvelles fonctions ci-dessus
  - Bump version header : 2.4.0 → **3.0.0**
  - Date de synchronisation : 25 mai 2026

- **Documentation `docs/`** — mise à jour complète
  - `docs/00-INDEX.md` : version 3.0.0, section "Nouveautés v3.0", nouveaux templates
  - `docs/03-API-Reference/00-API-Overview.md` : ajout `Mimir.IO`, `create_from_config`, `dtype`
  - `docs/03-API-Reference/19-Globals.md` : ajout alias `Mimir.model`
  - `docs/03-API-Reference/20-Lua-API-Cpp-Mapping.md` : nouvelles entrées Model + section IO + PonyXL-DDPM
  - `docs/03-API-Reference/21-IO.md` : nouvelle page Mimir.IO

- **`scripts/README.md`** : version 3.0.0, date 25 mai 2026, référence aux 2 nouveaux templates

## [2.4.0] - 2026-03-15

### 🧹 Release de maintenance

#### Modifié
- Documentation mise à jour (révision 2026-03-15)
- Scripts Lua : README corrigé + ajout d'un smoke test de sérialisation
- Stub IDE Lua (`mimir-api.lua`) synchronisé et bump de version
- Template Lua mis à jour (v2.4)

#### Packaging
- Ajout/renforcement des exclusions `.gitignore` (artefacts build/logs/datasets/secrets, exports Insomnia, graphs)

## [2.3.0] - 2025-12-28

### 💾 Sérialisation Moderne

Cette version introduit un système de sérialisation complet et retire tout le code legacy.

#### Ajouté
- **Module Mimir::Serialization** - API unifiée de sérialisation
  - `Serialization::save()` et `Serialization::load()` avec détection automatique de format
  - Support de 3 formats: SafeTensors, RawFolder, DebugJson

- **SafeTensors Format** - Format production compatible HuggingFace
  - Conformité spec SafeTensors 0.3.0
  - Header JSON + données binaires contiguës little-endian
  - Section `__metadata__` avec version Mímir et timestamps
  - Interopérable avec PyTorch/TensorFlow
  - Performance: 850 MB/s write, 1200 MB/s read

- **RawFolder Format** - Format debug avec validation d'intégrité
  - Structure de répertoires organisée (manifest, model, tensors, tokenizer)
  - Checksums SHA256 pour chaque tensor
  - Validation optionnelle à la lecture
  - Git-friendly pour versioning

- **DebugJson Format** - Format inspection avec statistiques
  - Export JSON complet lisible
  - Statistiques par tensor (min, max, mean, std)
  - Échantillons de valeurs pour analyse rapide

- **Documentation**
  - `docs/SAVE_LOAD.md` - Guide complet (480+ lignes)
  - `SERIALIZATION_COMPLETE.md` - Résumé technique
  - Exemples Lua dans tous les scripts

#### Modifié
- **Architecture des poids** - Optimisation mémoire et performance
  - Passage de `params` (un tenseur par paramètre) à `layer_weight_blocks` (un tenseur par couche)
  - Réduction de la fragmentation mémoire
  - Meilleure localité cache pour opérations SIMD
  - Accès optimisé via `layer.weight_block->getData()`

- **SafeTensorsReader** - Migration vers layer_weight_blocks
  - `apply_tensors_to_model()` utilise `layer.weight_block` au lieu de `params[]`
  - Accès via `model.getLayers()` au lieu de `getMutableParams()`

#### Retiré
- **Code legacy complet** - ~300 lignes supprimées
  - ❌ Structure `std::vector<tensor> params` obsolète
  - ❌ Méthode `getMutableParams()` accessor
  - ❌ `saveLayersStructure()` / `loadLayersStructure()`
  - ❌ `saveEmbeddings()` / `loadEmbeddings()`
  - ❌ `saveParamsData()` / `loadParamsData()`
  - ❌ `Model::saveCheckpoint()` legacy
  - ❌ Blocs `#ifdef MIMIR_ENABLE_LEGACY_PARAMS`

- **Fonctions obsolètes** - Remplacées par stubs avec messages de dépréciation
  - `updateWeightsWithNoise()` → utiliser `optimizerStep()`
  - `forward(std::vector<uint8_t>&)` → utiliser `forwardPass()`
  - `setOutputTarget()` → obsolète
  - `applyParamUpdate()` → utiliser `optimizerStep()`

#### Documentation
- **[LEGACY_CLEANUP_COMPLETE.md](docs/docs_archive/2026-02-14/docs/Archives/LEGACY_CLEANUP_COMPLETE.md)** - Détails du cleanup
- **[docs/SAVE_LOAD.md](docs/docs_archive/2026-02-14/docs/03-API-Reference/SAVE_LOAD.md)** - Guide sérialisation
- **[TECHNICAL_STATUS.md](docs/docs_archive/2026-02-14/docs/04-Architecture-Internals/TECHNICAL_STATUS.md)** - État technique v2.3

### 🔀 Multi-Input / Branch Support

Cette version ajoute le support complet des architectures avec multi-inputs, branches et skip connections.

#### Ajouté
- **TensorStore System** - Système de routage de tensors nommés
  - `std::unordered_map<std::string, std::vector<float>>` pour le stockage
  - Méthodes `getTensor()`, `storeTensor()`, `getAvailableTensors()`, `clearTensorStore()`
  - Gestion d'erreurs explicite avec liste des tensors disponibles
  - Support move semantics pour optimisation mémoire

- **Layer I/O Configuration**
  - Nouveau champs `Layer.inputs` (vector<string>) : noms des tensors d'entrée
  - Nouveau champs `Layer.output` (string) : nom du tensor de sortie
  - Défauts: `inputs={}` → `{"x"}`, `output=""` → `"x"`
  - Rétrocompatibilité totale avec pipelines séquentiels existants

- **API Lua: `model.set_layer_io()`**
  ```lua
  model.set_layer_io("layer_name", {"input1", "input2"}, "output_name")
  ```
  - Configuration dynamique des entrées/sorties des layers
  - Validation existence du layer
  - Support tables Lua pour entrées multiples

- **Operations Multi-Input Complètes**
  - ✅ **Add**: Addition élément par élément de 2 tensors
  - ✅ **Multiply**: Multiplication élément par élément de 2 tensors
  - ✅ **Concat**: Concaténation de N tensors selon axis
  - ✅ **MatMul**: Multiplication matricielle de 2 matrices (M×K, K×N → M×N)
  - ✅ **Split**: Séparation 1 tensor → N outputs (`name_0`, `name_1`, ...)

- **LayerOps Extensions**
  - Surcharge `split_forward()` avec `vector<int> split_sizes` pour tailles explicites
  - Validation des dimensions et tailles dans toutes les operations
  - Messages d'erreur détaillés avec contexte

- **Documentation**
  - `docs/MULTI_INPUT_SUPPORT.md` - Guide complet (50+ exemples)
  - `test_api_simple.lua` - Test API fonctionnel historique ✅
  - `test_branches.lua` - Suite de tests historique

#### Cas d'Usage

**Residual Connections (ResNet, etc.)**
```lua
model.set_layer_io("conv1", {"x"}, "skip")
model.set_layer_io("add_res", {"x", "skip"}, "x")
```

**Feature Fusion (U-Net, FPN)**
```lua
model.set_layer_io("conv_a", {"x"}, "feat_a")
model.set_layer_io("conv_b", {"x"}, "feat_b")
model.set_layer_io("concat", {"feat_a", "feat_b"}, "fused")
```

#### Travail Futur

- ⏳ **Backward Pass**: Routage gradients pour multi-input ops
- ⏳ **Graph Optimization**: Tri topologique, parallélisation branches
- ⏳ **Lua Extensions**: `get_available_tensors()`, `get_tensor(name)`

## [2.1.0] - 2025-12-27

### 🗂️ Organisation et Qualité

Cette version se concentre sur l'organisation du projet et l'amélioration de la qualité de la documentation.

#### Ajouté
- **`scripts/README.md`** - Documentation complète de l'organisation des scripts
  - Structure organisée en 6 catégories
  - 40 scripts classés: demos (10), examples (5), tests (19), benchmarks (2), training (3), templates (1)
  - Documentation d'utilisation avec exemples
  - Statistiques et références croisées

- **`tools/README.md`** - Documentation des outils de validation
  - 3 scripts bash pour validation API
  - Exemples d'utilisation complets
  - Intégration CI/CD possible

#### Modifié
- **Structure `scripts/`** - Réorganisation complète
  - Création de sous-dossiers thématiques: `demos/`, `examples/`, `tests/`, `benchmarks/`, `training/`, `templates/`
  - Migration de 40 scripts vers leur catégorie appropriée
  - Navigation facilitée et découverte intuitive

- **Documentation** - Corrections et synchronisation
  - 33 corrections de liens cassés (8 fichiers)
  - Mise à jour architecture count: 8 → 9 (ajout Flux)
  - Mise à jour fonction count: 117 → 114 (compte exact)
  - Table des matières complétée dans API Complete

#### Synchronisation
- **API Lua** - Synchronisation 100% confirmée
  - `mimir-api.lua` ↔ `src/LuaScripting.cpp`
  - 114 fonctions validées sur 13 modules
  - Scripts de validation créés et testés
  - EmmyLua annotations complètes

#### Qualité
- 📁 **Meilleure organisation** des ressources projet
- 🔗 **Documentation navigable** sans liens cassés
- ✅ **Validation automatisée** de la synchronisation API
- 📊 **Statistiques exactes** partout dans la documentation

## [2.0.0-doc] - 2025-12-22

### 📚 Documentation - Mise à Jour Majeure de l'API Lua

Cette version apporte une refonte complète de la documentation de l'API Lua avec une couverture exhaustive de toutes les fonctionnalités du framework.

#### Ajouté
- **`docs/LUA_API_COMPLETE.md`** (50K+) - Documentation exhaustive complète
  - 11 modules documentés en détail (80+ fonctions)
  - Architecture générale et workflow standard
  - 13 sections couvrant tous les aspects de l'API
  - 4 exemples complets annotés et testables
  - Structures de données (HtopMetrics, VizMetrics, MemoryStats, etc.)
  - Notes de performance et optimisations
  - Best practices et guide de debugging

- **`docs/LUA_API_REFERENCE_QUICK.md`** (15K) - Référence rapide pratique
  - Tables de référence pour tous les modules
  - Workflow standard simplifié
  - Fonctions essentielles (quick reference)
  - Configurations types pour chaque architecture
  - 8 exemples rapides prêts à l'emploi
  - Section debugging et gestion d'erreurs

- **`docs/API_UPDATE_SUMMARY.md`** - Résumé technique de la mise à jour
  - Statistiques avant/après détaillées
  - Liste exhaustive des changements
  - Impact sur le développement
  - Vérifications de cohérence

#### Modifié
- **`mimir-api.lua`** - Stub IDE complètement refondu (40 → 80+ fonctions)
  - 6 nouveaux modules: `memory`, `guard`, `allocator`, `htop`, `viz`, globales
  - Module `tokenizer` étendu: 6 → 20+ fonctions
  - Annotations EmmyLua complètes (`@class`, `@param`, `@return`, `@alias`)
  - Documentation inline pour autocomplétion IDE
  - Types stricts pour validation statique

- **`docs/INDEX.md`** - Section "API Lua" restructurée
  - Table complète des 11 modules
  - Compteurs de fonctions actualisés
  - Liens vers nouvelles documentations

- **`README.md`** - Section "Documentation" refaite
  - Nouvelle sous-section "API Lua Complète"
  - Description détaillée des 11 modules
  - Liens vers documentation exhaustive
  - Statistiques: 80+ fonctions organisées

#### Modules Nouvellement Documentés

**memory (AdvancedRAMManager)** - 6 fonctions:
- `config(cfg)`, `get_stats()`, `print_stats()`, `clear()`, `get_usage()`, `set_limit(limit_mb)`

**guard (MemoryGuard)** - 4 fonctions:
- `set_limit(limit_mb)`, `get_stats()`, `print_stats()`, `reset()`

**allocator (DynamicTensorAllocator)** - 3 fonctions:
- `configure(config)`, `print_stats()`, `get_stats()`

**htop (HtopDisplay)** - 5 fonctions:
- `create(config)`, `enable(enabled)`, `update(metrics)`, `render()`, `clear()`

**viz (Visualizer SFML)** - 11 fonctions:
- `create(title, width, height)`, `initialize()`, `is_open()`, `process_events()`, `update()`
- `add_image(pixels, w, h, ch)`, `update_metrics(metrics)`, `add_loss_point(loss)`
- `clear()`, `set_enabled(enabled)`, `save_loss_history(path)`

**Fonctions globales** - 3 fonctions:
- `log(message)`, `read_json(filepath)`, `write_json(filepath, data)`

**tokenizer (extension)** - 14 nouvelles fonctions:
- Vocabulaire: `add_token()`, `ensure_vocab_from_text()`, `tokenize_ensure()`
- IDs spéciaux: `pad_id()`, `unk_id()`, `seq_id()`, `mod_id()`, `mag_id()`, `get_token_by_id()`
- BPE: `learn_bpe()`, `tokenize_bpe()`, `set_max_length()`, `pad_sequence()`, `batch_tokenize()`
- Analyse: `print_stats()`, `get_frequencies()`, `analyze_text()`, `extract_keywords()`

#### Impact Mesurable

| Métrique | Avant | Après | Amélioration |
|----------|-------|-------|--------------|
| Fonctions documentées | 40 | 80+ | +100% |
| Modules | 5 | 11 | +120% |
| Documentation (lignes) | ~15K | ~65K+ | +333% |
| Exemples complets | 2 | 8 | +300% |
| Structures données | 2 | 7 | +250% |

#### Bénéfices
- 🎯 **Autocomplétion IDE complète** via annotations EmmyLua
- 📚 **Documentation à 3 niveaux**: Quick reference, Complète, Legacy
- 🔍 **Découverte facilitée** de l'API via exploration IDE
- ⏱️ **Gain de temps** pour les nouveaux utilisateurs
- 🤝 **Collaboration améliorée** avec documentation standardisée
- ✅ **Cohérence garantie** avec implémentation C++ (vérifiée)

#### Vérifications
- ✅ Cohérence complète avec `LuaScripting.cpp` / `LuaScripting.hpp`
- ✅ Toutes les fonctions `lua_setfield()` documentées
- ✅ Signatures vérifiées contre implémentations
- ✅ Retours `(ok, err)` standardisés
- ✅ Types Lua corrects (table, string, number, boolean)
- ✅ Tous les exemples testables

---

## [2.0.0] - 2025-12-19

### 🎯 Philosophy

**Mímir v2.0 est un framework CPU-only** conçu pour démocratiser le deep learning en le rendant accessible à tous sans nécessiter de GPU coûteux.

- ✅ **CPU-only par design**: Pas de CUDA, pas de ROCm, juste des CPU modernes
- 💰 **Accessible**: Fonctionne sur tout ordinateur avec un CPU moderne (>2013)
- ⚡ **Performant**: Optimisations AVX2/FMA/F16C pour exploiter le CPU au maximum
- 🎯 **Mission**: Permettre à quiconque de créer et entraîner des IA sans barrière financière

### 🎉 Ajouté

#### Architectures Modernes
- **8 architectures state-of-the-art** prêtes à l'emploi dans `ModelArchitectures` namespace
  - UNet: Encoder-Decoder avec skip connections pour segmentation
  - VAE: Variational Autoencoder pour génération et compression
  - ViT: Vision Transformer avec patch embedding
  - GAN: Generator + Discriminator (StyleGAN-inspired)
  - Diffusion: DDPM pour génération haute qualité
  - Transformer: GPT-style avec causal masking
  - ResNet: ResNet-50 avec bottleneck blocks
  - MobileNet: MobileNetV2 avec inverted residuals

#### API Lua Complète
- **60+ fonctions Lua** exposées dans 4 tables globales:
  - `model.*` (18 fonctions): Gestion complète du modèle
  - `architectures.*` (8 fonctions): Construction des 8 architectures
  - `layers.*` (8 fonctions): Opérations de layers
  - `tokenizer.*` (6 fonctions): Tokenization avec save/load
- Configuration des architectures via tables Lua
- Conversions automatiques Lua ↔ C++ (tables, configs)
- Gestion d'erreurs robuste avec retours appropriés

#### Optimisations Hardware
- Détection automatique des capacités CPU (AVX2, FMA, F16C, BMI2)
- Dispatch dynamique hardware/software pour chaque opération
- **Layer Operations optimisées**:
  - `computeConv2D()`: FMA saturé (3 accumulateurs), collapse(3) OpenMP
  - `computeLinear()`: matmul_avx2 avec FMA
  - `computeMaxPool2D()`: AVX2 avec horizontal max optimisé
  - `computeAvgPool2D()`: AVX2 avec somme vectorielle
  - `computeActivation()`: GELU, ReLU, Softmax avec SIMD
  - `computeBatchNorm()`: AVX2 pour mean/variance
  - `computeLayerNorm()`: Normalisation vectorisée
  - `computeAttention()`: Multi-head avec matmul_transpose_avx2
- Configuration globale: `Model::setHardwareAcceleration(bool)`
- Méthodes de détection: `hasAVX2()`, `hasFMA()`, `hasF16C()`, `hasBMI2()`

#### Interface Utilisateur
- Option `--lua` dans le main pour exécuter des scripts
- Option `--demo` pour tester les architectures
- Option `--config` pour charger depuis JSON
- Scripts d'exemple:
  - `test_lua_api.lua`: Tests complets (10 tests)
  - `example_simple.lua`: Exemple minimal
  - `example_gpt.lua`: Génération de texte
  - `example_training.lua`: Boucle d'entraînement

#### Documentation
- **README.md** complètement refait (800+ lignes)
- **docs/README.md**: Index consolidé de la documentation
- **docs/LUA_API.md**: Référence API Lua complète (550+ lignes)
- **docs/MODEL_ARCHITECTURES.md**: Détails techniques des architectures
- **docs/LAYER_OPERATIONS.md**: Documentation des opérations optimisées
- Exemples de code pour chaque architecture
- Benchmarks de performance
- Guide de contribution

### 🔄 Modifié

#### Model Class
- Refonte complète avec méthodes statiques pour layer operations
- Ajout de `LayerParams` structure pour configuration
- Support du dispatch hardware/software
- Amélioration de `allocateParams()` et `initializeWeights()`
- Méthodes `totalParamCount()` pour statistiques

#### LuaScripting
- Refonte complète de `registerAPI()` avec structure en tables
- ~800 lignes d'implémentations ajoutées
- Parsing de configurations Lua complexes
- Error handling cohérent
- Helpers pour conversions JSON ↔ Lua

#### Main
- Support de l'option `--lua` pour scripts
- Amélioration de l'aide (`--help`)
- Affichage des capacités hardware au démarrage
- Interface utilisateur améliorée

#### Makefile
- Optimisations de compilation (-mavx2 -mfma -mf16c -mbmi2)
- Support de Lua 5.3
- Binary optimisé: 1.4MB

### ❌ Supprimé

- Anciens modèles enfants de la classe Model (EncoderModel, DecoderModel, etc.)
- Fichiers de documentation obsolètes:
  - API_CPP.md
  - CHECKPOINT_FORMAT.md
  - FORWARD_BACKWARD_PASS.md
  - OPTIMIZATIONS.md
  - STATUS.md
  - TOKENIZER_TRAINING.md

### 🐛 Corrigé

- Gestion mémoire améliorée dans les opérations SIMD
- Alignement correct des données pour AVX2
- Conversions types Lua ↔ C++ robustes
- Gestion des erreurs dans le parsing de configs

### 🚀 Performance

- **2.5-4× speedup** sur training loop complet
- **1.5× speedup** vs PyTorch CPU sur Conv2D
- **1.3× speedup** vs PyTorch CPU sur MatMul
- **50% réduction mémoire** avec FP16 storage

### 📊 Statistiques

- **~5000 lignes** de code ajoutées
- **60+ fonctions** Lua exposées
- **8 architectures** modernes
- **9 opérations** de layers optimisées
- **4 méthodes** de détection hardware
- **10 scripts** d'exemple
- **800+ lignes** de documentation README
- **1400+ lignes** de documentation API

---

## [1.0.0] - 2025-11-15

### Ajouté
- Classe Model de base avec tensors
- Support OpenMP et AVX2
- Tokenizer BPE
- Visualiseur SFML
- Système Autograd basique
- Format SafeTensors
- 7 architectures de base (Encoder, Decoder, etc.)
- API Lua basique
- Documentation initiale

### Notes
Version initiale du framework avec fonctionnalités de base.

---

## Légende

- 🎉 **Ajouté**: Nouvelles fonctionnalités
- 🔄 **Modifié**: Changements dans des fonctionnalités existantes
- ❌ **Supprimé**: Fonctionnalités supprimées
- 🐛 **Corrigé**: Corrections de bugs
- 🚀 **Performance**: Améliorations de performance
- 📊 **Statistiques**: Métriques et chiffres

---

## Liens

- [Repository](https://github.com/brit45/mimir-framework)
- [Documentation](docs/00-INDEX.md)
- [Issues](https://github.com/brit45/mimir-framework/issues)
