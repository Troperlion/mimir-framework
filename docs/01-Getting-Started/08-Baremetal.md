# Mímir bare metal : matériel, interfaces et pilotes statiques

> **Publication du 12 décembre 2026 — documentation seule.** Ce guide décrit le travail bare metal implémenté et testé dans le checkout local. Les nouvelles sources (questionnaire matériel, consoles TUI/Lua et framebuffer Mímir, fournisseurs GPU/réseau statiques et déploiement externe) ne sont pas incluses dans ce commit sur `develop`. Les commandes qui les utilisent supposent ce checkout ; cloner uniquement la branche publiée ne suffit pas encore. Le socle firmware CPU/Lua déjà versionné reste distinct de ces extensions.

La cible bare metal construit le véritable programme Mímir C++17/Lua et un
runtime de carte autonome, sans noyau Linux. Le calcul CPU, les modèles
enregistrés, autograd, les optimiseurs et les checkpoints utilisent les mêmes
API natives que le framework. Le runtime reste mono-thread ; ses pilotes sont
interrogés par polling.

Le [guide des firmwares](https://github.com/brit45/mimir-framework/blob/develop/firmware/README.md) détaille les plateformes,
formats de démarrage et prérequis. Cette page décrit le questionnaire matériel,
les interfaces interactives et l'ajout de pilotes fournis par le développeur.

## Choisir la destination

Dans un terminal, lancer :

```sh
./config.sh
```

Le premier menu distingue les programmes pour un OS des firmwares autonomes.
Après sélection bare metal, les questions concernent **la machine de
destination**, qui peut être différente de la machine de compilation.
`whiptail` fournit les menus et champs de saisie ; une interface texte prend
le relais lorsqu'il est absent.

| Destination | Architecture et carte | Sélection explicite |
| --- | --- | --- |
| PC BIOS | `x86_64 / pc` | `./config.sh --target bios --arch x86_64` |
| PC UEFI | `x86_64 / pc` | `./config.sh --target uefi --arch x86_64` |
| ARM64 de référence | `aarch64 / virt` | `./config.sh --target baremetal --arch aarch64 --board virt` |
| RISC-V de référence | `riscv64 / virt` | `./config.sh --target baremetal --arch riscv64 --board virt` |
| Raspberry Pi ARM64 | `aarch64 / rpi3`, `rpi4` ou `rpi5` | `./config.sh --target baremetal --arch aarch64 --board rpi4` |

Une cible explicite évite le premier menu ; le questionnaire matériel reste
disponible dans un terminal. `--non-interactive` désactive les menus et toute
écriture physique. Les formes `--target ...` construisent les images sans
lancer QEMU. La forme historique `./config.sh --firmware ARCH` lance QEMU si
`--build-only` n'est pas fourni.

La construction des firmwares nécessite un hôte Linux et les outils de la
cible. ARM64/RISC-V demandent leur compilateur croisé et les dépendances
statiques ; voir les options `--toolchain-root`, `--sources-dir` et
`--fetch-deps` du [constructeur](https://github.com/brit45/mimir-framework/blob/develop/firmware/build.py).

## Questions matérielles et profil sauvegardé

Le questionnaire applique les choix suivants au build :

| Choix | Effet et limites |
| --- | --- |
| Programmes | Mímir et son exemple Lua ; sur PC, Arcade ou les deux |
| RAM | Inventaire en Mio et mémoire QEMU ; minimum 2 048 Mio pour PC/`virt`, 512 Mio pour Pi |
| CPU SIMD | Dispatch SIMD portable ou calcul scalaire ; aucune optimisation déduite automatiquement du CPU de compilation |
| Interface | `serial`, `tui`, ou `gui` sur PC |
| Stockage | Pilote du BSP, pilote compatible explicite ou RAM seule |
| Entrées PC | Détection automatique, aucune entrée locale, PS/2 ou HID via UEFI |
| GPU | Inventaire du constructeur, API demandées et chemins des archives statiques du développeur |
| Réseau | Inventaire, pilote e1000 PC ou archives réseau statiques, IPv4 de destination |
| Périphérique externe | Chemin facultatif d'un disque externe ; vide par défaut |

La RAM renseignée ne redimensionne pas les arènes statiques du BSP. Le
stockage disponible est ATA/IDE sur PC, virtio sur les cartes `virt`, SD sur
Pi 3/4. Les pilotes de stockage USB, NVMe et AHCI ne sont pas inclus. Pi 5
conserve son état « compilation seulement », avec sauvegardes en RAM.

Le dossier de sortie contient `hardware.json` et `manifest.json`. En mode
`both`, Mímir conserve le dossier principal et Arcade utilise `arcade/` : ce
sont deux images distinctes. L'écriture externe sélectionnée reçoit l'image
Mímir.

Le questionnaire peut être exécuté séparément pour préparer un profil avant
la compilation :

```sh
python3 firmware/configure.py --arch x86_64 --board pc --firmware uefi \
  --output /tmp/mimir-machine.json
./config.sh --target uefi --arch x86_64 \
  --hardware-profile /tmp/mimir-machine.json --non-interactive
```

Exemple de profil PC UEFI sans dépendance de pilote externe :

```json
{
  "schema": 1,
  "architecture": "x86_64",
  "board": "pc",
  "firmware": "uefi",
  "workload": "mimir",
  "ram_mib": 2048,
  "cpu_simd": true,
  "interface": "tui",
  "storage": "auto",
  "input": "auto",
  "gpu": "none",
  "gpu_apis": [],
  "gpu_libraries": {},
  "network": "none",
  "network_driver": "none",
  "network_libraries": [],
  "network_ip": "10.0.2.15",
  "deployment_device": ""
}
```

Les champs omis prennent les valeurs par défaut de la cible. Les champs
générés, tels que `cmake_args`, `runtime_defines`, `driver_archives` et
`capabilities`, sont recalculés au chargement ; les modifier dans le JSON ne
permet pas d'injecter des options de compilation.

## Console série, TUI et terminal graphique

`serial` fournit une entrée standard interactive et les sorties UART. Avec
Mímir, `tui` ouvre avant le programme un menu permettant d'exécuter la commande
prévue, de la modifier, de consulter les informations de services, de lancer
la console Lua native ou d'arrêter la machine. L'édition de ligne gère retour
arrière, CR/LF et annulation.

Sur PC, `gui` affiche ce menu et les sorties de Mímir dans un terminal
framebuffer logiciel 24/32 bits, avec défilement et entrées PS/2 ou UEFI selon
la sélection. Ce terminal utilise le framebuffer du chargeur ; il ne charge
pas les interfaces Viz Qt, GTK ou SFML de l'OS. Pour Arcade, `gui` sélectionne
l'interface graphique propre au jeu. L'image Arcade n'ouvre pas le menu Lua
de Mímir.

Dans le menu Mímir, saisir `l` pour lancer le
programme de console (`firmware/examples/console.lua`, source locale non publiée). Par exemple :

```text
mimir> =Mimir ~= nil
true
mimir> :help
mimir> :smoke
mimir> :exit
```

Les lignes Lua sont exécutées dans le contexte réel du programme avec les API
`Mimir` enregistrées. `=expression` affiche son résultat. `:smoke` exécute
[smoke.lua](https://github.com/brit45/mimir-framework/blob/develop/firmware/examples/smoke.lua) : modèle `causal_lm`, forward,
backward, mise à jour AdamW, sauvegarde et reprise de l'optimiseur. L'opération
utilise les checkpoints du guest ; choisir RAM seule pour des fichiers
volatils. `:exit` termine le programme et provoque l'arrêt du runtime.

## Fournir les bibliothèques GPU statiques

Le développeur fournit les archives `.a` du runtime matériel. Chaque API
demandée dans `gpu_apis` doit posséder sa liste d'archives dans `gpu_libraries`.
Les chemins sont absolus ; le champ du menu accepte plusieurs chemins séparés
par `;`.

Extrait à intégrer à un profil, après avoir construit les archives indiquées :

```json
{
  "gpu": "amd",
  "gpu_apis": ["vulkan"],
  "gpu_libraries": {
    "vulkan": ["/absolute/libmimir-gpu.a", "/absolute/libgpu-device.a"]
  }
}
```

Les exemples de chemins sont à remplacer par des archives réellement
présentes. Avant compilation, Mímir vérifie le format d'archive standard,
l'architecture ELF des objets et les symboles forts requis, puis enregistre
les empreintes SHA256. Les archives `thin` sont refusées.

| API | Factory à exporter avec liaison C | Option CMake transmise au cœur statique |
| --- | --- | --- |
| Vulkan | `mimir_baremetal_vulkan_runtime_v1` | `MIMIR_BAREMETAL_DRIVER_VULKAN_LIBRARIES` |
| OpenCL | `mimir_baremetal_opencl_runtime_v1` | `MIMIR_BAREMETAL_DRIVER_OPENCL_LIBRARIES` |
| CUDA | `mimir_baremetal_cuda_runtime_v1` | `MIMIR_BAREMETAL_DRIVER_CUDA_LIBRARIES` |
| ROCm | `mimir_baremetal_rocm_runtime_v1` | `MIMIR_BAREMETAL_DRIVER_ROCM_LIBRARIES` |

Chaque factory retourne un `AbstractRuntime*` appartenant au fournisseur,
avec une durée de vie couvrant le processus. Le contrat complet est dans
StaticDrivers.hpp (`src/runtimes/baremetal/StaticDrivers.hpp`, source locale non publiée) et le
[guide des fournisseurs](https://github.com/brit45/mimir-framework/blob/develop/src/runtimes/baremetal/README.md). Il exige le
même checkout Mímir, la même architecture et une ABI C++17 compatible avec le
programme cible.

Le pont initialise le fournisseur, consulte ses capacités et le présente au
routeur de calcul du framework. Une factory absente provoque une erreur de
liaison. Un résultat nul ou une initialisation échouée laisse le backend
indisponible. Les options `MIMIR_DISABLE_<API>` et les sélections de périphérique
restent applicables. Les opérations non prises en charge suivent le repli
habituel du routeur.

Les branches des SDK GPU de l'OS restent désactivées ; les archives du
fournisseur sont liées à `mimir_core_static`. Une bibliothèque statique SDK
prévue pour Linux ne fournit pas à elle seule un pilote bare metal. Le
fournisseur implémente les opérations `AbstractRuntime`, la gestion matérielle
et les services nécessaires à sa cible.

Sur PC, le programme s'exécute à CPL3. Les helpers PCI du contrat permettent
les lectures et certaines écritures contrôlées des périphériques graphiques
ou accélérateurs. L'espace actuellement mappé couvre les premiers 4 Gio ; ces
helpers ne fournissent pas de gestion d'interruptions, d'allocateur DMA ni
d'accès aux BAR situées au-delà. Les autres BSP demandent les services adaptés
au pilote fourni.

## Réseau intégré et fournisseur externe

La présence d'une carte dans `network` conserve son inventaire. L'accès
distant est désactivé tant que `network_driver` vaut `none`.

Sur PC, `e1000` active le pilote Intel 82540EM PCI `8086:100e`, avec DMA,
Ethernet, ARP, IPv4 statique, ICMP Echo et console UDP/7777. Le pilote intégré
ne fournit pas TCP, DHCP, Wi-Fi ou SSH. Il est interrogé par le runtime : un
long calcul sans point de service peut retarder les réponses et perdre des
datagrammes.

```json
{
  "network": "ethernet",
  "network_driver": "e1000",
  "network_ip": "10.0.2.15"
}
```

Pour un autre contrôleur ou BSP, `network_driver=static` lie les archives
absolues de `network_libraries` au runtime de carte. L'archive doit exporter
`bm_net_init`, `bm_net_ready`, `bm_net_poll`, `bm_net_read` et `bm_net_write`,
selon net.hpp (`firmware/runtime/net.hpp`, source locale non publiée). Elle remplace le pilote intégré
et fournit sa propre implémentation freestanding, compilée pour la cible.
Cette possibilité n'établit pas une validation physique du pilote du
développeur.

La console UDP intégrée n'a ni authentification, ni chiffrement, ni
retransmission ; l'utiliser uniquement sur un réseau de développement isolé.
Le client (`firmware/net_console.py`, source locale non publiée) joint la machine par son IPv4 :

```sh
python3 firmware/net_console.py --host 10.0.2.15 --command status
python3 firmware/net_console.py --host 10.0.2.15
```

Le client interactif attache la session, transmet les lignes d'entrée et
affiche les sorties du programme. Avec le réseau utilisateur QEMU, adapter
l'entrée `-netdev` existante pour ajouter la redirection UDP vers le guest :

```sh
-netdev user,id=mimirnet,hostfwd=udp:127.0.0.1:7777-:7777 -device e1000,netdev=mimirnet
```

Le client peut alors joindre `127.0.0.1`. Le protocole et les limites sont
détaillés dans [NETWORK.md](https://github.com/brit45/mimir-framework/blob/develop/firmware/NETWORK.md).

## Écriture optionnelle sur un périphérique externe

Le dernier champ du questionnaire accepte un chemin absolu de disque externe,
par exemple `/dev/disk/by-id/usb-…`. Le laisser vide désactive l'étape. Le choix
peut aussi être fourni par `--write-device PATH` ou `deployment_device`.

Après compilation PC BIOS/UEFI, le constructeur prépare une image disque
complète, vérifie le périphérique et affiche le plan. Il faut ressaisir
exactement le chemin pour écrire ; une réponse vide ou différente conserve
les images sans écrire. L'écriture exige les droits d'accès au périphérique,
sans élévation de privilèges automatique.

Le contrôle refuse les partitions, disques internes non amovibles, disques en
lecture seule ou trop petits, ainsi que les montages, swap et volumes actifs.
L'écriture remplace la région occupée par l'image et vérifie les octets écrits
par relecture SHA256. `--non-interactive` prépare et vérifie le plan, puis
affiche la commande explicite ; il n'écrit jamais le disque pendant la
configuration.

Le BIOS utilise son image brute. Pour UEFI, `mimir-uefi.img` contient une
partition FAT32 et `EFI/BOOT/BOOTX64.EFI` ; sa création nécessite `dosfstools`
et `mtools`. L'exécutable `.EFI` seul ne constitue pas une image de disque.
ARM/RISC-V/Pi produisent des fichiers de BSP à intégrer à un support adapté ;
leur écriture brute est refusée par ce parcours.

Le démarrage depuis USB dépend du firmware de la machine. Le runtime ne
fournit pas de pilote de stockage USB pour les checkpoints : sélectionner
RAM seule lorsque le contrôleur persistant n'est pas pris en charge.

## Vérification et portée des résultats

Les commandes suivantes utilisent les tests du dépôt. Les tests de parcours
interactif demandent d'abord une image Mímir PC construite avec `interface=tui`
ou `gui` ; les compilations complètes et l'accès au matériel physique ne sont
pas implicites dans les contrôles de documentation.

```sh
python3 -m unittest firmware/tests/test_hardware.py firmware/tests/test_configure.py \
  firmware/tests/test_driver_archives.py firmware/tests/test_build_hardware.py \
  firmware/tests/test_console.py firmware/tests/test_pci.py firmware/tests/test_network.py \
  firmware/tests/test_deploy.py firmware/tests/test_deployment_flow.py
python3 firmware/tests/test_static_drivers.py
python3 firmware/tests/test_network_driver.py
python3 firmware/tests/test_interactive_firmware.py \
  --manifest build-firmware/x86_64/manifest.json --firmware both
```

Les validations de développement du 12 décembre 2026 ont exercé le vrai Mímir
en BIOS et UEFI : menu, console Lua, accès aux API, entraînement `causal_lm`,
gradients, AdamW et checkpoint. Le terminal framebuffer a été contrôlé
visuellement sous UEFI. Le pilote e1000 a été vérifié avec QEMU et une socket
Unix privée pour ARP, ICMP et console UDP, sans réseau physique.

Le test des fournisseurs statiques vérifie la liaison, les API `Model`, les
capacités, le dispatch et les désactivations avec un fournisseur de test
explicitement simulé. Il ne valide aucun GPU matériel. La disponibilité
physique d'un GPU ou d'un pilote externe doit être établie avec les archives
et le matériel du développeur. La matrice des autres BSP et leurs limites
reste celle du [guide firmware](https://github.com/brit45/mimir-framework/blob/develop/firmware/README.md).
