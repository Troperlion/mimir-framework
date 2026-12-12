# Mímir en firmware autonome

> **Documentation des extensions locales.** Le socle firmware CPU/Lua est déjà versionné. Le questionnaire matériel, les consoles TUI/Lua et framebuffer Mímir, les fournisseurs GPU/réseau statiques et le déploiement externe décrits ici sont implémentés localement ; leurs nouvelles sources ne sont pas intégrées par cette publication documentaire.

Cette cible construit **le véritable exécutable Mímir** (`src/main.cpp`), avec
le registre natif des modèles, Lua, le calcul CPU, autograd, les optimiseurs et
les sérialiseurs. Elle ne contient pas de noyau Linux. Un runtime embarqué
fournit les services nécessaires à la libc statique et au framework C++17.

## Choisir le type de compilation dans `config.sh`

Lancer `./config.sh` dans un terminal ouvre d'abord un tableau de sélection
qui associe l'architecture à la destination du programme. Le menu utilise
`whiptail` lorsqu'il est disponible et une saisie texte numérotée sinon.
`./config.sh --print-targets` affiche le tableau sans configurer ni compiler.

| Destination | Architecture | Sélection explicite |
| --- | --- | --- |
| Programme pour l'OS hôte | Architecture du compilateur local | `--target native --arch host` |
| Programme Linux pour une autre architecture | `x86_64`, `aarch64`, `riscv64` | `--target native --arch ARCH` |
| Machine autonome PC, démarrage BIOS | `x86_64` | `--target bios --arch x86_64` |
| Machine autonome PC, démarrage UEFI | `x86_64` | `--target uefi --arch x86_64` |
| Machine autonome ARM64 ou RISC-V de référence | `aarch64`, `riscv64` | `--target baremetal --arch ARCH --board virt` |
| Raspberry Pi ARM64 | `aarch64` | `--target baremetal --arch aarch64 --board rpi3`, `rpi4` ou `rpi5` |

Le mode natif produit un programme qui utilise les services de son OS. La
compilation native vers une autre architecture est actuellement prévue pour
Linux et nécessite son compilateur croisé et ses bibliothèques. Elle ne
produit pas une image de démarrage. Sur les autres OS, la sélection native
utilise le compilateur de l'hôte.

BIOS et UEFI sont les choix PC x86_64. Les profils ARM64, RISC-V et Pi utilisent
leur BSP et leur format de démarrage propre ; ils ne sont pas présentés comme
des images BIOS/UEFI. Le choix du Pi 5 conserve son état « compilation seulement ».

```sh
# Tableau interactif complet, puis options de la cible retenue.
./config.sh

# Configuration d'un programme pour l'OS et l'architecture de l'hôte.
./config.sh --target native --arch host --gui NONE --no-ide \
  --non-interactive --skip-system-deps

# Configuration d'un programme Linux ARM64, avec SDK extrait.
./config.sh --target native --arch aarch64 --toolchain-root ./sdk \
  --fetch-deps --build-dir build-native-aarch64 --no-ide \
  --non-interactive --skip-system-deps

# Construction des firmwares sans lancer QEMU.
./config.sh --target bios --arch x86_64 --non-interactive
./config.sh --target uefi --arch x86_64 --non-interactive
./config.sh --target baremetal --arch aarch64 --board rpi4 --non-interactive
```

Une sélection explicite par `--target` ou `--arch` évite le premier menu ;
les menus habituels de fonctionnalités et d'IDE restent disponibles pour
une compilation native. `--non-interactive` désactive ces menus également.
`--ide-only` conserve son rôle et n'ouvre pas le sélecteur de cible.
Les options de SDK et de dépendances sont `--toolchain-root DIR`,
`--sources-dir DIR` et `--fetch-deps`. En compilation native croisée, les
interfaces de bureau, GPU, MPI, FFmpeg et bridges externes sont désactivés
par défaut ; les réactiver exige les dépendances compilées pour la cible.

Le chemin de configuration `--target ...` construit les firmwares en mode
`--build-only`. La forme historique `--firmware ARCH` reste disponible avec
les options du constructeur ci-dessous : elle lance QEMU si `--build-only`
n'est pas fourni.

## Questionnaire de la machine cible

Après le choix bare metal, `./config.sh` pose les questions matérielles via
`whiptail` (menus et champs de saisie), ou dans le terminal texte si cet outil
est absent. Cela fonctionne aussi avec `./config.sh --target uefi` ou la forme
historique `./config.sh --firmware x86_64`. `--non-interactive` désactive le
questionnaire et toute écriture physique.

Les réponses concernent **la machine de destination**, sans détection automatique
du matériel de l'hôte :

- programme Mímir et son exemple Lua, Arcade PC, ou les deux (images séparées) ;
- RAM disponible et calcul CPU SIMD portable ou scalaire ;
- console série interactive, TUI de démarrage, ou GUI framebuffer PC pour Mímir et Arcade ;
- stockage ATA/IDE PC, virtio des cartes `virt`, SD des Pi 3/4, ou RAM seule ;
- entrées PC PS/2, protocoles USB HID UEFI, automatiques, ou désactivées ;
- GPU présent et archives statiques Vulkan/OpenCL/CUDA/ROCm fournies par le développeur ;
- matériel réseau, pilote e1000 intégré ou archives réseau statiques du développeur ;
- champ facultatif du périphérique externe, vide par défaut.

Les choix SIMD, interface, pilotes d'entrée, réseau et persistance sont appliqués
au build. La RAM configure QEMU et reste un inventaire de la cible : elle ne
redimensionne pas les arènes statiques du BSP. Le profil résolu est conservé
sous `hardware.json`, à côté du manifeste. En mode « les deux », l'image
Arcade est sous `arcade/` ; le périphérique externe reçoit l'image Mímir.
La TUI affiche un menu avant de lancer le vrai programme : exécution, édition
de la commande, informations matérielles, console Lua native ou arrêt. Le
terminal graphique de Mímir utilise ce menu et les sorties console sur le
framebuffer 24/32 bits du chargeur, avec clavier PS/2 ou HID UEFI.
`l` lance `/firmware/console.lua`, qui exécute du Lua et les véritables API
`Mimir` ; `:smoke` entraîne et sauvegarde le modèle natif de validation.

Les pilotes GPU sont des **archives statiques fournies par le développeur**,
compilées pour la cible avec les mêmes en-têtes et ABI C++ que Mímir. Le menu
collecte les chemins `.a`, vérifie les objets ELF, leur architecture, les
symboles factories et enregistre leurs SHA256. Le pont appelle réellement le
runtime fourni et l'intègre au routeur de calcul du framework. Un backend
n'est disponible que si son initialisation réussit. Aucune bibliothèque GPU
de l'hôte n'est sélectionnée automatiquement.

Le contrat et les services PCI du BSP sont décrits dans
`StaticDrivers.hpp` (`src/runtimes/baremetal/StaticDrivers.hpp`, source locale non publiée) et
[la documentation des fournisseurs](../src/runtimes/baremetal/README.md).
Une archive SDK OS arbitraire ne suffit pas : le développeur doit fournir le
runtime `AbstractRuntime` et les services matériels requis, sans dépendance
Linux implicite. Les opérations non prises en charge conservent le repli normal
sur les autres runtimes. Le GPU physique reste à valider avec le fournisseur.

Le pilote réseau intégré PC couvre Intel e1000 `8086:100e`, ARP/IPv4, ICMP et une
console UDP/7777. L'activation est explicite et l'adresse IPv4 est configurable.
Il n'implémente pas TCP, DHCP, Wi-Fi ou SSH. Une bibliothèque réseau alternative
peut être fournie via `network_driver=static` et `network_libraries`, avec les
cinq symboles C de `net.hpp` (`firmware/runtime/net.hpp`, source locale non publiée). Elle remplace le pilote intégré
au lien du noyau ; sa propre pile et ses dépendances doivent être freestanding.
La console UDP intégrée n'est pas authentifiée : réseau de confiance isolé.
Voir [NETWORK.md](NETWORK.md) pour le protocole et le client.

Exemple de profil PC (les archives sont à fournir réellement) :

```json
{
  "interface": "gui",
  "gpu": "amd",
  "gpu_apis": ["vulkan"],
  "gpu_libraries": {"vulkan": ["/absolute/libmimir-gpu.a"]},
  "network": "ethernet",
  "network_driver": "e1000",
  "network_ip": "10.0.2.15"
}
```

Un profil peut être créé séparément, relu et réutilisé :

```sh
python3 firmware/configure.py --arch x86_64 --board pc --firmware uefi \
  --output /tmp/mimir-machine.json
./config.sh --target uefi --arch x86_64 \
  --hardware-profile /tmp/mimir-machine.json --non-interactive
```

## Écriture optionnelle sur un support externe

Laisser le champ du périphérique vide conserve uniquement les fichiers du
build. Pour un PC BIOS/UEFI, un chemin absolu peut être saisi, par exemple
`/dev/disk/by-id/usb-…`. Le constructeur termine les images, affiche l'image
et le disque, vérifie capacité, caractère externe, absence de montage, swap
et volume actif, puis demande de **ressaisir exactement le chemin**. Entrée
vide ignore l'écriture. L'étape requiert les droits d'accès au périphérique ;
aucune élévation de privilèges n'est automatique. Le contenu existant est
remplacé sur la région occupée par l'image. Une relecture SHA256 vérifie les
256 Mio écrits.

Le BIOS utilise son image disque complète. Pour UEFI, une image
`mimir-uefi.img` est préparée avec une partition FAT32 et
`EFI/BOOT/BOOTX64.EFI` ; `dosfstools` et `mtools` sont alors nécessaires.
Un fichier `.EFI` seul n'est jamais copié comme image disque brute.
La génération UEFI préserve la région de checkpoints à partir de 64 Mio.

```sh
# Validation seule, sans écriture (image déjà construite).
python3 firmware/deploy.py --image build-firmware/x86_64/mimir-bios.bin \
  --device /dev/disk/by-id/usb-… --check

# Le mode non interactif prépare/vérifie mais n'écrit jamais le disque.
./config.sh --target bios --arch x86_64 --write-device /dev/disk/by-id/usb-… \
  --non-interactive
```

Le démarrage USB dépend du firmware de la machine ; le runtime n'a pas de
pilote de stockage USB, NVMe ou AHCI. Un support USB bootable ne garantit donc
pas des checkpoints persistants sur ce même support. Sélectionner RAM seule
si aucun contrôleur pris en charge n'est présent. Les sorties ARM/RISC-V/Pi
ne constituent pas une image disque complète : l'écriture brute y est refusée,
et les fichiers de démarrage doivent être intégrés au support selon le BSP.
Aucun matériel physique n'est déclaré validé par ces contrôles.

## Construire

Depuis Linux, avec GCC/G++, CMake, binutils et Python 3 :

```sh
./config.sh --firmware x86_64 --build-only
./config.sh --firmware aarch64 --fetch-deps --build-only
./config.sh --firmware riscv64 --fetch-deps --build-only

# Raspberry Pi : sélectionner la famille ou un modèle dans la matrice.
./config.sh --firmware aarch64 --board rpi3 --fetch-deps --build-only
./config.sh --firmware aarch64 --device raspberry-pi-4-b --fetch-deps --build-only
./config.sh --firmware aarch64 --device raspberry-pi-5 --fetch-deps --build-only
./config.sh --firmware aarch64 --list-devices
```

Les compilateurs croisés `aarch64-linux-gnu-g++` et `riscv64-linux-gnu-g++`
doivent être installés pour leurs cibles respectives. Sur Debian/Ubuntu, les
paquets correspondants sont `g++-aarch64-linux-gnu` et
`g++-riscv64-linux-gnu`. Le profil PC utilise Lua et SQLite statiques système.
Les profils croisés construisent les archives Lua 5.3.6 et SQLite 3.50.4
à partir de sources versionnées et vérifiées par SHA-256. `--fetch-deps`
autorise leur téléchargement ; `--sources-dir DIR` utilise un cache existant.
Aucun paquet système n'est installé par le constructeur.

Un SDK extrait sans installation peut être sélectionné avec
`--toolchain-root DIR` (arborescence `DIR/usr/bin`, `DIR/usr/lib`, etc.).
Le constructeur prépare alors le sysroot et les chemins des outils.
`--jobs N` règle le parallélisme ; `--build-dir DIR` choisit les sorties.
Les profils Pi réutilisent les objets du cœur ARM64 et changent l'adresse de
lien, pour ne pas recompiler tout le framework à chaque carte.

CMake propose aussi un mode superbuild isolé, sans dépendances de bureau,
avec le target `mimir_firmware` quand
`MIMIR_BUILD_FIRMWARE=ON`, avec `MIMIR_FIRMWARE_ARCH=x86_64|aarch64|riscv64`.
Ce target accepte aussi `MIMIR_FIRMWARE_BOARD`,
`MIMIR_FIRMWARE_TOOLCHAIN_ROOT`, `MIMIR_FIRMWARE_SOURCES_DIR` et
`MIMIR_FIRMWARE_FETCH_DEPS`.

## Exécuter un programme Mímir

Avec la forme directe `./config.sh --firmware ARCH`, omettre `--build-only`
lance la plateforme QEMU du profil. Les sélections `--target ...` du tableau
restent des constructions sans lancement :

```sh
./config.sh --firmware x86_64 --firmware bios
./config.sh --firmware x86_64 --firmware uefi
./config.sh --firmware aarch64
./config.sh --firmware riscv64
./config.sh --firmware aarch64 --board rpi4
```

Par défaut, `/firmware/smoke.lua` utilise le modèle enregistré `causal_lm` :
forward, backward, modification réelle des poids par AdamW, sauvegarde puis
reprise exacte de l'optimiseur. Au démarrage suivant, il charge le checkpoint
persistant, compare les résultats sauvegardés et continue l'apprentissage.
Ce programme de validation n'est pas un remplacement du framework.

Pour lancer un autre script ou la CLI :

```sh
./config.sh --firmware aarch64 --embed mon_script.lua=/firmware/app.lua -- --lua /firmware/app.lua
./config.sh --firmware x86_64 -- --help
```

`--embed FICHIER=/chemin/invite` ajoute explicitement un fichier à l'archive
initiale ; il est répétable. Le constructeur ne parcourt pas automatiquement
les datasets. Ajouter aussi les modules et données dont le script dépend.
Le chemin de travail de l'application est `/`, son HOME est `/mimir` et ses
fichiers temporaires sont sous `/tmp`. Les SDK GPU de l’hôte, OpenMP, MPI, les interfaces de bureau OS et les
processus de scripting externes sont désactivés. Les runtimes GPU fournis
statiquement, le terminal framebuffer et la console réseau sont des options
du profil. La cible reste mono-thread, avec des pilotes interrogés par polling.

Sur PC x86_64, le programme statique est lié à partir de 32 Mio. Le runtime
partagé avec [Arcade](../examples/arcade/baremetal/README.md) réserve ses arènes
et déplace les modules avant de lancer le programme, afin de préserver les pages
du firmware. En UEFI, les services de démarrage restent actifs et les appels
restaurent le contexte processeur du firmware ; ils fournissent notamment les
entrées USB. Le BIOS conserve sa prise en charge directe des périphériques.

## Plateformes, formats et validation

| Profil | Sorties / matériel | État vérifié |
| --- | --- | --- |
| `x86_64 / pc` | BIOS `mimir-bios.bin`, UEFI `BOOTX64.EFI`, ELF Multiboot2, noyau brut | QEMU BIOS/UEFI, vrai Mímir et reprise disque |
| `aarch64 / virt` | ELF + binaire brut, PL011, virtio-mmio | QEMU Cortex-A72, vrai Mímir et reprise virtio |
| `riscv64 / virt` | ELF + binaire brut, UART 16550, virtio-mmio | QEMU `cpu=max`, vrai Mímir et reprise virtio |
| `aarch64 / rpi3` | `boot/kernel8.img`, UART + SDHCI | QEMU Pi 3B et Pi 3A+ 512 Mio, vrai Mímir et reprise SD |
| `aarch64 / rpi4` | `boot/kernel8.img`, UART + SDHCI | QEMU Pi 4B, vrai Mímir et reprise SD |
| `aarch64 / rpi5` | `boot/kernel_2712.img`, UART de diagnostic | Compilation seulement ; stockage non implémenté, checkpoint de validation en RAM |

**Aucun matériel physique n'a encore été validé.** La matrice
[`boards.json`](boards.json) distingue un profil de famille, une validation
QEMU et les modèles non pris en charge. Une compatibilité de famille CPU/UART
ne valide pas automatiquement l'eMMC d'un Compute Module ni les autres
périphériques de chaque carte.

Les correspondances des familles ARM64 suivent les
[formats de démarrage officiels Raspberry Pi](https://www.raspberrypi.com/documentation/computers/configuration.html) :
Pi 2 révision 1.2, Zero 2 W, CM0/CM0Lite, Pi 3/3+/CM3/CM3+ ; Pi 4/400/CM4/CM4S ;
Pi 5/500/500+/CM5. Ces correspondances sont des profils de construction,
pas une affirmation de test de tous ces modèles. CM0/CM0Lite utilisent le
[même RP3A0 que Zero 2 W](https://pip-assets.raspberrypi.com/categories/1286-raspberry-pi-compute-module-zero/documents/RP-009251-DS-3-cm0-datasheet.pdf), sans validation matérielle de notre profil.

Les anciens Pi 1, Zero/Zero W, CM1 et Pi 2 antérieurs au CPU 64 bits
nécessitent un runtime AArch32, non implémenté ici. Les microcontrôleurs Pico
ne disposent pas de la mémoire nécessaire à ce profil complet C++17/Lua/SQLite.
Ils ne sont pas déclarés compatibles et aucun binaire ARM64 ne leur est proposé.

Le profil RISC-V n'implique pas que tout processeur RV64 exécute la libc choisie.
Les bibliothèques système imposent une ISA minimum : les attributs ELF réels
sont enregistrés dans `manifest.json`. Le SDK Ubuntu utilisé pour la validation
requiert des extensions modernes, notamment vectorielles ; le runtime lui-même
est compilé RV64GC et active l'état vectoriel seulement s'il est disponible.

Le dossier de sortie contient `mimir.elf` (programme entièrement statique),
`mimir-firmware.elf`, `mimir-firmware.bin`, `assets.img`, `manifest.json` et
le volume de sauvegarde. Le constructeur refuse les ELF ayant un interpréteur
ou des dépendances partagées. Les profils de référence virt et PC demandent
2 Gio ; les profils Pi utilisent des arènes bornées dans 512 Mio. La taille
du modèle doit respecter les limites de RAM de la carte.

## Démarrage Raspberry Pi physique

Le sous-dossier `boot/` contient le noyau brut et un `config.txt` explicite
(`arm_64bit=1`, adresse `0x80000`, UART, `gpu_mem=16`). Ces fichiers sont à
intégrer à une partition de démarrage contenant déjà les fichiers de firmware
Raspberry Pi appropriés. Le constructeur ne fournit pas une carte SD complète
avec les firmwares VideoCore, et ne produit pas une image SD complète à flasher.

Les sauvegardes utilisent une région réservée à partir du LBA 131072, avec un
marqueur d'initialisation au LBA 131071 et deux générations contrôlées. Les
images de test sont initialisées explicitement. Le runtime refuse d'écrire
sur un disque/carte inconnu : copier `kernel8.img` sur une carte existante
ne l'autorise pas à remplacer son contenu par un volume de checkpoints.
Le pilote prend en charge les cartes SD SDSC et SDHC, pas l'eMMC de tous
les Compute Modules. Pi 5 utilise actuellement un test à stockage volatil ;
aucune persistance n'y est annoncée.

## Téléphones Huawei et Samsung

Le runtime ARM64 et la CLI Mímir sont construits, mais aucune image de téléphone
compatible ne peut être déduite d'une marque. Il faut la référence exacte et
sa variante de SoC, le protocole d'entrée du chargeur, la carte mémoire, le DTB,
les contrôleurs UART/stockage et le format du conteneur de démarrage. Aucun
`boot.img` Samsung/Huawei générique ni fichier prêt à flasher n'est produit.

L'interface BSP est dans [`runtime/common.hpp`](runtime/common.hpp) : démarrage,
console, horloge, TLS, synchronisation des caches, entrée du programme et
sortie ; les hooks bloc fournissent le stockage. Un port téléphone doit
adapter ces services et les adresses de lien à son matériel. Les BSP PC,
`virt` et Raspberry Pi montrent des implémentations effectives de cette interface.

## Vérification

Questionnaire, options de build et déploiement (aucune écriture physique) :

```sh
python3 -m unittest firmware/tests/test_hardware.py firmware/tests/test_configure.py \
  firmware/tests/test_build_hardware.py firmware/tests/test_disk_profile.py \
  firmware/tests/test_deploy.py firmware/tests/test_image.py firmware/tests/test_deployment_flow.py \
  scripts/tests/test_config_build_target.py firmware/tests/test_driver_archives.py \
  firmware/tests/test_console.py firmware/tests/test_pci.py firmware/tests/test_network.py
```

Validation séparée du lien des fournisseurs et du pilote Ethernet réel :

```sh
python3 firmware/tests/test_static_drivers.py
python3 firmware/tests/test_network_driver.py
# Image interactive déjà construite : vrai Mímir/Lua, menu puis :smoke.
python3 firmware/tests/test_interactive_firmware.py \
  --manifest build-firmware/x86_64/manifest.json --firmware both
```

Le test de fournisseur vérifie le contrat et le routage avec un fournisseur de
test explicitement simulé, sans revendiquer du calcul GPU matériel. Le test
Ethernet utilise le pilote e1000 réel de QEMU et une socket Unix privée ; si la
sandbox interdit cette IPC, il est marqué ignoré. Aucun réseau physique n'est
requis.

Validation des plateformes et de la reprise sous QEMU :

```sh
python3 firmware/tests/test_mimir_firmware.py
python3 firmware/arch/aarch64/tests/test_profiles.py
python3 firmware/arch/riscv64/tests/run.py --prefix riscv64-linux-gnu-
python3 firmware/tests/test_virtio_storage.py
python3 firmware/tests/test_rpi_storage.py
```

Ces tests utilisent QEMU, des volumes isolés et les véritables API natives ;
ils n'ouvrent pas les disques physiques de l'hôte. Les validations de
construction ne doivent pas être confondues avec une validation matérielle.
