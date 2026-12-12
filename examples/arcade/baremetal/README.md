# Arcade x86_64 autonome

Cette cible embarque le programme Arcade C++ et le vrai cœur statique Mímir.
Elle ne démarre pas Linux et n'utilise ni X11, ni OpenGL, ni SFML système.
Un runtime embarqué initialise le processeur, charge l'ELF natif et fournit
le sous-ensemble de l'ABI système utilisé par la libc et Arcade. Le code des
dix jeux, leurs gradients, le modèle commun et Adam restent ceux d'Arcade.

## Construire et lancer

Prérequis de construction Linux : CMake, GCC/G++, binutils, NASM, Python 3,
Lua et SQLite en archives statiques, `grub-mkstandalone` avec modules
`x86_64-efi`. QEMU et OVMF servent à l'exécution et à la validation.

```sh
# Construit les trois formats sans lancer QEMU.
./examples/arcade/run.sh --baremetal --build-only

# Démarrage BIOS (PS/2) ou UEFI (entrées du firmware) dans QEMU.
./examples/arcade/run.sh --baremetal --firmware bios
./examples/arcade/run.sh --baremetal --firmware uefi

# Portable AZERTY : GOP automatique et entrées USB/firmware, sans lancer QEMU.
python3 examples/arcade/baremetal/build.py --firmware uefi --build-only \
  --keyboard-layout fr --video-mode auto

# Tests natifs ou apprentissage Catch/Rally, exécutés dans le runtime autonome.
./examples/arcade/run.sh --baremetal -- --self-test
./examples/arcade/run.sh --baremetal -- --train --steps 1024
```

Les options Arcade après `--` sont inscrites dans l'image de démarrage.
`MIMIR_ARCADE_BUILD_DIR` choisit le dossier de sortie ; `MIMIR_BUILD_JOBS`
choisit le parallélisme ; `MIMIR_ARCADE_QEMU_DISPLAY=none` désactive la fenêtre
QEMU. Les contrôles F1–F10, Espace, S, Tab, R et Échap sont ceux du jeu normal.

Sorties dans `build-arcade-baremetal/` :

| Fichier | Utilisation |
| --- | --- |
| `arcade-bios.bin` | Image disque brute BIOS, secteur d'amorçage compris |
| `efi/EFI/BOOT/BOOTX64.EFI` | Application UEFI autonome avec GRUB, runtime, programme et assets embarqués |
| `arcade-loader.bin` | Runtime ELF64 avec entrées Multiboot2 BIOS 32 bits et UEFI 64 bits |
| `arcade-kernel.raw.bin` | Noyau plat pour chargeur externe ; adresses et entrée dans `manifest.json` |
| `arcade.elf` | Programme Arcade statique chargé par le runtime |
| `assets.img` | Assets initiaux, dont le squelette Annotor |
| `arcade-storage.img` | Volume de sauvegarde UEFI, conservé entre lancements |
| `manifest.json` | Chemins des artefacts et commande Arcade embarquée |

Le suffixe `.bin` de `arcade-loader.bin` ne désigne pas un binaire plat :
c'est un ELF chargé selon ses segments. L'image BIOS est, elle, un disque
brut directement amorçable. `arcade-kernel.raw.bin` est le noyau plat utilisé par le second étage BIOS et
exportable vers un chargeur externe. Il se charge à 1 Mio ; son adresse
d'entrée exacte figure dans `manifest.json`, ainsi que les adresses de référence
des modules. Ce noyau plat attend les mêmes tags et registres Multiboot2.

## Plateforme et sauvegardes

La cible actuelle est un PC x86_64 avec 2 Gio de RAM et framebuffer RGB linéaire
accessible sous 4 Gio. Le BIOS utilise VBE et les entrées PS/2. En UEFI, GOP
fournit le framebuffer physique et les services du firmware restent actifs pour
les périphériques d'entrée. UART COM1 permet les diagnostics.
En UEFI, `--video-mode auto` préfère la résolution native indiquée par l'EDID
si GOP la propose ; sinon il choisit le meilleur mode RGB disponible jusqu'à
2560×1600. Une préférence explicite, par exemple
`--video-mode 1920x1080x32,1600x900x32,auto`, est prioritaire. Ces options se
passent au constructeur Python avant le séparateur `--` des arguments Arcade.
Le mode GOP est réappliqué avant de lire l'adresse et le pitch réels du framebuffer.
Le rendu CPU rastérise directement à la résolution de l'écran : il n'agrandit
plus une image intermédiaire. La police embarquée de 48 pixels est filtrée pour
préserver la lisibilité des petites tailles. Les coordonnées des clics utilisent
la transformation inverse du rendu.
La configuration de référence est QEMU PC, CPU `max` (les instructions sont détectées à l’exécution), disque IDE primaire.
Le runtime est mono-thread ; OpenMP et les backends GPU sont désactivés.

Le clavier USB utilise les rapports HID boot réels, avec appuis, relâchements,
modificateurs et combinaisons. Les souris USB boot, les pointeurs USB décrits
par leur rapport HID et les protocoles firmware Simple/AbsolutePointer sont
pris en charge, y compris les périphériques derrière un hub. Un touchpad de
portable fonctionne si son firmware l'expose par ces protocoles ; aucune
compatibilité I²C universelle n'est déduite du test USB. Aucun pilote I²C propriétaire ou Bluetooth autonome
n'est fourni. Le clavier interne i8042 et les claviers USB fonctionnent ensemble :
une touche n'est relâchée qu'après le dernier clavier qui la maintient.
Le runtime reprend explicitement le contrôleur i8042 au firmware avant de le
lire. Un récepteur USB composite n'exclut donc plus le clavier intégré.
`MIMIR_ARCADE_KEYBOARD_LAYOUT=fr` sélectionne les
raccourcis AZERTY sur les deux transports ; `us` conserve QWERTY. Le constructeur
Python propose aussi `--keyboard-layout fr|us` et `--video-mode`.

Le programme statique est lié à partir de 32 Mio pour éviter les pages basses
encore utilisées par UEFI. Les modules sont déplacés dans des pages réservées,
puis chaque arène du runtime est allouée explicitement. Les appels au firmware
restaurent son contexte processeur ; les services UEFI ne sont pas un système
d'exploitation. Une sonde vérifie sur 128 polls espacés de 3 ms les registres
XMM/YMM, x87, MXCSR, les bases FS/GS et les registres généraux non volatils.
Le mode BIOS continue de fonctionner après prise en charge
directe du processeur. L'application EFI reste non signée : Secure Boot doit
autoriser son exécution.

Les images de référence sont destinées à QEMU et aux périphériques décrits
ici. Aucune compatibilité avec tous les PC Intel/AMD n'est déduite de leur
architecture CPU. Une validation sur carte physique exige aussi le chargeur,
le framebuffer, le clavier et le contrôleur de stockage réels.

Les chemins d'exécution commencent à `/arcade`, avec `/tmp` pour les fichiers
temporaires non persistants. Les checkpoints/profils persistent sur le disque IDE primaire,
dans une région réservée commençant au LBA 131072 (64 Mio). Deux générations de 96 Mio maximum chacune
avec somme de contrôle protègent la validation d'un snapshot. La construction
conserve cette région de `arcade-bios.bin` et le fichier de stockage UEFI.
Aucun périphérique physique de l'hôte n'est ouvert par les scripts. Le runtime
refuse d'écrire sur un disque inconnu : les images construites portent un
marqueur d'initialisation Arcade au LBA 131071. Un disque existant sans ce
marqueur ni snapshot Arcade valide n'est pas initialisé automatiquement.

En l'absence de disque IDE compatible, les fichiers et sauvegardes restent
en RAM jusqu'à l'arrêt : l'interface affiche **« SAUVEGARDES TEMPORAIRES · RAM »**.
Ce mode permet de jouer et d'apprendre depuis une clé UEFI sans prétendre
enregistrer les modèles sur la clé. Un disque détecté mais inconnu reste refusé ;
il n'est pas réinitialisé ni traité comme un volume Arcade autorisé.

Le volume est propre à ce runtime, pas un volume ext2/FAT. Les fichiers sont
accessibles aux mêmes API C++ et sérialiseurs Mímir. Le montage UEFI fourni
utilise une image séparée pour les sauvegardes ; le support de démarrage EFI
est en lecture seule. La durabilité dépend des appels de synchronisation
et des checkpoints du jeu. La publication atomique d'un `latest.json` sous
`/arcade` synchronise le volume avant de confirmer le succès ; une fin normale
synchronise aussi le volume. Les erreurs disque ou de capacité sont remontées
au programme en conservant la génération persistante précédente.

Le runtime ne fournit pas de pile réseau, de processus enfants ni de pilotes de
stockage USB/NVMe/AHCI. Les entrées USB UEFI utilisent les pilotes du firmware ;
cela n'ajoute pas la persistance sur une clé USB. L'adversaire réseau Ollama ne fonctionne donc pas sur cette
cible. Le calcul et l'apprentissage locaux des dix jeux sont indépendants de
ce service. Un PC réel doit offrir les périphériques indiqués ; le simple
fait d'avoir un processeur x86_64 n'est pas suffisant.

## Chargeur externe et x86-bootloader

Un chargeur Multiboot2 externe peut utiliser le même runtime :

```grub
multiboot2 /arcade-loader.bin arcade --player-profile /arcade/player-profiles
module2 /arcade.elf app
module2 /assets.img fs
boot
```

Contrat d'entrée : charger les segments ELF du runtime à leur adresse physique
(1 Mio), puis entrer à `_start`, en mode protégé 32 bits, pagination désactivée,
avec `EAX=0x36d76289` et `EBX=adresse_des_tags_Multiboot2`. Le premier module
est l'ELF Arcade, le second l'archive d'assets. Un tag framebuffer RGB est
nécessaire pour jouer. Le runtime effectue lui-même le passage en mode long.
`runtime/boot.S` et `runtime/kernel.ld` définissent ce contrat dans le code.

L'intégration au projet `x86-bootloader` fourni séparément doit satisfaire ce
contrat. Un chargeur CHS qui entre à `0x1000` en mode protégé 32 bits ne peut
pas appeler directement l'ELF64 Arcade : déclarer `bits 64` dans une source
assembleur ne configure pas le mode long. Le
[second étage BIOS](boot/bios_stage2.asm) fournit la lecture LBA avec tampon
bas, le chargement au-dessus de 1 Mio et les tags nécessaires. L'image
`arcade-bios.bin` utilise ce chemin ; la construction n'édite pas un chargeur
tiers.

## Vérification

```sh
python3 examples/arcade/baremetal/graphics/tests/run.py
python3 examples/arcade/baremetal/tests/test_runtime_abi.py
python3 examples/arcade/baremetal/tests/test_uefi_input.py
python3 examples/arcade/baremetal/tests/test_hid_pointer.py
python3 examples/arcade/baremetal/tests/test_uefi_context.py --build-dir build-arcade-baremetal --timeout 60
python3 examples/arcade/baremetal/tests/test_uefi_usb.py --build-dir build-arcade-baremetal
python3 examples/arcade/baremetal/tests/test_native.py --timeout 900
python3 examples/arcade/baremetal/tests/test_storage.py
python3 examples/arcade/baremetal/tests/boot_graphics.py --skip-build --firmware both --timeout 900
```

| Vérification | Ce qu'elle contrôle |
| --- | --- |
| `graphics/tests/run.py` | Rendu logiciel, texte français, pièces, événements et décodage PNG, sans SFML système |
| `test_runtime_abi.py` | Structures et bornes du sous-ensemble d'ABI utilisé par la libc |
| `test_uefi_input.py` | Décodage HID, appuis/relâchements, combinaisons et agrégation des pointeurs |
| `test_hid_pointer.py` | Parseur réel des descripteurs/rapports HID relatifs et absolus, IDs et champs signés |
| `test_uefi_context.py` | Préservation du contexte CPU/FPU sur 128 appels au firmware, sans contrôleur PS/2 |
| `test_uefi_usb.py` | Clavier et souris USB sans contrôleur PS/2, tablette/hub et interface réelle |
| `test_native.py` | Démarrage QEMU et suite réelle des dix jeux, gradients et reprise d'Adam |
| `test_storage.py` | Redémarrage et persistance BIOS/UEFI, récupération après corruption ou arrêt brutal après `latest.json`, refus d'un disque inconnu |
| `boot_graphics.py` | Vues interactives F1–F10, entrées et activité du modèle commun, séparément en BIOS et UEFI |

`boot_graphics.py --skip-build` suppose une image interactive déjà construite,
sans l'option Arcade `--self-test` embarquée. Ses captures et rapports QEMU
sont des preuves de cette configuration émulée ; ils ne valident pas un
chargeur externe ni un PC physique. Les tests indiqués ici doivent être
exécutés sur les artefacts à distribuer avant d'en annoncer la validation.

La validation QEMU de cette mise à jour couvre clavier/souris USB, hub et tablette
sans PS/2, Arcade réel en 2560×1600 avec sélection Snake et sortie Échap, les dix
vues BIOS et la sonde de contexte EFI. Les commandes et preuves attendues sont
détaillées dans le [guide des tests](tests/README.md). Le touchpad d'un portable
doit encore être vérifié sur son firmware physique.

Voir aussi les [commandes et règles des jeux](../README.md) et les
[firmwares de la CLI Mímir](../../../firmware/README.md), qui constituent une
autre application du runtime.
