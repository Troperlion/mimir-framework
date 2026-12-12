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

# Démarrage BIOS ou UEFI dans QEMU, clavier et souris PS/2.
./examples/arcade/run.sh --baremetal --firmware bios
./examples/arcade/run.sh --baremetal --firmware uefi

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
| `arcade-loader.bin` | Runtime ELF64 avec entrée Multiboot2 en mode protégé 32 bits |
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

La cible actuelle est un PC x86_64 avec 2 Gio de RAM, framebuffer RGB linéaire
32 bits (VBE BIOS ou framebuffer Multiboot2 UEFI), accessible sous 4 Gio,
ports PS/2 et UART COM1.
Le rendu CPU adapte le canevas Arcade au framebuffer et embarque sa police.
La configuration de référence est QEMU PC, CPU `max` (les instructions sont détectées à l’exécution), disque IDE primaire.
Le runtime est mono-thread ; OpenMP et les backends GPU sont désactivés.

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

Le volume est propre à ce runtime, pas un volume ext2/FAT. Les fichiers sont
accessibles aux mêmes API C++ et sérialiseurs Mímir. Le montage UEFI fourni
utilise une image séparée pour les sauvegardes ; le support de démarrage EFI
est en lecture seule. La durabilité dépend des appels de synchronisation
et des checkpoints du jeu. La publication atomique d'un `latest.json` sous
`/arcade` synchronise le volume avant de confirmer le succès ; une fin normale
synchronise aussi le volume. Les erreurs disque ou de capacité sont remontées
au programme en conservant la génération persistante précédente.

Le runtime ne fournit pas de pile réseau, de processus enfants ni de pilotes
USB/NVMe/AHCI. L'adversaire réseau Ollama ne fonctionne donc pas sur cette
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
python3 examples/arcade/baremetal/tests/test_native.py --timeout 900
python3 examples/arcade/baremetal/tests/test_storage.py
python3 examples/arcade/baremetal/tests/boot_graphics.py --skip-build --firmware both --timeout 900
```

| Vérification | Ce qu'elle contrôle |
| --- | --- |
| `graphics/tests/run.py` | Rendu logiciel, texte français, pièces, événements et décodage PNG, sans SFML système |
| `test_runtime_abi.py` | Structures et bornes du sous-ensemble d'ABI utilisé par la libc |
| `test_native.py` | Démarrage QEMU et suite réelle des dix jeux, gradients et reprise d'Adam |
| `test_storage.py` | Redémarrage et persistance BIOS/UEFI, récupération après corruption ou arrêt brutal après `latest.json`, refus d'un disque inconnu |
| `boot_graphics.py` | Vues interactives F1–F10, entrées et activité du modèle commun, séparément en BIOS et UEFI |

`boot_graphics.py --skip-build` suppose une image interactive déjà construite,
sans l'option Arcade `--self-test` embarquée. Ses captures et rapports QEMU
sont des preuves de cette configuration émulée ; ils ne valident pas un
chargeur externe ni un PC physique. Les tests indiqués ici doivent être
exécutés sur les artefacts à distribuer avant d'en annoncer la validation.

Voir aussi les [commandes et règles des jeux](../README.md) et les
[firmwares de la CLI Mímir](../../../firmware/README.md), qui constituent une
autre application du runtime.
