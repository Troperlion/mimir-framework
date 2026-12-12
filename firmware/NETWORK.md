# Console réseau native PC

> **Statut :** pilote et client présents dans le checkout local, mais nouvelles sources non incluses dans cette publication documentaire. Les validations ci-dessous concernent cette implémentation locale.

Le pilote `runtime/net.cpp` utilise directement PCI, MMIO et DMA de l'Intel
82540EM (`8086:100e`, modèle QEMU `e1000`). Il ne charge ni noyau Linux, ni
bibliothèque réseau de l'hôte. Les contrôleurs d'autres familles et le Wi-Fi
demandent leurs propres pilotes.

Le runtime fournit Ethernet, ARP, IPv4 sans fragmentation, ICMP Echo et UDP.
Son adresse statique par défaut est `10.0.2.15` et son port est `7777`.
`BM_NET_IPV4=0x0a00020f` et `BM_NET_UDP_PORT=7777` permettent de les configurer.
Le traitement est interrogé par le runtime : pendant un long calcul sans
syscall ni point de service, les réponses peuvent attendre et des datagrammes
peuvent être perdus.

Cette console est désactivée par défaut. Elle est destinée à un réseau de
développement isolé : UDP ne fournit ni authentification, ni chiffrement,
ni retransmission. Il n'y a pas de serveur SSH, HTTP, TCP ou DHCP. Les
commandes reçues ne sont jamais exécutées par un shell du système hôte.

Chaque datagramme adressé au port de console contient l'une des commandes :

| Commande | Effet |
| --- | --- |
| `help` | Afficher les commandes du protocole |
| `status` | Afficher l'identité du pilote et ses limites |
| `ping` | Répondre `pong` |
| `attach` | Réserver la console pour l'adresse IP, MAC et le port source du client |
| `input TEXTE` | Ajouter les octets après l'espace à l'entrée standard ; les sauts de ligne sont conservés |
| `detach` | Libérer la console et supprimer l'entrée en attente |

Un second client reçoit `ERR console busy` tant que le premier est attaché.
Ce verrou de session empêche le mélange accidentel des entrées mais ne
constitue pas une authentification. L'entrée utilise une file bornée de
4096 octets ; une commande trop grande est rejetée sans insertion partielle.
Les sorties sont envoyées au client attaché en datagrammes de 1024 octets au
maximum. Un reset du firmware libère aussi la session.

Pour joindre la machine physique sur le même réseau isolé :

```sh
python3 firmware/net_console.py --host 10.0.2.15 --command status
python3 firmware/net_console.py --host 10.0.2.15
```

Avec le réseau utilisateur QEMU, ajouter à la commande QEMU du profil réseau :

```sh
-netdev user,id=mimir,hostfwd=udp:127.0.0.1:7777-:7777 -device e1000,netdev=mimir
```

Puis joindre `127.0.0.1` avec le client. Le serveur utilisateur QEMU réalise
seulement le transport de l'émulation ; le pilote et les protocoles du guest
restent ceux du firmware natif.

Les registres et descripteurs du pilote suivent le
[manuel Intel 8254x](https://www.intel.com/content/dam/doc/manual/pci-pci-x-family-gbe-controllers-software-dev-manual.pdf).
Le test `firmware/tests/test_network_driver.py` démarre un vrai noyau BIOS,
programme les anneaux DMA et vérifie ARP, ICMP, entrée et sortie UDP. Son
backend QEMU est une paire de sockets Unix privée ; il n'accède à aucun
réseau physique. Un sandbox qui bloque `getsockopt` nécessite une autorisation
d'IPC locale pour ce test, autrement signalé comme ignoré.
