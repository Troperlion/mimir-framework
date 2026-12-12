# Faceswap avec un modèle Mímir

Cet exemple Lua transfère un visage source dans une image cible. Il charge un
checkpoint **VAEConv natif Mímir**, encode le visage source en moyenne latente,
puis le reconstruit avec le décodeur du checkpoint. La reconstruction est
redimensionnée et fusionnée dans un masque elliptique à bord progressif.
Aucun modèle PyTorch, ONNX ou service distant n'intervient.

Le script Lua utilise un checkpoint entraîné sur des visages, RGB, 2D et sans
conditionnement texte. Le lanceur Python peut désormais entraîner automatiquement
un checkpoint à partir du visage source si `--checkpoint` est absent. Le script réutilise le
chargeur natif `scripts/lua/modules/vae_conv_inference.lua`, y compris la restauration
de la configuration et du prior latent. Les formats `raw_folder` et SafeTensors
natifs sont acceptés. Pour entraîner un VAEConv, voir
[`scripts/lua/training/train_vae_conv.lua`](../../scripts/lua/training/train_vae_conv.lua)
et son aide `--help`, avec un dataset de portraits recadrés et sans option texte.

Depuis la racine du dépôt :

```sh
./run_mimir.sh --lua examples/faceswap/faceswap.lua -- \
  --checkpoint checkpoint/visages/final \
  --source source.ppm --target cible.ppm \
  --source-box 20,10,100,120 --target-box 80,40,100,120 \
  --output resultat.ppm
```

Les rectangles sont `x,y,largeur,hauteur` en pixels, avec une origine à zéro dans
chaque image. Ils doivent être entièrement dans l'image. Les images d'entrée sont
au format **PPM P6 RGB 8 bits** ; la sortie conserve la taille de la cible. Son
dossier parent doit exister. Choisir un fichier de sortie distinct des entrées,
y compris à travers les liens symboliques.

Conversion facultative avec ImageMagick :

```sh
magick source.jpg -alpha off -depth 8 -compress none source.ppm
magick cible.jpg -alpha off -depth 8 -compress none cible.ppm
magick resultat.ppm resultat.png
```

Le transfert est une reconstruction puis composition, sans
repères faciaux, adaptation de pose/expression, correction d'éclairage ni modèle
d'échange d'identité conditionné par la cible. Utiliser des visages frontaux de
pose et d'éclairage proches. La fidélité de l'identité dépend du checkpoint ; un
VAE générique ou aléatoire ne fournit pas un faceswap réaliste. Les pixels hors du
rectangle cible restent identiques.

Test d'intégration CPU, depuis la racine :

```sh
python3 examples/faceswap/smoke.py
```

Le test crée un petit checkpoint à poids aléatoires dans un dossier temporaire,
exécute réellement l'encodeur et le décodeur Mímir, puis vérifie la taille de
sortie, la modification du visage et la conservation des pixels hors rectangle.
Il ne mesure pas la qualité visuelle et désactive les runtimes GPU.

## Détection automatique et images JPEG/PNG

Le lanceur `run.sh` crée `examples/faceswap/.venv` et y installe NumPy et
OpenCV 4 au premier lancement (connexion réseau nécessaire). Il utilise ensuite
ce Python dédié, sans dépendre de `PYTHONPATH` ni de fichiers dans `/tmp`.
Le programme Python détecte les visages avec YuNet (OpenCV Zoo, poids et licence
fournis dans `models/`), vérifie la présence de deux yeux et de la bouche, applique
l'orientation EXIF, convertit les photos en PPM temporairement et lance le modèle
**Mímir**. Le visage le plus grand est choisi par défaut ; `--source-face N` et
`--target-face N` sélectionnent un autre visage (indices à partir de zéro, triés
par taille décroissante). Si aucun visage n'est détecté, le programme s'arrête.
OpenCV sert uniquement à la détection et aux conversions d'images. Une zone
réduite à un œil n'est plus acceptée à la place d'un visage. Le recadrage inclut
les cinq repères faciaux ; les photos inclinées sont également prises en charge.

```sh
./examples/faceswap/run.sh \
  --source examples/IMG_20250111_213002_560.jpg \
  --target examples/IMG-20250201-WA0013.jpeg \
  --output examples/faceswap-resultat.png
```

Sans `--checkpoint`, le programme recadre le visage **source**, prépare trois
variations légères de luminosité et appelle `scripts/lua/training/train_vae_conv.lua`.
La cible ne sert pas à l'entraînement. Le défaut renforcé est un modèle 128×128, 16 canaux de base et 32 canaux
latents, entraîné pendant 1 000 époques (3 000 mises à jour), avec MSE, KL nul et
latent déterministe. Le précédent réglage utilisait 64×64, 8 canaux de base,
8 canaux latents et 200 époques. Il
apprend à reconstruire cette source ; ce n'est pas un apprentissage d'identité
conditionné par la cible et trois variantes d'une photo ne remplacent pas un
corpus de visages. Le résultat reste un prototype à résolution limitée.

Options : `--epochs N` (budget total), `--image-size 32|64|128`,
`--base-channels N` (16), `--latent-channels N` (32), `--threads N`
(2 par défaut) et `--train-dir PATH` (`checkpoint/faceswap-auto` par défaut).
L'entraînement automatique et son inférence utilisent le CPU ; les backends GPU,
y compris ROCm, sont désactivés pour ce chemin.

Le dossier de run dépend du visage recadré, de la recette versionnée et du script
natif d’entraînement. Il
contient le dataset préparé, `recipe.json`, `command.json`, `train.log` et les
checkpoints natifs (poids, optimiseur et boucle). Une sauvegarde est demandée
toutes les 20 époques. Une coupure reprend au dernier checkpoint complet ; les
mises à jour postérieures à cette sauvegarde peuvent être refaites. Un run terminé
est réutilisé sans entraînement supplémentaire. Changer la source ou les
paramètres crée un autre run. La détection est recalculée à chaque lancement.

Pour utiliser un checkpoint existant sans entraînement, ajouter
`--checkpoint /chemin/checkpoint`. Pour afficher seulement les rectangles,
ajouter `--detect-only` (aucun entraînement).

Test natif de l'entraînement, de la réutilisation et de la reprise partielle :

```sh
examples/faceswap/.venv/bin/python examples/faceswap/smoke_training.py
```

## Interface live

```sh
./examples/faceswap/run.sh --live \
  --source examples/IMG_20250111_213002_560.jpg \
  --target examples/IMG-20250201-WA0013.jpeg \
  --output examples/faceswap-resultat.png
```

La fenêtre locale affiche les photos source/cible immédiatement, puis montre
le visage source réellement recadré et le rectangle de transfert sur la cible. La détection,
l'entraînement éventuel et la reconstruction Mímir s'exécutent dans un processus
séparé. Le statut indique les époques d'entraînement puis le chargement du résultat.
Les curseurs ajustent en direct l'intensité, le bord progressif, la taille et la
position du visage **reconstruit par le modèle**. L'aperçu réduit garde les
réglages fluides ; « Enregistrer le résultat » compose à la résolution de la cible
et applique les réglages courants. L'image reste inchangée hors du masque.
Fermer la fenêtre arrête aussi le traitement en cours ; une sauvegarde native
complète existante permet la reprise au prochain lancement.

L'interface nécessite un bureau graphique et Tkinter (`python3-tk` sur Debian/
Ubuntu). Elle utilise OpenCV headless pour le traitement et Tk pour l'affichage.
Le bouton d'enregistrement ne devient actif qu'une fois le résultat Mímir reçu.
La sortie n'est écrite que lorsque ce bouton est utilisé. Le flux live concerne
les réglages sur les photos fournies ; la qualité reste celle du modèle entraîné.

Test de la vraie fenêtre, avec un affichage graphique disponible :

```sh
examples/faceswap/.venv/bin/python examples/faceswap/smoke_live.py \
  --source examples/IMG_20250111_213002_560.jpg \
  --target examples/IMG-20250201-WA0013.jpeg
```

## Régression de détection sur les photos fournies

```sh
examples/faceswap/.venv/bin/python examples/faceswap/smoke_detection.py
```

Le test vérifie que les yeux, le nez et la bouche des deux photos sont à
l'intérieur du recadrage, et qu'une image vide est rejetée. Le changement de
recadrage source produit un nouveau run : les anciens modèles entraînés sur
l'œil ne sont pas réutilisés automatiquement.

## Dataset de photos d'une seule personne

Le dossier peut contenir des photos de la personne entière : les visages sont
**détectés et recadrés automatiquement** avant l'entraînement. Les sous-dossiers
et les liens symboliques sont parcourus ; cycles et doublons réels sont évités.
L'image originale reste intacte. Si une photo contient plusieurs visages, le plus
grand est sélectionné : utiliser un dossier représentant bien la même personne.

Entraîner uniquement, sans photo cible :

```sh
./examples/faceswap/run.sh --train-only \
  --dataset-root /chemin/vers/photos_personne \
  --train-dir checkpoint/faceswap-personne \
  --epochs 50 --image-size 128 --base-channels 16 --latent-channels 32 --threads 2
```

Le programme affiche `FACESWAP_TRAIN_OK checkpoint=...` avec le chemin exact du
checkpoint utilisable avec `--checkpoint`. Le budget d'époques concerne ici
**toutes les images retenues**, sans les trois variations de la photo unique.
Par exemple, 100 visages et 50 époques représentent 5 000 mises à jour.

Pour entraîner puis transférer automatiquement :

```sh
./examples/faceswap/run.sh \
  --dataset-root /chemin/vers/photos_personne \
  --source examples/IMG_20250111_213002_560.jpg \
  --target examples/IMG-20250201-WA0013.jpeg \
  --train-dir checkpoint/faceswap-personne --epochs 50 \
  --output examples/faceswap-resultat.png
```

`--live` fonctionne aussi avec `--dataset-root`. Réutiliser les mêmes paramètres
permet de reprendre la préparation et l'entraînement, ou de réutiliser un modèle
terminé. Les recadrages sont conservés dans `prepared/items`, et chaque inventaire
d'images possède son propre dossier de visages actifs et son `manifest.json`.
Les photos illisibles ou sans visage sont ignorées avec leur raison dans le
rapport ; un dataset sans aucun visage exploitable est refusé. Modifier/ajouter/
supprimer des photos crée un nouvel inventaire et un autre run d'entraînement,
tout en réutilisant les recadrages inchangés. Aucun ancien recadrage supprimé ne
reste dans le dataset actif.

Si les images sont **déjà des visages recadrés**, `--dataset-cropped` utilise
l'image entière sans redétection. Ne pas employer cette option sur des photos de
la personne entière. `--dataset-root` et `--checkpoint` sont exclusifs.

Le réseau entraîné reste le VAEConv natif de reconstruction et le transfert
reste une composition : ajouter un dataset ne crée pas de mécanisme d'adaptation
de pose ou d'identité conditionné par la cible.

Test de préparation et d'entraînement natif (deux photos, une image vide, cache,
liens, suppression d'image, quatre vraies mises à jour, puis réutilisation) :

```sh
examples/faceswap/.venv/bin/python examples/faceswap/smoke_dataset.py
```
