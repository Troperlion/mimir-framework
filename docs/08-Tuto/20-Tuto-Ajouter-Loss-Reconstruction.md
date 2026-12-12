# Utiliser puis ajouter une loss de reconstruction

Une loss de reconstruction mesure l’écart entre une sortie et sa cible. Cet
atelier compare les pertes natives existantes, vérifie leurs gradients, puis
explique comment intégrer `logcosh` dans le moteur, ses sélecteurs et ses
runtimes. Il utilise de petits tableaux, sans dataset ni checkpoint externe.

## Choisir son parcours

| Niveau | Prérequis | Travail et preuve de réussite |
| --- | --- | --- |
| 1 — Utilisateur | Comprendre sortie, cible et moyenne | Choisir MSE, MAE ou Huber et lire leur valeur |
| 2 — Développeur | Compiler un petit programme C++17 | Appeler la loss native et vérifier son gradient |
| 3 — Extension CPU | Modifier un calcul et ses tests | Ajouter `logcosh` avec une formule stable |
| 4 — Maintenance moteur | Routage, configuration et interfaces | Éviter un faux support GPU et exposer le choix dans HTOP/Viz |

**`logcosh` n’est pas une loss livrée par Mímir.** Les deux premiers niveaux
fonctionnent avec le framework existant. Les suivants sont un atelier
d’intégration à réaliser sur votre branche ; ils ne changent pas le moteur
simplement en ajoutant un nom dans une configuration.

## Sur cette page

- [1. Choisir une perte existante](#1-choisir-une-perte-existante)
- [2. Vérifier la loss native et son gradient](#2-vérifier-la-loss-native-et-son-gradient)
- [3. Définir LogCosh et sa réduction](#3-définir-logcosh-et-sa-réduction)
- [4. Ajouter le calcul au moteur](#4-ajouter-le-calcul-au-moteur)
- [5. Relier modèles, scripts et interfaces](#5-relier-modèles-scripts-et-interfaces)
- [6. Étendre un runtime device](#6-étendre-un-runtime-device)
- [7. Vérifier et interpréter les résultats](#7-vérifier-et-interpréter-les-résultats)

## 1. Choisir une perte existante

Pour un résidu `d = prediction - target`, les pertes natives de pixels se
comportent ainsi :

| Nom | Contribution avant moyenne | Utilisation et condition |
| --- | --- | --- |
| `mse`, alias `l2` | `d*d` | Pénaliser fortement les grands écarts |
| `mae`, alias `l1` | `abs(d)` | Réduire l’influence des grands écarts ; gradient nul au résidu zéro |
| `huber`, alias `smoothl1`/`smooth_l1` | `0.5*d*d` si `abs(d) <= delta`, sinon `delta*(abs(d)-0.5*delta)` | Transition quadratique/linéaire réglée par `huber_delta` |
| `charbonnier` | `sqrt(d*d + eps*eps)` | Approximation lisse de MAE, réglée par `charbonnier_eps` |
| `gaussian_nll` | `0.5*(d*d/(sigma*sigma) + log(sigma*sigma))` | Variance constante, réglée par `gaussian_nll_sigma` |
| `bce` | Entropie croisée binaire | Prédiction interprétée comme probabilité ; cible binaire ou entre 0 et 1 |

L’alias `smoothl1` utilise ici la formule Huber du tableau. Ne transposez pas
une convention de normalisation provenant d’un autre framework. Charbonnier
vaut `eps` au résidu nul ; cette constante ne signifie pas un échec du modèle.
La NLL gaussienne peut être négative si `sigma < 1`.

Pour VAEConv, la configuration du modèle accepte par exemple cet **extrait** :

```json
{
  "recon_loss": "huber",
  "huber_delta": 0.25
}
```

Placez ces champs dans `model` ou `training` de votre fichier de lancement
VAEConv, en conservant ses autres champs obligatoires. Le script
`scripts/lua/training/train_vae_conv.lua` fusionne ces configurations puis
applique `--recon-loss`. Pour découvrir les options sans entraîner ni lire un
dataset :

```bash
./run_mimir.sh --lua scripts/lua/training/train_vae_conv.lua -- --help
```

Ce réglage est consommé par les chemins de reconstruction prévus à cet effet.
Le `trainStep` spécialisé de `BasicMLPModel` calcule sa propre MSE : ajouter
`recon_loss` à sa configuration ne remplace pas automatiquement cette formule.
Pour VAEText avec une tête de logits de tokens, utilisez `ce` et les cibles
entières, dimensions de séquence et vocabulaire attendus. Une loss de pixels
ne remplace pas une entropie croisée multiclasse.

## 2. Vérifier la loss native et son gradient

Voici un programme C++ complet, à enregistrer dans
`Tests/test_tutorial_reconstruction.cpp` sur votre branche d’exercice :

```cpp
#include "runtimes/ops_loss_and_grad.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

static void require(bool condition) {
    if (!condition) throw std::runtime_error("tutorial reconstruction contract failed");
}

int main() {
    std::vector<float> p{0.2f, -0.4f, 0.7f}, t{0.0f, 0.0f, 0.2f};
    RuntimeLossGrad::PixelLossOptions options;
    options.huber_delta = 0.25f;
    for (const char* type : {"mse", "mae", "huber"}) {
        const auto out = RuntimeLossGrad::pixel_loss_and_grad(p, t, type, options);
        require(out.grad.size() == p.size());
        constexpr float h = 1e-3f;
        for (size_t i = 0; i < p.size(); ++i) {
            auto plus = p, minus = p;
            plus[i] += h;
            minus[i] -= h;
            const double numerical =
                (RuntimeLossGrad::pixel_loss_and_grad(plus, t, type, options).loss -
                 RuntimeLossGrad::pixel_loss_and_grad(minus, t, type, options).loss) / (2*h);
            require(std::abs(numerical - out.grad[i]) < 1e-4);
        }
        std::cout << type << " loss=" << out.loss << " grad0=" << out.grad[0] << '\n';
    }
    std::cout << "TUTORIAL_RECON_NATIVE_OK\n";
}
```

Enregistrez ensuite cette cible avec l’utilitaire CMake existant dans
`Tests/CMakeLists.txt` :

```cmake
mimir_add_test(Tutorial.Reconstruction test_tutorial_reconstruction.cpp)
```

Après configuration de votre build avec `MIMIR_ENABLE_TESTS=ON`, compilez et
exécutez votre cible :

```bash
cmake --build build --target Tutorial.Reconstruction --parallel 2
OMP_NUM_THREADS=1 MIMIR_RUNTIME_AUTOTUNE=0 \
  ctest --test-dir build --output-on-failure -R '^Tutorial\.Reconstruction$'
```

`Tutorial.Reconstruction` est la cible que **vous venez de créer**. Elle ne
préexiste pas dans le dépôt. Le programme appelle bien
`RuntimeLossGrad::pixel_loss_and_grad`, donc le routage et la référence native,
plutôt qu’une réécriture de la MSE. En exécution directe, ses valeurs sont :

```text
mse loss=0.15 grad0=0.133333
mae loss=0.366667 grad0=0.333333
huber loss=0.0608333 grad0=0.0666667
TUTORIAL_RECON_NATIVE_OK
```

La différence finie compare le gradient retourné à la variation réelle de la
loss quand un seul élément change. Évitez les points non dérivables pour MAE
et les frontières du clamp de BCE. Une réussite ne démontre ni apprentissage
sur images, ni qualité de reconstruction.

## 3. Définir LogCosh et sa réduction

Nous choisissons une échelle fixe de 1 et une moyenne sur les `N` éléments :

\[
L=\frac{1}{N}\sum_i a_i\log(\cosh(d_i)),\qquad
\frac{\partial L}{\partial p_i}=\frac{a_i}{N}\tanh(d_i).
\]

`a_i` vaut 1 sans masque, sinon `max(0, weights[i])`. La réduction native divise
par **N**, pas par la somme des poids. Un poids nul enlève la contribution d’un
pixel sans changer le dénominateur. Un poids négatif est traité comme zéro.

Calculer directement `log(cosh(d))` déborde pour un grand résidu. Avec
`a = abs(d)`, utilisez `a + log1p(exp(-2*a)) - log(2)`. Cette expression et sa
dérivée restent finies à `d = ±1000`.

Créez `/tmp/logcosh_reference.cpp` :

```cpp
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

struct Result { double loss; std::vector<double> grad; };

Result logCosh(const std::vector<double>& p, const std::vector<double>& t,
               const std::vector<double>& weights) {
    if (p.empty() || p.size() != t.size() || p.size() != weights.size())
        throw std::invalid_argument("invalid reference shape");
    Result out{0.0, std::vector<double>(p.size())};
    const double invN = 1.0 / double(p.size());
    for (size_t i = 0; i < p.size(); ++i) {
        const double d = p[i] - t[i], a = std::abs(d);
        const double w = std::max(0.0, weights[i]);
        out.loss += w * (a + std::log1p(std::exp(-2*a)) - std::log(2.0)) * invN;
        out.grad[i] = w * std::tanh(d) * invN;
    }
    return out;
}

int main() {
    const std::vector<double> p{0.2, -0.4, 0.7, 0.0};
    const std::vector<double> t{0.0, 0.0, 0.2, 0.0}, w{0.5, 2.0, -1.0, 1.0};
    const auto out = logCosh(p, t, w);
    constexpr double h = 1e-5;
    for (size_t i = 0; i < p.size(); ++i) {
        auto plus = p, minus = p;
        plus[i] += h;
        minus[i] -= h;
        const double numeric = (logCosh(plus,t,w).loss - logCosh(minus,t,w).loss)/(2*h);
        assert(std::abs(numeric - out.grad[i]) < 1e-8);
    }
    assert(std::abs(out.grad[0] - 0.5*std::tanh(0.2)/4.0) < 1e-12);
    assert(std::abs(out.grad[1] - 2.0*std::tanh(-0.4)/4.0) < 1e-12);
    assert(out.grad[2] == 0.0 && out.grad[3] == 0.0);
    const auto large = logCosh({1000.0, -1000.0}, {0, 0}, {1, 1});
    assert(std::isfinite(large.loss));
    assert(std::abs(large.loss - (1000.0 - std::log(2.0))) < 1e-10);
    assert(large.grad[0] == 0.5 && large.grad[1] == -0.5);
    assert(logCosh({0}, {0}, {1}).loss == 0);
    assert(std::abs(logCosh({0.4}, {0}, {1}).loss -
                    logCosh({-0.4}, {0}, {1}).loss) < 1e-12);
    std::cout << "LOGCOSH_REFERENCE_OK\n";
}
```

```bash
c++ -std=c++17 -O2 /tmp/logcosh_reference.cpp -o /tmp/logcosh_reference
/tmp/logcosh_reference
```

Attendez `LOGCOSH_REFERENCE_OK`. Ce programme valide la formule, la moyenne,
le masque et les grands résidus ; il ne valide pas encore l’intégration
Mímir. Son refus des tableaux vides est un choix de ce banc mathématique ;
l’API native existante retourne un résultat vide pour un vecteur vide ou une
différence de taille.

## 4. Ajouter le calcul au moteur

Le chemin natif est défini par ces fichiers :

| Fichier et symbole | Rôle et modification pour LogCosh |
| --- | --- |
| `src/runtimes/ops_loss_and_grad.hpp`, `PixelLossOptions` | Contrat public ; aucune option supplémentaire n’est nécessaire avec notre échelle fixe |
| `src/runtimes/ops_loss_and_grad.cpp`, `canonical_pixel_loss_name` | Ajouter éventuellement l’alias `log_cosh` vers `logcosh` |
| Même fichier, `Host::pixel_loss_and_grad` | Ajouter le calcul CPU avant le dernier `else` MSE |
| `src/runtimes/losses/LossDispatch.hpp`, `Request` | Transporter le nom existant dans `type` ; conserver `Operation::Pixel` |
| `src/runtimes/losses/LossDispatch.cpp`, `deviceSizeFits` | Refuser LogCosh sur device tant que les kernels ne le calculent pas |
| `Tests/test_recon_losses.cpp` | Ajouter valeurs attendues, différence finie, alias et masque |

Il n’existe pas d’enum par formule de pixels. `Operation::Pixel`, `SSIM`,
`Spectral` ou `CrossEntropy` décrivent des opérations plus larges : n’ajoutez
pas une opération distincte pour ce seul nom de loss.

Dans la boucle de `Host::pixel_loss_and_grad`, insérez cet **extrait** avant
le `else` final, en conservant la chaîne `if` existante :

```cpp
} else if (type == "logcosh") {
    const double a = std::abs(diff);
    sum += weight * (a + std::log1p(std::exp(-2.0*a)) - std::log(2.0));
    out.grad[i] = static_cast<float>(weight * inv_n * std::tanh(diff));
```

La fonction termine déjà par `sum * inv_n + relation_loss`. Ne divisez pas
une seconde fois `sum` dans ce bloc. Conservez la condition `!relation_only`
de la boucle et l’ajout de la supervision spatiale après celle-ci. LogCosh
n’a pas à absorber cette loss de relations.

Dans `deviceSizeFits`, ajoutez ce refus après la validation de base :

```cpp
if (r.operation == Operation::Pixel &&
    canonical_pixel_loss_name(r.type) == "logcosh")
    return false;
```

Ne le mettez pas dans `valid` : cette dernière est utilisée aussi par le CPU.
Le routeur `RuntimeRouter::dispatchReconstructionLoss` conserve alors son
candidat CPU. Les entrées CUDA, ROCm, Vulkan, OpenCL et TPU utilisent cette
limite device ; vérifiez-la aussi dans tout runtime que vous avez ajouté.

> **Attention**
> Un nom de pixels inconnu passe actuellement par le `else` MSE du host et par
> le type numérique 0 du pack device. L’absence d’erreur ne prouve donc pas le
> support de `logcosh`. Testez une valeur qui distingue les deux formules :
> pour un résidu unique de 1, LogCosh vaut environ `0.43378083` et son gradient
> `0.76159416`, contre `1` et `2` pour MSE.

## 5. Relier modèles, scripts et interfaces

`Model::trainStep` et les chemins VAE consomment une configuration, mais un
modèle spécialisé peut définir sa propre loss. Avant de modifier un modèle,
suivez l’appel réel dans `src/Model.cpp`, `src/Models/VAETraining.cpp` ou sa
classe spécialisée. Ne changez pas les pertes de détection ou de tokens en
modifiant arbitrairement une chaîne globale.

Pour proposer LogCosh comme choix de reconstruction de pixels :

1. Dans `src/ModelRuntimeConfig.cpp`, ajoutez `logcosh` aux choix et à la note
   du champ `recon_loss` des modèles de pixels. Gardez le choix unique `ce`
   pour la tête de logits de VAEText.
2. Dans `src/viz/ReconstructionLossSelection.hpp`, passez le tableau de 7 à
   8 entrées, ajoutez `"logcosh"` **à la fin** et retournez 7 dans
   `reconstructionLossIndex` pour ce nom. Préservez les indices précédents.
   `reconstructionLossName` et `nextReconstructionLoss` utilisent déjà la
   taille du tableau et les choix du modèle.
3. Vérifiez le nom affiché, la navigation et la configuration active dans
   HTOP/Viz. Le label seul ne suffit pas : une mise à jour doit réellement
   produire la valeur et le gradient LogCosh du test précédent.
4. Dans `scripts/lua/training/train_vae_conv.lua`, l’option `--recon-loss`
   transmet déjà la chaîne à `cfg.recon_loss`. Mettez à jour son aide et les
   listes de valeurs de vos scripts ; n’ajoutez pas un deuxième calcul Lua.
5. Vérifiez les bridges que vous distribuez. Un bridge qui transmet librement
   la configuration n’a pas besoin d’une nouvelle fonction numérique ; un
   schéma ou un sélecteur qui énumère les noms doit inclure `logcosh`.

La normalisation d’affichage dans `src/Visualizer.cpp` n’est pas la loss
moteur. Décidez d’une échelle d’affichage et testez-la sans changer la valeur
brute des métriques enregistrées.

Le choix est une chaîne dans `modelConfig`, pas un nouvel état de moments à
sauvegarder. Vérifiez son aller-retour avec l’architecture et le checkpoint
que votre modèle utilise. Une reprise avec une autre loss change l’objectif
d’entraînement : affichez ce choix et conservez-le dans votre configuration
de run. Aucune conversion des poids ne suffit à rendre ce changement neutre.

## 6. Étendre un runtime device

Une fois le chemin CPU validé, choisissez un identifiant pixel libre dans
`RuntimeLossGrad::parameters` de `LossDispatch.cpp` ; les types actuels vont de
0 à 5. Implémentez la même formule, son gradient et sa réduction dans le corps
partagé de `scripts/python/dev/generate_loss_kernels.py`, puis régénérez :

```bash
python3 scripts/python/dev/generate_loss_kernels.py
```

Cette commande exige `glslangValidator` et `spirv-val`. Elle produit
`reconstruction.cl`, `reconstruction.comp`, `LossCudaKernel.cuh` et
`LossShaderData.hpp` dans `src/runtimes/losses`. Modifiez le générateur ; une
édition limitée à ces sorties serait effacée à la régénération. Contrôlez les
fonctions mathématiques et conversions spécifiques à CUDA/HIP, OpenCL et GLSL,
notamment si vous introduisez `log1p` ou `tanh`.

Adaptez également le worker TPU si vous annoncez ce backend. Retirez le refus
de `deviceSizeFits` uniquement quand **tous les consommateurs concernés**
comprennent le nouvel identifiant, ou remplacez-le par un refus explicite dans
chaque backend restant sans implémentation.

Le résultat doit contenir `count` gradients et une loss finale complète. Le
routeur peut calibrer plusieurs candidats sur des résultats temporaires :
n’ajoutez pas d’écriture de fichier ou d’état global à un kernel ou à son
adaptateur. Une preuve CPU ne valide pas un lancement GPU.

## 7. Vérifier et interpréter les résultats

Les cibles existantes suivantes couvrent les pertes et leur routage :

```bash
cmake --build build --target ModelTest.ReconLosses \
  RuntimeTest.ReconstructionLoss ModelTest.VAETextReconLoss --parallel 2
ctest --test-dir build --output-on-failure \
  -R '^(ModelTest\.(ReconLosses|VAETextReconLoss)|RuntimeTest\.ReconstructionLoss)$'
```

Ajoutez vos cas `logcosh` à `ModelTest.ReconLosses` et au test de routage :

- résidu zéro, positif, négatif et grand résidu ; valeur attendue indépendante ;
- gradient numérique avec `h = 1e-3` et tolérance float adaptée, par exemple
  `2e-3`, puis comparaison à la formule analytique ;
- masque nul, négatif et non uniforme, avec division par le nombre d’éléments ;
- tailles vides et différentes, alias optionnel et `relation_only` ;
- sélection CPU effective pendant la phase où LogCosh est CPU seulement ;
- refus de LogCosh pour VAEText à tête de logits et conservation de `ce` ;
- choix, affichage, sauvegarde et rechargement du nom dans le modèle de pixels.

Les tests `RuntimeTest.VULKANReconstructionLoss`,
`RuntimeTest.OPENCLReconstructionLoss`, `RuntimeTest.CUDAReconstructionLoss` et
`RuntimeTest.ROCMReconstructionLoss` doivent être étendus et exécutés sur le
matériel correspondant après son port. Un test marqué « skipped » indique
l’absence du backend requis ; ce résultat n’est pas une validation du kernel.

**Exercices :** comparer MSE et LogCosh pour des résidus croissants ; expliquer
pourquoi les gradients LogCosh saturent ; remplacer la division par `N` par
une division par la somme des poids et écrire le test qui détecte ce changement.

## Validation de cet atelier

Le programme natif du niveau 2 a été compilé et exécuté contre une bibliothèque
statique Mímir déjà construite : ses trois différences finies et son marqueur
ont été obtenus. Le programme autonome LogCosh a également été exécuté. La
commande d’aide VAEConv est vérifiée séparément, sans dataset. Ces vérifications
ne constituent pas une reconstruction complète du moteur ni l’exécution des
futures cibles d’exercice. L’atelier laisse au lecteur l’intégration de
`logcosh`, ses sélecteurs, sa reprise native et ses kernels device.

## Étapes suivantes

- [Utiliser puis ajouter un optimiseur](19-Tuto-Ajouter-Optimiseur.md)
- [Écrire une opération et son backward](05-Tuto-Ajouter-Op.md)
- [Modifier ou ajouter un runtime](04-Tuto-Modifier-Ou-Ajouter-Runtime.md)
- [Checkpoints et reprise](../02-User-Guide/08-Checkpoints.md)
