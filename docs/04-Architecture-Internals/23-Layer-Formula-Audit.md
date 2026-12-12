# Formules des layers et audit des runtimes

Cette référence décrit les contrats mathématiques des 97 types du registre et
les vérifications associées. Elle sert à modifier un kernel, comparer deux
runtimes ou interpréter une différence de gradient. Les dispositions de poids
restent décrites dans [Layers et opérations](14-Layers-And-Ops.md).

## Sur cette page

- [Vérifier une formule](#vérifier-une-formule)
- [Contrats et corrections](#contrats-et-corrections)
- [Inventaire des 97 types](#inventaire-des-97-types)
- [Limites à prendre en compte](#limites-à-prendre-en-compte)
- [Résultats de validation](#résultats-de-validation)

## Vérifier une formule

Pour une fonction `y=f(x,w)` et un gradient amont `g`, le backward doit calculer
les dérivées de `sum(g*y)` par rapport à chaque entrée et paramètre réellement
utilisé. Les tests de différences finies perturbent chaque valeur autour du
même forward. Une égalité CPU/GPU seule ne prouve pas une dérivée : deux kernels
peuvent partager la même erreur.

Les récurrences sont aussi comparées à des équations indépendantes en double
précision. Les opérations stochastiques réutilisent le masque ou l’échantillon
réel du forward. Aux points non différentiables, le contrat précise le
sous-gradient retenu ; une différence finie centrale ne définit pas ce choix.

Les symboles `g`, `gamma`, `xhat` et `inv` désignent respectivement le gradient
amont, l’échelle affine, la valeur normalisée et l’inverse de l’écart type.
Les gradients de paramètres s’accumulent ; ils ne remplacent pas ceux des
branches précédentes du graphe.

## Contrats et corrections

### Normalisations

LayerNorm, GroupNorm et InstanceNorm utilisent une variance de population sur
un groupe de M valeurs. Avec `u=gamma*g`, leur adjoint est :

```text
dX = inv/M * (M*u - sum(u) - xhat*sum(u*xhat))
dGamma += sum(g*xhat)
dBeta  += sum(g)
```

En inférence, BatchNorm traite les statistiques conservées comme des constantes :
`dX=gamma*g/sqrt(running_var+eps)`. Il utilise les statistiques du batch lorsque
le forward les a utilisées. Le choix du groupe et le repli spatial doivent être
identiques dans les deux sens.

RMSNorm reste une normalisation avec gamma seulement :

```text
inv = 1/sqrt(mean(x*x)+eps)
y = gamma*x*inv
dX = gamma*g*inv - x*inv^3*mean(gamma*g*x)
dGamma += sum(g*x*inv)
```

Sa largeur est résolue dans l’ordre `in_features`, `embed_dim`, `shape.back()`,
`target_shape.back()`, taille totale. Les éventuels paramètres supplémentaires
ressemblant à beta restent inutilisés et ne reçoivent aucun nouveau gradient.
L’epsilon zéro accepté en forward est conservé au backward lorsque le groupe
rend le calcul défini.

GroupNorm couvre tous les échantillons `N×C×H×W`. InstanceNorm conserve son
contrat natif d’une image `C×H×W` ; lorsque `affine=true` et les paramètres sont
présents, le bloc comporte gamma et beta, même si `use_bias=false`.

### Attention et récurrences

L’attention utilise `softmax(QKᵀ/sqrt(head_dim))*V`. Le VJP de softmax est
`p*(g-sum(g*p))` ; celui de LogSoftmax est `g-exp(logp)*sum(g)` sur l’axe choisi.
Le masque causal emploie moins l’infini : un seuil fini tel que `-1e9` laisserait
passer un token futur si tous les logits autorisés étaient plus petits.

Le backward reconstruit les mêmes projections avec les mêmes biais que le
forward. Pour SelfAttention et MultiHeadAttention ordinaire, le bloc principal
contient `4*E*E` poids. Une queue d’au moins `4*E` valeurs contient les biais QKV
puis le biais de sortie ; une queue d’au moins `E` seule contient le biais de
sortie. Cette détection suit la taille du bloc. CrossAttention ajoute son biais
de sortie après ses trois projections. `grad_bias` expose le miroir du biais de
sortie ; `grad_weights` conserve tous les gradients aux offsets du bloc.
Le même principe s’applique aux projections, convolutions et normalisations :
le biais suit son bloc principal, même si d’autres valeurs inutilisées terminent
le tampon. Ces valeurs supplémentaires ne reçoivent aucun nouveau gradient.

Chaque pas LSTM/GRU lit le vecteur caché précédent complet. GRU calcule d’abord
tous les resets `r` et gates `z`, puis :

```text
n = tanh(W_in*x + b_in + W_hn*(r*hprev) + b_hn)
h = (1-z)*n + z*hprev
```

Le reset est appliqué avant la matrice récurrente. Le cache du backward respecte
la même convention et ne mélange pas états anciens et nouveaux.

GatedDeltaNet calcule la décroissance `exp(-exp(a)*softplus(s))` au moyen de
`hazard=exp(a+log(softplus(s)))`. Cela préserve, par exemple, le cas `a=100,s=-100`
et évite `0*inf` dans les dérivées lorsque la décroissance a saturé à zéro.

### Géométrie et valeurs extrêmes

MaxPool2d utilise les axes h/w indépendamment dans les deux sens. Conv1d,
DepthwiseConv2d et les pools 1D résolvent les paramètres scalaires
`kernel_size`, `stride`, `padding` de manière cohérente avec leurs champs par axe.
Les moyennes de pooling divisent par le nombre de cellules valides, hors padding.

Divide protège le dénominateur avec un seuil signé de `1e-8`. À l’intérieur du
plateau, la dérivée par rapport au dénominateur vaut zéro. Hors plateau, le calcul
`-(g*(a/d))/d` évite le débordement intermédiaire de `d*d`. En zéro, le changement
de signe du clamp peut rendre la fonction discontinue ; le gradient choisi ne
constitue pas une dérivée mathématique en ce point.

GELU utilise l’approximation tanh native. Sa dérivée et celle de sa variante
fusionnée traitent la saturation avant de multiplier des termes tels que
`(1-tanh(u)^2)*u'`, qui peuvent autrement produire `0*inf`.
La fusion CPU conserve aussi le signe du zéro lors de cette multiplication.

Reparameterize utilise le générateur Mímir lorsque la graine est explicite,
sur CPU comme dans les chemins GPU partagés. Son backward réutilise la sortie
échantillonnée du forward pour calculer le gradient de logvar.

## Inventaire des 97 types

Les noms correspondent exactement à `LayerType` ; les alias ne créent pas de
formule supplémentaire. Une ligne « Relecture » indique une vérification des
équations ou indices dans la source, sans annoncer un balayage numérique
exhaustif de cette couche.

Repères des tests :

- **Audit** : [test_cpu_formula_audit.cpp](../../Tests/test_cpu_formula_audit.cpp),
  différences finies des entrées et de chaque paramètre, oracles récurrents et
  cas numériques ciblés.
- **Numérique** : [test_autograd_numerical.cpp](../../Tests/test_autograd_numerical.cpp).
- **Dense**, **Conv**, **ND**, **Normes** :
  [math_linear](../../Tests/test_runtime_math_linear.cpp),
  [math_conv2d](../../Tests/test_runtime_math_conv2d.cpp),
  [conv_nd](../../Tests/test_runtime_conv_nd.cpp),
  [math_norms](../../Tests/test_runtime_math_norms.cpp).
- **Attention**, **Causal**, **Hybride** :
  [attention_layers](../../Tests/test_attention_layers.cpp),
  [attention_backward](../../Tests/test_attention_backward.cpp),
  [causal_sequence](../../Tests/test_runtime_causal_sequence.cpp),
  [hybrid_attention](../../Tests/test_hybrid_attention.cpp).
- **Primer** : [test_runtime_primer.cpp](../../Tests/test_runtime_primer.cpp).
- **Contexte** : [test_gpu_backward_parity.cpp](../../Tests/test_gpu_backward_parity.cpp)
  et les tests de contexte runtime, avec le masque ou l’échantillon conservé.
- **NMS** : [test_runtime_nms.cpp](../../Tests/test_runtime_nms.cpp).

| Type | Famille | Contrat natif | Test ou revue |
| --- | --- | --- | --- |
|`Conv2d`|Convolution|Noyau carré, stride/padding isotropes ; dilation native.|Audit, Conv|
|`ConvTranspose2d`|Convolution|Projection transposée par dispersion, noyau carré.|Audit, Conv|
|`Conv1d`|Convolution|Convolution dense 1D / canal par canal 2D ; getters de géométrie communs au forward/backward.|Audit|
|`DepthwiseConv2d`|Convolution|Convolution dense 1D / canal par canal 2D ; getters de géométrie communs au forward/backward.|Audit|
|`Linear`|Dense|`y=xWᵀ+b`, accumulation `dW=dYᵀx`.|Numérique, Dense|
|`Bilinear`|Dense|`y[o]=Σ W[o,i,j]x[i]z[j]+b[o]`.|Relecture|
|`Embedding`|Embedding|Lecture de lignes ; padding ignoré ; accumulation des IDs répétés.|Relecture|
|`EmbeddingBag`|Embedding|Somme des lignes de chaque sac ; offsets discrets [début, fin), dernière borne fournie.|Relecture|
|`BatchNorm2d`|Normalisation|Statistiques du batch en entraînement, statistiques fixes en inférence si disponibles.|Audit, Normes|
|`BatchNorm1d`|Normalisation|Statistiques du batch en entraînement, statistiques fixes en inférence si disponibles.|Audit, Normes|
|`LayerNorm`|Normalisation|Population de largeur `in_features`, sinon tenseur entier ; beta optionnel.|Audit, Normes|
|`GroupNorm`|Normalisation|Population par groupe de canaux et par échantillon ; `N×C×H×W`.|Audit, Normes|
|`InstanceNorm2d`|Normalisation|Un `C×H×W`, population par canal ; affine gamma+beta même si `use_bias=false`.|Audit|
|`RMSNorm`|Normalisation|Racine de la moyenne des carrés, gamma seulement ; largeur résolue comme au forward.|Audit, Normes|
|`ReLU`|Activation|`max(0,x)` ; gradient nul en zéro.|Relecture|
|`LeakyReLU`|Activation|Pente native `alpha` sur la branche négative.|Numérique|
|`GELU`|Activation|Approximation tanh avec dérivée cohérente, y compris saturation.|Audit, Numérique|
|`GEGLU`|Activation|Scission valeur/gate ; valeur multipliée par GELU(gate).|Audit|
|`SiLU`|Activation|`x*sigmoid(x)`.|Numérique|
|`Tanh`|Activation|`tanh(x)` ; dérivée `1-tanh(x)²`.|Numérique|
|`Sigmoid`|Activation|`1/(1+exp(-x))`.|Numérique|
|`Softmax`|Activation|Normalisation exponentielle sur `axis` ; VJP `p*(g-Σgp)`.|Audit|
|`LogSoftmax`|Activation|Logarithme de softmax ; VJP `g-exp(logp)*Σg`.|Audit|
|`Softplus`|Activation|`log(1+exp(x))`, évaluation stable des queues.|Numérique|
|`Mish`|Activation|`x*tanh(softplus(x))`, règle de chaîne.|Numérique|
|`HardSigmoid`|Activation|Branches linéaires natives et sous-gradients aux bornes.|Numérique|
|`HardSwish`|Activation|Branches linéaires natives et sous-gradients aux bornes.|Numérique|
|`MaxPool2d`|Pooling|Axes h/w indépendants ; premier maximum retenu en cas d’égalité.|Audit|
|`AvgPool2d`|Pooling|Moyenne des cellules valides, hors padding ; axes indépendants.|Audit|
|`AdaptiveAvgPool2d`|Pooling|Alias du global average natif : une sortie par canal, sortie spatiale 1×1.|Relecture, limite|
|`GlobalAvgPool2d`|Pooling|Moyenne sur H×W par canal ; VJP uniforme.|Relecture|
|`MaxPool1d`|Pooling|Fenêtres 1D ; métadonnées scalaires prises en compte ; défaut noyau 2.|Audit|
|`AvgPool1d`|Pooling|Fenêtres 1D ; métadonnées scalaires prises en compte ; défaut noyau 2.|Audit|
|`TokenMeanPool`|Pooling|Moyenne des T tokens pour chaque dimension d’embedding.|Relecture|
|`Dropout`|Stochastique|Masque conservé au forward ; échelle `1/(1-p)` ; masque élémentaire / par canal.|Contexte|
|`Dropout2d`|Stochastique|Masque conservé au forward ; échelle `1/(1-p)` ; masque élémentaire / par canal.|Contexte|
|`AlphaDropout`|Stochastique|Masque conservé et correction affine SELU native.|Contexte|
|`Flatten`|Formes|Conservation des valeurs dans leur ordre à plat ; forme portée par les métadonnées.|Relecture|
|`Reshape`|Formes|Conservation des valeurs dans leur ordre à plat ; forme portée par les métadonnées.|Relecture|
|`Transpose`|Formes|Permutation des indices ; backward par permutation inverse.|Relecture|
|`Permute`|Formes|Permutation des indices ; backward par permutation inverse.|Relecture|
|`Squeeze`|Formes|Conservation des valeurs dans leur ordre à plat ; forme portée par les métadonnées.|Relecture|
|`Unsqueeze`|Formes|Conservation des valeurs dans leur ordre à plat ; forme portée par les métadonnées.|Relecture|
|`View`|Formes|Conservation des valeurs dans leur ordre à plat ; forme portée par les métadonnées.|Relecture|
|`Add`|Arithmétique|Addition avec diffusion native : scalaires et répétition si taille divisible.|Numérique|
|`Subtract`|Arithmétique|Tailles égales ; différence / produit et règle de chaîne.|Numérique|
|`Multiply`|Arithmétique|Tailles égales ; différence / produit et règle de chaîne.|Numérique|
|`Divide`|Arithmétique|Dénominateur signé protégé à 1e-8 ; dérivée nulle dans le plateau.|Audit, Numérique|
|`Reparameterize`|Stochastique|Échantillon fixe `mu+exp(clamp(logvar)/2)*epsilon` ; clip [-20,20].|Contexte|
|`Concat`|Assemblage|Append des buffers plats ; axis informatif dans ce chemin.|Relecture, limite|
|`Split`|Assemblage|Découpage contigu du buffer plat ; adjoint par assemblage.|Relecture, limite|
|`Chunk`|Assemblage|Découpage contigu du buffer plat ; adjoint par assemblage.|Relecture, limite|
|`Stack`|Assemblage|Append de buffers de tailles égales ; pas d’intercalage selon un axe arbitraire.|Relecture, limite|
|`MatMul`|Matrices|`dA=dY*Bᵀ`, `dB=Aᵀ*dY`, indépendamment dans chaque batch.|Dense|
|`BatchMatMul`|Matrices|`dA=dY*Bᵀ`, `dB=Aᵀ*dY`, indépendamment dans chaque batch.|Dense|
|`NMS`|Sélection|Sélection discrète des indices ; tous les gradients sont arrêtés.|NMS|
|`SelfAttention`|Attention|Softmax(QKᵀ/√d)V puis projection ; biais QKV/sortie inclus dans le VJP.|Audit, Attention|
|`MultiHeadAttention`|Attention|Têtes multiples ; chemin GQA/RoPE distinct lorsque configuré.|Attention, Causal|
|`CrossAttention`|Attention|Queries et KV distincts ; projection et biais de sortie différenciés.|Audit, Attention|
|`UpsampleNearest`|Interpolation|Copie du voisin choisi ; backward par dispersion.|Relecture|
|`UpsampleBilinear`|Interpolation|Coordonnée native `index_sortie*taille_entrée/taille_sortie` ; mêmes coefficients au backward.|Relecture|
|`UpsampleBicubic`|Interpolation|Demi-pixel, noyau cubique a=-0.75 ; poids normalisés aux bords.|Relecture|
|`PixelShuffle`|Formes|Permutation canaux→positions spatiales ; permutation inverse au backward.|Relecture|
|`LSTM`|Récurrence|Gates i/f/g/o ; tous les gates lisent le même ancien vecteur caché.|Audit|
|`GRU`|Récurrence|Reset avant projection : `W_hn*(r⊙hprev)` ; mélange `(1-z)*n+z*hprev`.|Audit|
|`RNN`|Récurrence|État `tanh(W_ih*x+W_hh*hprev+b_ih+b_hh)`.|Audit|
|`ZeroPad2d`|Padding|Zéros hors image ; backward recadre.|Relecture|
|`ReflectionPad2d`|Padding|Réflexion native puis clamp ; backward rassemble les lectures répétées.|Relecture|
|`ReplicationPad2d`|Padding|Clamp aux bords ; backward rassemble les lectures répétées.|Relecture|
|`Identity`|Passage|Passage des valeurs et du gradient.|Relecture|
|`Constant`|Paramètre|Constante fixe ou paramètre explicite `trainable_parameter`.|Relecture|
|`Lambda`|Callback|Forward refusé par le runtime : callback exécuté hors kernel. Backward identité dans le dispatcher.|Relecture, limite|
|`PatchEmbed`|Projection|Préfixe texte conservé ; patch projeté avec échelle `1/sqrt(patch_dim)`, puis biais.|Relecture|
|`Conv3d`|Convolution|Géométrie par axe, dilations, groupes ; dX et dW adjoints.|ND|
|`Conv4d`|Convolution|Géométrie par axe, dilations, groupes ; dX et dW adjoints.|ND|
|`CausalDepthwiseConv1d`|Causal|Convolution token-major, lectures aux lags passés ; dilation native.|Causal|
|`SwiGLU`|Causal|`SiLU(gate)*value`, VJP sur les deux entrées.|Causal|
|`SquaredReLU`|Primer|`max(0,x)²`, gradient nul en zéro.|Primer|
|`Square`|Primer|`x²`, dérivée `2x`.|Primer|
|`SqrtAbs`|Primer|`sqrt(abs(x))` ; forward zéro accepté, gradient singulier en zéro refusé.|Primer|
|`Exp`|Primer|`exp(x)` ; résultats non finis refusés.|Primer|
|`LogAbs`|Primer|`log(abs(x))` ; zéro refusé, dérivée `1/x`.|Primer|
|`Abs`|Primer|`abs(x)` ; gradient choisi nul en zéro.|Primer|
|`ReciprocalNoNan`|Primer|`x==0 ? 0 : 1/x` ; gradient choisi nul en zéro.|Primer|
|`Sign`|Primer|Signe ; gradient défini nul.|Primer|
|`Sin`|Primer|Sinus ; dérivée cosinus.|Primer|
|`Cos`|Primer|Cosinus ; dérivée moins sinus.|Primer|
|`Maximum`|Primer|Extrema de deux entrées, diffusion scalaire ; gradient partagé à égalité.|Primer|
|`Minimum`|Primer|Extrema de deux entrées, diffusion scalaire ; gradient partagé à égalité.|Primer|
|`ReduceSum`|Primer|Réduction sur axis, dimension conservée à 1 ; VJP par diffusion.|Primer|
|`ReduceMean`|Primer|Réduction sur axis, dimension conservée à 1 ; VJP par diffusion.|Primer|
|`ReduceMin`|Primer|Extremum sur axis ; partage entre tous les extrema égaux.|Primer|
|`ReduceMax`|Primer|Extremum sur axis ; partage entre tous les extrema égaux.|Primer|
|`ReduceProd`|Primer|Produit ; VJP produit des autres facteurs, y compris facteurs nuls.|Primer|
|`LowerTriangular`|Primer|Masque `col<=row` sur les deux derniers axes ; même masque au backward.|Primer|
|`GatedDeltaNet`|Attention hybride|Règle delta causale, gates et normalisation ; décroissance calculée en domaine logarithmique.|Audit, Hybride|
|`GatedQueryAttention`|Attention hybride|Softmax causale groupée, gates, RMSNorm et RoPE partiel ; VJP complet.|Hybride|

## Limites à prendre en compte

- `AdaptiveAvgPool2d` est un alias de GlobalAvgPool2d dans ce dispatcher : sortie
  spatiale 1×1 uniquement. Il ne découpe pas des bins pour une taille arbitraire.
- `Concat`, `Split` et `Chunk` travaillent sur des segments contigus à plat.
  `Stack` exige des entrées de tailles égales et les ajoute successivement ;
  son axe ne produit pas d’intercalage multidimensionnel.
- Flatten, Reshape, View, Squeeze et Unsqueeze conservent le stockage à plat.
  Leurs métadonnées de forme doivent être cohérentes avec le graphe. Permute et
  Transpose déplacent effectivement les indices.
- Les variantes Conv2d, ConvTranspose2d et DepthwiseConv2d conservent leurs
  géométries natives historiques, notamment le noyau carré. Conv3d/Conv4d ont
  une géométrie par axe plus complète. Une correction de gradient n’ajoute pas
  implicitement toutes les variantes de convolution.
- Les calculs usuels restent FP32. Les queues corrigées ne garantissent pas
  l’absence de tout débordement, sous-flux ou perte de précision pour toutes
  les valeurs finies. L’ordre des réductions et les pilotes peuvent modifier
  l’arrondi ; les chemins qui refusent un domaine doivent conserver ce refus.
  Par exemple, RMSNorm appliqué à `[1e20,-1e20]` peut retourner `[0,0]` après
  débordement de la somme des carrés, au lieu de la référence double `[1,-1]`.
  Une accumulation à plage étendue commune aux backends reste à réaliser.
- Le backward direct à partir de la seule sortie Dropout ne distingue pas un
  zéro conservé d’un zéro supprimé. L’entraînement doit transmettre le contexte
  du forward. Reparameterize exige aussi l’échantillon réel pour différencier
  logvar ; sans cet échantillon, son ancien repli produit un gradient nul.
- La présence d’un kernel, sa compilation, son routage et son exécution sur un
  périphérique sont des preuves distinctes. Un repli CPU ne prouve pas une
  exécution native GPU, TPU ou FPGA.
- La variante MultiHeadAttention activant `num_kv_heads>0` et `rope_theta>0`
  possède un contrat GQA/RoPE distinct. Les chemins CUDA, OpenCL, Vulkan et TPU
  ordinaires la refusent pour permettre le repli CPU ; appliquer une MHA
  ordinaire à ces poids donnerait des résultats incorrects.

## Résultats de validation

Validation du 30 novembre 2026, compilation C++17 Release sans interface
graphique, CPU + OpenCL + Vulkan activés, CUDA/ROCm désactivés dans ce build.
**33 CTests ciblés réussis, dont 10 tests GPU**, après recompilation des sources.

| Runtime ou chemin | Preuve obtenue | Périmètre et limites |
|---|---|---|
| CPU | Audit natif : **87 contrôles**, aucune erreur ; suite mathématique, autograd, convolutions, attention, Primer et fusion réussie. | Oracles indépendants en double, différences finies sur chaque entrée et poids des cas ciblés, accumulation et paramètres inutilisés. Pas toutes les formes possibles. |
| OpenCL | GPU réel AMD Radeon Graphics, Rusticl/radeonsi Renoir ; **49 cas avec oracle indépendant et 209 cas de parité** dans NativeOps, puis matmul parallèle, fusion et attention hybride. | Les tests exigent les capacités natives ; aucun passage sur CPU n’est compté comme réussite native. |
| Vulkan | GPU réel AMD Radeon Graphics, RADV RENOIR ; mêmes **49 cas indépendants et 209 cas de parité**, plus matmul, fusion, attention hybride, Primer et séquences causales. | Le périphérique utilisé est le GPU intégré, pas llvmpipe. Les gardes de géométrie restent applicables. |
| Sources CUDA et GPU partagées | **720 contrôles d’expressions scalaires et 1 330 contrôles séquentiels** compilés sur l’hôte ; shaders OpenCL/GLSL/SPIR-V générés et validés, 85 kernels. | Ces contrôles ne valident pas NVCC, les lancements CUDA ni les synchronisations NVIDIA. Aucun matériel CUDA ni compilateur NVCC disponible pour cet audit. |
| HIP / ROCm | Compilation syntaxique `hipcc --offload-arch=gfx1030` réussie, avec avertissements préexistants ; revue des BLAS, kernels partagés et replis hôtes. | **Aucune exécution ROCm**. Les types déclarés HostFallback ne sont pas présentés comme des calculs GPU. |
| TPU / worker JAX | **148/148 cas, 74/74 types**, forward, gradients des entrées/poids/biais ; oracles et différences finies indépendants réussis ; protocole persistant testé. | JAX/XLA **sur CPU**, pas sur TPU physique. Le test de cycle de vie utilise un worker de transport simulé, sans valeur de preuve numérique matérielle. |
| FPGA | Relecture des capacités : `supportsForwardLayerType` et `supportsBackwardLayerType` retournent false. | Aucun kernel de layer DL à valider ; les services I/O et primitives bas niveau ne constituent pas un runtime de layers disponible. |
| DistributedRuntime | Relecture de `allReduceMean` : somme MPI puis division par le nombre de rangs. | Pas de formule de layer propre ; aucune exécution MPI multirang dans cet audit. |

Les tests supplémentaires et leurs oracles sont conservés dans le dépôt :

- [Audit CPU](../../Tests/test_cpu_formula_audit.cpp) et
  [commit des gradients](../../Tests/test_gradient_commit.cpp).
- [Oracles scalaires GPU](../../scripts/python/tests/test_vendor_formula_audit.py),
  [oracles séquentiels](../../scripts/python/tests/test_gpu_sequence_formulas.py) et
  [équations indépendantes partagées](../../Tests/sequence_formula_reference.hpp).
- [NativeOps OpenCL/Vulkan](../../Tests/test_portable_native_ops.cpp) : le mode
  `--formula-checks` exécute seulement les oracles indépendants ; le mode normal
  ajoute la parité, les erreurs de forme et l’accumulation.
- [Référence TPU](../../Tests/test_tpu_reference.py),
  [audit indépendant TPU](../../Tests/test_tpu_formula_audit.py) et
  [capacités et transport](../../Tests/test_tpu_lifecycle.cpp).

Pour reproduire les oracles hôtes sans accélérateur :

```bash
python3 scripts/python/tests/test_vendor_formula_audit.py
python3 scripts/python/tests/test_gpu_sequence_formulas.py
OMP_NUM_THREADS=1 MIMIR_RUNTIME_AUTOTUNE=0 \
  ctest --test-dir build --output-on-failure \
  -R '^(AutogradTest.FormulaAudit|RuntimeTest.GradientCommit)$'
```

Les deux tests Python GPU sont inscrits dans CTest dès qu’un interpréteur Python
est trouvé. Les tests de référence JAX sont optionnels via
`MIMIR_TPU_TEST_PYTHON`. Avec un Python disposant de JAX et NumPy, la comparaison
complète s’exécute ainsi après compilation de `RuntimeTest.TpuCpuFixture` :

```bash
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 \
  python3 Tests/test_tpu_reference.py build/Tests/RuntimeTest.TpuCpuFixture
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 \
  python3 Tests/test_tpu_formula_audit.py build/Tests/RuntimeTest.TpuCpuFixture
```

Pour un build compilé avec le backend concerné, les tests GPU s’appellent
`RuntimeTest.OPENCLNativeOps` et `RuntimeTest.VULKANNativeOps`. Sur la machine de
cet audit, OpenCL nécessite `RUSTICL_ENABLE=radeonsi`. Un backend absent produit
un test ignoré, ce qui doit rester distinct d’un résultat réussi.

## Étapes suivantes

Consultez [Layers et opérations](14-Layers-And-Ops.md),
[Autograd et gradients](13-Autograd-Gradients.md) et
[les runtimes GPU](21-GPU-Runtimes.md) pour le stockage, le contexte et le routage.

Les spécifications officielles [GRU](https://onnx.ai/onnx/operators/onnx__GRU.html),
[LSTM](https://onnx.ai/onnx/operators/onnx__LSTM.html),
[LogSoftmax](https://onnx.ai/onnx/operators/onnx__LogSoftmax.html) et
[BatchNormalization](https://onnx.ai/onnx/operators/onnx__BatchNormalization.html)
fournissent des repères mathématiques. Les dispositions de poids et les
conventions natives décrites ici restent celles de Mímir ; ces références ne
signifient pas que chaque opérateur dispose d’un export ONNX.
