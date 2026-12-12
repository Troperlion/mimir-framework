# Doctypes C/C++ : prototypes et contrats du moteur

Cette section explique les types du moteur, leurs signatures et leurs relations.
Le catalogue recense les classes et structures du moteur C/C++ et de son
outillage ; les fiches de lecture détaillent les contrats qui relient modèle, mémoire, runtimes,
scripting et sérialisation.

Les classes du moteur sont déclarées en C++. Les interfaces C, comme l’API Lua,
emploient des structures ou pointeurs opaques et des fonctions : elles ne
possèdent pas la syntaxe de classe, l’héritage et les méthodes virtuelles C++.
La fiche scripting précise comment les callbacks relient ces deux interfaces.

## Catalogue des classes du moteur

Consultez le [catalogue des classes et structures](catalogue/index.md)
pour retrouver chaque définition, son rôle, ses prototypes et son fichier source.
L’[index alphabétique des types](catalogue/classes.md) permet de chercher une
classe sans connaître le nom de son header.
L’[index des fichiers source](catalogue/fichiers.md) rassemble les types déclarés
dans un même header ou une même unité de compilation.
Il inclut les types internes et imbriqués ainsi que les types des tests et de
l’outillage, avec leur visibilité dans la déclaration. Les dépendances externes
et les fichiers produits par une compilation sont exclus ; le périmètre exact
figure dans le catalogue.

Les déclarations sont extraites du code pour garder les signatures synchronisées.
Le catalogue présente aussi les variantes de sources des backends optionnels :
la présence d’une classe dans le code ne signifie pas que son backend est activé
dans le binaire courant.

## Fiches de lecture

| Question | Fiche |
| --- | --- |
| Qui possède les couches, poids et gradients ? | [Model, Layer, tensor et registre](01-Model-Layer-Tensor.md) |
| Qui exécute une couche et choisit son backend ? | [Runtimes, routage et planification](02-Runtimes-Planning.md) |
| Comment un appel de script atteint-il le moteur et les fichiers ? | [Scripting et sérialisation](03-Scripting-Serialization.md) |

Les prototypes des fiches sont des extraits ciblés. Les membres omis restent
accessibles dans le catalogue et les headers liés ; ces extraits ne remplacent
pas une définition de classe complète à recopier dans le projet.

## Lire un prototype C++

Extrait de la déclaration réelle de [Model](../../src/Model.hpp) :

```cpp
class Model {
public:
    virtual ~Model();
    void initializeWeights(const std::string& method = "xavier", unsigned int seed = 0);
    const std::vector<float>& forwardPassView(const std::vector<float>& input, bool training = true);
    Layer* getLayerByName(const std::string& name);
};
```

| Notation | Lecture et implication |
| --- | --- |
| `class` / `struct` | Deux formes de types C++ pouvant contenir données et méthodes. La visibilité par défaut est privée pour `class`, publique pour `struct`. |
| `public`, `protected`, `private` | Accès depuis l’appelant, depuis les classes dérivées, ou depuis le type lui-même et ses amis. |
| `Model()` / `~Model()` | Constructeur et destructeur. Le destructeur libère les ressources détenues par l’objet. |
| `virtual` | Autorise la sélection d’une implémentation selon le type dynamique. Un destructeur virtuel permet la destruction via un pointeur de base. |
| `override` / `final` | Vérifie qu’une méthode redéfinit celle de la base ; interdit une redéfinition ou une dérivation supplémentaire. |
| `= 0` | Méthode virtuelle pure, à fournir par une implémentation concrète. |
| `explicit` | Empêche une conversion implicite via ce constructeur. |
| `static` | Membre rattaché au type, sans objet `this`. Un callback Lua statique peut ainsi être enregistré comme fonction native. |
| `void`, `bool`, `size_t` | Aucun résultat ; indicateur dont le contrat dépend de la fonction ; taille ou indice non signé. |
| `const T&` en argument | Référence vers une valeur conservée par l’appelant, lue sans modification par cette référence. Aucun transfert de propriété implicite. |
| `T&` en argument | Référence modifiable : l’appel peut écrire dans l’objet de l’appelant. |
| `const T&` en retour | Vue empruntée. Sa durée de vie dépend de l’objet et de ses mutations ; vérifier le contrat de la méthode. |
| `T*` / `const T*` | Adresse éventuellement nulle selon le contrat. Le type seul ne dit pas qui possède la mémoire. |
| `const` après une méthode | Interdit de modifier les membres ordinaires de l’objet via `this` ; n’établit pas à lui seul la sûreté entre threads. |
| `= valeur` dans les paramètres | Argument par défaut utilisé lorsque l’appelant l’omet. |
| `noexcept` | Engagement de ne pas laisser sortir d’exception de la fonction. |
| `= delete` | Opération interdite, notamment la copie d’un objet qui possède une allocation unique. |

Dans l’extrait, `forwardPassView` rend une référence empruntée et prend son
entrée par référence constante. `getLayerByName` peut rendre `nullptr` lorsque
le nom est absent. Le `virtual` du destructeur permet à un `shared_ptr<Model>`
de détruire correctement un modèle dérivé.

## Types de composition et propriété

| Type rencontré | Usage dans Mímir |
| --- | --- |
| `std::vector<T>` | Collection possédant ses éléments ; une réallocation peut invalider pointeurs et références vers ces éléments. |
| `std::shared_ptr<Model>` | Propriété partagée du modèle entre le contexte et ses utilisateurs. |
| `std::unique_ptr<T>` | Propriété exclusive, utilisée par exemple pour les ressources des bridges. |
| `std::weak_ptr<T>` | Référence qui ne prolonge pas la vie de l’objet ; `lock()` peut échouer après destruction. |
| `std::optional<T>` | Résultat ou état pouvant être absent ; par exemple un contrat spécialisé `trainStep` peut rendre `std::nullopt`. |
| `std::function<Signature>` | Fonction ou fabrique stockée ; le registre utilise `CreateFn` pour construire un modèle. |
| `nlohmann::json`, alias `json` | Configuration et métadonnées ; les contrôles du constructeur déterminent les champs acceptés. |
| `Mimir::DType` | Type numérique déclaré ; les chemins réellement disponibles dépendent aussi de l’opération et du runtime. |

## Carte des relations

```mermaid
classDiagram
    BasicMLPModel --|> Model
    ScriptedGraphModel --|> Model
    Model "1" *-- "*" Layer : topologie
    Model "1" *-- "*" tensor : blocs de poids
    Layer --> tensor : pointeur emprunte
    ScriptingContext --> Model : shared_ptr
    Registry ..> Model : fabrique
    Model ..> RuntimeRouter : dispatch
    RuntimeRouter --> AbstractRuntime : pointeurs empruntes
    CpuRuntime --|> AbstractRuntime
```

La lecture complète d’un appel suit ces étapes : bridge et contexte, création
par registre ou graphe scripté, allocation, forward, backward, optimiseur et
sauvegarde. Les fiches précisent à chaque frontière quels objets sont lus,
modifiés ou conservés.

## Maintenir le catalogue

Depuis la racine du dépôt :

```bash
python3 scripts/python/tools/generate_doctypes.py
python3 scripts/python/tools/generate_doctypes.py --check
python3 scripts/python/tools/verify_docs.py
```

Le mode `--check` vérifie la correspondance entre les définitions du corpus et
les fichiers générés. Après ajout ou modification d’une classe, régénérez le
catalogue et actualisez la fiche explicative si son contrat change.

## Références associées

- [Contrat de définition des architectures](../07-Devs/08-Architecture-Contract.md)
- [Classe Model et implémentation](../04-Architecture-Internals/10-Model-Class.md)
- [Correspondance des appels Lua vers C++](../03-API-Reference/20-Lua-API-Cpp-Mapping.md)
- [Tutoriel de composition JavaScript](../08-Tuto/18-Tuto-Architecture-JavaScript.md)
- [Index général](../00-INDEX.md)
