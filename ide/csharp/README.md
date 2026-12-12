# SDK et complétion C#

Ce projet fournit un client et une façade C# fonctionnels pour les appels natifs
Mímir. Les fichiers `MimirClient.cs` et `MimirApi.g.cs` sont générés depuis le
[client du bridge](../../src/scriptings/CSharp/csharpScripting/CSharpBootstrap.hpp)
et le registre Lua réellement chargé. Ils ne simulent pas le calcul du framework.

Depuis la racine du dépôt :

```sh
python3 scripts/python/tools/generate_ide_helpers.py --binary ./bin/mimir
dotnet build ide/csharp/Mimir.csproj
./bin/mimir --csharp ide/csharp/example.csx
```

La compilation utilise le framework du SDK .NET installé, sans paquet NuGet.
`-p:MimirTargetFramework=net8.0` permet de choisir explicitement un autre framework
si son pack de référence est installé. Le bridge d'exécution demande un SDK
.NET 8 ou plus récent et utilise actuellement le canal natif POSIX.

Ouvrir `Mimir.csproj` dans un IDE C# ou l'ajouter comme `ProjectReference` donne
la complétion de toutes les fonctions du registre. Les commentaires XML reprennent
les paramètres Lua. La même façade est créée au lancement des scripts C# :

```csharp
var api = new MimirApi(MimirClient.Current);
api.Model.create_adapter(new {
    type = "dora", rank = 8, alpha = 16,
    target_modules = new [] { "q_proj", "v_proj" },
});
api.Model.save_adapter("task.safetensors", new {save_optimizer = true});
```

Les appels dynamiques existants `Mimir.Model.*` et les alias de namespaces restent
disponibles. L'[exemple](example.csx) montre une création de modèle et un forward.

## Résultats Lua et valeurs

Un appel ordinaire transforme un résultat Lua `nil/false, erreur` en exception C#.
`api.Model.Results.nom(...)` conserve tous les résultats dans un `object[]`, y
compris les `null` intermédiaires ou finaux. Avec une fonction dynamique, utiliser
`Mimir.Model.nom.results(...)`. Une erreur Lua levée reste une exception dans les
deux modes.

Les arguments suivent les positions Lua. Ne pas fournir une option conserve sa
valeur par défaut ; `null` représente un `nil` explicite. Pour envoyer un `object[]`
comme un seul tableau Lua à une méthode `params`, le convertir en `(object)tableau`.
Les tableaux numériques `float[]` et `int[]` usuels n'ont pas cette ambiguïté.

- Les entiers Lua sont des `long`, y compris au-delà de la précision entière d'un
  `double`. Les flottants spéciaux et le signe de zéro sont conservés.
- Les tableaux denses deviennent des listes ; les objets à clés texte deviennent
  des `MimirObject`. Un tableau Lua vide est une liste vide, sans distinction
  artificielle entre `{}` et `[]`.
- `MimirTable` représente les tables mixtes ou clairsemées avec leurs types de clés.
- `MimirBinary.Bytes(byte[])` représente une chaîne d'octets Lua, notamment si elle
  n'est pas UTF-8. Un `byte[]` ordinaire reste un tableau numérique.
- Les fonctions natives retournées restent appelables et peuvent être repassées
  en argument dans leur session d'origine.

Le test indépendant du codec compile le client exact du bridge avec le SDK local :

```sh
python3 scripts/python/tests/test_csharp_client.py
```
