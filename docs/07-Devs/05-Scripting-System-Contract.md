# Contrat de scripting entre langages

Implémenter ou modifier des briques techniques sans casser le contrat global.

**Public concerné :** Développeur framework (C/C++/runtime/scripting).

> **Prérequis**
>
> Comprendre le registre d'architectures et les conventions I/O.


Ce chapitre formalise le contrat API systeme que tous les bridges de scripting doivent respecter.

Les bridges pilotent les architectures natives et peuvent transmettre un
descripteur validé à `Model.create_from_graph`. JavaScript propose aussi une
composition objet avec `Mimir.nn` ; le calcul et les gradients restent dans les
runtimes C++. MPK transporte l’architecture sans les poids, conformément au
[contrat des architectures](08-Architecture-Contract.md).

## État des bindings

- Lua définit le registre de référence et les conventions des callbacks natifs.
- [JavaScript](../03-API-Reference/21-JavaScript-API.md), [Rust](../03-API-Reference/23-Rust-API.md) et [C#](../03-API-Reference/24-CSharp-API.md) exposent ce registre par le transport natif synchrone commun.
- La parité porte sur les callbacks enregistrés, pas sur les bibliothèques standard ou modules applicatifs de chaque langage.
- Les références des bridges précisent leurs dépendances, plateformes, conventions de résultats et limites de transport. Les tests de parité couvrent les parcours exécutés.

## 1. Pourquoi un contrat commun

Sans contrat central, chaque langage derive avec ses propres noms globaux et comportements.

Resultat :

- scripts non portables,
- bugs subtils en migration Lua -> Python/Ruby/JS,
- maintenance plus couteuse.

Le contrat commun est defini dans `src/scriptings/ScriptingContext.hpp`.

## 2. Noms systeme canoniques

Exemples normalises :

- namespace: `Mimir`
- conf: `CONF`, `CONF_PATH`, `CONF_DIR`
- args script: `arg`
- aliases: `model`, `architectures`, `tokenizer`, `dataset`, `Memory`, `MemoryGuard`, `Allocator`, `htop`, `viz`

Ces noms ne doivent pas varier entre bridges.

## 3. Interface runtime bridge

La base polymorphe est `src/scriptings/ScriptingRuntime.hpp`.

Contrat minimal :

- `setArgs(...)`
- `loadScript(...)`
- `executeScript(...)`
- `registerAPI()`

Tout nouveau bridge (Python/Ruby/JS/...) doit implementer ce contrat.

## 4. Contexte partage

Le contexte d'execution doit reutiliser `ScriptingContext` pour :

- stocker l'etat runtime (modele courant, tokenizer, encoder),
- garantir les memes conventions de reset/nettoyage,
- fournir un logging coherent.

## 5. Integration mode conf

Quel que soit le langage, l'execution config-driven doit injecter :

- `CONF` (objet config complet),
- `CONF_PATH`,
- `CONF_DIR`,
- `arg`.

Cela assure la compatibilite des workflows.

## 6. Checklist pour un nouveau bridge

1. Heriter de `ScriptingRuntime`.
2. Creer un contexte derive de `ScriptingContext`.
3. Exposer les memes noms systeme (`kGlobal*`, `kAlias*`).
4. Garantir le meme contrat d'erreur.
5. Ajouter un smoke test equivalent au bridge Lua.
6. Tant que le bridge n'a pas la parite fonctionnelle, le documenter comme experimental / incomplet.

## 7. Demo metier - script portable entre bridges

Script type attendu (conceptuellement identique entre Lua/Python/etc.) :

```lua
local conf = CONF or {}
local arch = conf.arch or "vae_conv"
local cfg, err = Mimir.Architectures.default_config(arch)
if not cfg then error(err) end

print("CONF_PATH=" .. tostring(CONF_PATH))
print("CONF_DIR=" .. tostring(CONF_DIR))
```

Ce qui compte metier :

1. Le script lit la conf via les memes noms globaux.
2. Le meme script logique peut etre porte dans un autre bridge.
3. Les erreurs ont une forme exploitable en CI.

## 8. Demo metier - test de non-regression du contrat

Pour chaque bridge, verifier ces points :

1. `Mimir` est visible.
2. `arg` est injecte.
3. `CONF`, `CONF_PATH`, `CONF_DIR` sont injectes en mode `--conf`.
4. aliases (`model`, `tokenizer`, `dataset`, `MemoryGuard`) sont presents.

Exemple de commande (bridge Lua actuel) :

```bash
./bin/mimir --conf config.json
```

Si un bridge ne passe pas cette matrice, il n'est pas pret pour un workflow metier stable.

La matrice de contrat JS est couverte par `BridgeTest.API`, avec configuration également injectable par `--conf`. Rust est couvert par `BridgeTest.RustParity` et `BridgeTest.RustConf`. C# est couvert par `BridgeTest.CSharpParity` et `BridgeTest.CSharpConf`. Les limites des transports sont documentées dans leurs références API.

## 9. Regle d'evolution API

Pour toute evolution du contrat :

1. Ajouter avant de supprimer (deprecation progressive).
2. Documenter la transition dans la doc dev.
3. Fournir un test de compat backward.
4. Eviter tout renommage silencieux des globals/aliases.

## 10. Regle filesystem cross-plateforme

Les scripts metier doivent utiliser `scripts/lua/modules/fs.lua` pour les acces filesystem:

- `FS.mkdir_p`, `FS.join`, `FS.dirname`, `FS.list_dir`, `FS.file_exists`, `FS.is_dir`.

Ne pas introduire de shell Linux-specifique pour le filesystem (`mkdir -p`, `ls`, `find`, `test -d`, `stat`) dans les scripts applicatifs.

Exception: les appels shell qui pilotent des processus externes (ex: ouvrir un navigateur, lancer un binaire tiers) peuvent rester en `os.execute`/`io.popen` si necessaire.

## Étapes suivantes

- [Page précédente : Runtime - Modifier Et Ajouter Un Backend](04-Runtime-Development.md)
- [Index de la documentation](../00-INDEX.md)
- [Page suivante : Visualizer: Tips Et Nouvelles Features](06-Visualizer-Tips-And-Features.md)
