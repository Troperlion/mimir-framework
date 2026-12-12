# Préparer une publication GitHub

Cette procédure transforme un workspace de recherche en changement publiable
sans inclure datasets, checkpoints, secrets, chemins machine ou résultats
générés. Elle s'applique depuis la racine du dépôt.

## Avant de publier

```bash
git status --short
git diff --check
rg -n '/home/|/run/media/|BEGIN .*PRIVATE KEY|token[=:]' \
  README.md docs configs scripts src Tests fpga
```

Examinez chaque résultat : un chemin générique comme `/home/user/project` dans
un tutoriel est acceptable; un nom d'utilisateur, UUID de disque ou dataset
privé ne l'est pas.

## Ce qui appartient au dépôt

- sources C++, Lua, HDL et shaders ;
- tests déterministes et petites fixtures indispensables ;
- configurations portables avec chemins relatifs ;
- documentation source-faithful ;
- images d'interface intentionnelles et légères ;
- contraintes FPGA et scripts de construction.

## Ce qui reste local

- `build/`, `bin/`, logs et caches ;
- `dataset*/`, `checkpoint*/` et poids ;
- CSV de métriques, rapports HTML/TXT/Markdown générés et snapshots ;
- sorties de synthèse FPGA (`.bit`, `.svf`, `.config`, netlists JSON) ;
- paramètres d'interface utilisateur persistants ;
- archives de travail et rapports matériels.

## Validation minimale

```bash
jq empty configs/*.json
./scripts/bash/tools/verify_api_sync.sh
./scripts/python/tools/verify_docs.py
python3 scripts/python/tests/test_verify_docs.py
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

Si un backend optionnel n'est pas disponible, indiquez clairement la matrice
testée dans la pull request. Ne transformez pas un test CPU en revendication de
support matériel.

Le vérificateur de documentation couvre les Markdown actifs de tout le dépôt,
dont les README d'exemples, d'outils et d'IDE. Les liens de fichiers sont
relatifs au document qui les porte ; les chemins des configurations et commandes
sont relatifs à la racine du projet. Les URL des services externes, les routes
HTTP et les chemins absolus intentionnels des fixtures ne sont pas des liens
vers des fichiers du dépôt. Les archives conservent leur contenu historique.

## Publier `develop` sur deux remotes

Après validation du commit et vérification des URL de `origin` et `troperlion` :

```bash
git push origin develop
git push troperlion develop
git rev-parse develop
git ls-remote origin refs/heads/develop
git ls-remote troperlion refs/heads/develop
```

Les deux références distantes doivent correspondre au commit local publié.
Un refus de fast-forward doit être résolu en intégrant les changements distants,
sans écraser l'historique de l'autre dépôt.

## Pull request reproductible

```bash
git switch -c documentation-source-aligned-publication
git add -A
git commit -m "docs: align project documentation and publication workflow"
git push -u origin documentation-source-aligned-publication
gh pr create --fill
```

Le résumé de PR doit séparer documentation, fonctionnalités, nettoyage et
preuves de validation. Ajoutez les limitations restantes dans le corps de la
PR plutôt que de les cacher.
