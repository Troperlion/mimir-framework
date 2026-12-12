"""Exercise the publishing workflow's real link functions without Git/network I/O."""
import ast
from pathlib import Path
import tempfile
import textwrap
import unittest

ROOT = next(parent for parent in Path(__file__).resolve().parents
            if (parent / '.github/workflows/wiki.yml').is_file())


def workflow_functions(namespace):
    workflow = (ROOT / '.github/workflows/wiki.yml').read_text()
    start = workflow.index('          import os, re, shutil, subprocess, sys, pathlib\n')
    end = workflow.index('          # ── Clone wiki', start)
    script = ast.parse(textwrap.dedent(workflow[start:end]))
    # Top-level configuration contains a token-bearing wiki URL. Execute only
    # imports and function definitions; no environment reads or publish steps.
    script.body = [node for node in script.body
                   if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
    exec(compile(script, '.github/workflows/wiki.yml', 'exec'), namespace)
    return namespace['fix_links']


class WikiLinkTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='mimir wiki links ')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.docs = self.root / 'docs'
        self.docs.mkdir()
        self.wiki = self.root / 'wiki-output'
        self.wiki.mkdir()
        self.page = Path('01-Getting-Started/08-Baremetal.md')
        (self.docs / self.page.parent).mkdir()
        self.rewrite = workflow_functions({'DOCS_ROOT': self.docs, 'WIKI_DIR': self.wiki,
                                           'REPO': 'brit45/mimir-framework', 'BRANCH': 'develop'})

    def test_docs_markdown_links_become_flat_wiki_pages(self):
        content = '[home](../00-INDEX.md#sommaire) [GPU](../04-Architecture-Internals/21-GPU-Runtimes.md)'
        actual = self.rewrite(content, self.page)
        self.assertEqual(actual, '[home](Home#sommaire) [GPU](Architecture-Internals-21-GPU-Runtimes)')

    def test_firmware_and_source_markdown_remain_repository_links(self):
        for path in ('firmware/README.md', 'firmware/NETWORK.md', 'src/runtimes/baremetal/README.md',
                     'src/runtimes/baremetal/StaticDrivers.hpp', 'config.sh', 'examples/arcade/README.md'):
            with self.subTest(path=path):
                content = '[source](../../' + path + '#details)'
                expected = '[source](https://github.com/brit45/mimir-framework/blob/develop/' + path + '#details)'
                self.assertEqual(self.rewrite(content, self.page), expected)
        self.assertEqual(self.rewrite('[firmware](../firmware/README.md)', Path('00-INDEX.md')),
                         '[firmware](https://github.com/brit45/mimir-framework/blob/develop/firmware/README.md)')

    def test_docs_images_are_copied_and_linked_from_the_wiki_root(self):
        asset = self.docs / 'graphs/boot diagram.svg'
        asset.parent.mkdir()
        asset.write_text('<svg>actual asset</svg>')
        result = self.rewrite('![boot](../graphs/boot%20diagram.svg#figure)', self.page)
        self.assertEqual(result, '![boot](graphs/boot%20diagram.svg#figure)')
        self.assertEqual((self.wiki / 'graphs/boot diagram.svg').read_bytes(), asset.read_bytes())

    def test_repository_images_use_raw_content_urls(self):
        self.assertEqual(self.rewrite('![logo](../../logo.png)', self.page),
                         '![logo](https://raw.githubusercontent.com/brit45/mimir-framework/develop/logo.png)')

    def test_queries_anchors_and_encoded_paths_are_preserved(self):
        self.assertEqual(self.rewrite('[file](../../firmware/a%20file.json?raw=1#schema)', self.page),
                         '[file](https://github.com/brit45/mimir-framework/blob/develop/firmware/a%20file.json?raw=1#schema)')
        self.assertEqual(self.rewrite('[data](../records/config.json?raw=1)', self.page),
                         '[data](https://github.com/brit45/mimir-framework/blob/develop/docs/records/config.json?raw=1)')

    def test_repository_directories_use_tree_urls(self):
        (self.root / 'scripts').mkdir()
        self.assertEqual(self.rewrite('[examples](../../scripts/)', self.page),
                         '[examples](https://github.com/brit45/mimir-framework/tree/develop/scripts)')

    def test_external_absolute_and_above_repository_links_are_unchanged(self):
        content = ('[anchor](#table) [external](https://example.com/doc.md#part) '
                   '[email](mailto:dev@example.com) ![data](data:image/png;base64,abc) '
                   '[absolute](/not-a-repository-file) [escape](../../../outside/secret.md) '
                   '[protocol-relative](//example.com/docs.md)')
        self.assertEqual(self.rewrite(content, self.page), content)


if __name__ == '__main__':
    unittest.main()
