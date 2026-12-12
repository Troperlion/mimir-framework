#!/usr/bin/env python3
"""Check relative links without relying on files outside temporary fixtures."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "tools/verify_docs.py"
SPEC = importlib.util.spec_from_file_location("verify_docs", SOURCE)
VERIFY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFY)


class DocumentationLinks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="mimir-doc-links-", dir="/tmp")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.page = self.root / "docs/guide.md"
        self.page.parent.mkdir()
        (self.root / "source file.cpp").write_text("source")

    def check(self, text):
        self.page.write_text(text)
        return VERIFY.check_page(self.page, self.root)

    def test_relative_reference_html_and_encoded_paths(self):
        count, errors = self.check(
            '[source](../source%20file.cpp#symbol)\n'
            '[reference]: <../source file.cpp> "title"\n'
            '<a href="../source%20file.cpp?raw=1">source</a>\n')
        self.assertEqual((count, errors), (3, []))

    def test_absolute_existing_files_and_file_uris_are_rejected(self):
        target = self.root / "source file.cpp"
        for link in (str(target), target.as_uri(), "/docs/guide.md", "C:/project/file.md"):
            with self.subTest(link=link):
                _, errors = self.check('[source](<' + link + '>)')
                self.assertEqual(len(errors), 1)
                self.assertIn("lien local absolu", errors[0])

    def test_external_links_anchors_and_fenced_examples(self):
        count, errors = self.check(
            '[reference](https://example.com/doc) [section](#section)\n'
            '```md\n[example](/not-an-actual-link)\n```\n'
            '<img src="data:image/png;base64,AAAA">\n')
        self.assertEqual((count, errors), (0, []))

    def test_missing_target_reports_source_line(self):
        _, errors = self.check('text\n[missing](missing.md)\n')
        self.assertEqual(errors, ["docs/guide.md:2: missing.md"])

    def test_all_project_markdown_without_data_or_generated_trees(self):
        names = ["README.md", "examples/game/README.md", "dataset/private.md",
                 "checkpoint/private.md", "build/output.md", "docs/docs_archive/old.md"]
        for name in names:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("content")
        with patch.object(VERIFY.subprocess, "check_output", return_value=("\0".join(names) + "\0").encode()):
            self.assertEqual(VERIFY.markdown_pages(self.root),
                             [self.root / "README.md", self.root / "examples/game/README.md"])


if __name__ == "__main__":
    unittest.main()
