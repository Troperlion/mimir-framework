#!/usr/bin/env python3
"""Validate the script layout and executable paths in project entry points."""
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[3]
LANGUAGES = {".lua": "lua", ".py": "python", ".sh": "bash", ".cpp": "cpp",
             ".js": "js", ".mjs": "js", ".cjs": "js", ".csx": "csharp", ".rs": "rust"}
SCRIPT_PATH = re.compile(
    r"scripts/(?:lua|python|bash|cpp|js|csharp|rust)/[A-Za-z0-9_./-]+"
    r"\.(?:lua|py|sh|cpp|mjs|js|csx|rs)(?![A-Za-z0-9_])")


class ScriptLayout(unittest.TestCase):
    def test_scripts_are_grouped_by_language(self):
        checked = 0
        for path in (ROOT / "scripts").rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix not in LANGUAGES:
                continue
            relative = path.relative_to(ROOT / "scripts")
            self.assertEqual(relative.parts[0], LANGUAGES[path.suffix], str(relative))
            checked += 1
        self.assertGreater(checked, 0)

    def test_configured_scripts_exist(self):
        checked = []

        def visit(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    if key in {"script", "scripts"}:
                        for item in child if isinstance(child, list) else [child]:
                            if isinstance(item, str) and item.startswith("scripts/"):
                                self.assertTrue((ROOT / item).is_file(), item)
                                checked.append(item)
                    visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)

        for path in (ROOT / "configs").glob("*.json"):
            visit(json.loads(path.read_text()))
        self.assertGreater(len(checked), 0)

    def test_build_and_launcher_script_paths_exist(self):
        checked = []
        for name in ("CMakeLists.txt", "Tests/CMakeLists.txt", "config.sh", "run_mimir.sh",
                     ".github/workflows/unit-tests.yml", "src/main.cpp"):
            for match in SCRIPT_PATH.finditer((ROOT / name).read_text()):
                path = match.group()
                self.assertTrue((ROOT / path).is_file(), name + ": " + path)
                checked.append(path)
        self.assertGreater(len(checked), 0)


if __name__ == "__main__":
    unittest.main()
