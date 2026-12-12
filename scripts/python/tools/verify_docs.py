#!/usr/bin/env python3
"""Vérifie les liens relatifs de tous les documents Markdown actifs du projet."""

from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[3]
LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
REFERENCE = re.compile(r'^ {0,3}\[[^\]\n]+\]:\s*(<[^>\n]+>|\S+)', re.MULTILINE)
HTML_LINK = re.compile(r'\b(?:href|src)\s*=\s*[\"\']([^\"\']+)[\"\']', re.IGNORECASE)


def clean_target(raw: str) -> str:
    target = raw.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1]
    # Un titre Markdown facultatif suit parfois l'URL entre guillemets.
    return target.split(' "', 1)[0].split(" '", 1)[0]


def prose_only(text: str) -> str:
    """Mask fenced examples while preserving offsets for link error lines."""
    output = []
    fence = None
    for line in text.splitlines(keepends=True):
        if fence is None:
            opening = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
            if opening:
                fence = opening.group(1)
            else:
                output.append(line)
                continue
        else:
            closing = r"^ {0,3}" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}\s*$"
            if re.match(closing, line):
                fence = None
        output.append(re.sub(r"[^\n]", " ", line))
    return "".join(output)


def markdown_pages(root: Path) -> list[Path]:
    # Enumerate repository files, never walk datasets, checkpoints or build trees.
    names = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=root,
    ).decode("utf-8").split("\0")
    excluded = {"dataset", "datasets", "checkpoint", "checkpoints", "exports",
                "node_modules", "__pycache__", "docs_archive", ".mimir"}
    return sorted({root / name for name in names if name and
                   Path(name).suffix.lower() in {".md", ".markdown"} and
                   not any(part in excluded or part.startswith("build") for part in Path(name).parts[:-1]) and
                   (root / name).is_file() and not (root / name).is_symlink()})


def check_page(page: Path, root: Path) -> tuple[int, list[str]]:
    text = page.read_text(encoding="utf-8")
    prose = prose_only(text)
    checked, failures, seen = 0, [], set()
    for pattern in (LINK, REFERENCE, HTML_LINK):
        for match in pattern.finditer(prose):
            target = clean_target(match.group(1))
            line = text.count("\n", 0, match.start()) + 1
            if (line, target) in seen:
                continue
            seen.add((line, target))
            if not target or target.startswith(("#", "http://", "https://", "mailto:", "data:", "const ")):
                continue
            prefix = f"{page.relative_to(root)}:{line}: {target}"
            if target.startswith(("/", "file:", "\\\\")) or re.match(r"^[A-Za-z]:[\\/]", target):
                failures.append(prefix + " (lien local absolu ; utiliser un chemin relatif)")
                continue
            path_text = unquote(target.split("#", 1)[0].split("?", 1)[0])
            if not path_text:
                continue
            checked += 1
            if not (page.parent / path_text).exists():
                failures.append(prefix)
    return checked, failures


def main() -> int:
    failures: list[str] = []
    checked = 0
    pages = markdown_pages(ROOT)
    for page in pages:
        count, errors = check_page(page, ROOT)
        checked += count
        failures.extend(errors)

    if failures:
        print("Liens locaux manquants ou absolus:", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        return 1

    # A new or changed native type must be reflected in the complete catalogue.
    catalogue = subprocess.run(
        [sys.executable, str(ROOT / "scripts/python/tools/generate_doctypes.py"), "--check"],
        cwd=ROOT,
        check=False,
    )
    if catalogue.returncode:
        return catalogue.returncode

    print(f"Documentation vérifiée: {len(pages)} pages, {checked} liens locaux valides")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
