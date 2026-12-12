#!/usr/bin/env python3
"""Register a source checkout's Mimir icon and launcher for Linux desktops."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

MARKER = "X-Mimir-Managed-By=install_mimir_desktop.py"


def desktop_argument(value):
    value = str(value).replace("%", "%%")
    for character in ("\\", '"', "`", "$"):
        value = value.replace(character, "\\" + character)
    return '"' + value + '"'


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
    try:
        temporary.chmod(0o644)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=Path.home() / ".local",
                        help="Installation root (default: ~/.local).")
    parser.add_argument("--executable", type=Path,
                        default=Path(__file__).resolve().parents[2] / "bin/mimir",
                        help="Mimir executable associated with the launcher.")
    parser.add_argument("--dry-run", action="store_true", help="Print the installation plan without writing files.")
    args = parser.parse_args()
    executable = args.executable.expanduser().resolve()
    source = Path(__file__).resolve().parents[2] / "assets/viz/mimir.svg"
    prefix = args.prefix.expanduser().resolve()
    launcher = prefix / "share/applications/mimir.desktop"
    icon = prefix / "share/icons/hicolor/scalable/apps/mimir.svg"
    if not executable.is_file() or not source.is_file():
        parser.error("Mimir executable or canonical SVG is missing")
    text = ("[Desktop Entry]\nType=Application\nName=Mímir\n"
            "Comment=Mímir framework and scripting runtime\n"
            f"Exec={desktop_argument(executable)}\nIcon={icon}\n"
            "Terminal=true\nCategories=Development;Science;\nStartupWMClass=mimir\n"
            f"{MARKER}\n")
    if launcher.exists() and MARKER not in launcher.read_text():
        parser.error(f"Refusing to replace an unmanaged desktop entry: {launcher}")
    if args.dry_run:
        print(json.dumps({"launcher": str(launcher), "icon": str(icon), "desktop_entry": text}, ensure_ascii=False, indent=2))
        return
    atomic_write(icon, source.read_bytes())
    atomic_write(launcher, text.encode())
    database_tool = shutil.which("update-desktop-database")
    if database_tool:
        subprocess.run([database_tool, str(launcher.parent)], check=True)
    print(f"Mimir desktop icon registered: {launcher}")


if __name__ == "__main__":
    main()
