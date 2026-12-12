#!/usr/bin/env python3
import json
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[3]
script = root / "scripts/python/tools/install_mimir_desktop.py"
with tempfile.TemporaryDirectory(prefix="mimir desktop ") as directory:
    prefix = Path(directory) / "user prefix"
    executable = Path(directory) / 'mimir $test;quoted"%'
    executable.write_text("fixture")
    command = [sys.executable, str(script), "--prefix", str(prefix), "--executable", str(executable)]
    planned = subprocess.run([*command, "--dry-run"], check=True, capture_output=True, text=True)
    plan = json.loads(planned.stdout)
    assert not prefix.exists()
    assert '\\$test;quoted\\"%%' in plan["desktop_entry"]
    subprocess.run(command, check=True, capture_output=True)
    launcher = Path(plan["launcher"])
    icon = Path(plan["icon"])
    assert icon.read_bytes() == (root / "assets/viz/mimir.svg").read_bytes()
    assert "StartupWMClass=mimir" in launcher.read_text()
    first = launcher.read_bytes()
    subprocess.run(command, check=True, capture_output=True)
    assert first == launcher.read_bytes()
    launcher.write_text("[Desktop Entry]\nName=User custom launcher\n")
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0 and "unmanaged" in result.stderr
    assert "User custom launcher" in launcher.read_text()
print("MIMIR_DESKTOP_INSTALL_OK dry-run, canonical icon, quoted path, idempotency, custom entry preserved")
