#!/usr/bin/env python3
"""Boot the real Mimir payload and exercise its native Lua console over UART.

Requires a prebuilt x86_64 firmware with interface=tui or gui. Only owned QEMU
image files are modified; no physical disk, dataset or host socket is opened.
"""
import argparse
import json
from pathlib import Path
import re
import select
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "firmware"))
from x86 import ensure_volume, qemu_command


def copy_boot_reservation(source, destination):
    with Path(source).open("rb") as origin, destination.open("wb") as target:
        remaining = 64 * 1024 * 1024
        while remaining:
            chunk = origin.read(min(remaining, 1024 * 1024))
            if not chunk:
                break
            target.write(chunk)
            remaining -= len(chunk)
        target.truncate(256 * 1024 * 1024)


def check(manifest, directory, firmware, timeout):
    directory.mkdir(parents=True, exist_ok=False)
    artifacts = dict(manifest["artifacts"])
    storage = directory / "mimir-storage.img"
    ensure_volume(storage)
    artifacts["storage"] = str(storage)
    if firmware == "bios":
        image = directory / "mimir-bios.bin"
        copy_boot_reservation(artifacts["bios"], image)
        artifacts["bios"] = str(image)
    command = qemu_command(artifacts, firmware)
    command += ["-monitor", "none", "-nic", "none"]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT)
    output = bytearray()
    deadline = time.monotonic() + timeout

    def wait(pattern, start=0):
        while True:
            match = re.search(pattern, output[start:])
            if match:
                return start + match.end()
            if time.monotonic() >= deadline:
                raise AssertionError(f"{firmware}: interactive console timed out awaiting {pattern!r}")
            if select.select([process.stdout], [], [], .1)[0]:
                chunk = process.stdout.read1(65536)
                if not chunk:
                    raise AssertionError(f"{firmware}: console closed before {pattern!r}")
                output.extend(chunk)
            elif process.poll() is not None:
                raise AssertionError(f"{firmware}: QEMU exited before {pattern!r}")

    def send(line):
        start = len(output)
        process.stdin.write(line.encode() + b"\n")
        process.stdin.flush()
        return start

    try:
        wait(rb"Choix \[1\] : ")
        start = send("l")
        wait(rb"mimir> ", start)
        start = send("=Mimir ~= nil")
        wait(rb"[\r\n]true\r?\n", start)
        wait(rb"mimir> ", start)
        start = send(":smoke")
        wait(rb"MIMIR_FIRMWARE_TRAINING_OK", start)
        wait(rb"MIMIR_FIRMWARE_SMOKE_OK", start)
        wait(rb"mimir> ", start)
        start = send(":exit")
        wait(rb"MIMIR_CONSOLE_EXIT", start)
        wait(rb"BAREMETAL_EXIT 0x0000000000000000", start)
        code = process.wait(timeout=max(1, deadline - time.monotonic()))
        if code != 1:
            raise AssertionError(f"{firmware}: expected QEMU debug exit 1, received {code}")
        if b"unsupported syscall" in output or b"BAREMETAL_FAULT" in output:
            raise AssertionError(f"{firmware}: runtime diagnostic in native console output")
        print(f"MIMIR_INTERACTIVE_{firmware.upper()}_OK real_lua registered_causal_lm gradients AdamW checkpoint", flush=True)
    except Exception:
        print(output.decode(errors="replace")[-16000:], file=sys.stderr)
        raise
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        process.stdin.close()
        process.stdout.close()
        (directory / "console.log").write_bytes(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--manifest", type=Path, help="Prebuilt Mimir firmware manifest.json")
    source.add_argument("--build-root", type=Path, default=ROOT / "build-firmware",
                        help="Build root containing x86_64/manifest.json, or its output directory")
    parser.add_argument("--firmware", choices=("bios", "uefi", "both"), default="both")
    parser.add_argument("--timeout", type=int, default=40, help="Maximum seconds for each boot")
    parser.add_argument("--keep-dir", type=Path, help="Retain isolated boot images and UART logs")
    options = parser.parse_args(argv)
    path = options.manifest
    if path is None:
        path = options.build_root / "manifest.json"
        if not path.exists():
            path = options.build_root / "x86_64/manifest.json"
    manifest = json.loads(path.read_text())
    profile = manifest.get("hardware_profile", {})
    if manifest.get("architecture") != "x86_64" or profile.get("workload", "mimir") == "arcade":
        parser.error("The test needs the real Mimir PC firmware, rather than an Arcade image")
    if profile.get("interface") not in ("tui", "gui"):
        parser.error("Build with interface=tui or gui to enable the interactive boot menu")
    if options.timeout < 1:
        parser.error("--timeout must be positive")
    modes = ("bios", "uefi") if options.firmware == "both" else (options.firmware,)
    if options.keep_dir:
        for mode in modes:
            check(manifest, options.keep_dir.resolve() / mode, mode, options.timeout)
    else:
        with tempfile.TemporaryDirectory(prefix="mimir-interactive-proof-") as name:
            for mode in modes:
                check(manifest, Path(name) / mode, mode, options.timeout)
    print("MIMIR_INTERACTIVE_FIRMWARE_OK", flush=True)


if __name__ == "__main__":
    main()
