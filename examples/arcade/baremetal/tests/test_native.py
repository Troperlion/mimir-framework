#!/usr/bin/env python3
"""Run the unchanged ten-game native Mimir suite on the bare-metal runtime in QEMU."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--build-dir', type=Path, default=ROOT / 'build-arcade-baremetal')
parser.add_argument('--timeout', type=int, default=900)
parser.add_argument('--keep-dir', type=Path, help='Keep the isolated boot image and serial log here')
options = parser.parse_args()
payload = options.build_dir.resolve() / 'native/bin/mimir_arcade'
if not payload.is_file():
    parser.error(f'Build the native payload first; missing {payload}')
markers = ('REVERSI_TEST_OK', 'BOARD_TEST_OK', 'BOARD_SELFPLAY_TEST_OK',
           'SNAKE_TEST_OK', 'PACMAN_TEST_OK', 'BREAKOUT_TEST_OK',
           'ARTICULATED_TEST_OK', 'SHARED_ARCADE_TEST_OK', 'ARCADE_TEST_OK')

def check(directory):
    directory.mkdir(parents=True, exist_ok=True)
    native = directory / 'native/bin/mimir_arcade'
    native.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(payload, native)
    subprocess.run([sys.executable, str(HERE / 'build.py'), '--build-dir', str(directory),
                    '--skip-payload-build', '--build-only', '--', '--self-test'], check=True)
    serial = directory / 'serial.log'
    process = subprocess.run(['qemu-system-x86_64', '-machine', 'pc,accel=tcg', '-m', '2048',
        '-cpu', 'max', '-drive', f'file={directory / "arcade-bios.bin"},format=raw,if=ide,index=0',
        '-display', 'none', '-serial', f'file:{serial}', '-no-reboot',
        '-device', 'isa-debug-exit,iobase=0xf4,iosize=0x04'], timeout=options.timeout)
    output = serial.read_text(errors='replace')
    missing = [marker for marker in markers if marker not in output]
    if process.returncode != 1 or missing or 'BAREMETAL_EXIT 0x0000000000000000' not in output:
        print(output[-16000:])
        raise RuntimeError(f'Native baremetal test failed: qemu={process.returncode}, missing={missing}, log={serial}')
    for line in output.splitlines():
        if any(marker in line for marker in markers):
            print(line)
    if 'unsupported syscall' in output or 'BAREMETAL_FAULT' in output:
        raise RuntimeError(f'Runtime diagnostics were emitted; inspect {serial}')
    print('BAREMETAL_NATIVE_TEN_GAMES_OK real_gradients exact_checkpoint_adam_resume')

if options.keep_dir:
    check(options.keep_dir.resolve())
else:
    with tempfile.TemporaryDirectory(prefix='mimir-baremetal-native-') as name:
        check(Path(name))
