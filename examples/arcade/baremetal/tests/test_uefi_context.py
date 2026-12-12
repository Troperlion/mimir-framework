#!/usr/bin/env python3
"""Verify native CPU state across live EFI USB polling, using temporary images.

Reuses the USB test's QMP pipe transport and xHCI machine with i8042 disabled.
The probe changes x87/MXCSR rounding and seeds every XMM/YMM register, TLS bases
and nonvolatile GPRs before each of 128 polls. It waits three milliseconds before
each poll so the runtime's two-millisecond limiter cannot bypass the bridge.
Only regular temporary images are attached; no host peripheral is opened.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SUCCESS = re.compile(r'UEFI_CONTEXT_OK [^\n]*loops=(\d+) avx=([01])')


def load_usb_helpers():
    spec = importlib.util.spec_from_file_location('arcade_uefi_usb_helpers', HERE / 'test_uefi_usb.py')
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    return helpers


def package_probe(build, directory):
    payload = directory / 'context-probe.elf'
    subprocess.run(['gcc', '-nostdlib', '-static', '-no-pie',
                    '-Wl,-Ttext-segment=0x2000000', '-Wl,-e,_start',
                    str(HERE / 'uefi_context_probe.S'), '-o', str(payload)], check=True)
    config = directory / 'grub.cfg'
    config.write_text('set timeout=0\nset gfxmode=auto\nset gfxpayload=keep\n'
                      'insmod all_video\nterminal_output gfxterm\n'
                      'multiboot2 (memdisk)/boot/kernel.bin arcade-context-probe\n'
                      'module2 (memdisk)/boot/context-probe.elf app\n'
                      'module2 (memdisk)/boot/assets.img fs\nboot\n')
    efi = directory / 'efi/EFI/BOOT/BOOTX64.EFI'
    efi.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['grub-mkstandalone', '-O', 'x86_64-efi', '-o', str(efi),
                    '--modules=multiboot2 all_video gfxterm normal',
                    f'boot/grub/grub.cfg={config}',
                    f'boot/kernel.bin={build / "arcade-loader.bin"}',
                    f'boot/context-probe.elf={payload}',
                    f'boot/assets.img={build / "assets.img"}'], check=True)
    return directory / 'efi'


def run_probe(efi, directory, timeout):
    helpers = load_usb_helpers()
    process, qmp, serial, error, log = helpers.start_qemu(efi, directory, 'mouse')
    deadline = time.monotonic() + timeout
    try:
        helpers.wait_for(lambda: 'EFI_INPUT_READY' in helpers.serial_text(serial), deadline,
                         'live EFI input readiness', process)
        # Exercise an actual HID callback while the register sentinels are live.
        qmp.key('s', True)
        time.sleep(0.04)
        if process.poll() is None:
            qmp.key('s', False)

        def result():
            text = helpers.serial_text(serial)
            if 'UEFI_CONTEXT_FAIL' in text:
                raise AssertionError(text[-4000:])
            return SUCCESS.search(text)

        match = helpers.wait_for(result, deadline, 'CPU register preservation', process)
        loops, avx = map(int, match.groups())
        assert loops == 128 and avx == 1, match.group()
        remaining = max(0.1, deadline - time.monotonic())
        process.wait(timeout=remaining)
        text = helpers.serial_text(serial)
        assert 'BAREMETAL_FAULT' not in text, text[-4000:]
        # isa-debug-exit encodes guest status zero as host exit code one.
        assert process.returncode == 1, (process.returncode, text[-4000:])
        assert 'BAREMETAL_EXIT 0x0000000000000000' in text, text[-4000:]
        report = {'supported': True, 'ps2_controller': False, 'transport': 'UEFI USB xHCI',
                  'polls': loops, 'minimum_poll_spacing_ms': 3,
                  'xmm_registers': 16, 'ymm_registers': 16, 'x87': True, 'mxcsr': True,
                  'fs_gs_bases': True, 'nonvolatile_gprs': True,
                  'guest_exit_status': 0, 'qemu_exit_status': process.returncode,
                  'physical_device_written': False}
        (directory / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print('UEFI_CONTEXT_OK loops=128 XMM16 YMM16 x87 MXCSR FS GS GPR guest_exit=0', flush=True)
        return report
    except Exception:
        helpers.failure_evidence(process, qmp, directory)
        raise
    finally:
        helpers.finish_qemu(process, qmp, error, log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, default=ROOT / 'build-arcade-baremetal')
    parser.add_argument('--evidence-dir', type=Path,
                        default=ROOT / 'build-arcade-baremetal/uefi-context-test')
    parser.add_argument('--timeout', type=float, default=60)
    parser.add_argument('--prepare-only', action='store_true',
                        help='Compile/package the probe without starting QEMU')
    options = parser.parse_args()
    if not math.isfinite(options.timeout) or options.timeout <= 0:
        parser.error('--timeout must be a positive finite duration')
    build = options.build_dir.resolve()
    for name in ('arcade-loader.bin', 'assets.img'):
        if not (build / name).is_file():
            parser.error(f'Missing build artifact: {build / name}')
    commands = ['gcc', 'grub-mkstandalone']
    if not options.prepare_only:
        commands.append('qemu-system-x86_64')
    for command in commands:
        if shutil.which(command) is None:
            parser.error(f'Missing prerequisite: {command}')
    evidence = options.evidence_dir.resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    efi = package_probe(build, evidence)
    manifest = {'runtime_sha256': hashlib.sha256((build / 'arcade-loader.bin').read_bytes()).hexdigest(),
                'probe_sha256': hashlib.sha256((evidence / 'context-probe.elf').read_bytes()).hexdigest(),
                'prepare_only': options.prepare_only}
    (evidence / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if options.prepare_only:
        print(f'UEFI_CONTEXT_PREPARED efi={efi} (QEMU not started)', flush=True)
    else:
        run_probe(efi, evidence, options.timeout)


if __name__ == '__main__':
    main()
