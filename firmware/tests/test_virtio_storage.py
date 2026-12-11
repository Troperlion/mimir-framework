#!/usr/bin/env python3
"""Boot real libc checkpoint I/O on ARM/RISC-V virtio-mmio v1 and v2."""
import argparse
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'firmware'))
from x86 import ensure_volume


def run(command, environment, **kwargs):
    print('+', ' '.join(map(str, command)), flush=True)
    return subprocess.run(list(map(str, command)), env=environment, check=True, **kwargs)


def check_arch(architecture, cross_root, work, environment, timeout):
    arm = architecture == 'aarch64'
    prefix = 'aarch64-linux-gnu' if arm else 'riscv64-linux-gnu'
    compiler = cross_root / 'usr/bin' / (prefix + '-g++')
    linker = cross_root / 'usr/bin' / (prefix + '-ld')
    for tool in (compiler, linker):
        if not tool.is_file():
            raise RuntimeError(f'Missing cross tool: {tool}')
    out = work / architecture
    out.mkdir()
    payload = out / 'probe.elf'
    app_flags = ['-static', '-fno-pie', '-no-pie'] if arm else ['-static-pie', '-fPIE', '-mcmodel=medany']
    base = 0x41000000 if arm else 0x82000000
    run([compiler, f'--sysroot={cross_root}', *app_flags, '-O2',
         f'-Wl,-Ttext-segment=0x{base:x}', ROOT / 'firmware/tests/storage_probe.cpp',
         '-o', payload], environment)
    path = b'/mimir/.keep'
    archive = out / 'assets.img'
    archive.write_bytes(struct.pack('<II', len(path), 0) + path)
    embed = out / 'embed.S'
    kind = '%progbits' if arm else '@progbits'
    embed.write_text(f'''.section .mimir_payload,"a"
.balign 16
.incbin "{payload}"
.section .mimir_archive,"a"
.balign 16
.incbin "{archive}"
.section .note.GNU-stack,"",{kind}
''')
    arch_flags = ['-mgeneral-regs-only'] if arm else ['-mcmodel=medany', '-mno-relax', '-march=rv64gc', '-mabi=lp64d']
    definition = 'BM_ARCH_AARCH64' if arm else 'BM_ARCH_RISCV64'
    sources = [ROOT / f'firmware/arch/{architecture}/boot.S',
               ROOT / f'firmware/arch/{architecture}/platform.cpp',
               ROOT / 'firmware/runtime/common.cpp', ROOT / 'firmware/runtime/fs.cpp',
               ROOT / 'firmware/runtime/virtio.cpp', embed]
    objects = []
    for source in sources:
        obj = out / (source.stem + '.o')
        run([compiler, f'--sysroot={cross_root}', '-std=c++17', '-O2', '-ffreestanding',
             '-fno-builtin', '-fno-pie', '-fno-exceptions', '-fno-rtti',
             '-fno-stack-protector', f'-D{definition}', *arch_flags,
             '-c', source, '-o', obj], environment)
        objects.append(obj)
    kernel = out / 'firmware.elf'
    linker_script = ROOT / f'firmware/arch/{architecture}' / ('kernel.ld' if arm else 'linker.ld')
    run([linker, '-nostdlib', '-T', linker_script, '-o', kernel, *objects], environment)
    for version in ('legacy', 'modern'):
        disk = out / (version + '.img')
        ensure_volume(disk)
        for boot in (1, 2):
            log = out / f'{version}-{boot}.serial.log'
            command = [f'qemu-system-{architecture}', '-machine', 'virt', '-m', '2048',
                       '-smp', '1', '-kernel', kernel, '-display', 'none',
                       '-serial', f'file:{log}', '-no-reboot', '-global',
                       f'virtio-mmio.force-legacy={"true" if version == "legacy" else "false"}',
                       '-drive', f'file={disk},format=raw,if=none,id=volume',
                       '-device', 'virtio-blk-device,drive=volume']
            command += ['-cpu', 'cortex-a72', '-semihosting-config', 'enable=on,target=native'] if arm else ['-bios', 'none', '-cpu', 'max']
            result = subprocess.run(list(map(str, command)), env=environment, timeout=timeout)
            output = log.read_text(errors='replace')
            marker = 'MIMIR_FIRMWARE_STORAGE_FIRST_OK' if boot == 1 else 'MIMIR_FIRMWARE_STORAGE_RESTART_OK'
            if result.returncode or marker not in output or 'MIMIR_FIRMWARE_FAULT' in output:
                raise RuntimeError(f'{architecture} {version} boot {boot} failed ({result.returncode}):\n{output}')
            print(f'{architecture} {version} boot={boot} exact_checkpoint_io=OK', flush=True)
    print(f'{architecture.upper()}_VIRTIO_LEGACY_MODERN_STORAGE_OK', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cross-root', type=Path, default=Path('/'))
    parser.add_argument('--arch', choices=('aarch64', 'riscv64', 'both'), default='both')
    parser.add_argument('--keep-dir', type=Path, help='Retain a uniquely named test run under this directory')
    parser.add_argument('--timeout', type=int, default=90)
    options = parser.parse_args()
    cross_root = options.cross_root.resolve()
    environment = dict(os.environ)
    library_path = str(cross_root / 'usr/lib/x86_64-linux-gnu')
    if environment.get('LD_LIBRARY_PATH'):
        library_path += ':' + environment['LD_LIBRARY_PATH']
    environment['LD_LIBRARY_PATH'] = library_path
    architectures = ('aarch64', 'riscv64') if options.arch == 'both' else (options.arch,)
    for architecture in architectures:
        if shutil.which('qemu-system-' + architecture) is None:
            parser.error('Missing qemu-system-' + architecture)
    if options.keep_dir:
        options.keep_dir.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix='virtio-', dir=options.keep_dir))
        for architecture in architectures:
            check_arch(architecture, cross_root, work, environment, options.timeout)
        print('Evidence:', work)
    else:
        with tempfile.TemporaryDirectory(prefix='mimir-firmware-virtio-') as name:
            for architecture in architectures:
                check_arch(architecture, cross_root, Path(name), environment, options.timeout)
    print('MIMIR_FIRMWARE_VIRTIO_STORAGE_TEST_OK')


if __name__ == '__main__':
    main()
