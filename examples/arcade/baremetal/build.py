#!/usr/bin/env python3
"""Build the native Arcade payload and its PC bare-metal runtime, without Linux."""
import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

def run(*args, **kw):
    print('+', ' '.join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), check=True, **kw)

def sectors(data):
    return (len(data) + 511) // 512

def pack_assets(out):
    path = b'/arcade/assets/biped.json'
    data = (ROOT / 'examples/arcade/assets/biped.json').read_bytes()
    out.write_bytes(struct.pack('<II', len(path), len(data)) + path + data)

def initialize_volume(image):
    # Only explicit build artifacts are initialized; never follow a link to a
    # device or another volume. The guest refuses unmarked physical disks.
    if image.is_symlink() or not image.is_file():
        raise RuntimeError(f'Arcade volume must be a regular image file: {image}')
    size = image.stat().st_size
    if size % 512 or size < 128 * 1024 * 1024:
        raise RuntimeError(f'Invalid Arcade volume capacity: {image}')
    marker = struct.pack('<24sII', b'MIMIR_ARCADE_VOLUME_V1\0', 1, size // 512)
    with image.open('r+b') as handle:
        handle.seek(131071 * 512)
        handle.write(marker.ljust(512, b'\0'))

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build-dir', type=Path, default=ROOT / 'build-arcade-baremetal')
    ap.add_argument('--jobs', default=os.environ.get('MIMIR_BUILD_JOBS', '2'))
    ap.add_argument('--firmware', choices=['bios', 'uefi', 'loader'], default='bios')
    ap.add_argument('--build-only', action='store_true')
    ap.add_argument('--skip-payload-build', action='store_true', help='Repackage an existing compiled payload')
    ap.add_argument('args', nargs=argparse.REMAINDER)
    opt = ap.parse_args()
    opt.args = opt.args[1:] if opt.args[:1] == ['--'] else opt.args
    out = opt.build_dir.resolve()
    for program in ('cmake', 'g++', 'ld', 'nm', 'objcopy', 'nasm', 'grub-mkstandalone'):
        if shutil.which(program) is None:
            ap.error(f'Required build tool not found: {program}')
    out.mkdir(parents=True, exist_ok=True)
    native = out / 'native'
    if not opt.skip_payload_build:
        run('cmake', '-S', ROOT, '-B', native, '-DCMAKE_BUILD_TYPE=Release',
            '-DMIMIR_BUILD_ARCADE_GAME=ON', '-DMIMIR_ARCADE_STATIC=ON',
            '-DMIMIR_ARCADE_HEADLESS=OFF', '-DMIMIR_ARCADE_SOFTWARE_VIDEO=ON',
            '-DMIMIR_BUILD_CLI=OFF', '-DBUILD_MIMIR_STATIC=OFF',
            '-DMIMIR_ARCADE_DATA_DIR=/arcade',
            '-DMIMIR_VIZ_BACKEND=NONE', '-DENABLE_SFML=OFF',
            '-DENABLE_OPENMP=OFF', '-DENABLE_MPI=OFF', '-DENABLE_FFMPEG=OFF',
            '-DENABLE_VULKAN=OFF', '-DENABLE_OPENCL=OFF', '-DENABLE_CUDA=OFF',
            '-DENABLE_ROCM=OFF', '-DMIMIR_AUTO_DETECT_GPU_BACKENDS=OFF',
            '-DENABLE_SCRIPTING_JS=OFF', '-DENABLE_SCRIPTING_RUST=OFF',
            '-DENABLE_SCRIPTING_CSHARP=OFF', '-DMIMIR_ENABLE_TESTS=OFF',
            '-DMIMIR_PORTABLE_BUILD=ON')
        run('cmake', '--build', native, '--target', 'mimir_arcade', '--parallel', opt.jobs)
    payload = out / 'arcade.elf'
    shutil.copy2(native / 'bin/mimir_arcade', payload)
    assets = out / 'assets.img'
    pack_assets(assets)
    # Runtime sources intentionally compile without libc, libstdc++ or Linux.
    objects = []
    for src in [HERE / 'runtime/boot.S', HERE / 'runtime/kernel.cpp', HERE / 'runtime/fs.cpp']:
        obj = out / (src.stem + '.o')
        run('g++', '-c', src, '-o', obj, '-m64', '-ffreestanding', '-fno-exceptions',
            '-fno-rtti', '-fno-stack-protector', '-fno-pie', '-mno-red-zone',
            '-mgeneral-regs-only', '-fno-builtin', '-mcmodel=small', '-O2', '-std=c++17',
            '-I', HERE / 'graphics/include')
        objects.append(obj)
    kernel = out / 'arcade-loader.bin'
    run('ld', '-nostdlib', '-z', 'max-page-size=0x1000', '-T', HERE / 'runtime/kernel.ld', '-o', kernel, *objects)
    flat = out / 'arcade-kernel.raw.bin'
    run('objcopy', '-O', 'binary', kernel, flat)
    syms = subprocess.check_output(['nm', '-n', str(kernel)], text=True)
    entry = next(int(line.split()[0],16) for line in syms.splitlines() if line.split()[-1] == '_start')
    command = 'arcade ' + ' '.join(opt.args)
    # Defaults never refer to the host checkout or the host's profiles.
    if '--self-test' not in opt.args and '--help' not in opt.args:
        command += ' --player-profile /arcade/player-profiles'
    if '--train' in opt.args and '--out' not in opt.args:
        command += ' --out /arcade/training'
    args_bytes = command.encode('utf8') + b'\0'
    if len(args_bytes) > 3500:
        ap.error('Boot command exceeds the runtime command buffer')
    kernel_data, app_data, asset_data = flat.read_bytes(), payload.read_bytes(), assets.read_bytes()
    if len(app_data) >= 32 * 1024 * 1024:
        ap.error('ELF payload exceeds the BIOS module reservation (32 MiB)')
    layout = out / 'layout.inc'
    layout.write_text('\n'.join([
        f'%define KERNEL_ENTRY 0x{entry:x}',
        f'%define KERNEL_SECTORS {sectors(kernel_data)}',
        f'%define APP_SECTORS {sectors(app_data)}',
        f'%define APP_SIZE {len(app_data)}',
        f'%define ASSET_SECTORS {sectors(asset_data)}',
        f'%define ASSET_SIZE {len(asset_data)}',
        f'%define BOOT_ARG_SIZE {len(args_bytes)}',
        '%define BOOT_ARG_BYTES ' + ','.join(map(str, args_bytes)),
        '']))
    boot = out / 'bios-sector.bin'
    stage2 = out / 'bios-stage2.bin'
    run('nasm', '-f', 'bin', HERE / 'boot/bios.asm', '-o', boot)
    run('nasm', '-f', 'bin', '-I', str(out) + '/', HERE / 'boot/bios_stage2.asm', '-o', stage2)
    disk = out / 'arcade-bios.bin'
    # Preserve the storage region at 64MiB across builds.
    if disk.is_symlink() or (disk.exists() and not disk.is_file()):
        ap.error(f'Refusing non-regular disk image: {disk}')
    with disk.open('r+b' if disk.exists() else 'w+b') as f:
        if f.seek(0, 2) < 256 * 1024 * 1024:
            f.truncate(256 * 1024 * 1024)
        f.seek(0)
        f.write(boot.read_bytes())
        f.write(stage2.read_bytes())
        for blob in (kernel_data, app_data, asset_data):
            f.write(blob)
            f.write(b'\0' * (-len(blob) % 512))
        if f.tell() >= 131071 * 512:
            raise RuntimeError('Boot payload overlaps the reserved storage region')
    initialize_volume(disk)
    efi = out / 'efi/EFI/BOOT/BOOTX64.EFI'
    efi.parent.mkdir(parents=True, exist_ok=True)
    cfg = out / 'grub.cfg'
    cfg.write_text('set timeout=0\nset gfxmode=1024x768x32\nset gfxpayload=keep\n'
                   'insmod all_video\nterminal_output gfxterm\n'
                   f'multiboot2 (memdisk)/boot/kernel.bin {command}\n'
                   'module2 (memdisk)/boot/arcade.elf app\n'
                   'module2 (memdisk)/boot/assets.img fs\nboot\n')
    run('grub-mkstandalone', '-O', 'x86_64-efi', '-o', efi,
        '--modules=multiboot2 all_video gfxterm normal',
        f'boot/grub/grub.cfg={cfg}', f'boot/kernel.bin={kernel}',
        f'boot/arcade.elf={payload}', f'boot/assets.img={assets}')
    store = out / 'arcade-storage.img'
    if store.is_symlink() or (store.exists() and not store.is_file()):
        ap.error(f'Refusing non-regular storage image: {store}')
    if not store.exists():
        with store.open('wb') as f:
            f.truncate(256 * 1024 * 1024)
    initialize_volume(store)
    (out / 'manifest.json').write_text(json.dumps({
        'payload': str(payload), 'bios': str(disk), 'uefi': str(efi),
        'loader': str(kernel), 'raw_kernel': str(flat), 'assets': str(assets), 'command': command,
        'external_loader': {'mode': 'protected32_paging_off', 'entry': entry,
                            'eax': 0x36d76289, 'ebx': 'Multiboot2 info address',
                            'flat_kernel_load': 0x100000,
                            'reference_elf_module_load': 0x2000000,
                            'reference_assets_module_load': 0x4000000},
        'storage_lba': 131072, 'minimum_ram_mib': 2048,
    }, indent=2) + '\n')
    print(f'BIOS: {disk}\nUEFI: {efi}\nMultiboot2 loader: {kernel}\nFlat kernel: {flat}\nNative payload: {payload}', flush=True)
    if opt.build_only:
        return
    if opt.firmware == 'loader':
        ap.error('--firmware loader requires --build-only; supply the modules with your external loader')
    qemu = ['qemu-system-x86_64', '-m', '2048', '-cpu', 'max', '-no-reboot',
            '-serial', 'stdio', '-device', 'isa-debug-exit,iobase=0xf4,iosize=0x04',
            '-display', os.environ.get('MIMIR_ARCADE_QEMU_DISPLAY', 'gtk')]
    if opt.firmware == 'bios':
        qemu += ['-drive', f'file={disk},format=raw,if=ide,index=0']
    else:
        code = Path('/usr/share/OVMF/OVMF_CODE_4M.fd')
        vars_src = code.with_name('OVMF_VARS_4M.fd')
        vars_dst = out / 'OVMF_VARS.fd'
        if not vars_dst.exists():
            shutil.copyfile(vars_src, vars_dst)
        qemu += ['-drive', f'if=pflash,format=raw,readonly=on,file={code}',
                 '-drive', f'if=pflash,format=raw,file={vars_dst}',
                 '-drive', f'file=fat:{out / "efi"},format=raw,if=virtio,readonly=on',
                 '-drive', f'file={store},format=raw,if=ide,index=0']
    # isa-debug-exit returns (status << 1) | 1 when Arcade terminates.
    result = subprocess.run(qemu)
    if result.returncode not in (0, 1):
        raise SystemExit(result.returncode)

if __name__ == '__main__':
    main()
