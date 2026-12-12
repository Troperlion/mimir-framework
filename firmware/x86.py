"""Package the complete native Mimir CLI for the proven x86_64 PC runtime.

The runtime and BIOS loader are shared with Arcade, while the payload and
archive are supplied by the framework firmware builder. No Arcade program or
assets are included in these images.
"""
from pathlib import Path
import shutil
import struct
import subprocess

MARKER_LBA = 131071
STORAGE_LBA = 131072
MINIMUM_IMAGE_BYTES = 256 * 1024 * 1024


def run(*args, **kwargs):
    print('+', ' '.join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), check=True, **kwargs)


def initialize_volume(image):
    image = Path(image)
    if image.is_symlink() or not image.is_file():
        raise RuntimeError(f'Mimir storage must be a regular image: {image}')
    size = image.stat().st_size
    if size < 128 * 1024 * 1024 or size % 512:
        raise RuntimeError(f'Invalid Mimir storage capacity: {image}')
    # The existing checksummed snapshot format is deliberately compatible with
    # the shared PC runtime. This only marks explicit generated image files.
    marker = struct.pack('<24sII', b'MIMIR_ARCADE_VOLUME_V1\0', 1, size // 512)
    with image.open('r+b') as handle:
        handle.seek(MARKER_LBA * 512)
        handle.write(marker.ljust(512, b'\0'))


def ensure_volume(image):
    image = Path(image)
    if image.is_symlink() or (image.exists() and not image.is_file()):
        raise RuntimeError(f'Refusing non-regular Mimir storage image: {image}')
    if not image.exists():
        with image.open('wb') as handle:
            handle.truncate(MINIMUM_IMAGE_BYTES)
    initialize_volume(image)


def build_x86(out, payload, archive, args, root, compiler='g++', linker='ld', objcopy='objcopy', runtime_defines=(), runtime_libraries=()):
    """Return all BIOS/UEFI/Multiboot artifacts for a static ELF64 payload."""
    out, payload, archive, root = map(lambda value: Path(value).resolve(), (out, payload, archive, root))
    out.mkdir(parents=True, exist_ok=True)
    shared = root / 'examples/arcade/baremetal'
    own = root / 'firmware/arch/x86_64'
    objects = []
    for source in (shared / 'runtime/boot.S', shared / 'runtime/uefi_bridge.S',
                   shared / 'runtime/uefi_input.cpp', own / 'kernel.cpp', own / 'fs.cpp',
                   root / 'firmware/runtime/console.cpp', root / 'firmware/runtime/pci.cpp',
                   *(() if runtime_libraries else (root / 'firmware/runtime/net.cpp',))):
        target = out / (source.stem + '.o')
        run(compiler, '-c', source, '-o', target, '-m64', '-ffreestanding',
            '-fno-exceptions', '-fno-rtti', '-fno-stack-protector', '-fno-pie',
            '-mno-red-zone', '-mgeneral-regs-only', '-fno-builtin', '-mcmodel=small',
            '-O2', '-std=c++17', *['-D'+item for item in runtime_defines])
        objects.append(target)
    kernel = out / 'mimir-loader.elf'
    raw = out / 'mimir-kernel.bin'
    run(linker, '-nostdlib', '-z', 'max-page-size=0x1000', '-T',
        shared / 'runtime/kernel.ld', '-o', kernel, *objects,
        *(['--start-group', *runtime_libraries, '--end-group'] if runtime_libraries else []))
    run(objcopy, '-O', 'binary', kernel, raw)
    symbols = subprocess.check_output(['nm', '-n', str(kernel)], text=True)
    entry = next(int(line.split()[0], 16) for line in symbols.splitlines()
                 if line.split()[-1] == '_start')
    # The process runtime supplies argv[0]. A harmless leading name is useful
    # to both GRUB and external loaders following the same command convention.
    if any('\0' in arg or '\n' in arg or '\r' in arg for arg in args):
        raise ValueError('Firmware arguments cannot contain NUL or line breaks')
    if any(any(c.isspace() for c in arg) for arg in args):
        raise ValueError('The PC boot command currently requires arguments without whitespace')
    command = 'mimir ' + ' '.join(args or ['--help'])
    command_bytes = command.encode('utf8') + b'\0'
    if len(command_bytes) > 3500:
        raise ValueError('Mimir firmware boot command exceeds the runtime buffer')
    kernel_data, app_data, archive_data = raw.read_bytes(), payload.read_bytes(), archive.read_bytes()
    if len(app_data) >= 32 * 1024 * 1024:
        raise ValueError('The static Mimir ELF exceeds its 32 MiB PC loader reservation')
    sectors = lambda data: (len(data) + 511) // 512
    (out / 'layout.inc').write_text('\n'.join((
        f'%define KERNEL_ENTRY 0x{entry:x}',
        f'%define KERNEL_SECTORS {sectors(kernel_data)}',
        f'%define APP_SECTORS {sectors(app_data)}',
        f'%define APP_SIZE {len(app_data)}',
        f'%define ASSET_SECTORS {sectors(archive_data)}',
        f'%define ASSET_SIZE {len(archive_data)}',
        f'%define BOOT_ARG_SIZE {len(command_bytes)}',
        '%define BOOT_ARG_BYTES ' + ','.join(map(str, command_bytes)), '')))
    sector, second = out / 'bios-sector.bin', out / 'bios-stage2.bin'
    run('nasm', '-f', 'bin', shared / 'boot/bios.asm', '-o', sector)
    run('nasm', '-f', 'bin', '-I', str(out) + '/', shared / 'boot/bios_stage2.asm', '-o', second)
    disk = out / 'mimir-bios.bin'
    ensure_volume(disk)
    with disk.open('r+b') as handle:
        handle.write(sector.read_bytes())
        handle.write(second.read_bytes())
        for blob in (kernel_data, app_data, archive_data):
            handle.write(blob)
            handle.write(b'\0' * (-len(blob) % 512))
        if handle.tell() >= MARKER_LBA * 512:
            raise ValueError('PC firmware payload overlaps its reserved persistent volume')
    initialize_volume(disk)
    efi = out / 'efi/EFI/BOOT/BOOTX64.EFI'
    efi.parent.mkdir(parents=True, exist_ok=True)
    config = out / 'grub.cfg'
    graphical = 'BM_ENABLE_FRAMEBUFFER_CONSOLE=1' in runtime_defines
    config.write_text('set timeout=0\n' +
                      ('set gfxmode=1024x768x32,800x600x32,auto\nset gfxpayload=keep\ninsmod all_video\nterminal_output gfxterm\n' if graphical else '') +
                      f'multiboot2 (memdisk)/mimir-loader.elf {command}\n'
                      'module2 (memdisk)/mimir.elf app\n'
                      'module2 (memdisk)/assets.img fs\nboot\n')
    run('grub-mkstandalone', '-O', 'x86_64-efi', '-o', efi,
        '--modules=multiboot2 all_video gfxterm normal' if graphical else '--modules=multiboot2 normal', f'boot/grub/grub.cfg={config}',
        f'mimir-loader.elf={kernel}', f'mimir.elf={payload}', f'assets.img={archive}')
    storage = out / 'mimir-storage.img'
    ensure_volume(storage)
    return {'arch': 'x86_64', 'board': 'pc', 'elf': str(kernel), 'bin': str(raw),
            'firmware': str(kernel), 'binary': str(raw),
            'bios': str(disk), 'uefi': str(efi), 'storage': str(storage),
            'payload': str(payload), 'archive': str(archive), 'entry32': entry,
            'kernel_load': 0x100000, 'storage_lba': STORAGE_LBA,
            'minimum_ram_mib': 2048, 'command': command}


def qemu_command(artifacts, firmware='bios', serial='stdio', display='none'):
    """Construct an emulator command without starting or modifying any host device."""
    command = ['qemu-system-x86_64', '-m', '2048', '-cpu', 'max', '-no-reboot',
               '-serial', serial, '-display', display,
               '-device', 'isa-debug-exit,iobase=0xf4,iosize=0x04']
    if firmware == 'bios':
        command += ['-drive', f'file={artifacts["bios"]},format=raw,if=ide,index=0']
    elif firmware == 'uefi':
        out = Path(artifacts['storage']).parent
        code = Path('/usr/share/OVMF/OVMF_CODE_4M.fd')
        vars_source = code.with_name('OVMF_VARS_4M.fd')
        variables = out / 'OVMF_VARS.fd'
        if not variables.exists():
            shutil.copyfile(vars_source, variables)
        efi_root = Path(artifacts['uefi']).parents[2]
        command += ['-drive', f'if=pflash,format=raw,readonly=on,file={code}',
                    '-drive', f'if=pflash,format=raw,file={variables}',
                    '-drive', f'file=fat:{efi_root},format=raw,if=virtio,readonly=on',
                    '-drive', f'file={artifacts["storage"]},format=raw,if=ide,index=0']
    else:
        raise ValueError(f'Unknown PC firmware boot mode: {firmware}')
    return command
