"""Package an EFI executable as an external-disk image without host device I/O."""
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from x86 import ensure_volume

EFI_START_LBA = 2048
EFI_SIZE_BYTES = 62 * 1024 * 1024
IMAGE_SIZE_BYTES = 256 * 1024 * 1024


def deployable_uefi(efi, out):
    """Return out/mimir-uefi.img with a FAT32 ESP and Mimir's data reservation.

    Rebuilding updates only the boot area below 64 MiB. Existing checkpoints
    at or above 64 MiB are retained. The result is a raw whole-disk image;
    BOOTX64.EFI by itself must never be written directly to a whole device.
    """
    efi, out = Path(efi).resolve(strict=True), Path(out).resolve()
    if not efi.is_file() or not efi.stat().st_size:
        raise ValueError('UEFI payload must be a nonempty regular file')
    if efi.stat().st_size > EFI_SIZE_BYTES - 2 * 1024 * 1024:
        raise ValueError('UEFI executable exceeds the EFI partition capacity')
    required = ('mkfs.fat', 'mmd', 'mcopy')
    tools = {name: shutil.which(name) for name in required}
    missing = [name for name, path in tools.items() if not path]
    if missing:
        raise RuntimeError('UEFI disk image requires dosfstools and mtools: missing ' + ', '.join(missing))
    out.mkdir(parents=True, exist_ok=True)
    image = out / 'mimir-uefi.img'
    if image.is_symlink() or (image.exists() and not image.is_file()):
        raise ValueError('Refusing nonregular UEFI disk image: ' + str(image))
    if image.exists() and image.stat().st_size < IMAGE_SIZE_BYTES:
        raise ValueError('Existing UEFI disk image is smaller than the reserved 256 MiB')
    # Finish the FAT filesystem before changing an existing generated image.
    with tempfile.TemporaryDirectory(prefix='.uefi-image-', dir=out) as name:
        fat = Path(name) / 'efi-fat32.img'
        with fat.open('wb') as stream:
            stream.truncate(EFI_SIZE_BYTES)
        commands = [
            [tools['mkfs.fat'], '-F', '32', '-s', '1', '-h', str(EFI_START_LBA),
             '-n', 'MIMIR_EFI', str(fat)],
            [tools['mmd'], '-i', str(fat), '::/EFI'],
            [tools['mmd'], '-i', str(fat), '::/EFI/BOOT'],
            [tools['mcopy'], '-i', str(fat), str(efi), '::/EFI/BOOT/BOOTX64.EFI'],
        ]
        for command in commands:
            subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        mbr = bytearray(512)
        mbr[440:444] = b'MIMR'
        mbr[446:462] = struct.pack('<B3sB3sII', 0, b'\xfe\xff\xff', 0xef,
                                   b'\xfe\xff\xff', EFI_START_LBA, EFI_SIZE_BYTES // 512)
        mbr[510:512] = b'\x55\xaa'
        ensure_volume(image)
        with image.open('r+b') as target, fat.open('rb') as source:
            target.write(mbr)
            target.seek(EFI_START_LBA * 512)
            shutil.copyfileobj(source, target, 1024 * 1024)
    return image
