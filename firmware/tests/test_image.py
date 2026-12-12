#!/usr/bin/env python3
"""Check real FAT32 EFI disk packaging using isolated regular image files."""
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from image import deployable_uefi, EFI_START_LBA, EFI_SIZE_BYTES, IMAGE_SIZE_BYTES
from x86 import MARKER_LBA, STORAGE_LBA


@unittest.skipUnless(all(shutil.which(name) for name in ('mkfs.fat', 'mmd', 'mcopy')),
                     'dosfstools and mtools required')
class UefiImageTests(unittest.TestCase):
    def test_real_fat32_image_boot_path_and_preserved_checkpoints(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            executable = out / 'application.efi'
            payload = b'MZ' + bytes(range(256)) * 80
            executable.write_bytes(payload)
            image = deployable_uefi(executable, out)
            self.assertEqual(image.stat().st_size, IMAGE_SIZE_BYTES)
            with image.open('rb') as stream:
                mbr = stream.read(512)
                stream.seek(MARKER_LBA * 512)
                marker = stream.read(512)
            self.assertEqual(mbr[510:512], b'\x55\xaa')
            status, chs1, kind, chs2, start, sectors = struct.unpack('<B3sB3sII', mbr[446:462])
            self.assertEqual((kind, start, sectors), (0xef, EFI_START_LBA, EFI_SIZE_BYTES // 512))
            self.assertLess(start + sectors, MARKER_LBA)
            self.assertTrue(marker.startswith(b'MIMIR_ARCADE_VOLUME_V1\0'))
            extracted = out / 'extracted.efi'
            subprocess.run(['mcopy', '-i', f'{image}@@{EFI_START_LBA * 512}',
                            '::/EFI/BOOT/BOOTX64.EFI', str(extracted)], check=True)
            self.assertEqual(extracted.read_bytes(), payload)
            sentinel = b'existing checkpoint must survive an EFI update'
            with image.open('r+b') as stream:
                stream.seek(STORAGE_LBA * 512)
                stream.write(sentinel)
            executable.write_bytes(b'MZupdated')
            self.assertEqual(deployable_uefi(executable, out), image)
            with image.open('rb') as stream:
                stream.seek(STORAGE_LBA * 512)
                self.assertEqual(stream.read(len(sentinel)), sentinel)

    def test_refuse_symlink_output(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            executable = out / 'application.efi'
            executable.write_bytes(b'MZpayload')
            victim = out / 'preserve.bin'
            victim.write_bytes(b'preserve this data')
            (out / 'mimir-uefi.img').symlink_to(victim)
            with self.assertRaises(ValueError):
                deployable_uefi(executable, out)
            self.assertEqual(victim.read_bytes(), b'preserve this data')


if __name__ == '__main__':
    unittest.main()
