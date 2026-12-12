#!/usr/bin/env python3
"""Compile shared bare-metal fs.cpp against sparse in-memory disk drivers."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


class DiskProfileTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('g++'), 'g++ is required')
    def test_disabled_and_enabled_native_disk_profiles(self):
        with tempfile.TemporaryDirectory(prefix='mimir-disk-profile-') as name:
            for enabled in (0, 1):
                with self.subTest(disk=enabled):
                    executable = Path(name) / f'disk-profile-{enabled}'
                    subprocess.run(['g++', '-std=c++17', '-O2', '-Wall', '-Wextra',
                                    f'-DBM_ENABLE_DISK={enabled}', str(HERE / 'disk_profile.cpp'),
                                    '-o', str(executable)], check=True, capture_output=True, text=True)
                    result = subprocess.run([str(executable)], check=True, capture_output=True,
                                            text=True, timeout=30)
                    expected = ['MIMIR_DISK_PROFILE_DISABLED_OK'] if enabled == 0 else [
                        'MIMIR_DISK_PROFILE_CLONE_OK', 'MIMIR_DISK_PROFILE_UNKNOWN_OK']
                    for marker in expected:
                        self.assertIn(marker, result.stdout)
                    print(result.stdout.strip())


if __name__ == '__main__':
    unittest.main()
