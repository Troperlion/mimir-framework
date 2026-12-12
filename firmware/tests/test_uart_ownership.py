#!/usr/bin/env python3
"""Exercise native COM1 firmware-driver ownership without physical I/O."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


@unittest.skipUnless(shutil.which('g++'), 'C++ compiler required')
class UartOwnershipTests(unittest.TestCase):
    def test_com1_controller_only_and_failure_handling(self):
        with tempfile.TemporaryDirectory(prefix='mimir-uart-ownership-') as name:
            probe = Path(name) / 'probe'
            subprocess.run(['g++', '-std=c++17', '-O2', '-DBM_ENABLE_CONSOLE=1',
                            '-fno-pie', '-no-pie', '-Wall', '-Wextra',
                            str(HERE / 'uart_ownership.cpp'), '-o', str(probe)], check=True)
            result = subprocess.run([str(probe)], capture_output=True, text=True, check=True)
            self.assertIn('MIMIR_UEFI_UART_OWNERSHIP_OK', result.stdout)


if __name__ == '__main__':
    unittest.main()
