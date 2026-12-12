#!/usr/bin/env python3
"""Exercise the freestanding PCI enumerator without host port access."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


class PciTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"), "g++ required for native firmware fixture")
    def test_inventory_and_device_identification(self):
        with tempfile.TemporaryDirectory(prefix="mimir-pci-probe-") as name:
            directory = Path(name)
            obj, executable = directory / "pci.o", directory / "pci-probe"
            compiler = os.environ.get("CXX", "g++")
            subprocess.run([compiler, "-std=c++17", "-O2", "-ffreestanding", "-fno-exceptions",
                            "-fno-rtti", "-fno-stack-protector", "-fno-builtin", "-Wall", "-Wextra",
                            "-Werror", "-c", str(HERE.parent / "runtime/pci.cpp"), "-o", str(obj)], check=True)
            subprocess.run([compiler, "-std=c++17", "-O2", str(HERE / "pci_probe.cpp"),
                            str(obj), "-o", str(executable)], check=True)
            result = subprocess.run([str(executable)], check=True, text=True, capture_output=True)
            self.assertIn("MIMIR_PCI_INVENTORY_OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
