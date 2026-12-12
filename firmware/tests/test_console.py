#!/usr/bin/env python3
"""Exercise the same freestanding console linked into the board runtimes."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


class ConsoleTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which(os.environ.get("CXX", "g++")), "C++ compiler required")
    def test_native_syscall_partial_reads_and_keyboard(self):
        with tempfile.TemporaryDirectory(prefix="mimir-console-integration-") as name:
            console_object = Path(name) / "console.o"
            compiler = os.environ.get("CXX", "g++")
            flags = ["-std=c++17", "-O2", "-fno-exceptions", "-fno-rtti", "-fno-builtin",
                     "-fno-pie", "-no-pie", "-mgeneral-regs-only"]
            subprocess.run([compiler, *flags, "-ffreestanding", "-c",
                            str(HERE.parent / "runtime/console.cpp"), "-o", str(console_object)], check=True)
            for source, layout, network in (("console_syscall_test.cpp", 0, 0),
                                           ("console_syscall_test.cpp", 0, 1),
                                           ("console_keyboard_test.cpp", 0, 0),
                                           ("console_keyboard_test.cpp", 1, 0)):
                executable = Path(name) / (source + str(layout) + str(network))
                subprocess.run([compiler, *flags, f"-DBM_KEYBOARD_FR={layout}",
                                f"-DBM_ENABLE_NETWORK={network}", str(HERE / source),
                                str(console_object), "-o", str(executable)], check=True)
                subprocess.run([str(executable)], check=True)

    @unittest.skipUnless(shutil.which(os.environ.get("CXX", "g++")), "C++ compiler required")
    def test_native_console_and_framebuffer(self):
        with tempfile.TemporaryDirectory(prefix="mimir-console-") as name:
            executable = Path(name) / "console-test"
            console_object = Path(name) / "console.o"
            subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O2",
                            "-fno-exceptions", "-fno-rtti", "-ffreestanding", "-fno-builtin",
                            "-c", str(HERE.parent / "runtime/console.cpp"),
                            "-o", str(console_object)], check=True)
            subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O2",
                            str(HERE / "console_test.cpp"), str(console_object),
                            "-o", str(executable)], check=True)
            result = subprocess.run([str(executable)], check=True, text=True, capture_output=True)
            for marker in ("MIMIR_CONSOLE_LINE_EDITOR_OK", "MIMIR_CONSOLE_BOOT_MENU_OK",
                           "MIMIR_FRAMEBUFFER_CONSOLE_OK"):
                self.assertIn(marker, result.stdout)


if __name__ == "__main__":
    unittest.main()
