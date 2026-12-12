"""Exercise both hardware questionnaires without compilers or physical devices."""

import errno
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

try:
    import pty
except ImportError:
    pty = None

HERE = Path(__file__).resolve().parents[1]


class HardwareQuestionnaireTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="mimir hardware menu ")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.output = self.directory / "target profile.json"

    def run_text(self, answers, arch="x86_64", board="pc", firmware="bios"):
        return subprocess.run(
            [sys.executable, str(HERE / "configure.py"), "--text", "--arch", arch,
             "--board", board, "--firmware", firmware, "--output", str(self.output)],
            input="\n".join(answers) + "\n", text=True, capture_output=True, timeout=10,
        )

    def test_text_default_build_does_not_select_deployment(self):
        result = self.run_text([""] * 9)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        profile = json.loads(self.output.read_text())
        self.assertEqual(profile["workload"], "mimir")
        self.assertEqual(profile["interface"], "serial")
        self.assertEqual(profile["deployment_device"], "")
        self.assertEqual(profile["gpu_apis"], [])
        self.assertIn("Vulkan/OpenCL/CUDA/ROCm", result.stdout)

    def test_text_records_external_target_and_retries_missing_static_driver(self):
        result = self.run_text([
            "both", "bad RAM", "4096", "scalar", "gui", "none", "auto", "nvidia",
            "cuda", "/missing/developer-cuda.a", "cpu", "ethernet", "none", "/dev/disk/by-id/usb-example disk",
        ], firmware="uefi")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        profile = json.loads(self.output.read_text())
        self.assertEqual(profile["workload"], "both")
        self.assertEqual(profile["ram_mib"], 4096)
        self.assertFalse(profile["cpu_simd"])
        self.assertEqual(profile["interface"], "gui")
        self.assertEqual(profile["gpu"], "nvidia")
        self.assertEqual(profile["gpu_apis"], [])
        self.assertEqual(profile["network"], "ethernet")
        self.assertEqual(profile["storage"], "none")
        self.assertEqual(profile["deployment_device"], "/dev/disk/by-id/usb-example disk")
        self.assertIn("Archive statique absolue introuvable", result.stdout)
        self.assertEqual(profile["network_driver"], "none")

    def test_text_retries_unavailable_gui_and_storage(self):
        result = self.run_text([
            "", "", "gui", "tui", "nvme", "auto", "none", "none", "",
        ], arch="aarch64", board="virt")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        profile = json.loads(self.output.read_text())
        self.assertEqual(profile["interface"], "tui")
        self.assertTrue(profile["capabilities"]["interactive_serial_input"])
        self.assertEqual(profile["workload"], "mimir")
        self.assertEqual(profile["storage"], "auto")

    def test_text_explicit_native_network_driver_and_static_ip(self):
        result = self.run_text([
            "mimir", "2048", "simd", "tui", "auto", "ps2", "none", "ethernet+wifi",
            "e1000", "bad IP", "192.168.10.8", "",
        ])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        profile = json.loads(self.output.read_text())
        self.assertEqual(profile["network_driver"], "e1000")
        self.assertEqual(profile["network_ip"], "192.168.10.8")
        self.assertEqual(profile["gpu_apis"], [])
        self.assertTrue(profile["capabilities"]["network"])
        self.assertIn("BM_ENABLE_NETWORK=1", profile["runtime_defines"])
        self.assertIn("network_ip doit", result.stdout)
        self.assertIn("sans authentification", result.stdout)

    def test_cancel_and_eof_never_save_partial_profile(self):
        for answers in (["q"], []):
            result = self.run_text(answers)
            self.assertEqual(result.returncode, 130, result.stdout + result.stderr)
            self.assertFalse(self.output.exists())

    def test_whiptail_uses_defaults_and_optional_inputbox_without_write(self):
        bin_directory = self.directory / "bin"
        bin_directory.mkdir()
        log = self.directory / "dialogs.jsonl"
        mock = bin_directory / "whiptail"
        mock.write_text("#!" + sys.executable + "\n" + r'''
import json, os, sys
args = sys.argv[1:]
with open(os.environ['QUESTIONNAIRE_CALLS'], 'a') as output:
    output.write(json.dumps(args) + '\n')
if '--menu' in args:
    os.write(int(args[args.index('--output-fd') + 1]), args[args.index('--default-item') + 1].encode())
elif '--inputbox' in args:
    os.write(int(args[args.index('--output-fd') + 1]), args[-1].encode())
elif '--msgbox' not in args:
    raise SystemExit('Unknown dialogue')
''')
        mock.chmod(0o755)
        environment = {**os.environ, "PATH": str(bin_directory) + os.pathsep + os.environ.get("PATH", ""),
                       "TERM": "xterm-256color", "QUESTIONNAIRE_CALLS": str(log)}
        result = subprocess.run(
            [sys.executable, str(HERE / "configure.py"), "--arch", "x86_64", "--board", "pc",
             "--firmware", "uefi", "--output", str(self.output)],
            env=environment, text=True, capture_output=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        profile = json.loads(self.output.read_text())
        self.assertEqual(profile["deployment_device"], "")
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertTrue(any("--inputbox" in row and "OPTIONNEL" in " ".join(row) for row in calls))
        self.assertTrue(any("--menu" in row and "Matériel réseau" in " ".join(row) for row in calls))
        self.assertEqual({path.name for path in self.directory.iterdir()},
                         {"bin", "target profile.json", "dialogs.jsonl"})

    @unittest.skipUnless(pty is not None and shutil.which("whiptail"), "Real whiptail and POSIX PTY required")
    def test_real_whiptail_answer_excludes_terminal_screen_sequences(self):
        import fcntl
        import struct
        import termios

        code = (
            "import sys; sys.path.insert(0, " + repr(str(HERE)) + "); "
            "from configure import Menu; "
            "answer = Menu().choice('Choix PTY', [('a', 'Carte A'), ('b', 'Carte B')], 'b'); "
            "print('RESULT=' + repr(answer))"
        )
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 120, 0, 0))
        process = subprocess.Popen([sys.executable, "-c", code], stdin=slave, stdout=slave, stderr=slave,
                                   env={**os.environ, "TERM": "xterm-256color"})
        os.close(slave)
        output = bytearray()
        entered = False
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if select.select([master], [], [], .1)[0]:
                    try:
                        chunk = os.read(master, 65536)
                    except OSError as error:
                        if error.errno == errno.EIO:
                            break
                        raise
                    if not chunk:
                        break
                    output.extend(chunk)
                    if not entered and b"Choix PTY" in output:
                        os.write(master, b"\r")
                        entered = True
                elif process.poll() is not None:
                    break
            else:
                self.fail("Real whiptail PTY did not complete")
            self.assertEqual(process.wait(timeout=2), 0, output.decode(errors="replace"))
            self.assertTrue(entered, output.decode(errors="replace"))
            self.assertIn(b"RESULT='b'", output)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=2)
            os.close(master)


if __name__ == "__main__":
    unittest.main()
