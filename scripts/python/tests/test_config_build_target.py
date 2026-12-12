"""Exercise config.sh build-target routing without compilers, installs or QEMU."""
import errno
import json
import os
from pathlib import Path
import select
import shlex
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

ROOT = Path(__file__).resolve().parents[3]


class ConfigureBuildTargetTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="mimir build target ")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.project = self.directory / "project with spaces"
        self.project.mkdir()
        self.build = self.directory / "build with spaces"
        self.bin = self.directory / "bin"
        self.bin.mkdir()
        self.log = self.directory / "calls.jsonl"
        self.sysroot = self.directory / "cross sysroot"
        self.sysroot.mkdir()
        (self.project / "CMakeLists.txt").write_text("# CMake is mocked in this fixture.\n")
        firmware = self.project / "firmware"
        firmware.mkdir()
        (firmware / "build.py").write_text(r"""
import json, os, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PROFILES = {arch: {'triple': arch + '-linux-gnu'} for arch in ('x86_64', 'aarch64', 'riscv64')}
def compiler(options, profile, suffix):
    name = profile['triple'] + '-' + suffix
    path = shutil.which(name)
    if path is None:
        raise RuntimeError('Missing cross compiler: ' + name)
    return path
def dependencies(options, profile, output, environment):
    with open(os.environ['MIMIR_CONFIG_TARGET_CALLS'], 'a') as log:
        log.write(json.dumps(['native-dependencies', profile['triple']]) + '\n')
    prefix = output / 'deps'
    (prefix / 'include').mkdir(parents=True, exist_ok=True)
    (prefix / 'lib').mkdir(exist_ok=True)
    for name in ('liblua5.3.a', 'libsqlite3.a'):
        (prefix / 'lib' / name).write_bytes(b'')
    return prefix
if __name__ == '__main__':
    with open(os.environ['MIMIR_CONFIG_TARGET_CALLS'], 'a') as log:
        log.write(json.dumps(['firmware', *sys.argv[1:]]) + '\n')
""")
        mock = r'''
import json, os, sys
from pathlib import Path
name = Path(sys.argv[0]).name
args = sys.argv[1:]
with open(os.environ['MIMIR_CONFIG_TARGET_CALLS'], 'a') as log:
    log.write(json.dumps([name, *args]) + '\n')
if name == 'whiptail':
    if '--checklist' in args:
        start = args.index('--checklist') + 5
        rows = args[start:]
        sys.stderr.write(' '.join(json.dumps(rows[i]) for i in range(0, len(rows), 3) if rows[i + 2] == 'ON'))
    elif '--menu' in args:
        start = args.index('--menu')
        prompt = args[start + 1]
        if 'Build type' in prompt:
            value = 'Release'
        elif 'Interface Viz' in prompt:
            value = 'NONE'
        else:
            if os.environ.get('MIMIR_CONFIG_TARGET_CANCEL') == '1':
                raise SystemExit(1)
            rows = args[start + 5:]
            wanted = os.environ.get('MIMIR_CONFIG_TARGET_MENU', 'native-host')
            value = wanted
            if wanted not in rows[::2]:
                raise SystemExit('Requested target tag missing from menu: ' + wanted + '\n' + repr(rows))
        sys.stderr.write(value)
    else:
        raise SystemExit('Unexpected whiptail invocation')
elif name == 'uname':
    print('Linux' if args == ['-s'] else 'x86_64' if args == ['-m'] else 'Linux fixture x86_64')
elif name in ('sudo', 'apt-get', 'qemu-system-x86_64', 'qemu-system-aarch64', 'qemu-system-riscv64'):
    raise SystemExit('This fixture must never install dependencies or launch QEMU')
elif '-print-sysroot' in args or '--print-sysroot' in args:
    print(os.environ['MIMIR_CONFIG_TARGET_SYSROOT'])
elif '-print-file-name=libm.a' in args:
    print(os.environ['MIMIR_CONFIG_TARGET_SYSROOT'] + '/lib/libm.a')
elif '-dumpmachine' in args:
    print('aarch64-linux-gnu' if name.startswith('aarch64') else 'riscv64-linux-gnu' if name.startswith('riscv64') else 'x86_64-linux-gnu')
else:
    print('mock tool 1.0')
'''
        for name in ("whiptail", "cmake", "c++", "gcc", "g++", "lua", "pkg-config", "uname",
                     "sudo", "apt-get", "glslangValidator", "clinfo",
                     "aarch64-linux-gnu-gcc", "aarch64-linux-gnu-g++",
                     "riscv64-linux-gnu-gcc", "riscv64-linux-gnu-g++",
                     "x86_64-linux-gnu-gcc", "x86_64-linux-gnu-g++",
                     "qemu-system-x86_64", "qemu-system-aarch64", "qemu-system-riscv64"):
            path = self.bin / name
            path.write_text("#!" + sys.executable + "\n" + mock)
            path.chmod(0o755)
        # The real shell helper invokes python3. Keep it on the interpreter
        # running this fixture instead of inheriting a vendor Python wrapper.
        python = self.bin / "python3"
        # A vendor Python launcher may locate its libraries relative to $0;
        # executing its original path preserves that contract through the mock PATH.
        python.write_text('#!/bin/sh\nexec ' + shlex.quote(sys.executable) + ' "$@"\n')
        python.chmod(0o755)
        self.environment = {
            **os.environ,
            "PATH": str(self.bin) + os.pathsep + os.environ.get("PATH", ""),
            "WORKROOT": str(self.project), "BUILD_DIR": str(self.build),
            "MIMIR_CONFIG_TARGET_CALLS": str(self.log),
            "MIMIR_CONFIG_TARGET_SYSROOT": str(self.sysroot),
            "SKIP_SYSTEM_DEPS": "1", "MIMIR_IDE": "none", "MIMIR_VIZ_BACKEND": "NONE",
            "RUSTICL_ENABLE": "", "TERM": "xterm-256color",
        }
        for key in ("NON_INTERACTIVE", "CXX", "CC", "MIMIR_CONFIG_TARGET_MENU", "MIMIR_CONFIG_TARGET_CANCEL"):
            self.environment.pop(key, None)

    def calls(self, kind=None):
        rows = [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []
        return [row for row in rows if row[0] == kind] if kind else rows

    def copy_config(self):
        script = self.project / "config.sh"
        shutil.copyfile(ROOT / "config.sh", script)
        # Shared helpers remain real; only external work is mocked.
        for source in (ROOT / "scripts/bash/tools").glob("*build*target*"):
            if source.is_file():
                target = self.project / "scripts/bash/tools" / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        native = ROOT / "firmware/native.py"
        if native.exists():
            shutil.copyfile(native, self.project / "firmware/native.py")
        return script

    def run_config(self, *args, terminal=False, selection=None, cancel=False, stdin=None,
                   text_menu=False):
        environment = dict(self.environment)
        if selection:
            environment["MIMIR_CONFIG_TARGET_MENU"] = selection
        if cancel:
            environment["MIMIR_CONFIG_TARGET_CANCEL"] = "1"
        if text_menu:
            shell_environment = self.directory / "bash-test-environment"
            shell_environment.write_text(
                'command() { if [[ "$1" == -v && "$2" == whiptail ]]; then return 1; fi; builtin command "$@"; }\n'
            )
            environment["BASH_ENV"] = str(shell_environment)
        command = ["bash", str(self.copy_config()), *args]
        if not terminal:
            result = subprocess.run(command, env=environment, text=True, capture_output=True,
                                    input=stdin, timeout=20)
            return result.returncode, result.stdout + result.stderr
        if pty is None:
            self.skipTest("Terminal menu needs a POSIX PTY")
        master, slave = pty.openpty()
        process = subprocess.Popen(command, env=environment, stdin=slave, stdout=slave, stderr=slave)
        os.close(slave)
        if stdin is not None:
            os.write(master, stdin.encode())
        output = bytearray()
        try:
            deadline = time.monotonic() + 20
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
                elif process.poll() is not None:
                    break
            else:
                self.fail("Target menu timed out: " + output.decode(errors="replace"))
            return process.wait(timeout=3), output.decode(errors="replace")
        finally:
            if process.poll() is None:
                process.kill(); process.wait(timeout=3)
            os.close(master)

    def assert_no_external_work(self):
        self.assertFalse(any(row[0] in ('sudo', 'apt-get') or row[0].startswith('qemu-') for row in self.calls()), self.calls())

    def assert_firmware(self, arch, protocol=None, board=None):
        rows = self.calls('firmware')
        self.assertEqual(len(rows), 1, self.calls())
        args = rows[0][1:]
        self.assertEqual(args[args.index('--arch') + 1], arch)
        self.assertIn('--build-only', args, 'config.sh must prepare firmware without launching a machine')
        if protocol:
            self.assertEqual(args[args.index('--firmware') + 1], protocol)
        if board:
            self.assertEqual(args[args.index('--board') + 1], board)
        self.assertFalse(self.calls('cmake'), self.calls())
        self.assert_no_external_work()
        return args

    def native_arguments(self):
        rows = [row for row in self.calls('cmake') if '-S' in row]
        self.assertEqual(len(rows), 1, self.calls())
        self.assertEqual(rows[0][rows[0].index('-S') + 1], str(self.project))
        self.assertEqual(rows[0][rows[0].index('-B') + 1], str(self.build))
        self.assertFalse(self.calls('firmware'))
        self.assert_no_external_work()
        return rows[0]

    def test_print_targets_is_read_only_and_describes_os_firmware_and_architectures(self):
        code, text = self.run_config('--print-targets')
        self.assertEqual(code, 0, text)
        for label in ('x86_64', 'aarch64', 'riscv64', 'BIOS', 'UEFI'):
            self.assertIn(label, text)
        self.assertIn('Pi 5', text)
        self.assertIn('compilation', text)
        self.assertFalse(self.calls('cmake'))
        self.assertFalse(self.calls('firmware'))
        self.assert_no_external_work()

    def test_non_interactive_native_host_preserves_existing_cmake_route(self):
        code, text = self.run_config('--target', 'native', '--arch', 'host', '--non-interactive',
                                     '--skip-system-deps', '--gui', 'NONE', '--no-ide')
        self.assertEqual(code, 0, text)
        self.native_arguments()
        self.assertFalse(self.calls('whiptail'))

    def test_explicit_bios_and_uefi_prepare_x86_firmware_without_qemu(self):
        for protocol in ('bios', 'uefi'):
            with self.subTest(protocol=protocol):
                if self.log.exists(): self.log.unlink()
                code, text = self.run_config('--target', protocol, '--arch', 'x86_64', '--non-interactive')
                self.assertEqual(code, 0, text)
                self.assert_firmware('x86_64', protocol=protocol)

    def test_baremetal_board_route_preserves_paths_with_spaces(self):
        code, text = self.run_config('--target', 'baremetal', '--arch', 'aarch64', '--board', 'rpi4',
                                     '--build-dir', str(self.build), '--toolchain-root', str(self.sysroot),
                                     '--non-interactive')
        self.assertEqual(code, 0, text)
        args = self.assert_firmware('aarch64', board='rpi4')
        self.assertEqual(args[args.index('--build-dir') + 1], str(self.build))
        self.assertEqual(args[args.index('--toolchain-root') + 1], str(self.sysroot))

    def test_hardware_profile_and_external_device_forward_literal_paths(self):
        profile = self.directory / 'hardware profiles' / 'target machine.json'
        device = '/dev/disk/by-id/usb-external drive'
        code, text = self.run_config('--target', 'uefi', '--arch', 'x86_64',
                                     '--hardware-profile', str(profile), '--write-device', device,
                                     '--non-interactive')
        self.assertEqual(code, 0, text)
        args = self.assert_firmware('x86_64', protocol='uefi')
        self.assertEqual(args[args.index('--hardware-profile') + 1], str(profile))
        self.assertEqual(args[args.index('--write-device') + 1], device)
        self.assertNotIn('--configure-hardware', args)
        self.assertFalse(self.calls('whiptail'))

    def test_hardware_and_device_options_are_rejected_for_native_target(self):
        for option, value in (('--hardware-profile', '/tmp/target profile.json'),
                              ('--write-device', '/dev/disk/by-id/usb-external drive')):
            with self.subTest(option=option):
                if self.log.exists(): self.log.unlink()
                code, text = self.run_config('--target', 'native', option, value,
                                             '--non-interactive', '--no-ide')
                self.assertNotEqual(code, 0, text)
                self.assertFalse(self.calls('firmware'))
                self.assertFalse(self.calls('cmake'))
                self.assert_no_external_work()

    def test_explicit_interactive_firmware_opens_hardware_questionnaire(self):
        code, text = self.run_config('--target', 'bios', '--arch', 'x86_64', terminal=True)
        self.assertEqual(code, 0, text)
        args = self.assert_firmware('x86_64', protocol='bios')
        self.assertIn('--configure-hardware', args)
        # The questionnaire belongs to firmware/build.py, mocked here; the
        # explicit target skips the initial platform selection in config.sh.
        self.assertFalse(self.calls('whiptail'))

    def test_existing_firmware_cli_preserves_payload_arguments(self):
        code, text = self.run_config('--firmware', 'aarch64', '--board', 'rpi4',
                                     '--build-only', '--', '--lua', '/guest/script with spaces.lua')
        self.assertEqual(code, 0, text)
        args = self.assert_firmware('aarch64', board='rpi4')
        self.assertEqual(args[-3:], ['--', '--lua', '/guest/script with spaces.lua'])

    def test_non_pc_protocol_is_rejected_before_external_work(self):
        for protocol in ('bios', 'uefi'):
            with self.subTest(protocol=protocol):
                if self.log.exists(): self.log.unlink()
                code, text = self.run_config('--target', protocol, '--arch', 'aarch64', '--non-interactive')
                self.assertNotEqual(code, 0, text)
                self.assertFalse(self.calls('firmware'))
                self.assertFalse(self.calls('cmake'))
                self.assert_no_external_work()

    def test_board_and_architecture_mismatch_is_rejected(self):
        code, text = self.run_config('--target', 'baremetal', '--arch', 'riscv64',
                                     '--board', 'rpi3', '--non-interactive')
        self.assertNotEqual(code, 0, text)
        self.assertFalse(self.calls('firmware'))
        self.assertFalse(self.calls('cmake'))
        self.assert_no_external_work()

    def test_invalid_architecture_is_rejected_before_external_work(self):
        code, text = self.run_config('--target', 'native', '--arch', 'mystery-cpu', '--non-interactive')
        self.assertNotEqual(code, 0, text)
        self.assertFalse(self.calls('firmware'))
        self.assertFalse(self.calls('cmake'))
        self.assert_no_external_work()

    def test_native_aarch64_cross_route_sets_target_compiler_and_processor(self):
        code, text = self.run_config('--target', 'native', '--arch', 'aarch64', '--non-interactive',
                                     '--skip-system-deps', '--gui', 'NONE', '--no-ide')
        self.assertEqual(code, 0, text)
        args = self.native_arguments()
        self.assertIn('-DCMAKE_SYSTEM_PROCESSOR=aarch64', args)
        toolchain_arg = next(arg for arg in args if arg.startswith('-DCMAKE_TOOLCHAIN_FILE='))
        toolchain = Path(toolchain_arg.split('=', 1)[1]).read_text()
        self.assertIn('set(CMAKE_SYSTEM_NAME Linux)', toolchain)
        self.assertIn('set(CMAKE_SYSTEM_PROCESSOR aarch64)', toolchain)
        self.assertIn(str(self.bin / 'aarch64-linux-gnu-g++'), toolchain)
        self.assertTrue(self.calls('native-dependencies'), self.calls())
        self.assertIn('-DMIMIR_BUILD_FIRMWARE=OFF', args)

    def test_ide_only_skips_build_target_selection(self):
        code, text = self.run_config('--ide-only', '--no-ide', terminal=True)
        self.assertEqual(code, 0, text)
        self.assertFalse(self.calls('whiptail'))
        self.assertFalse(self.calls('firmware'))
        self.assertFalse(self.calls('cmake'))
        self.assert_no_external_work()

    def test_cancel_target_dialog_does_not_install_build_or_write_workspace(self):
        code, text = self.run_config(terminal=True, cancel=True)
        self.assertEqual(code, 0, text)
        self.assertFalse(self.calls('firmware'))
        self.assertFalse(self.calls('cmake'))
        self.assertFalse((self.project / '.mimir').exists())
        self.assert_no_external_work()

    def test_terminal_uefi_selection_dispatches_before_native_feature_dialogs(self):
        code, text = self.run_config(terminal=True, selection='uefi-x86_64')
        self.assertEqual(code, 0, text)
        args = self.assert_firmware('x86_64', protocol='uefi')
        self.assertIn('--configure-hardware', args)
        self.assertEqual(len(self.calls('whiptail')), 1, self.calls())

    def test_text_selection_table_can_cancel_without_dependency_work(self):
        code, text = self.run_config(terminal=True, text_menu=True, stdin='q\n')
        self.assertEqual(code, 0, text)
        self.assertIn('UEFI', text)
        self.assertIn('aarch64', text)
        self.assertFalse(self.calls('firmware'))
        self.assertFalse(self.calls('cmake'))
        self.assert_no_external_work()

    def test_text_table_reprompts_invalid_selection_without_building(self):
        code, text = self.run_config(terminal=True, text_menu=True, stdin='99\nq\n')
        self.assertEqual(code, 0, text)
        self.assertIn('[error]', text)
        self.assertFalse(self.calls('firmware'))
        self.assertFalse(self.calls('cmake'))
        self.assert_no_external_work()

    def test_text_selection_table_can_choose_uefi(self):
        code, text = self.run_config(terminal=True, text_menu=True, stdin='6\n')
        self.assertEqual(code, 0, text)
        args = self.assert_firmware('x86_64', protocol='uefi')
        self.assertIn('--configure-hardware', args)
        self.assertFalse(self.calls('whiptail'))


if __name__ == '__main__':
    unittest.main()
