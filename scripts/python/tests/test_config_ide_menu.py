"""Exercise the real config.sh terminal menu without installing or compiling."""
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

ROOT = Path(__file__).resolve().parents[3]
IDE_TAGS = {
    "IDE_VSCODE": "vscode", "IDE_JETBRAINS": "jetbrains",
    "IDE_NEOVIM": "neovim", "IDE_EMACS": "emacs", "IDE_SUBLIME": "sublime",
}
IDE_FILES = {
    "vscode": ".vscode/tasks.json",
    "jetbrains": ".idea/libraries/Mimir_Lua.xml",
    "neovim": ".mimir/ide/neovim.lua",
    "emacs": ".mimir/ide/emacs.el",
    "sublime": "Mimir.sublime-project",
}


@unittest.skipIf(pty is None, "Terminal-menu tests require POSIX PTYs")
class ConfigureIdeMenuTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="mimir config IDE ")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.project = self.directory / "project"
        self.project.mkdir()
        self.build = self.directory / "build with spaces"
        self.log = self.directory / "calls.jsonl"
        (self.project / "CMakeLists.txt").write_text("# Test fixture; CMake is mocked.\n")
        for name in ["scripts/python/tools/configure_ide_workspace.py", "ide/lua/mimir-api.lua",
                     "ide/javascript/mimir.d.ts", "ide/rust/Cargo.toml", "ide/csharp/Mimir.csproj",
                     "ide/csharp/MimirApi.g.cs", "ide/rest/openapi.json", "ide/rest/mimir.http"]:
            destination = self.project / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, destination)
        bin_directory = self.directory / "bin"
        bin_directory.mkdir()
        mock = r'''
import json, os, sys
from pathlib import Path
name = Path(sys.argv[0]).name
arguments = sys.argv[1:]
with open(os.environ['MIMIR_CONFIG_TEST_CALLS'], 'a') as log:
    log.write(json.dumps([name, *arguments]) + '\n')
if name == 'whiptail':
    if '--checklist' in arguments:
        index = arguments.index('--checklist')
        rows = arguments[index + 5:]
        if len(rows) % 3:
            raise SystemExit('Malformed checklist entries')
        if os.environ.get('MIMIR_CONFIG_TEST_CANCEL') == 'checklist':
            raise SystemExit(1)
        selection = os.environ.get('MIMIR_CONFIG_TEST_SELECTION')
        selected = json.loads(selection) if selection is not None else [
            rows[index] for index in range(0, len(rows), 3) if rows[index + 2] == 'ON']
        sys.stderr.write(' '.join(json.dumps(tag) for tag in selected))
    elif '--menu' in arguments:
        prompt = arguments[arguments.index('--menu') + 1]
        stage, value = ('build', 'Release') if 'Build type' in prompt else ('viz', 'NONE')
        if os.environ.get('MIMIR_CONFIG_TEST_CANCEL') == stage:
            raise SystemExit(1)
        sys.stderr.write(value)
    else:
        raise SystemExit('Unexpected whiptail invocation')
elif name in ('sudo', 'apt-get'):
    raise SystemExit('A dependency installation must never run in this fixture')
else:
    print('mock tool 1.0')
'''
        for name in ["whiptail", "cmake", "c++", "lua", "pkg-config", "sudo", "apt-get",
                     "glslangValidator", "clinfo"]:
            executable = bin_directory / name
            executable.write_text("#!" + sys.executable + "\n" + mock)
            executable.chmod(0o755)
        self.environment = {
            **os.environ, "PATH": str(bin_directory) + os.pathsep + os.environ["PATH"],
            "WORKROOT": str(self.project), "BUILD_DIR": str(self.build),
            "MIMIR_CONFIG_TEST_CALLS": str(self.log), "SKIP_SYSTEM_DEPS": "1",
            "MIMIR_IDE": "all", "MIMIR_VIZ_BACKEND": "NONE", "RUSTICL_ENABLE": "",
        }
        for key in ["NON_INTERACTIVE", "MIMIR_CONFIG_TEST_SELECTION", "MIMIR_CONFIG_TEST_CANCEL"]:
            self.environment.pop(key, None)

    def run_config(self, *arguments, selection=None, cancel=None, terminal=True):
        environment = dict(self.environment)
        if selection is not None:
            environment["MIMIR_CONFIG_TEST_SELECTION"] = json.dumps(selection)
        if cancel is not None:
            environment["MIMIR_CONFIG_TEST_CANCEL"] = cancel
        command = ["bash", str(ROOT / "config.sh"), "--target", "native", "--arch", "host",
                   "--skip-system-deps", "--gui", "NONE", "--build-dir", str(self.build), *arguments]
        if not terminal:
            result = subprocess.run(command, env=environment, capture_output=True, text=True,
                                    timeout=15)
            return result.returncode, result.stdout + result.stderr

        master, slave = pty.openpty()
        process = subprocess.Popen(command, env=environment, stdin=slave, stdout=slave,
                                   stderr=slave)
        os.close(slave)
        output = bytearray()
        try:
            deadline = time.monotonic() + 15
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
                self.fail("config.sh terminal test timed out: " + output.decode(errors="replace"))
            return process.wait(timeout=3), output.decode(errors="replace")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=3)
            os.close(master)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def checklist(self):
        calls = [call for call in self.calls() if call[0] == "whiptail" and "--checklist" in call]
        self.assertEqual(len(calls), 1, self.calls())
        rows = calls[0][calls[0].index("--checklist") + 5:]
        return {rows[index]: (rows[index + 1], rows[index + 2])
                for index in range(0, len(rows), 3)}

    def configure_call(self):
        calls = [call for call in self.calls() if call[0] == "cmake" and "-S" in call]
        self.assertEqual(len(calls), 1, self.calls())
        self.assertEqual(calls[0][calls[0].index("-S") + 1], str(self.project))
        self.assertEqual(calls[0][calls[0].index("-B") + 1], str(self.build))
        self.assertFalse(any(argument.startswith("-DIDE_") for argument in calls[0]), calls[0])
        self.assertFalse(any(call[0] in ("sudo", "apt-get") for call in self.calls()))
        return calls[0]

    def assert_workspace(self, expected):
        manifest = json.loads((self.project / ".mimir/ide/workspace.json").read_text())
        self.assertEqual(manifest["editors"], sorted(expected))
        self.assertEqual(manifest["build_dir"], str(self.build))
        for editor, file in IDE_FILES.items():
            self.assertEqual((self.project / file).is_file(), editor in expected, file)

    def assert_no_workspace(self):
        for file in [*IDE_FILES.values(), ".mimir/ide/workspace.json", ".clangd", ".luarc.json", "jsconfig.json"]:
            self.assertFalse((self.project / file).exists(), file)

    def test_default_checklist_contains_all_five_ide_rows_checked(self):
        code, output = self.run_config()
        self.assertEqual(code, 0, output)
        rows = self.checklist()
        self.assertIn("ENABLE_SIMD", rows)
        self.assertEqual({tag for tag in rows if tag.startswith("IDE_")}, set(IDE_TAGS))
        for tag in IDE_TAGS:
            self.assertTrue(rows[tag][0], tag)
            self.assertEqual(rows[tag][1], "ON", tag)
        self.assert_workspace(set(IDE_TAGS.values()))
        self.assertIn("-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", self.configure_call())

    def test_cli_aliases_set_initial_checkboxes_and_keep_only_the_selected_editors(self):
        code, output = self.run_config("--ide", "code,clion,nvim")
        self.assertEqual(code, 0, output)
        rows = self.checklist()
        selected = {"vscode", "jetbrains", "neovim"}
        for tag, editor in IDE_TAGS.items():
            self.assertEqual(rows[tag][1], "ON" if editor in selected else "OFF", tag)
        self.assert_workspace(selected)
        self.configure_call()

    def test_checklist_selection_drives_real_workspace_helper_without_cmake_ide_options(self):
        code, output = self.run_config(selection=["ENABLE_AMP", "IDE_NEOVIM", "IDE_EMACS"])
        self.assertEqual(code, 0, output)
        self.assert_workspace({"neovim", "emacs"})
        arguments = self.configure_call()
        self.assertIn("-DENABLE_AMP=ON", arguments)
        self.assertIn("-DENABLE_SIMD=OFF", arguments)
        self.assertIn("-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", arguments)

    def test_none_starts_unchecked_and_does_not_create_ide_files(self):
        code, output = self.run_config("--ide", "none")
        self.assertEqual(code, 0, output)
        rows = self.checklist()
        for tag in IDE_TAGS:
            self.assertEqual(rows[tag][1], "OFF", tag)
        self.assert_no_workspace()
        self.assertNotIn("-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", self.configure_call())

    def test_an_editor_can_be_checked_after_initial_none(self):
        code, output = self.run_config("--ide", "none", selection=["ENABLE_AMP", "IDE_SUBLIME"])
        self.assertEqual(code, 0, output)
        self.assert_workspace({"sublime"})
        self.configure_call()

    def test_cancel_at_any_dialog_creates_no_workspace_and_never_configures(self):
        for stage in ["checklist", "build", "viz"]:
            with self.subTest(stage=stage):
                if self.log.exists():
                    self.log.unlink()
                code, output = self.run_config(cancel=stage)
                self.assertEqual(code, 0, output)
                dialogs = [call for call in self.calls() if call[0] == "whiptail"]
                self.assertEqual(len(dialogs), {"checklist": 1, "build": 2, "viz": 3}[stage],
                                 self.calls())
                self.assertFalse(any(call[0] == "cmake" for call in self.calls()), self.calls())
                self.assertFalse(any(call[0] in ("sudo", "apt-get") for call in self.calls()))
                self.assert_no_workspace()

    def test_non_interactive_flag_preserves_cli_selection_even_with_a_terminal(self):
        code, output = self.run_config("--non-interactive", "--ide", "code,clion")
        self.assertEqual(code, 0, output)
        self.assertFalse(any(call[0] == "whiptail" for call in self.calls()))
        self.assert_workspace({"vscode", "jetbrains"})
        self.assertIn("-DENABLE_SIMD=ON", self.configure_call())

    def test_piped_run_keeps_cli_behavior_without_opening_a_dialog(self):
        code, output = self.run_config("--ide", "nvim", terminal=False)
        self.assertEqual(code, 0, output)
        self.assertFalse(any(call[0] == "whiptail" for call in self.calls()))
        self.assert_workspace({"neovim"})
        self.configure_call()


if __name__ == "__main__":
    unittest.main()
