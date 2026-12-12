#!/usr/bin/env python3
"""Exercise profile-to-build integration without running compilers or devices."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

FIRMWARE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FIRMWARE))
from hardware import resolve_profile
import x86

spec = importlib.util.spec_from_file_location("firmware_build_hardware", FIRMWARE / "build.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)
arcade_spec = importlib.util.spec_from_file_location(
    "arcade_build_hardware", FIRMWARE.parent / "examples/arcade/baremetal/build.py")
arcade_build = importlib.util.module_from_spec(arcade_spec)
arcade_spec.loader.exec_module(arcade_build)


def archive_entries(path):
    contents = path.read_bytes()
    offset, entries = 0, {}
    while offset < len(contents):
        path_size, data_size = struct.unpack_from("<II", contents, offset)
        offset += 8
        name = contents[offset:offset + path_size].decode()
        offset += path_size
        entries[name] = contents[offset:offset + data_size]
        offset += data_size
    return entries


class BuildHardwareTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="mimir-build-hardware-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.out = self.root / "out"
        self.profile_file = self.root / "hardware.json"
        # A minimal matching ELF header suffices because the external readelf
        # calls are mocked. No checked-in native executable is copied or run.
        header = bytearray(64)
        header[:6] = b"\x7fELF\x02\x01"
        struct.pack_into("<HH", header, 16, 2, 62)
        self.payload = self.root / "mimir.elf"
        self.payload.write_bytes(header)

    def invoke_main(self, request):
        self.profile_file.write_text(json.dumps(request))
        arguments = ["build.py", "--arch", "x86_64", "--build-dir", str(self.out),
                     "--hardware-profile", str(self.profile_file), "--non-interactive", "--build-only"]
        artifacts = {"bios": str(self.out / "mimir-bios.bin"),
                     "uefi": str(self.out / "efi/EFI/BOOT/BOOTX64.EFI"),
                     "storage": str(self.out / "mimir-storage.img")}
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", arguments))
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(redirect_stderr(io.StringIO()))
            native = stack.enter_context(patch.object(build, "native_payload", return_value=self.payload))
            pc = stack.enter_context(patch.object(x86, "build_x86", return_value=artifacts))
            arcade = stack.enter_context(patch.object(build, "build_arcade", return_value=artifacts))
            external = stack.enter_context(patch.object(build.subprocess, "check_output", return_value=""))
            run = stack.enter_context(patch.object(build, "run"))
            build.main()
        return native, pc, arcade, external, run

    def test_native_cmake_receives_simd_choice(self):
        native_binary = self.out / "native/bin/mimir_static"
        native_binary.parent.mkdir(parents=True)
        native_binary.write_bytes(self.payload.read_bytes())
        hardware = resolve_profile({"cpu_simd": False}, "x86_64", "pc")
        opt = SimpleNamespace(arch="x86_64", board="pc", payload=None, hardware=hardware, jobs=2)
        with patch.object(build, "run") as run:
            result = build._native_payload(opt, build.PROFILES["x86_64"], self.out, {})
        configure = run.call_args_list[0].args[0]
        self.assertIn("-DENABLE_SIMD=OFF", configure)
        self.assertNotIn("-DENABLE_SIMD=ON", configure)
        for api in ("VULKAN", "OPENCL", "CUDA", "ROCM"):
            self.assertIn("-DENABLE_" + api + "=OFF", configure)
        self.assertEqual(result.read_bytes(), self.payload.read_bytes())

    def test_pc_profile_reaches_runtime_archive_and_qemu(self):
        native, pc, arcade, _, run = self.invoke_main(
            {"storage": "none", "cpu_simd": False, "ram_mib": 4096, "input": "none"}
        )
        native.assert_called_once()
        self.assertIn("BM_ENABLE_DISK=0", pc.call_args.kwargs["runtime_defines"])
        self.assertIn("BM_INPUT_PS2=0", pc.call_args.kwargs["runtime_defines"])
        self.assertIn("BM_INPUT_UEFI=0", pc.call_args.kwargs["runtime_defines"])
        arcade.assert_not_called()
        run.assert_not_called()
        manifest = json.loads((self.out / "manifest.json").read_text())
        qemu = manifest["qemu"]
        self.assertEqual(qemu[qemu.index("-m") + 1], "4096")
        self.assertFalse(manifest["persistent_storage"])
        smoke = archive_entries(self.out / "assets.img")["/firmware/smoke.lua"]
        self.assertIn(b"/tmp/mimir/checkpoint", smoke)
        self.assertIn(b"volatile_checkpoint", smoke)
        self.assertNotIn(b"durable_checkpoint", smoke)

    def test_arcade_workload_skips_mimir_compilation(self):
        native, pc, arcade, external, run = self.invoke_main(
            {"workload": "arcade", "interface": "gui", "ram_mib": 8192}
        )
        native.assert_not_called()
        pc.assert_not_called()
        external.assert_not_called()
        run.assert_not_called()
        arcade.assert_called_once()
        options, destination = arcade.call_args.args
        self.assertEqual(destination, self.out)
        self.assertEqual(options.hardware["ram_mib"], 8192)
        self.assertEqual(options.hardware["interface"], "gui")

    def test_both_workload_keeps_distinct_outputs(self):
        native, pc, arcade, _, _ = self.invoke_main({"workload": "both", "interface": "gui"})
        native.assert_called_once()
        pc.assert_called_once()
        arcade.assert_called_once()
        self.assertEqual(arcade.call_args.args[1], self.out / "arcade")
        self.assertTrue((self.out / "manifest.json").is_file())
        self.assertEqual(json.loads((self.out / "hardware.json").read_text())["workload"], "both")

    def test_arcade_profile_is_forwarded_to_real_example_builder(self):
        hardware = resolve_profile({"workload": "both", "interface": "gui", "cpu_simd": False},
                                   "x86_64", "pc", "uefi")
        opt = SimpleNamespace(hardware=hardware, firmware="uefi")
        expected = {"bios": "arcade-bios.bin", "uefi": "BOOTX64.EFI"}

        def fake_build(command, env=None, cwd=None):
            # Simulate the external example builder's public manifest, leaving
            # profile serialization and argument construction unmocked.
            directory = Path(command[command.index("--build-dir") + 1])
            (directory / "manifest.json").write_text(json.dumps(expected))

        with patch.object(build, "run", side_effect=fake_build) as run:
            result = build.build_arcade(opt, self.out / "arcade")
        command = run.call_args.args[0]
        self.assertEqual(Path(command[1]), build.ROOT / "examples/arcade/baremetal/build.py")
        self.assertEqual(command[command.index("--firmware") + 1], "uefi")
        path = Path(command[command.index("--hardware-profile") + 1])
        self.assertEqual(json.loads(path.read_text())["cpu_simd"], False)
        self.assertIn("--build-only", command)
        self.assertEqual(result, expected)

    def test_unsupported_gpu_fails_before_tools_or_build_directory(self):
        self.profile_file.write_text(json.dumps({"gpu": "nvidia", "gpu_apis": ["cuda"]}))
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", ["build.py", "--hardware-profile", str(self.profile_file),
                                                           "--build-dir", str(self.out), "--build-only"]))
            stderr = stack.enter_context(redirect_stderr(io.StringIO()))
            native = stack.enter_context(patch.object(build, "native_payload"))
            run = stack.enter_context(patch.object(build, "run"))
            external = stack.enter_context(patch.object(build.subprocess, "check_output"))
            with self.assertRaises(SystemExit) as stopped:
                build.main()
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn("bibliothèques statiques", stderr.getvalue())
        native.assert_not_called()
        run.assert_not_called()
        external.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_arcade_main_applies_serial_and_gui_hardware(self):
        for interface in ("serial", "gui"):
            with self.subTest(interface=interface):
                destination = self.out / interface
                self.profile_file.write_text(json.dumps({
                    "workload": "arcade", "interface": interface, "cpu_simd": False,
                    "input": "none", "storage": "none", "ram_mib": 4096,
                }))

                def fake_command(*command, **kwargs):
                    # Preserve the builder's real argument construction and
                    # packaging. Only external tools' minimal outputs are fake.
                    if command[:2] == ("cmake", "--build"):
                        payload = Path(command[2]) / "bin/mimir_arcade"
                        payload.parent.mkdir(parents=True, exist_ok=True)
                        payload.write_bytes(self.payload.read_bytes())
                    elif "-o" in command:
                        output = Path(command[command.index("-o") + 1])
                        output.parent.mkdir(parents=True, exist_ok=True)
                        output.write_bytes(b"mock compiled output".ljust(512, b"\0"))
                    elif command[0] == "objcopy":
                        Path(command[-1]).write_bytes(b"mock flat kernel")

                with ExitStack() as stack:
                    stack.enter_context(patch.object(sys, "argv", [
                        "arcade-build.py", "--firmware", "bios", "--build-dir", str(destination),
                        "--hardware-profile", str(self.profile_file), "--", "--self-test",
                    ]))
                    stack.enter_context(patch.dict(arcade_build.os.environ, {"MIMIR_ARCADE_QEMU_DISPLAY": "gtk"}))
                    stack.enter_context(redirect_stdout(io.StringIO()))
                    stack.enter_context(patch.object(arcade_build.shutil, "which", side_effect=lambda name: "/mock/" + name))
                    stack.enter_context(patch.object(arcade_build.subprocess, "check_output", return_value="00100000 T _start\n"))
                    commands = stack.enter_context(patch.object(arcade_build, "run", side_effect=fake_command))
                    emulator = stack.enter_context(patch.object(arcade_build.subprocess, "run", return_value=SimpleNamespace(returncode=1)))
                    arcade_build.main()
                configure = commands.call_args_list[0].args
                self.assertIn("-DENABLE_SIMD=OFF", configure)
                self.assertIn("-DMIMIR_ARCADE_HEADLESS=" + ("ON" if interface == "serial" else "OFF"), configure)
                self.assertIn("-DMIMIR_ARCADE_SOFTWARE_VIDEO=" + ("OFF" if interface == "serial" else "ON"), configure)
                linker_settings = [argument for argument in configure if isinstance(argument, str)
                                   and argument.startswith("-DCMAKE_EXE_LINKER_FLAGS=")]
                self.assertTrue(any("0x2000000" in argument for argument in linker_settings), linker_settings)
                runtime_commands = [call.args for call in commands.call_args_list if call.args[0] == "g++"]
                self.assertTrue(runtime_commands)
                for command in runtime_commands:
                    self.assertIn("-DBM_ENABLE_DISK=0", command)
                    self.assertIn("-DBM_INPUT_PS2=0", command)
                    self.assertIn("-DBM_INPUT_UEFI=0", command)
                emulator.assert_called_once()
                qemu = emulator.call_args.args[0]
                self.assertEqual(qemu[qemu.index("-m") + 1], "4096")
                self.assertEqual(qemu[qemu.index("-display") + 1], "none" if interface == "serial" else "gtk")
                manifest = json.loads((destination / "manifest.json").read_text())
                self.assertEqual(manifest["configured_ram_mib"], 4096)
                self.assertEqual(manifest["hardware_profile"]["capabilities"]["gui"], interface == "gui")
                self.assertEqual(Path(manifest["payload"]).read_bytes(), self.payload.read_bytes())


if __name__ == "__main__":
    unittest.main()
