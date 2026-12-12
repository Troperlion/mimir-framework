#!/usr/bin/env python3
"""Hardware requests follow runtime capabilities, never the build host."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hardware import default_profile, load_profile, resolve_profile


class HardwareProfileTests(unittest.TestCase):
    def test_board_storage_matrix(self):
        for arch, board, disk in (
            ("x86_64", "pc", "ata"), ("aarch64", "virt", "virtio"),
            ("riscv64", "virt", "virtio"), ("aarch64", "rpi3", "sd"),
            ("aarch64", "rpi4", "sd"), ("aarch64", "rpi5", "none"),
        ):
            with self.subTest(arch=arch, board=board):
                profile = resolve_profile({}, arch, board)
                self.assertEqual(profile["capabilities"]["storage"], disk)
                self.assertIn("BM_ENABLE_DISK=" + str(int(disk != "none")), profile["runtime_defines"])
                self.assertEqual(profile["capabilities"]["execution_threads"], 1)

    def test_disable_storage_and_simd(self):
        profile = resolve_profile({"storage": "none", "cpu_simd": False}, "x86_64", "pc")
        self.assertIn("-DENABLE_SIMD=OFF", profile["cmake_args"])
        self.assertFalse(profile["capabilities"]["persistent_storage"])
        self.assertIn("BM_ENABLE_DISK=0", profile["runtime_defines"])

    def test_gpu_presence_does_not_invent_drivers(self):
        profile = resolve_profile({"gpu": "nvidia", "network": "ethernet+wifi"}, "x86_64", "pc")
        for api in ("VULKAN", "OPENCL", "CUDA", "ROCM"):
            self.assertIn("-DENABLE_" + api + "=OFF", profile["cmake_args"])
        self.assertFalse(profile["capabilities"]["network"])
        self.assertTrue(any("aucun accès distant" in message for message in profile["warnings"]))
        for api in ("vulkan", "opencl", "cuda", "rocm"):
            with self.subTest(api=api), self.assertRaisesRegex(ValueError, "bibliothèques statiques"):
                resolve_profile({"gpu_apis": [api]}, "x86_64", "pc")

    def test_gui_and_inputs_support_mimir_pc_and_arcade(self):
        profile = resolve_profile({"interface": "gui", "input": "ps2"}, "x86_64", "pc")
        self.assertTrue(profile["capabilities"]["gui"])
        self.assertEqual(profile["capabilities"]["gui_renderer"], "software_framebuffer")
        self.assertIn("BM_ENABLE_FRAMEBUFFER_CONSOLE=1", profile["runtime_defines"])
        self.assertIn("BM_INPUT_PS2=1", profile["runtime_defines"])
        self.assertIn("BM_INPUT_UEFI=0", profile["runtime_defines"])
        with self.assertRaisesRegex(ValueError, "PC x86_64"):
            resolve_profile({"interface": "gui"}, "aarch64", "rpi4")
        with self.assertRaisesRegex(ValueError, "PC x86_64"):
            resolve_profile({"workload": "arcade", "interface": "gui"}, "aarch64", "rpi4")
        profile = resolve_profile({"workload": "both", "interface": "gui", "input": "uefi"}, "x86_64", "pc", "uefi")
        self.assertEqual(profile["capabilities"]["gui_renderer"], "software_framebuffer")
        self.assertIn("uefi_usb_hid", profile["capabilities"]["input_drivers"])
        self.assertTrue(profile["capabilities"]["interactive_serial_input"])

    def test_tui_and_interactive_uart_on_all_architectures(self):
        for arch, board in (("x86_64", "pc"), ("aarch64", "virt"), ("aarch64", "rpi4"), ("riscv64", "virt")):
            with self.subTest(arch=arch, board=board):
                profile = resolve_profile({"interface": "tui"}, arch, board)
                self.assertTrue(profile["capabilities"]["tui"])
                self.assertTrue(profile["capabilities"]["interactive_serial_input"])
                self.assertFalse(profile["capabilities"]["gui"])
                self.assertIn("BM_ENABLE_TUI=1", profile["runtime_defines"])
                self.assertIn("BM_ENABLE_CONSOLE=1", profile["runtime_defines"])

    def test_network_requires_explicit_driver_and_valid_target_ip(self):
        profile = resolve_profile({"network": "ethernet", "network_driver": "e1000", "network_ip": "192.168.10.8"},
                                  "x86_64", "pc")
        self.assertTrue(profile["capabilities"]["network"])
        self.assertEqual(profile["capabilities"]["network_protocols"], ["arp", "ipv4", "icmp", "udp_console"])
        self.assertIn("BM_ENABLE_NETWORK=1", profile["runtime_defines"])
        self.assertIn("BM_NET_IPV4=0xc0a80a08", profile["runtime_defines"])
        for ip in ("not-an-ip", "::1", "127.0.0.1", "0.0.0.0", "224.0.0.1", "255.255.255.255"):
            with self.subTest(ip=ip), self.assertRaises(ValueError):
                resolve_profile({"network_driver": "e1000", "network_ip": ip}, "x86_64", "pc")
        with self.assertRaisesRegex(ValueError, "PC x86_64"):
            resolve_profile({"network_driver": "e1000"}, "aarch64", "virt")

    def test_unsupported_runtime_choices_rejected(self):
        for request in (
            {"storage": "nvme"}, {"storage": "usb"},
            {"storage": "virtio"}, {"input": "uefi", "workload": "arcade"},
        ):
            with self.subTest(request=request), self.assertRaises(ValueError):
                resolve_profile(request, "x86_64", "pc")

    def test_schema_types_and_target_identity(self):
        for request in (
            [], {"schema": True}, {"schema": 2}, {"ram_mib": True}, {"ram_mib": 2048.0},
            {"ram_mib": 1024}, {"cpu_simd": "OFF"}, {"architecture": "aarch64"},
            {"board": "rpi4"}, {"firmware": "uefi"}, {"enable_cuda": True},
            {"gpu_apis": "cuda"}, {"gpu_apis": [1]}, {"gpu_apis": ["metal"]},
            {"deployment_device": "/dev/sdx\n"}, {"deployment_device": "relative"},
        ):
            with self.subTest(request=request), self.assertRaises(ValueError):
                resolve_profile(request, "x86_64", "pc")

    def test_json_round_trip_recomputes_generated_arguments(self):
        profile = resolve_profile({"cpu_simd": False, "deployment_device": "/dev/disk/by-id/external"}, "x86_64", "pc")
        profile["cmake_args"] = ["-DENABLE_CUDA=ON", "-DCMAKE_CXX_FLAGS=malicious"]
        profile["runtime_defines"] = ["BM_ENABLE_DISK=1"]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "hardware.json"
            path.write_text(json.dumps(profile))
            loaded = load_profile(path, "x86_64", "pc")
            self.assertIn("-DENABLE_SIMD=OFF", loaded["cmake_args"])
            self.assertNotIn("-DENABLE_CUDA=ON", loaded["cmake_args"])
            self.assertEqual(loaded["deployment_device"], "/dev/disk/by-id/external")
            path.write_text("{broken")
            with self.assertRaisesRegex(ValueError, "illisible"):
                load_profile(path, "x86_64", "pc")

    def test_defaults_are_independent(self):
        profile = default_profile("aarch64", "rpi4")
        profile["gpu_apis"].append("cuda")
        self.assertEqual(default_profile("aarch64", "rpi4")["gpu_apis"], [])
        with self.assertRaises(ValueError):
            default_profile("riscv64", "rpi4")


if __name__ == "__main__":
    unittest.main()
