"""Check build-time deployment decisions with all device I/O mocked."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import shlex
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("mimir_firmware_builder", HERE / "build.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class DeploymentFlowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="mimir deployment flow ")
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name)
        self.device = "/dev/disk/by-id/usb-external drive"
        self.bios = self.out / "mimir-bios.bin"
        self.efi = self.out / "efi/EFI/BOOT/BOOTX64.EFI"
        self.uefi_image = self.out / "mimir-uefi.img"
        self.artifacts = {"bios": str(self.bios), "uefi": str(self.efi)}

    def invoke(self, *, device=None, firmware="bios", non_interactive=False,
               tty=True, confirmation="", inspect_error=None):
        options = SimpleNamespace(hardware={"deployment_device": self.device if device is None else device},
                                  firmware=firmware, non_interactive=non_interactive)
        events = []

        def inspect(image, target):
            events.append("inspect")
            self.assertTrue((self.out / "deployment.json").is_file())
            if inspect_error:
                raise inspect_error
            return {"device": target, "image": str(image), "capacity_bytes": 1024 ** 3}

        def write(image, target, answer):
            events.append("write")
            self.assertEqual(events, ["inspect", "write"])
            return {"device": target, "image": str(image), "status": "written"}

        output = io.StringIO()
        with patch("deploy.inspect_target", side_effect=inspect) as inspector, \
             patch("deploy.write_image", side_effect=write) as writer, \
             patch("image.deployable_uefi", return_value=self.uefi_image) as package, \
             patch.object(builder.sys, "stdin", SimpleNamespace(isatty=lambda: tty)), \
             patch("builtins.input", return_value=confirmation) as prompt, redirect_stdout(output):
            builder.finish_deployment(options, self.out, self.artifacts)
        return SimpleNamespace(inspect=inspector, write=writer, package=package, prompt=prompt,
                               output=output.getvalue(), events=events)

    def test_empty_device_does_not_inspect_package_prompt_or_write(self):
        result = self.invoke(device="", firmware="uefi")
        result.inspect.assert_not_called()
        result.write.assert_not_called()
        result.package.assert_not_called()
        result.prompt.assert_not_called()
        self.assertFalse((self.out / "deployment.json").exists())
        self.assertEqual(result.output, "")

    def test_non_interactive_never_writes_even_when_attached_to_terminal(self):
        result = self.invoke(non_interactive=True, tty=True, confirmation=self.device)
        result.inspect.assert_called_once_with(self.bios, self.device)
        result.prompt.assert_not_called()
        result.write.assert_not_called()
        plan = json.loads((self.out / "deployment.json").read_text())
        self.assertEqual(plan, {"image": str(self.bios), "device": self.device,
                                "status": "awaiting_confirmation"})
        command = shlex.split(result.output.strip().splitlines()[-1])
        self.assertEqual(command[1:3], [str(HERE / "deploy.py"), "--image"])
        self.assertEqual(command[command.index("--image") + 1], str(self.bios))
        self.assertEqual(command[command.index("--device") + 1], self.device)
        self.assertEqual(command[command.index("--confirm-device") + 1], self.device)
        self.assertIn("--write", command)
        self.assertIn("Aucune écriture effectuée", result.output)

    def test_missing_terminal_never_prompts_or_writes(self):
        result = self.invoke(tty=False, confirmation=self.device)
        result.inspect.assert_called_once_with(self.bios, self.device)
        result.prompt.assert_not_called()
        result.write.assert_not_called()
        self.assertIn("--confirm-device", result.output)

    def test_empty_or_mismatched_confirmation_skips_write(self):
        for answer in ("", "/dev/other", "yes"):
            with self.subTest(answer=answer):
                result = self.invoke(confirmation=answer)
                result.inspect.assert_called_once_with(self.bios, self.device)
                result.prompt.assert_called_once()
                result.write.assert_not_called()
                result.package.assert_not_called()
                self.assertIn("Écriture ignorée", result.output)

    def test_exact_confirmation_writes_bios_only_after_inspection(self):
        result = self.invoke(confirmation=self.device)
        result.inspect.assert_called_once_with(self.bios, self.device)
        result.write.assert_called_once_with(self.bios, self.device, self.device)
        result.package.assert_not_called()
        self.assertEqual(result.events, ["inspect", "write"])

    def test_uefi_packages_in_output_directory_and_writes_complete_image(self):
        result = self.invoke(firmware="uefi", confirmation=self.device)
        result.package.assert_called_once_with(self.efi, self.out)
        result.inspect.assert_called_once_with(self.uefi_image, self.device)
        result.write.assert_called_once_with(self.uefi_image, self.device, self.device)
        self.assertEqual(result.events, ["inspect", "write"])

    def test_rejected_device_cannot_reach_confirmation_or_write(self):
        with patch("deploy.inspect_target", side_effect=RuntimeError("Mounted external device")) as inspect, \
             patch("deploy.write_image") as write, patch("builtins.input") as prompt:
            options = SimpleNamespace(hardware={"deployment_device": self.device},
                                      firmware="bios", non_interactive=False)
            with self.assertRaisesRegex(RuntimeError, "Mounted"):
                builder.finish_deployment(options, self.out, self.artifacts)
        inspect.assert_called_once_with(self.bios, self.device)
        prompt.assert_not_called()
        write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
