#!/usr/bin/env python3
"""Link an actual provider archive into the native router without GPU SDKs."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CORE = Path(os.environ.get("MIMIR_STATIC_PROVIDER_TEST_CORE", ROOT / "build-arcade-baremetal/native/libmimir_core_static.a"))


@unittest.skipUnless(shutil.which("g++") and shutil.which("ar") and CORE.is_file(), "Build mimir_core_static first (or set MIMIR_STATIC_PROVIDER_TEST_CORE)")
class StaticDriverTests(unittest.TestCase):
    def test_static_provider_archive_registration_and_dispatch(self):
        with tempfile.TemporaryDirectory(prefix="mimir-static-provider-") as name:
            out = Path(name)
            compiler = os.environ.get("CXX", "g++")
            common = [compiler, "-std=c++17", "-O1", "-I" + str(ROOT / "src"),
                      "-I" + str(ROOT / "src/include"), "-I" + str(ROOT / "src/runtimes/cpu")]
            definitions = ["-DMIMIR_BAREMETAL_STATIC_DRIVERS=1", *["-DMIMIR_BAREMETAL_STATIC_" + api + "=1" for api in ("VULKAN", "OPENCL", "CUDA", "ROCM")]]
            objects = []
            for source in (ROOT / "src/runtimes/baremetal/StaticDrivers.cpp", ROOT / "src/runtimes/RuntimeRouter.cpp", ROOT / "src/Model.cpp"):
                obj = out / (source.stem + ".o")
                subprocess.run([*common, *definitions, "-c", str(source), "-o", str(obj)], check=True)
                objects.append(obj)
            provider = out / "provider.o"
            subprocess.run([*common, "-c", str(HERE / "static_driver_provider.cpp"), "-o", str(provider)], check=True)
            archive = out / "developer-driver.a"
            subprocess.run(["ar", "rcs", str(archive), str(provider)], check=True)
            executable = out / "probe"
            link = [*common, "-static", "-static-libgcc", "-static-libstdc++", str(HERE / "static_driver_probe.cpp"), *map(str, objects), str(archive), str(CORE), "-lsqlite3", "-llua5.3", "-ldl", "-pthread", "-o", str(executable)]
            subprocess.run(link, check=True)
            result = subprocess.run([str(executable)], check=True, capture_output=True, text=True)
            self.assertIn("MIMIR_STATIC_DRIVER_BRIDGE_OK", result.stdout)
            self.assertIn("MIMIR_STATIC_DRIVER_MODEL_OK", result.stdout)
            # A selected API without its factory is an explicit link failure.
            failed = subprocess.run([part for part in link if part != str(archive)], capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("mimir_baremetal_vulkan_runtime_v1", failed.stderr)
            # Configure the real project, then inspect generated compile and
            # link commands: only the static core may import the provider.
            if shutil.which("cmake"):
                configuration = out / "cmake"
                options = ["-DMIMIR_BUILD_CLI=ON", "-DBUILD_MIMIR_STATIC=ON", "-DMIMIR_ENABLE_TESTS=OFF",
                           "-DMIMIR_VIZ_BACKEND=NONE", "-DENABLE_SFML=OFF", "-DENABLE_OPENMP=OFF",
                           "-DENABLE_FFMPEG=OFF", "-DENABLE_LZ4=OFF", "-DMIMIR_AUTO_DETECT_GPU_BACKENDS=OFF",
                           "-DENABLE_SCRIPTING_JS=OFF", "-DENABLE_SCRIPTING_RUST=OFF", "-DENABLE_SCRIPTING_CSHARP=OFF"]
                options += ["-DENABLE_" + api + "=OFF" for api in ("VULKAN", "OPENCL", "CUDA", "ROCM")]
                options += ["-DMIMIR_BAREMETAL_DRIVER_" + api + "_LIBRARIES=" + str(archive) for api in ("VULKAN", "OPENCL", "CUDA", "ROCM")]
                subprocess.run(["cmake", "-S", str(ROOT), "-B", str(configuration), *options],
                               check=True, text=True, capture_output=True)
                commands = json.loads((configuration / "compile_commands.json").read_text())
                static = [row["command"] for row in commands if "mimir_core_static.dir/src/Model.cpp.o" in row["command"]]
                regular = [row["command"] for row in commands if "mimir_core.dir/src/Model.cpp.o" in row["command"]]
                self.assertEqual(len(static), 1)
                self.assertEqual(len(regular), 1)
                for api in ("VULKAN", "OPENCL", "CUDA", "ROCM"):
                    self.assertIn("MIMIR_BAREMETAL_STATIC_" + api + "=1", static[0])
                    self.assertNotIn("MIMIR_BAREMETAL_STATIC_" + api, regular[0])
                    self.assertNotIn("-DENABLE_" + api, static[0])
                self.assertIn(str(archive), (configuration / "CMakeFiles/mimir_static.dir/link.txt").read_text())


if __name__ == "__main__":
    unittest.main()
