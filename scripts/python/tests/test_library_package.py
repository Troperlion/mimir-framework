#!/usr/bin/env python3
"""Install an already built Mimir library, relocate it, and run a real consumer.

The caller owns configuring/building mimir_core. This script never starts a
second build of that tree, and creates no permanent models or install prefix.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[3]


def run(command, *, environment):
    print("+ " + " ".join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], check=True, env=environment,
                   cwd=ROOT, timeout=180)


def cache_value(cache, name):
    for line in cache.splitlines():
        if line.startswith(name + ":"):
            return line.split("=", 1)[1]
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True,
                        help="Configured directory containing a built mimir_core target")
    parser.add_argument("--config", default="Release")
    parser.add_argument("--jobs", type=int, default=2)
    options = parser.parse_args()
    build = options.build_dir.resolve()
    cache = (build / "CMakeCache.txt").read_text()
    if options.jobs < 1:
        parser.error("--jobs must be positive")
    if cache_value(cache, "MIMIR_BUILD_CLI") != "OFF":
        parser.error("Configure with -DMIMIR_BUILD_CLI=OFF to verify a library-only build")
    expected_type = ("SHARED_LIBRARY" if cache_value(cache, "BUILD_SHARED_LIBS") == "ON"
                     else "STATIC_LIBRARY")
    environment = {
        **os.environ, "OMP_NUM_THREADS": "1", "MIMIR_RUNTIME_AUTOTUNE": "0",
        "MIMIR_DISABLE_CUDA": "1", "MIMIR_DISABLE_ROCM": "1",
        "MIMIR_DISABLE_OPENCL": "1", "MIMIR_DISABLE_VULKAN": "1",
    }
    with tempfile.TemporaryDirectory(prefix="mimir-library-package-") as temporary:
        workspace = Path(temporary)
        original = workspace / "original-prefix"
        relocated = workspace / "relocated-prefix"
        run(["cmake", "--install", build, "--config", options.config,
             "--prefix", original], environment=environment)
        original.rename(relocated)
        if any((relocated / "bin" / name).exists()
               for name in ("mimir", "mimir_cpu_info", "mimir.exe", "mimir_cpu_info.exe")):
            raise RuntimeError("Library-only installation unexpectedly contains CLI tools")
        exports = list(relocated.rglob("MimirTargets*.cmake"))
        if not exports:
            raise RuntimeError("Installation did not provide MimirTargets.cmake")
        for export in exports:
            content = export.read_text()
            for forbidden in (ROOT.resolve(), build, original):
                if str(forbidden) in content or forbidden.as_posix() in content:
                    raise RuntimeError("Installed export leaked a non-relocatable path: "
                                       + str(export) + " -> " + str(forbidden))

        # Compile from a copied consumer outside the checkout: no local headers,
        # CLI object, test log stubs, manual link flags, or source CMake targets.
        source = workspace / "consumer"
        shutil.copytree(ROOT / "Tests/library_consumer", source)
        consumer_build = workspace / "consumer-build"
        run(["cmake", "-S", source, "-B", consumer_build,
             "-DCMAKE_BUILD_TYPE=" + options.config,
             "-DCMAKE_PREFIX_PATH=" + str(relocated),
             "-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF",
             "-DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF",
             "-DMIMIR_EXPECTED_TYPE=" + expected_type], environment=environment)
        run(["cmake", "--build", consumer_build, "--config", options.config,
             "--parallel", options.jobs], environment=environment)
        executable = consumer_build / "bin/mimir_library_consumer"
        if os.name == "nt":
            executable = executable.with_suffix(".exe")
            environment["PATH"] = str(relocated / "bin") + os.pathsep + environment.get("PATH", "")
        run([executable], environment=environment)
    print("MIMIR_LIBRARY_PACKAGE_OK " + expected_type + " relocated_prefix external_consumer")


if __name__ == "__main__":
    main()
