#!/usr/bin/env python3
"""Exercise the actual local REST service and native model API."""

import argparse
import http.client
import json
import math
import os
from pathlib import Path
import queue
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[3]
BINARY = ROOT / "bin/mimir"


class Server:
    def __init__(self):
        env = dict(os.environ, OMP_NUM_THREADS="1", MIMIR_RUNTIME_AUTOTUNE="0",
                   MIMIR_DISABLE_VULKAN="1", MIMIR_DISABLE_OPENCL="1",
                   MIMIR_DISABLE_CUDA="1", MIMIR_DISABLE_ROCM="1")
        env.pop("MIMIR_REST_TOKEN", None)
        self.process = subprocess.Popen(
            [str(BINARY), "--rest", "0", "--rest-max-request-bytes", "4096"],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        self.output = []
        messages = queue.Queue()

        def read_output():
            for line in self.process.stdout:
                self.output.append(line)
                messages.put(line)
            messages.put(None)
        self.reader = threading.Thread(target=read_output, daemon=True)
        self.reader.start()
        deadline = time.monotonic() + 30
        try:
            while time.monotonic() < deadline:
                try:
                    line = messages.get(timeout=min(1, max(.01, deadline - time.monotonic())))
                except queue.Empty:
                    continue
                if line is None:
                    raise RuntimeError("REST process exited before readiness:\n" + "".join(self.output))
                if line.startswith("MIMIR_REST_READY "):
                    self.ready = json.loads(line.split(" ", 1)[1])
                    self.host, self.port, self.token = (self.ready[key] for key in ("host", "port", "token"))
                    return
            raise RuntimeError("REST readiness timeout:\n" + "".join(self.output))
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process.wait(timeout=5)
        self.reader.join(timeout=2)
        self.process.stdout.close()

    def request(self, method, target, data=None, token=True, encoded=None):
        headers = {}
        if token:
            headers["Authorization"] = "Bearer " + (self.token if token is True else token)
        if encoded is None and data is not None:
            encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        if encoded is not None:
            headers["Content-Type"] = "application/json"
        connection = http.client.HTTPConnection(self.host, self.port, timeout=30)
        try:
            connection.request(method, target, body=encoded, headers=headers)
            response = connection.getresponse()
            body = json.loads(response.read())
            return response.status, dict(response.getheaders()), body
        finally:
            connection.close()

    def call(self, name, *args, endpoint="/call"):
        data = {"args": list(args)}
        if endpoint == "/call":
            data["path"] = name
        status, _, reply = self.request("POST", endpoint, data)
        if status != 200 or "error" in reply or not isinstance(reply.get("results"), list):
            raise AssertionError(f"Native call {name} failed: HTTP {status} {reply}")
        return reply["results"]

    def raw_status(self, request):
        with socket.create_connection((self.host, self.port), timeout=5) as connection:
            connection.sendall(request)
            first = b""
            while b"\r\n" not in first:
                received = connection.recv(4096)
                if not received:
                    break
                first += received
            return int(first.split(b" ", 2)[1])


@unittest.skipUnless(os.name == "posix", "The REST bridge requires POSIX sockets")
class RestBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = Server()

    @classmethod
    def tearDownClass(cls):
        cls.server.close()

    def test_api_authentication_and_http_validation(self):
        server = self.server
        self.assertEqual(server.host, "127.0.0.1")
        self.assertGreater(server.port, 0)
        self.assertIsInstance(server.token, str)
        self.assertGreaterEqual(len(server.token), 16)
        status, headers, health = server.request("GET", "/health", token=False)
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertNotIn("token", health)
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(server.request("GET", "/api", token=False)[0], 401)
        self.assertEqual(server.request("GET", "/api", token="wrong-token")[0], 401)
        self.assertEqual(server.request("POST", "/shutdown", {}, token=False)[0], 401)
        self.assertEqual(server.request("POST", "/call", {"path": "Model.total_params", "args": []}, token=False)[0], 401)
        status, _, metadata = server.request("GET", "/api")
        self.assertEqual(status, 200)
        self.assertIsInstance(metadata["session"], str)
        api = metadata["globals"]["Mimir"]
        for module in ("Model", "Architectures", "Layers", "Tokenizer", "Dataset", "Database", "IO",
                       "Memory", "Guard", "MemoryGuard", "Allocator", "Htop", "Viz", "Serialization", "FPGA"):
            self.assertIn(module, api)
            self.assertGreater(len(api[module]), 0)
            for name, descriptor in api[module].items():
                self.assertIsInstance(descriptor["$mimir_function"], int, (module, name))
                self.assertEqual(descriptor["$mimir_session"], metadata["session"])
        for name in ("create_adapter", "save_adapter", "load_adapter", "adapter_info", "unload_adapter", "merge_adapter"):
            self.assertIn(name, api["Model"])
        self.assertEqual(server.request("GET", "/unknown")[0], 404)

        self.assertEqual(server.request("POST", "/call", encoded=b"{")[0], 400)
        self.assertEqual(server.request("POST", "/call", [1, 2])[0], 400)
        self.assertEqual(server.request("POST", "/call", {"path": "Model.total_params", "args": {}})[0], 400)
        self.assertEqual(server.request("POST", "/call", {"args": []})[0], 400)
        self.assertEqual(server.request("POST", "/call", {"path": "Model.total_params", "args": [], "padding": "x" * 5000})[0], 413)
        prefix = (f"POST /call HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {server.token}\r\n").encode()
        self.assertEqual(server.raw_status(prefix + b"Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}"), 400)
        self.assertEqual(server.raw_status(prefix + b"Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n"), 400)
        self.assertEqual(server.raw_status(prefix + b"Content-Length: -1\r\n\r\n"), 400)
        self.assertEqual(server.raw_status(prefix + b"Bad\x00Header: value\r\nContent-Length: 2\r\n\r\n{}"), 400)
        self.assertEqual(server.raw_status(prefix + b"Content-Length: 100000\r\n\r\n"), 413)
        # A bad request does not terminate the context or the listening socket.
        self.assertEqual(server.request("GET", "/health", token=False)[0], 200)


    def test_invalid_config_returns_error_without_aborting(self):
        env = dict(os.environ, OMP_NUM_THREADS="1", MIMIR_RUNTIME_AUTOTUNE="0",
                   MIMIR_DISABLE_VULKAN="1", MIMIR_DISABLE_OPENCL="1",
                   MIMIR_DISABLE_CUDA="1", MIMIR_DISABLE_ROCM="1")
        # A separate Python process disables core dumps before exec, without a
        # preexec_fn in this test process that also owns the server reader thread.
        launcher = ("import os,resource,sys; resource.setrlimit(resource.RLIMIT_CORE,(0,0)); "
                    "os.execv(sys.argv[1],sys.argv[1:])")
        with tempfile.TemporaryDirectory(prefix="mimir-rest-invalid-config-") as temporary:
            path = Path(temporary) / "config.json"
            for options, diagnostic in (({"port": 1.5}, "rest.port"),
                                        ({"port": -1}, "rest.port"),
                                        ({"max_request_bytes": 2**64}, "rest.max_request_bytes")):
                for mode in ("root", "nested", "task"):
                    with self.subTest(options=options, mode=mode):
                        if mode == "root":
                            configuration, extra = {"rest": options}, []
                        elif mode == "nested":
                            configuration, extra = {"run": {"rest": options}}, []
                        else:
                            configuration = {"tasks": {"check": {"rest": options}}}
                            extra = ["--run", "check"]
                        path.write_text(json.dumps(configuration))
                        result = subprocess.run([sys.executable, "-c", launcher, str(BINARY),
                                                 "--conf", str(path), *extra], cwd=ROOT, env=env,
                                                capture_output=True, text=True, timeout=15)
                        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                        self.assertIn("REST: " + diagnostic, result.stderr)
                        self.assertNotIn("terminate called", result.stderr)

    def test_native_model_training_checkpoint_and_return_conventions(self):
        server = self.server
        missing = server.call("Architectures.default_config", "__missing_architecture__")
        self.assertEqual(len(missing), 2)
        self.assertIsNone(missing[0])
        self.assertIsInstance(missing[1], str)
        with tempfile.TemporaryDirectory(prefix="mimir-rest-adapters-") as temporary:
            temporary = Path(temporary)
            result = server.call("Database.load", str(temporary / "missing"))[0]
            handle = result["cache"]["$mimir_function"]
            status, _, cached = server.request("POST", "/call", {"function": handle, "args": []})
            self.assertEqual(status, 200)
            self.assertEqual(cached["results"][0], False)
            self.assertIsInstance(cached["results"][1], str)
            server.call("Model.create_empty", "rest_adapter_parity", {})
            server.call("Model.set_hardware", False)
            server.call("Model.push_layer", "projection", "Linear", 8,
                        {"in_features": 3, "out_features": 2, "use_bias": True})
            server.call("Model.allocate_params")
            server.call("Model.init_weights", "xavier", 103)
            inputs, target = [.4, -.2, .9], [.25, -.75]
            original = server.call("Model.forward", inputs, False)[0]
            base = str(temporary / "base.safetensors")
            server.call("Serialization.save", base, "safetensors", {"save_tokenizer": False, "save_encoder": False})

            def close(actual, expected):
                self.assertEqual(len(actual), len(expected))
                self.assertTrue(all(math.isfinite(value) for value in actual))
                for a, b in zip(actual, expected):
                    self.assertAlmostEqual(a, b, delta=1e-6)

            def step():
                server.call("Model.zero_grads")
                prediction = server.call("Model.forward", inputs, True)[0]
                loss = sum((a - b) ** 2 for a, b in zip(prediction, target)) / len(prediction)
                gradient = [2 * (a - b) / len(prediction) for a, b in zip(prediction, target)]
                server.call("Model.backward", gradient)
                server.call("Model.optimizer_step", .03, "adamw")
                return loss

            for kind in ("lora", "dora"):
                server.call("Serialization.load", base, "safetensors", {"load_tokenizer": False, "load_encoder": False})
                server.call("Model.create_adapter", {"type": kind, "rank": 1, "alpha": 1, "seed": 29,
                                                       "target_modules": ["projection"]})
                info = server.call("Model.adapter_info", endpoint="/call/Model/adapter_info")[0]
                self.assertEqual(info["type"], kind)
                self.assertEqual(info["trainable_params"], 5 if kind == "lora" else 7)
                close(server.call("Model.forward", inputs, False)[0], original)
                first = step()
                for _ in range(79):
                    last = step()
                self.assertLess(last, first * .25)
                prediction = server.call("Model.forward", inputs, False)[0]
                adapter = str(temporary / (kind + ".safetensors"))
                server.call("Model.save_adapter", adapter, {"save_optimizer": True})
                failure = server.call("Serialization.save", str(temporary / "active.safetensors"), "safetensors")
                self.assertEqual(failure[0], False)
                self.assertIn("adapter", failure[1].lower())
                step()
                continuation = server.call("Model.forward", inputs, False)[0]
                server.call("Model.unload_adapter")
                close(server.call("Model.forward", inputs, False)[0], original)
                server.call("Model.load_adapter", adapter, {"load_optimizer": True})
                close(server.call("Model.forward", inputs, False)[0], prediction)
                step()
                close(server.call("Model.forward", inputs, False)[0], continuation)
                merged = server.call("Model.forward", inputs, False)[0]
                server.call("Model.merge_adapter")
                close(server.call("Model.forward", inputs, False)[0], merged)
            status, _, invalid = server.request("POST", "/call", {"path": "Model.forward", "args": []})
            self.assertEqual(status, 200)
            self.assertIsInstance(invalid["error"], str)

    def test_z_shutdown_and_signals(self):
        status, _, response = self.server.request("POST", "/shutdown", {})
        self.assertEqual(status, 200)
        self.assertEqual(response["status"], "stopping")
        self.assertEqual(self.server.process.wait(timeout=10), 0)
        other = Server()
        try:
            other.process.send_signal(signal.SIGTERM)
            self.assertEqual(other.process.wait(timeout=10), 0)
        finally:
            other.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=BINARY)
    arguments, remaining = parser.parse_known_args()
    BINARY = arguments.binary.resolve()
    unittest.main(argv=[sys.argv[0], *remaining])
