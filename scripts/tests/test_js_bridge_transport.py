#!/usr/bin/env python3
"""Exercise the JavaScript client with exact native wire values on its fd 3 socket."""

import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(os.name == "posix" and shutil.which("node"), "Node and POSIX sockets required")
class JavaScriptTransport(unittest.TestCase):
    def test_native_values_and_raw_results(self):
        source = (ROOT / "src/scriptings/JavaScript/jsScripting/JSScripting.cpp").read_text()
        bootstrap = source.split('R"JS(', 1)[1].split(')JS"', 1)[0]
        session = "transport-test-session"

        def tagged(kind, value):
            return {kind: value, "$mimir_session": session}

        def function(number):
            return tagged("$mimir_function", number)

        program = r"""
import assert from 'node:assert/strict';
const echo = Mimir.Test.echo;
assert.equal(MimirBridge.isNativeFunction(echo), true);
assert.equal(MimirBridge.isNativeFunction(() => 1), false);
assert.equal(Model, Mimir.Model);
assert.deepEqual(Architectures.dtypes()[0].aliases, ['float32', 'f32']);
assert.equal(Architectures.dtypes.results()[0][0].aliases, 'float32,f32');
for (const value of [-(1n << 63n), (1n << 63n) - 1n, 9007199254740993n])
  assert.equal(echo(value), value);
for (const value of [-0, NaN, Infinity, -Infinity]) assert.ok(Object.is(echo(value), value));
assert.deepEqual(echo(new Float32Array([1, 0])), [1, 0]);
assert.deepEqual(echo(new Float64Array([1e20, 1, 0])), [1e20, 1, 0]);
assert.ok(Object.is(echo(new Float64Array([-0]))[0], -0));
assert.deepEqual(echo(Buffer.from([0, 255])), [0, 255]);
assert.deepEqual(echo(new Uint8Array([0, 255])), [0, 255]);
const bytes = MimirBridge.bytes([0, 255, 195, 40]);
assert.ok(Buffer.isBuffer(echo(bytes)));
assert.ok(echo(bytes).equals(bytes));
assert.ok(echo(Mimir.Test.bytes()).equals(bytes));
const mixed = echo(new Map([[1, 'integer'], ['1', 'text'], [false, 'boolean']]));
assert.ok(mixed instanceof Map);
assert.equal(mixed.get(1), 'integer');
assert.equal(mixed.get('1'), 'text');
assert.equal(mixed.get(false), 'boolean');
const closure = echo(Mimir.Test.closure());
assert.ok(MimirBridge.isNativeFunction(closure));
assert.equal(closure(), 'native closure');
assert.deepEqual(closure.results(), ['native closure']);
const config = {};
Object.defineProperty(config, '__proto__', {value: {polluted: true}, enumerable: true});
const copied = echo(config);
assert.ok(Object.hasOwn(copied, '__proto__'));
assert.equal(copied.__proto__.polluted, true);
assert.equal({}.polluted, undefined);
assert.deepEqual(MimirBridge.results('Mimir.Test.failure'), [false, 'native rejected']);
assert.deepEqual(MimirBridge.results('Test.nil_error'), [null, 'missing native value']);
assert.throws(() => MimirBridge.call('Test.failure'), /native rejected/);
assert.deepEqual(Mimir.Test.empty.results(), []);
assert.equal(Mimir.Test.empty(), undefined);
assert.equal(Mimir.Test.just_false(), false);
assert.throws(() => Mimir.Test.exception.results(), /native Lua exception/);
for (const value of [1n << 63n, -(1n << 63n) - 1n, 9007199254740992,
                     Symbol('x'), () => 1, new DataView(new ArrayBuffer(4))])
  assert.throws(() => echo(value));
assert.throws(() => MimirBridge.bytes([256]), /Bytes/);
assert.throws(() => MimirBridge.bytes([-1]), /Bytes/);
assert.throws(() => MimirBridge.bytes([.5]), /Bytes/);
assert.throws(() => echo(new Map([[null, 'invalid']])));
assert.throws(() => echo(new Map([[NaN, 'invalid']])));
const cycle = {}; cycle.self = cycle;
assert.throws(() => echo(cycle), /cycles/);
assert.throws(() => MimirBridge.call('Test.not_registered'), /Unknown native API/);
console.log('JS_BRIDGE_TRANSPORT_VALUES_OK');
"""
        api = {
            "Model": {"create": function(1)},
            "Architectures": {"dtypes": function(2)},
            "Test": dict(zip(
                ["echo", "failure", "nil_error", "empty", "just_false", "exception", "closure", "bytes"],
                [function(i) for i in range(3, 11)],
            )),
        }
        with tempfile.TemporaryDirectory(prefix="mimir-js-transport-") as temporary:
            temporary = Path(temporary)
            preload, script = temporary / "preload.mjs", temporary / "test.mjs"
            preload.write_text(bootstrap)
            script.write_text(program)
            parent, child = socket.socketpair()
            self.addCleanup(parent.close)
            self.addCleanup(child.close)
            child_fd = child.fileno()
            def child_channel():
                os.dup2(child_fd, 3)
                if parent.fileno() != 3:
                    os.close(parent.fileno())
                if child_fd != 3:
                    os.close(child_fd)
            process = subprocess.Popen(
                [shutil.which("node"), "--import", str(preload), str(script)],
                pass_fds=tuple(sorted({3, parent.fileno(), child_fd})),
                preexec_fn=child_channel,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            def cleanup_process():
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=5)
                process.stdout.close()
                process.stderr.close()
            self.addCleanup(cleanup_process)
            child.close()
            parent.settimeout(15)
            channel = parent.makefile("rwb", buffering=0)
            self.addCleanup(channel.close)
            channel.write((json.dumps({"globals": {"Mimir": api}, "session": session}) + "\n").encode())
            requests = 0
            while True:
                try:
                    line = channel.readline()
                except ConnectionResetError:
                    # Preserve the Node assertion/stack trace when the peer
                    # exits with buffered socket data still outstanding.
                    break
                if not line:
                    break
                request = json.loads(line)
                requests += 1
                number = request["function"]
                if number == 2:
                    result = {"results": [[{"aliases": "float32,f32"}]]}
                elif number == 3:
                    value = request["args"][0]
                    if isinstance(value, dict) and value.get("$mimir_array_kind") == "float":
                        value = value["data"]
                    result = {"results": [value]}
                elif number == 4:
                    result = {"results": [False, "native rejected"]}
                elif number == 5:
                    result = {"results": [None, "missing native value"]}
                elif number == 6:
                    result = {"results": []}
                elif number == 7:
                    result = {"results": [False]}
                elif number == 8:
                    result = {"error": "native Lua exception"}
                elif number == 9:
                    result = {"results": [function(11)]}
                elif number == 10:
                    result = {"results": [tagged("$mimir_bytes", [0, 255, 195, 40])]}
                elif number == 11:
                    result = {"results": ["native closure"]}
                else:
                    self.fail(f"Unknown fake native function {number}")
                channel.write((json.dumps(result, allow_nan=False) + "\n").encode())
            stdout, stderr = process.communicate(timeout=10)
            self.assertEqual(process.returncode, 0, stdout + stderr)
            self.assertGreater(requests, 15)
            self.assertIn("JS_BRIDGE_TRANSPORT_VALUES_OK", stdout)


if __name__ == "__main__":
    unittest.main()
