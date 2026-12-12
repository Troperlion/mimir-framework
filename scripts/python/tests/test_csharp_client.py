#!/usr/bin/env python3
"""Compile and execute the exact C# bridge client against deterministic wire replies."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]


def main():
    dotnet = shutil.which("dotnet")
    if not dotnet:
        print("SKIP: .NET SDK 8 or newer is required")
        return 77
    with tempfile.TemporaryDirectory(prefix="mimir-csharp-client-") as temporary:
        work = Path(temporary)
        env = dict(os.environ, DOTNET_CLI_HOME=str(work), DOTNET_CLI_TELEMETRY_OPTOUT="1",
                   DOTNET_SKIP_FIRST_TIME_EXPERIENCE="1", DOTNET_NOLOGO="1",
                   DOTNET_GENERATE_ASPNET_CERTIFICATE="false", DOTNET_ADD_GLOBAL_TOOLS_TO_PATH="false")
        sdks = subprocess.run([dotnet, "--list-sdks"], env=env, capture_output=True, text=True, check=True)
        versions = [int(value) for value in re.findall(r"^(\d+)\.", sdks.stdout, re.M)]
        if not versions or max(versions) < 8:
            print("SKIP: .NET SDK 8 or newer is required")
            return 77
        header = (ROOT / "src/scriptings/CSharp/csharpScripting/CSharpBootstrap.hpp").read_text()
        client = header.split('R"CS(\n', 1)[1].rsplit(')CS";', 1)[0]
        session = "protocol-test"
        def tagged(name, value):
            return {"$mimir_session": session, name: value}
        model = {"echo": tagged("$mimir_function", 7)}
        io = {"echo": tagged("$mimir_function", 8)}
        handshake = {"session": session, "globals": {"Mimir": {"Model": model, "model": model, "IO": io},
            "Model": model, "model": model, "IO": io, "CONF": {}, "arg": ["test.csx"]}}
        replies = [handshake,
            {"results": [tagged("$mimir_integer", "9007199254740993"), tagged("$mimir_float", "nan"),
                         tagged("$mimir_float", "inf"), tagged("$mimir_float", "-inf"),
                         tagged("$mimir_bytes", [0, 255, 195, 40]),
                         tagged("$mimir_table", [[2, "two"], ["label", 9], [False, True]]),
                         tagged("$mimir_function", 9), False, tagged("$mimir_float", "-0"), None]},
            {"results": [False, "native failure", None]},
            {"results": [False, "native failure"]},
            {"error": "Lua argument failure"},
            {"results": []}, {"results": []}, {"results": []}, {"results": []}]
        wire = "".join(json.dumps(value, separators=(",", ":")) + "\n" for value in replies)
        test = r'''
static class ProtocolTest {
    static void Check(bool condition, string message) { if (!condition) throw new Exception(message); }
    public static void Main() {
        using var channel = new ScriptedStream(WIRE);
        using var client = new MimirClient(channel, leaveOpen:true);
        var mimir = (MimirObject)client.Globals["Mimir"];
        Check(ReferenceEquals(client.Globals["Model"],mimir["Model"]) &&
              ReferenceEquals(client.Globals["model"],mimir["Model"]) &&
              ReferenceEquals(mimir["model"],mimir["Model"]) &&
              ReferenceEquals(client.Globals["IO"],mimir["IO"]), "namespace aliases lost identity");
        var values = client.InvokeResults("Model.echo", null, 9007199254740993L);
        Check(values.Length == 10 && (long)values[0] == 9007199254740993L, "exact integer/multiple results");
        Check(double.IsNaN((double)values[1]) && double.IsPositiveInfinity((double)values[2]) &&
              double.IsNegativeInfinity((double)values[3]), "non-finite float hydration");
        var bytes = (MimirBinary)values[4];
        Check(bytes.Count == 4 && bytes[0] == 0 && bytes[1] == 255, "binary hydration");
        var table = (MimirTable)values[5];
        Check(table.Count == 3 && (string)table[2] == "two" && (string)table[2m] == "two" && (long)table["label"] == 9 &&
              (bool)table[false], "mixed/sparse table key hydration");
        Check(values[6] is MimirFunction && (bool)values[7] == false && values[9] == null, "function/false/trailing nil");
        Check(BitConverter.DoubleToInt64Bits((double)values[8]) == long.MinValue, "negative zero hydration");
        var raw = client.InvokeResults("Mimir.Model.echo");
        Check(raw.Length == 3 && (bool)raw[0] == false && raw[2] == null, "raw Lua status tuple");
        bool failed = false;
        try { client.Invoke("Model.echo"); } catch (InvalidOperationException failure) { failed = failure.Message == "native failure"; }
        Check(failed, "convenience call native status exception");
        failed = false;
        try { client.InvokeResults("Model.echo"); } catch (InvalidOperationException failure) { failed = failure.Message == "Lua argument failure"; }
        Check(failed, "actual Lua errors remain exceptions");
        client.Invoke("Model.echo", values[6], bytes, table,
                      new float[] {float.NaN,float.PositiveInfinity,2f,-0.0f}, new byte[] {1,2}, -0.0d);
        client.InvokeResults("IO.echo", new object[0], new Dictionary<string,object>());
        ((MimirFunction)values[6]).results();
        client.InvokeResults("Model.echo", null);
        var lines = channel.Sent.Split('\n', StringSplitOptions.RemoveEmptyEntries);
        Check(lines.Length == 8, "request count");
        using var first = JsonDocument.Parse(lines[0]);
        Check(first.RootElement.GetProperty("args")[1].GetInt64() == 9007199254740993L, "integer encoding rounded");
        using var request = JsonDocument.Parse(lines[4]);
        var args = request.RootElement.GetProperty("args");
        Check(args[0].GetProperty("$mimir_function").GetInt64() == 9, "function reference passback");
        Check(args[1].GetProperty("$mimir_bytes").ValueKind == JsonValueKind.Array &&
              args[1].GetProperty("$mimir_bytes")[1].GetInt32() == 255, "binary encoding used base64");
        Check(args[2].GetProperty("$mimir_table").GetArrayLength() == 3, "mixed table encoding");
        Check(args[3].GetProperty("data")[0].GetProperty("$mimir_float").GetString() == "nan", "typed float normalization");
        Check(args[3].GetProperty("data")[3].GetProperty("$mimir_float").GetString() == "-0" &&
              args[5].GetProperty("$mimir_float").GetString() == "-0", "negative zero encoding");
        Check(args[4].ValueKind == JsonValueKind.Array && args[4][1].GetInt32() == 2, "byte[] must remain numeric table");
        using var empty = JsonDocument.Parse(lines[5]);
        Check(empty.RootElement.GetProperty("args")[0].ValueKind == JsonValueKind.Array &&
              empty.RootElement.GetProperty("args")[1].ValueKind == JsonValueKind.Object, "empty containers");
        using var nil = JsonDocument.Parse(lines[7]);
        Check(nil.RootElement.GetProperty("args").GetArrayLength() == 1 &&
              nil.RootElement.GetProperty("args")[0].ValueKind == JsonValueKind.Null, "bare null params must mean one Lua nil");
        using var foreignChannel = new ScriptedStream(WIRE);
        using var foreign = new MimirClient(foreignChannel, leaveOpen:true);
        failed = false;
        try { client.Invoke("Model.echo", foreign.Resolve("Model.echo")); }
        catch (ArgumentException) { failed = true; }
        Check(failed && channel.Sent.Split('\n', StringSplitOptions.RemoveEmptyEntries).Length == 8,
              "foreign native function leaked into request");
        failed = false;
        try { client.Resolve("Missing.method"); } catch (MissingMethodException) { failed = true; }
        Check(failed, "unknown API path accepted");
        Console.WriteLine("CSHARP_CLIENT_WIRE_PARITY_OK");
    }
}
sealed class ScriptedStream : Stream {
    readonly MemoryStream incoming;
    readonly MemoryStream outgoing = new MemoryStream();
    public ScriptedStream(string text) { incoming = new MemoryStream(System.Text.Encoding.UTF8.GetBytes(text)); }
    public string Sent => System.Text.Encoding.UTF8.GetString(outgoing.ToArray());
    public override bool CanRead => true;
    public override bool CanWrite => true;
    public override bool CanSeek => false;
    public override long Length => throw new NotSupportedException();
    public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
    public override int Read(byte[] buffer,int offset,int count) => incoming.Read(buffer,offset,count);
    public override void Write(byte[] buffer,int offset,int count) => outgoing.Write(buffer,offset,count);
    public override void Flush() { }
    public override long Seek(long offset,SeekOrigin origin) => throw new NotSupportedException();
    public override void SetLength(long length) => throw new NotSupportedException();
}
'''.replace("new ScriptedStream(WIRE)", "new ScriptedStream(" + json.dumps(wire) + ")")
        uses = "using System;\nusing System.Dynamic;\nusing System.IO;\nusing System.Text.Json;\nusing System.Collections.Generic;\n"
        (work / "Program.cs").write_text(uses + test + client)
        (work / "Check.csproj").write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup>'
            '<OutputType>Exe</OutputType><TargetFramework>net' + str(max(versions)) + '.0</TargetFramework>'
            '<ImplicitUsings>disable</ImplicitUsings><Nullable>disable</Nullable><NuGetAudit>false</NuGetAudit>'
            '</PropertyGroup></Project>')
        (work / "NuGet.Config").write_text('<configuration><packageSources><clear /></packageSources></configuration>')
        subprocess.run([dotnet, "build", str(work / "Check.csproj"), "--configuration", "Release",
                        "--output", str(work / "out"), "--configfile", str(work / "NuGet.Config"),
                        "--nologo", "--verbosity", "quiet"], env=env, check=True)
        subprocess.run([dotnet, str(work / "out/Check.dll")], env=env, check=True)
        return 0

if __name__ == "__main__":
    raise SystemExit(main())
