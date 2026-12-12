// Generated from src/scriptings/CSharp/csharpScripting/CSharpBootstrap.hpp. Do not edit.
using System;
using System.Dynamic;
using System.IO;
using System.Text.Json;
using System.Collections.Generic;
public sealed class MimirObject : DynamicObject, IDictionary<string, object> {
    private readonly Dictionary<string, object> values = new Dictionary<string, object>();
    public object this[string key] { get => values[key]; set => values[key] = value; }
    public ICollection<string> Keys => values.Keys;
    public ICollection<object> Values => values.Values;
    public int Count => values.Count;
    public bool IsReadOnly => false;
    public bool ContainsKey(string key) => values.ContainsKey(key);
    public bool TryGetValue(string key, out object value) => values.TryGetValue(key, out value);
    public void Add(string key, object value) => values.Add(key, value);
    public bool Remove(string key) => values.Remove(key);
    public void Add(KeyValuePair<string, object> entry) => ((ICollection<KeyValuePair<string, object>>)values).Add(entry);
    public bool Remove(KeyValuePair<string, object> entry) => ((ICollection<KeyValuePair<string, object>>)values).Remove(entry);
    public bool Contains(KeyValuePair<string, object> entry) => ((ICollection<KeyValuePair<string, object>>)values).Contains(entry);
    public void CopyTo(KeyValuePair<string, object>[] output, int offset) => ((ICollection<KeyValuePair<string, object>>)values).CopyTo(output, offset);
    public void Clear() => values.Clear();
    public override IEnumerable<string> GetDynamicMemberNames() => values.Keys;
    public override bool TryGetMember(GetMemberBinder binder, out object result) => values.TryGetValue(binder.Name, out result);
    public override bool TrySetMember(SetMemberBinder binder, object value) { values[binder.Name] = value; return true; }
    public override bool TryInvokeMember(InvokeMemberBinder binder, object[] args, out object result) {
        if (values.TryGetValue(binder.Name, out var value) && value is MimirFunction function) {
            result = function.Call(args); return true;
        }
        result = null; return false;
    }
    public IEnumerator<KeyValuePair<string, object>> GetEnumerator() => values.GetEnumerator();
    System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
}

// Lua strings may contain arbitrary bytes. Ordinary byte[] arguments remain
// numeric Lua tables; use MimirBinary.Bytes(...) to send an actual byte string.
public sealed class MimirBinary : IReadOnlyList<byte> {
    private readonly byte[] data;
    private MimirBinary(byte[] data) { this.data = (byte[])data.Clone(); }
    public static MimirBinary Bytes(byte[] data) => new MimirBinary(data ?? throw new ArgumentNullException(nameof(data)));
    public byte[] ToArray() => (byte[])data.Clone();
    public int Count => data.Length;
    public byte this[int index] => data[index];
    public IEnumerator<byte> GetEnumerator() => ((IEnumerable<byte>)data).GetEnumerator();
    System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
}

// Mixed/sparse Lua tables cannot be represented by a JSON object or array.
// Entries preserve their key types, including numeric and boolean keys.
public sealed class MimirTable : IEnumerable<KeyValuePair<object, object>> {
    private readonly List<KeyValuePair<object, object>> entries = new List<KeyValuePair<object, object>>();
    public int Count => entries.Count;
    public IReadOnlyList<KeyValuePair<object, object>> Entries => entries.AsReadOnly();
    private static object CanonicalKey(object key) {
        if (key is byte || key is sbyte || key is short || key is ushort || key is int || key is uint)
            return Convert.ToInt64(key);
        if (key is ulong unsigned && unsigned <= long.MaxValue) return (long)unsigned;
        if (key is float single) return (double)single;
        if (key is decimal number) return (double)number;
        return key;
    }
    private static bool SameKey(object left, object right) {
        if (Equals(left, right)) return true;
        if (left is long integer && right is double number)
            return double.IsFinite(number) && number >= long.MinValue && number < 9223372036854775808.0 && number == Math.Truncate(number) && integer == (long)number;
        if (right is long otherInteger && left is double otherNumber) return SameKey(otherInteger, otherNumber);
        return false;
    }
    private int Find(object key) {
        key = CanonicalKey(key);
        for (int i = 0; i < entries.Count; ++i) if (SameKey(entries[i].Key, key)) return i;
        return -1;
    }
    public object this[object key] {
        get { int index = Find(key); return index < 0 ? null : entries[index].Value; }
        set {
            key = CanonicalKey(key);
            if (key == null || key is double number && double.IsNaN(number)) throw new ArgumentException("Lua table keys cannot be nil or NaN");
            int index = Find(key);
            if (value == null) { if (index >= 0) entries.RemoveAt(index); return; }
            var entry = new KeyValuePair<object, object>(key, value);
            if (index < 0) entries.Add(entry); else entries[index] = entry;
        }
    }
    public bool ContainsKey(object key) => Find(key) >= 0;
    public IEnumerator<KeyValuePair<object, object>> GetEnumerator() => entries.GetEnumerator();
    System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
}

public sealed class MimirFunction : DynamicObject {
    internal readonly MimirClient Client;
    internal readonly long Id;
    public MimirFunction(MimirClient client, long id) { Client = client; Id = id; }
    public object Call(params object[] args) => Client.Call(Id, args, false);
    public object[] results(params object[] args) => (object[])Client.Call(Id, args, true);
    public object[] Results(params object[] args) => results(args);
    public override bool TryInvoke(InvokeBinder binder, object[] args, out object result) { result = Call(args); return true; }
    public override bool Equals(object other) => other is MimirFunction function && ReferenceEquals(Client, function.Client) && Id == function.Id;
    public override int GetHashCode() => HashCode.Combine(Client, Id);
}

public sealed class MimirClient : IDisposable {
    private readonly Stream transport;
    private readonly StreamReader reader;
    private readonly StreamWriter writer;
    private readonly object gate = new object();
    private readonly string session;
    private bool disposed;
    private readonly bool leaveOpen;
    private static readonly JsonDocumentOptions documentOptions = new JsonDocumentOptions { MaxDepth = 256 };
    private static readonly JsonSerializerOptions serializerOptions = new JsonSerializerOptions { MaxDepth = 256 };
    public MimirObject Globals { get; }
    public static MimirClient Current { get; private set; }

    private static Stream BridgeChannel() {
        if (Environment.GetEnvironmentVariable("MIMIR_NATIVE_BRIDGE") != "1")
            throw new InvalidOperationException("Launch C# scripts with mimir --csharp to connect to the native framework");
        var socket = new System.Net.Sockets.Socket(new System.Net.Sockets.SafeSocketHandle(new IntPtr(3), true));
        return new System.Net.Sockets.NetworkStream(socket, true);
    }
    public MimirClient() : this(BridgeChannel()) { }
    // Stream injection also permits deterministic protocol tests without a
    // subprocess or an installed native framework. Normal scripts use fd 3.
    public MimirClient(Stream transport, bool leaveOpen = false) {
        this.transport = transport ?? throw new ArgumentNullException(nameof(transport));
        this.leaveOpen = leaveOpen;
        reader = new StreamReader(transport, new System.Text.UTF8Encoding(false, true), false, 65536, true);
        writer = new StreamWriter(transport, new System.Text.UTF8Encoding(false, true), 65536, true) { AutoFlush = true, NewLine = "\n" };
        using var initial = JsonDocument.Parse(Receive(), documentOptions);
        session = initial.RootElement.GetProperty("session").GetString();
        Globals = (MimirObject)Hydrate(initial.RootElement.GetProperty("globals"));
        var mimir = (MimirObject)Globals["Mimir"];
        // The wire represents aliases as separate JSON objects. Restore the
        // Lua namespace identities before injecting the script's globals.
        if (mimir.TryGetValue("Model", out var canonicalModel) && mimir.ContainsKey("model"))
            mimir["model"] = canonicalModel;
        foreach (var module in mimir)
            if (module.Key != "Mimir") Globals[module.Key] = module.Value;
        foreach (var alias in new [] {
            new [] {"model", "Model"}, new [] {"architectures", "Architectures"},
            new [] {"tokenizer", "Tokenizer"}, new [] {"dataset", "Dataset"},
            new [] {"Memory", "Memory"}, new [] {"MemoryGuard", "MemoryGuard"},
            new [] {"Allocator", "Allocator"}, new [] {"htop", "Htop"}, new [] {"viz", "Viz"},
        })
            if (mimir.TryGetValue(alias[1], out var module)) Globals[alias[0]] = module;
        if (mimir.TryGetValue("Architectures", out var architectures) && architectures is MimirObject registry &&
            mimir.TryGetValue("Model", out var models) && models is MimirObject model && model.TryGetValue("create", out var create))
            registry["create"] = create;
        Current = this;
    }
    private string Receive() => reader.ReadLine() ?? throw new IOException("Mimir native bridge disconnected");
    private bool Owned(JsonElement value) => value.TryGetProperty("$mimir_session", out var owner) &&
        owner.ValueKind == JsonValueKind.String && owner.GetString() == session;
    private object Hydrate(JsonElement value) {
        switch (value.ValueKind) {
            case JsonValueKind.Null: return null;
            case JsonValueKind.True: return true;
            case JsonValueKind.False: return false;
            case JsonValueKind.String: return value.GetString();
            case JsonValueKind.Number:
                if (value.TryGetInt64(out var integer)) return integer;
                return value.GetDouble();
            case JsonValueKind.Array:
                var list = new List<object>();
                foreach (var item in value.EnumerateArray()) list.Add(Hydrate(item));
                return list;
            case JsonValueKind.Object:
                if (Owned(value)) {
                    if (value.TryGetProperty("$mimir_function", out var function)) return new MimirFunction(this, function.GetInt64());
                    if (value.TryGetProperty("$mimir_integer", out var exact))
                        return long.Parse(exact.GetString(), System.Globalization.NumberStyles.AllowLeadingSign, System.Globalization.CultureInfo.InvariantCulture);
                    if (value.TryGetProperty("$mimir_float", out var special)) {
                        switch (special.GetString()) {
                            case "nan": return double.NaN;
                            case "inf": return double.PositiveInfinity;
                            case "-inf": return double.NegativeInfinity;
                            case "-0": return BitConverter.Int64BitsToDouble(long.MinValue);
                            default: throw new InvalidDataException("Invalid Mimir floating-point value");
                        }
                    }
                    if (value.TryGetProperty("$mimir_bytes", out var bytes)) {
                        var data = new List<byte>();
                        foreach (var item in bytes.EnumerateArray()) data.Add(item.GetByte());
                        return MimirBinary.Bytes(data.ToArray());
                    }
                    if (value.TryGetProperty("$mimir_table", out var encoded)) {
                        var table = new MimirTable();
                        foreach (var pair in encoded.EnumerateArray()) {
                            if (pair.ValueKind != JsonValueKind.Array || pair.GetArrayLength() != 2)
                                throw new InvalidDataException("Invalid Mimir table entry");
                            table[Hydrate(pair[0])] = Hydrate(pair[1]);
                        }
                        return table;
                    }
                }
                var result = new MimirObject();
                foreach (var property in value.EnumerateObject()) result[property.Name] = Hydrate(property.Value);
                return result;
            default: throw new InvalidDataException("Unsupported Mimir JSON value");
        }
    }
    private object Tag(string name, object value) => new Dictionary<string, object> { ["$mimir_session"] = session, [name] = value };
    private object Normalize(object value, int depth = 0) {
        if (depth > 64) throw new ArgumentException("Mimir value nesting exceeds 64");
        if (value is MimirFunction function) {
            if (!ReferenceEquals(function.Client, this)) throw new ArgumentException("Native Mimir function belongs to another bridge session");
            return Tag("$mimir_function", function.Id);
        }
        if (value is MimirBinary bytes) {
            // System.Text.Json otherwise serializes byte[] as a base64 string.
            var data = new List<int>();
            foreach (byte item in bytes) data.Add(item);
            return Tag("$mimir_bytes", data);
        }
        if (value is MimirTable table) {
            var pairs = new List<object>();
            foreach (var entry in table) pairs.Add(new object[] { Normalize(entry.Key, depth + 1), Normalize(entry.Value, depth + 1) });
            return Tag("$mimir_table", pairs);
        }
        if (value is double number && (!double.IsFinite(number) || number == 0 && BitConverter.DoubleToInt64Bits(number) < 0))
            return Tag("$mimir_float", number == 0 ? "-0" : double.IsNaN(number) ? "nan" : number > 0 ? "inf" : "-inf");
        if (value is float single && (!float.IsFinite(single) || single == 0 && BitConverter.SingleToInt32Bits(single) < 0))
            return Tag("$mimir_float", single == 0 ? "-0" : float.IsNaN(single) ? "nan" : single > 0 ? "inf" : "-inf");
        if (value is IEnumerable<float> || value is IEnumerable<double>) {
            var numbers = new List<object>();
            foreach (object item in (System.Collections.IEnumerable)value) numbers.Add(Normalize(item, depth + 1));
            return new Dictionary<string, object> { ["$mimir_array_kind"] = "float", ["$mimir_session"] = session, ["data"] = numbers };
        }
        if (value is MimirObject map) {
            var objectValue = new Dictionary<string, object>();
            foreach (var entry in map) objectValue[entry.Key] = Normalize(entry.Value, depth + 1);
            return objectValue;
        }
        if (value is System.Collections.IDictionary dictionary) {
            bool strings = true;
            foreach (object key in dictionary.Keys) if (!(key is string)) { strings = false; break; }
            if (!strings) {
                var pairs = new List<object>();
                foreach (System.Collections.DictionaryEntry entry in dictionary)
                    pairs.Add(new object[] { Normalize(entry.Key, depth + 1), Normalize(entry.Value, depth + 1) });
                return Tag("$mimir_table", pairs);
            }
            var objectValue = new Dictionary<string, object>();
            foreach (System.Collections.DictionaryEntry entry in dictionary)
                objectValue[(string)entry.Key] = Normalize(entry.Value, depth + 1);
            return objectValue;
        }
        if (value is System.Collections.IEnumerable list && !(value is string)) {
            var array = new List<object>();
            foreach (var entry in list) array.Add(Normalize(entry, depth + 1));
            return array;
        }
        if (value != null && !(value is string) && !value.GetType().IsValueType) {
            var objectValue = new Dictionary<string, object>();
            foreach (var property in value.GetType().GetProperties())
                if (property.CanRead && property.GetIndexParameters().Length == 0)
                    objectValue[property.Name] = Normalize(property.GetValue(value), depth + 1);
            return objectValue;
        }
        return value;
    }
    public MimirFunction Resolve(string path) {
        if (string.IsNullOrEmpty(path)) throw new ArgumentException("A native API path is required", nameof(path));
        object value = Globals;
        var parts = path.Split('.');
        if (!Globals.ContainsKey(parts[0])) value = Globals["Mimir"];
        foreach (var part in parts) {
            if (!(value is MimirObject table) || !table.TryGetValue(part, out value))
                throw new MissingMethodException("Unknown native Mimir API: " + path);
        }
        return value as MimirFunction ?? throw new MissingMethodException("Native Mimir value is not callable: " + path);
    }
    public object Invoke(string path, params object[] args) => Resolve(path).Call(args);
    public object[] InvokeResults(string path, params object[] args) => Resolve(path).results(args);
    public object Call(long function, object[] args, bool raw) {
        lock (gate) {
            if (disposed) throw new ObjectDisposedException(nameof(MimirClient));
            // C# passes a bare null to a params method as a null argument
            // array. In the Lua API it is one positional nil, not zero args.
            if (args == null) args = new object[] {null};
            var request = new Dictionary<string, object> { ["function"] = function, ["args"] = Normalize(args) };
            writer.WriteLine(JsonSerializer.Serialize(request, serializerOptions));
            using var document = JsonDocument.Parse(Receive(), documentOptions);
            var reply = document.RootElement;
            if (reply.TryGetProperty("error", out var error)) throw new InvalidOperationException(error.GetString());
            var values = (List<object>)Hydrate(reply.GetProperty("results"));
            if (raw) return values.ToArray();
            if (values.Count >= 2 && (values[0] == null || values[0] is bool flag && !flag) && values[1] is string message)
                throw new InvalidOperationException(message);
            return values.Count == 0 ? null : values.Count == 1 ? values[0] : values.ToArray();
        }
    }
    public void Dispose() {
        lock (gate) {
            if (disposed) return;
            disposed = true;
            writer.Dispose(); reader.Dispose();
            if (!leaveOpen) transport.Dispose();
            if (ReferenceEquals(Current, this)) Current = null;
        }
    }
}
