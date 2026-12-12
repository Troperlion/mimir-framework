#include "scriptings/CSharp/csharpScripting/CSharpScripting.hpp"
#include "scriptings/Lua/luaScripting/LuaScripting.hpp"
#include "scriptings/NativeBridge.hpp"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

int main() {
    if (std::system("dotnet --list-sdks >/dev/null 2>&1") != 0)
        return 77;
    try {
        NativeBridge::TemporaryDirectory temporary;
        auto &context = CSharpContext::getInstance();
        context.resetRuntimeState();
        struct RuntimeCleanup {
            CSharpContext &context;
            ~RuntimeCleanup() { context.resetRuntimeState(); }
        } cleanup{context};
        auto &lua = LuaContext::getInstance();
        const auto original = lua.currentModel;
        CSharpScripting cs;
        cs.setArgs("test.csx", {"é漢字 | spaces"});
        cs.setSystemConfig(json{{"marker", 42}, {"artifacts", temporary.path.string()}},
                           "/tmp/config.json", "/tmp");
        if (!cs.executeScript(R"CS(
if ((long)CONF.marker != 42 || (string)arg[1] != "é漢字 | spaces" ||
    CONF_PATH != "/tmp/config.json" || CONF_DIR != "/tmp") throw new Exception("configuration/args");
var missingImage = (System.Collections.IList)IO.read_image_rgb_u8.results("/__mimir_missing_image__.png");
if (missingImage.Count < 2 || missingImage[1] is not string)
    throw new Exception("live namespace aliases");
Model.create_empty("csharp_onnx", new {dtype="float32"});
Model.push_layer("projection", "Linear", 8, new {in_features=3, out_features=2, use_bias=true});
Model.push_layer("activation", "ReLU", 0);
Model.allocate_params();
Model.init_weights("xavier", 42);
var sdk = new MimirApi(MimirClient.Current);
if ((long)sdk.Model.total_params() != 8) throw new Exception("typed SDK native invocation");
var sdkError = sdk.Architectures.Results.default_config("__missing__");
if (sdkError[0] != null || sdkError[1] is not string) throw new Exception("typed SDK raw tuple");
var input = new float[] {1, 2, 3, 3, 2, 1};
var expected = (System.Collections.IList)Model.forward(input, false);
if (expected.Count != 4) throw new Exception("forward shape");
string path = (string)CONF.artifacts + "/model.onnx";
Serialization.save(path, "onnx");
if ((string)Serialization.detect_format(path) != "ONNX") throw new Exception("format");
var bytes = System.IO.File.ReadAllBytes(path);
var rejected = (System.Collections.IList)Serialization.save.results(path, "onnx", new {save_optimizer=true});
if ((bool)rejected[0] != false || !((string)rejected[1]).Contains("optimizer")) throw new Exception("raw returns");
bool failed = false;
try { Serialization.save(path, "onnx", new {save_optimizer=true}); }
catch (InvalidOperationException e) { failed = e.Message.Contains("optimizer"); }
if (!failed) throw new Exception("native errors must throw");
Model.push_layer("unsupported", "Identity", 0);
failed = false;
try { Serialization.save(path, "onnx"); }
catch (InvalidOperationException e) { failed = e.Message.Contains("unsupported"); }
if (!failed || !System.Linq.Enumerable.SequenceEqual(bytes, System.IO.File.ReadAllBytes(path)))
    throw new Exception("unsupported export must preserve file");
Model.create_empty("restored");
Serialization.load(path);
var actual = (System.Collections.IList)Model.forward(input, false);
if (actual.Count != expected.Count) throw new Exception("roundtrip shape");
for (int i=0; i<actual.Count; ++i)
    if (Math.Abs(Convert.ToDouble(actual[i])-Convert.ToDouble(expected[i]))>1e-6) throw new Exception("roundtrip value");
write_json((string)CONF.artifacts + "/prediction.json", actual);
Tokenizer.create(256);
Tokenizer.tokenize_ensure("bonjour monde");
var ids = (System.Collections.IList)Tokenizer.tokenize("bonjour monde");
if (ids.Count == 0 || !((string)Tokenizer.detokenize(ids)).Contains("bonjour")) throw new Exception("tokenizer");
var nativeError = (System.Collections.IList)Architectures.default_config.results("__missing__");
if (nativeError[0] != null || nativeError[1] is not string) throw new Exception("nil/error tuple");
var builder = Database.load("/path/that/does/not/exist");
var cached = (System.Collections.IList)builder.cache.results();
if ((bool)cached[0] != false) throw new Exception("returned native closure");
foreach (string variant in new [] {"lora", "dora"}) {
    // ONNX import gives layers stable ONNX node names, not the original name.
    Model.create_adapter(new {type=variant, rank=1, alpha=1, seed=29});
    var info = Model.adapter_info();
    if (!(bool)info.active || (string)info.type != variant || ((System.Collections.IList)info.modules).Count != 1)
        throw new Exception("adapter API unavailable");
    Model.zero_grads();
    var prediction = (System.Collections.IList)Model.forward(input, true);
    var gradient = new float[prediction.Count];
    for (int i=0; i<gradient.Length; ++i) gradient[i] = (float)(Convert.ToDouble(prediction[i])-1.0);
    Model.backward(gradient);
    Model.optimizer_step(0.01, "adamw");
    var adapted = (System.Collections.IList)Model.forward(input, false);
    string adapter = (string)CONF.artifacts + "/" + variant + ".safetensors";
    Model.save_adapter(adapter, new {save_optimizer=true});
    Model.unload_adapter();
    Model.load_adapter(adapter, new {load_optimizer=true});
    var restored = (System.Collections.IList)Model.forward(input, false);
    for (int i=0; i<restored.Count; ++i)
        if (Convert.ToDouble(restored[i]) != Convert.ToDouble(adapted[i])) throw new Exception("adapter roundtrip");
    Model.merge_adapter();
    if ((bool)Model.adapter_info().active) throw new Exception("adapter merge");
    var merged = (System.Collections.IList)Model.forward(input, false);
    for (int i=0; i<merged.Count; ++i)
        if (Convert.ToDouble(merged[i]) != Convert.ToDouble(adapted[i])) throw new Exception("merge changed prediction");
    Model.create_empty("restored");
    Serialization.load(path);
}
Console.WriteLine("CSHARP_ONNX_NATIVE_OK");
)CS"))
            throw std::runtime_error("C# native parity failed");
        if (lua.currentModel != original)
            throw std::runtime_error("C# changed Lua context");
        {
            std::ifstream file(temporary.path / "prediction.json");
            json saved;
            file >> saved;
            const auto native =
                context.currentModel->forwardPass(std::vector<float>{1, 2, 3, 3, 2, 1}, false);
            if (saved.get<std::vector<float>>() != native)
                throw std::runtime_error("C# prediction differs from native");
        }
        if (!cs.executeScript(
                "if ((long)Model.total_params()!=8) throw new Exception(\"lost context\");"))
            throw std::runtime_error("C# context not persistent");
        if (cs.executeScript("throw new Exception(\"intentional\");"))
            throw std::runtime_error("runtime failure accepted");
        if (cs.executeScript("invalid syntax !!!"))
            throw std::runtime_error("compile failure accepted");
        if (!cs.executeScript(
                "if ((long)Model.total_params()!=8) throw new Exception(\"lost model\");"))
            throw std::runtime_error("C# failed to recover after errors");
        context.resetRuntimeState();
        std::cout << "CSHARP_PARITY_CONTEXT_AND_ERRORS_OK\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
