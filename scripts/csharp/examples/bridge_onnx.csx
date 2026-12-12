// ./bin/mimir --csharp scripts/csharp/examples/bridge_onnx.csx -- /tmp/model.onnx
var path = arg.Count > 1 ? (string)arg[1] : System.IO.Path.Combine(System.IO.Path.GetTempPath(), "mimir-csharp.onnx");
Model.create_empty("onnx_example", new { dtype = "float32" });
Model.push_layer("projection", "Linear", 8, new { in_features = 3, out_features = 2, use_bias = true });
Model.push_layer("activation", "ReLU", 0);
Model.allocate_params();
Model.init_weights("xavier", 42);
Serialization.save(path, "onnx");
Model.create_empty("restored");
Serialization.load(path, "onnx");
System.Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(Model.forward(new float[] { 1, 2, 3 }, false)));
