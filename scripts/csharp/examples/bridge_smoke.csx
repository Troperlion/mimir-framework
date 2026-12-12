var available = (System.Collections.IEnumerable)Architectures.available();
foreach (var name in available) System.Console.WriteLine(name);
var config = new { input_dim = 4, hidden_dim = 8, output_dim = 2, hidden_layers = 1 };
Model.create("basic_mlp", config);
Model.allocate_params();
Model.init_weights("he", 42);
System.Console.WriteLine(Model.total_params());
var prediction = Model.forward(new float[] { 1, 0, 1, 0 }, false);
System.Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(prediction));
