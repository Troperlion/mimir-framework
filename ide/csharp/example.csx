// Run with: ./bin/mimir --csharp ide/csharp/example.csx
// MimirApi.g.cs provides the same typed facade in projects referencing Mimir.csproj.
var api = new MimirApi(MimirClient.Current);
var available = (System.Collections.IEnumerable)api.Architectures.available();
foreach (var name in available) System.Console.WriteLine(name);
api.Model.create("basic_mlp", new { input_dim = 4, hidden_dim = 8, output_dim = 2, hidden_layers = 1 });
api.Model.allocate_params();
api.Model.init_weights("he", 42);
var prediction = api.Model.forward(new float[] { 1, 0, 1, 0 }, false);
System.Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(prediction));
var raw = (System.Collections.IList)api.Architectures.Results.default_config("__missing__");
if (raw[0] != null || raw[1] is not string) throw new System.Exception("Lua result tuple was not preserved");
