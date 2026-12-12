// ./bin/mimir --js scripts/js/examples/bridge_onnx.js -- /tmp/model.onnx
const path = arg[arg[1] === '--' ? 2 : 1] || 'checkpoints/model.onnx';
Model.create_empty('onnx_example', {dtype: 'float32'});
Model.push_layer('projection', 'Linear', 8, {in_features: 3, out_features: 2, use_bias: true});
Model.push_layer('activation', 'ReLU', 0);
Model.allocate_params();
Model.init_weights('xavier', 42);
Serialization.save(path, 'onnx');
Model.create_empty('restored');
Serialization.load(path, 'onnx');
console.log(Model.forward(new Float32Array([1, 2, 3]), false));
