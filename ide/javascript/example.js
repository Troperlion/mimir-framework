// @ts-check
/// <reference path="./mimir.d.ts" />
// Run through: ./bin/mimir --js ide/javascript/example.js
Model.create_empty('ide_bridge_example', {dtype: 'float32'});
Model.push_layer('projection', 'Linear', 8, {
  in_features: 3, out_features: 2, use_bias: true,
});
Model.allocate_params();
Model.init_weights('xavier', 42);
Model.create_adapter({type: 'lora', rank: 1n, alpha: 1,
  target_modules: ['projection'], seed: 42});
const prediction = Model.forward(new Float32Array([1, 0, 1]), false);
const information = Model.adapter_info();
console.log(information.type, information.trainable_params, prediction);
const raw = Model.adapter_info.results();
if (raw.length !== 1) throw new Error('Expected one native Lua return slot');
Model.unload_adapter();
