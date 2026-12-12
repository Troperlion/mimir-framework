import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'mimir-js-parity-'));
const input = new Float32Array([0.4, -0.2, 0.9]);
const target = [0.25, -0.75];

function close(actual, expected, tolerance = 1e-6) {
  assert.equal(actual.length, expected.length);
  actual.forEach((value, index) => {
    assert.ok(Number.isFinite(value));
    assert.ok(Math.abs(value - expected[index]) <= tolerance);
  });
}

function step() {
  Model.zero_grads();
  const prediction = Model.forward(input, true);
  const gradient = prediction.map((value, index) => 2 * (value - target[index]) / prediction.length);
  const loss = prediction.reduce((sum, value, index) => sum + (value - target[index]) ** 2 / prediction.length, 0);
  Model.backward(gradient);
  Model.optimizer_step(0.03, 'adamw');
  return loss;
}

try {
  assert.equal(Model, Mimir.Model);
  assert.equal(model, Model);
  assert.equal(architectures, Mimir.Architectures);
  assert.equal(viz, Mimir.Viz);
  for (const name of ['create_adapter', 'save_adapter', 'load_adapter', 'adapter_info',
                      'unload_adapter', 'merge_adapter']) {
    assert.equal(typeof Model[name], 'function');
    assert.equal(MimirBridge.isNativeFunction(Model[name]), true);
  }
  const missing = MimirBridge.results('Architectures.default_config', '__missing_architecture__');
  assert.equal(missing.length, 2);
  assert.equal(missing[0], null);
  assert.equal(typeof missing[1], 'string');
  assert.throws(() => MimirBridge.call('Architectures.default_config', '__missing_architecture__'));
  const noModel = MimirBridge.results('Model.forward');
  assert.equal(noModel[0], null);
  assert.equal(typeof noModel[1], 'string');
  const closure = Mimir.Database.load(path.join(directory, 'missing'));
  assert.equal(MimirBridge.isNativeFunction(closure.cache), true);
  assert.equal(closure.cache.results()[0], false);

  Model.create_empty('js_adapter_parity', {});
  Model.set_hardware(false);
  assert.deepEqual(Model.get_layers(), []);
  Model.push_layer('projection', 'Linear', 8, {
    in_features: 3, out_features: 2, use_bias: true,
  });
  Model.allocate_params();
  Model.init_weights('xavier', 103);
  assert.throws(() => MimirBridge.results('Model.forward'));
  const baseline = Model.forward(input, false);
  const baseFile = path.join(directory, 'base.safetensors');
  Serialization.save(baseFile, 'safetensors', {save_tokenizer: false, save_encoder: false});

  for (const type of ['lora', 'dora']) {
    Serialization.load(baseFile, 'safetensors', {load_tokenizer: false, load_encoder: false});
    Model.create_adapter({type, rank: 1n, alpha: 1, seed: 29n, target_modules: ['projection']});
    const info = Model.adapter_info();
    assert.equal(info.type, type);
    assert.equal(info.trainable_params, type === 'lora' ? 5 : 7);
    assert.equal(info.modules.length, 1);
    close(Model.forward(input, false), baseline);
    const initialLoss = step();
    let lastLoss;
    for (let index = 1; index < 80; ++index) lastLoss = step();
    assert.ok(lastLoss < initialLoss * 0.25, `${type} did not learn through the native bridge`);
    const prediction = Model.forward(input, false);
    const adapterFile = path.join(directory, `${type}.safetensors`);
    Model.save_adapter(adapterFile, {save_optimizer: true});
    const saveFailure = Serialization.save.results(path.join(directory, 'active.safetensors'), 'safetensors');
    assert.equal(saveFailure[0], false);
    assert.match(saveFailure[1], /adapter/i);
    step();
    const continued = Model.forward(input, false);
    Model.unload_adapter();
    close(Model.forward(input, false), baseline);
    Model.load_adapter(adapterFile, {load_optimizer: true});
    close(Model.forward(input, false), prediction);
    step();
    close(Model.forward(input, false), continued);
    const beforeMerge = Model.forward(input, false);
    Model.merge_adapter();
    close(Model.forward(input, false), beforeMerge);
    Serialization.save(path.join(directory, `${type}-merged.safetensors`), 'safetensors', {
      save_tokenizer: false, save_encoder: false,
    });
  }
  const marker = Object.create(null);
  marker.__proto__ = {native: true};
  marker.unicode = 'é漢字\u0000';
  write_json(path.join(directory, 'marker.json'), marker);
  const read = read_json(path.join(directory, 'marker.json'));
  assert.ok(Object.hasOwn(read, '__proto__'));
  assert.equal(read.__proto__.native, true);
  assert.equal(read.unicode, marker.unicode);
  assert.equal({}.native, undefined);
  console.log('JS_BRIDGE_NATIVE_ADAPTER_TRAIN_SAVE_LOAD_RESUME_MERGE_OK');
} finally {
  fs.rmSync(directory, {recursive: true, force: true});
}
