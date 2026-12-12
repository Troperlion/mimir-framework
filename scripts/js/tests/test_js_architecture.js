import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'mimir-js-architecture-'));
const input = new Float32Array([0.3, -0.5, 0.7]);
const near = (a, b) => {
  assert.equal(a.length, b.length);
  a.forEach((value, i) => assert.ok(Math.abs(value - b[i]) < 1e-5, `${value} != ${b[i]}`));
};

class Residual extends nn.Module {
  constructor() {
    super();
    this.hidden = new nn.Linear(3, 4);
    this.activation = new nn.Tanh();
    this.output = new nn.Linear(4, 2);
    this.skip = new nn.Linear(3, 2, {bias: false});
  }
  forward(x) {
    return this.output(this.activation(this.hidden(x))).add(this.skip(x));
  }
}

try {
  assert.equal(nn, Mimir.nn);
  const net = new Residual().build({input_shape: [3], name: 'residual', seed: 7});
  assert.equal(typeof net, 'function');
  assert.ok(net instanceof nn.Module && net instanceof Residual);
  assert.equal(Model.total_params(), 32);
  net.zeroGrad();
  const before = net(input);
  near(before, net.forward(input));
  net.backward(before);
  const gradients = Model.get_gradients();
  assert.equal(gradients.length, 32);
  assert.ok(gradients.every(Number.isFinite) && gradients.some(value => Math.abs(value) > 1e-6));
  net.step(0.001, 'sgd');
  const after = net.eval()(input);
  assert.ok(after.reduce((sum, value) => sum + value * value, 0) < before.reduce((sum, value) => sum + value * value, 0));
  assert.equal(net.training, false);
  assert.equal(net.hidden.training, false);
  assert.throws(() => net([1, 2]), /shape|size/i);

  const graph = net.toGraph({input_shape: [3]});
  assert.equal(graph.layers.length, 5);
  assert.equal(graph.layers.at(-1).type, 'Add');
  near(net(input), after);
  assert.throws(() => new nn.Sequential(new nn.Layer('Unsupported')).build({input_shape: [3]}), /type|contract|unknown/i);
  near(net(input), after);
  assert.throws(() => Model.create_from_graph({input_shape: [3], layers: [
    {name: 'bad', type: 'Linear', params: {in_features: 4, out_features: 2}, inputs: ['x'], output: 'y'}
  ], outputs: ['y']}), /features|shape/i);
  near(net(input), after);

  const source = path.join(directory, 'residual.mpk');
  const binary = path.join(directory, 'named.mpk.bin');
  const weights = path.join(directory, 'residual.safetensors');
  net.exportMPK(source, {compile: binary, name: 'Residual prototype', author: 'Mimir test'});
  net.save(weights);
  assert.equal(fs.readFileSync(binary).subarray(0, 4).toString(), 'MPKB');
  for (const artifact of [source, binary]) {
    Model.create(artifact);
    assert.equal(Model.get_config().js_module_id, undefined);
    assert.equal(Model.total_params(), 32);
    Model.allocate_params();
    Serialization.load(weights);
    near(Model.forward(input, false), after);
    assert.throws(() => net(input), /active|model/i);
  }

  const sequence = new nn.Sequential(new nn.Linear(3, 4), new nn.ReLU(), new nn.Linear(4, 2)).build({seed: 9});
  assert.equal(sequence.toGraph().input_shape[0], 3);
  assert.equal(sequence(input).length, 2);
  const shared = new nn.Linear(3, 3);
  assert.throws(() => new nn.Sequential(shared, shared).build(), /shared|twice/i);
  assert.equal(sequence(input).length, 2);
  const stable = fs.readFileSync(source);
  assert.throws(() => sequence.exportMPK(source, {compile: path.join(directory, 'invalid.bin')}), /mpk.bin/i);
  assert.deepEqual(fs.readFileSync(source), stable);

  // A checkpoint can restore metadata, but cannot restore a retired instance.
  Model.create_empty('checkpoint_restore');
  Serialization.load(weights);
  assert.throws(() => net(input), /active|model/i);
  const deferred = new nn.Sequential(new nn.Linear(3, 2)).build({allocate: false});
  assert.throws(() => deferred(input), /allocation/i);
  deferred.allocate({seed: 12});
  assert.equal(deferred(input).length, 2);
  assert.throws(() => deferred.backward([1]), /shape|size/i);
  assert.throws(() => new nn.Linear(3, 2).build({config: {dtype: 'float64'}}), /float32|dtype/i);

  const conv = new nn.Sequential(
    new nn.Conv2d(1, 2, 2), new nn.ReLU(), new nn.Flatten(),
    new nn.Linear(8, 3), new nn.LayerNorm(3), new nn.LogSoftmax()
  ).build({input_shape: [1, 1, 3, 3], seed: 5});
  const pixels = Float32Array.from({length: 9}, (_, i) => i / 9);
  const probability = conv.eval()(pixels);
  assert.equal(probability.length, 3);
  assert.ok(probability.every(Number.isFinite));
  assert.ok(Math.abs(probability.reduce((sum, value) => sum + Math.exp(value), 0) - 1) < 1e-5);
  const convSource = path.join(directory, 'conv.mpk');
  const convWeights = path.join(directory, 'conv.safetensors');
  conv.exportMPK(convSource, {compile: true});
  conv.save(convWeights);
  Model.create(convSource + '.bin');
  Model.allocate_params();
  Serialization.load(convWeights);
  near(Model.forward(pixels, false), probability);
  console.log('JS_ARCHITECTURE_OK');
} finally {
  fs.rmSync(directory, {recursive: true, force: true});
}
