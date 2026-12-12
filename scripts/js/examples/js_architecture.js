// ./run_mimir.sh --js scripts/js/examples/js_architecture.js -- /tmp/prototype.mpk
class Network extends nn.Module {
  constructor() {
    super();
    this.hidden = new nn.Linear(3, 8);
    this.activation = new nn.ReLU();
    this.output = new nn.Linear(8, 2);
  }

  forward(x) {
    return this.output(this.activation(this.hidden(x)));
  }
}

const path = arg[1] || '/tmp/prototype.mpk';
const net = new Network().build({ input_shape: [3], name: 'prototype', seed: 42 });
net.exportMPK(path, { compile: true });
net.save(path + '.safetensors');

Model.create(path + '.bin');
Model.allocate_params();
Serialization.load(path + '.safetensors');
console.log(Model.forward(new Float32Array([1, 2, 3]), false));
