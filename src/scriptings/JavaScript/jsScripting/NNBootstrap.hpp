#pragma once

// JavaScript architecture composition. Tensor arithmetic stays in native Mimir.
inline constexpr const char *kMimirNNBootstrap = R"JS(
{
const moduleState = new WeakMap();
const tensorState = new WeakMap();
let activeTrace = null;
let nextModuleId = 0;

function integer(value, name, minimum = 1) {
  if (!Number.isSafeInteger(value) || value < minimum || value > 2147483647)
    throw new TypeError(name + ' must be an integer >= ' + minimum);
  return value;
}
function shapeOf(shape, name = 'input_shape') {
  if (!Array.isArray(shape) || !shape.length) throw new TypeError(name + ' must be a nonempty array');
  return shape.map((value) => integer(value, name));
}
function sizeOf(shape) {
  return shape.reduce((count, value) => {
    if (count > 2147483647 / value) throw new RangeError('Tensor shape exceeds native indexing limits');
    return count * value;
  }, 1);
}
function sameShape(a, b) { return a.length === b.length && a.every((value, i) => value === b[i]); }
function optionsOf(options) {
  if (typeof options === 'boolean') return {bias: options};
  if (options === undefined) return {};
  if (!options || typeof options !== 'object' || Array.isArray(options)) throw new TypeError('Layer options must be an object');
  return options;
}
function pair(value, name, fallback, minimum = 1) {
  if (value === undefined) value = fallback;
  if (Array.isArray(value)) {
    if (value.length !== 2 || value[0] !== value[1]) throw new RangeError(name + ' must be uniform on both spatial axes');
    value = value[0];
  }
  return integer(value, name, minimum);
}
function finite(value, name, minimum = 0) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < minimum)
    throw new TypeError(name + ' must be a finite number >= ' + minimum);
  return value;
}
function reference(value) {
  const state = tensorState.get(value);
  if (!activeTrace || !state || state.trace !== activeTrace)
    throw new TypeError('Architecture operations require symbolic tensors from the current build');
  return state;
}
function knownShape(value) {
  const state = reference(value);
  if (!state.dimensions.value) throw new Error('Specify input_shape in build() for this operation');
  return state.dimensions.value;
}
function resolve(reference, shape) {
  if (reference.value && !sameShape(reference.value, shape)) throw new RangeError('Incompatible layer input shape');
  reference.value = shape;
  return reference;
}
function flattenInput(value, result = []) {
  if (Array.isArray(value) || ArrayBuffer.isView(value) && !(value instanceof DataView)) {
    for (const element of value) flattenInput(element, result);
  } else {
    if (typeof value !== 'number' || !Number.isFinite(value)) throw new TypeError('Model input must contain finite numbers');
    result.push(value);
  }
  return result;
}
class SymbolicTensor {
  constructor(trace, name, dimensions) {
    tensorState.set(this, {trace, name, dimensions});
    Object.freeze(this);
  }
  get shape() { return knownShape(this).slice(); }
  add(other) { return new Add()(this, other); }
  mul(other) { return new Multiply()(this, other); }
  reshape(...shape) { return new Reshape(shape.length === 1 && Array.isArray(shape[0]) ? shape[0] : shape)(this); }
  view(...shape) { return this.reshape(...shape); }
  valueOf() { throw new TypeError('Use nn operations to compose symbolic tensors; JavaScript arithmetic is not traced'); }
}
class Trace {
  constructor(root, inputShape) {
    this.layers = [];
    this.paths = new WeakMap();
    this.calls = new WeakMap();
    this.parameterCalls = new WeakSet();
    this.input = {value: inputShape ? shapeOf(inputShape) : null};
    const visited = new WeakSet();
    const walk = (value, path) => {
      if (!value || typeof value !== 'object' && typeof value !== 'function' || visited.has(value)) return;
      visited.add(value);
      if (value instanceof Module) this.paths.set(value, path);
      if (value instanceof Module || Array.isArray(value) || Object.getPrototypeOf(value) === Object.prototype)
        for (const [key, child] of Object.entries(value)) walk(child, path ? path + '.' + key : key);
    };
    walk(root, '');
  }
  emit(module, type, params, inputs, dimensions) {
    const state = moduleState.get(module);
    if (state.parameterized && this.parameterCalls.has(module))
      throw new Error('A parameterized module was called twice; shared parameters are not supported by this composer');
    if (state.parameterized) this.parameterCalls.add(module);
    const calls = (this.calls.get(module) || 0) + 1;
    this.calls.set(module, calls);
    const base = this.paths.get(module) || type.toLowerCase() + '_' + this.layers.length;
    const name = calls === 1 ? base : base + '_' + calls;
    const output = '__js_tensor_' + this.layers.length;
    this.layers.push({name, type, params, inputs: inputs.map((value) => reference(value).name), output});
    return new SymbolicTensor(this, output, dimensions);
  }
}

class Module {
  constructor() {
    const callable = (...args) => callable._invoke(args);
    Object.setPrototypeOf(callable, new.target.prototype);
    Object.defineProperty(callable, 'name', {value: new.target.name, configurable: true});
    moduleState.set(callable, {training: true, parameterized: false, built: false, ready: false});
    return callable;
  }
  get training() { return moduleState.get(this).training; }
  set training(value) {
    if (typeof value !== 'boolean') throw new TypeError('training must be boolean');
    moduleState.get(this).training = value;
  }
  forward() { throw new Error('Define forward(x) in a Module subclass'); }
  _invoke(args) {
    const state = moduleState.get(this);
    if (activeTrace) {
      const implementation = state.implementation || this.forward;
      return Reflect.apply(implementation, this, args);
    }
    return this._run(args[0], args[1]);
  }
  _owner(requireWeights = true) {
    const state = moduleState.get(this);
    if (!state.built) throw new Error('Call build() before using this module');
    if (Mimir.Model.get_config().js_module_id !== state.id || Mimir.Model.instance_id() !== state.generation)
      throw new Error('Another model is active in Mimir; rebuild this module');
    if (requireWeights && !state.ready) throw new Error('This module was built without parameter allocation');
    return state;
  }
  _run(input, training) {
    const state = this._owner();
    const values = flattenInput(input);
    if (values.length !== sizeOf(state.graph.input_shape))
      throw new RangeError('Input size does not match the shape supplied to build()');
    if (training !== undefined && typeof training !== 'boolean') throw new TypeError('training must be boolean');
    return Mimir.Model.forward(new Float32Array(values), training === undefined ? this.training : training);
  }
  toGraph(options = {}) {
    if (activeTrace) throw new Error('Nested architecture builds are not supported');
    const config = {...(options.config || {})};
    if (config.dtype !== undefined && !['float32', 'f32', 'float'].includes(config.dtype))
      throw new TypeError('nn supports float32 models; config.dtype must be float32, f32 or float');
    config.dtype = 'float32';
    const state = moduleState.get(this);
    const implementation = this.forward === state.wrapper ? state.implementation : this.forward;
    const trace = new Trace(this, options.input_shape || (state.graph && state.graph.input_shape));
    let output;
    activeTrace = trace;
    try {
      output = Reflect.apply(implementation, this, [new SymbolicTensor(trace, 'x', trace.input)]);
      reference(output);
      if (!trace.input.value) throw new Error('Specify input_shape in build(), or start the graph with a Linear layer');
      if (!trace.layers.length) output = new Identity()(output);
    } finally { activeTrace = null; }
    const graph = {
      name: options.name || this.name || 'js_model',
      config,
      input_shape: trace.input.value.slice(),
      layers: trace.layers,
      outputs: [tensorState.get(output).name],
      output_shape: tensorState.get(output).dimensions.value.slice(),
    };
    return graph;
  }
  build(options = {}) {
    const state = moduleState.get(this);
    const graph = this.toGraph(options);
    if (this.forward !== state.wrapper) state.implementation = this.forward;
    const id = 'js_module_' + (++nextModuleId);
    graph.config.js_module_id = id;
    graph.config.forward_output_tensor = graph.outputs[0];
    graph.config.inference_output_tensor = graph.outputs[0];
    Mimir.Model.create_from_graph(graph);
    state.generation = Mimir.Model.instance_id();
    state.id = id;
    state.graph = graph;
    state.built = true;
    state.ready = false;
    state.wrapper = (...args) => {
      if (activeTrace) return Reflect.apply(state.implementation, this, args);
      return this._run(args[0], args[1]);
    };
    this.forward = state.wrapper;
    if (options.allocate !== false) this.allocate(options);
    return this;
  }
  allocate(options = {}) {
    const state = this._owner(false);
    state.ready = false;
    Mimir.Model.allocate_params();
    if (options.init !== false) Mimir.Model.init_weights(options.init || 'xavier', options.seed === undefined ? 42 : options.seed);
    state.ready = true;
    return this;
  }
  train(mode = true) {
    if (typeof mode !== 'boolean') throw new TypeError('train(mode) expects a boolean');
    const visited = new WeakSet();
    const set = (value) => {
      if (!value || typeof value !== 'object' && typeof value !== 'function' || visited.has(value)) return;
      visited.add(value);
      if (value instanceof Module) value.training = mode;
      if (value instanceof Module || Array.isArray(value) || Object.getPrototypeOf(value) === Object.prototype)
        for (const child of Object.values(value)) set(child);
    };
    set(this);
    return this;
  }
  eval() { return this.train(false); }
  zeroGrad() { this._owner(); Mimir.Model.zero_grads(); return this; }
  backward(gradient) {
    const state = this._owner();
    const values = flattenInput(gradient);
    if (values.length !== sizeOf(state.graph.output_shape))
      throw new RangeError('Gradient size does not match the model output shape');
    Mimir.Model.backward(new Float32Array(values));
    return this;
  }
  step(lr = 0.001, optimizer = 'adamw') { this._owner(); Mimir.Model.optimizer_step(lr, optimizer); return this; }
  save(path, format, options) { this._owner(); return Mimir.Serialization.save(path, format, options); }
  exportMPK(path, options) { this._owner(false); return Mimir.Serialization.export_mpk(path, options); }
}

class Layer extends Module {
  constructor(type, params = {}, outputShape) {
    super();
    const state = moduleState.get(this);
    state.type = type;
    state.params = {...params};
    state.outputShape = outputShape;
    state.parameterized = true;
  }
  forward(...inputs) {
    for (const input of inputs) reference(input);
    const state = moduleState.get(this);
    const output = state.outputShape ? {value: shapeOf(state.outputShape, 'output_shape')} : reference(inputs[0]).dimensions;
    return activeTrace.emit(this, state.type, {...state.params}, inputs, output);
  }
}
class Linear extends Layer {
  constructor(inFeatures, outFeatures, options) {
    options = optionsOf(options);
    super('Linear', {in_features: integer(inFeatures, 'in_features'), out_features: integer(outFeatures, 'out_features'), use_bias: options.bias !== false});
  }
  forward(input) {
    const state = moduleState.get(this);
    const dimensions = reference(input).dimensions;
    if (!dimensions.value) resolve(dimensions, [state.params.in_features]);
    const shape = dimensions.value;
    if (shape[shape.length - 1] !== state.params.in_features) throw new RangeError('Linear in_features does not match its input');
    return activeTrace.emit(this, 'Linear', {...state.params}, [input], {value: [...shape.slice(0, -1), state.params.out_features]});
  }
}
class Unary extends Layer {
  constructor(type, params = {}) { super(type, params); moduleState.get(this).parameterized = false; }
  forward(input) {
    return activeTrace.emit(this, moduleState.get(this).type, {...moduleState.get(this).params}, [input], reference(input).dimensions);
  }
}
class Identity extends Unary { constructor() { super('Identity'); } }
class ReLU extends Unary { constructor() { super('ReLU'); } }
class Tanh extends Unary { constructor() { super('Tanh'); } }
class Sigmoid extends Unary { constructor() { super('Sigmoid'); } }
class SiLU extends Unary { constructor() { super('SiLU'); } }
class GELU extends Unary {
  constructor(options = {}) {
    options = typeof options === 'string' ? {approximate: options} : optionsOf(options);
    if (options.approximate !== undefined && options.approximate !== 'tanh') throw new Error('Native GELU supports the tanh approximation');
    super('GELU');
  }
}
class LeakyReLU extends Unary {
  constructor(negativeSlope = 0.01) {
    finite(negativeSlope, 'negative_slope');
    if (negativeSlope === 0) throw new RangeError('Use ReLU for a zero slope');
    super('LeakyReLU', {negative_slope: negativeSlope, leaky_relu_alpha: negativeSlope});
  }
}
class Dropout extends Unary {
  constructor(p = 0.5) {
    finite(p, 'dropout probability');
    if (p >= 1) throw new RangeError('dropout probability must be less than 1');
    super('Dropout', {dropout_p: p});
  }
}
class Softmax extends Unary {
  constructor(axis = -1) { super('Softmax', {axis}); }
  forward(input) {
    const shape = knownShape(input);
    const axis = moduleState.get(this).params.axis;
    if (axis !== -1 && axis !== shape.length - 1) throw new RangeError('Softmax supports the last axis');
    return activeTrace.emit(this, moduleState.get(this).type, {axis: -1, in_features: shape[shape.length - 1], shape: shape.slice()}, [input], reference(input).dimensions);
  }
}
class LogSoftmax extends Softmax { constructor(axis = -1) { super(axis); moduleState.get(this).type = 'LogSoftmax'; } }
class Conv2d extends Layer {
  constructor(inChannels, outChannels, kernelSize, options) {
    options = optionsOf(options);
    const kernel = pair(kernelSize, 'kernel_size');
    const stride = pair(options.stride, 'stride', 1);
    const padding = pair(options.padding, 'padding', 0, 0);
    const dilation = pair(options.dilation, 'dilation', 1);
    if (options.groups !== undefined && options.groups !== 1) throw new RangeError('Conv2d supports groups=1');
    super('Conv2d', {
      in_channels: integer(inChannels, 'in_channels'), out_channels: integer(outChannels, 'out_channels'),
      kernel_size: kernel, kernel_h: kernel, kernel_w: kernel,
      stride, stride_h: stride, stride_w: stride, padding, pad_h: padding, pad_w: padding,
      dilation, dilation_h: dilation, dilation_w: dilation, groups: 1, use_bias: options.bias !== false,
    });
  }
  forward(input) {
    const params = {...moduleState.get(this).params};
    const shape = knownShape(input);
    if (shape.length !== 3 && !(shape.length === 4 && shape[0] === 1)) throw new RangeError('Conv2d requires CHW or NCHW with batch 1');
    const [channels, height, width] = shape.slice(-3);
    if (channels !== params.in_channels) throw new RangeError('Conv2d in_channels does not match its input');
    const extent = params.dilation * (params.kernel_size - 1) + 1;
    const outHeight = Math.floor((height + 2 * params.padding - extent) / params.stride) + 1;
    const outWidth = Math.floor((width + 2 * params.padding - extent) / params.stride) + 1;
    integer(outHeight, 'Conv2d output_height'); integer(outWidth, 'Conv2d output_width');
    const output = [...shape.slice(0, -3), params.out_channels, outHeight, outWidth];
    sizeOf(output);
    Object.assign(params, {input_height: height, input_width: width, output_height: outHeight, output_width: outWidth});
    return activeTrace.emit(this, 'Conv2d', params, [input], {value: output});
  }
}
class Flatten extends Unary {
  constructor(startDim = 1, endDim = -1) { super('Flatten'); this.startDim = startDim; this.endDim = endDim; }
  forward(input) {
    const shape = knownShape(input);
    const start = this.startDim < 0 ? this.startDim + shape.length : this.startDim;
    const end = this.endDim < 0 ? this.endDim + shape.length : this.endDim;
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end < start || end >= shape.length)
      throw new RangeError('Flatten dimensions are outside the input rank');
    const output = [...shape.slice(0, start), sizeOf(shape.slice(start, end + 1)), ...shape.slice(end + 1)];
    return activeTrace.emit(this, 'Flatten', {target_shape: output}, [input], {value: output});
  }
}
class Reshape extends Unary {
  constructor(shape) { super('Reshape'); this.targetShape = shape.slice(); }
  forward(input) {
    const shape = knownShape(input);
    const count = sizeOf(shape);
    let inferred = -1, known = 1;
    const output = this.targetShape.map((value, i) => {
      if (value === -1) {
        if (inferred !== -1) throw new RangeError('Reshape permits one inferred dimension');
        inferred = i; return -1;
      }
      integer(value, 'Reshape dimension');
      known *= value; return value;
    });
    if (!output.length || !Number.isSafeInteger(known)) throw new RangeError('Invalid Reshape shape');
    if (inferred !== -1) {
      if (count % known) throw new RangeError('Reshape element count mismatch');
      output[inferred] = count / known;
    } else if (known !== count) throw new RangeError('Reshape element count mismatch');
    sizeOf(output);
    return activeTrace.emit(this, 'Reshape', {target_shape: output}, [input], {value: output});
  }
}
class LayerNorm extends Layer {
  constructor(normalizedShape, options) {
    options = optionsOf(options);
    const shape = shapeOf(Array.isArray(normalizedShape) ? normalizedShape : [normalizedShape], 'normalized_shape');
    const eps = finite(options.eps === undefined ? 1e-5 : options.eps, 'epsilon');
    if (eps === 0) throw new RangeError('epsilon must be positive');
    super('LayerNorm', {in_features: sizeOf(shape), normalized_shape: shape.slice(), eps, affine: options.affine !== false && options.elementwise_affine !== false, use_bias: options.bias !== false});
    this.normalizedShape = shape;
  }
  forward(input) {
    const shape = knownShape(input);
    if (!sameShape(shape.slice(-this.normalizedShape.length), this.normalizedShape))
      throw new RangeError('LayerNorm normalized_shape must match input trailing dimensions');
    return activeTrace.emit(this, 'LayerNorm', {...moduleState.get(this).params}, [input], reference(input).dimensions);
  }
}
class RMSNorm extends Layer {
  constructor(normalizedSize, options) {
    options = optionsOf(options);
    const eps = finite(options.eps === undefined ? 1e-6 : options.eps, 'epsilon');
    if (eps === 0) throw new RangeError('epsilon must be positive');
    super('RMSNorm', {in_features: integer(normalizedSize, 'normalized_size'), eps, affine: options.affine !== false, use_bias: false});
  }
  forward(input) {
    const shape = knownShape(input), params = moduleState.get(this).params;
    if (shape[shape.length - 1] !== params.in_features) throw new RangeError('RMSNorm normalized_size must match trailing dimension');
    return activeTrace.emit(this, 'RMSNorm', {...params}, [input], reference(input).dimensions);
  }
}
class Add extends Unary {
  constructor() { super('Add'); }
  forward(a, b) {
    const first = reference(a), second = reference(b);
    if (!first.dimensions.value && second.dimensions.value) resolve(first.dimensions, second.dimensions.value);
    if (!second.dimensions.value && first.dimensions.value) resolve(second.dimensions, first.dimensions.value);
    if (first.dimensions.value && !sameShape(first.dimensions.value, second.dimensions.value))
      throw new RangeError('Elementwise operations require identical shapes');
    return activeTrace.emit(this, moduleState.get(this).type, {}, [a, b], first.dimensions);
  }
}
class Multiply extends Add { constructor() { super(); moduleState.get(this).type = 'Multiply'; } }
class Concat extends Unary {
  constructor(axis = 0) { super('Concat'); this.axis = axis; }
  forward(...inputs) {
    if (inputs.length === 1 && Array.isArray(inputs[0])) inputs = inputs[0];
    if (inputs.length < 2) throw new Error('Concat requires at least two inputs');
    const shapes = inputs.map(knownShape), rank = shapes[0].length;
    const axis = this.axis < 0 ? this.axis + rank : this.axis;
    if (!Number.isInteger(axis) || axis < 0 || axis >= rank) throw new RangeError('Concat axis is outside input rank');
    if (shapes[0].slice(0, axis).some((value) => value !== 1)) throw new RangeError('Concat requires unit dimensions before its axis for native flat concatenation');
    for (const shape of shapes)
      if (shape.length !== rank || shape.some((value, i) => i !== axis && value !== shapes[0][i]))
        throw new RangeError('Concat input shapes must agree outside the selected axis');
    const output = shapes[0].slice();
    output[axis] = shapes.reduce((sum, shape) => sum + shape[axis], 0);
    sizeOf(output);
    return activeTrace.emit(this, 'Concat', {concat_axis: axis}, inputs, {value: output});
  }
}
class Sequential extends Module {
  constructor(...layers) {
    super();
    this.layers = layers.length === 1 && !(layers[0] instanceof Module) ? layers[0] : layers;
    const values = Array.isArray(this.layers) ? this.layers : Object.values(this.layers);
    if (values.some((layer) => !(layer instanceof Module))) throw new TypeError('Sequential entries must be nn modules');
  }
  forward(input) {
    for (const layer of Object.values(this.layers)) input = layer(input);
    return input;
  }
}
class ModuleList extends Array {
  constructor(...layers) {
    super();
    if (layers.length === 1 && Array.isArray(layers[0])) layers = layers[0];
    for (const layer of layers) this.append(layer);
  }
  static get [Symbol.species]() { return Array; }
  append(layer) {
    if (!(layer instanceof Module)) throw new TypeError('ModuleList entries must be nn modules');
    this.push(layer); return this;
  }
}
const nn = {
  Module, Layer, Sequential, ModuleList, Linear, Conv2d, Flatten, Reshape,
  Identity, ReLU, Tanh, Sigmoid, SiLU, GELU, LeakyReLU, Dropout, Softmax, LogSoftmax,
  LayerNorm, RMSNorm, Add, Multiply, Concat,
  add: (a, b) => new Add()(a, b),
  mul: (a, b) => new Multiply()(a, b),
  cat: (inputs, axis = 0) => new Concat(axis)(inputs),
};
Object.defineProperty(Mimir, 'nn', {value: Object.freeze(nn), enumerable: true});
globalThis.nn = Mimir.nn;
}
)JS";
