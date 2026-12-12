const config = Architectures.default_config('basic_mlp');
Model.create('basic_mlp', config);
Model.allocate_params();
Model.init_weights('he', 42);
console.log(Model.total_params());
