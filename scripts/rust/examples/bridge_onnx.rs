// ./bin/mimir --rust scripts/rust/examples/bridge_onnx.rs -- /tmp/model.onnx
let path = arg()?.as_array().and_then(|args| args.iter().skip(1)
    .filter_map(Value::as_str).find(|arg| *arg != "--"))
    .unwrap_or("model.onnx").to_string();
Model::create_empty(&["onnx_example".into(), Value::object(&[("dtype", "float32".into())])])?;
Model::push_layer(&["projection".into(), "Linear".into(), 8.into(), Value::object(&[
    ("in_features", 3.into()), ("out_features", 2.into()), ("use_bias", true.into()),
])])?;
Model::push_layer(&["activation".into(), "ReLU".into(), 0.into()])?;
Model::allocate_params(&[])?;
Model::init_weights(&["xavier".into(), 42.into()])?;
Serialization::save(&[path.clone().into(), "onnx".into()])?;
Model::create_empty(&["restored".into()])?;
Serialization::load(&[path.into(), "onnx".into()])?;
println!("{:?}", Model::forward(&[floats(&[1., 2., 3.])?, false.into()])?);
