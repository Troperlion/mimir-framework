// ./bin/mimir --rust scripts/rust/examples/bridge_smoke.rs
let config = Architectures::default_config(&["basic_mlp".into()])?;
Model::create(&["basic_mlp".into(), config])?;
Model::allocate_params(&[])?;
Model::init_weights(&["xavier".into(), 42.into()])?;
println!("Native parameters: {:?}", Model::total_params(&[])?);
