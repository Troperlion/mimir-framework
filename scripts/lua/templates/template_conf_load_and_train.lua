-- ./bin/mimir --conf configs/example_conf_driven.json
-- CONF est injecté par --conf ; dataset.path active l'entraînement.
local ok, err = Mimir.Model.create_from_config(CONF)
if not ok then error(err) end
ok, err = Mimir.Model.allocate_params()
if not ok then error(err) end
ok, err = Mimir.Model.init_weights("xavier", 42)
if not ok then error(err) end

if CONF.dataset and CONF.dataset.path then
    ok, err = Mimir.Dataset.load(CONF.dataset.path)
    if not ok then error(err) end
    ok, err = Mimir.Model.train(CONF.training.num_epochs, CONF.training.learning_rate)
    if not ok then error(err) end
end

if CONF.output and CONF.output.path then
    ok, err = Mimir.Serialization.save(CONF.output.path, CONF.output.format or "safetensors")
    if not ok then error(err) end
end
