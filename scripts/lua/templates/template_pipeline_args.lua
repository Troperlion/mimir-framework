-- ./bin/mimir --lua scripts/lua/templates/template_pipeline_args.lua -- \
--   --arch basic_mlp --override input_dim=8 --override hidden_dim=16 \
--   --override output_dim=2 --save checkpoints/model.safetensors
-- --dataset PATH --epochs 1 --lr 0.0003 active l'entraînement.
-- Le registre est toujours utilisé (--from-registry est implicite).
local Args = dofile(ROOTWORK .. "/scripts/lua/modules/args.lua")
local opts = Args.parse(arg)
local architecture = Args.get_str(opts, "arch", "basic_mlp")
local config, err = Mimir.Architectures.default_config(architecture)
if not config then error(err) end
for option, field in pairs({
    vocab = "vocab_size", ["seq-len"] = "seq_len", ["d-model"] = "d_model",
    layers = "num_layers", heads = "num_heads", mlp = "mlp_hidden",
}) do
    if opts[option] ~= nil then config[field] = Args.get_int(opts, option) end
end
if opts.dropout ~= nil then config.dropout = Args.get_num(opts, "dropout") end
if opts.causal ~= nil then config.causal = Args.get_bool(opts, "causal") end
if opts.dtype ~= nil then config.dtype = Args.get_str(opts, "dtype") end
config = Args.apply_overrides(config, opts)

if opts["mem-gb"] ~= nil or opts["alloc-gb"] ~= nil or opts.compression ~= nil then
    local memory_gb = Args.get_num(opts, "mem-gb", 10)
    local ok, err = Mimir.MemoryGuard.setLimit(memory_gb)
    if not ok then error(err) end
    ok, err = Mimir.Allocator.configure({
        max_ram_gb = Args.get_num(opts, "alloc-gb", memory_gb),
        enable_compression = Args.get_bool(opts, "compression", true),
        swap_strategy = "lru",
    })
    if not ok then error(err) end
end

local ok
ok, err = Mimir.Model.create(architecture, config)
if not ok then error(err) end
ok, err = Mimir.Model.allocate_params()
if not ok then error(err) end
ok, err = Mimir.Model.init_weights(Args.get_str(opts, "init", "xavier"), Args.get_int(opts, "seed", 42))
if not ok then error(err) end

local dataset = Args.get_str(opts, "dataset", nil)
if dataset and Args.get_bool(opts, "train", true) then
    ok, err = Mimir.Dataset.load(dataset)
    if not ok then error(err) end
    ok, err = Mimir.Model.train(Args.get_int(opts, "epochs", 1), Args.get_num(opts, "lr", 0.0003))
    if not ok then error(err) end
end

local path = Args.get_str(opts, "save", nil)
if path then
    ok, err = Mimir.Serialization.save(path, Args.get_str(opts, "format", "safetensors"), {
        save_tokenizer = false,
        save_encoder = false,
    })
    if not ok then error(err) end
end
