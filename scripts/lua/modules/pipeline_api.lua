-- Mímir Framework - Pipeline API
-- Système de pipeline pour piloter tous les modèles depuis Lua

---@class PipelineAPI
local Pipeline = {}
Pipeline.__index = Pipeline

-- Only composition helpers live here; model work stays in the native API.
local function allocate_init(init, seed)
    local ok, err = Mimir.Model.allocate_params()
    if not ok then return false, err end
    ok, err = Mimir.Model.init_weights(init or "xavier", seed or 1337)
    if not ok then return false, err end
    return true, Mimir.Model.total_params()
end

local function save_format(path)
    local extension = path:match("%.([^./]+)$")
    if extension == "onnx" then return "onnx" end
    if extension == "safetensors" or extension == "st" then return "safetensors" end
    if extension == "json" then return "debug_json" end
    return "raw_folder"
end

local function pick_keys(src, keys)
    local out = {}
    if type(src) ~= "table" then return out end
    for _, k in ipairs(keys) do
        local v = src[k]
        if v ~= nil then out[k] = v end
    end
    return out
end

local function deep_copy(v)
    if type(v) ~= "table" then return v end
    local out = {}
    for k, x in pairs(v) do
        out[k] = deep_copy(x)
    end
    return out
end

local function merge_inplace(dst, patch)
    if type(dst) ~= "table" or type(patch) ~= "table" then return dst end
    for k, v in pairs(patch) do
        if type(v) == "table" and type(dst[k]) == "table" then
            merge_inplace(dst[k], v)
        else
            dst[k] = deep_copy(v)
        end
    end
    return dst
end

local function build_config(model_type, user_cfg, allowed_keys, fallback_cfg, legacy_mapper)
    user_cfg = user_cfg or {}
    local base = Mimir.Architectures.default_config(model_type) or (fallback_cfg or {})
    local cfg = pick_keys(base, allowed_keys)
    if type(legacy_mapper) == "function" then
        legacy_mapper(cfg, user_cfg)
    end
    for _, k in ipairs(allowed_keys) do
        if user_cfg[k] ~= nil then
            cfg[k] = user_cfg[k]
        end
    end
    return cfg
end

local function apply_model_dtype(cfg)
    if cfg.dtype == nil then return true end
    return Mimir.Model.dtype(cfg.dtype)
end

-- Pipeline de base

function Pipeline:new(name, config)
    local self = setmetatable({}, Pipeline)
    self.name = name or "pipeline"
    self.config = deep_copy(config or {})
    self.base_config = deep_copy(config or {})
    self.arch = nil
    self.model = nil
    self.tokenizer = nil
    self.trained = false
    self.steps = {}
    return self
end

-- Charge la config par défaut depuis le registre pour une architecture.
-- Peut appliquer un patch (overrides) en une seule étape.
function Pipeline:loadDefaultConfig(arch, patch)
    arch = arch or self.arch
    if type(arch) ~= "string" or arch == "" then
        return false, "architecture requise"
    end
    local base = Mimir.Architectures.default_config(arch)
    if type(base) ~= "table" then
        return false, "default_config indisponible pour: " .. tostring(arch)
    end
    self.arch = arch
    self.base_config = deep_copy(base)
    self.config = deep_copy(base)
    if type(patch) == "table" then
        merge_inplace(self.config, patch)
    end
    return true, self.config
end

-- Applique des overrides sur la config courante du pipeline.
function Pipeline:patchConfig(patch)
    if type(self.config) ~= "table" then self.config = {} end
    if type(patch) ~= "table" then
        return false, "patch must be a table"
    end
    merge_inplace(self.config, patch)
    return true, self.config
end

-- Remplace entièrement la config courante.
function Pipeline:setConfig(cfg)
    if type(cfg) ~= "table" then
        return false, "config must be a table"
    end
    self.config = deep_copy(cfg)
    return true, self.config
end

function Pipeline:getConfig()
    return deep_copy(self.config or {})
end

function Pipeline:getBaseConfig()
    return deep_copy(self.base_config or {})
end

-- Lua pipelines share the single native current model.
-- ONNX carries inference graphs; native checkpoints also support training resume.
function Pipeline:save(path, format, options)
    if not self.model then return false, "Modèle non construit" end
    return Mimir.Serialization.save(path, format or save_format(path), options)
end

function Pipeline:load(path, format, options)
    if not self.model then
        local ok, err = Mimir.Model.create_empty(self.name, self.config)
        if not ok then return false, err end
    end
    local ok, err = Mimir.Serialization.load(path, format or "auto", options)
    if not ok then return false, err end
    self.model = true
    if not options or options.apply_model_config ~= false then
        self.config = Mimir.Model.get_config()
    end
    return true
end

-- Pipeline générique basé sur le registre d'architectures.
-- Permet d'utiliser une nouvelle architecture sans changer ce module.
function Pipeline.FromRegistry(model_type, config, options)
    config = config or {}
    options = options or {}

    local arch = tostring(model_type or "")
    if arch == "" then
        return nil, "model_type requis"
    end

    local fallback = options.fallback_config or {}
    local allowed = options.allowed_keys
    local cfg
    if type(allowed) == "table" then
        cfg = build_config(arch, config, allowed, fallback, options.legacy_mapper)
    else
        cfg = Mimir.Architectures.default_config(arch) or {}
        for k, v in pairs(fallback) do
            if cfg[k] == nil then cfg[k] = v end
        end
        for k, v in pairs(config) do cfg[k] = v end
    end

    local pipe = Pipeline:new((options.name or (arch .. "_pipeline")), cfg)
    pipe.arch = arch
    pipe.base_config = deep_copy(Mimir.Architectures.default_config(arch) or cfg)

    pipe.build = function(self)
        if options.create_tokenizer == true then
            local vocab = self.config.vocab_size or self.config.max_vocab
            if type(vocab) == "number" and vocab > 0 then
                local ok_tok, err_tok = Mimir.Tokenizer.create(vocab)
                if not ok_tok then return false, err_tok end
                self.tokenizer = true
            end
        end

        local ok_create, err_create = Mimir.Model.create(self.arch, self.config)
        if not ok_create then return false, err_create end

        local ok_dt, err_dt = apply_model_dtype(self.config)
        if ok_dt == false then return false, err_dt end

        local ok_build, params_or_err = allocate_init(self.config.init, self.config.seed)
        if not ok_build then return false, params_or_err end

        self.model = true
        return true, params_or_err
    end

    pipe.train = function(self, dataset_path, epochs, lr)
        if not self.model then
            return false, "Modèle non construit"
        end
        if dataset_path ~= nil and dataset_path ~= "" then
            local ok_ds, err_ds = Mimir.Dataset.load(dataset_path)
            if not ok_ds then return false, err_ds end
        end
        local ok_train, err_train = Mimir.Model.train(epochs or 10, lr or 0.0003)
        if not ok_train then return false, err_train end
        self.trained = true
        return true
    end

    pipe.infer = function(self, input)
        return Mimir.Model.infer(input)
    end

    return pipe
end

-- Constructeurs de pipelines spécialisés

-- Pipeline Transformer (GPT, BERT, etc.)
function Pipeline.Transformer(config)
    config = config or {}

    local allowed = {
        -- TransformerConfig
        "seq_len", "d_model", "vocab_size", "padding_idx", "num_layers", "num_heads", "mlp_hidden", "output_dim", "causal",
        -- ModelConfig (communs)
        "dropout", "optimizer", "beta1", "beta2", "epsilon", "weight_decay", "min_lr", "decay_rate", "decay_steps", "warmup_steps", "decay_strategy",
    }

    local function legacy_map(cfg, user)
        if user.max_seq_len ~= nil and user.seq_len == nil then cfg.seq_len = user.max_seq_len end
        if user.embed_dim ~= nil and user.d_model == nil then cfg.d_model = user.embed_dim end
        if user.d_ff ~= nil and user.mlp_hidden == nil then cfg.mlp_hidden = user.d_ff end
        if user.model_type == "decoder" and user.causal == nil then cfg.causal = true end
        if user.model_type == "encoder" and user.causal == nil then cfg.causal = false end
    end

    local fallback = {
        vocab_size = 50000,
        seq_len = 512,
        d_model = 768,
        num_layers = 12,
        num_heads = 12,
        mlp_hidden = 3072,
        dropout = 0.1,
        causal = true,
    }

    local cfg = build_config("transformer", config, allowed, fallback, legacy_map)
    local pipe = Pipeline:new("transformer_pipeline", cfg)
    pipe.arch = "transformer"
    pipe.base_config = deep_copy(Mimir.Architectures.default_config("transformer") or cfg)

    pipe.build = function(self)
        -- Créer tokenizer
        local ok_tok, err_tok = Mimir.Tokenizer.create(self.config.vocab_size)
        if not ok_tok then
            return false, err_tok
        end
        self.tokenizer = true

        -- Créer modèle
        local ok_create, err_create = Mimir.Model.create("transformer", self.config)
        if not ok_create then
            return false, err_create
        end
        local ok_dt, err_dt = apply_model_dtype(self.config)
        if ok_dt == false then
            return false, err_dt
        end

        local ok_build, params_or_err = allocate_init(self.config.init, self.config.seed)
        if not ok_build then
            return false, params_or_err
        end

        self.model = true
        return true, params_or_err
    end

    pipe.train = function(self, dataset_path, epochs, lr)
        if not self.model then
            return false
        end

        -- Charger dataset
        local ok_ds, err_ds = Mimir.Dataset.load(dataset_path)
        if not ok_ds then
            return false, err_ds
        end
        local ok_sequences, err_sequences = Mimir.Dataset.prepare_sequences(self.config.seq_len)
        if not ok_sequences then return false, err_sequences end

        -- Entraîner
        local ok_train, err_train = Mimir.Model.train(epochs or 10, lr or 0.0003)
        if not ok_train then
            return false, err_train
        end

        self.trained = true
        return true
    end

    pipe.generate = function(self, prompt, max_length)
        return Mimir.Model.infer(prompt)
    end

    return pipe
end

-- Pipeline UNet (Segmentation, génération d'images)
function Pipeline.UNet(config)
    config = config or {}

    local allowed = {
        "image_w", "image_h", "image_c", "base_channels", "depth",
        "dropout", "optimizer", "beta1", "beta2", "epsilon", "weight_decay", "min_lr", "decay_rate", "decay_steps", "warmup_steps", "decay_strategy",
    }

    local function legacy_map(cfg, user)
        if user.image_size ~= nil and (user.image_w == nil and user.image_h == nil) then
            cfg.image_w = user.image_size
            cfg.image_h = user.image_size
        end
        if user.input_channels ~= nil and user.image_c == nil then cfg.image_c = user.input_channels end
        if user.num_levels ~= nil and user.depth == nil then cfg.depth = user.num_levels end
    end

    local fallback = { image_w = 256, image_h = 256, image_c = 3, base_channels = 64, depth = 4, dropout = 0.0 }
    local cfg = build_config("unet", config, allowed, fallback, legacy_map)
    local pipe = Pipeline:new("unet_pipeline", cfg)
    pipe.arch = "unet"
    pipe.base_config = deep_copy(Mimir.Architectures.default_config("unet") or cfg)

    pipe.build = function(self)
        local ok_create, err_create = Mimir.Model.create("unet", self.config)
        if not ok_create then
            return false, err_create
        end
        local ok_dt, err_dt = apply_model_dtype(self.config)
        if ok_dt == false then
            return false, err_dt
        end

        local ok_build, params_or_err = allocate_init(self.config.init, self.config.seed)
        if not ok_build then
            return false, params_or_err
        end

        self.model = true
        return true, params_or_err
    end

    pipe.train = function(self, dataset_path, epochs, lr)
        if not self.model then
            return false
        end

        local ok_ds, err_ds = Mimir.Dataset.load(dataset_path)
        if not ok_ds then
            return false, err_ds
        end
        local ok_train, err_train = Mimir.Model.train(epochs or 50, lr or 0.001)
        if not ok_train then
            return false, err_train
        end

        self.trained = true
        return true
    end

    pipe.segment = function(self, image_path)
        if not self.model then
            return nil, "Modèle non construit"
        end

        -- Inférence pour segmentation
        return Mimir.Model.infer(image_path)
    end

    return pipe
end

-- Pipeline VAE (Variational Autoencoder)
function Pipeline.VAE(config)
    config = config or {}

    local allowed = {
        "image_w", "image_h", "image_c", "latent_dim", "hidden_dim",
        "dropout", "optimizer", "beta1", "beta2", "epsilon", "weight_decay", "min_lr", "decay_rate", "decay_steps", "warmup_steps", "decay_strategy",
    }

    local function legacy_map(cfg, user)
        -- Compat: input_dim=784 -> 28x28x1 (si carré parfait)
        if type(user.input_dim) == "number" and (user.image_w == nil and user.image_h == nil and user.image_c == nil) then
            local s = math.floor(math.sqrt(user.input_dim))
            if s * s == user.input_dim then
                cfg.image_w = s
                cfg.image_h = s
                cfg.image_c = 1
            end
        end
        if type(user.hidden_dims) == "table" and user.hidden_dim == nil then
            cfg.hidden_dim = tonumber(user.hidden_dims[1]) or cfg.hidden_dim
        end
    end

    local fallback = { image_w = 28, image_h = 28, image_c = 1, latent_dim = 128, hidden_dim = 256 }
    local cfg = build_config("vae", config, allowed, fallback, legacy_map)
    local pipe = Pipeline:new("vae_pipeline", cfg)
    pipe.arch = "vae"
    pipe.base_config = deep_copy(Mimir.Architectures.default_config("vae") or cfg)

    pipe.build = function(self)
        local ok_create, err_create = Mimir.Model.create("vae", self.config)
        if not ok_create then
            return false, err_create
        end
        local ok_dt, err_dt = apply_model_dtype(self.config)
        if ok_dt == false then
            return false, err_dt
        end

        local ok_build, params_or_err = allocate_init(self.config.init, self.config.seed)
        if not ok_build then
            return false, params_or_err
        end

        self.model = true
        return true, params_or_err
    end

    pipe.train = function(self, dataset_path, epochs, lr)
        local ok_ds, err_ds = Mimir.Dataset.load(dataset_path)
        if not ok_ds then
            return false, err_ds
        end
        local ok_train, err_train = Mimir.Model.train(epochs or 100, lr or 0.001)
        if not ok_train then
            return false, err_train
        end

        self.trained = true
        return true
    end

    pipe.encode = function(self, input)
        -- Encoder vers espace latent
        return Mimir.Model.forward(input)
    end

    pipe.decode = function(self, latent)
        -- Décoder depuis espace latent
        return Mimir.Model.infer(latent)
    end

    pipe.generate = function(self, num_samples)
        -- Générer depuis bruit aléatoire
        local samples = {}
        for i = 1, num_samples do
            table.insert(samples, Mimir.Model.infer(""))
        end
        return samples
    end

    return pipe
end

-- Pipeline ViT (Vision Transformer)
function Pipeline.ViT(config)
    config = config or {}

    local allowed = {
        "num_tokens", "d_model", "num_layers", "num_heads", "mlp_hidden", "output_dim", "causal",
        "dropout", "optimizer", "beta1", "beta2", "epsilon", "weight_decay", "min_lr", "decay_rate", "decay_steps", "warmup_steps", "decay_strategy",
    }

    local function legacy_map(cfg, user)
        if user.embed_dim ~= nil and user.d_model == nil then cfg.d_model = user.embed_dim end
        if user.d_ff ~= nil and user.mlp_hidden == nil then cfg.mlp_hidden = user.d_ff end

        -- Compat: image_size/patch_size -> num_tokens
        if user.num_tokens == nil and type(user.image_size) == "number" and type(user.patch_size) == "number" then
            local patches = user.image_size / user.patch_size
            if patches == math.floor(patches) then
                cfg.num_tokens = patches * patches
            end
        end

        -- Compat: num_classes -> output_dim
        if user.num_classes ~= nil and user.output_dim == nil then cfg.output_dim = user.num_classes end
    end

    local fallback = { num_tokens = 196, d_model = 768, num_layers = 12, num_heads = 12, mlp_hidden = 3072, output_dim = 1000, dropout = 0.1, causal = false }
    local cfg = build_config("vit", config, allowed, fallback, legacy_map)
    local pipe = Pipeline:new("vit_pipeline", cfg)
    pipe.arch = "vit"
    pipe.base_config = deep_copy(Mimir.Architectures.default_config("vit") or cfg)

    pipe.build = function(self)
        local ok_create, err_create = Mimir.Model.create("vit", self.config)
        if not ok_create then
            return false, err_create
        end
        local ok_dt, err_dt = apply_model_dtype(self.config)
        if ok_dt == false then
            return false, err_dt
        end

        local ok_build, params_or_err = allocate_init(self.config.init, self.config.seed)
        if not ok_build then
            return false, params_or_err
        end

        self.model = true
        return true, params_or_err
    end

    pipe.train = function(self, dataset_path, epochs, lr)
        local ok_ds, err_ds = Mimir.Dataset.load(dataset_path)
        if not ok_ds then
            return false, err_ds
        end
        local ok_train, err_train = Mimir.Model.train(epochs or 300, lr or 0.001)
        if not ok_train then
            return false, err_train
        end

        self.trained = true
        return true
    end

    pipe.classify = function(self, image_path)
        return Mimir.Model.infer(image_path)
    end

    return pipe
end

-- Pipeline GAN (Generative Adversarial Network)
function Pipeline.GAN(config)
    local pipe = Pipeline:new("gan_pipeline", config)
    pipe.build = function(self)
        return false, "GAN: nécessite 2 modèles simultanés (non supporté)"
    end
    pipe.train = function(self, dataset_path, epochs, lr)
        return false, "GAN: nécessite 2 modèles simultanés (non supporté)"
    end
    pipe.generate = function(self, num_samples)
        return nil, "GAN: nécessite 2 modèles simultanés (non supporté)"
    end
    return pipe
end

-- Pipeline Diffusion (Stable Diffusion style)
function Pipeline.Diffusion(config)
    config = config or {}

    local allowed = {
        "image_w", "image_h", "image_c", "time_dim", "hidden_dim",
        "dropout", "optimizer", "beta1", "beta2", "epsilon", "weight_decay", "min_lr", "decay_rate", "decay_steps", "warmup_steps", "decay_strategy",
    }

    local function legacy_map(cfg, user)
        if user.image_size ~= nil and (user.image_w == nil and user.image_h == nil) then
            cfg.image_w = user.image_size
            cfg.image_h = user.image_size
        end
        if user.image_channels ~= nil and user.image_c == nil then cfg.image_c = user.image_channels end
        if user.model_channels ~= nil and user.hidden_dim == nil then cfg.hidden_dim = user.model_channels end
        -- NOTE: timesteps n'est pas mappé automatiquement: la config officielle utilise time_dim (dimension embedding)
    end

    local fallback = { image_w = 256, image_h = 256, image_c = 3, time_dim = 256, hidden_dim = 128 }
    local cfg = build_config("diffusion", config, allowed, fallback, legacy_map)
    local pipe = Pipeline:new("diffusion_pipeline", cfg)
    pipe.arch = "diffusion"
    pipe.base_config = deep_copy(Mimir.Architectures.default_config("diffusion") or cfg)

    pipe.build = function(self)
        local ok_create, err_create = Mimir.Model.create("diffusion", self.config)
        if not ok_create then
            return false, err_create
        end
        local ok_dt, err_dt = apply_model_dtype(self.config)
        if ok_dt == false then
            return false, err_dt
        end

        local ok_build, params_or_err = allocate_init(self.config.init, self.config.seed)
        if not ok_build then
            return false, params_or_err
        end

        self.model = true
        return true, params_or_err
    end

    pipe.train = function(self, dataset_path, epochs, lr)
        local ok_ds, err_ds = Mimir.Dataset.load(dataset_path)
        if not ok_ds then
            return false, err_ds
        end
        local ok_train, err_train = Mimir.Model.train(epochs or 1000, lr or 0.0001)
        if not ok_train then
            return false, err_train
        end

        self.trained = true
        return true
    end

    pipe.generate = function(self, prompt, num_steps)

        return Mimir.Model.infer(prompt)
    end

    return pipe
end

-- Pipeline ResNet (Classification)
function Pipeline.ResNet(config)
    config = config or {}

    local allowed = {
        "image_w", "image_h", "image_c", "base_channels", "num_classes", "blocks1", "blocks2", "blocks3", "blocks4",
        "dropout", "optimizer", "beta1", "beta2", "epsilon", "weight_decay", "min_lr", "decay_rate", "decay_steps", "warmup_steps", "decay_strategy",
    }

    local function legacy_map(cfg, user)
        if type(user.layers) == "table" then
            if user.blocks1 == nil then cfg.blocks1 = tonumber(user.layers[1]) or cfg.blocks1 end
            if user.blocks2 == nil then cfg.blocks2 = tonumber(user.layers[2]) or cfg.blocks2 end
            if user.blocks3 == nil then cfg.blocks3 = tonumber(user.layers[3]) or cfg.blocks3 end
            if user.blocks4 == nil then cfg.blocks4 = tonumber(user.layers[4]) or cfg.blocks4 end
        end
        if user.input_size ~= nil and (user.image_w == nil and user.image_h == nil) then
            cfg.image_w = user.input_size
            cfg.image_h = user.input_size
        end
        if user.image_channels ~= nil and user.image_c == nil then cfg.image_c = user.image_channels end
    end

    local fallback = { image_w = 224, image_h = 224, image_c = 3, base_channels = 64, num_classes = 1000, blocks1 = 3, blocks2 = 4, blocks3 = 6, blocks4 = 3 }
    local cfg = build_config("resnet", config, allowed, fallback, legacy_map)
    local pipe = Pipeline:new("resnet_pipeline", cfg)
    pipe.arch = "resnet"
    pipe.base_config = deep_copy(Mimir.Architectures.default_config("resnet") or cfg)

    pipe.build = function(self)
        local ok_create, err_create = Mimir.Model.create("resnet", self.config)
        if not ok_create then
            return false, err_create
        end
        local ok_dt, err_dt = apply_model_dtype(self.config)
        if ok_dt == false then
            return false, err_dt
        end

        local ok_build, params_or_err = allocate_init(self.config.init, self.config.seed)
        if not ok_build then
            return false, params_or_err
        end

        self.model = true
        return true, params_or_err
    end

    pipe.train = function(self, dataset_path, epochs, lr)
        local ok_ds, err_ds = Mimir.Dataset.load(dataset_path)
        if not ok_ds then
            return false, err_ds
        end
        local ok_train, err_train = Mimir.Model.train(epochs or 90, lr or 0.1)
        if not ok_train then
            return false, err_train
        end

        self.trained = true
        return true
    end

    pipe.classify = function(self, image_path)
        return Mimir.Model.infer(image_path)
    end

    return pipe
end

-- Pipeline MobileNet (Mobile/Edge)
function Pipeline.MobileNet(config)
    config = config or {}

    local allowed = {
        "image_w", "image_h", "image_c", "base_channels", "num_classes",
        "dropout", "optimizer", "beta1", "beta2", "epsilon", "weight_decay", "min_lr", "decay_rate", "decay_steps", "warmup_steps", "decay_strategy",
    }

    local function legacy_map(cfg, user)
        if user.input_size ~= nil and (user.image_w == nil and user.image_h == nil) then
            cfg.image_w = user.input_size
            cfg.image_h = user.input_size
        end
        if user.image_channels ~= nil and user.image_c == nil then cfg.image_c = user.image_channels end
    end

    local fallback = { image_w = 224, image_h = 224, image_c = 3, base_channels = 32, num_classes = 1000 }
    local cfg = build_config("mobilenet", config, allowed, fallback, legacy_map)
    local pipe = Pipeline:new("mobilenet_pipeline", cfg)
    pipe.arch = "mobilenet"
    pipe.base_config = deep_copy(Mimir.Architectures.default_config("mobilenet") or cfg)

    pipe.build = function(self)
        local ok_create, err_create = Mimir.Model.create("mobilenet", self.config)
        if not ok_create then
            return false, err_create
        end
        local ok_dt, err_dt = apply_model_dtype(self.config)
        if ok_dt == false then
            return false, err_dt
        end

        local ok_build, params_or_err = allocate_init(self.config.init, self.config.seed)
        if not ok_build then
            return false, params_or_err
        end

        self.model = true
        return true, params_or_err
    end

    pipe.train = function(self, dataset_path, epochs, lr)
        local ok_ds, err_ds = Mimir.Dataset.load(dataset_path)
        if not ok_ds then
            return false, err_ds
        end
        local ok_train, err_train = Mimir.Model.train(epochs or 150, lr or 0.045)
        if not ok_train then
            return false, err_train
        end

        self.trained = true
        return true
    end

    pipe.classify = function(self, image_path)
        return Mimir.Model.infer(image_path)
    end

    return pipe
end

-- Pipeline Manager - Gestion de plusieurs pipelines

---@class PipelineManagerAPI
local PipelineManager = {}
PipelineManager.__index = PipelineManager

function PipelineManager:new()
    local self = setmetatable({}, PipelineManager)
    self.pipelines = {}
    return self
end

function PipelineManager:add(name, pipeline)
    self.pipelines[name] = pipeline
end

function PipelineManager:get(name)
    return self.pipelines[name]
end

function PipelineManager:list()
    for name, pipe in pairs(self.pipelines) do
        print(name, pipe.model and "built" or "unbuilt", pipe.trained and "trained" or "")
    end
end

function PipelineManager:save_all(base_path)
    for name, pipe in pairs(self.pipelines) do
        if pipe.model and pipe.save then
            local path = base_path .. "/" .. name
            local ok, err = pipe:save(path)
            if not ok then return false, err end
        end
    end
    return true
end

-- Exports

return {
    Pipeline = Pipeline,
    PipelineManager = PipelineManager,
    FromRegistry = Pipeline.FromRegistry,

    -- Constructeurs directs
    Transformer = Pipeline.Transformer,
    UNet = Pipeline.UNet,
    VAE = Pipeline.VAE,
    ViT = Pipeline.ViT,
    GAN = Pipeline.GAN,
    Diffusion = Pipeline.Diffusion,
    ResNet = Pipeline.ResNet,
    MobileNet = Pipeline.MobileNet
}
