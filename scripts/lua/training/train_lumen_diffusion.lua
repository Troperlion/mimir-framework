#!/usr/bin/env lua
-- Fusions train/inference et calibration activées par défaut via le lanceur :
--   ./run_mimir.sh --lua scripts/lua/training/train_lumen_diffusion.lua -- <options>
-- Désactivation : MIMIR_PLANNER_FUSION=0 ./run_mimir.sh ...
-- Sélection entraînement : --item-type {all | annoted | no-annoted | described}.
-- Annotations : --annotations, --annotation-relations, --annotation-masks,
--   --annotation-skeletons, --annotation-tracks (booléens ; --no-... pour désactiver).
---@diagnostic disable: undefined-field, need-check-nil

-- Aide explicite avant tout chargement du modèle ou du dataset.
local Help = dofile(ROOTWORK.."/scripts/lua/modules/help_cli.lua")
Help.auto_exit_help({
  script_path = ROOTWORK.."/scripts/lua/training/train_lumen_diffusion.lua",
  description = "Entraînement natif Lumen. Les valeurs non fournies proviennent de la configuration JSON. Les booléens acceptent --no-<option>. Les réglages VAE doivent respecter le checkpoint chargé.",
  options = {
    {flags = "--annotation-masks", description = "Active la supervision des masques annotés (booléen)."},
    {flags = "--annotation-relations", description = "Active la supervision des relations annotées (booléen)."},
    {flags = "--annotation-skeletons", description = "Active la supervision des squelettes annotés (booléen)."},
    {flags = "--annotation-tracks", description = "Active la supervision des éléments suivis (booléen)."},
    {flags = "--annotations", description = "Active globalement la supervision des annotations (booléen)."},
    {flags = "--bbox-loss-weight", description = "Poids de la perte associée aux boîtes englobantes."},
    {flags = "--beta-end", description = "Valeur finale du calendrier de bruit de diffusion."},
    {flags = "--beta-start", description = "Valeur initiale du calendrier de bruit de diffusion."},
    {flags = "--cache", description = "Chemin du cache des données ; défaut : dataset_cache.json dans le dataset."},
    {flags = "--text-only-probability", description = "Part des exemples décrits entraînés avec le texte seul, sans contexte annoté (défaut 0.5)."},
    {flags = "--cfg-dropout", description = "Probabilité de supprimer le conditionnement texte pendant l’entraînement."},
    {flags = "--config", description = "Configuration JSON ; défaut : configs/lumen_diffusion.json."},
    {flags = "--csv-file", description = "Alias du chemin du fichier CSV de métriques."},
    {flags = "--csv-path", description = "Fichier CSV ; défaut : loss_history.csv dans le dossier --out."},
    {flags = "--dataset", description = "Ancien alias du chemin du dataset."},
    {flags = "--dataset-index", description = "Fichier dataset.index.json ou dossier contenant cet index."},
    {flags = "--dataset-profile", description = "Profil à sélectionner dans l’index du dataset."},
    {flags = "--dataset-root", description = "Dossier source du dataset, alternative à --dataset-index."},
    {flags = "--dataset-split", description = "Split d’entraînement ; seule la valeur train est acceptée."},
    {flags = "--depth", description = "Nombre de blocs du transformeur de diffusion."},
    {flags = "--diffusion-steps", description = "Nombre de pas du calendrier de diffusion."},
    {flags = "--dynamic-text-seq-len", description = "Adapte la longueur du contexte texte au prompt (booléen)."},
    {flags = "--epochs", description = "Nombre d’époques d’entraînement."},
    {flags = "--hidden-size", description = "Dimension des représentations internes du DiT."},
    {flags = "--image-c", description = "Nombre de canaux des images."},
    {flags = "--image-h", description = "Hauteur des images en pixels ; doit respecter le contrat du VAE."},
    {flags = "--image-w", description = "Largeur des images en pixels ; doit respecter le contrat du VAE."},
    {flags = "--init", description = "Méthode d’initialisation des poids ; défaut : xavier."},
    {flags = "--item-type", description = "Sélection entraînement : all, annoted, no-annoted ou described (description primaire/alternative non vide). Validation décrite uniquement avec described, annotée sinon."},
    {flags = "--kl-beta", description = "Coefficient de la régularisation KL."},
    {flags = "--kl-warmup-steps", description = "Nombre de pas de montée progressive du coefficient KL."},
    {flags = "--latent-c", description = "Nombre de canaux latents ; doit correspondre au VAE."},
    {flags = "--latent-h", description = "Hauteur de la grille latente ; doit correspondre au VAE."},
    {flags = "--latent-w", description = "Largeur de la grille latente ; doit correspondre au VAE."},
    {flags = "--logf-every", description = "Intervalle de journalisation, en étapes."},
    {flags = "--lr", description = "Taux d’apprentissage initial."},
    {flags = "--lr-decay", description = "Décroissance du LR : none (défaut), cosine, linear, step ou exponential ; distincte du scheduler de diffusion."},
    {flags = "--lr-total-steps", description = "Horizon cosine/linear ; défaut : nombre d’items train multiplié par les époques, conservé à la reprise."},
    {flags = "--lr-min", description = "LR minimum avant facteur de feedback ; défaut : 10 % du LR initial."},
    {flags = "--lr-decay-rate", description = "Facteur de décroissance step/exponential ; défaut : 0.95."},
    {flags = "--lr-decay-steps", description = "Intervalle de décroissance step/exponential ; défaut : 100."},
    {flags = "--lr-warmup-steps", description = "Alias de warmup-steps pour la montée du taux d’apprentissage."},
    {flags = "--max-items", description = "Limite d’items du dataset ; 0 : aucune limite."},
    {flags = "--max-patch-tokens", description = "Nombre maximal de tokens de patches autorisé."},
    {flags = "--max-vocab", description = "Taille maximale du vocabulaire du tokenizer."},
    {flags = "--mlp-ratio", description = "Rapport entre dimension du MLP et dimension cachée."},
    {flags = "--num-heads", description = "Nombre de têtes d’attention du DiT."},
    {flags = "--optimizer", description = "Nom de l’optimiseur natif Mímir."},
    {flags = "--out", description = "Dossier des checkpoints et sorties ; défaut : checkpoints/lumen_diffusion."},
    {flags = "--patch-size", description = "Taille des patches dans la grille latente."},
    {flags = "--prepare-tokenizer-only", description = "Prépare et sauvegarde le tokenizer puis quitte (booléen)."},
    {flags = "--preview-timestep", description = "Pas de diffusion utilisé pour les aperçus."},
    {flags = "--reflection", description = "Active la réflexion du conditionneur CausalLM (booléen)."},
    {flags = "--text-causal-trainable", description = "Fine-tune le conditionneur causal et sa réflexion avec la loss Lumen (booléen, défaut false). Modifiable en reprise ; VAE toujours gelé."},
    {flags = "--prediction-type", description = "Cible du diffuseur : sample (latent propre) ou epsilon. Conservée en reprise ; sample évite l’amplification des erreurs epsilon."},
    {flags = "--require-tokenizer", description = "Exige un tokenizer existant (booléen)."},
    {flags = "--resume-new-dataset", description = "Avec --resume : conserve poids, optimiseur, tokenizer et compteur global ; réinitialise ordre, époque, position et statistiques de validation pour le nouveau dataset."},
    {flags = "--resume", description = "Chemin du checkpoint Lumen à reprendre."},
    {flags = "--sampler", description = "Sampler choisi à la création du modèle ; remplace cfg.sampler."},
    {flags = "--scheduler", description = "Scheduler choisi à la création du modèle ; remplace cfg.scheduler."},
    {flags = "--save-every", description = "Intervalle de sauvegarde en étapes ; 0 désactive les sauvegardes périodiques."},
    {flags = "--seed", description = "Graine aléatoire du run."},
    {flags = "--text-causal-checkpoint", description = "Checkpoint du conditionneur CausalLM préentraîné."},
    {flags = "--text-conditioning", description = "Type de conditionneur texte : causal_lm, vae_text ou t5."},
    {flags = "--text-layers", description = "Nombre de couches de la branche texte configurée."},
    {flags = "--text-seq-len", description = "Longueur du contexte texte : auto ou entier positif."},
    {flags = "--text-t5-checkpoint", description = "Checkpoint du conditionneur T5."},
    {flags = "--text-vae-checkpoint", description = "Checkpoint du conditionneur VAEText."},
    {flags = "--tokenizer", description = "Chemin du tokenizer à charger ou sauvegarder."},
    {flags = "--tokenizer-bpe-merges", description = "Nombre de fusions BPE lors de la préparation du tokenizer."},
    {flags = "--txt-seq-len", description = "Alias de text-seq-len."},
    {flags = "--vae-attn", description = "Active l’attention du VAE configuré (booléen)."},
    {flags = "--vae-attn-heads", description = "Nombre de têtes d’attention du VAE."},
    {flags = "--vae-attn-max-tokens", description = "Limite de tokens pour l’attention du VAE."},
    {flags = "--vae-base-channels", description = "Nombre de canaux de base du VAE."},
    {flags = "--vae-checkpoint", description = "Checkpoint du VAE image utilisé pour encoder et décoder."},
    {flags = "--vae-dec-gn-groups", description = "Nombre de groupes GroupNorm du décodeur VAE."},
    {flags = "--vae-dec-norm", description = "Type de normalisation du décodeur VAE."},
    {flags = "--vae-decoder-upsample", description = "Méthode de suréchantillonnage du décodeur VAE."},
    {flags = "--vae-enc-gn-groups", description = "Nombre de groupes GroupNorm de l’encodeur VAE."},
    {flags = "--vae-enc-norm", description = "Type de normalisation de l’encodeur VAE."},
    {flags = "--vae-encoder-prior", description = "Active le prior de l’encodeur VAE (booléen)."},
    {flags = "--vae-resnet", description = "Active les blocs résiduels du VAE (booléen)."},
    {flags = "--vae-resnet-max-tokens", description = "Limite de tokens pour les blocs résiduels du VAE."},
    {flags = "--vae-scale", description = "Facteur de normalisation des latents VAE ; 0 demande la calibration."},
    {flags = "--vae-shift", description = "Décalage appliqué à la normalisation des latents VAE."},
    {flags = "--vae-stochastic-latent", description = "Active l’échantillonnage stochastique des latents (booléen)."},
    {flags = "--vae-use-skip-connections", description = "Active les connexions de saut du VAE (booléen)."},
    {flags = "--validation-ema-alpha", description = "Coefficient de lissage exponentiel du score de validation."},
    {flags = "--validation-every-epochs", description = "Intervalle de validation en époques ; 0 désactive cet intervalle."},
    {flags = "--validation-sampler", description = "Sampler natif pour la génération de validation (ex. dpmpp_2m_sde)."},
    {flags = "--validation-scheduler", description = "Scheduler de validation (ex. karras)."},
    {flags = "--validation-sample-steps", description = "Étapes de génération depuis les annotations pendant la validation (défaut : 30)."},
    {flags = "--validation-guidance", description = "Guidage du contexte annoté en validation (défaut : 1)."},
    {flags = "--validation-every-steps", description = "Intervalle de validation en étapes ; 0 désactive cet intervalle."},
    {flags = "--validation-feedback", description = "Adapte le taux d’apprentissage aux résultats de validation (booléen)."},
    {flags = "--validation-holdout", description = "Réserve les items de validation hors entraînement (booléen)."},
    {flags = "--validation-improve-threshold", description = "Seuil d’amélioration du score de validation."},
    {flags = "--validation-items", description = "Nombre d’items annotés utilisés pour la validation."},
    {flags = "--validation-lr-scale-max", description = "Borne supérieure du multiplicateur de taux d’apprentissage."},
    {flags = "--validation-lr-scale-min", description = "Borne inférieure du multiplicateur de taux d’apprentissage."},
    {flags = "--validation-penalty-factor", description = "Facteur de réduction du taux lors d’une pénalité de validation."},
    {flags = "--validation-reward-factor", description = "Facteur de hausse du taux lors d’une amélioration."},
    {flags = "--validation-save-best", description = "Sauvegarde le meilleur checkpoint de validation (booléen)."},
    {flags = "--viz", description = "Active l’interface de visualisation (booléen)."},
    {flags = "--warmup-steps", description = "Nombre de pas de montée progressive du taux d’apprentissage."},
    {flags = "--weight-decay", description = "Coefficient de décroissance des poids."},
    {flags = "--validation-feedback-min-steps", description = "Nombre minimal de pas avant activation du feedback de validation."},
    {flags = "--validation-epsilon-weight", description = "Poids de l’erreur de prédiction du bruit dans le score de validation."},
    {flags = "--validation-reconstruction-weight", description = "Poids de la reconstruction dans le score de validation."},
    {flags = "--validation-penalty-patience", description = "Nombre de validations avant application d’une pénalité."},
    {flags = "--validation-max-penalties", description = "Nombre maximal de pénalités de validation."},
    {flags = "--vae-calibration-items", description = "Nombre d’images utilisées pour calibrer les latents VAE."},
    {flags = "--relation-primary-weight", description = "Poids des relations de rôle primary."},
    {flags = "--relation-secondary-weight", description = "Poids des relations de rôle secondary."},
    {flags = "--relation-other-weight", description = "Poids des relations de rôle other."},
  },
})

local Args = assert(loadfile(ROOTWORK.."/scripts/lua/modules/args.lua"))({defer_monitor = true})
local FS = dofile(ROOTWORK.."/scripts/lua/modules/fs.lua")
local BaseTok = dofile(ROOTWORK.."/scripts/lua/modules/base_tokenizer.lua")
local Checkpoint = dofile(ROOTWORK.."/scripts/lua/modules/checkpoint_resume.lua")
local opts = Args.parse(arg, {defer_monitor = true}) or {}
local Annotations = dofile(ROOTWORK.."/scripts/lua/modules/lumen_annotations.lua")
local TrainingDataset = dofile((ROOTWORK or ".").."/scripts/lua/modules/training_dataset.lua")

local function logf(format, ...)
  log(string.format(format, ...))
end

local function die(message)
  error(tostring(message), 0)
end

local function check(ok, err, operation)
  if not ok then die(operation .. ": " .. tostring(err or "échec")) end
end

local function is_finite(value)
  return type(value) == "number" and value == value and
    value > -math.huge and value < math.huge
end

-- Les API mémoire Mímir expriment cette limite en Gio (1024^3 octets).
-- Configurer les protections avant le chargement des données et des modèles.
local memory_limit_gb = 10
check(Mimir.Memory.config({
  max_ram_gb = memory_limit_gb,
  enable_compression = true,
  enable_statistics = true,
}), nil, "Memory.config")
local memory_ok, memory_err = Mimir.MemoryGuard.setLimit(memory_limit_gb)
check(memory_ok, memory_err, "MemoryGuard.setLimit")
logf("RAM Mímir : limite %d Gio, garde strict et éviction disque activés", memory_limit_gb)

local config_path = Args.get_str(opts, "config", "configs/lumen_diffusion.json")
local document, config_err = read_json(config_path)
if type(document) ~= "table" then die("configuration: " .. tostring(config_err)) end

local cfg = document.lumen_diffusion or {}
if opts.sampler~=nil then cfg.sampler=Args.get_str(opts,"sampler",nil) end
if opts.scheduler~=nil then cfg.scheduler=Args.get_str(opts,"scheduler",nil) end
local configured_sampling
if cfg.sampler or cfg.scheduler or cfg.sampling then
  configured_sampling={}
  for k,v in pairs(cfg.sampling or {}) do configured_sampling[k]=v end
  configured_sampling.sampler=cfg.sampler or configured_sampling.sampler
  configured_sampling.scheduler=cfg.scheduler or configured_sampling.scheduler
end
local training = document.training or {}
local tokenizer_cfg = document.tokenizer or {}
local viz_enabled = Args.get_bool(opts, "viz", false)
local output_dir = Args.get_str(opts, "out", "checkpoints/lumen_diffusion")
-- Le moniteur doit recevoir le chemin propre à ce run avant son démarrage.
-- Conserver les chemins explicitement fournis via --csv-path ou --csv-file.
if opts["csv-path"] == nil and opts["csv-file"] == nil then
  opts["csv-path"] = FS.join(output_dir, "loss_history.csv")
end
Args.start_monitor(opts)

if viz_enabled then
  local ok_viz, viz_err = Mimir.Viz.create(document)
  check(ok_viz, viz_err, "Viz.create")
  check(Mimir.Viz.set_validation({ enabled = true }), nil,
    "Viz.set_validation(enabled)")
  logf("interface VIZ activée")
end

local dataset_selection = TrainingDataset.resolve(opts, {aliases={"dataset","dataset-root"},
  config=document.dataset,formats={"annotated_images_v1"}})
local dataset_root = dataset_selection.source

local tokenizer_path = Args.get_str(opts, "tokenizer", tokenizer_cfg.path or
  "checkpoint/base_tokenizer/tokenizer.json")
local require_tokenizer = Args.get_bool(opts, "require-tokenizer", false)
-- Capacity is derived from additions during hydration, never from a base/default cap.
local tokenizer_bpe_merges = math.max(0, Args.get_int(opts,"tokenizer-bpe-merges",1000))
if opts["max-vocab"] then logf("--max-vocab=%s ignoré : capacité issue de l'hydratation ou du checkpoint",tostring(opts["max-vocab"])) end
local resume_path = Args.get_str(opts, "resume", "")
local prepare_tokenizer_only = Args.get_bool(opts, "prepare-tokenizer-only", false)
if resume_path == "0" or resume_path == "false" or resume_path == "off" or
    resume_path == "none" then
  resume_path = ""
end
local checkpoint_vocab_size = nil
local saved_annotation_policy = nil
local saved_item_type = nil
local migrate_legacy_graph = false
if resume_path ~= "" then
  local requested_resume = resume_path
  resume_path = Checkpoint.resolve_dir(resume_path)
  if not resume_path then
    local requested_architecture = FS.join(requested_resume, "model", "architecture.json")
    if FS.file_exists(requested_architecture) then
      local ok_arch, saved_arch = pcall(read_json, requested_architecture)
      if ok_arch and type(saved_arch) == "table" and type(saved_arch.model_config) == "table" and
         saved_arch.model_config.type == "lumen_diffusion" and
         not FS.file_exists(FS.join(requested_resume, "tokenizer", "tokenizer.json")) then
        die("Tokenizer du checkpoint Lumen introuvable : " .. FS.join(requested_resume, "tokenizer", "tokenizer.json"))
      end
    end
    die("--resume ne contient aucun checkpoint Lumen publié complet")
  end
  local architecture, architecture_err=read_json(FS.join(resume_path,"model","architecture.json"))
  local saved=type(architecture)=="table" and architecture.model_config
  if type(saved)~="table" or saved.type~="lumen_diffusion" then
    die("Checkpoint Lumen invalide : "..tostring(architecture_err or "model_config absent ou incompatible"))
  end
  -- The saved geometry, frozen encoders and VAE calibration define the weights
  -- being resumed. CLI overrides below still apply to the requested run.
  for key, value in pairs(saved) do cfg[key] = value end
  cfg.prediction_type = saved.prediction_type or "epsilon"
  local dtype_aliases = {F32="float32", F16="float16", BF16="bfloat16", FP32="float32", FP16="float16"}
  if cfg.dtype then cfg.dtype = dtype_aliases[tostring(cfg.dtype):upper()] or cfg.dtype end
  migrate_legacy_graph = (tonumber(saved.architecture_version) or 0) < 7
  if configured_sampling then
    cfg.sampler = configured_sampling.sampler or cfg.sampler
    cfg.scheduler = configured_sampling.scheduler or cfg.scheduler
  end
  checkpoint_vocab_size=tonumber(saved.vocab_size)
  if not checkpoint_vocab_size or checkpoint_vocab_size<1 then die("vocab_size absent du checkpoint Lumen") end
  saved_annotation_policy=Annotations.policy(nil,saved.annotation_training)
  if saved.training_item_type~=nil then saved_item_type=Annotations.item_type(saved.training_item_type)
  elseif type(saved.training_state)=="table" and saved.training_state.training_count then saved_item_type="all" end
end
local item_type=Annotations.item_type(Args.get_str(opts,"item-type",saved_item_type or training.item_type or "all"))
if saved_item_type and item_type~=saved_item_type then
  die("reprise incompatible: --item-type diffère du checkpoint ("..saved_item_type..")")
end
cfg.training_item_type=item_type
local function validation_eligible(item)
  if item_type=="described" then return Annotations.has_description(item) end
  return Annotations.has_annotations(item)
end
logf("sélection entraînement: item-type=%s ; validation: items %s uniquement",
  item_type,item_type=="described" and "décrits" or "annotés")
local annotation_policy=Annotations.policy(opts,saved_annotation_policy or training.annotations)
if saved_annotation_policy and not Annotations.same_policy(annotation_policy,saved_annotation_policy) then
  die("reprise incompatible: les options d'annotations diffèrent du checkpoint")
end
cfg.annotation_training=annotation_policy
logf("annotations actives: enabled=%s relations=%s masks=%s skeletons=%s tracks=%s",
  tostring(annotation_policy.enabled),tostring(annotation_policy.enabled and annotation_policy.relations),
  tostring(annotation_policy.enabled and annotation_policy.masks),tostring(annotation_policy.enabled and annotation_policy.skeletons),
  tostring(annotation_policy.enabled and annotation_policy.tracks))
local text_conditioning = Args.get_str(opts, "text-conditioning", cfg.text_causal_checkpoint and "causal_lm" or "vae_text")
if text_conditioning ~= "vae_text" and text_conditioning ~= "transformer" and text_conditioning ~= "t5" and text_conditioning ~= "causal_lm" then die("--text-conditioning: vae_text, transformer, t5 ou causal_lm attendu") end
local text_vae_path = Args.get_str(opts, "text-vae-checkpoint", cfg.text_vae_checkpoint or "checkpoint/vae_text_trained")
local text_t5_path = Args.get_str(opts, "text-t5-checkpoint", cfg.text_t5_checkpoint or "checkpoint/t5/final")
if text_conditioning ~= "t5" then text_t5_path = "" end
if text_conditioning ~= "vae_text" then text_vae_path = "" end
if resume_path ~= "" then
  local architecture = read_json(FS.join(resume_path, "model", "architecture.json"))
  text_vae_path = architecture.model_config.text_vae_checkpoint or ""
  text_t5_path = architecture.model_config.text_t5_checkpoint or ""
  cfg.text_seq_len = architecture.model_config.text_seq_len
  cfg.dynamic_text_seq_len = architecture.model_config.dynamic_text_seq_len
elseif not prepare_tokenizer_only and text_conditioning == "vae_text" then
  text_vae_path = Checkpoint.resolve_dir(text_vae_path)
  if not text_vae_path then die("--text-vae-checkpoint requis: entraînez d'abord train_vae_texte.lua sur des contextes naturels") end
end
local text_vae_config = nil
local text_causal_path = Args.get_str(opts, "text-causal-checkpoint", cfg.text_causal_checkpoint or "")
if text_conditioning ~= "causal_lm" then text_causal_path = "" end
if text_conditioning == "causal_lm" and text_causal_path == "" and resume_path == "" then
  die("--text-causal-checkpoint requis pour causal_lm")
end
if resume_path ~= "" then
  local architecture = read_json(FS.join(resume_path, "model", "architecture.json"))
  text_causal_path = architecture.model_config.text_causal_checkpoint or ""
end
if text_causal_path ~= "" and resume_path == "" and not prepare_tokenizer_only then
  text_causal_path = Checkpoint.resolve_dir(text_causal_path)
  if not text_causal_path then die("Checkpoint CausalLM introuvable") end
  local architecture = read_json(FS.join(text_causal_path, "model", "architecture.json"))
  text_vae_config = type(architecture) == "table" and architecture.model_config
  if type(text_vae_config) ~= "table" or text_vae_config.type ~= "causal_lm" then die("Checkpoint CausalLM invalide") end
  tokenizer_path = FS.join(text_causal_path, "tokenizer", "tokenizer.json")
  require_tokenizer = true
end
cfg.text_causal_checkpoint = text_causal_path
local saved_prediction_type=cfg.prediction_type or "epsilon"
cfg.prediction_type=Args.get_str(opts,"prediction-type",saved_prediction_type)
if cfg.prediction_type~="epsilon" and cfg.prediction_type~="sample" then
  die("--prediction-type doit valoir epsilon ou sample")
end
if resume_path~="" and cfg.prediction_type~=saved_prediction_type then
  die("--prediction-type incompatible avec le checkpoint : nouvelle tête de prédiction, démarrer un nouveau run")
end
cfg.text_causal_trainable = Args.get_bool(opts, "text-causal-trainable", cfg.text_causal_trainable == true)
if cfg.text_causal_trainable and text_causal_path == "" then
  die("--text-causal-trainable nécessite --text-conditioning causal_lm et un checkpoint causal")
end
if text_causal_path ~= "" then
  logf("conditionneur causal: %s (réflexion incluse si activée)", cfg.text_causal_trainable and "fine-tuning avec la loss Lumen" or "gelé")
end
cfg.reflection = Args.get_bool(opts, "reflection", cfg.reflection ~= false)
if resume_path ~= "" then
  local architecture = read_json(FS.join(resume_path, "model", "architecture.json"))
  cfg.reflection = architecture.model_config.reflection ~= false
end
if text_t5_path ~= "" and resume_path == "" and not prepare_tokenizer_only then
  text_t5_path = Checkpoint.resolve_dir(text_t5_path)
  if not text_t5_path then die("--text-t5-checkpoint requis: entraînez train_t5.lua") end
  local architecture = read_json(FS.join(text_t5_path, "model", "architecture.json"))
  text_vae_config = type(architecture) == "table" and architecture.model_config
  if type(text_vae_config) ~= "table" or text_vae_config.type ~= "t5" then die("Checkpoint T5 invalide") end
  tokenizer_path = FS.join(text_t5_path, "tokenizer", "tokenizer.json")
  require_tokenizer = true
end
cfg.text_t5_checkpoint = text_t5_path
if text_vae_path ~= "" and resume_path == "" and not prepare_tokenizer_only then
  local architecture = read_json(FS.join(text_vae_path, "model", "architecture.json"))
  text_vae_config = type(architecture) == "table" and architecture.model_config
  if type(text_vae_config) ~= "table" or text_vae_config.type ~= "vae_text" then die("Checkpoint VAEText invalide") end
  tokenizer_path = FS.join(text_vae_path, "tokenizer", "tokenizer.json")
  require_tokenizer = true
end
cfg.text_vae_checkpoint = text_vae_path
local epochs = math.max(1, Args.get_int(opts, "epochs", training.epochs or 10))
local learning_rate = Args.get_num(opts, "lr", training.learning_rate or 1e-4)
local optimizer = Args.get_str(opts, "optimizer", training.optimizer or "adamw")
local weight_decay = Args.get_num(opts, "weight-decay", training.weight_decay or 0.01)
local text_only_probability = Args.get_num(opts, "text-only-probability", training.text_only_probability or 0.5)
local cfg_dropout = Args.get_num(opts, "cfg-dropout", training.cfg_dropout or 0.1)
local warmup_steps = math.max(0, Args.get_int(opts, "warmup-steps",
  Args.get_int(opts, "lr-warmup-steps", Args.get_int(opts, "lr-warmup_steps", training.warmup_steps or 100))))
local lr_decay_strategy = Args.get_str(opts, "lr-decay",
  training.lr_decay_strategy or training.decay_strategy or cfg.lr_decay_strategy or cfg.decay_strategy or "none"):lower()
local configured_lr_total_steps = tonumber(training.lr_total_steps)
if not configured_lr_total_steps or configured_lr_total_steps<=0 then configured_lr_total_steps=cfg.lr_total_steps or 0 end
local lr_total_steps = Args.get_int(opts, "lr-total-steps", configured_lr_total_steps)
local lr_min = Args.get_num(opts, "lr-min", training.lr_min or training.min_lr or cfg.lr_min or cfg.min_lr or learning_rate * .1)
local lr_decay_rate = Args.get_num(opts, "lr-decay-rate", training.lr_decay_rate or cfg.lr_decay_rate or .95)
local lr_decay_steps = Args.get_int(opts, "lr-decay-steps", training.lr_decay_steps or cfg.lr_decay_steps or 100)
local requested_kl_beta = math.max(0.0, Args.get_num(opts, "kl-beta",
  training.kl_beta or cfg.kl_beta or 0.0))
local requested_kl_warmup_steps = math.max(0, Args.get_int(opts, "kl-warmup-steps",
  Args.get_int(opts, "kl-warmup_steps",
    training.kl_warmup_steps or cfg.kl_warmup_steps or 0)))
local kl_beta = 0.0
local kl_warmup_steps = 0
if requested_kl_beta > 0.0 then
  logf("--kl-beta=%.8g ignoré: Lumen entraîne epsilon avec MSE pure",
    requested_kl_beta)
end
local log_every = math.max(1, Args.get_int(opts, "logf-every", training.log_every or 10))
local save_every = math.max(0, Args.get_int(opts, "save-every", training.save_every or 500))
local max_items = math.max(0, Args.get_int(opts, "max-items", training.max_items or 0))
local vae_calibration_items = math.max(1, Args.get_int(opts,
  "vae-calibration-items", training.vae_calibration_items or 100))
local seed = Args.get_int(opts, "seed", cfg.seed or 1337)
local validation_sample_steps = Args.get_int(opts, "validation-sample-steps", training.validation_sample_steps or 30)
local validation_guidance = Args.get_num(opts, "validation-guidance", training.validation_guidance or 1.0)
if validation_sample_steps < 1 then die("--validation-sample-steps doit être positif") end
if not is_finite(validation_guidance) or validation_guidance < 0 then die("--validation-guidance doit être fini et positif ou nul") end
local validation_every_steps = math.max(0, Args.get_int(opts, "validation-every-steps",
  training.validation_every_steps or 100))
local validation_every_epochs = math.max(0, Args.get_int(opts, "validation-every-epochs",
  training.validation_every_epochs or 1))
local validation_items = math.max(0, Args.get_int(opts, "validation-items",
  training.validation_items or 4))
local validation_holdout = Args.get_bool(opts, "validation-holdout",
  training.validation_holdout ~= false)
local validation_feedback_enabled = Args.get_bool(opts, "validation-feedback",
  training.validation_feedback_enabled ~= false)
local validation_reward_factor = Args.get_num(opts, "validation-reward-factor",
  training.validation_reward_factor or 1.05)
local validation_penalty_factor = Args.get_num(opts, "validation-penalty-factor",
  training.validation_penalty_factor or 0.70)
local validation_lr_scale_min = Args.get_num(opts, "validation-lr-scale-min",
  training.validation_lr_scale_min or 0.10)
local validation_lr_scale_max = Args.get_num(opts, "validation-lr-scale-max",
  training.validation_lr_scale_max or 1.50)
local validation_improve_threshold = Args.get_num(opts, "validation-improve-threshold",
  training.validation_improve_threshold or 0.001)
local validation_feedback_min_steps = math.max(0, Args.get_int(opts,
  "validation-feedback-min-steps", training.validation_feedback_min_steps or 0))
local validation_epsilon_weight = math.max(0.0, Args.get_num(opts,
  "validation-epsilon-weight", training.validation_epsilon_weight or 0.0))
local validation_reconstruction_weight = math.max(0.0, Args.get_num(opts,
  "validation-reconstruction-weight", training.validation_reconstruction_weight or 1.0))
local validation_ema_alpha = Args.get_num(opts, "validation-ema-alpha",
  training.validation_ema_alpha or 0.25)
local validation_penalty_patience = math.max(1, Args.get_int(opts,
  "validation-penalty-patience", training.validation_penalty_patience or 2))
local validation_max_penalties = math.max(0, Args.get_int(opts,
  "validation-max-penalties", training.validation_max_penalties or 0))
local validation_save_best = Args.get_bool(opts, "validation-save-best",
  training.validation_save_best ~= false)

local validation_monitor_available = false
if type(Mimir.Viz.set_validation) == "function" then
  validation_monitor_available = Mimir.Viz.set_validation({
    enabled = validation_items > 0 and
      (validation_every_steps > 0 or validation_every_epochs > 0)
  })
end

if not is_finite(learning_rate) or learning_rate <= 0 then die("--lr doit être fini et strictement positif") end
if not ({none=true,cosine=true,linear=true,step=true,exponential=true})[lr_decay_strategy] then die("--lr-decay invalide") end
if not is_finite(lr_min) or lr_min<0 or lr_min>learning_rate then die("--lr-min doit être dans [0, lr]") end
if not is_finite(lr_decay_rate) or lr_decay_rate<=0 or lr_decay_rate>1 then die("--lr-decay-rate doit être dans ]0, 1]") end
if lr_decay_steps<1 or lr_total_steps<0 then die("horizon/intervalle du LR invalide") end
if not is_finite(text_only_probability) or text_only_probability<0 or text_only_probability>1 then die("--text-only-probability doit être dans [0,1]") end
if cfg_dropout < 0 or cfg_dropout > 1 then die("--cfg-dropout doit être dans [0,1]") end
if validation_reward_factor < 1 then die("--validation-reward-factor doit être >= 1") end
if validation_penalty_factor <= 0 or validation_penalty_factor > 1 then
  die("--validation-penalty-factor doit être dans ]0,1]")
end
if validation_lr_scale_min <= 0 or validation_lr_scale_max < validation_lr_scale_min then
  die("bornes validation-lr-scale invalides")
end
if validation_improve_threshold < 0 then
  die("--validation-improve-threshold doit être positif")
end
if validation_epsilon_weight + validation_reconstruction_weight <= 0 then
  die("au moins un poids de validation doit être strictement positif")
end
if validation_ema_alpha <= 0 or validation_ema_alpha > 1 then
  die("--validation-ema-alpha doit être dans ]0,1]")
end

cfg.image_w = Args.get_int(opts, "image-w", cfg.image_w or 512)
cfg.image_h = Args.get_int(opts, "image-h", cfg.image_h or 512)
cfg.image_c = Args.get_int(opts, "image-c", cfg.image_c or 3)
cfg.latent_w = Args.get_int(opts, "latent-w", cfg.latent_w or 64)
cfg.latent_h = Args.get_int(opts, "latent-h", cfg.latent_h or 64)
cfg.latent_c = Args.get_int(opts, "latent-c", cfg.latent_c or 4)
cfg.vae_checkpoint = Args.get_str(opts, "vae-checkpoint", cfg.vae_checkpoint or "")
cfg.vae_base_channels = Args.get_int(opts, "vae-base-channels", cfg.vae_base_channels or 16)
cfg.vae_stochastic_latent = Args.get_bool(opts, "vae-stochastic-latent",
  cfg.vae_stochastic_latent ~= false)
cfg.vae_resnet = Args.get_bool(opts, "vae-resnet", cfg.vae_resnet ~= false)
cfg.vae_attention = Args.get_bool(opts, "vae-attn", cfg.vae_attention ~= false)
cfg.vae_use_skip_connections = Args.get_bool(opts, "vae-use-skip-connections",
  cfg.vae_use_skip_connections ~= false)
cfg.vae_use_encoder_prior = Args.get_bool(opts, "vae-encoder-prior",
  cfg.vae_use_encoder_prior ~= false)
cfg.vae_enc_norm = Args.get_str(opts, "vae-enc-norm", cfg.vae_enc_norm or "none")
cfg.vae_dec_norm = Args.get_str(opts, "vae-dec-norm", cfg.vae_dec_norm or "groupnorm")
cfg.vae_decoder_upsample = Args.get_str(opts, "vae-decoder-upsample",
  cfg.vae_decoder_upsample or "nearest_conv")
cfg.vae_enc_gn_groups = Args.get_int(opts, "vae-enc-gn-groups", cfg.vae_enc_gn_groups or 16)
cfg.vae_dec_gn_groups = Args.get_int(opts, "vae-dec-gn-groups", cfg.vae_dec_gn_groups or 32)
cfg.vae_attn_heads = Args.get_int(opts, "vae-attn-heads", cfg.vae_attn_heads or 4)
cfg.vae_attn_max_tokens = Args.get_int(opts, "vae-attn-max-tokens",
  cfg.vae_attn_max_tokens or 4096)
cfg.vae_resnet_max_tokens = Args.get_int(opts, "vae-resnet-max-tokens",
  cfg.vae_resnet_max_tokens or 4096)
cfg.vae_scale = Args.get_num(opts, "vae-scale", cfg.vae_scale or 0.0)
cfg.vae_shift = Args.get_num(opts, "vae-shift", cfg.vae_shift or 0.0)
cfg.preview_timestep = Args.get_int(opts, "preview-timestep", cfg.preview_timestep or 50)
cfg.patch_size = Args.get_int(opts, "patch-size", cfg.patch_size or 4)
cfg.hidden_size = Args.get_int(opts, "hidden-size", cfg.hidden_size or 384)
cfg.depth = Args.get_int(opts, "depth", cfg.depth or 8)
cfg.mlp_ratio = Args.get_num(opts, "mlp-ratio", cfg.mlp_ratio or 4.0)
-- This is the reference positional table size; active length follows each prompt.
local text_length = opts["text-seq-len"] or opts["txt-seq-len"] or "auto"
if tostring(text_length):lower()=="auto" or tonumber(text_length)==0 then
  cfg.text_seq_len = math.max(1,tonumber(cfg.text_seq_len) or 77)
else
  cfg.text_seq_len = tonumber(text_length)
  if not cfg.text_seq_len or cfg.text_seq_len%1~=0 then die("--text-seq-len doit être auto ou un entier positif") end
end
cfg.dynamic_text_seq_len = Args.get_bool(opts,"dynamic-text-seq-len",cfg.dynamic_text_seq_len ~= false)
if text_vae_config then
  cfg.text_seq_len = assert(tonumber(text_vae_config.seq_len))
  if text_vae_config.type ~= "causal_lm" then cfg.dynamic_text_seq_len = false end
end
cfg.text_layers = Args.get_int(opts, "text-layers", cfg.text_layers or 2)
cfg.num_heads = Args.get_int(opts, "num-heads", cfg.num_heads or 8)
cfg.diffusion_steps = Args.get_int(opts, "diffusion-steps", cfg.diffusion_steps or 1000)
cfg.beta_start = Args.get_num(opts, "beta-start", cfg.beta_start or 0.00085)
cfg.beta_end = Args.get_num(opts, "beta-end", cfg.beta_end or 0.012)
if cfg.vae_checkpoint == "" and not prepare_tokenizer_only then
  die("--vae-checkpoint est requis (dossier epoch_* du VAEConv entraîné)")
end
if not prepare_tokenizer_only then
  local resolved_vae_checkpoint = Checkpoint.resolve_dir(cfg.vae_checkpoint)
  if not resolved_vae_checkpoint then
    die("--vae-checkpoint ne contient aucun checkpoint VAEConv exploitable: " ..
      cfg.vae_checkpoint)
  end
  if resolved_vae_checkpoint ~= cfg.vae_checkpoint then
    logf("checkpoint VAE résolu: " .. resolved_vae_checkpoint)
    cfg.vae_checkpoint = resolved_vae_checkpoint
  end
  -- The frozen decoder owns the output geometry. Resolve it before loading
  -- or resizing dataset images; CLI image dimensions cannot resize its graph.
  local vae_architecture,vae_error=read_json(FS.join(cfg.vae_checkpoint,"model","architecture.json"))
  local vae_config=type(vae_architecture)=="table" and vae_architecture.model_config
  if type(vae_config)~="table" then die("configuration VAE introuvable : "..tostring(vae_error or cfg.vae_checkpoint)) end
  local requested_w,requested_h=cfg.image_w,cfg.image_h
  for _,key in ipairs({"image_w","image_h","image_c","latent_w","latent_h","latent_c"}) do
    local value=tonumber(vae_config[key])
    if not value or value<=0 or value%1~=0 then die("dimension VAE invalide ou absente : "..key) end
    cfg[key]=value
  end
  logf("sortie décodeur VAE prioritaire: %dx%dx%d ; image demandée: %dx%d ; latent: %dx%dx%d",
    cfg.image_w,cfg.image_h,cfg.image_c,requested_w,requested_h,cfg.latent_w,cfg.latent_h,cfg.latent_c)
end
if cfg.hidden_size < 1 or cfg.depth < 1 or cfg.mlp_ratio < 1 then
  die("--hidden-size, --depth et --mlp-ratio doivent être positifs")
end
if cfg.text_seq_len < 1 or cfg.text_layers < 1 or cfg.num_heads < 1 then
  die("--text-seq-len, --text-layers et --num-heads doivent être positifs")
end
if cfg.hidden_size % cfg.num_heads ~= 0 then
  die("--num-heads doit diviser exactement --hidden-size")
end
if cfg.diffusion_steps < 2 then die("--diffusion-steps doit être >= 2") end
if cfg.beta_start <= 0 or cfg.beta_start >= 1 or
    cfg.beta_end < cfg.beta_start or cfg.beta_end >= 1 then
  die("--beta-start et --beta-end doivent vérifier 0 < start <= end < 1")
end
local max_patch_tokens = math.max(1, Args.get_int(opts, "max-patch-tokens", 1024))

cfg.weight_decay = weight_decay
cfg.beta1 = training.beta1 or 0.9
cfg.beta2 = training.beta2 or 0.999
cfg.epsilon = training.epsilon or 1e-8
cfg.kl_beta = kl_beta
cfg.kl_warmup_steps = kl_warmup_steps
cfg.seed = seed
-- cfg.vocab_size is assigned after tokenizer hydration/loading.
local bbox_loss_weight = Args.get_num(opts, "bbox-loss-weight", training.bbox_loss_weight or cfg.bbox_loss_weight or 1.0)
if not is_finite(bbox_loss_weight) or bbox_loss_weight < 0 then die("--bbox-loss-weight doit être fini et >= 0") end
cfg.bbox_loss_weight = bbox_loss_weight
for role, default in pairs({primary=3.0, secondary=2.0, other=1.0}) do
  local key = "relation_" .. role .. "_weight"
  cfg[key] = Args.get_num(opts, "relation-" .. role .. "-weight", training[key] or cfg[key] or default)
  if not is_finite(cfg[key]) or cfg[key] < 0 then die("--relation-" .. role .. "-weight doit être fini et >= 0") end
end

local function convert_image_channels(rgb)
  if cfg.image_c == 3 then return rgb end
  local converted = {}
  for index = 1, #rgb, 3 do
    local red = tonumber(rgb[index]) or 0
    local green = tonumber(rgb[index + 1]) or 0
    local blue = tonumber(rgb[index + 2]) or 0
    if cfg.image_c == 1 then
      converted[#converted + 1] = math.floor(
        0.299 * red + 0.587 * green + 0.114 * blue + 0.5)
    else
      converted[#converted + 1] = red
      converted[#converted + 1] = green
      converted[#converted + 1] = blue
      converted[#converted + 1] = 255
    end
  end
  return converted
end

local skipped_images = 0

local function release_dataset_item(index)
  local ok, err = Mimir.Dataset.release(index)
  if not ok then
    die("Dataset.release(" .. index .. "): " .. tostring(err or "échec"))
  end
end

local function get_image_item(index, phase)
  local item, item_err = Mimir.Dataset.get(index)
  if type(item) == "table" and type(item.image) == "table" then
    if phase=="validation" and not validation_eligible(item) then
      release_dataset_item(index)
      logf("validation: item sans %s ignoré, index=%d",
        item_type=="described" and "description" or "annotation",index)
      return nil
    end
    return Annotations.apply(item,annotation_policy)
  end
  skipped_images = skipped_images + 1
  local path = type(item) == "table" and item.image_file or nil
  release_dataset_item(index)
  logf(
    "image ignorée (%s): index=%d path=%s erreur=%s",
    phase, index, tostring(path or "?"),
    tostring(item_err or "décodage ou allocation impossible"))
  return nil
end

if resume_path ~= "" then
  local resume_tokenizer_path=FS.join(resume_path,"tokenizer","tokenizer.json")
  if not FS.file_exists(resume_tokenizer_path) then die("Tokenizer du checkpoint Lumen introuvable : "..resume_tokenizer_path) end
  local ok_tokenizer,tokenizer_err=Mimir.Tokenizer.load(resume_tokenizer_path)
  check(ok_tokenizer,tokenizer_err,"Tokenizer.load(checkpoint Lumen)")
  logf("tokenizer de reprise conservé : %s vocab=%d capacité=%d",resume_tokenizer_path,Mimir.Tokenizer.vocab_size(),Mimir.Tokenizer.get_max_vocab())
else
  local ok_tokenizer,tokenizer_err=BaseTok.load_base({path=tokenizer_path,max_vocab=7,require=require_tokenizer})
  check(ok_tokenizer,tokenizer_err,"Tokenizer.load_or_create")
end

local cache_path = Args.get_str(opts, "cache", FS.join(dataset_selection.root, "dataset_cache.json"))
-- A single image modality is sufficient: missing annotations train with an
-- empty conditioning prompt, rather than silently dropping the sample.
local ok_dataset, dataset_count_or_error = TrainingDataset.load(
  dataset_selection, cfg.image_w, cfg.image_h, 1, true, cache_path, 10240, true)
check(ok_dataset, dataset_count_or_error, "Dataset.load")
local dataset_total = tonumber(dataset_count_or_error) or 0
local dataset_count = dataset_total
if max_items > 0 then dataset_count = math.min(dataset_count, max_items) end
if dataset_count < 1 then
  die("dataset vide; images attendues, avec ou sans annotations JSON ou texte")
end
local indexed_validation = dataset_selection.metadata and dataset_selection.metadata.splits and
  dataset_selection.metadata.splits.validation or {}
local external_validation = #indexed_validation > 0
local validation_pool = {}
local training_indices,validation_indices={},{}
local validation_source = external_validation and "index.validation" or (validation_holdout and "train.holdout" or "train")
local annotated={}
if item_type~="all" or (not external_validation and validation_items>0) then
  for index=1,dataset_count do
    local item,err=Mimir.Dataset.get(index,false)
    check(type(item)=="table",err,"Dataset.get(item eligibility)")
    if validation_eligible(item) then annotated[#annotated+1]=index end
    release_dataset_item(index)
  end
end
training_indices,validation_indices=Annotations.partition(dataset_count,annotated,
  external_validation and 0 or validation_items,not external_validation and validation_holdout,item_type)
local validation_count=external_validation and math.min(validation_items,#indexed_validation) or #validation_indices
local training_count=#training_indices
if training_count<1 then die("aucun item d’entraînement compatible avec --item-type="..item_type) end
if lr_decay_strategy=="cosine" or lr_decay_strategy=="linear" then
  if lr_total_steps==0 then
    local saved_schedule_state=type(cfg.training_state)=="table" and cfg.training_state or {}
    local completed=resume_path~="" and math.max(0,math.floor(tonumber(saved_schedule_state.global_step) or 0)) or 0
    local position=resume_path~="" and math.max(1,math.floor(tonumber(saved_schedule_state.next_position) or 1)) or 1
    if Args.get_bool(opts,"resume-new-dataset",false) then position=1 end
    lr_total_steps=completed+training_count*epochs-(position-1)
  end
  if lr_total_steps<=warmup_steps then die("--lr-total-steps doit dépasser --warmup-steps") end
else
  lr_total_steps=0 -- No implicit 1000-update cosine horizon.
end
cfg.lr_base=learning_rate
cfg.lr_decay_strategy=lr_decay_strategy
cfg.lr_total_steps=lr_total_steps
cfg.lr_min=lr_min
cfg.lr_decay_rate=lr_decay_rate
cfg.lr_decay_steps=lr_decay_steps
cfg.lumen_lr_schedule_version=2
logf("LR natif : base=%.7g warmup=%d decay=%s horizon=%d min=%.7g",learning_rate,warmup_steps,lr_decay_strategy,lr_total_steps,lr_min)
local annotation_audit = {}
local effective_annotation_audit = {}
for index=1,training_count do
  local source_index=training_indices[index]
  local item,err=Mimir.Dataset.get(source_index,false)
  check(type(item)=="table",err,"Dataset.get(annotation audit)")
  Annotations.audit(annotation_audit,item)
  Annotations.audit(effective_annotation_audit,Annotations.apply(item,annotation_policy))
  if index%1000==0 then logf("audit annotations: %d/%d",index,training_count) end
  release_dataset_item(source_index)
end
logf("annotations train: items=%d annotés=%d entités=%d polygones=%d OCR=%d squelettes=%d alternatives=%d captions_vérifiées=%d relations_vérifiées=%d",
  annotation_audit.items or 0,annotation_audit.annotated or 0,annotation_audit.entities or 0,
  annotation_audit.polygons or 0,annotation_audit.ocr_regions or 0,annotation_audit.skeletons or 0,
  annotation_audit.alternative_captions or 0,annotation_audit.captions_verified or 0,annotation_audit.relations_verified or 0)
logf("supervision active train: relations=%d polygones=%d masques_raster=%d squelettes=%d éléments_suivis=%d",
  effective_annotation_audit.relations or 0,effective_annotation_audit.polygons or 0,
  effective_annotation_audit.raster_masks or 0,effective_annotation_audit.skeletons or 0,
  effective_annotation_audit.tracked_occurrences or 0)
logf("partition source validation=%s ; test réservé",validation_source)
if validation_items > 0 and validation_count < validation_items then
  logf(
    "validation limitée à %d item(s) annoté(s) disponibles",
    validation_count)
end
logf(
  "partition: train=%d validation=%d holdout=%s",
  training_count, validation_count, tostring(validation_holdout and not external_validation))

local function hydrate_tokenizer(reason)
  local ensure_vocab = Mimir.Tokenizer.ensure_vocab_from_text
  local tokenize_ensure = Mimir.Tokenizer.learn_bpe
  if type(ensure_vocab) ~= "function" or type(tokenize_ensure) ~= "function" then
    die("tokenizer: ensure_vocab_from_text et learn_bpe sont requis")
  end
  local vocab_before = math.floor(tonumber(Mimir.Tokenizer.vocab_size()) or 0)
  local captions = 0
  local corpus = {}
  local errors = 0
  -- The holdout and items excluded by --max-items never compose embeddings or
  -- BPE merges. Training uses precisely these first training_count indices.
  for index = 1, training_count do
    local source_index=training_indices[index]
    local item = Mimir.Dataset.get(source_index, false)
    if type(item)=="table" then item=Annotations.apply(item,annotation_policy) end
    local text = type(item) == "table" and tostring(item.text or "") or ""
    for _,candidate in ipairs(Annotations.captions(text,type(item)=="table" and item.annotation or nil)) do
      text=candidate
      -- Use the exact native conditioning shared with training and validation.
      if type(item) == "table" and type(item.annotation) == "table" then
        local context, context_err = Mimir.Model.conditioning_prompt(text, item.annotation)
        if not context then die("Contexte d’annotation invalide : " .. tostring(context_err)) end
        text = context
      end
      if text ~= "" then
        captions = captions + 1
        -- At most one new token per byte: enough room for this caption's additions,
        -- independently of the capacity serialized in the base tokenizer.
        check(Mimir.Tokenizer.set_max_vocab(Mimir.Tokenizer.vocab_size()+#text),nil,"Tokenizer.grow_for_caption")
        local ok_call, result = pcall(ensure_vocab, text)
        if not ok_call or result == false then
          die("Tokenizer.ensure_vocab_from_text a échoué : " .. tostring(result))
        else
          corpus[#corpus + 1] = text
        end
      end
    end
    release_dataset_item(source_index)
  end
  -- Each BPE merge adds at most one token. Reserve only the learning budget.
  check(Mimir.Tokenizer.set_max_vocab(Mimir.Tokenizer.vocab_size()+tokenizer_bpe_merges),nil,"Tokenizer.grow_for_bpe")
  local ok_bpe, bpe_err = tokenize_ensure(corpus,tokenizer_bpe_merges)
  check(ok_bpe, bpe_err, "Tokenizer.learn_bpe")
  local longest_context = 0
  for _, context in ipairs(corpus) do
    local tokens, token_err = Mimir.Tokenizer.tokenize(context)
    if not tokens then die("Tokenisation du contexte : " .. tostring(token_err)) end
    longest_context = math.max(longest_context, #tokens)
  end
  if not prepare_tokenizer_only and not cfg.dynamic_text_seq_len and longest_context > cfg.text_seq_len then
    die(string.format("Contexte dataset trop long : %d tokens requis ; utilisez --text-seq-len %d (actuel : %d)", longest_context, longest_context, cfg.text_seq_len))
  end
  logf("contexte texte: mode=%s maximum_dataset=%d tokens reference_positions=%d",cfg.dynamic_text_seq_len and "dynamique par entrée" or "fixe",longest_context,cfg.text_seq_len)
  local vocab_after = math.floor(tonumber(Mimir.Tokenizer.vocab_size()) or 0)
  logf(
    "tokenizer hydraté (%s): captions=%d/%d vocab=%d->%d max=%d erreurs=%d",
    reason, captions, training_count, vocab_before, vocab_after,
    Mimir.Tokenizer.get_max_vocab(), errors)
end


if resume_path=="" and not text_vae_config then hydrate_tokenizer("dataset") end
if text_vae_config then
  local actual = Mimir.Tokenizer.vocab_size()
  if (text_vae_config.type == "t5" and actual > text_vae_config.vocab_size) or
     (text_vae_config.type ~= "t5" and actual ~= text_vae_config.vocab_size) then
    die("Tokenizer incompatible avec le checkpoint texte")
  end
end
local tokenizer_vocab_size = math.floor(tonumber(Mimir.Tokenizer.vocab_size()) or 0)
if tokenizer_vocab_size < 7 then
  die("tokenizer incomplet après hydratation: vocab=" .. tokenizer_vocab_size)
end
if resume_path=="" then
  if not text_vae_config then
    check(Mimir.Tokenizer.set_max_vocab(tokenizer_vocab_size),nil,"Tokenizer.freeze_vocab")
  end
  cfg.vocab_size=(text_vae_config and text_vae_config.type == "t5") and text_vae_config.vocab_size or tokenizer_vocab_size
else
  if tokenizer_vocab_size>checkpoint_vocab_size then die("Tokenizer incompatible avec les embeddings du checkpoint Lumen") end
  cfg.vocab_size=checkpoint_vocab_size
end

if not cfg.dynamic_text_seq_len and type(Mimir.Dataset.prepare_sequences) == "function" then
  local ok_sequences, sequences_err =
    Mimir.Dataset.prepare_sequences(cfg.text_seq_len or 77)
  check(ok_sequences, sequences_err, "Dataset.prepare_sequences")
end

check(FS.mkdir_p(output_dir), nil, "FS.mkdir_p(output)")
if resume_path=="" and not text_vae_config then
  local ok_source_save, source_save_err = BaseTok.save_current_as_base(tokenizer_path)
  check(ok_source_save, source_save_err, "Tokenizer.save(source)")
end
local output_tokenizer_path = FS.join(output_dir, "tokenizer.json")
if FS.normalize(output_tokenizer_path) ~= FS.normalize(tokenizer_path) then
  local ok_output_save, output_save_err = Mimir.Tokenizer.save(output_tokenizer_path)
  check(ok_output_save, output_save_err, "Tokenizer.save(output)")
end
logf(
  "tokenizer construit et sérialisé avant modèle: vocab=%d path=%s",
  tokenizer_vocab_size, output_tokenizer_path)
if prepare_tokenizer_only then
  logf("préparation tokenizer terminée; modèle non créé")
  return
end

local indexed_image_w,indexed_image_h=cfg.image_w,cfg.image_h
if not prepare_tokenizer_only then
  local ok_create, create_err = Mimir.Model.create("lumen_diffusion", cfg)
  check(ok_create, create_err, "Model.create")
  local effective_cfg, effective_cfg_err = Mimir.Model.get_config()
  if type(effective_cfg) ~= "table" then
    die("Model.get_config: " .. tostring(effective_cfg_err or "échec"))
  end
  for _, key in ipairs({
    "image_w", "image_h", "image_c", "latent_w", "latent_h", "latent_c",
    "patch_size", "vae_base_channels", "vae_stochastic_latent",
    "vae_latent_spatial_context", "vae_latent_detail_path", "vae_latent_context_channels",
    "vae_resnet", "vae_attention", "vae_use_skip_connections",
    "vae_use_encoder_prior", "vae_enc_norm", "vae_dec_norm",
    "vae_decoder_upsample", "vae_enc_gn_groups", "vae_dec_gn_groups",
    "vae_attn_heads", "vae_attn_max_tokens", "vae_resnet_max_tokens",
  }) do
    if effective_cfg[key] ~= nil then cfg[key] = effective_cfg[key] end
  end
  logf(
    "Lumen adapté au VAE: image=%dx%dx%d latent=%dx%dx%d patch=%d",
    cfg.image_w, cfg.image_h, cfg.image_c,
    cfg.latent_w, cfg.latent_h, cfg.latent_c, cfg.patch_size)
end

if cfg.image_w <= 0 or cfg.image_h <= 0 then
  die("dimensions image effectives invalides")
end
if cfg.latent_w <= 0 or cfg.latent_h <= 0 or cfg.latent_c <= 0 then
  die("dimensions latentes effectives invalides")
end
if cfg.patch_size < 1 or cfg.latent_w % cfg.patch_size ~= 0 or
    cfg.latent_h % cfg.patch_size ~= 0 then
  die("le patch-size effectif doit diviser exactement le latent du VAE")
end
local patch_tokens = (cfg.latent_w / cfg.patch_size) * (cfg.latent_h / cfg.patch_size)
if patch_tokens > max_patch_tokens then
  die(string.format(
    "grille DiT latente effective trop grande: %d tokens (%dx%d, patch=%d); " ..
    "augmentez --patch-size ou explicitement --max-patch-tokens.",
    patch_tokens, cfg.latent_w, cfg.latent_h, cfg.patch_size))
end
if cfg.image_c ~= 1 and cfg.image_c ~= 3 and cfg.image_c ~= 4 then
  die("le nombre de canaux image effectif doit valoir 1, 3 ou 4")
end


-- The native VAE checkpoint can change effective image dimensions. Re-index
-- with those dimensions before decoding images; vocabulary discovery used text only.
if cfg.image_w~=indexed_image_w or cfg.image_h~=indexed_image_h then
  local ok_reload,reloaded=TrainingDataset.load(dataset_selection,cfg.image_w,cfg.image_h,1,true,cache_path,10240,true)
  check(ok_reload,reloaded,"Dataset.load(dimensions VAE)")
  if tonumber(reloaded)~=dataset_total then die("Dataset modifié pendant la préparation du tokenizer") end
end

-- Keep only the requested validation samples in memory; reload train afterwards.
-- No validation/test text contributes to tokenizer hydration or VAE calibration.
if external_validation and validation_count>0 then
  local ok,n=Mimir.Dataset.load(dataset_selection.source,cfg.image_w,cfg.image_h,1,false,nil,10240,true,
    dataset_selection.profile,"validation")
  check(ok,n,"Dataset.load(index.validation)")
  validation_indices={}
  for index=1,n do
    if #validation_pool>=validation_items then break end
    local metadata,err=Mimir.Dataset.get(index,false)
    check(type(metadata)=="table",err,"Dataset.get(index.validation metadata)")
    local annotated=validation_eligible(metadata)
    release_dataset_item(index)
    if annotated then
      local item=get_image_item(index,"validation")
      if item then
        validation_indices[#validation_indices+1]=index
        validation_pool[#validation_pool+1]=item
        release_dataset_item(index)
      end
    end
  end
  validation_count=#validation_pool
  logf("validation index: %d item(s) %s sélectionné(s) / %d demandés",
    validation_count,item_type=="described" and "décrit(s)" or "annoté(s)",validation_items)
  local reloaded,ntrain=TrainingDataset.load(dataset_selection,cfg.image_w,cfg.image_h,1,true,cache_path,10240,true)
  check(reloaded,ntrain,"Dataset.load(train after validation)")
  if tonumber(ntrain)~=dataset_total then die("Dataset modifié pendant la préparation de validation") end
end

local ok_allocate, allocate_err = Mimir.Model.allocate_params()
check(ok_allocate, allocate_err, "Model.allocate_params")

local resume_training_state = nil
if resume_path ~= "" then
  local ok_resume, resume_err = Mimir.Serialization.load(resume_path, "raw_folder", {
    load_tokenizer = true,
    load_encoder = false,
    load_optimizer = true,
    strict_mode = not migrate_legacy_graph,
    -- Older layer metadata would bypass context normalization and residual
    -- gates, and freeze the positional table again. Keep the v7 graph and its
    -- deliberately initialized new parameters while importing matching weights.
    load_layer_metadata = not migrate_legacy_graph,
    apply_model_config = not migrate_legacy_graph,
    validate_checksums = true,
  })
  check(ok_resume, resume_err, "Serialization.load")
  local resumed_config = Mimir.Model.get_config()
  resume_training_state = type(resumed_config) == "table" and resumed_config.training_state or nil
  if migrate_legacy_graph then
    logf("migration Lumen vers v7 : contexte et timestep normalisés, branches résiduelles contrôlées et positions apprenables ; poids, tokenizer et optimiseur existants conservés")
  end
  logf("reprise: " .. resume_path)
else
  local ok_init, init_err =
    Mimir.Model.init_weights(Args.get_str(opts, "init", "xavier"), seed)
  check(ok_init, init_err, "Model.init_weights")
end

if configured_sampling and Mimir.Sampling then
  check(Mimir.Sampling.configure(configured_sampling),nil,"Sampling.configure(model config)")
end

local ok_build, build_err = Mimir.Model.build()
check(ok_build, build_err, "Model.build(tokenizer hydraté)")
logf(
  "loss: " .. cfg.prediction_type .. "_mse (KL/Wasserstein diagnostiques), " ..
  "kl_beta=%.8g kl_warmup_steps=%d",
  cfg.kl_beta, cfg.kl_warmup_steps)

local calibration_count = math.min(vae_calibration_items, training_count)
local ok_calibration, calibration_err = Mimir.Model.lumen_begin_vae_calibration()
check(ok_calibration, calibration_err, "Model.lumen_begin_vae_calibration")
local calibrated_items = 0
local calibration_index = 1
while calibrated_items < calibration_count and calibration_index <= training_count do
  local source_index=training_indices[calibration_index]
  local item = get_image_item(source_index, "calibration")
  if item then
    local stats, add_err = Mimir.Model.lumen_add_vae_calibration_image(
      convert_image_channels(item.image))
    item = nil
    release_dataset_item(source_index)
    if type(stats) ~= "table" then
      die(add_err or "ajout calibration VAE impossible")
    end
    calibrated_items = calibrated_items + 1
  end
  calibration_index = calibration_index + 1
end
if calibrated_items < 1 then
  die("calibration VAE impossible: aucune image décodable dans la partition d'entraînement")
end
local calibration, finish_err = Mimir.Model.lumen_finish_vae_calibration()
if type(calibration) ~= "table" then
  die(finish_err or "finalisation calibration VAE impossible")
end
logf(
  "VAE auto-calibré avant entraînement: items=%d/%d values=%d " ..
  "shift=%.9g scale=%.9g",
  calibration.items or 0, calibration_count, calibration.values or 0,
  calibration.shift or 0.0, calibration.scale or 0.0)

check(Mimir.Serialization.save(FS.join(output_dir, "starttrain.json"), "debug_json", {
  save_tokenizer = true,
  save_encoder = false,
  include_git_info = true,
}), nil, "Serialization.save(starttrain)")

local validation_sampling_signature
if Mimir.Sampling then
  local effective=assert(Mimir.Model.get_config())
  local overrides={sampler=Args.get_str(opts,"validation-sampler",nil),scheduler=Args.get_str(opts,"validation-scheduler",nil)}
  local chosen=assert(Mimir.Sampling.select(effective,overrides))
  local keys={"sampler","scheduler","order","eta","noise_scale","rho","beta_alpha","beta_beta"}
  local signature={tostring(validation_sample_steps),tostring(validation_guidance)}
  for _,key in ipairs(keys)do signature[#signature+1]=tostring(chosen[key]) end
  validation_sampling_signature=table.concat(signature,"|")
end
local saved_loop = type(resume_training_state) == "table" and resume_training_state or {}
if Args.get_bool(opts, "resume-new-dataset", false) then
  if resume_path == "" then die("--resume-new-dataset nécessite --resume PATH") end
  -- Dataset indices, partial losses and validation feedback belong to the old
  -- dataset. Keep the global step aligned with the restored optimizer/schedule.
  saved_loop = {global_step = tonumber(saved_loop.global_step) or 0}
  logf("reprise sur nouveau dataset : poids, optimiseur et tokenizer conservés ; " ..
    "ordre, époque, position, pertes et validation réinitialisés (step=%d)", saved_loop.global_step)
end
-- Historical validation decoded a noised target. Its best score cannot be
-- compared with annotation-only sampling when resuming an older checkpoint.
if migrate_legacy_graph or saved_loop.validation_conditioning ~= "annotations_and_text_to_image" or
    saved_loop.validation_sampling_signature ~= validation_sampling_signature then
  saved_loop.best_validation_score = nil
  saved_loop.validation_score_ema = nil
  saved_loop.validation_bad_rounds = nil
  saved_loop.validation_penalties = nil
  saved_loop.validation_lr_scale = nil
  saved_loop.validation_feedback_step = nil
end
if saved_loop.training_count and saved_loop.training_count ~= training_count then
  die("reprise incompatible: le nombre d'items d'entraînement a changé ; utiliser --resume-new-dataset pour changer de dataset")
end
if saved_loop.seed and saved_loop.seed ~= seed then die("reprise incompatible: seed différent du checkpoint") end
if saved_loop.validation_source and (saved_loop.validation_source~=validation_source or
    saved_loop.validation_count~=validation_count) then die("reprise incompatible: partition validation différente") end
local rng_state = tonumber(saved_loop.rng_state) or ((seed % 2147483646) + 1)
local function random_uniform()
  rng_state = (rng_state * 48271) % 2147483647
  return rng_state / 2147483647
end
local order = saved_loop.order or {}
if #order == 0 then for index = 1, training_count do order[index] = training_indices[index] end end
if #order ~= training_count then die("ordre du dataset invalide dans le checkpoint") end
local allowed,seen={},{}
for _,index in ipairs(training_indices) do allowed[index]=true end
for _,index in ipairs(order) do
  if not allowed[index] or seen[index] then die("reprise incompatible: partition des items annotés de validation modifiée") end
  seen[index]=true
end
if saved_loop.validation_indices then
  if #saved_loop.validation_indices~=#validation_indices then die("reprise incompatible: sélection validation modifiée") end
  for i,index in ipairs(validation_indices) do
    if saved_loop.validation_indices[i]~=index then die("reprise incompatible: sélection validation modifiée") end
  end
end
local global_step = tonumber(saved_loop.global_step) or 0
local running_loss = tonumber(saved_loop.running_loss) or 0.0
local total_loss = tonumber(saved_loop.total_loss) or 0.0
local stop_requested = false
local validation_lr_scale = tonumber(saved_loop.validation_lr_scale) or 1.0
local best_validation_score = tonumber(saved_loop.best_validation_score) or math.huge
local validation_score_ema = tonumber(saved_loop.validation_score_ema)
local validation_bad_rounds = tonumber(saved_loop.validation_bad_rounds) or 0
local validation_penalties = tonumber(saved_loop.validation_penalties) or 0
local validation_feedback_step = tonumber(saved_loop.validation_feedback_step)
local next_epoch = tonumber(saved_loop.next_epoch) or 1
local next_position = tonumber(saved_loop.next_position) or 1

local function save_checkpoint(label)
  local path = FS.join(output_dir, label)
  check(FS.mkdir_p(path), nil, "FS.mkdir_p(" .. label .. ")")
  check(Mimir.Serialization.save(path, "raw_folder", {
    save_optimizer = true,
    training_state = {
      global_step = global_step, next_epoch = next_epoch, next_position = next_position,
      training_count = training_count, order = order, rng_state = rng_state, seed = seed,
      running_loss = running_loss, total_loss = total_loss,
      validation_lr_scale = validation_lr_scale,
      best_validation_score = best_validation_score < math.huge and best_validation_score or nil,
      validation_score_ema = validation_score_ema, validation_bad_rounds = validation_bad_rounds,
      validation_penalties = validation_penalties, validation_feedback_step = validation_feedback_step,
      validation_conditioning = "annotations_and_text_to_image",
      validation_sampling_signature = validation_sampling_signature,
      validation_source = validation_source, validation_count = validation_count, annotation_audit = annotation_audit,
      annotation_policy = annotation_policy, effective_annotation_audit = effective_annotation_audit,
      validation_indices = validation_indices, item_type = item_type,
    },
    save_tokenizer = true,
    save_encoder = false,
    include_checksums = true,
    include_git_info = true,
    include_optimizer_state = true,
  }), nil, "Serialization.save(" .. label .. ")")
  logf("checkpoint: " .. path)
end

local ValidationFeedback = dofile(ROOTWORK.."/scripts/lua/modules/lumen_validation_feedback.lua")

local function run_validation(reason)
  if validation_count < 1 then return nil end
  if validation_monitor_available and type(Mimir.Viz.validation_enabled) == "function" and
      not Mimir.Viz.validation_enabled() then
    return nil
  end
  local target = validation_count
  local total = target
  local loss_sum = 0.0
  local epsilon_zero_sum, epsilon_unweighted_sum, epsilon_rms_sum, epsilon_cosine_sum = 0.0, 0.0, 0.0, 0.0
  local text_reconstruction_mae_sum, text_validation_count = 0.0, 0
  local reconstruction_mae_sum = 0.0
  local reconstruction_mse_sum = 0.0
  local kl_sum = 0.0
  local wasserstein_sum = 0.0
  local entropy_sum = 0.0
  local moment_sum = 0.0
  local spatial_sum = 0.0
  local temporal_sum = 0.0
  Mimir.Viz.set_validation({
    in_progress = true, step = global_step, done = 0, total = total,
    has = false, ok = true, recon = 0.0, kl = 0.0, align = 0.0,
  })
  local done = 0
  local validation_position=#validation_indices
  while done < target and validation_position>=1 do
    local dataset_index=validation_indices[validation_position]
    if validation_monitor_available and type(Mimir.Viz.validation_enabled) == "function" and
        not Mimir.Viz.validation_enabled() then
      Mimir.Viz.set_validation({
        in_progress = false, step = global_step, done = done, total = target,
        has = false, ok = false,
      })
      logf(
        "validation interrompue step=%d items=%d/%d",
        global_step, done, target)
      return nil
    end
    local item
    if external_validation then item=assert(validation_pool[validation_position],"Échantillon validation index manquant")
    else item=get_image_item(dataset_index,"validation") end
    if item then
      local stats, validation_err = Mimir.Model.lumen_validate_step(
        convert_image_channels(item.image), tostring(item.text or ""),
        math.tointeger(seed + dataset_index * 1000003), {
          annotation = item.annotation,
          mask = item.mask,
          sampler = Args.get_str(opts,"validation-sampler",nil),
          scheduler = Args.get_str(opts,"validation-scheduler",nil),
          sample_steps = validation_sample_steps,
          guidance = validation_guidance,
        })
      item = nil
      if not external_validation then release_dataset_item(dataset_index) end
      if type(stats) ~= "table" then
        die(validation_err or "validation diffusion impossible")
      end
      done = done + 1
      loss_sum = loss_sum + stats.loss
      epsilon_zero_sum = epsilon_zero_sum + (stats.epsilon_zero_mse or 0)
      epsilon_unweighted_sum = epsilon_unweighted_sum + (stats.mse_unweighted or stats.loss)
      epsilon_rms_sum = epsilon_rms_sum + (stats.epsilon_rms or 0)
      epsilon_cosine_sum = epsilon_cosine_sum + (stats.epsilon_cosine or 0)
      if stats.has_text_description then
        text_reconstruction_mae_sum = text_reconstruction_mae_sum + stats.text_reconstruction_mae
        text_validation_count = text_validation_count + 1
      end
      reconstruction_mae_sum = reconstruction_mae_sum + stats.reconstruction_mae
      reconstruction_mse_sum = reconstruction_mse_sum + stats.reconstruction_mse
      kl_sum = kl_sum + stats.kl
      wasserstein_sum = wasserstein_sum + stats.wasserstein
      entropy_sum = entropy_sum + stats.entropy_diff
      moment_sum = moment_sum + stats.moment_mismatch
      spatial_sum = spatial_sum + stats.spatial_coherence
      temporal_sum = temporal_sum + stats.temporal_consistency
      Mimir.Viz.set_validation({
        in_progress = true, step = global_step, done = done, total = target,
        has = true, ok = true, recon = reconstruction_mae_sum / done,
        kl = reconstruction_mse_sum / done, align = loss_sum / done,
      })
    end
    validation_position = validation_position - 1
  end
  if done < 1 then
    Mimir.Viz.set_validation({
      in_progress = false, step = global_step, done = 0, total = target,
      has = false, ok = false,
    })
    logf("validation=%s ignorée: aucune image décodable", reason)
    return nil
  end
  total = done
  local epsilon_mse = loss_sum / total
  local epsilon_zero_mse = epsilon_zero_sum / total
  logf("débruitage validation: zero_mse=%.7g mse_ratio=%.7g epsilon_rms=%.7g epsilon_cosine=%.7g",
    epsilon_zero_mse, epsilon_unweighted_sum/total/math.max(1e-12,epsilon_zero_mse),epsilon_rms_sum/total,epsilon_cosine_sum/total)
  local reconstruction_mae = reconstruction_mae_sum / total
  local reconstruction_mse = reconstruction_mse_sum / total
  local kl = kl_sum / total
  local wasserstein = wasserstein_sum / total
  local entropy_diff = entropy_sum / total
  local moment_mismatch = moment_sum / total
  local spatial_coherence = spatial_sum / total
  local temporal_consistency = temporal_sum / total
  local text_reconstruction_mae = text_validation_count>0 and text_reconstruction_mae_sum/text_validation_count or nil
  -- Give plain-prompt generation equal weight to annotated generation.
  local conditioning_mae = text_reconstruction_mae and (text_reconstruction_mae+reconstruction_mae)*0.5 or reconstruction_mae
  logf("validation texte seul: descriptions=%d/%d mae=%s",text_validation_count,total,tostring(text_reconstruction_mae))
  local validation_weight_sum = validation_epsilon_weight +
    validation_reconstruction_weight
  local validation_score =
    (validation_epsilon_weight * epsilon_mse +
     validation_reconstruction_weight * conditioning_mae) /
    validation_weight_sum
  local feedback_state = ValidationFeedback.update({
    ema=validation_score_ema, best=best_validation_score, scale=validation_lr_scale,
    bad=validation_bad_rounds, penalties=validation_penalties, last_step=validation_feedback_step,
  }, validation_score, global_step, {
    enabled=validation_feedback_enabled, min_steps=validation_feedback_min_steps,
    alpha=validation_ema_alpha, threshold=validation_improve_threshold,
    reward=validation_reward_factor, penalty=validation_penalty_factor,
    minimum=validation_lr_scale_min, maximum=validation_lr_scale_max,
    patience=validation_penalty_patience, max_penalties=validation_max_penalties,
  })
  validation_score_ema=feedback_state.ema
  best_validation_score=feedback_state.best
  validation_lr_scale=feedback_state.scale
  validation_bad_rounds=feedback_state.bad
  validation_penalties=feedback_state.penalties
  validation_feedback_step=feedback_state.last_step
  stop_requested=stop_requested or feedback_state.stop
  local feedback, reward_penalty=feedback_state.feedback, feedback_state.signal
  Mimir.Viz.set_validation({
    in_progress = false, step = global_step, done = total, total = total,
    has = true, ok = is_finite(validation_score),
    recon = reconstruction_mae, kl = reconstruction_mse, align = epsilon_mse,
    model_metrics = {
      last_validation_epsilon_mse = epsilon_mse,
      last_validation_epsilon_mse_unweighted = epsilon_unweighted_sum/total,
      last_validation_epsilon_zero_mse = epsilon_zero_mse,
      last_validation_epsilon_ratio = epsilon_unweighted_sum/total/math.max(1e-12,epsilon_zero_mse),
      last_validation_epsilon_rms = epsilon_rms_sum/total,
      last_validation_epsilon_cosine = epsilon_cosine_sum/total,
    },
    feedback = feedback == "EARLY_STOP" and "penalty" or tostring(feedback):lower(),
  })
  if feedback_state.save_best and validation_save_best then save_checkpoint("validation_best") end
  logf(
    "validation=%s conditioning=annotations_to_image step=%d items=%d epsilon_mse=%.7g recon_mae=%.7g " ..
    "recon_mse=%.7g kl=%.7g wa=%.7g entropy=%.7g moment_miss=%.7g spatial_co=%.7g " ..
    "temporal=%.7g score=%.7g ema=%.7g feedback=%s signal=%+.6g lr_scale=%.6g " ..
    "bad=%d penalties=%d",
    reason, global_step, total, epsilon_mse, reconstruction_mae,
    reconstruction_mse, kl, wasserstein, entropy_diff, moment_mismatch,
    spatial_coherence, temporal_consistency, validation_score,
    validation_score_ema, feedback, reward_penalty, validation_lr_scale,
    validation_bad_rounds, validation_penalties)
  return validation_score
end

for epoch = next_epoch, next_epoch + epochs - 1 do
  local first_position = next_position
  if first_position == 1 then
    for index = training_count, 2, -1 do
      local other = math.floor(random_uniform() * index) + 1
      order[index], order[other] = order[other], order[index]
    end
  end

  -- Preserve the shuffled/resumed order while native decoding runs ahead.
  local pending_order = {}
  for position = first_position, training_count do
    pending_order[#pending_order + 1] = order[position]
  end
  local ok_prefetch, prefetch_err = Mimir.Dataset.prefetch(pending_order)
  check(ok_prefetch, prefetch_err, "Dataset.prefetch")

  for position = first_position, training_count do
    next_epoch = position == training_count and epoch + 1 or epoch
    next_position = position == training_count and 1 or position + 1
    local dataset_index = order[position]
    local item = get_image_item(dataset_index, "entraînement")
    if item then

    global_step = global_step + 1
    local prompt = tostring(item.text or "")
    local drop_conditioning = random_uniform() < cfg_dropout
    local text_only = random_uniform() < text_only_probability
    -- Native optimizer owns warmup/decay. Apply validation feedback once here.
    local step_lr = learning_rate * validation_lr_scale
    local step_seed = seed + global_step * 1000003

    local stats, step_err = Mimir.Model.lumen_train_step(
      convert_image_channels(item.image), prompt, step_seed, step_lr, optimizer, {
        annotation = item.annotation,
        mask = item.mask,
        drop_conditioning = drop_conditioning,
        text_only = text_only,
        epoch = epoch,
        total_epochs = epochs,
        batch = position,
        total_batches = training_count,
        step = global_step,
        completed_steps = global_step - 1,
        loss_sum_before = total_loss,
        lr_warmup_steps = warmup_steps,
        lr_decay_strategy = lr_decay_strategy,
        lr_total_steps = lr_total_steps,
        lr_min = lr_min,
        lr_base = learning_rate,
        lr_decay_rate = lr_decay_rate,
        lr_decay_steps = lr_decay_steps,
      })
    item = nil
    release_dataset_item(dataset_index)
    if type(stats) ~= "table" then die(step_err or "lumen_train_step impossible") end
    if global_step==1 or global_step%log_every==0 then
      logf("conditionnement texte seul=%s", tostring(stats.text_only_conditioning))
      logf("supervision: contexte=%d tokens masque=%d pixels bbox=%d zones_squelette=%d relations=%d relation_loss=%.7g",
        stats.context_tokens or 0,stats.mask_pixels or 0,stats.bbox_count or 0,
        stats.skeleton_region_count or 0,stats.relation_count or 0,stats.relation_loss or 0)
    end
    local applied_lr = tonumber(stats.learning_rate) or step_lr
    running_loss = running_loss + stats.loss
    total_loss = total_loss + stats.loss

    if stats.stop_requested then
      logf("arrêt sécurisé demandé au step=%d", global_step)
      stop_requested = true
      break
    end

    if global_step == 1 or global_step % log_every == 0 then
      local divisor = global_step == 1 and 1 or log_every
      logf(
        "epoch=%d/%d step=%d item=%d/%d loss=%.7g avg=%.7g grad=%.6g " ..
        "mse=%.6g kl=%.6g kl_beta_eff=%.6g wa=%.6g ent=%.6g mom=%.6g " ..
        "spat=%.6g temp=%.6g t=%d lr=%.6g",
        epoch, epochs, global_step, position, training_count, stats.loss,
        running_loss / divisor, stats.grad_norm, stats.mse, stats.kl,
        stats.kl_beta_effective, stats.wasserstein,
        stats.entropy_diff, stats.moment_mismatch, stats.spatial_coherence,
        stats.temporal_consistency, stats.timestep, applied_lr)
      logf("débruitage: zero_mse=%.7g mse_ratio=%.7g epsilon_rms=%.7g epsilon_cosine=%.7g lr_demandé=%.7g lr_appliqué=%.7g",
        stats.epsilon_zero_mse or 0, (stats.mse_unweighted or stats.mse)/math.max(1e-12,stats.epsilon_zero_mse or 0),
        stats.epsilon_rms or 0, stats.epsilon_cosine or 0, stats.requested_learning_rate or step_lr, applied_lr)
      running_loss = 0.0
    end

    if validation_every_steps > 0 and global_step % validation_every_steps == 0 then
      run_validation("step")
      if stop_requested then break end
    end
    if save_every > 0 and global_step % save_every == 0 then
      save_checkpoint(string.format("step_%08d", global_step))
    end
    end
  end
  if stop_requested then break end
  if validation_every_epochs > 0 and epoch % validation_every_epochs == 0 then
    run_validation("epoch")
    if stop_requested then break end
  end
end

save_checkpoint("final")
check(Mimir.Serialization.save(FS.join(output_dir, "endtrain.json"), "debug_json", {
  save_tokenizer = true,
  save_encoder = false,
  include_git_info = true,
  include_optimizer_state = true,
}), nil, "Serialization.save(endtrain)")

logf("terminé: epochs=%d steps=%d sortie=%s",
  epochs, global_step, output_dir)
if skipped_images > 0 then
  logf("images ignorées au total: %d", skipped_images)
end
