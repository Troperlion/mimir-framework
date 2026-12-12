local ok, err = Mimir.Model.create("causal_lm", {
  vocab_size=512, seq_len=8, d_model=8, num_layers=1,
  num_heads=2, num_kv_heads=1, mlp_hidden=16, latent_dim=4,
  dataset_total_bytes=84200256728, dataset_stream={offset=3000000000},
})
assert(ok, tostring(err))
local config = Mimir.Model.get_config()
assert(config.dataset_total_bytes == 84200256728, "dataset size truncated to 32 bits")
assert(config.dataset_stream.offset == 3000000000, "stream cursor truncated to 32 bits")
print("CAUSAL_DATASET_CONFIG_64BIT_OK")
