# Local model checkpoints

Runtime inference is local-only. Numi-Swart never downloads model weights and
does not commit large binary checkpoints.

Place model artifacts in a local directory and set `model.weights_dir` or
`NUMI_MODEL_DIR` to that path.

The initial Candle decoder expects:

- `config.json`
- `tokenizer.json` (Unigram)
- `model.safetensors` or indexed Safetensors shards

Never place credentials or private datasets in this directory.
