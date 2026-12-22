//! Candle-backed local LLaMA inference.
//!
//! Loads Hugging Face safetensors checkpoints and the model's native Unigram
//! tokenizer. Generation is autoregressive and uses a per-request KV cache.
//! This first backend supports LLaMA-compatible decoder checkpoints only.

use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::{
    generation::{LogitsProcessor, Sampling},
    models::llama::{Cache, Llama, LlamaConfig, LlamaEosToks},
};
use hf_hub::HFClientSync;
use numi_tokenizer::UnigramTokenizer;
use serde::Deserialize;

use super::inference::{GenerationBackend, InferenceError};

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: std::collections::HashMap<String, String>,
}

/// A loaded local LLaMA model. Model weights stay resident in memory.
pub struct CandleLlamaEngine {
    model: Llama,
    tokenizer: UnigramTokenizer,
    config: candle_transformers::models::llama::Config,
    device: Device,
    dtype: DType,
    eos_token_ids: Vec<u32>,
}

impl CandleLlamaEngine {
    /// Load a model directory containing config.json, tokenizer.json and
    /// either one model.safetensors file or indexed safetensors shards.
    pub fn from_local_dir(
        directory: impl AsRef<Path>,
        device: Device,
        dtype: DType,
        max_context_tokens: usize,
    ) -> Result<Self, InferenceError> {
        let directory = directory.as_ref();
        let config_path = directory.join("config.json");
        let tokenizer_path = directory.join("tokenizer.json");
        let weight_files = local_weight_files(directory)?;
        Self::from_files(
            &config_path,
            &tokenizer_path,
            &weight_files,
            device,
            dtype,
            max_context_tokens,
        )
    }

    /// Download/cache a Hugging Face model and load it into Candle.
    /// hf-hub reads HF_TOKEN and HF_HUB_CACHE from the environment.
    pub fn from_huggingface(
        repository: &str,
        revision: &str,
        device: Device,
        dtype: DType,
        max_context_tokens: usize,
    ) -> Result<Self, InferenceError> {
        let (owner, name) = hf_hub::split_id(repository);
        if owner.is_empty() || name.is_empty() {
            return Err(backend_error(
                "Hugging Face model ID must use owner/repository format",
            ));
        }

        let client = HFClientSync::new().map_err(|error| backend_error(error.to_string()))?;
        let repo = client.model(owner, name);
        let download = |filename: &str| {
            repo.download_file()
                .filename(filename)
                .maybe_revision(Some(revision.to_owned()))
                .send()
        };

        let config_path = download("config.json")
            .map_err(|error| backend_error(format!("cannot download config.json: {error}")))?;
        let tokenizer_path = download("tokenizer.json")
            .map_err(|error| backend_error(format!("cannot download tokenizer.json: {error}")))?;

        let weight_files = match download("model.safetensors.index.json") {
            Ok(index_path) => {
                let names = indexed_shard_names(&index_path)?;
                names
                    .iter()
                    .map(|filename| {
                        download(filename).map_err(|error| {
                            backend_error(format!(
                                "cannot download safetensors shard {filename}: {error}"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            Err(_) => vec![download("model.safetensors").map_err(|error| {
                backend_error(format!(
                    "cannot download model.safetensors or its shard index: {error}"
                ))
            })?],
        };

        Self::from_files(
            &config_path,
            &tokenizer_path,
            &weight_files,
            device,
            dtype,
            max_context_tokens,
        )
    }

    fn from_files(
        config_path: &Path,
        tokenizer_path: &Path,
        weight_files: &[PathBuf],
        device: Device,
        dtype: DType,
        max_context_tokens: usize,
    ) -> Result<Self, InferenceError> {
        if weight_files.is_empty() {
            return Err(backend_error("the model has no safetensors weight files"));
        }

        let source = fs::read(config_path)
            .map_err(|error| backend_error(format!("cannot read model config: {error}")))?;
        let hf_config: LlamaConfig = serde_json::from_slice(&source)
            .map_err(|error| backend_error(format!("invalid LLaMA config.json: {error}")))?;

        if hf_config.hidden_size == 0
            || hf_config.vocab_size == 0
            || hf_config.num_hidden_layers == 0
            || hf_config.num_attention_heads == 0
            || hf_config.hidden_size % hf_config.num_attention_heads != 0
        {
            return Err(backend_error("LLaMA config contains invalid dimensions"));
        }

        let eos_token_ids = match hf_config.eos_token_id.clone() {
            Some(LlamaEosToks::Single(id)) => vec![id],
            Some(LlamaEosToks::Multiple(ids)) => ids,
            None => Vec::new(),
        };

        let tokenizer = UnigramTokenizer::from_file(tokenizer_path)
            .map_err(|error| backend_error(format!("cannot load Unigram tokenizer: {error}")))?;

        let mut config = hf_config.into_config(false);
        if max_context_tokens > 0 {
            config.max_position_embeddings =
                config.max_position_embeddings.min(max_context_tokens);
        }
        if config.max_position_embeddings == 0 {
            return Err(backend_error("model context length must be greater than zero"));
        }
        if tokenizer.vocab_size() > config.vocab_size {
            return Err(backend_error(format!(
                "tokenizer vocabulary ({}) exceeds model vocabulary ({})",
                tokenizer.vocab_size(),
                config.vocab_size
            )));
        }

        // Memory-map checkpoint files instead of copying all tensors first.
        let variables = unsafe {
            VarBuilder::from_mmaped_safetensors(weight_files, dtype, &device)
                .map_err(|error| backend_error(format!("cannot map model weights: {error}")))?
        };
        let model = Llama::load(variables, &config)
            .map_err(|error| backend_error(format!("cannot build LLaMA layers: {error}")))?;

        Ok(Self {
            model,
            tokenizer,
            config,
            device,
            dtype,
            eos_token_ids,
        })
    }

    /// Generate text from a prompt using deterministic greedy decoding.
    pub fn generate_text(
        &self,
        prompt: &str,
        max_new_tokens: usize,
    ) -> Result<String, InferenceError> {
        let input_ids = self
            .tokenizer
            .encode(prompt)
            .map_err(|error| backend_error(format!("tokenization failed: {error}")))?;
        let output_ids = self.generate(&input_ids, max_new_tokens)?;
        self.tokenizer
            .decode(&output_ids)
            .map_err(|error| backend_error(format!("detokenization failed: {error}")))
    }

    pub fn context_length(&self) -> usize {
        self.config.max_position_embeddings
    }
}

impl GenerationBackend for CandleLlamaEngine {
    fn generate(
        &self,
        input_token_ids: &[u32],
        max_new_tokens: usize,
    ) -> Result<Vec<u32>, InferenceError> {
        if input_token_ids.is_empty() {
            return Err(backend_error("prompt token sequence cannot be empty"));
        }
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }

        let context_limit = self.config.max_position_embeddings;
        let keep_from = input_token_ids.len().saturating_sub(context_limit);
        let mut tokens = input_token_ids[keep_from..].to_vec();
        let generation_limit = max_new_tokens.min(context_limit.saturating_sub(tokens.len()));
        if generation_limit == 0 {
            return Ok(Vec::new());
        }

        let mut cache = Cache::new(true, self.dtype, &self.config, &self.device)
            .map_err(|error| backend_error(format!("cannot create KV cache: {error}")))?;
        let mut sampler = LogitsProcessor::from_sampling(0, Sampling::ArgMax);
        let mut generated = Vec::with_capacity(generation_limit);
        let mut position = 0usize;

        for step in 0..generation_limit {
            let (context_size, context_position) = if step > 0 {
                (1, position)
            } else {
                (tokens.len(), 0)
            };
            let context = &tokens[tokens.len().saturating_sub(context_size)..];
            let input = Tensor::new(context, &self.device)
                .and_then(|tensor| tensor.unsqueeze(0))
                .map_err(|error| backend_error(format!("cannot prepare model input: {error}")))?;
            let logits = self
                .model
                .forward(&input, context_position, &mut cache)
                .map_err(|error| backend_error(format!("model forward pass failed: {error}")))?;
            let logits = logits
                .squeeze(0)
                .map_err(|error| backend_error(format!("cannot read model logits: {error}")))?;
            position += context.len();

            let next_token = sampler
                .sample(&logits)
                .map_err(|error| backend_error(format!("token sampling failed: {error}")))?;
            if self.eos_token_ids.contains(&next_token) {
                break;
            }
            generated.push(next_token);
            tokens.push(next_token);
        }

        Ok(generated)
    }
}

fn local_weight_files(directory: &Path) -> Result<Vec<PathBuf>, InferenceError> {
    let index_path = directory.join("model.safetensors.index.json");
    if index_path.is_file() {
        return indexed_shard_names(&index_path).map(|names| {
            names
                .iter()
                .map(|filename| directory.join(filename))
                .collect()
        });
    }

    let single = directory.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }

    let mut shards = fs::read_dir(directory)
        .map_err(|error| backend_error(format!("cannot list model directory: {error}")))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "safetensors"))
        .collect::<Vec<_>>();
    shards.sort();

    if shards.is_empty() {
        return Err(backend_error(
            "no model.safetensors file or safetensors shards were found",
        ));
    }
    Ok(shards)
}

fn indexed_shard_names(index_path: &Path) -> Result<Vec<String>, InferenceError> {
    let source = fs::read(index_path)
        .map_err(|error| backend_error(format!("cannot read safetensors index: {error}")))?;
    let index: SafetensorsIndex = serde_json::from_slice(&source)
        .map_err(|error| backend_error(format!("invalid safetensors index: {error}")))?;
    let names = index.weight_map.values().cloned().collect::<BTreeSet<_>>();
    if names.is_empty() {
        return Err(backend_error("safetensors index contains no weight shards"));
    }

    for filename in &names {
        let path = Path::new(filename);
        if path.components().count() != 1
            || path.file_name().and_then(|name| name.to_str()) != Some(filename)
            || path.extension().is_none_or(|extension| extension != "safetensors")
        {
            return Err(backend_error(
                "safetensors index contains an invalid shard filename",
            ));
        }
    }
    Ok(names.into_iter().collect())
}

fn backend_error(message: impl std::fmt::Display) -> InferenceError {
    InferenceError::Backend(message.to_string())
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_index_returns_unique_sorted_filenames() {
        let directory = tempfile::tempdir().unwrap();
        let index_path = directory.path().join("model.safetensors.index.json");
        fs::write(
            &index_path,
            r#"{"weight_map":{"a":"model-00002-of-00002.safetensors","b":"model-00001-of-00002.safetensors","c":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();

        let names = indexed_shard_names(&index_path).unwrap();
        assert_eq!(
            names,
            vec![
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors"
            ]
        );
    }

    #[test]
    fn shard_index_rejects_path_traversal() {
        let directory = tempfile::tempdir().unwrap();
        let index_path = directory.path().join("model.safetensors.index.json");
        fs::write(
            &index_path,
            r#"{"weight_map":{"a":"../outside.safetensors"}}"#,
        )
        .unwrap();

        assert!(indexed_shard_names(&index_path).is_err());
    }
}
