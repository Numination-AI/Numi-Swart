//! Numi-Swart decoder-only Transformer using the same trained Unigram tokenizer
//! for pretraining, supervised fine-tuning, and inference.

use std::{error::Error, fs, path::Path};

use candle_core::{D, DType, Device, Tensor};
use candle_nn::{
    embedding, layer_norm, linear, Embedding, LayerNorm, Linear, Module, VarBuilder, VarMap,
};
use numi_tokenizer::UnigramTokenizer;
use serde::{Deserialize, Serialize};

pub const DEFAULT_VOCAB_SIZE: usize = 32_000;
pub const MIN_PRETRAIN_TOKENS_PER_PARAMETER: u64 = 20;
pub const MIN_CHAT_SFT_TOKENS: u64 = 100_000;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct ScratchModelConfig {
    pub format_version: u32,
    pub architecture: String,
    pub vocab_size: usize,
    pub unk_token_id: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
}

impl Default for ScratchModelConfig {
    fn default() -> Self {
        Self {
            format_version: 2,
            architecture: "numi_unigram_decoder".to_owned(),
            vocab_size: DEFAULT_VOCAB_SIZE,
            unk_token_id: 0,
            bos_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 3,
            hidden_size: 256,
            intermediate_size: 1024,
            num_layers: 4,
            num_attention_heads: 8,
            max_position_embeddings: 1024,
        }
    }
}

impl ScratchModelConfig {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.format_version != 2 || self.architecture != "numi_unigram_decoder" {
            return Err("unsupported Numi-Swart Unigram checkpoint format");
        }
        if self.vocab_size < 4 {
            return Err("Unigram vocabulary must contain the four special tokens");
        }
        if [
            self.unk_token_id,
            self.bos_token_id,
            self.eos_token_id,
            self.pad_token_id,
        ]
        .iter()
        .any(|id| *id as usize >= self.vocab_size)
        {
            return Err("special token ID is outside the model vocabulary");
        }
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_layers == 0
            || self.num_attention_heads == 0
            || self.max_position_embeddings < 2
        {
            return Err("Transformer dimensions must be greater than zero");
        }
        if self.hidden_size % self.num_attention_heads != 0 {
            return Err("hidden_size must be divisible by num_attention_heads");
        }
        if self.hidden_size > 2048
            || self.intermediate_size > 8192
            || self.num_layers > 32
            || self.num_attention_heads > 32
            || self.max_position_embeddings > 8192
        {
            return Err("scratch model dimensions exceed the configured limits");
        }
        Ok(())
    }
}

struct TransformerBlock {
    attention_norm: LayerNorm,
    query: Linear,
    key: Linear,
    value: Linear,
    attention_output: Linear,
    feed_forward_norm: LayerNorm,
    gate: Linear,
    up: Linear,
    down: Linear,
    heads: usize,
    head_dim: usize,
    hidden_size: usize,
}

impl TransformerBlock {
    fn new(vb: VarBuilder<'_>, config: &ScratchModelConfig) -> candle_core::Result<Self> {
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        Ok(Self {
            attention_norm: layer_norm(hidden, 1e-5, vb.pp("attention_norm"))?,
            query: linear(hidden, hidden, vb.pp("attention.query"))?,
            key: linear(hidden, hidden, vb.pp("attention.key"))?,
            value: linear(hidden, hidden, vb.pp("attention.value"))?,
            attention_output: linear(hidden, hidden, vb.pp("attention.output"))?,
            feed_forward_norm: layer_norm(hidden, 1e-5, vb.pp("feed_forward_norm"))?,
            gate: linear(hidden, intermediate, vb.pp("feed_forward.gate"))?,
            up: linear(hidden, intermediate, vb.pp("feed_forward.up"))?,
            down: linear(intermediate, hidden, vb.pp("feed_forward.down"))?,
            heads: config.num_attention_heads,
            head_dim: hidden / config.num_attention_heads,
            hidden_size: hidden,
        })
    }

    fn forward(&self, input: &Tensor) -> candle_core::Result<Tensor> {
        let (batch, sequence, _) = input.dims3()?;
        let normalized = self.attention_norm.forward(input)?;

        let query = self
            .query
            .forward(&normalized)?
            .reshape((batch, sequence, self.heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let key = self
            .key
            .forward(&normalized)?
            .reshape((batch, sequence, self.heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let value = self
            .value
            .forward(&normalized)?
            .reshape((batch, sequence, self.heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let mut mask_values = vec![0.0f32; sequence * sequence];
        for row in 0..sequence {
            for column in (row + 1)..sequence {
                mask_values[row * sequence + column] = -1.0e9;
            }
        }
        let mask = Tensor::from_vec(mask_values, (1, 1, sequence, sequence), input.device())?;
        let scores = query
            .matmul(&key.transpose(2, 3)?)?
            .affine(1.0 / (self.head_dim as f64).sqrt(), 0.0)?
            .broadcast_add(&mask)?;
        let probabilities = candle_nn::ops::softmax(&scores, D::Minus1)?;
        let attended = probabilities
            .matmul(&value)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, sequence, self.hidden_size))?;
        let attended = self.attention_output.forward(&attended)?;
        let hidden = (input + &attended)?;

        let normalized = self.feed_forward_norm.forward(&hidden)?;
        let gate = candle_nn::ops::silu(&self.gate.forward(&normalized)?)?;
        let up = self.up.forward(&normalized)?;
        let gated = (&gate * &up)?;
        let feed_forward = self.down.forward(&gated)?;
        &hidden + &feed_forward
    }
}

pub struct ScratchTransformer {
    config: ScratchModelConfig,
    token_embeddings: Embedding,
    position_embeddings: Embedding,
    blocks: Vec<TransformerBlock>,
    final_norm: LayerNorm,
    language_model_head: Linear,
}

impl ScratchTransformer {
    pub fn new(vb: VarBuilder<'_>, config: ScratchModelConfig) -> candle_core::Result<Self> {
        config
            .validate()
            .map_err(|message| candle_core::Error::Msg(message.to_owned()))?;
        let token_embeddings = embedding(
            config.vocab_size,
            config.hidden_size,
            vb.pp("token_embeddings"),
        )?;
        let position_embeddings = embedding(
            config.max_position_embeddings,
            config.hidden_size,
            vb.pp("position_embeddings"),
        )?;
        let mut blocks = Vec::with_capacity(config.num_layers);
        for index in 0..config.num_layers {
            blocks.push(TransformerBlock::new(
                vb.pp(format!("blocks.{index}")),
                &config,
            )?);
        }
        let final_norm = layer_norm(config.hidden_size, 1e-5, vb.pp("final_norm"))?;
        let language_model_head = linear(
            config.hidden_size,
            config.vocab_size,
            vb.pp("language_model_head"),
        )?;
        Ok(Self {
            config,
            token_embeddings,
            position_embeddings,
            blocks,
            final_norm,
            language_model_head,
        })
    }

    pub fn config(&self) -> &ScratchModelConfig {
        &self.config
    }

    /// Returns next-token logits for every input position: [batch, sequence, vocab].
    pub fn forward(&self, token_ids: &Tensor) -> candle_core::Result<Tensor> {
        let (_, sequence) = token_ids.dims2()?;
        if sequence == 0 || sequence > self.config.max_position_embeddings {
            return Err(candle_core::Error::Msg(format!(
                "input length {sequence} is outside 1..={}",
                self.config.max_position_embeddings
            )));
        }

        let token_vectors = self.token_embeddings.forward(token_ids)?;
        let positions = Tensor::arange(0u32, sequence as u32, token_ids.device())?;
        let position_vectors = self
            .position_embeddings
            .forward(&positions)?
            .reshape((1, sequence, self.config.hidden_size))?;
        let mut hidden = token_vectors.broadcast_add(&position_vectors)?;
        for block in &self.blocks {
            hidden = block.forward(&hidden)?;
        }
        let hidden = self.final_norm.forward(&hidden)?;
        let logits = self.language_model_head.forward(&hidden)?;
        logits.to_dtype(DType::F32)
    }
}

pub struct ScratchUnigramEngine {
    model: ScratchTransformer,
    tokenizer: UnigramTokenizer,
    device: Device,
}

impl ScratchUnigramEngine {
    pub fn from_local_dir(
        directory: impl AsRef<Path>,
        device: Device,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let directory = directory.as_ref();
        let config: ScratchModelConfig =
            serde_json::from_slice(&fs::read(directory.join("config.json"))?)?;
        config
            .validate()
            .map_err(|message| std::io::Error::new(std::io::ErrorKind::InvalidData, message))?;

        let tokenizer = UnigramTokenizer::from_file(directory.join("tokenizer.json"))?;
        if tokenizer.vocab_size() != config.vocab_size
            || tokenizer.unk_id() != config.unk_token_id
            || tokenizer.bos_id() != config.bos_token_id
            || tokenizer.eos_id() != config.eos_token_id
            || tokenizer.pad_id() != config.pad_token_id
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "checkpoint tokenizer and model config do not match",
            )
            .into());
        }

        let mut varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let model = ScratchTransformer::new(vb, config)?;
        varmap.load(directory.join("model.safetensors"))?;
        Ok(Self {
            model,
            tokenizer,
            device,
        })
    }

    pub fn config(&self) -> &ScratchModelConfig {
        self.model.config()
    }

    pub fn context_length(&self) -> usize {
        self.model.config.max_position_embeddings
    }

    pub fn ensure_chat_ready(
        &self,
        directory: impl AsRef<Path>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        if std::env::var("NUMI_ALLOW_UNDERTRAINED")
            .is_ok_and(|value| value == "1" || value.eq_ignore_ascii_case("true"))
        {
            eprintln!("warning: NUMI_ALLOW_UNDERTRAINED bypasses the training-volume guard");
            return Ok(());
        }

        let state: serde_json::Value =
            serde_json::from_slice(&fs::read(directory.as_ref().join("training_state.json"))?)?;
        let pretraining_tokens = state["pretraining_tokens"].as_u64().unwrap_or(0);
        let sft_tokens = state["supervised_finetuning_tokens"].as_u64().unwrap_or(0);
        let parameter_count = state["parameter_count"].as_u64().unwrap_or(0);
        let required_pretraining = parameter_count
            .saturating_mul(MIN_PRETRAIN_TOKENS_PER_PARAMETER);

        if parameter_count == 0
            || pretraining_tokens < required_pretraining
            || sft_tokens < MIN_CHAT_SFT_TOKENS
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "checkpoint is not ready for chat: pretraining={pretraining_tokens} tokens (training-volume target >= {required_pretraining}), SFT={sft_tokens} tokens (target >= {MIN_CHAT_SFT_TOKENS}), parameters={parameter_count}. Train on a large raw-text corpus first, then fine-tune on conversations. These are minimum volume checks, not a quality guarantee."
                ),
            )
            .into());
        }
        Ok(())
    }

    pub fn generate_text(
        &self,
        prompt: &str,
        max_new_tokens: usize,
    ) -> Result<String, Box<dyn Error + Send + Sync>> {
        self.generate_text_with_count(prompt, max_new_tokens)
            .map(|(text, _)| text)
    }

    pub fn generate_text_with_count(
        &self,
        prompt: &str,
        max_new_tokens: usize,
    ) -> Result<(String, usize), Box<dyn Error + Send + Sync>> {
        self.generate_text_with_settings(prompt, max_new_tokens, 0.8, 40, 13_371)
    }

    pub fn generate_text_with_settings(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        seed: u64,
    ) -> Result<(String, usize), Box<dyn Error + Send + Sync>> {
        let mut context = Vec::with_capacity(self.context_length());
        context.push(self.model.config.bos_token_id);
        context.extend(self.tokenizer.encode(prompt)?);
        if context.len() > self.context_length() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "prompt has {} tokens but model context is {}",
                    context.len(),
                    self.context_length()
                ),
            )
            .into());
        }

        let mut generated = Vec::with_capacity(max_new_tokens.min(1024));
        let limit = max_new_tokens.min(1024);
        let mut random_state = seed.max(1);

        for _ in 0..limit {
            if context.len() > self.context_length() {
                let head = (self.context_length() / 4).max(1);
                let tail = self.context_length() - head;
                let tail_start = context.len() - tail;
                let mut compacted = context[..head].to_vec();
                compacted.extend_from_slice(&context[tail_start..]);
                context = compacted;
            }
            let input = Tensor::from_vec(context.clone(), (1, context.len()), &self.device)?;
            let logits = self.model.forward(&input)?.get(0)?.get(context.len() - 1)?;
            let next_token = sample_next_token(
                &logits,
                temperature,
                top_k,
                &self.model.config,
                &mut random_state,
            )?;
            if next_token == self.model.config.eos_token_id {
                break;
            }
            context.push(next_token);
            generated.push(next_token);
        }

        let generated_count = generated.len();
        let text = self.tokenizer.decode(&generated)?;
        Ok((text, generated_count))
    }
}

fn sample_next_token(
    logits: &Tensor,
    temperature: f32,
    top_k: usize,
    config: &ScratchModelConfig,
    random_state: &mut u64,
) -> Result<u32, Box<dyn Error + Send + Sync>> {
    let mut values = logits.to_vec1::<f32>()?;
    for (index, value) in values.iter_mut().enumerate() {
        if index as u32 == config.unk_token_id
            || index as u32 == config.bos_token_id
            || index as u32 == config.pad_token_id
            || !value.is_finite()
        {
            *value = f32::NEG_INFINITY;
        }
    }

    if temperature <= 0.0 || top_k == 1 {
        let (index, _) = values
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .ok_or_else(|| std::io::Error::other("model returned no valid logits"))?;
        return Ok(index as u32);
    }

    let mut candidates = values
        .iter()
        .enumerate()
        .filter(|(_, value)| value.is_finite())
        .map(|(index, value)| (index, *value / temperature))
        .collect::<Vec<_>>();
    candidates.sort_by(|left, right| right.1.total_cmp(&left.1));
    candidates.truncate(top_k.max(1).min(candidates.len()));
    let max_logit = candidates
        .first()
        .map(|candidate| candidate.1)
        .ok_or_else(|| std::io::Error::other("model returned no sampleable logits"))?;
    let weights = candidates
        .iter()
        .map(|candidate| (candidate.1 - max_logit).exp() as f64)
        .collect::<Vec<_>>();
    let total = weights.iter().sum::<f64>();
    if !total.is_finite() || total <= 0.0 {
        return Ok(candidates[0].0 as u32);
    }

    *random_state ^= *random_state << 13;
    *random_state ^= *random_state >> 7;
    *random_state ^= *random_state << 17;
    let sample = (*random_state as f64 / u64::MAX as f64) * total;
    let mut cumulative = 0.0;
    for (candidate, weight) in candidates.iter().zip(weights) {
        cumulative += weight;
        if sample <= cumulative {
            return Ok(candidate.0 as u32);
        }
    }
    Ok(candidates[0].0 as u32)
}

#[cfg(feature = "candle-engine")]
impl crate::brain::runtime::BrainGenerator for ScratchUnigramEngine {
    fn generate(
        &self,
        prompt: &str,
        max_input_tokens: usize,
        max_new_tokens: usize,
    ) -> Result<crate::brain::runtime::GeneratedText, String> {
        let input_tokens = self
            .tokenizer
            .encode(prompt)
            .map_err(|error| error.to_string())?
            .len()
            + 1;
        if input_tokens > max_input_tokens {
            return Err(format!(
                "prompt needs {input_tokens} tokens but runtime budget is {max_input_tokens}"
            ));
        }
        if input_tokens > self.context_length() {
            return Err(format!(
                "prompt needs {input_tokens} tokens but model context is {}",
                self.context_length()
            ));
        }
        let (text, generated_tokens) = self
            .generate_text_with_count(prompt, max_new_tokens)
            .map_err(|error| error.to_string())?;
        Ok(crate::brain::runtime::GeneratedText {
            text,
            generated_tokens,
        })
    }

    fn count_tokens(&self, prompt: &str) -> Result<usize, String> {
        self.tokenizer
            .encode(prompt)
            .map(|tokens| tokens.len() + 1)
            .map_err(|error| error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::{ScratchModelConfig, ScratchTransformer, VarBuilder, VarMap};
    use candle_core::{DType, Device, Tensor};

    #[test]
    fn scratch_config_rejects_invalid_attention_dimensions() {
        let invalid = ScratchModelConfig {
            hidden_size: 63,
            ..ScratchModelConfig::default()
        };
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn transformer_returns_logits_for_every_position() {
        let config = ScratchModelConfig {
            vocab_size: 128,
            hidden_size: 16,
            intermediate_size: 32,
            num_layers: 1,
            num_attention_heads: 2,
            max_position_embeddings: 16,
            ..ScratchModelConfig::default()
        };
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let model = ScratchTransformer::new(vb, config).unwrap();
        let input = Tensor::from_vec(vec![1u32, 4, 5, 6], (1, 4), &Device::Cpu).unwrap();
        let logits = model.forward(&input).unwrap();
        assert_eq!(logits.dims(), &[1, 4, 128]);
        assert!(!varmap.all_vars().is_empty());
    }
}
