//! Numi-Swart's first decoder-only Transformer, initialized and trained locally.
//!
//! This is a byte-level prototype. Its checkpoint is deliberately separate from
//! the legacy LLaMA + Unigram loader until a compatible tokenizer adapter exists.

use std::{error::Error, fs, path::Path};

use candle_core::{D, DType, Device, Tensor};
use candle_nn::{
    embedding, layer_norm, linear, Embedding, LayerNorm, Linear, Module, VarBuilder, VarMap,
};
use serde::{Deserialize, Serialize};

pub const BYTE_VOCAB_SIZE: usize = 259;
pub const BOS_TOKEN_ID: u32 = 0;
pub const EOS_TOKEN_ID: u32 = 1;
pub const PAD_TOKEN_ID: u32 = 2;
pub const BYTE_TOKEN_OFFSET: u32 = 3;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct ScratchModelConfig {
    pub format_version: u32,
    pub architecture: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
}

impl Default for ScratchModelConfig {
    fn default() -> Self {
        Self {
            format_version: 1,
            architecture: "numi_scratch_decoder".to_owned(),
            vocab_size: BYTE_VOCAB_SIZE,
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 2,
            num_attention_heads: 4,
            max_position_embeddings: 256,
        }
    }
}

impl ScratchModelConfig {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.format_version != 1 || self.architecture != "numi_scratch_decoder" {
            return Err("unsupported Numi-Swart scratch checkpoint format");
        }
        if self.vocab_size != BYTE_VOCAB_SIZE {
            return Err("byte tokenizer requires exactly 259 vocabulary entries");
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
        if self.hidden_size > 1024
            || self.intermediate_size > 4096
            || self.num_layers > 24
            || self.num_attention_heads > 32
            || self.max_position_embeddings > 4096
        {
            return Err("scratch model dimensions exceed the safe prototype limits");
        }
        Ok(())
    }
}

/// Fixed byte tokenizer: BOS=0, EOS=1, PAD=2, UTF-8 bytes=3..258.
/// No pretrained vocabulary or external tokenizer file is required.
pub fn encode_bytes(text: &str, add_eos: bool) -> Vec<u32> {
    let mut ids = Vec::with_capacity(text.len() + 2);
    ids.push(BOS_TOKEN_ID);
    ids.extend(text.as_bytes().iter().map(|byte| BYTE_TOKEN_OFFSET + u32::from(*byte)));
    if add_eos {
        ids.push(EOS_TOKEN_ID);
    }
    ids
}

pub fn decode_bytes(ids: &[u32]) -> String {
    let bytes = ids
        .iter()
        .filter_map(|id| {
            if (BYTE_TOKEN_OFFSET..BYTE_TOKEN_OFFSET + 256).contains(id) {
                Some((id - BYTE_TOKEN_OFFSET) as u8)
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    String::from_utf8_lossy(&bytes).into_owned()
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

        let mask = causal_mask(sequence, input.device())?;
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

fn causal_mask(sequence: usize, device: &Device) -> candle_core::Result<Tensor> {
    let mut values = vec![0.0f32; sequence * sequence];
    for row in 0..sequence {
        for column in (row + 1)..sequence {
            values[row * sequence + column] = -1.0e9;
        }
    }
    Tensor::from_vec(values, (1, 1, sequence, sequence), device)
}

pub struct ScratchByteTransformer {
    config: ScratchModelConfig,
    token_embeddings: Embedding,
    position_embeddings: Embedding,
    blocks: Vec<TransformerBlock>,
    final_norm: LayerNorm,
    language_model_head: Linear,
}

impl ScratchByteTransformer {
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
        let (batch, sequence) = token_ids.dims2()?;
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
        let _ = batch;
        logits.to_dtype(DType::F32)
    }
}

/// Own-format checkpoint loader and local greedy decoder for the byte tokenizer.
pub struct ScratchByteEngine {
    model: ScratchByteTransformer,
    device: Device,
}

impl ScratchByteEngine {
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

        let mut varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let model = ScratchByteTransformer::new(vb, config)?;
        varmap.load(directory.join("model.safetensors"))?;
        Ok(Self { model, device })
    }

    pub fn context_length(&self) -> usize {
        self.model.config.max_position_embeddings
    }

    pub fn generate_text(
        &self,
        prompt: &str,
        max_new_tokens: usize,
    ) -> Result<String, Box<dyn Error + Send + Sync>> {
        self.generate_text_with_count(prompt, max_new_tokens)
            .map(|(text, _)| text)
    }

    /// Returns decoded text and the exact number of generated byte tokens.
    pub fn generate_text_with_count(
        &self,
        prompt: &str,
        max_new_tokens: usize,
    ) -> Result<(String, usize), Box<dyn Error + Send + Sync>> {
        let mut context = encode_bytes(prompt, false);
        if context.len() > self.context_length() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "prompt has {} byte tokens but model context is {}",
                    context.len(),
                    self.context_length()
                ),
            ).into());
        }

        let mut generated = Vec::with_capacity(max_new_tokens.min(1024));
        let limit = max_new_tokens.min(1024);

        for _ in 0..limit {
            if context.len() > self.context_length() {
                let head = (self.context_length() / 4).max(1);
                let tail = self.context_length() - head;
                let tail_start = context.len() - tail;
                let mut compacted = context[..head].to_vec();
                compacted.extend_from_slice(&context[tail_start..]);
                context = compacted;
            }
            let input = Tensor::from_vec(
                context.clone(),
                (1, context.len()),
                &self.device,
            )?;
            let logits = self.model.forward(&input)?;
            let last_position = logits
                .get(0)?
                .get(context.len() - 1)?;
            let next_token = last_position.argmax(D::Minus1)?.to_scalar::<u32>()?;
            if next_token == EOS_TOKEN_ID {
                break;
            }
            context.push(next_token);
            generated.push(next_token);
        }
        let generated_count = generated.len();
        Ok((decode_bytes(&generated), generated_count))
    }
}


#[cfg(feature = "candle-engine")]
impl crate::brain::runtime::BrainGenerator for ScratchByteEngine {
    fn generate(
        &self,
        prompt: &str,
        max_input_tokens: usize,
        max_new_tokens: usize,
    ) -> Result<crate::brain::runtime::GeneratedText, String> {
        let input_tokens = encode_bytes(prompt, false).len();
        if input_tokens > max_input_tokens {
            return Err(format!(
                "prompt needs {input_tokens} byte tokens but runtime budget is {max_input_tokens}"
            ));
        }
        if input_tokens > self.context_length() {
            return Err(format!(
                "prompt needs {input_tokens} byte tokens but scratch model context is {}",
                self.context_length()
            ));
        }
        let (text, generated_tokens) = self
            .generate_text_with_count(prompt, max_new_tokens)
            .map_err(|error| error.to_string())?;
        Ok(crate::brain::runtime::GeneratedText { text, generated_tokens })
    }

    fn count_tokens(&self, prompt: &str) -> Result<usize, String> {
        Ok(encode_bytes(prompt, false).len())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BYTE_VOCAB_SIZE, ScratchByteEngine, ScratchByteTransformer, ScratchModelConfig, VarBuilder, VarMap,
        decode_bytes, encode_bytes,
    };
    use candle_core::{DType, Device, Tensor};

    #[test]
    fn byte_tokenizer_round_trips_utf8() {
        let text = "Numi-Swart: decisión honesta.";
        let ids = encode_bytes(text, true);
        assert_eq!(ids[0], 0);
        assert_eq!(ids.last(), Some(&1));
        assert_eq!(decode_bytes(&ids), text);
    }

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
            hidden_size: 16,
            intermediate_size: 32,
            num_layers: 1,
            num_attention_heads: 2,
            max_position_embeddings: 16,
            ..ScratchModelConfig::default()
        };
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let model = ScratchByteTransformer::new(vb, config).unwrap();
        let input = Tensor::from_vec(vec![0u32, 3, 4, 5], (1, 4), &Device::Cpu).unwrap();
        let logits = model.forward(&input).unwrap();
        assert_eq!(logits.dims(), &[1, 4, BYTE_VOCAB_SIZE]);
        assert!(!varmap.all_vars().is_empty());
    }
    #[test]
    fn scratch_engine_implements_brain_generator_with_exact_byte_budgets() {
        let config = ScratchModelConfig {
            hidden_size: 16,
            intermediate_size: 32,
            num_layers: 1,
            num_attention_heads: 2,
            max_position_embeddings: 16,
            ..ScratchModelConfig::default()
        };
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let model = ScratchByteTransformer::new(vb, config).unwrap();
        let engine = ScratchByteEngine { model, device: Device::Cpu };

        assert_eq!(
            crate::brain::runtime::BrainGenerator::count_tokens(&engine, "é").unwrap(),
            3
        );
        assert!(
            crate::brain::runtime::BrainGenerator::generate(&engine, &"x".repeat(20), 8, 4).is_err()
        );
    }

}
