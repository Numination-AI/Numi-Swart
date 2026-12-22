use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelArchitecture {
    DecoderOnlyTransformer,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
}

impl TransformerConfig {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_layers == 0
            || self.num_attention_heads == 0
            || self.max_position_embeddings == 0
        {
            return Err("Transformer dimensions must be greater than zero");
        }
        if self.hidden_size % self.num_attention_heads != 0 {
            return Err("hidden_size must be divisible by num_attention_heads");
        }
        Ok(())
    }
}
