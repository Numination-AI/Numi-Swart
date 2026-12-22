//! Unigram tokenizer runtime for Numi-Swart.
//!
//! Loads and runs Hugging Face-compatible Unigram tokenizer files.
//! Training is isolated until the Rust training API is pinned and tested.

pub mod trainer;

use std::path::Path;

use thiserror::Error;
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("could not read tokenizer file: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid tokenizer JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("tokenizer model must have type Unigram")]
    NotUnigram,
    #[error("tokenizer backend error: {0}")]
    Backend(String),
}

pub struct UnigramTokenizer {
    inner: Tokenizer,
}

impl UnigramTokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let path = path.as_ref();
        let source = std::fs::read_to_string(path)?;
        validate_unigram_document(&source)?;
        let inner =
            tokenizers::from_file(path).map_err(|error| TokenizerError::Backend(error.to_string()))?;
        Ok(Self { inner })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let encodings = self
            .inner
            .encode(text, &EncodeOptions::default())
            .wait()
            .map_err(|error| TokenizerError::Backend(error.to_string()))?;

        let Some(encoding) = encodings.first() else {
            return Ok(Vec::new());
        };
        Ok(encoding.ids().to_vec())
    }

    pub fn decode(&self, token_ids: &[u32]) -> Result<String, TokenizerError> {
        self.inner
            .decode(token_ids, &DecodeOptions::default())
            .map_err(|error| TokenizerError::Backend(error.to_string()))
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }
}

fn validate_unigram_document(source: &str) -> Result<(), TokenizerError> {
    let document: serde_json::Value = serde_json::from_str(source)?;
    let model_type = document
        .get("model")
        .and_then(|model| model.get("type"))
        .and_then(serde_json::Value::as_str);

    if model_type == Some("Unigram") {
        Ok(())
    } else {
        Err(TokenizerError::NotUnigram)
    }
}

#[cfg(test)]
mod tests {
    use super::{validate_unigram_document, TokenizerError};

    #[test]
    fn accepts_unigram_model_documents() {
        let source = r#"{"model":{"type":"Unigram","vocab":[]}}"#;
        assert!(validate_unigram_document(source).is_ok());
    }

    #[test]
    fn rejects_bpe_model_documents() {
        let source = r#"{"model":{"type":"BPE","vocab":[]}}"#;
        assert!(matches!(
            validate_unigram_document(source),
            Err(TokenizerError::NotUnigram)
        ));
    }

    #[test]
    fn rejects_invalid_json() {
        assert!(matches!(
            validate_unigram_document("{"),
            Err(TokenizerError::Json(_))
        ));
    }
}
