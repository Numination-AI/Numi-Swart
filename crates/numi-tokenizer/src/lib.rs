//! Trained Unigram tokenizer shared by Numi-Swart training and inference.

use std::path::Path;

use thiserror::Error;
use tokenizers::{
    AddedToken, Tokenizer,
    models::unigram::{Unigram, UnigramTrainer},
    pre_tokenizers::metaspace::{Metaspace, PrependScheme},
    tokenizer::{
        DecoderWrapper, NormalizerWrapper, PostProcessorWrapper, PreTokenizerWrapper,
        TokenizerImpl,
    },
};

pub mod trainer;

use crate::trainer::UnigramTrainingConfig;

const UNK: &str = "<unk>";
const BOS: &str = "<s>";
const EOS: &str = "</s>";
const PAD: &str = "<pad>";

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("could not read tokenizer file: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid tokenizer JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("tokenizer model must have type Unigram")]
    NotUnigram,
    #[error("tokenizer configuration is invalid: {0}")]
    InvalidConfig(&'static str),
    #[error("tokenizer backend error: {0}")]
    Backend(String),
}

pub struct UnigramTokenizer {
    inner: Tokenizer,
    vocab_size: usize,
    unk_id: u32,
    bos_id: u32,
    eos_id: u32,
    pad_id: u32,
}

impl UnigramTokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let path = path.as_ref();
        let source = std::fs::read_to_string(path)?;
        validate_unigram_document(&source)?;
        let inner = Tokenizer::from_file(path)
            .map_err(|error| TokenizerError::Backend(error.to_string()))?;
        Self::from_inner(inner, false)
    }

    pub fn train_from_texts<I, S>(
        texts: I,
        config: &UnigramTrainingConfig,
    ) -> Result<Self, TokenizerError>
    where
        I: IntoIterator<Item = S>,
        I::IntoIter: Send,
        S: AsRef<str> + Send,
    {
        config
            .validate()
            .map_err(TokenizerError::InvalidConfig)?;

        let corpus = texts
            .into_iter()
            .map(|text| text.as_ref().to_owned())
            .filter(|text| !text.trim().is_empty())
            .collect::<Vec<_>>();
        if corpus.is_empty() {
            return Err(TokenizerError::InvalidConfig(
                "tokenizer training corpus is empty",
            ));
        }

        let special_tokens = vec![
            AddedToken::from(UNK, true),
            AddedToken::from(BOS, true),
            AddedToken::from(EOS, true),
            AddedToken::from(PAD, true),
        ];
        let mut trainer = UnigramTrainer::builder()
            .vocab_size(config.vocab_size as u32)
            .show_progress(false)
            .special_tokens(special_tokens)
            .unk_token(Some(UNK.to_owned()))
            .max_piece_length(config.max_piece_length)
            .build()
            .map_err(|error| TokenizerError::Backend(error.to_string()))?;

        let mut inner = TokenizerImpl::<
            Unigram,
            NormalizerWrapper,
            PreTokenizerWrapper,
            PostProcessorWrapper,
            DecoderWrapper,
        >::new(Unigram::default());
        let metaspace = Metaspace::new('▁', PrependScheme::Never, true);
        inner.with_pre_tokenizer(Some(metaspace.clone()));
        inner.with_decoder(Some(metaspace));
        inner
            .train(&mut trainer, corpus.iter())
            .map_err(|error| TokenizerError::Backend(error.to_string()))?;

        Self::from_inner(Tokenizer::from(inner), true)
    }

    fn from_inner(
        inner: Tokenizer,
        require_scratch_special_tokens: bool,
    ) -> Result<Self, TokenizerError> {
        let vocab_size = inner.get_vocab_size(false);
        if vocab_size == 0 {
            return Err(TokenizerError::InvalidConfig("Unigram vocabulary is empty"));
        }
        let unk_id = inner.token_to_id(UNK).unwrap_or(u32::MAX);
        let bos_id = inner.token_to_id(BOS).unwrap_or(u32::MAX);
        let eos_id = inner.token_to_id(EOS).unwrap_or(u32::MAX);
        let pad_id = inner.token_to_id(PAD).unwrap_or(u32::MAX);

        if require_scratch_special_tokens {
            let ids = [unk_id, bos_id, eos_id, pad_id];
            let unique = ids
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>();
            if unique.len() != 4 || ids.iter().any(|id| *id as usize >= vocab_size) {
                return Err(TokenizerError::InvalidConfig(
                    "scratch Unigram tokenizer must have distinct <unk>, <s>, </s> and <pad> IDs",
                ));
            }
        }

        Ok(Self {
            inner,
            vocab_size,
            unk_id,
            bos_id,
            eos_id,
            pad_id,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|error| TokenizerError::Backend(error.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, token_ids: &[u32]) -> Result<String, TokenizerError> {
        self.inner
            .decode(token_ids, true)
            .map_err(|error| TokenizerError::Backend(error.to_string()))
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), TokenizerError> {
        self.inner
            .save(path, true)
            .map_err(|error| TokenizerError::Backend(error.to_string()))
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn unk_id(&self) -> u32 {
        self.unk_id
    }

    pub fn bos_id(&self) -> u32 {
        self.bos_id
    }

    pub fn eos_id(&self) -> u32 {
        self.eos_id
    }

    pub fn pad_id(&self) -> u32 {
        self.pad_id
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
    use super::{UnigramTokenizer, TokenizerError, validate_unigram_document};
    use crate::trainer::UnigramTrainingConfig;

    #[test]
    fn trains_unigram_and_round_trips_spanish_utf8() {
        let corpus = [
            "Numi-Swart responde en español con texto natural.",
            "Las APIs REST permiten intercambiar datos entre aplicaciones.",
            "La programación requiere explicar las decisiones con claridad.",
            "La API devuelve información útil.",
        ];
        let tokenizer = UnigramTokenizer::train_from_texts(
            corpus,
            &UnigramTrainingConfig {
                vocab_size: 256,
                ..UnigramTrainingConfig::default()
            },
        )
        .unwrap();

        let sentence = "La API devuelve información útil.";
        let ids = tokenizer.encode(sentence).unwrap();
        assert!(!ids.is_empty());
        assert_eq!(tokenizer.decode(&ids).unwrap(), sentence);
        assert!(tokenizer.vocab_size() >= 4);
    }

    #[test]
    fn round_trips_spanish_punctuation_newlines_and_code() {
        let corpus = [
            "¡Qué más! ¿Cómo estás? El niño programó una función útil.",
            "La configuración está guardada; después, ejecuta las pruebas.",
            "fn sumar(a: i32, b: i32) -> i32 { a + b }",
            "Primera línea.\nSegunda línea con información y ñ.",
        ];
        let tokenizer = UnigramTokenizer::train_from_texts(
            corpus,
            &UnigramTrainingConfig {
                vocab_size: 256,
                ..UnigramTrainingConfig::default()
            },
        )
        .unwrap();

        for sentence in corpus {
            let ids = tokenizer.encode(sentence).unwrap();
            let decoded = tokenizer.decode(&ids).unwrap();
            assert_eq!(decoded, sentence);
            assert!(!decoded.contains('▁'));
            assert!(!decoded.contains("<unk>"));
        }
    }

    #[test]
    fn special_tokens_have_distinct_valid_ids() {
        let tokenizer = UnigramTokenizer::train_from_texts(
            ["hola mundo", "Numi aprende lenguaje"],
            &UnigramTrainingConfig {
                vocab_size: 256,
                ..UnigramTrainingConfig::default()
            },
        )
        .unwrap();
        let ids = [
            tokenizer.unk_id(),
            tokenizer.bos_id(),
            tokenizer.eos_id(),
            tokenizer.pad_id(),
        ];
        let unique = ids.into_iter().collect::<std::collections::BTreeSet<_>>();
        assert_eq!(unique.len(), 4);
        assert!(ids.iter().all(|id| (*id as usize) < tokenizer.vocab_size()));
    }

    #[test]
    fn accepts_unigram_and_rejects_bpe_documents() {
        assert!(validate_unigram_document(r#"{"model":{"type":"Unigram","vocab":[]}}"#).is_ok());
        assert!(matches!(
            validate_unigram_document(r#"{"model":{"type":"BPE","vocab":[]}}"#),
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
