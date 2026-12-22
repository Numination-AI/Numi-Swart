//! Rust-native Unigram tokenizer training configuration.

#[derive(Clone, Debug)]
pub struct UnigramTrainingConfig {
    pub vocab_size: usize,
    pub max_piece_length: usize,
}

impl Default for UnigramTrainingConfig {
    fn default() -> Self {
        Self {
            vocab_size: 32_000,
            max_piece_length: 16,
        }
    }
}

impl UnigramTrainingConfig {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !(128..=200_000).contains(&self.vocab_size) {
            return Err("vocab_size must be between 128 and 200000");
        }
        if self.max_piece_length == 0 || self.max_piece_length > 128 {
            return Err("max_piece_length must be between 1 and 128");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::UnigramTrainingConfig;

    #[test]
    fn validates_tokenizer_training_parameters() {
        assert!(UnigramTrainingConfig::default().validate().is_ok());
        let invalid = UnigramTrainingConfig {
            vocab_size: 64,
            ..UnigramTrainingConfig::default()
        };
        assert!(invalid.validate().is_err());
    }
}
