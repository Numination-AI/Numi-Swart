//! Training configuration. The Unigram training loop will be added after
//! its Rust implementation and serialized output are covered by tests.

#[derive(Clone, Debug)]
pub struct UnigramTrainingConfig {
    pub vocab_size: usize,
    pub max_piece_length: usize,
    pub iterations: usize,
}

impl Default for UnigramTrainingConfig {
    fn default() -> Self {
        Self {
            vocab_size: 32_000,
            max_piece_length: 16,
            iterations: 4,
        }
    }
}

impl UnigramTrainingConfig {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.vocab_size < 128 {
            return Err("vocab_size must be at least 128");
        }
        if self.max_piece_length == 0 || self.iterations == 0 {
            return Err("max_piece_length and iterations must be greater than zero");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::UnigramTrainingConfig;

    #[test]
    fn validates_training_parameters() {
        assert!(UnigramTrainingConfig::default().validate().is_ok());
        let invalid = UnigramTrainingConfig {
            vocab_size: 64,
            ..UnigramTrainingConfig::default()
        };
        assert!(invalid.validate().is_err());
    }
}
