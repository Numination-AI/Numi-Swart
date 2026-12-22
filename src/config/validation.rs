use thiserror::Error;

use super::loader::AppConfig;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("could not read configuration: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid JSON configuration: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid configuration: {0}")]
    Invalid(String),
}

impl AppConfig {
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.api.host.trim().is_empty() || self.api.port == 0 {
            return Err(ConfigError::Invalid("API host and port must be valid".into()));
        }
        if self.model.repository.trim().is_empty() {
            return Err(ConfigError::Invalid("model.repository cannot be empty".into()));
        }
        if self.model.max_context_tokens == 0 {
            return Err(ConfigError::Invalid(
                "model.max_context_tokens must be greater than zero".into(),
            ));
        }
        if self.tokenizer.tokenizer_type != "unigram" {
            return Err(ConfigError::Invalid(
                "the configured tokenizer type must be unigram".into(),
            ));
        }
        if self.memory.max_candidates == 0 {
            return Err(ConfigError::Invalid(
                "memory.max_candidates must be greater than zero".into(),
            ));
        }

        let weights_sum = self.memory.lexical_weight + self.memory.vector_weight;
        if self.memory.lexical_weight < 0.0
            || self.memory.vector_weight < 0.0
            || (weights_sum - 1.0).abs() > 0.001
        {
            return Err(ConfigError::Invalid(
                "memory lexical_weight and vector_weight must be non-negative and sum to 1"
                    .into(),
            ));
        }

        self.perception
            .validate()
            .map_err(|reason| ConfigError::Invalid(format!("perception.{reason}")))?;

        Ok(())
    }
}
