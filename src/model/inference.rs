use thiserror::Error;

#[derive(Debug, Error)]
pub enum InferenceError {
    #[error("no inference backend has been loaded")]
    BackendNotLoaded,
    #[error("inference failed: {0}")]
    Backend(String),
}

/// Contract implemented by local decoder backends such as CandleLlamaEngine.
///
/// `generate` receives prompt token IDs and must return only the generated
/// continuation IDs, excluding the prompt prefix. The Brain runtime combines
/// this backend with the Unigram tokenizer to produce structured model turns.
pub trait GenerationBackend: Send + Sync {
    fn generate(
        &self,
        input_token_ids: &[u32],
        max_new_tokens: usize,
    ) -> Result<Vec<u32>, InferenceError>;
}
