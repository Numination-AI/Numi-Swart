use super::ModelProvider;

#[derive(Clone, Debug)]
pub struct HuggingFaceProvider {
    pub repository: String,
    pub revision: String,
}

impl HuggingFaceProvider {
    pub fn new(repository: impl Into<String>, revision: impl Into<String>) -> Self {
        Self { repository: repository.into(), revision: revision.into() }
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        let mut parts = self.repository.split('/');
        match (parts.next(), parts.next(), parts.next()) {
            (Some(owner), Some(name), None) if !owner.is_empty() && !name.is_empty() => Ok(()),
            _ => Err("Hugging Face repository must use owner/name format"),
        }
    }
}

impl ModelProvider for HuggingFaceProvider {
    fn provider_name(&self) -> &'static str {
        "huggingface"
    }
}
