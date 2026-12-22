pub mod huggingface;

pub trait ModelProvider: Send + Sync {
    fn provider_name(&self) -> &'static str;
}
