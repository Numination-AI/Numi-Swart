#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineStage {
    Receive,
    Tokenize,
    RetrieveMemory,
    Plan,
    Generate,
    Validate,
    Respond,
}
