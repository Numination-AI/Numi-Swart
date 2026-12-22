/// Text input is supported in the initial pipeline. Image perception is
/// reserved for a later, separately feature-gated implementation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
    Text(String),
}
