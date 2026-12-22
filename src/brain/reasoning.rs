use serde::{Deserialize, Serialize};

/// Processing strategy selector; it does not expose hidden chain-of-thought.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningMode {
    Direct,
    Structured,
}
