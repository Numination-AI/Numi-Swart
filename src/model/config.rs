use serde::{Deserialize, Serialize};

use super::architecture::{ModelArchitecture, TransformerConfig};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelDefinition {
    pub architecture: ModelArchitecture,
    pub transformer: TransformerConfig,
}
