use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightFormat {
    SafeTensors,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct WeightManifest {
    pub format: WeightFormat,
    pub files: Vec<PathBuf>,
    pub tokenizer_file: PathBuf,
}
