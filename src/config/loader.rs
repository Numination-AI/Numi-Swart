use std::{fs, path::Path};

use serde::Deserialize;

use super::validation::ConfigError;

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub app: AppSettings,
    pub api: ApiSettings,
    pub model: ModelSettings,
    pub tokenizer: TokenizerSettings,
    pub memory: MemorySettings,
    pub brain: BrainSettings,
    pub vision: VisionSettings,
}

impl AppConfig {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let contents = fs::read_to_string(path)?;
        let config: Self = serde_json::from_str(&contents)?;
        config.validate()?;
        Ok(config)
    }
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            app: AppSettings::default(),
            api: ApiSettings::default(),
            model: ModelSettings::default(),
            tokenizer: TokenizerSettings::default(),
            memory: MemorySettings::default(),
            brain: BrainSettings::default(),
            vision: VisionSettings::default(),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    pub name: String,
    pub log_level: String,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self { name: "Numi-Swart".into(), log_level: "info".into() }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct ApiSettings {
    pub host: String,
    pub port: u16,
}

impl Default for ApiSettings {
    fn default() -> Self {
        Self { host: "127.0.0.1".into(), port: 9765 }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct ModelSettings {
    pub architecture: String,
    pub provider: String,
    pub repository: String,
    pub revision: String,
    pub weights_dir: String,
    pub max_context_tokens: usize,
}

impl Default for ModelSettings {
    fn default() -> Self {
        Self {
            architecture: "decoder_only_transformer".into(),
            provider: "huggingface".into(),
            repository: "Chikng/Numi-Swart".into(),
            revision: "main".into(),
            weights_dir: "./assets/models".into(),
            max_context_tokens: 2048,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct TokenizerSettings {
    #[serde(rename = "type")]
    pub tokenizer_type: String,
    pub path: String,
    pub vocab_size: usize,
}

impl Default for TokenizerSettings {
    fn default() -> Self {
        Self {
            tokenizer_type: "unigram".into(),
            path: "./assets/vocab/tokenizer.json".into(),
            vocab_size: 32000,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct MemorySettings {
    pub database: String,
    pub lexical_weight: f32,
    pub vector_weight: f32,
    pub max_candidates: usize,
}

impl Default for MemorySettings {
    fn default() -> Self {
        Self {
            database: "./data/numi-memory.sqlite3".into(),
            lexical_weight: 0.45,
            vector_weight: 0.55,
            max_candidates: 2000,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct BrainSettings {
    pub reasoning: bool,
    pub planner: bool,
    pub decision: bool,
    pub guess: bool,
    pub self_reflect: bool,
}

impl Default for BrainSettings {
    fn default() -> Self {
        Self {
            reasoning: true,
            planner: true,
            decision: true,
            guess: true,
            self_reflect: true,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct VisionSettings {
    pub enabled: bool,
}

impl Default for VisionSettings {
    fn default() -> Self {
        Self { enabled: false }
    }
}
