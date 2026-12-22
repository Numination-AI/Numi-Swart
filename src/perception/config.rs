use serde::{Deserialize, Serialize};

use super::Modality;

/// Feature switches and resource budgets for the perception subsystem.
///
/// Every non-text modality is opt-in. Text remains available when perception
/// is disabled so existing text-only deployments keep working.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default)]
pub struct PerceptionConfig {
    pub enabled: bool,
    pub images_enabled: bool,
    pub audio_enabled: bool,
    pub video_enabled: bool,
    pub screen_enabled: bool,
    pub documents_enabled: bool,
    pub limits: PerceptionLimits,
}

impl Default for PerceptionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            images_enabled: false,
            audio_enabled: false,
            video_enabled: false,
            screen_enabled: false,
            documents_enabled: false,
            limits: PerceptionLimits::default(),
        }
    }
}

impl PerceptionConfig {
    pub fn supports(&self, modality: Modality) -> bool {
        match modality {
            Modality::Text => true,
            Modality::Image => self.enabled && self.images_enabled,
            Modality::Audio => self.enabled && self.audio_enabled,
            Modality::Video => self.enabled && self.video_enabled,
            Modality::Screen => self.enabled && self.screen_enabled,
            Modality::Document => self.enabled && self.documents_enabled,
        }
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        self.limits.validate()
    }
}

/// Hard limits applied before passing user-supplied media to a model backend.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default)]
pub struct PerceptionLimits {
    /// Maximum combined media bytes for a single perception request.
    pub max_payload_bytes: usize,
    pub max_text_bytes: usize,
    pub max_video_frames: usize,
    pub max_duration_ms: u64,
    pub max_observations: usize,
    /// Number of recent perception results retained in one live session.
    pub max_session_results: usize,
    /// Maximum number of Unicode characters included in a Brain context card.
    pub max_context_chars: usize,
}

impl Default for PerceptionLimits {
    fn default() -> Self {
        Self {
            max_payload_bytes: 16 * 1024 * 1024,
            max_text_bytes: 1024 * 1024,
            max_video_frames: 96,
            max_duration_ms: 120_000,
            max_observations: 512,
            max_session_results: 24,
            max_context_chars: 12 * 1024,
        }
    }
}

impl PerceptionLimits {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.max_payload_bytes == 0
            || self.max_text_bytes == 0
            || self.max_video_frames == 0
            || self.max_duration_ms == 0
            || self.max_observations == 0
            || self.max_session_results == 0
            || self.max_context_chars == 0
        {
            return Err("all perception limits must be greater than zero");
        }
        Ok(())
    }
}
