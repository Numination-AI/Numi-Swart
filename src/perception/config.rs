use serde::{Deserialize, Serialize};

use super::Modality;

/// Feature switches and resource budgets for the perception subsystem.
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
            enabled: true,
            images_enabled: true,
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
    /// Maximum decoded source-image pixels (width multiplied by height).
    pub max_image_pixels: u64,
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
            max_image_pixels: 40_000_000,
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
            || self.max_image_pixels == 0
        {
            return Err("all perception limits must be greater than zero");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{PerceptionConfig, PerceptionLimits};

    #[test]
    fn image_perception_is_available_but_unimplemented_modalities_stay_disabled() {
        let config = PerceptionConfig::default();
        assert!(config.enabled);
        assert!(config.images_enabled);
        assert!(!config.audio_enabled);
        assert!(!config.video_enabled);
        assert!(!config.screen_enabled);
        assert!(!config.documents_enabled);
    }

    #[test]
    fn rejects_zero_pixel_budget() {
        let limits = PerceptionLimits {
            max_image_pixels: 0,
            ..PerceptionLimits::default()
        };
        assert!(limits.validate().is_err());
    }
}
