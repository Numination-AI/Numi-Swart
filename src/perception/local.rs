use std::sync::Arc;

use super::{
    image_analysis::analyze_image,
    input::{Input, MediaPayload},
    observation::{Modality, PerceptionResult},
    pipeline::PerceptionBackend,
};

/// Contract for a locally loaded multimodal model. Implementations load weights
/// from disk and perform inference in-process.
pub trait LocalPerceptionModel: Send + Sync {
    fn model_id(&self) -> &str;
    fn supports(&self, modality: Modality) -> bool;
    fn analyze(&self, input: &Input) -> Result<PerceptionResult, String>;
}

/// Local pixel analyzer. It measures decoded pixels but never invents semantic labels.
pub struct LocalImageBackend { max_image_pixels: u64 }

impl LocalImageBackend {
    pub fn new(max_image_pixels: u64) -> Result<Self, String> {
        if max_image_pixels == 0 {
            return Err("maximum image pixel count must be greater than zero".into());
        }
        Ok(Self { max_image_pixels })
    }

    fn media(input: &Input) -> Result<&MediaPayload, String> {
        match input {
            Input::Image(image) => Ok(&image.media),
            Input::Screen(screen) => Ok(&screen.image),
            _ => Err("local pixel analysis accepts only images and screen captures".into()),
        }
    }
}

impl PerceptionBackend for LocalImageBackend {
    fn analyze(&self, input: &Input) -> Result<PerceptionResult, String> {
        let visual = analyze_image(Self::media(input)?, self.max_image_pixels)?;
        let palette = visual.dominant_colors.iter().take(4)
            .map(|color| format!("{} ({:.0}%)", color.hex, color.share * 100.0))
            .collect::<Vec<_>>().join(", ");
        Ok(PerceptionResult {
            modality: input.modality(),
            summary: format!(
                "Local pixel analysis: {}x{} pixels. Average color {}; dominant palette: {}. Brightness {:.2}; contrast {:.2}.",
                visual.width, visual.height, visual.average_hex,
                if palette.is_empty() { "not available" } else { &palette },
                visual.brightness, visual.contrast
            ),
            observations: Vec::new(),
            spatial_relations: Vec::new(),
            timeline: Vec::new(),
            warnings: vec!["Only decoded pixel measurements were performed. No local semantic vision checkpoint is loaded, so object recognition and OCR are not claimed.".into()],
            visual: Some(visual),
        })
    }
}

/// Routes input to registered local models. Images/screens have a deterministic
/// pixel-analysis fallback; unconfigured modalities fail clearly.
pub struct LocalPerceptionBackend {
    models: Vec<Arc<dyn LocalPerceptionModel>>,
    image_fallback: LocalImageBackend,
}

impl LocalPerceptionBackend {
    pub fn new(max_image_pixels: u64) -> Result<Self, String> {
        Ok(Self { models: Vec::new(), image_fallback: LocalImageBackend::new(max_image_pixels)? })
    }

    pub fn register_model(&mut self, model: Arc<dyn LocalPerceptionModel>) {
        self.models.push(model);
    }

    pub fn loaded_models(&self) -> Vec<&str> {
        self.models.iter().map(|model| model.model_id()).collect()
    }
}

impl PerceptionBackend for LocalPerceptionBackend {
    fn analyze(&self, input: &Input) -> Result<PerceptionResult, String> {
        let modality = input.modality();
        if let Some(model) = self.models.iter().find(|model| model.supports(modality)) {
            let result = model.analyze(input)?;
            if result.modality != modality {
                return Err(format!("local model '{}' returned {:?} for {:?} input",
                    model.model_id(), result.modality, modality));
            }
            return Ok(result);
        }
        match input {
            Input::Image(_) | Input::Screen(_) => self.image_fallback.analyze(input),
            _ => Err(format!("no local model is loaded for {modality:?}; register a local checkpoint-backed Rust model")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LocalPerceptionBackend, LocalPerceptionModel, PerceptionBackend};
    use crate::perception::{Input, Modality, Observation, ObservationKind, PerceptionResult};
    use std::sync::Arc;

    struct LocalTextModel;
    impl LocalPerceptionModel for LocalTextModel {
        fn model_id(&self) -> &str { "test-local-text" }
        fn supports(&self, modality: Modality) -> bool { modality == Modality::Text }
        fn analyze(&self, input: &Input) -> Result<PerceptionResult, String> {
            let Input::Text(text) = input else { return Err("not text".into()) };
            Ok(PerceptionResult {
                modality: Modality::Text, summary: text.clone(),
                observations: vec![Observation {
                    id: "text-0".into(), kind: ObservationKind::Text,
                    content: text.clone(), confidence: 1.0, timestamp_ms: None, region: None,
                }],
                spatial_relations: Vec::new(), timeline: Vec::new(),
                warnings: Vec::new(), visual: None,
            })
        }
    }

    #[test]
    fn routes_to_registered_local_model() {
        let mut backend = LocalPerceptionBackend::new(1_000).expect("backend");
        backend.register_model(Arc::new(LocalTextModel));
        let result = backend.analyze(&Input::Text("local only".into())).expect("result");
        assert_eq!(result.summary, "local only");
        assert_eq!(backend.loaded_models(), vec!["test-local-text"]);
    }

    #[test]
    fn rejects_modalities_without_a_local_model() {
        let backend = LocalPerceptionBackend::new(1_000).expect("backend");
        let error = backend.analyze(&Input::Audio(crate::perception::AudioInput {
            media: crate::perception::MediaPayload::new("audio/wav", vec![1, 2]),
            sample_rate_hz: 16_000, channels: 1, duration_ms: 10, captured_at_ms: None,
        })).unwrap_err();
        assert!(error.contains("no local model is loaded"));
    }
}
