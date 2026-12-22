use super::{
    image_analysis::analyze_image,
    input::{Input, MediaPayload},
    observation::{PerceptionResult},
    pipeline::PerceptionBackend,
};

/// Combines exact local pixel statistics with optional hosted semantic vision.
/// If no inference token is configured, it remains useful for colors and image
/// dimensions but explicitly reports that object recognition was not performed.
pub struct HybridImageBackend {
    model: String,
    question: String,
    max_image_pixels: u64,
    #[cfg(feature = "hf-vision")]
    remote: Option<super::huggingface::HuggingFaceVisionBackend>,
    #[cfg(feature = "hf-vision")]
    remote_init_error: Option<String>,
}

impl HybridImageBackend {
    pub fn new(
        token: Option<String>,
        model: impl Into<String>,
        question: impl Into<String>,
        max_image_pixels: u64,
    ) -> Self {
        let model = model.into();
        let question = question.into();
        #[cfg(feature = "hf-vision")]
        let (remote, remote_init_error) = match token.filter(|value| !value.trim().is_empty()) {
            Some(token) => match super::huggingface::HuggingFaceVisionBackend::new(
                token,
                model.clone(),
                question.clone(),
            ) {
                Ok(backend) => (Some(backend), None),
                Err(error) => (None, Some(error)),
            },
            None => (None, None),
        };
        #[cfg(not(feature = "hf-vision"))]
        let _ = token;

        Self {
            model,
            question,
            max_image_pixels,
            #[cfg(feature = "hf-vision")]
            remote,
            #[cfg(feature = "hf-vision")]
            remote_init_error,
        }
    }

    fn media(input: &Input) -> Result<&MediaPayload, String> {
        match input {
            Input::Image(image) => Ok(&image.media),
            Input::Screen(screen) => Ok(&screen.image),
            _ => Err("local visual analysis accepts an image or screen capture".into()),
        }
    }
}

impl PerceptionBackend for HybridImageBackend {
    fn analyze(&self, input: &Input) -> Result<PerceptionResult, String> {
        let media = Self::media(input)?;
        let visual = analyze_image(media, self.max_image_pixels)?;
        let palette = visual
            .dominant_colors
            .iter()
            .take(4)
            .map(|color| format!("{} ({:.0}%)", color.hex, color.share * 100.0))
            .collect::<Vec<_>>()
            .join(", ");
        let mut local_result = PerceptionResult {
            modality: input.modality(),
            summary: format!(
                "Decoded image: {}x{} pixels. Average color {}. Dominant palette: {}. \
                 Brightness {:.2}; contrast {:.2}.",
                visual.width,
                visual.height,
                visual.average_hex,
                if palette.is_empty() { "not available" } else { &palette },
                visual.brightness,
                visual.contrast
            ),
            observations: Vec::new(),
            spatial_relations: Vec::new(),
            timeline: Vec::new(),
            warnings: Vec::new(),
            visual: Some(visual),
        };

        #[cfg(feature = "hf-vision")]
        {
            if let Some(backend) = &self.remote {
                match backend.analyze(input) {
                    Ok(mut semantic) => {
                        semantic.visual = local_result.visual.take();
                        return Ok(semantic);
                    }
                    Err(error) => local_result.warnings.push(format!(
                        "Hosted semantic vision failed; returning local pixel analysis only: {}",
                        truncate(&error, 240)
                    )),
                }
            } else if let Some(error) = &self.remote_init_error {
                local_result.warnings.push(format!(
                    "Hosted semantic vision could not initialize; returning local pixel analysis only: {}",
                    truncate(error, 240)
                ));
            } else {
                local_result.warnings.push(
                    "Semantic object recognition is inactive. Set HF_TOKEN to enable the Hugging Face vision model."
                        .into(),
                );
            }
        }

        #[cfg(not(feature = "hf-vision"))]
        local_result.warnings.push(
            "Semantic object recognition is unavailable in this build. Rebuild with the hf-vision feature."
                .into(),
        );

        let _ = (&self.model, &self.question);
        Ok(local_result)
    }
}

fn truncate(value: &str, max_chars: usize) -> String {
    value.chars().take(max_chars).collect()
}
