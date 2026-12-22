use axum::{
    extract::State,
    http::StatusCode,
    Json,
};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde::{Deserialize, Serialize};

use crate::{
    config::AppConfig,
    perception::{
        HybridImageBackend, ImageInput, Input, MediaPayload, Modality, PerceptionError,
        PerceptionPipeline, PerceptionResult,
    },
};

#[derive(Serialize)]
pub struct HealthResponse {
    status: &'static str,
    model_loaded: bool,
}

#[derive(Serialize)]
pub struct ModelListResponse {
    object: &'static str,
    data: Vec<ModelCard>,
}

#[derive(Serialize)]
pub struct ModelCard {
    id: String,
    object: &'static str,
    provider: String,
    loaded: bool,
}

#[derive(Deserialize)]
pub struct ImagePerceptionRequest {
    /// MIME type: image/png, image/jpeg, or image/webp.
    pub mime_type: String,
    /// Standard base64-encoded image bytes (without a data: URL prefix).
    pub image_base64: String,
    pub question: Option<String>,
    pub alt_text: Option<String>,
}

#[derive(Serialize)]
pub struct ApiError {
    error: String,
}

pub async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok", model_loaded: false })
}

pub async fn list_models(State(config): State<AppConfig>) -> Json<ModelListResponse> {
    Json(ModelListResponse {
        object: "list",
        data: vec![ModelCard {
            id: config.model.repository,
            object: "model",
            provider: config.model.provider,
            loaded: false,
        }],
    })
}

/// Analyze one user-supplied image. Pixel measurements run locally; semantic
/// object/scene analysis is attempted only when HF_TOKEN is configured.
pub async fn analyze_image(
    State(config): State<AppConfig>,
    Json(request): Json<ImagePerceptionRequest>,
) -> Result<Json<PerceptionResult>, (StatusCode, Json<ApiError>)> {
    if !config.perception.supports(Modality::Image) {
        return Err(api_error(
            StatusCode::FORBIDDEN,
            "Image perception is disabled in this configuration.",
        ));
    }

    let max_payload = config.perception.limits.max_payload_bytes;
    let max_encoded = max_payload.div_ceil(3).saturating_mul(4);
    if request.image_base64.len() > max_encoded {
        return Err(api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "The encoded image exceeds the configured payload limit.",
        ));
    }

    let max_text = config.perception.limits.max_text_bytes;
    if request.question.as_ref().is_some_and(|value| value.len() > max_text)
        || request.alt_text.as_ref().is_some_and(|value| value.len() > max_text)
    {
        return Err(api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Question or alt text exceeds the configured text limit.",
        ));
    }

    let bytes = STANDARD.decode(request.image_base64.as_bytes()).map_err(|_| {
        api_error(StatusCode::BAD_REQUEST, "image_base64 is not valid standard base64.")
    })?;
    if bytes.len() > max_payload {
        return Err(api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Decoded image exceeds the configured payload limit.",
        ));
    }

    let mime_type = request.mime_type;
    let question = request.question.unwrap_or_default();
    let alt_text = request.alt_text;
    let hf_token = std::env::var("HF_TOKEN").ok();
    let model = std::env::var("NUMI_VISION_MODEL")
        .unwrap_or_else(|_| "Qwen/Qwen3-VL-8B-Instruct:parasail".to_owned());
    let perception_config = config.perception;
    let max_image_pixels = perception_config.limits.max_image_pixels;

    let result = tokio::task::spawn_blocking(move || {
        let input = Input::Image(ImageInput {
            media: MediaPayload::new(mime_type, bytes),
            captured_at_ms: None,
            alt_text,
        });
        let backend = HybridImageBackend::new(
            hf_token,
            model,
            question,
            max_image_pixels,
        );
        PerceptionPipeline::new(backend, perception_config).process(&input)
    })
    .await
    .map_err(|_| {
        api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Image analysis worker failed unexpectedly.",
        )
    })?;

    result
        .map(Json)
        .map_err(|error| match error {
            PerceptionError::Disabled(_) => api_error(
                StatusCode::FORBIDDEN,
                "Image perception is disabled in this configuration.",
            ),
            PerceptionError::PayloadTooLarge { .. } => api_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "Image payload exceeds a configured limit.",
            ),
            PerceptionError::InvalidInput(message) | PerceptionError::Backend(message) => {
                api_error(StatusCode::UNPROCESSABLE_ENTITY, &message)
            }
            PerceptionError::InvalidOutput(message) => {
                api_error(StatusCode::BAD_GATEWAY, &message)
            }
        })
}

fn api_error(status: StatusCode, message: &str) -> (StatusCode, Json<ApiError>) {
    (status, Json(ApiError { error: message.to_owned() }))
}
