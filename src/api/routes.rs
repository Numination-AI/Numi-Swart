use axum::{
    extract::DefaultBodyLimit,
    routing::{get, post},
    Router,
};

use crate::config::AppConfig;

use super::handlers::{analyze_image, health, list_models};

pub fn router(config: AppConfig) -> Router {
    let image_body_limit = config
        .perception
        .limits
        .max_payload_bytes
        .saturating_mul(2)
        .saturating_add(1024 * 1024);

    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/perception/image", post(analyze_image))
        .layer(DefaultBodyLimit::max(image_body_limit))
        .with_state(config)
}
