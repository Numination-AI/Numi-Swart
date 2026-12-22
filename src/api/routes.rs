use axum::{routing::get, Router};

use crate::config::AppConfig;

use super::handlers::{health, list_models};

pub fn router(config: AppConfig) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .with_state(config)
}
