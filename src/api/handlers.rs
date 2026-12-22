use axum::{extract::State, Json};
use serde::Serialize;

use crate::config::AppConfig;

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
