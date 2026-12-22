//! Multimodal input normalization and perception contracts.
//!
//! Image pixels are decoded locally for color statistics. Semantic image
//! understanding is an optional Hugging Face Inference Providers adapter.
//! This module does not access cameras, microphones, filesystems, or URLs.

mod image_analysis;
mod input;
mod observation;
mod pipeline;
mod session;
mod visual;

pub mod brain_adapter;
pub mod config;
pub mod local;

#[cfg(feature = "hf-vision")]
pub mod huggingface;

pub use config::{PerceptionConfig, PerceptionLimits};
pub use input::{
    AudioInput, DocumentInput, ImageInput, Input, MediaPayload, ScreenInput, VideoFrame,
    VideoInput,
};
pub use local::HybridImageBackend;
pub use observation::{
    BoundingBox, Modality, Observation, ObservationKind, PerceptionResult,
    SpatialRelation, SpatialRelationKind, TemporalEvent,
};
pub use pipeline::{
    PerceptionBackend, PerceptionError, PerceptionPipeline,
};
pub use session::{PerceptionSession, PerceptionSessionEntry, PerceptionSessionError};
pub use visual::{ColorRegion, ColorSample, VisualAnalysis};
