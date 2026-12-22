//! Multimodal input normalization and local perception contracts.
//!
//! Every model backend is loaded from a local checkpoint directory. There are
//! no hosted inference providers and no network client in this module.

mod image_analysis;
mod input;
mod observation;
mod pipeline;
mod session;
mod visual;

pub mod brain_adapter;
pub mod config;
pub mod local;

pub use config::{PerceptionConfig, PerceptionLimits};
pub use input::{
    AudioInput, DocumentInput, ImageInput, Input, MediaPayload, ScreenInput, VideoFrame,
    VideoInput,
};
pub use local::{LocalImageBackend, LocalPerceptionBackend, LocalPerceptionModel};
pub use observation::{
    BoundingBox, Modality, Observation, ObservationKind, PerceptionResult,
    SpatialRelation, SpatialRelationKind, TemporalEvent,
};
pub use pipeline::{PerceptionBackend, PerceptionError, PerceptionPipeline};
pub use session::{PerceptionSession, PerceptionSessionEntry, PerceptionSessionError};
pub use visual::{ColorRegion, ColorSample, VisualAnalysis};
