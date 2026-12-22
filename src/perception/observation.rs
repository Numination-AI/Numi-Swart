use serde::{Deserialize, Serialize};

/// Origin modality of an input or normalized observation.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Text,
    Image,
    Audio,
    Video,
    Screen,
    Document,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ObservationKind {
    Text,
    TextRegion,
    Object,
    Action,
    Scene,
    Speech,
    Sound,
    UiElement,
    Table,
    Chart,
    Diagram,
    Unknown,
}

/// Normalized image coordinates in the inclusive 0.0..=1.0 range.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
pub struct BoundingBox {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl BoundingBox {
    pub fn is_valid(&self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
            && self.x >= 0.0
            && self.y >= 0.0
            && self.width > 0.0
            && self.height > 0.0
            && self.x <= 1.0
            && self.y <= 1.0
            && self.x + self.width <= 1.0
            && self.y + self.height <= 1.0
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Observation {
    pub id: String,
    pub kind: ObservationKind,
    pub content: String,
    /// Model-estimated confidence. This is not a calibrated probability.
    pub confidence: f32,
    pub timestamp_ms: Option<u64>,
    pub region: Option<BoundingBox>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SpatialRelationKind {
    LeftOf,
    RightOf,
    Above,
    Below,
    Inside,
    Contains,
    Overlaps,
    InFrontOf,
    Behind,
    Near,
    Touching,
}

/// Relation graph over observation IDs; no unsupported coordinates are inferred.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct SpatialRelation {
    pub from_observation: String,
    pub relation: SpatialRelationKind,
    pub to_observation: String,
    pub confidence: f32,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct TemporalEvent {
    pub label: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub observation_ids: Vec<String>,
}

/// Structured output consumed by the Brain, memory, and verification layers.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct PerceptionResult {
    pub modality: Modality,
    pub summary: String,
    pub observations: Vec<Observation>,
    pub spatial_relations: Vec<SpatialRelation>,
    pub timeline: Vec<TemporalEvent>,
    pub warnings: Vec<String>,
}

impl PerceptionResult {
    pub fn validate(&self, max_observations: usize) -> Result<(), String> {
        if self.summary.trim().is_empty() {
            return Err("perception summary cannot be empty".into());
        }
        if self.observations.len() > max_observations {
            return Err(format!(
                "perception returned {} observations; the limit is {max_observations}",
                self.observations.len()
            ));
        }

        let mut ids = std::collections::HashSet::with_capacity(self.observations.len());
        for observation in &self.observations {
            if observation.id.trim().is_empty() || !ids.insert(observation.id.as_str()) {
                return Err("observation IDs must be unique and non-empty".into());
            }
            if observation.content.trim().is_empty() {
                return Err(format!("observation '{}' has empty content", observation.id));
            }
            if !valid_confidence(observation.confidence) {
                return Err(format!("observation '{}' has invalid confidence", observation.id));
            }
            if observation.region.is_some_and(|region| !region.is_valid()) {
                return Err(format!("observation '{}' has an invalid bounding box", observation.id));
            }
        }

        for relation in &self.spatial_relations {
            if !ids.contains(relation.from_observation.as_str())
                || !ids.contains(relation.to_observation.as_str())
            {
                return Err("spatial relation references an unknown observation".into());
            }
            if relation.from_observation == relation.to_observation {
                return Err("spatial relation cannot point to the same observation".into());
            }
            if !valid_confidence(relation.confidence) {
                return Err("spatial relation has invalid confidence".into());
            }
        }

        for event in &self.timeline {
            if event.label.trim().is_empty() || event.start_ms > event.end_ms {
                return Err("timeline events need a label and a valid time range".into());
            }
            if event.observation_ids.iter().any(|id| !ids.contains(id.as_str())) {
                return Err("timeline event references an unknown observation".into());
            }
        }

        Ok(())
    }
}

fn valid_confidence(value: f32) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}
