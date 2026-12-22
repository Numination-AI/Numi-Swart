use std::collections::VecDeque;

use thiserror::Error;

use super::{
    config::PerceptionLimits,
    observation::PerceptionResult,
};

#[derive(Clone, Debug, PartialEq)]
pub struct PerceptionSessionEntry {
    pub sequence: u64,
    pub result: PerceptionResult,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PerceptionSessionError {
    #[error("perception session ID cannot be empty")]
    EmptyId,
    #[error("perception session sequence is exhausted")]
    SequenceExhausted,
    #[error("invalid perception limits: {0}")]
    InvalidLimits(String),
    #[error("invalid perception result: {0}")]
    InvalidResult(String),
}

/// Short-lived temporal memory. It retains structured observations and summaries,
/// never the source image, audio, screen capture, or video payload.
#[derive(Clone, Debug)]
pub struct PerceptionSession {
    id: String,
    next_sequence: u64,
    limits: PerceptionLimits,
    entries: VecDeque<PerceptionSessionEntry>,
}

impl PerceptionSession {
    pub fn new(
        id: impl Into<String>,
        limits: PerceptionLimits,
    ) -> Result<Self, PerceptionSessionError> {
        limits
            .validate()
            .map_err(|reason| PerceptionSessionError::InvalidLimits(reason.into()))?;
        let id = id.into();
        if id.trim().is_empty() {
            return Err(PerceptionSessionError::EmptyId);
        }
        Ok(Self {
            id,
            next_sequence: 0,
            limits,
            entries: VecDeque::new(),
        })
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn entries(&self) -> &VecDeque<PerceptionSessionEntry> {
        &self.entries
    }

    pub fn record(
        &mut self,
        result: PerceptionResult,
    ) -> Result<u64, PerceptionSessionError> {
        result
            .validate(self.limits.max_observations, self.limits.max_text_bytes)
            .map_err(PerceptionSessionError::InvalidResult)?;

        let sequence = self.next_sequence;
        self.next_sequence = self
            .next_sequence
            .checked_add(1)
            .ok_or(PerceptionSessionError::SequenceExhausted)?;

        self.entries.push_back(PerceptionSessionEntry { sequence, result });
        while self.entries.len() > self.limits.max_session_results {
            self.entries.pop_front();
        }
        Ok(sequence)
    }

    /// Builds a compact, chronological context card for the reasoning controller.
    pub fn context_card(&self) -> String {
        let mut output = String::new();
        for entry in &self.entries {
            append_bounded(
                &mut output,
                &format!(
                    "[perception:{}:{}] {}: {}",
                    self.id,
                    entry.sequence,
                    modality_label(entry.result.modality),
                    entry.result.summary
                ),
                self.limits.max_context_chars,
            );

            if let Some(visual) = &entry.result.visual {
                let colors = visual
                    .dominant_colors
                    .iter()
                    .take(4)
                    .map(|color| format!("{} ({:.0}%)", color.hex, color.share * 100.0))
                    .collect::<Vec<_>>()
                    .join(", ");
                append_bounded(
                    &mut output,
                    &format!(
                        "  [pixels {}x{}] average={} palette={}",
                        visual.width, visual.height, visual.average_hex, colors
                    ),
                    self.limits.max_context_chars,
                );
                let grid = visual
                    .color_grid
                    .iter()
                    .map(|cell| format!("({},{})={}", cell.column, cell.row, cell.hex))
                    .collect::<Vec<_>>()
                    .join(", ");
                if !grid.is_empty() {
                    append_bounded(
                        &mut output,
                        &format!("  [4x4 color grid] {grid}"),
                        self.limits.max_context_chars,
                    );
                }
            }

            for event in &entry.result.timeline {
                append_bounded(
                    &mut output,
                    &format!(
                        "  [time {}-{}ms] {}",
                        event.start_ms, event.end_ms, event.label
                    ),
                    self.limits.max_context_chars,
                );
            }

            for observation in &entry.result.observations {
                let timestamp = observation
                    .timestamp_ms
                    .map(|value| format!(" at {value}ms"))
                    .unwrap_or_default();
                append_bounded(
                    &mut output,
                    &format!(
                        "  [{:?}{}] {}",
                        observation.kind, timestamp, observation.content
                    ),
                    self.limits.max_context_chars,
                );
            }
            if output.chars().count() >= self.limits.max_context_chars {
                break;
            }
        }
        output
    }
}

fn append_bounded(output: &mut String, line: &str, max_chars: usize) {
    let current = output.chars().count();
    if current >= max_chars {
        return;
    }
    let separator = if output.is_empty() { "" } else { "\n" };
    let remaining = max_chars.saturating_sub(current + separator.chars().count());
    if remaining == 0 {
        return;
    }
    output.push_str(separator);
    output.extend(line.chars().take(remaining));
}

fn modality_label(modality: super::observation::Modality) -> &'static str {
    match modality {
        super::observation::Modality::Text => "text",
        super::observation::Modality::Image => "image",
        super::observation::Modality::Audio => "audio",
        super::observation::Modality::Video => "video",
        super::observation::Modality::Screen => "screen",
        super::observation::Modality::Document => "document",
    }
}

#[cfg(test)]
mod tests {
    use super::{PerceptionSession, PerceptionSessionError};
    use crate::perception::{
        Modality, Observation, ObservationKind, PerceptionLimits, PerceptionResult,
        SpatialRelation, SpatialRelationKind, TemporalEvent,
    };

    fn result(summary: &str) -> PerceptionResult {
        PerceptionResult {
            modality: Modality::Video,
            summary: summary.into(),
            observations: vec![
                Observation {
                    id: "car".into(),
                    kind: ObservationKind::Object,
                    content: "Red car".into(),
                    confidence: 0.9,
                    timestamp_ms: Some(100),
                    region: None,
                },
                Observation {
                    id: "turn".into(),
                    kind: ObservationKind::Action,
                    content: "Turns left".into(),
                    confidence: 0.8,
                    timestamp_ms: Some(200),
                    region: None,
                },
            ],
            spatial_relations: vec![SpatialRelation {
                from_observation: "car".into(),
                relation: SpatialRelationKind::LeftOf,
                to_observation: "turn".into(),
                confidence: 0.7,
            }],
            timeline: vec![TemporalEvent {
                label: "Car changes direction".into(),
                start_ms: 100,
                end_ms: 200,
                observation_ids: vec!["car".into(), "turn".into()],
            }],
            warnings: Vec::new(),
            visual: None,
        }
    }

    #[test]
    fn keeps_a_bounded_number_of_results() {
        let limits = PerceptionLimits {
            max_session_results: 2,
            ..PerceptionLimits::default()
        };
        let mut session = PerceptionSession::new("camera", limits).expect("session");
        session.record(result("first")).expect("first");
        session.record(result("second")).expect("second");
        session.record(result("third")).expect("third");
        assert_eq!(session.entries().len(), 2);
        assert_eq!(session.entries().front().unwrap().result.summary, "second");
    }

    #[test]
    fn context_card_contains_temporal_context_with_a_hard_limit() {
        let limits = PerceptionLimits {
            max_context_chars: 120,
            ..PerceptionLimits::default()
        };
        let mut session = PerceptionSession::new("camera", limits).expect("session");
        session.record(result("Scene contains a red car")).expect("record");
        let card = session.context_card();
        assert!(card.contains("Scene contains a red car"));
        assert!(card.chars().count() <= 120);
    }

    #[test]
    fn rejects_empty_session_ids_and_invalid_results() {
        assert!(matches!(
            PerceptionSession::new(" ", PerceptionLimits::default()),
            Err(PerceptionSessionError::EmptyId)
        ));

        let mut invalid = result("invalid");
        invalid.observations[0].confidence = f32::NAN;
        let mut session =
            PerceptionSession::new("camera", PerceptionLimits::default()).expect("session");
        assert!(matches!(
            session.record(invalid),
            Err(PerceptionSessionError::InvalidResult(_))
        ));
    }
}
