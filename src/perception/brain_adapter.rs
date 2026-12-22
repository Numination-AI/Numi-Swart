use crate::brain::{Evidence, EvidenceKind};

use super::session::PerceptionSession;

/// Converts one temporal session into bounded, source-labelled Brain evidence.
/// Raw media bytes are never copied into Brain memory.
pub fn session_evidence(session: &PerceptionSession) -> Vec<Evidence> {
    let mut evidence = Vec::new();

    for entry in session.entries() {
        let prefix = format!("perception-{}-{}", session.id(), entry.sequence);
        let source = format!("perception/{}", modality_label(entry.result.modality));
        evidence.push(Evidence {
            id: format!("{prefix}-summary"),
            content: entry.result.summary.clone(),
            source: source.clone(),
            kind: EvidenceKind::PerceptionObservation,
        });

        if let Some(visual) = &entry.result.visual {
            evidence.push(Evidence {
                id: format!("{prefix}-visual-metrics"),
                content: format!(
                    "Image {}x{} pixels; average color {}; brightness {:.3}; contrast {:.3}",
                    visual.width, visual.height, visual.average_hex,
                    visual.brightness, visual.contrast
                ),
                source: source.clone(),
                kind: EvidenceKind::PerceptionObservation,
            });
            for (index, color) in visual.dominant_colors.iter().enumerate() {
                evidence.push(Evidence {
                    id: format!("{prefix}-dominant-color-{index}"),
                    content: format!(
                        "Dominant color {} RGB({},{},{}) covers {:.1}% of sampled pixels",
                        color.hex, color.rgb[0], color.rgb[1], color.rgb[2],
                        color.share * 100.0
                    ),
                    source: source.clone(),
                    kind: EvidenceKind::PerceptionObservation,
                });
            }
            for (index, region) in visual.color_grid.iter().enumerate() {
                evidence.push(Evidence {
                    id: format!("{prefix}-color-grid-{index}"),
                    content: format!(
                        "Average color in image grid cell column {}, row {} is {}",
                        region.column, region.row, region.hex
                    ),
                    source: source.clone(),
                    kind: EvidenceKind::PerceptionObservation,
                });
            }
        }

        for observation in &entry.result.observations {
            let region = observation
                .region
                .map(|bounds| {
                    format!(
                        " region=({:.3},{:.3},{:.3},{:.3})",
                        bounds.x, bounds.y, bounds.width, bounds.height
                    )
                })
                .unwrap_or_default();
            evidence.push(Evidence {
                id: format!("{prefix}-observation-{}", observation.id),
                content: format!("{:?}: {}{}", observation.kind, observation.content, region),
                source: source.clone(),
                kind: EvidenceKind::PerceptionObservation,
            });
        }

        for (index, relation) in entry.result.spatial_relations.iter().enumerate() {
            evidence.push(Evidence {
                id: format!("{prefix}-relation-{index}"),
                content: format!(
                    "{} {:?} {}",
                    relation.from_observation, relation.relation, relation.to_observation
                ),
                source: source.clone(),
                kind: EvidenceKind::PerceptionObservation,
            });
        }

        for (index, event) in entry.result.timeline.iter().enumerate() {
            evidence.push(Evidence {
                id: format!("{prefix}-event-{index}"),
                content: format!(
                    "{} ({}ms..{}ms)",
                    event.label, event.start_ms, event.end_ms
                ),
                source: source.clone(),
                kind: EvidenceKind::PerceptionObservation,
            });
        }
    }

    evidence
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
    use super::session_evidence;
    use crate::{
        brain::EvidenceKind,
        perception::{
            ColorSample, Modality, Observation, ObservationKind, PerceptionLimits,
            PerceptionResult, PerceptionSession, TemporalEvent, VisualAnalysis,
        },
    };

    #[test]
    fn exports_typed_evidence_from_a_video_session() {
        let result = PerceptionResult {
            modality: Modality::Video,
            summary: "A person waves".into(),
            observations: vec![Observation {
                id: "gesture".into(),
                kind: ObservationKind::Action,
                content: "Raises a hand".into(),
                confidence: 0.9,
                timestamp_ms: Some(120),
                region: None,
            }],
            spatial_relations: Vec::new(),
            timeline: vec![TemporalEvent {
                label: "Wave".into(),
                start_ms: 100,
                end_ms: 200,
                observation_ids: vec!["gesture".into()],
            }],
            warnings: Vec::new(),
            visual: None,
        };
        let mut session =
            PerceptionSession::new("test-camera", PerceptionLimits::default()).expect("session");
        session.record(result).expect("record");

        let evidence = session_evidence(&session);
        assert_eq!(evidence.len(), 3);
        assert!(evidence.iter().all(|item| {
            item.kind == EvidenceKind::PerceptionObservation
                && item.source == "perception/video"
        }));
        assert!(evidence.iter().any(|item| item.id == "perception-test-camera-0-event-0"));
    }

    #[test]
    fn exports_measured_colors_as_brain_evidence() {
        let result = PerceptionResult {
            modality: Modality::Image,
            summary: "A mostly red image".into(),
            observations: Vec::new(),
            spatial_relations: Vec::new(),
            timeline: Vec::new(),
            warnings: Vec::new(),
            visual: Some(VisualAnalysis {
                width: 10,
                height: 10,
                average_rgb: [250, 10, 10],
                average_hex: "#FA0A0A".into(),
                dominant_colors: vec![ColorSample {
                    rgb: [252, 12, 12],
                    hex: "#FC0C0C".into(),
                    share: 0.9,
                }],
                brightness: 0.2,
                contrast: 0.1,
                color_grid: Vec::new(),
            }),
        };
        let mut session =
            PerceptionSession::new("camera", PerceptionLimits::default()).expect("session");
        session.record(result).expect("record");
        let evidence = session_evidence(&session);
        assert!(evidence.iter().any(|item| {
            item.id == "perception-camera-0-dominant-color-0"
                && item.content.contains("#FC0C0C")
        }));
    }
}
