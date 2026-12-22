use std::collections::HashSet;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceKind {
    UserInput,
    StoredMemory,
    ToolObservation,
    ToolFailure,
    PerceptionObservation,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Evidence {
    pub id: String,
    pub content: String,
    pub source: String,
    pub kind: EvidenceKind,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Hypothesis {
    pub id: String,
    pub statement: String,
    /// Model-estimated confidence; not a calibrated probability.
    pub confidence: f32,
    #[serde(default)]
    pub evidence_for: Vec<String>,
    #[serde(default)]
    pub evidence_against: Vec<String>,
}

impl Hypothesis {
    pub fn is_valid(&self) -> bool {
        !self.id.trim().is_empty()
            && !self.statement.trim().is_empty()
            && self.id.chars().count() <= 128
            && self.statement.chars().count() <= 2_000
            && self.evidence_for.len() <= 32
            && self.evidence_against.len() <= 32
            && self.confidence.is_finite()
            && (0.0..=1.0).contains(&self.confidence)
    }

    pub fn references_known_evidence(&self, evidence: &[Evidence]) -> bool {
        !self.evidence_for.is_empty()
            && self.evidence_for.iter()
                .chain(self.evidence_against.iter())
                .all(|id| evidence.iter().any(|item| item.id == *id))
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct BeliefState {
    pub evidence: Vec<Evidence>,
    pub hypotheses: Vec<Hypothesis>,
    /// Explicitly retains plausible explanations not represented by current hypotheses.
    pub unknowns: Vec<String>,
}

impl BeliefState {
    pub fn add_evidence(&mut self, evidence: Evidence) {
        if !self.evidence.iter().any(|item| item.id == evidence.id) {
            self.evidence.push(evidence);
        }
    }

    pub fn replace_hypotheses(&mut self, hypotheses: Vec<Hypothesis>) {
        let mut seen = HashSet::new();
        self.hypotheses = hypotheses.into_iter()
            .filter(|item| {
                item.is_valid()
                    && item.references_known_evidence(&self.evidence)
                    && seen.insert(item.id.clone())
            })
            .collect();
    }
}

#[cfg(test)]
mod tests {
    use super::{BeliefState, Evidence, EvidenceKind, Hypothesis};

    #[test]
    fn rejects_hypotheses_that_reference_missing_evidence() {
        let mut state = BeliefState::default();
        state.add_evidence(Evidence {
            id: "e1".into(),
            content: "Observed output".into(),
            source: "test".into(),
            kind: EvidenceKind::ToolObservation,
        });
        state.replace_hypotheses(vec![
            Hypothesis {
                id: "h1".into(),
                statement: "Supported hypothesis".into(),
                confidence: 0.7,
                evidence_for: vec!["e1".into()],
                evidence_against: vec![],
            },
            Hypothesis {
                id: "h2".into(),
                statement: "Untraceable hypothesis".into(),
                confidence: 0.8,
                evidence_for: vec!["missing".into()],
                evidence_against: vec![],
            },
        ]);
        assert_eq!(state.hypotheses.len(), 1);
    }

    #[test]
    fn rejects_hypotheses_without_supporting_evidence() {
        let mut state = BeliefState::default();
        state.add_evidence(Evidence {
            id: "e1".into(),
            content: "Observed output".into(),
            source: "test".into(),
            kind: EvidenceKind::ToolObservation,
        });
        state.replace_hypotheses(vec![Hypothesis {
            id: "unsupported".into(),
            statement: "Unsupported statement".into(),
            confidence: 0.8,
            evidence_for: vec![],
            evidence_against: vec![],
        }]);
        assert!(state.hypotheses.is_empty());
    }

    #[test]
    fn preserves_unknown_bucket() {
        let state = BeliefState {
            unknowns: vec!["An unmodelled cause may exist".into()],
            ..BeliefState::default()
        };
        assert_eq!(state.unknowns.len(), 1);
    }
}
