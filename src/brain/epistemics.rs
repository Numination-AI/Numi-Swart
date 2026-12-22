//! Epistemic provenance for statements emitted by Brain.
//!
//! These checks validate provenance and shape, not semantic truth. A claim is
//! accepted only when it cites evidence already present in the current state.
//! Model confidence is an estimate and must never be presented as calibrated
//! probability.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use super::belief::Evidence;

pub const MAX_CLAIMS_PER_TURN: usize = 64;
pub const MAX_CLAIM_CHARS: usize = 2_000;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EpistemicKind {
    /// A statement describing something directly present in cited evidence.
    Observation,
    /// A plausible explanation inferred from evidence; not an established fact.
    Prediction,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct EpistemicClaim {
    pub id: String,
    pub statement: String,
    pub kind: EpistemicKind,
    /// Model estimate in 0..=1; it is not a calibrated probability.
    pub confidence: f32,
    #[serde(default)]
    pub evidence_for: Vec<String>,
    #[serde(default)]
    pub evidence_against: Vec<String>,
    /// Required for predictions (for example: "next tool call" or "within 2 days").
    #[serde(default)]
    pub horizon: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct ClaimRejection {
    pub claim_id: String,
    pub reason: String,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct ClaimValidation {
    pub accepted: Vec<EpistemicClaim>,
    pub rejected: Vec<ClaimRejection>,
}

/// Validate claims against the evidence ledger. Unknown evidence references,
/// unsupported claims, duplicate IDs, and unbounded model output are rejected.
pub fn validate_claims(
    claims: &[EpistemicClaim],
    evidence: &[Evidence],
) -> ClaimValidation {
    let known = evidence.iter().map(|item| item.id.as_str()).collect::<HashSet<_>>();
    let mut seen = HashSet::new();
    let mut result = ClaimValidation::default();

    for (index, claim) in claims.iter().enumerate() {
        if index >= MAX_CLAIMS_PER_TURN {
            result.rejected.push(ClaimRejection {
                claim_id: claim.id.clone(),
                reason: format!("A turn may contain at most {MAX_CLAIMS_PER_TURN} claims."),
            });
            continue;
        }

        let mut reason = None;
        if claim.id.trim().is_empty() || claim.statement.trim().is_empty() {
            reason = Some("Claim ID and statement must not be empty.");
        } else if claim.statement.chars().count() > MAX_CLAIM_CHARS
            || claim.evidence_for.len() > 32
            || claim.evidence_against.len() > 32
        {
            reason = Some("Claim statement or evidence references exceed configured limits.");
        } else if !seen.insert(claim.id.as_str()) {
            reason = Some("Claim IDs must be unique within a turn.");
        } else if !claim.confidence.is_finite() || !(0.0..=1.0).contains(&claim.confidence) {
            reason = Some("Claim confidence must be finite and between 0 and 1.");
        } else if claim.evidence_for.is_empty() {
            reason = Some("Claims must cite at least one supporting evidence ID.");
        } else if claim.evidence_for.iter().chain(claim.evidence_against.iter())
            .any(|id| !known.contains(id.as_str()))
        {
            reason = Some("Claim references evidence that is not present in the current state.");
        } else if claim.kind == EpistemicKind::Prediction
            && claim.horizon.as_deref().is_none_or(|value| value.trim().is_empty())
        {
            reason = Some("Predictions must state a time or event horizon.");
        } else if claim.horizon.as_ref().is_some_and(|value| value.chars().count() > 256) {
            reason = Some("Prediction horizon exceeds the configured character limit.");
        }

        match reason {
            Some(reason) => result.rejected.push(ClaimRejection {
                claim_id: claim.id.clone(),
                reason: reason.to_owned(),
            }),
            None => result.accepted.push(claim.clone()),
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::{EpistemicClaim, EpistemicKind, validate_claims};
    use crate::brain::{Evidence, EvidenceKind};

    fn evidence() -> Vec<Evidence> {
        vec![Evidence {
            id: "tool-1".into(),
            content: "Test suite: 42 passed".into(),
            source: "tool:test".into(),
            kind: EvidenceKind::ToolObservation,
        }]
    }

    fn claim(kind: EpistemicKind) -> EpistemicClaim {
        EpistemicClaim {
            id: "claim-1".into(),
            statement: "The test suite passed".into(),
            kind,
            confidence: 0.9,
            evidence_for: vec!["tool-1".into()],
            evidence_against: vec![],
            horizon: (kind == EpistemicKind::Prediction).then(|| "next run".into()),
        }
    }

    #[test]
    fn accepts_observations_with_known_provenance() {
        let result = validate_claims(&[claim(EpistemicKind::Observation)], &evidence());
        assert_eq!(result.accepted.len(), 1);
        assert!(result.rejected.is_empty());
    }

    #[test]
    fn rejects_unsupported_or_unknown_evidence() {
        let mut unsupported = claim(EpistemicKind::Observation);
        unsupported.evidence_for.clear();
        let mut unknown = claim(EpistemicKind::Observation);
        unknown.id = "claim-2".into();
        unknown.evidence_for = vec!["missing".into()];

        let result = validate_claims(&[unsupported, unknown], &evidence());
        assert!(result.accepted.is_empty());
        assert_eq!(result.rejected.len(), 2);
    }

    #[test]
    fn predictions_require_an_explicit_horizon() {
        let mut prediction = claim(EpistemicKind::Prediction);
        prediction.horizon = None;
        let result = validate_claims(&[prediction], &evidence());
        assert!(result.accepted.is_empty());
        assert!(result.rejected[0].reason.contains("horizon"));
    }

    #[test]
    fn rejects_non_finite_confidence_and_duplicate_ids() {
        let mut invalid = claim(EpistemicKind::Observation);
        invalid.confidence = f32::NAN;
        let duplicate = claim(EpistemicKind::Observation);
        let result = validate_claims(&[invalid, duplicate], &evidence());
        assert_eq!(result.accepted.len(), 0);
        assert_eq!(result.rejected.len(), 2);
    }
}
