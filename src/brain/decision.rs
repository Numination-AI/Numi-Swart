use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Decision {
    pub candidate_id: String,
    pub action: String,
    pub score: f32,
    pub confidence: f32,
}

impl Decision {
    pub fn new(
        candidate_id: impl Into<String>,
        action: impl Into<String>,
        score: f32,
        confidence: f32,
    ) -> Result<Self, &'static str> {
        if !score.is_finite() {
            return Err("decision score must be finite");
        }
        if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
            return Err("confidence must be finite and between 0 and 1");
        }
        Ok(Self {
            candidate_id: candidate_id.into(),
            action: action.into(),
            score,
            confidence,
        })
    }
}
