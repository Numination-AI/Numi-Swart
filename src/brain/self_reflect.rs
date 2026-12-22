use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct Review {
    pub passed: bool,
    pub issues: Vec<String>,
}

impl Review {
    pub fn passed() -> Self {
        Self { passed: true, issues: Vec::new() }
    }

    pub fn failed(issues: Vec<String>) -> Self {
        Self { passed: false, issues }
    }

    pub fn check_decision(
        candidate_id: &str,
        score_is_finite: bool,
        constraints_satisfied: bool,
    ) -> Self {
        let mut issues = Vec::new();
        if candidate_id.trim().is_empty() {
            issues.push("The selected candidate has no identifier.".to_owned());
        }
        if !score_is_finite {
            issues.push("The selected score is not finite.".to_owned());
        }
        if !constraints_satisfied {
            issues.push("The selected candidate violates a hard constraint.".to_owned());
        }
        if issues.is_empty() { Self::passed() } else { Self::failed(issues) }
    }
}
