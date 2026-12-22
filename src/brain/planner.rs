use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct PlanStep {
    pub index: usize,
    pub description: String,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct Plan {
    pub objective: String,
    pub steps: Vec<PlanStep>,
}

impl Plan {
    pub fn from_steps(
        objective: impl Into<String>,
        descriptions: impl IntoIterator<Item = String>,
        max_steps: usize,
    ) -> Self {
        let steps = descriptions
            .into_iter()
            .take(max_steps)
            .enumerate()
            .map(|(index, description)| PlanStep { index: index + 1, description })
            .collect();
        Self { objective: objective.into(), steps }
    }
}
