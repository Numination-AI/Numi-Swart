use serde::{Deserialize, Serialize};

pub const MAX_PLAN_STEP_CHARS: usize = 500;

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
            .filter_map(|description| {
                let trimmed = description.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.chars().take(MAX_PLAN_STEP_CHARS).collect::<String>())
                }
            })
            .take(max_steps)
            .enumerate()
            .map(|(index, description)| PlanStep { index: index + 1, description })
            .collect();
        Self { objective: objective.into(), steps }
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::{MAX_PLAN_STEP_CHARS, Plan};

    #[test]
    fn plan_omits_blank_steps_and_bounds_descriptions() {
        let plan = Plan::from_steps(
            "Ship a verified fix",
            vec![
                "  ".into(),
                "Inspect the failure".into(),
                "x".repeat(MAX_PLAN_STEP_CHARS + 50),
                "Run tests".into(),
            ],
            2,
        );
        assert_eq!(plan.steps.len(), 2);
        assert_eq!(plan.steps[0].index, 1);
        assert_eq!(plan.steps[0].description, "Inspect the failure");
        assert_eq!(plan.steps[1].description.chars().count(), MAX_PLAN_STEP_CHARS);
    }
}
