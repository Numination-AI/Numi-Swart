use serde::{Deserialize, Serialize};

/// Immutable task boundary. The model may summarize it, but cannot rewrite it.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct TaskContract {
    pub objective: String,
    #[serde(default)]
    pub constraints: Vec<String>,
    #[serde(default)]
    pub acceptance_criteria: Vec<String>,
    #[serde(default)]
    pub exclusions: Vec<String>,
    #[serde(default)]
    pub context: Vec<String>,
}

impl TaskContract {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.objective.trim().is_empty() {
            return Err("task objective cannot be empty");
        }
        if self.objective.chars().count() > 2_000
            || self.constraints.len() > 32
            || self.acceptance_criteria.len() > 32
            || self.exclusions.len() > 32
            || self.context.len() > 128
        {
            return Err("task contract exceeds configured size limits");
        }

        let contract_entries = self.constraints.iter()
            .chain(self.acceptance_criteria.iter())
            .chain(self.exclusions.iter());
        if contract_entries.clone()
            .any(|item| item.trim().is_empty() || item.chars().count() > 500)
            || self.context.iter()
                .any(|item| item.trim().is_empty() || item.chars().count() > 8_000)
        {
            return Err("contract entries must be non-empty and within character limits");
        }

        let contract_chars = self.objective.chars().count()
            + self.constraints.iter().map(|item| item.chars().count()).sum::<usize>()
            + self.acceptance_criteria.iter().map(|item| item.chars().count()).sum::<usize>()
            + self.exclusions.iter().map(|item| item.chars().count()).sum::<usize>();
        let context_chars = self.context.iter()
            .map(|item| item.chars().count())
            .sum::<usize>();
        if contract_chars > 4_000 || context_chars > 64_000 {
            return Err("task contract or supplied context exceeds the total character budget");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::TaskContract;

    #[test]
    fn rejects_empty_objective() {
        let contract = TaskContract {
            objective: " ".into(),
            constraints: vec![],
            acceptance_criteria: vec![],
            exclusions: vec![],
            context: vec![],
        };
        assert!(contract.validate().is_err());
    }

    #[test]
    fn keeps_scope_fields_separate() {
        let contract = TaskContract {
            objective: "Fix the parser".into(),
            constraints: vec!["Do not change the public API".into()],
            acceptance_criteria: vec!["Existing tests pass".into()],
            exclusions: vec!["Do not rewrite the application".into()],
            context: vec![],
        };
        assert!(contract.validate().is_ok());
        assert_eq!(contract.exclusions.len(), 1);
    }
}
