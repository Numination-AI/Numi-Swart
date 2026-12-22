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
        if self.constraints.iter().any(|item| item.trim().is_empty())
            || self.acceptance_criteria.iter().any(|item| item.trim().is_empty())
            || self.exclusions.iter().any(|item| item.trim().is_empty())
        {
            return Err("contract entries cannot be empty");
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
