#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanStep {
    pub description: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub steps: Vec<PlanStep>,
}
