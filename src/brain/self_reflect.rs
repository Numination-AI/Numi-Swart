#[derive(Clone, Debug, Default, PartialEq, Eq)]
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
}
