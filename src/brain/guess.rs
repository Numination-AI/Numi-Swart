#[derive(Clone, Debug, PartialEq)]
pub struct Guess {
    pub estimate: String,
    pub confidence: f32,
    pub evidence: Vec<String>,
}

impl Guess {
    pub fn new(
        estimate: impl Into<String>,
        confidence: f32,
        evidence: Vec<String>,
    ) -> Result<Self, &'static str> {
        if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
            return Err("confidence must be finite and between 0 and 1");
        }
        Ok(Self { estimate: estimate.into(), confidence, evidence })
    }
}
