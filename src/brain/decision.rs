#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    pub action: String,
    pub confidence: f32,
}

impl Decision {
    pub fn new(action: impl Into<String>, confidence: f32) -> Result<Self, &'static str> {
        if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
            return Err("confidence must be finite and between 0 and 1");
        }
        Ok(Self { action: action.into(), confidence })
    }
}
