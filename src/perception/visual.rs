use serde::{Deserialize, Serialize};

/// RGB color measured from decoded image pixels.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ColorSample {
    pub rgb: [u8; 3],
    pub hex: String,
    /// Fraction of sampled pixels assigned to this quantized color bucket.
    pub share: f32,
}

/// Mean color of one cell in a normalized 4x4 image grid.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ColorRegion {
    pub column: u8,
    pub row: u8,
    pub rgb: [u8; 3],
    pub hex: String,
}

/// Deterministic, local pixel statistics. These values describe pixels; they are
/// not object labels and must not be presented as semantic model predictions.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct VisualAnalysis {
    pub width: u32,
    pub height: u32,
    pub average_rgb: [u8; 3],
    pub average_hex: String,
    pub dominant_colors: Vec<ColorSample>,
    /// Relative luminance in the 0..=1 range.
    pub brightness: f32,
    /// Standard deviation of relative luminance in the 0..=0.5 range.
    pub contrast: f32,
    pub color_grid: Vec<ColorRegion>,
}

impl VisualAnalysis {
    pub fn validate(&self) -> Result<(), String> {
        if self.width == 0 || self.height == 0 {
            return Err("visual image dimensions must be non-zero".into());
        }
        if !valid_hex(&self.average_hex) {
            return Err("visual average color must be a six-digit RGB hex value".into());
        }
        if self.dominant_colors.len() > 8 || self.color_grid.len() > 16 {
            return Err("visual palette or color grid exceeds its limit".into());
        }
        if !self.brightness.is_finite() || !(0.0..=1.0).contains(&self.brightness) {
            return Err("visual brightness must be finite and between 0 and 1".into());
        }
        if !self.contrast.is_finite() || !(0.0..=0.5).contains(&self.contrast) {
            return Err("visual contrast must be finite and between 0 and 0.5".into());
        }

        let mut share_sum = 0.0_f32;
        for color in &self.dominant_colors {
            if !valid_hex(&color.hex)
                || !color.share.is_finite()
                || !(0.0..=1.0).contains(&color.share)
            {
                return Err("visual palette contains an invalid color sample".into());
            }
            share_sum += color.share;
        }
        if share_sum > 1.02 {
            return Err("visual palette shares cannot sum to more than 1".into());
        }

        for region in &self.color_grid {
            if region.column > 3 || region.row > 3 || !valid_hex(&region.hex) {
                return Err("visual color grid contains an invalid cell".into());
            }
        }
        Ok(())
    }
}

fn valid_hex(value: &str) -> bool {
    value.len() == 7
        && value.starts_with('#')
        && value.as_bytes()[1..].iter().all(u8::is_ascii_hexdigit)
}
