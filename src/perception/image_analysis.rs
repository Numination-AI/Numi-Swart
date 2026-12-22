use std::io::Cursor;

use image::{GenericImageView, ImageReader};

use super::{
    input::MediaPayload,
    visual::{ColorRegion, ColorSample, VisualAnalysis},
};

const SAMPLE_EDGE: u32 = 192;
const GRID_EDGE: u32 = 4;
const MAX_DECODE_ALLOCATION: u64 = 256 * 1024 * 1024;

/// Decode an image and calculate real pixel colors without a remote model.
pub(crate) fn analyze_image(
    media: &MediaPayload,
    max_image_pixels: u64,
) -> Result<VisualAnalysis, String> {
    if max_image_pixels == 0 {
        return Err("maximum image pixel count must be greater than zero".into());
    }

    let mut reader = ImageReader::new(Cursor::new(media.bytes.as_slice()))
        .with_guessed_format()
        .map_err(|error| format!("could not identify image format: {error}"))?;

    let mut limits = image::Limits::default();
    limits.max_image_width = Some(16_384);
    limits.max_image_height = Some(16_384);
    limits.max_alloc = Some(MAX_DECODE_ALLOCATION);
    reader.limits(limits);

    let decoded = reader
        .decode()
        .map_err(|error| format!("could not decode image pixels: {error}"))?;
    let (width, height) = decoded.dimensions();
    let pixels_total = u64::from(width).saturating_mul(u64::from(height));
    if pixels_total == 0 || pixels_total > max_image_pixels {
        return Err(format!(
            "image contains {pixels_total} pixels; the configured limit is {max_image_pixels}"
        ));
    }

    let sampled = decoded.thumbnail(SAMPLE_EDGE, SAMPLE_EDGE).to_rgb8();
    let (sample_width, sample_height) = sampled.dimensions();
    let sample_count = u64::from(sample_width) * u64::from(sample_height);
    if sample_count == 0 {
        return Err("decoded image contains no sampleable pixels".into());
    }

    let mut channel_sum = [0_u64; 3];
    let mut luminance_sum = 0.0_f64;
    let mut histogram = std::collections::BTreeMap::<(u8, u8, u8), u64>::new();
    let mut grid_sum = [[0_u64; 3]; 16];
    let mut grid_count = [0_u64; 16];

    for (x, y, pixel) in sampled.enumerate_pixels() {
        let [red, green, blue] = pixel.0;
        channel_sum[0] += u64::from(red);
        channel_sum[1] += u64::from(green);
        channel_sum[2] += u64::from(blue);

        let luminance = relative_luminance(red, green, blue);
        luminance_sum += luminance;

        let bucket = (red >> 3, green >> 3, blue >> 3);
        *histogram.entry(bucket).or_insert(0) += 1;

        let column = (x * GRID_EDGE / sample_width).min(GRID_EDGE - 1) as usize;
        let row = (y * GRID_EDGE / sample_height).min(GRID_EDGE - 1) as usize;
        let cell = row * GRID_EDGE as usize + column;
        grid_sum[cell][0] += u64::from(red);
        grid_sum[cell][1] += u64::from(green);
        grid_sum[cell][2] += u64::from(blue);
        grid_count[cell] += 1;
    }

    let average_rgb = [
        (channel_sum[0] / sample_count) as u8,
        (channel_sum[1] / sample_count) as u8,
        (channel_sum[2] / sample_count) as u8,
    ];
    let mean_luminance = luminance_sum / sample_count as f64;
    let mut variance_sum = 0.0_f64;
    for pixel in sampled.pixels() {
        let luminance = relative_luminance(pixel[0], pixel[1], pixel[2]);
        variance_sum += (luminance - mean_luminance).powi(2);
    }

    let mut ranked = histogram.into_iter().collect::<Vec<_>>();
    ranked.sort_by(|left, right| {
        right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0))
    });
    let dominant_colors = ranked
        .into_iter()
        .take(6)
        .map(|((red, green, blue), count)| {
            let rgb = [
                (red * 8 + 4).min(255),
                (green * 8 + 4).min(255),
                (blue * 8 + 4).min(255),
            ];
            ColorSample {
                rgb,
                hex: to_hex(rgb),
                share: count as f32 / sample_count as f32,
            }
        })
        .collect();

    let mut color_grid = Vec::with_capacity(16);
    for row in 0..GRID_EDGE as usize {
        for column in 0..GRID_EDGE as usize {
            let cell = row * GRID_EDGE as usize + column;
            let count = grid_count[cell];
            if count == 0 {
                continue;
            }
            let rgb = [
                (grid_sum[cell][0] / count) as u8,
                (grid_sum[cell][1] / count) as u8,
                (grid_sum[cell][2] / count) as u8,
            ];
            color_grid.push(ColorRegion {
                column: column as u8,
                row: row as u8,
                rgb,
                hex: to_hex(rgb),
            });
        }
    }

    let result = VisualAnalysis {
        width,
        height,
        average_rgb,
        average_hex: to_hex(average_rgb),
        dominant_colors,
        brightness: mean_luminance as f32,
        contrast: (variance_sum / sample_count as f64).sqrt() as f32,
        color_grid,
    };
    result.validate()?;
    Ok(result)
}

fn relative_luminance(red: u8, green: u8, blue: u8) -> f64 {
    fn linear(channel: u8) -> f64 {
        let value = f64::from(channel) / 255.0;
        if value <= 0.04045 {
            value / 12.92
        } else {
            ((value + 0.055) / 1.055).powf(2.4)
        }
    }
    0.2126 * linear(red) + 0.7152 * linear(green) + 0.0722 * linear(blue)
}

pub(crate) fn to_hex(rgb: [u8; 3]) -> String {
    format!("#{:02X}{:02X}{:02X}", rgb[0], rgb[1], rgb[2])
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use image::{DynamicImage, ImageFormat, Rgb, RgbImage};

    use super::analyze_image;
    use crate::perception::MediaPayload;

    fn png_bytes() -> Vec<u8> {
        let mut image = RgbImage::new(8, 8);
        for y in 0..8 {
            for x in 0..8 {
                let color = if x < 6 { Rgb([255, 0, 0]) } else { Rgb([0, 0, 255]) };
                image.put_pixel(x, y, color);
            }
        }
        let mut cursor = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(image)
            .write_to(&mut cursor, ImageFormat::Png)
            .expect("encode test image");
        cursor.into_inner()
    }

    #[test]
    fn measures_dimensions_average_and_dominant_colors_from_real_pixels() {
        let media = MediaPayload::new("image/png", png_bytes());
        let analysis = analyze_image(&media, 1_000).expect("decode image");

        assert_eq!((analysis.width, analysis.height), (8, 8));
        assert!(analysis.dominant_colors.iter().any(|color| color.hex == "#FC0404"));
        assert!(analysis.dominant_colors.iter().any(|color| color.hex == "#0404FC"));
        assert!(analysis.validate().is_ok());
    }

    #[test]
    fn rejects_images_over_the_pixel_budget() {
        let media = MediaPayload::new("image/png", png_bytes());
        let error = analyze_image(&media, 16).expect_err("pixel limit");
        assert!(error.contains("pixels"));
    }

    #[test]
    fn rejects_invalid_image_bytes() {
        let media = MediaPayload::new("image/png", vec![0, 1, 2, 3]);
        assert!(analyze_image(&media, 100).is_err());
    }
}
