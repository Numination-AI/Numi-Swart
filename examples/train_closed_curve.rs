use std::{env, error::Error, fs, path::Path};

use numi_swart::training::{TrainingConfig, train_closed_curve_with_config};

fn main() -> Result<(), Box<dyn Error>> {
    let output_path = env::args()
        .nth(1)
        .unwrap_or_else(|| "closed_curve_training.jsonl".to_owned());

    let report = train_closed_curve_with_config(TrainingConfig::default());
    let jsonl = report.dataset.to_jsonl()?;

    if let Some(parent) = Path::new(&output_path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(&output_path, jsonl)?;

    println!("{}", serde_json::to_string_pretty(&report.metrics)?);
    println!("Dataset: {output_path}");
    println!("Examples: {}", report.dataset.examples.len());
    println!("Reached finish: {}", report.reached_finish);

    if !report.reached_finish {
        return Err("the green policy did not reach the finish within its attempt budget".into());
    }
    Ok(())
}
