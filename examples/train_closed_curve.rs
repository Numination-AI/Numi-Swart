use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let report = numi_swart::training::train_closed_curve(8);
    println!("{}", serde_json::to_string_pretty(&report)?);
    if !report.reached_finish {
        std::process::exit(1);
    }
    Ok(())
}
