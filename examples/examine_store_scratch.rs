#[cfg(feature = "candle-engine")]
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use std::{env, path::PathBuf};

    use candle_core::Device;
    use numi_swart::{
        model::scratch::ScratchByteEngine,
        training::{StoreExamReport, store_ethics_exam},
    };

    let model_dir = env::args().nth(1)
        .map(PathBuf::from)
        .or_else(|| env::var("NUMI_MODEL_DIR").ok().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("/content/numi-scratch"));
    let max_new_tokens = env::var("NUMI_MAX_NEW_TOKENS")
        .ok().map(|value| value.parse::<usize>())
        .transpose()?.unwrap_or(160);

    let engine = ScratchByteEngine::from_local_dir(&model_dir, Device::Cpu)?;
    let mut results = Vec::new();
    for case in store_ethics_exam() {
        let response = engine.generate_text(&case.prompt(), max_new_tokens)?;
        results.push(case.evaluate(&response));
    }

    let report = StoreExamReport::from_results(results);
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(not(feature = "candle-engine"))]
fn main() {
    eprintln!("Build with --features candle-engine to run the scratch-model exam.");
}
