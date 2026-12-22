#[cfg(feature = "candle-engine")]
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use std::{env, path::PathBuf};

    use candle_core::Device;
    use numi_swart::training::{NeuralTrainingConfig, train_from_jsonl};
    use numi_swart::model::scratch::ScratchModelConfig;

    let mut args = env::args().skip(1);
    let dataset = args.next().ok_or(
        "usage: train_from_scratch <training.jsonl> [checkpoint_dir]"
    )?;
    let output = args.next().map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/content/numi-scratch"));

    let mut config = NeuralTrainingConfig::default();
    if let Ok(value) = env::var("NUMI_TRAIN_STEPS") {
        config.steps = value.parse()?;
    }
    if let Ok(value) = env::var("NUMI_LEARNING_RATE") {
        config.learning_rate = value.parse()?;
    }
    if let Ok(value) = env::var("NUMI_CONTEXT_LENGTH") {
        config.model.max_position_embeddings = value.parse()?;
    }
    if let Ok(value) = env::var("NUMI_HIDDEN_SIZE") {
        config.model.hidden_size = value.parse()?;
    }
    if let Ok(value) = env::var("NUMI_LAYERS") {
        config.model.num_layers = value.parse()?;
    }
    if let Ok(value) = env::var("NUMI_RESUME_WEIGHTS") {
        config.resume_weights = value == "1" || value.eq_ignore_ascii_case("true");
    }

    let summary = train_from_jsonl(dataset, output, config, Device::Cpu)?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

#[cfg(not(feature = "candle-engine"))]
fn main() {
    eprintln!("Build with --features candle-engine to train the scratch Transformer.");
}
