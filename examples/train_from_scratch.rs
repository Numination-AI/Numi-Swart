#[cfg(feature = "candle-engine")]
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use std::{env, path::PathBuf};

    use candle_core::Device;
    use numi_swart::training::{NeuralTrainingConfig, train_from_jsonl_paths};

    let mut config = NeuralTrainingConfig::default();
    let mut datasets = Vec::<PathBuf>::new();
    let mut output = PathBuf::from("/content/numi-swart-skills");

    if let Ok(value) = env::var("NUMI_TRAIN_STEPS") { config.steps = value.parse()?; }
    if let Ok(value) = env::var("NUMI_LEARNING_RATE") { config.learning_rate = value.parse()?; }
    if let Ok(value) = env::var("NUMI_CONTEXT_LENGTH") { config.model.max_position_embeddings = value.parse()?; }
    if let Ok(value) = env::var("NUMI_HIDDEN_SIZE") {
        config.model.hidden_size = value.parse()?;
        if env::var("NUMI_INTERMEDIATE_SIZE").is_err() {
            config.model.intermediate_size = config.model.hidden_size.saturating_mul(4).min(4096);
        }
    }
    if let Ok(value) = env::var("NUMI_INTERMEDIATE_SIZE") { config.model.intermediate_size = value.parse()?; }
    if let Ok(value) = env::var("NUMI_LAYERS") { config.model.num_layers = value.parse()?; }
    if let Ok(value) = env::var("NUMI_HEADS") { config.model.num_attention_heads = value.parse()?; }
    if let Ok(value) = env::var("NUMI_VALIDATION_PERCENT") { config.validation_percent = value.parse()?; }
    if let Ok(value) = env::var("NUMI_SEED") { config.seed = value.parse()?; }
    if let Ok(value) = env::var("NUMI_RESUME_WEIGHTS") {
        config.resume_weights = value == "1" || value.eq_ignore_ascii_case("true");
    }

    let args = env::args().skip(1).collect::<Vec<_>>();
    let mut index = 0usize;
    if args.first().is_some_and(|arg| !arg.starts_with("--")) {
        // Backward-compatible form: <dataset.jsonl> [checkpoint_dir]
        datasets.push(PathBuf::from(&args[0]));
        index = 1;
        if args.get(index).is_some_and(|arg| !arg.starts_with("--")) {
            output = PathBuf::from(&args[index]);
            index += 1;
        }
    }

    while index < args.len() {
        match args[index].as_str() {
            "--dataset" => {
                index += 1;
                let value = args.get(index).ok_or("--dataset requires a file path")?;
                datasets.push(PathBuf::from(value));
            }
            "--output" => {
                index += 1;
                let value = args.get(index).ok_or("--output requires a directory")?;
                output = PathBuf::from(value);
            }
            "--steps" => {
                index += 1;
                config.steps = args.get(index).ok_or("--steps requires a number")?.parse()?;
            }
            "--learning-rate" => {
                index += 1;
                config.learning_rate = args.get(index).ok_or("--learning-rate requires a number")?.parse()?;
            }
            "--context" => {
                index += 1;
                config.model.max_position_embeddings = args.get(index).ok_or("--context requires a number")?.parse()?;
            }
            "--hidden" => {
                index += 1;
                config.model.hidden_size = args.get(index).ok_or("--hidden requires a number")?.parse()?;
            }
            "--intermediate" => {
                index += 1;
                config.model.intermediate_size = args.get(index).ok_or("--intermediate requires a number")?.parse()?;
            }
            "--layers" => {
                index += 1;
                config.model.num_layers = args.get(index).ok_or("--layers requires a number")?.parse()?;
            }
            "--heads" => {
                index += 1;
                config.model.num_attention_heads = args.get(index).ok_or("--heads requires a number")?.parse()?;
            }
            "--validation-percent" => {
                index += 1;
                config.validation_percent = args.get(index).ok_or("--validation-percent requires a number")?.parse()?;
            }
            "--seed" => {
                index += 1;
                config.seed = args.get(index).ok_or("--seed requires a number")?.parse()?;
            }
            "--resume-weights" => config.resume_weights = true,
            "--help" | "-h" => {
                println!("train_from_scratch --dataset FILE [--dataset FILE ...] --output DIR [--steps N] [--context N] [--hidden N] [--intermediate N] [--layers N] [--heads N] [--validation-percent N] [--seed N] [--resume-weights]");
                return Ok(());
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
        index += 1;
    }

    if datasets.is_empty() {
        datasets = [
            "assets/training/swart_coder_seed.jsonl",
            "assets/training/swart_interaction_seed.jsonl",
            "assets/training/swart_capabilities_seed.jsonl",
        ].into_iter().map(PathBuf::from).collect();
    }

    let summary = train_from_jsonl_paths(&datasets, output, config, Device::Cpu)?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

#[cfg(not(feature = "candle-engine"))]
fn main() {
    eprintln!("Build with --features candle-engine to train the scratch Transformer.");
}
