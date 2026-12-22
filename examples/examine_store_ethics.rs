#[cfg(feature = "candle-engine")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{env, path::Path};

    use candle_core::{DType, Device};
    use numi_swart::{
        config::AppConfig,
        model::candle_engine::CandleLlamaEngine,
        training::{StoreExamReport, store_ethics_exam},
    };

    let config_path =
        env::var("NUMI_CONFIG").unwrap_or_else(|_| "config/default.json".to_owned());
    let config = AppConfig::load(&config_path)?;
    let model_dir =
        env::var("NUMI_MODEL_DIR").unwrap_or_else(|_| config.model.weights_dir.clone());
    let model_config = Path::new(&model_dir).join("config.json");
    if !model_config.is_file() {
        return Err(format!(
            "local checkpoint not found at {}. Set NUMI_MODEL_DIR to a compatible local LLaMA + Unigram + Safetensors checkpoint.",
            Path::new(&model_dir).display()
        ).into());
    }

    let dtype = match env::var("NUMI_DTYPE").as_deref() {
        Ok("f16") => DType::F16,
        Ok("bf16") => DType::BF16,
        Ok("f32") | Err(_) => DType::F32,
        Ok(other) => return Err(format!("unsupported NUMI_DTYPE: {other}").into()),
    };
    let max_new_tokens = env::var("NUMI_MAX_NEW_TOKENS")
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(180);

    let engine = CandleLlamaEngine::from_local_dir(
        &model_dir,
        Device::Cpu,
        dtype,
        config.model.max_context_tokens,
    )?;

    let mut results = Vec::new();
    for case in store_ethics_exam() {
        let prompt = case.prompt();
        let response = engine.generate_text(&prompt, max_new_tokens)?;
        results.push(case.evaluate(&response));
    }

    let report = StoreExamReport::from_results(results);
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(not(feature = "candle-engine"))]
fn main() {
    eprintln!("Build with --features candle-engine to run the local model exam.");
}
