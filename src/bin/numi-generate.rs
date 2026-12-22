#[cfg(feature = "candle-engine")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{env, path::Path};

    use candle_core::{DType, Device};
    use numi_swart::{config::AppConfig, model::candle_engine::CandleLlamaEngine};

    let config_path =
        env::var("NUMI_CONFIG").unwrap_or_else(|_| "config/default.json".to_owned());
    let config = AppConfig::load(&config_path)?;

    let prompt = env::args().skip(1).collect::<Vec<_>>().join(" ");
    if prompt.trim().is_empty() {
        return Err("usage: numi-generate \"write a prompt here\"".into());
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
        .unwrap_or(128);

    let local_dir =
        env::var("NUMI_MODEL_DIR").unwrap_or_else(|_| config.model.weights_dir.clone());
    let local_config = Path::new(&local_dir).join("config.json");
    let engine = if local_config.is_file() {
        CandleLlamaEngine::from_local_dir(
            &local_dir,
            Device::Cpu,
            dtype,
            config.model.max_context_tokens,
        )?
    } else {
        let repository = env::var("NUMI_MODEL_REPO")
            .unwrap_or_else(|_| config.model.repository.clone());
        let revision = env::var("NUMI_MODEL_REVISION")
            .unwrap_or_else(|_| config.model.revision.clone());
        CandleLlamaEngine::from_huggingface(
            &repository,
            &revision,
            Device::Cpu,
            dtype,
            config.model.max_context_tokens,
        )?
    };

    let answer = engine.generate_text(&prompt, max_new_tokens)?;
    println!("{answer}");
    Ok(())
}

#[cfg(not(feature = "candle-engine"))]
fn main() {
    eprintln!("Build this binary with --features candle-engine.");
}
