#[cfg(feature = "candle-engine")]
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use std::{env, io::{self, Read}, path::PathBuf};

    use numi_swart::model::{device::select_device, scratch::ScratchUnigramEngine};

    let mut args = env::args().skip(1);
    let model_dir = args.next().map(PathBuf::from)
        .or_else(|| env::var("NUMI_MODEL_DIR").ok().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("/content/numi-swart-skills"));
    let question = args.collect::<Vec<_>>().join(" ");
    let question = if question.trim().is_empty() {
        let mut input = String::new();
        io::stdin().read_to_string(&mut input)?;
        input
    } else {
        question
    };
    if question.trim().is_empty() {
        return Err("usage: chat_scratch <checkpoint_dir> <question> (or pipe a question on stdin)".into());
    }

    let device = select_device().map_err(std::io::Error::other)?;
    eprintln!("inference_device={device:?}");
    let engine = ScratchUnigramEngine::from_local_dir(&model_dir, device)?;
    engine.ensure_chat_ready(&model_dir)?;
    let prompt = format!(
        "system: You are Numi-Swart, a precise programming assistant. Be honest about uncertainty and never claim to execute tools you did not run.\nuser: {question}\nassistant: "
    );
    let max_new_tokens = env::var("NUMI_MAX_NEW_TOKENS")
        .ok().map(|value| value.parse::<usize>()).transpose()?.unwrap_or(256);
    let temperature = env::var("NUMI_TEMPERATURE").ok()
        .map(|value| value.parse::<f32>()).transpose()?.unwrap_or(0.8);
    let top_k = env::var("NUMI_TOP_K").ok()
        .map(|value| value.parse::<usize>()).transpose()?.unwrap_or(40);
    let seed = env::var("NUMI_SEED").ok()
        .map(|value| value.parse::<u64>()).transpose()?.unwrap_or(13_371);
    let (answer, _) = engine.generate_text_with_settings(
        &prompt, max_new_tokens, temperature, top_k, seed
    )?;
    print!("{answer}");
    Ok(())
}

#[cfg(not(feature = "candle-engine"))]
fn main() {
    eprintln!("Build with --features candle-engine to use the scratch model.");
}
