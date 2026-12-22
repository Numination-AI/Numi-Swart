#[cfg(feature = "candle-engine")]
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use std::{env, path::PathBuf};

    use candle_core::Device;
    use numi_swart::{
        coder::{
            CargoValidationRunner, CoderBudget, CoderRequest, CoderRuntime,
            LocalCoderEnvironment, ValidationCommand,
        },
        model::scratch::ScratchByteEngine,
        coder::IndexLimits,
    };

    let mut args = env::args().skip(1);
    let model_dir = args.next().map(PathBuf::from)
        .or_else(|| env::var("NUMI_MODEL_DIR").ok().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("/content/numi-swart-skills"));
    let workspace = args.next().map(PathBuf::from)
        .unwrap_or(env::current_dir()?);
    let objective = args.collect::<Vec<_>>().join(" ");
    if objective.trim().is_empty() {
        return Err("usage: coder_scratch <checkpoint_dir> <workspace_dir> <programming task>".into());
    }

    let engine = ScratchByteEngine::from_local_dir(&model_dir, Device::Cpu)?;
    let mut environment = LocalCoderEnvironment::new(&workspace, CargoValidationRunner)?;
    let request = CoderRequest {
        objective,
        acceptance_criteria: Vec::new(),
        allowed_paths: Vec::new(),
        approved_validations: Vec::new(),
    };
    let mut budget = CoderBudget::default();
    budget.max_context_tokens = engine.context_length().saturating_sub(1);
    budget.max_tokens_per_call = 192;
    budget.max_total_generated_tokens = 1_536;
    budget.max_cycles = 8;
    budget.max_model_calls = 8;
    budget.max_index_entries_in_prompt = 16;
    budget.max_file_chars_in_prompt = 1_500;

    let report = CoderRuntime.run(
        &engine,
        &mut environment,
        request,
        budget,
        IndexLimits::default(),
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(not(feature = "candle-engine"))]
fn main() {
    eprintln!("Build with --features candle-engine to run the scratch Coder agent.");
}
