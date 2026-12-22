#[cfg(feature = "candle-engine")]
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use std::{env, path::PathBuf};

    use numi_swart::{
        coder::{
            CargoValidationRunner, CoderBudget, CoderRequest, CoderRuntime,
            IndexLimits, LocalCoderEnvironment, ValidationCommand,
        },
        model::{device::select_device, scratch::ScratchUnigramEngine},
    };

    let args = env::args().skip(1).collect::<Vec<_>>();
    let model_dir = args.first().map(PathBuf::from)
        .or_else(|| env::var("NUMI_MODEL_DIR").ok().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("/content/numi-swart-skills"));
    let workspace = args.get(1).map(PathBuf::from)
        .unwrap_or(env::current_dir()?);

    let mut allowed_paths = Vec::new();
    let mut approved_validations = Vec::new();
    let mut objective_parts = Vec::new();
    let mut index = 2usize;

    while index < args.len() {
        match args[index].as_str() {
            "--allow-path" => {
                index += 1;
                let path = args.get(index).ok_or("--allow-path requires a relative path")?;
                allowed_paths.push(path.clone());
            }
            "--approve" => {
                index += 1;
                let value = args.get(index).ok_or("--approve requires a validation name")?;
                let command = match value.as_str() {
                    "cargo_fmt_check" => ValidationCommand::CargoFmtCheck,
                    "cargo_check" => ValidationCommand::CargoCheck,
                    "cargo_test" => ValidationCommand::CargoTest,
                    "cargo_clippy" => ValidationCommand::CargoClippy,
                    _ => return Err(format!("unsupported validation: {value}").into()),
                };
                approved_validations.push(command);
            }
            value => objective_parts.push(value.to_owned()),
        }
        index += 1;
    }

    let objective = objective_parts.join(" ");
    if objective.trim().is_empty() {
        return Err(
            "usage: coder_scratch <checkpoint_dir> <workspace_dir> --allow-path src [--approve cargo_test] <task>"
                .into(),
        );
    }
    if allowed_paths.is_empty() {
        return Err("provide at least one --allow-path to confine Coder file access and patches".into());
    }

    let device = select_device().map_err(std::io::Error::other)?;
    eprintln!("inference_device={device:?}");
    let engine = ScratchUnigramEngine::from_local_dir(&model_dir, device)?;
    engine.ensure_chat_ready(&model_dir)?;
    let mut environment = LocalCoderEnvironment::new(&workspace, CargoValidationRunner)?;
    let request = CoderRequest {
        objective,
        acceptance_criteria: Vec::new(),
        allowed_paths,
        approved_validations,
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
