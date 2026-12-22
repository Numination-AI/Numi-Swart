//! Actual neural next-token training for the Numi-Swart scratch Transformer.
//!
//! Training reads JSONL message records or plain text lines. For ChatML JSONL,
//! only message role/content fields are used; metadata and evaluation answer
//! keys are not included in the training stream.

use std::{
    error::Error,
    fs,
    io::{BufRead, BufReader, Error as IoError, ErrorKind, Write},
    path::{Path, PathBuf},
};

use candle_core::{DType, Device, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model::scratch::{ScratchByteTransformer, ScratchModelConfig, encode_bytes};

#[derive(Clone, Debug)]
pub struct NeuralTrainingConfig {
    pub model: ScratchModelConfig,
    pub steps: usize,
    pub learning_rate: f64,
    /// Loads existing weights if the checkpoint has the same model configuration.
    /// AdamW moments are restarted; this is weight-resume, not optimizer-state resume.
    pub resume_weights: bool,
}

impl Default for NeuralTrainingConfig {
    fn default() -> Self {
        Self {
            model: ScratchModelConfig::default(),
            steps: 100,
            learning_rate: 3.0e-4,
            resume_weights: false,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct NeuralTrainingSummary {
    pub architecture: String,
    pub tokenizer: String,
    pub training_documents: usize,
    pub training_windows: usize,
    pub optimizer_updates: usize,
    pub parameter_count: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub checkpoint_dir: PathBuf,
    pub weights_file: String,
}

#[derive(Clone)]
struct TrainingWindow {
    input_ids: Vec<u32>,
    target_ids: Vec<u32>,
}

fn invalid_input(message: &'static str) -> IoError {
    IoError::new(ErrorKind::InvalidInput, message)
}

fn read_documents(path: &Path) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
    let file = fs::File::open(path)?;
    let reader = BufReader::new(file);
    let mut documents = Vec::new();

    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }

        let parsed = serde_json::from_str::<Value>(&line);
        let mut text = String::new();
        if let Ok(value) = parsed {
            if let Some(messages) = value.get("messages").and_then(Value::as_array) {
                for message in messages {
                    let role = message.get("role").and_then(Value::as_str).unwrap_or("text");
                    let content = message.get("content").and_then(Value::as_str).unwrap_or("");
                    if !content.is_empty() {
                        text.push_str(role);
                        text.push_str(": ");
                        text.push_str(content);
                        text.push('\n');
                    }
                }
            } else if let Some(value) = value.get("text").and_then(Value::as_str) {
                text.push_str(value);
            } else {
                text.push_str(&line);
            }
        } else {
            text.push_str(&line);
        }

        if !text.trim().is_empty() {
            documents.push(text);
        }
    }

    if documents.is_empty() {
        return Err(invalid_input("training file contains no usable text").into());
    }
    Ok(documents)
}

fn build_windows(documents: &[String], context: usize) -> Vec<TrainingWindow> {
    let mut windows = Vec::new();
    for document in documents {
        let ids = encode_bytes(document, true);
        let mut start = 0usize;
        while start + 1 < ids.len() {
            let end = (start + context + 1).min(ids.len());
            let chunk = &ids[start..end];
            if chunk.len() >= 2 {
                windows.push(TrainingWindow {
                    input_ids: chunk[..chunk.len() - 1].to_vec(),
                    target_ids: chunk[1..].to_vec(),
                });
            }
            start += context;
        }
    }
    windows
}

fn window_loss(
    model: &ScratchByteTransformer,
    window: &TrainingWindow,
    device: &Device,
) -> Result<Tensor, Box<dyn Error + Send + Sync>> {
    let input = Tensor::from_vec(
        window.input_ids.clone(),
        (1, window.input_ids.len()),
        device,
    )?;
    let targets = Tensor::from_vec(
        window.target_ids.clone(),
        (window.target_ids.len(),),
        device,
    )?;
    let logits = model
        .forward(&input)?
        .reshape((window.target_ids.len(), model.config().vocab_size))?;
    Ok(candle_nn::loss::cross_entropy(&logits, &targets)?)
}

fn evaluate_loss(
    model: &ScratchByteTransformer,
    windows: &[TrainingWindow],
    device: &Device,
) -> Result<f32, Box<dyn Error + Send + Sync>> {
    let take = windows.len().min(64);
    let mut total = 0.0f64;
    for window in windows.iter().take(take) {
        total += window_loss(model, window, device)?.to_vec0::<f32>()? as f64;
    }
    Ok((total / take as f64) as f32)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), Box<dyn Error + Send + Sync>> {
    let temporary = path.with_extension("tmp");
    {
        let mut file = fs::File::create(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    fs::rename(temporary, path)?;
    Ok(())
}

pub fn train_from_jsonl(
    dataset_path: impl AsRef<Path>,
    checkpoint_dir: impl AsRef<Path>,
    config: NeuralTrainingConfig,
    device: Device,
) -> Result<NeuralTrainingSummary, Box<dyn Error + Send + Sync>> {
    config.model.validate().map_err(invalid_input)?;
    if config.steps == 0 || config.steps > 1_000_000 {
        return Err(invalid_input("steps must be between 1 and 1,000,000").into());
    }
    if !config.learning_rate.is_finite() || config.learning_rate <= 0.0 {
        return Err(invalid_input("learning_rate must be a positive finite number").into());
    }

    let documents = read_documents(dataset_path.as_ref())?;
    let windows = build_windows(&documents, config.model.max_position_embeddings);
    if windows.is_empty() {
        return Err(invalid_input("training data produced no next-token windows").into());
    }

    let checkpoint_dir = checkpoint_dir.as_ref();
    fs::create_dir_all(checkpoint_dir)?;
    let weights_path = checkpoint_dir.join("model.safetensors");
    let config_path = checkpoint_dir.join("config.json");

    if config.resume_weights && weights_path.is_file() {
        let saved: ScratchModelConfig = serde_json::from_slice(&fs::read(&config_path)?)?;
        if saved != config.model {
            return Err(invalid_input(
                "cannot resume: checkpoint architecture differs from requested config",
            )
            .into());
        }
    }

    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = ScratchByteTransformer::new(vb, config.model.clone())?;

    if config.resume_weights && weights_path.is_file() {
        varmap.load(&weights_path)?;
    }

    let initial_loss = evaluate_loss(&model, &windows, &device)?;
    let optimizer_config = ParamsAdamW {
        lr: config.learning_rate,
        ..Default::default()
    };
    let mut optimizer = AdamW::new(varmap.all_vars(), optimizer_config)?;

    for step in 0..config.steps {
        let window = &windows[step % windows.len()];
        let loss = window_loss(&model, window, &device)?;
        optimizer.backward_step(&loss)?;
        if (step + 1) % 25 == 0 || step + 1 == config.steps {
            println!(
                "step={}/{} loss={:.4}",
                step + 1,
                config.steps,
                loss.to_vec0::<f32>()?
            );
        }
    }

    let final_loss = evaluate_loss(&model, &windows, &device)?;
    let variables = varmap.all_vars();
    let parameter_count = variables
        .iter()
        .map(|variable| variable.as_tensor().elem_count())
        .sum();

    let temporary_weights = checkpoint_dir.join("model.safetensors.tmp");
    varmap.save(&temporary_weights)?;
    fs::rename(&temporary_weights, &weights_path)?;

    let config_bytes = serde_json::to_vec_pretty(&config.model)?;
    write_atomic(&config_path, &config_bytes)?;
    let tokenizer = serde_json::json!({
        "type": "NumiByteTokenizer",
        "version": 1,
        "vocab_size": 259,
        "special_tokens": {"bos": 0, "eos": 1, "pad": 2},
        "byte_token_offset": 3,
        "encoding": "UTF-8 bytes"
    });
    write_atomic(
        &checkpoint_dir.join("byte_tokenizer.json"),
        &serde_json::to_vec_pretty(&tokenizer)?,
    )?;
    let state = serde_json::json!({
        "format_version": 1,
        "optimizer": "AdamW",
        "optimizer_state_saved": false,
        "optimizer_updates": config.steps,
        "initial_loss": initial_loss,
        "final_loss": final_loss
    });
    write_atomic(
        &checkpoint_dir.join("training_state.json"),
        &serde_json::to_vec_pretty(&state)?,
    )?;

    Ok(NeuralTrainingSummary {
        architecture: config.model.architecture,
        tokenizer: "NumiByteTokenizer v1".to_owned(),
        training_documents: documents.len(),
        training_windows: windows.len(),
        optimizer_updates: config.steps,
        parameter_count,
        initial_loss,
        final_loss,
        checkpoint_dir: checkpoint_dir.to_path_buf(),
        weights_file: "model.safetensors".to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::{NeuralTrainingConfig, build_windows, train_from_jsonl};
    use crate::model::scratch::ScratchModelConfig;
    use candle_core::Device;
    use std::{fs, io::Write};

    #[test]
    fn builds_shifted_next_token_targets() {
        let windows = build_windows(&["abc".to_owned()], 8);
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].input_ids.len(), windows[0].target_ids.len());
        assert_eq!(windows[0].input_ids[1], b'a' as u32 + 3);
        assert_eq!(windows[0].target_ids[0], windows[0].input_ids[1]);
    }

    #[test]
    fn training_updates_and_exports_safetensors_from_random_initialization() {
        let directory = tempfile::tempdir().unwrap();
        let dataset = directory.path().join("train.jsonl");
        let mut file = fs::File::create(&dataset).unwrap();
        writeln!(file, r#"{{"messages":[{{"role":"user","content":"abcabcabc"}},{{"role":"assistant","content":"abc"}}]}}"#).unwrap();

        let output = directory.path().join("checkpoint");
        let config = NeuralTrainingConfig {
            model: ScratchModelConfig {
                hidden_size: 16,
                intermediate_size: 32,
                num_layers: 1,
                num_attention_heads: 2,
                max_position_embeddings: 16,
                ..ScratchModelConfig::default()
            },
            steps: 2,
            learning_rate: 1e-3,
            resume_weights: false,
        };
        let summary = train_from_jsonl(&dataset, &output, config, Device::Cpu).unwrap();
        assert!(summary.parameter_count > 0);
        assert!(summary.initial_loss.is_finite());
        assert!(summary.final_loss.is_finite());
        assert!(output.join("model.safetensors").is_file());
        assert!(output.join("config.json").is_file());
        assert!(output.join("byte_tokenizer.json").is_file());
    }
}
