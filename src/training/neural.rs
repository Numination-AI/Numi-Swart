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
struct TrainingDocument {
    prefix: String,
    completion: String,
    assistant_only: bool,
}

impl TrainingDocument {
    fn plain(text: String) -> Self {
        Self { prefix: String::new(), completion: text, assistant_only: false }
    }

    fn assistant(prefix: String, completion: String) -> Self {
        Self { prefix, completion, assistant_only: true }
    }
}

#[derive(Clone)]
struct TrainingWindow {
    input_ids: Vec<u32>,
    target_ids: Vec<u32>,
    /// Index in the model output sequence where assistant targets begin.
    target_start: usize,
}

fn invalid_input(message: &'static str) -> IoError {
    IoError::new(ErrorKind::InvalidInput, message)
}

fn read_documents(path: &Path) -> Result<Vec<TrainingDocument>, Box<dyn Error + Send + Sync>> {
    let file = fs::File::open(path)?;
    let reader = BufReader::new(file);
    let mut documents = Vec::new();

    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }

        let parsed = serde_json::from_str::<Value>(&line);
        if let Ok(value) = parsed {
            if let Some(messages) = value.get("messages").and_then(Value::as_array) {
                let parsed_messages = messages.iter().filter_map(|message| {
                    let role = message.get("role").and_then(Value::as_str).unwrap_or("text");
                    let content = message.get("content").and_then(Value::as_str).unwrap_or("");
                    (!content.is_empty()).then(|| (role.to_owned(), content.to_owned()))
                }).collect::<Vec<_>>();

                if let Some(last_assistant) = parsed_messages.iter().rposition(|(role, _)| role == "assistant") {
                    let mut prefix = String::new();
                    for (role, content) in &parsed_messages[..last_assistant] {
                        prefix.push_str(role);
                        prefix.push_str(": ");
                        prefix.push_str(content);
                        prefix.push('\n');
                    }
                    prefix.push_str("assistant: ");
                    let completion = parsed_messages[last_assistant].1.clone();
                    if !completion.trim().is_empty() {
                        documents.push(TrainingDocument::assistant(prefix, completion));
                    }
                    continue;
                }

                let text = parsed_messages.iter().map(|(role, content)| {
                    format!("{role}: {content}")
                }).collect::<Vec<_>>().join("\n");
                if !text.trim().is_empty() {
                    documents.push(TrainingDocument::plain(text));
                }
            } else if let Some(text) = value.get("text").and_then(Value::as_str) {
                if !text.trim().is_empty() {
                    documents.push(TrainingDocument::plain(text.to_owned()));
                }
            } else {
                documents.push(TrainingDocument::plain(line));
            }
        } else {
            documents.push(TrainingDocument::plain(line));
        }
    }

    if documents.is_empty() {
        return Err(invalid_input("training file contains no usable text").into());
    }
    Ok(documents)
}

fn byte_ids(text: &str) -> Vec<u32> {
    text.as_bytes().iter().map(|byte| u32::from(*byte) + 3).collect()
}

fn tail(values: &[u32], limit: usize) -> Vec<u32> {
    values[values.len().saturating_sub(limit)..].to_vec()
}

/// Chat JSONL uses the preceding messages as context but scores only the final
/// assistant completion. Plain text documents retain next-token language-model
/// training over the entire document.
fn build_windows(documents: &[TrainingDocument], context: usize) -> Vec<TrainingWindow> {
    let mut windows = Vec::new();
    if context < 2 {
        return windows;
    }

    for document in documents {
        if document.assistant_only {
            let prefix_ids = encode_bytes(&document.prefix, false);
            let mut completion_ids = byte_ids(&document.completion);
            completion_ids.push(1); // EOS
            if completion_ids.is_empty() {
                continue;
            }

            let mut start = 0usize;
            while start < completion_ids.len() {
                let context_ids = if start == 0 {
                    tail(&prefix_ids, context - 1)
                } else {
                    tail(&completion_ids[..start], context - 1)
                };
                if context_ids.is_empty() {
                    break;
                }

                // One target token is predicted by the final context position.
                let target_capacity = context - context_ids.len() + 1;
                let target_count = target_capacity.min(completion_ids.len() - start);
                let mut input_ids = context_ids.clone();
                input_ids.extend_from_slice(&completion_ids[start..start + target_count - 1]);
                windows.push(TrainingWindow {
                    input_ids,
                    target_ids: completion_ids[start..start + target_count].to_vec(),
                    target_start: context_ids.len() - 1,
                });
                start += target_count;
            }
        } else {
            let ids = encode_bytes(&document.completion, true);
            let mut start = 0usize;
            while start + 1 < ids.len() {
                let end = (start + context + 1).min(ids.len());
                let chunk = &ids[start..end];
                if chunk.len() >= 2 {
                    windows.push(TrainingWindow {
                        input_ids: chunk[..chunk.len() - 1].to_vec(),
                        target_ids: chunk[1..].to_vec(),
                        target_start: 0,
                    });
                }
                start += context;
            }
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
        .narrow(1, window.target_start, window.target_ids.len())?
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
        "training_objective": "assistant_only_for_chat_jsonl_plain_text_next_token",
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
    use super::{
        NeuralTrainingConfig, TrainingDocument, build_windows, train_from_jsonl,
    };
    use crate::model::scratch::{ScratchModelConfig, encode_bytes};
    use candle_core::Device;
    use std::{fs, io::Write};

    #[test]
    fn builds_shifted_next_token_targets_for_plain_text() {
        let windows = build_windows(&[TrainingDocument::plain("abc".to_owned())], 8);
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].input_ids.len(), windows[0].target_ids.len());
        assert_eq!(windows[0].input_ids[1], b'a' as u32 + 3);
        assert_eq!(windows[0].target_ids[0], windows[0].input_ids[1]);
    }

    #[test]
    fn chat_windows_score_only_the_assistant_completion() {
        let prefix = "system: be accurate\\nuser: explain this\\nassistant: ";
        let documents = [TrainingDocument::assistant(prefix.to_owned(), "yes".to_owned())];
        let windows = build_windows(&documents, 128);
        assert_eq!(windows.len(), 1);

        let expected = "yes".as_bytes().iter()
            .map(|byte| u32::from(*byte) + 3)
            .chain(std::iter::once(1))
            .collect::<Vec<_>>();
        assert_eq!(windows[0].target_ids, expected);
        assert_eq!(windows[0].target_start, encode_bytes(prefix, false).len() - 1);
        assert!(!windows[0].target_ids.contains(&(b'u' as u32 + 3)));
    }

    #[test]
    fn assistant_completion_is_split_without_exceeding_context() {
        let prefix = "user: request\\nassistant: ";
        let documents = [TrainingDocument::assistant(prefix.to_owned(), "abcdefgh".to_owned())];
        let windows = build_windows(&documents, 8);
        assert!(windows.len() > 1);
        for window in windows {
            assert!(window.input_ids.len() <= 8);
            assert!(window.target_start + window.target_ids.len() <= window.input_ids.len());
        }
    }

    #[test]
    fn training_updates_and_exports_safetensors_from_random_initialization() {
        let directory = tempfile::tempdir().unwrap();
        let dataset = directory.path().join("train.jsonl");
        let mut file = fs::File::create(&dataset).unwrap();
        writeln!(
            file,
            r#"{{"messages":[{{"role":"system","content":"Be concise."}},{{"role":"user","content":"abcabcabc"}},{{"role":"assistant","content":"abc"}}],"metadata":{{"private_label":"ignored"}}}}"#
        ).unwrap();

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
