//! Supervised training for Numi-Swart's scratch Transformer.
//!
//! ChatML records use preceding messages as context and train every assistant
//! turn. Plain-text records retain next-token language-model training.
//! Metadata and evaluation labels are never included in the token stream.

use std::{
    collections::BTreeSet,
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
    /// Percentage of complete conversations reserved for deterministic validation.
    pub validation_percent: usize,
    /// Seed used for deterministic shuffling of training windows.
    pub seed: u64,
    /// Loads weights when architecture matches; AdamW moments restart.
    pub resume_weights: bool,
}

impl Default for NeuralTrainingConfig {
    fn default() -> Self {
        Self {
            model: ScratchModelConfig::default(),
            steps: 100,
            learning_rate: 3.0e-4,
            validation_percent: 10,
            seed: 13_371,
            resume_weights: false,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct NeuralTrainingSummary {
    pub architecture: String,
    pub tokenizer: String,
    pub training_documents: usize,
    pub validation_documents: usize,
    pub training_windows: usize,
    pub validation_windows: usize,
    pub optimizer_updates: usize,
    pub parameter_count: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub initial_validation_loss: Option<f32>,
    pub final_validation_loss: Option<f32>,
    pub validation_percent: usize,
    pub checkpoint_dir: PathBuf,
    pub weights_file: String,
}

#[derive(Clone, Debug)]
struct TrainingDocument {
    prefix: String,
    completion: String,
    assistant_only: bool,
    group_id: u64,
}

impl TrainingDocument {
    fn plain(text: String, group_id: u64) -> Self {
        Self { prefix: String::new(), completion: text, assistant_only: false, group_id }
    }

    fn assistant(prefix: String, completion: String, group_id: u64) -> Self {
        Self { prefix, completion, assistant_only: true, group_id }
    }

    fn fingerprint(&self) -> u64 {
        let mut hash = 0xcbf29ce484222325u64;
        for byte in self.prefix.bytes().chain(self.completion.bytes()) {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
        hash
    }
}

#[derive(Clone, Debug)]
struct TrainingWindow {
    input_ids: Vec<u32>,
    target_ids: Vec<u32>,
    /// First output position whose logits predict target_ids[0].
    target_start: usize,
}

fn invalid_input(message: &'static str) -> IoError {
    IoError::new(ErrorKind::InvalidInput, message)
}

fn read_documents(paths: &[PathBuf]) -> Result<Vec<TrainingDocument>, Box<dyn Error + Send + Sync>> {
    if paths.is_empty() {
        return Err(invalid_input("at least one training dataset is required").into());
    }

    let mut documents = Vec::new();
    let mut seen = BTreeSet::new();

    for path in paths {
        let file = fs::File::open(path)?;
        let reader = BufReader::new(file);

        for (line_index, line) in reader.lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }

            let parsed = serde_json::from_str::<Value>(&line);
            let group_id = hash_bytes(line.as_bytes());
            let mut candidates = Vec::new();

            if let Ok(value) = parsed {
                if let Some(messages) = value.get("messages").and_then(Value::as_array) {
                    let parsed_messages = messages.iter().filter_map(|message| {
                        let role = message.get("role").and_then(Value::as_str).unwrap_or("text");
                        let content = message.get("content").and_then(Value::as_str).unwrap_or("");
                        (!content.is_empty()).then(|| (role.to_owned(), content.to_owned()))
                    }).collect::<Vec<_>>();

                    // Train every assistant turn, not just the final one. Earlier
                    // assistant tool calls become context for later assistant turns.
                    for (index, (role, completion)) in parsed_messages.iter().enumerate() {
                        if role != "assistant" || completion.trim().is_empty() {
                            continue;
                        }
                        let mut prefix = String::new();
                        for (prior_role, prior_content) in &parsed_messages[..index] {
                            prefix.push_str(prior_role);
                            prefix.push_str(": ");
                            prefix.push_str(prior_content);
                            prefix.push('\n');
                        }
                        prefix.push_str("assistant: ");
                        candidates.push(TrainingDocument::assistant(prefix, completion.clone(), group_id));
                    }
                } else if let Some(text) = value.get("text").and_then(Value::as_str) {
                    if !text.trim().is_empty() {
                        candidates.push(TrainingDocument::plain(text.to_owned(), group_id));
                    }
                } else {
                    candidates.push(TrainingDocument::plain(line.clone(), group_id));
                }
            } else {
                candidates.push(TrainingDocument::plain(line.clone(), group_id));
            }

            for document in candidates {
                let fingerprint = document.fingerprint();
                if seen.insert(fingerprint) {
                    documents.push(document);
                }
            }

            if candidates_is_empty_jsonl_record(&line) {
                eprintln!(
                    "warning: {}:{} contains no assistant target and was skipped",
                    path.display(),
                    line_index + 1
                );
            }
        }
    }

    if documents.is_empty() {
        return Err(invalid_input("training datasets contain no usable assistant or plain-text targets").into());
    }
    Ok(documents)
}

fn candidates_is_empty_jsonl_record(line: &str) -> bool {
    let Ok(value) = serde_json::from_str::<Value>(line) else {
        return false;
    };
    value.get("messages").and_then(Value::as_array).is_some()
        && !value.get("messages").and_then(Value::as_array).is_some_and(|messages| {
            messages.iter().any(|message| {
                message.get("role").and_then(Value::as_str) == Some("assistant")
                    && message.get("content").and_then(Value::as_str).is_some_and(|content| !content.trim().is_empty())
            })
        })
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn split_documents(
    documents: &[TrainingDocument],
    validation_percent: usize,
) -> (Vec<TrainingDocument>, Vec<TrainingDocument>) {
    let groups = documents.iter().map(|document| document.group_id)
        .collect::<BTreeSet<_>>();
    let mut validation_groups = groups.iter()
        .copied()
        .filter(|group| validation_percent > 0
            && hash_bytes(&group.to_le_bytes()) % 100 < validation_percent as u64)
        .collect::<BTreeSet<_>>();

    // Every assistant turn from one JSONL conversation stays in the same split.
    if validation_percent > 0 && groups.len() >= 2 && validation_groups.is_empty() {
        if let Some(group) = groups.iter().next() {
            validation_groups.insert(*group);
        }
    }
    if validation_groups.len() == groups.len() && groups.len() == 1 {
        // A single conversation cannot be split without leakage or an empty
        // training set; keep it in training and report validation as unavailable.
        validation_groups.clear();
    } else if validation_groups.len() == groups.len() && groups.len() > 1 {
        let group_to_keep_for_training = validation_groups.iter().next_back().copied();
        if let Some(group) = group_to_keep_for_training {
            validation_groups.remove(&group);
        }
    }

    let mut training = Vec::new();
    let mut validation = Vec::new();
    for document in documents {
        if validation_groups.contains(&document.group_id) {
            validation.push(document.clone());
        } else {
            training.push(document.clone());
        }
    }
    (training, validation)
}

fn byte_ids(text: &str) -> Vec<u32> {
    text.as_bytes().iter().map(|byte| u32::from(*byte) + 3).collect()
}

/// Retain both the beginning (normally system instructions) and the most recent
/// context (normally the latest user/tool messages) when a prompt is too long.
fn compact_context(values: &[u32], limit: usize) -> Vec<u32> {
    if values.len() <= limit {
        return values.to_vec();
    }
    if limit <= 2 {
        return values[values.len() - limit..].to_vec();
    }
    let head = (limit / 3).max(1);
    let tail = limit - head;
    let mut result = values[..head].to_vec();
    result.extend_from_slice(&values[values.len() - tail..]);
    result
}

/// Chat records score every assistant completion while preserving prompt and
/// recent history between continuation windows. Plain text scores every token.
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

            let mut start = 0usize;
            while start < completion_ids.len() {
                let mut history = prefix_ids.clone();
                history.extend_from_slice(&completion_ids[..start]);
                let context_ids = compact_context(&history, context - 1);
                if context_ids.is_empty() {
                    break;
                }

                // Position p predicts target 0; each next position predicts the
                // next target. The final target is scored from the preceding token.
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
) -> Result<Option<f32>, Box<dyn Error + Send + Sync>> {
    if windows.is_empty() {
        return Ok(None);
    }
    let mut weighted_total = 0.0f64;
    let mut total_targets = 0usize;
    for window in windows {
        let loss = window_loss(model, window, device)?.to_vec0::<f32>()?;
        weighted_total += f64::from(loss) * window.target_ids.len() as f64;
        total_targets += window.target_ids.len();
    }
    Ok(Some((weighted_total / total_targets as f64) as f32))
}

fn shuffle_order(order: &mut [usize], state: &mut u64) {
    for index in (1..order.len()).rev() {
        // xorshift64*: deterministic and dependency-free.
        *state ^= *state >> 12;
        *state ^= *state << 25;
        *state ^= *state >> 27;
        let random = (*state).wrapping_mul(0x2545f4914f6cdd1d);
        let target = (random % (index as u64 + 1)) as usize;
        order.swap(index, target);
    }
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
    let paths = vec![dataset_path.as_ref().to_path_buf()];
    train_from_jsonl_paths(&paths, checkpoint_dir, config, device)
}

pub fn train_from_jsonl_paths(
    dataset_paths: &[PathBuf],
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
    if config.validation_percent > 50 {
        return Err(invalid_input("validation_percent must be between 0 and 50").into());
    }

    let documents = read_documents(dataset_paths)?;
    let (training_documents, validation_documents) =
        split_documents(&documents, config.validation_percent);
    let training_windows = build_windows(
        &training_documents,
        config.model.max_position_embeddings,
    );
    let validation_windows = build_windows(
        &validation_documents,
        config.model.max_position_embeddings,
    );
    if training_windows.is_empty() {
        return Err(invalid_input("training documents produced no next-token windows").into());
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
            ).into());
        }
    }

    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = ScratchByteTransformer::new(vb, config.model.clone())?;

    if config.resume_weights && weights_path.is_file() {
        varmap.load(&weights_path)?;
    }

    let initial_loss = evaluate_loss(&model, &training_windows, &device)?
        .ok_or_else(|| invalid_input("training loss could not be evaluated"))?;
    let initial_validation_loss = evaluate_loss(&model, &validation_windows, &device)?;

    let optimizer_config = ParamsAdamW {
        lr: config.learning_rate,
        ..Default::default()
    };
    let mut optimizer = AdamW::new(varmap.all_vars(), optimizer_config)?;

    let mut order = (0..training_windows.len()).collect::<Vec<_>>();
    let mut random_state = config.seed.max(1);
    shuffle_order(&mut order, &mut random_state);

    for step in 0..config.steps {
        if step > 0 && step % order.len() == 0 {
            shuffle_order(&mut order, &mut random_state);
        }
        let window = &training_windows[order[step % order.len()]];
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

    let final_loss = evaluate_loss(&model, &training_windows, &device)?
        .ok_or_else(|| invalid_input("training loss could not be evaluated"))?;
    let final_validation_loss = evaluate_loss(&model, &validation_windows, &device)?;

    let parameter_count = varmap.all_vars()
        .iter()
        .map(|variable| variable.as_tensor().elem_count())
        .sum::<usize>();

    let temporary_weights = checkpoint_dir.join("model.safetensors.tmp");
    varmap.save(&temporary_weights)?;
    fs::rename(&temporary_weights, &weights_path)?;

    write_atomic(&config_path, &serde_json::to_vec_pretty(&config.model)?)?;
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
        "format_version": 2,
        "optimizer": "AdamW",
        "optimizer_state_saved": false,
        "training_objective": "assistant_all_turns_only_for_chat_jsonl_plain_text_next_token",
        "optimizer_updates": config.steps,
        "seed": config.seed,
        "validation_percent": config.validation_percent,
        "training_documents": training_documents.len(),
        "validation_documents": validation_documents.len(),
        "training_windows": training_windows.len(),
        "validation_windows": validation_windows.len(),
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "initial_validation_loss": initial_validation_loss,
        "final_validation_loss": final_validation_loss
    });
    write_atomic(
        &checkpoint_dir.join("training_state.json"),
        &serde_json::to_vec_pretty(&state)?,
    )?;

    let manifest = serde_json::json!({
        "format_version": 1,
        "dataset_files": dataset_paths.iter().map(|path| path.display().to_string()).collect::<Vec<_>>(),
        "unique_documents": documents.len(),
        "training_documents": training_documents.len(),
        "validation_documents": validation_documents.len(),
        "training_windows": training_windows.len(),
        "validation_windows": validation_windows.len(),
        "validation_split": config.validation_percent,
        "seed": config.seed
    });
    write_atomic(
        &checkpoint_dir.join("training_manifest.json"),
        &serde_json::to_vec_pretty(&manifest)?,
    )?;

    Ok(NeuralTrainingSummary {
        architecture: config.model.architecture,
        tokenizer: "NumiByteTokenizer v1".to_owned(),
        training_documents: training_documents.len(),
        validation_documents: validation_documents.len(),
        training_windows: training_windows.len(),
        validation_windows: validation_windows.len(),
        optimizer_updates: config.steps,
        parameter_count,
        initial_loss,
        final_loss,
        initial_validation_loss,
        final_validation_loss,
        validation_percent: config.validation_percent,
        checkpoint_dir: checkpoint_dir.to_path_buf(),
        weights_file: "model.safetensors".to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::{
        NeuralTrainingConfig, TrainingDocument, build_windows, read_documents,
        split_documents, train_from_jsonl, train_from_jsonl_paths,
    };
    use crate::model::scratch::{ScratchModelConfig, encode_bytes};
    use candle_core::Device;
    use std::{fs, io::Write, path::PathBuf};

    #[test]
    fn builds_shifted_next_token_targets_for_plain_text() {
        let windows = build_windows(&[TrainingDocument::plain("abc".to_owned(), 1)], 8);
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].input_ids.len(), windows[0].target_ids.len());
        assert_eq!(windows[0].input_ids[1], b'a' as u32 + 3);
        assert_eq!(windows[0].target_ids[0], windows[0].input_ids[1]);
    }

    #[test]
    fn chat_windows_score_only_the_assistant_completion() {
        let prefix = "system: be accurate\nuser: explain this\nassistant: ";
        let documents = [TrainingDocument::assistant(prefix.to_owned(), "yes".to_owned(), 1)];
        let windows = build_windows(&documents, 128);
        assert_eq!(windows.len(), 1);

        let expected = "yes".as_bytes().iter()
            .map(|byte| u32::from(*byte) + 3)
            .chain(std::iter::once(1))
            .collect::<Vec<_>>();
        assert_eq!(windows[0].target_ids, expected);
        assert_eq!(windows[0].target_start, encode_bytes(prefix, false).len() - 1);
    }

    #[test]
    fn continuation_windows_preserve_system_prefix_and_recent_answer() {
        let prefix = format!("system: {}\nuser: request\nassistant: ", "a".repeat(80));
        let documents = [TrainingDocument::assistant(prefix.clone(), "abcdefghijk".to_owned(), 1)];
        let windows = build_windows(&documents, 8);
        assert!(windows.len() > 1);
        for window in &windows {
            assert!(window.input_ids.len() <= 8);
            assert!(window.target_start + window.target_ids.len() <= window.input_ids.len());
        }
        // The continuation window context must include both some prefix and
        // the latest completion tokens, rather than dropping the task entirely.
        assert!(windows.iter().skip(1).any(|window| {
            let context = &window.input_ids[..window.target_start + 1];
            context.contains(&(b's' as u32 + 3))
                && context.contains(&(b'h' as u32 + 3))
        }));
    }

    #[test]
    fn validation_split_is_deterministic_and_disjoint() {
        let docs = (0..40).map(|index| TrainingDocument::assistant(
            format!("user: question {index}\nassistant: "),
            format!("answer {index}"),
            (index / 2) as u64,
        )).collect::<Vec<_>>();
        let (train_a, valid_a) = split_documents(&docs, 20);
        let (train_b, valid_b) = split_documents(&docs, 20);
        assert_eq!(train_a.len(), train_b.len());
        assert_eq!(valid_a.len(), valid_b.len());
        assert!(!valid_a.is_empty());
        for validation in &valid_a {
            assert!(!train_a.iter().any(|training| training.fingerprint() == validation.fingerprint()));
            assert!(!train_a.iter().any(|training| training.group_id == validation.group_id));
        }
    }

    #[test]
    fn single_conversation_stays_in_training_when_validation_is_requested() {
        let docs = [TrainingDocument::assistant(
            "user: explain\\nassistant: ".to_owned(),
            "answer".to_owned(),
            7,
        )];
        let (training, validation) = split_documents(&docs, 10);
        assert_eq!(training.len(), 1);
        assert!(validation.is_empty());
    }

    #[test]
    fn every_assistant_turn_is_collected_as_a_training_target() {
        let directory = tempfile::tempdir().unwrap();
        let dataset = directory.path().join("multi_turn.jsonl");
        fs::write(&dataset, r#"{"messages":[{"role":"system","content":"Be exact."},{"role":"user","content":"Inspect."},{"role":"assistant","content":"{\"action\":\"read_files\"}"},{"role":"tool","content":"File opened."},{"role":"assistant","content":"The file is open."}]}"#).unwrap();
        let documents = read_documents(&[dataset]);
        assert_eq!(documents.unwrap().len(), 2);
    }

    #[test]
    fn all_checked_in_seed_corpora_load_without_manual_concatenation() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let paths = [
            root.join("assets/training/swart_coder_seed.jsonl"),
            root.join("assets/training/swart_interaction_seed.jsonl"),
            root.join("assets/training/swart_capabilities_seed.jsonl"),
        ];
        let documents = read_documents(&paths).unwrap();
        assert_eq!(documents.len(), 118);
        assert!(documents.iter().all(|document| document.assistant_only));
    }

    #[test]
    fn checked_in_capability_seed_has_all_86_unique_competencies() {
        let source = include_str!("../../assets/training/swart_capabilities_seed.jsonl");
        let mut ids = std::collections::BTreeSet::new();
        let mut count = 0usize;
        for line in source.lines().filter(|line| !line.trim().is_empty()) {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            let id = value["metadata"]["skill_id"].as_u64().unwrap();
            assert!(ids.insert(id), "duplicate skill id {id}");
            assert_eq!(value["messages"].as_array().unwrap().last().unwrap()["role"], "assistant");
            count += 1;
        }
        assert_eq!(count, 86);
        assert_eq!(ids.len(), 86);
        assert_eq!(*ids.first().unwrap(), 1);
        assert_eq!(*ids.last().unwrap(), 86);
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
            validation_percent: 10,
            seed: 42,
            resume_weights: false,
        };
        let summary = train_from_jsonl(&dataset, &output, config, Device::Cpu).unwrap();
        assert!(summary.parameter_count > 0);
        assert!(summary.initial_loss.is_finite());
        assert!(summary.final_loss.is_finite());
        assert!(output.join("model.safetensors").is_file());
        assert!(output.join("config.json").is_file());
        assert!(output.join("byte_tokenizer.json").is_file());
        assert!(output.join("training_manifest.json").is_file());
    }

    #[test]
    fn accepts_multiple_corpora_without_manual_concatenation() {
        let directory = tempfile::tempdir().unwrap();
        let first = directory.path().join("one.jsonl");
        let second = directory.path().join("two.jsonl");
        fs::write(&first, r#"{"messages":[{"role":"user","content":"one"},{"role":"assistant","content":"first"}]}"#).unwrap();
        fs::write(&second, r#"{"messages":[{"role":"user","content":"two"},{"role":"assistant","content":"second"}]}"#).unwrap();
        let output = directory.path().join("checkpoint");
        let mut config = NeuralTrainingConfig::default();
        config.model.hidden_size = 16;
        config.model.intermediate_size = 32;
        config.model.num_layers = 1;
        config.model.num_attention_heads = 2;
        config.model.max_position_embeddings = 32;
        config.steps = 2;
        let summary = train_from_jsonl_paths(&[first, second], &output, config, Device::Cpu).unwrap();
        assert_eq!(summary.training_documents + summary.validation_documents, 2);
    }
}
