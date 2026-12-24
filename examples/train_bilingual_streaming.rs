//! Memory-bounded bilingual raw-text pretraining for Numi-Swart.
//!
//! Reads one JSONL/text document at a time, alternates English and Spanish,
//! trains one next-token window per optimizer update, and saves resumable
//! weights at fixed intervals. AdamW moments are intentionally not persisted.

use std::{
    env,
    error::Error,
    fs::{self, File},
    io::{BufRead, BufReader, Error as IoError, ErrorKind},
    path::{Path, PathBuf},
};

use candle_core::{DType, Device, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use numi_swart::model::{
    device::select_device,
    scratch::{ScratchModelConfig, ScratchTransformer},
};
use numi_tokenizer::{UnigramTokenizer, trainer::UnigramTrainingConfig};
use serde_json::Value;

type AnyError = Box<dyn Error + Send + Sync>;

const MAX_DOCUMENT_BYTES: usize = 300_000;
const MIN_DOCUMENT_BYTES: usize = 120;

#[derive(Debug)]
struct Args {
    english: PathBuf,
    spanish: PathBuf,
    output: PathBuf,
    steps: usize,
    checkpoint_every: usize,
    context: usize,
    tokenizer_sample_mb: usize,
}

impl Args {
    fn parse() -> Result<Self, AnyError> {
        let mut result = Self {
            english: PathBuf::from("/content/numi-swart-corpus/english.jsonl"),
            spanish: PathBuf::from("/content/numi-swart-corpus/spanish.jsonl"),
            output: PathBuf::from("/content/drive/MyDrive/Numi-Swart/checkpoint"),
            steps: 50_000,
            checkpoint_every: 1_000,
            context: 512,
            tokenizer_sample_mb: 16,
        };
        let values = env::args().skip(1).collect::<Vec<_>>();
        let mut i = 0;
        while i < values.len() {
            let key = values[i].as_str();
            if key == "--help" || key == "-h" {
                println!("train_bilingual_streaming --english FILE --spanish FILE --output DIR [--steps N] [--checkpoint-every N] [--context N] [--tokenizer-sample-mb N]");
                return Ok(result);
            }
            let value = values.get(i + 1).ok_or_else(|| {
                IoError::new(ErrorKind::InvalidInput, format!("{key} requires a value"))
            })?;
            match key {
                "--english" => result.english = PathBuf::from(value),
                "--spanish" => result.spanish = PathBuf::from(value),
                "--output" => result.output = PathBuf::from(value),
                "--steps" => result.steps = value.parse()?,
                "--checkpoint-every" => result.checkpoint_every = value.parse()?,
                "--context" => result.context = value.parse()?,
                "--tokenizer-sample-mb" => result.tokenizer_sample_mb = value.parse()?,
                other => {
                    return Err(IoError::new(
                        ErrorKind::InvalidInput,
                        format!("unknown argument: {other}"),
                    ).into());
                }
            }
            i += 2;
        }
        if result.steps == 0 || result.checkpoint_every == 0 {
            return Err(IoError::new(ErrorKind::InvalidInput, "steps and checkpoint-every must be greater than zero").into());
        }
        if !(2..=8192).contains(&result.context) {
            return Err(IoError::new(ErrorKind::InvalidInput, "context must be between 2 and 8192").into());
        }
        if result.tokenizer_sample_mb == 0 {
            return Err(IoError::new(ErrorKind::InvalidInput, "tokenizer-sample-mb must be greater than zero").into());
        }
        for path in [&result.english, &result.spanish] {
            if !path.is_file() || fs::metadata(path)?.len() == 0 {
                return Err(IoError::new(
                    ErrorKind::NotFound,
                    format!("corpus file is missing or empty: {}", path.display()),
                ).into());
            }
        }
        Ok(result)
    }
}

/// Accept a JSONL {"text": "..."} record or a plain UTF-8 line.
fn extract_text(line: &str) -> Option<String> {
    if let Ok(value) = serde_json::from_str::<Value>(line) {
        if let Some(text) = value.get("text").and_then(Value::as_str) {
            return Some(text.to_owned());
        }
    }
    let text = line.trim();
    (!text.is_empty()).then(|| text.to_owned())
}

fn usable_document(text: &str) -> bool {
    let byte_len = text.len();
    if !(MIN_DOCUMENT_BYTES..=MAX_DOCUMENT_BYTES).contains(&byte_len)
        || text.contains('\u{FFFD}')
    {
        return false;
    }
    let chars = text.chars().count();
    if chars == 0 {
        return false;
    }
    let letters = text.chars().filter(|c| c.is_alphabetic()).count();
    letters as f64 / chars as f64 >= 0.45
}

fn tokenizer_sample(paths: [&Path; 2], bytes_per_language: usize) -> Result<Vec<String>, AnyError> {
    let mut sample = Vec::new();
    for path in paths {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        let mut used = 0usize;
        let mut line = String::new();
        while used < bytes_per_language {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                break;
            }
            if line.len() > MAX_DOCUMENT_BYTES * 2 {
                continue;
            }
            if let Some(text) = extract_text(&line) {
                if usable_document(&text) {
                    used = used.saturating_add(text.len());
                    sample.push(text);
                }
            }
        }
    }
    if sample.len() < 100 {
        return Err(IoError::new(
            ErrorKind::InvalidData,
            "tokenizer sample is too small; verify both filtered corpora",
        ).into());
    }
    Ok(sample)
}

struct CorpusReader {
    path: PathBuf,
    reader: BufReader<File>,
}

impl CorpusReader {
    fn new(path: PathBuf) -> Result<Self, AnyError> {
        let reader = BufReader::new(File::open(&path)?);
        Ok(Self { path, reader })
    }

    fn next_ids(&mut self, tokenizer: &UnigramTokenizer) -> Result<Vec<u32>, AnyError> {
        let mut line = String::new();
        for _ in 0..100_000 {
            line.clear();
            if self.reader.read_line(&mut line)? == 0 {
                self.reader = BufReader::new(File::open(&self.path)?);
                line.clear();
                if self.reader.read_line(&mut line)? == 0 {
                    return Err(IoError::new(
                        ErrorKind::UnexpectedEof,
                        format!("corpus contains no readable lines: {}", self.path.display()),
                    ).into());
                }
            }
            if line.len() > MAX_DOCUMENT_BYTES * 2 {
                continue;
            }
            let Some(text) = extract_text(&line) else { continue; };
            if !usable_document(&text) {
                continue;
            }
            let encoded = tokenizer.encode(&text)?;
            if encoded.is_empty() {
                continue;
            }
            let mut ids = Vec::with_capacity(encoded.len() + 2);
            ids.push(tokenizer.bos_id());
            ids.extend(encoded);
            ids.push(tokenizer.eos_id());
            return Ok(ids);
        }
        Err(IoError::new(
            ErrorKind::InvalidData,
            format!("no usable documents found in {}", self.path.display()),
        ).into())
    }
}

struct Window {
    input: Vec<u32>,
    target: Vec<u32>,
    language: usize,
}

struct BilingualStream {
    readers: [CorpusReader; 2],
    next_language: usize,
    active_ids: Vec<u32>,
    offset: usize,
    active_language: usize,
}

impl BilingualStream {
    fn new(english: PathBuf, spanish: PathBuf) -> Result<Self, AnyError> {
        Ok(Self {
            readers: [CorpusReader::new(english)?, CorpusReader::new(spanish)?],
            next_language: 0,
            active_ids: Vec::new(),
            offset: 0,
            active_language: 0,
        })
    }

    fn next_window(&mut self, tokenizer: &UnigramTokenizer, context: usize) -> Result<Window, AnyError> {
        loop {
            if self.offset + 1 < self.active_ids.len() {
                let end = (self.offset + context + 1).min(self.active_ids.len());
                let input = self.active_ids[self.offset..end - 1].to_vec();
                let target = self.active_ids[self.offset + 1..end].to_vec();
                self.offset += context;
                return Ok(Window {
                    input,
                    target,
                    language: self.active_language,
                });
            }

            let language = self.next_language;
            self.next_language ^= 1;
            self.active_ids = self.readers[language].next_ids(tokenizer)?;
            self.active_language = language;
            self.offset = 0;
        }
    }
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), AnyError> {
    let temporary = path.with_extension("tmp");
    fs::write(&temporary, bytes)?;
    fs::rename(temporary, path)?;
    Ok(())
}

fn save_checkpoint(
    output: &Path,
    varmap: &VarMap,
    model_config: &ScratchModelConfig,
    tokenizer: &UnigramTokenizer,
    updates: u64,
    tokens: u64,
    english_tokens: u64,
    spanish_tokens: u64,
    sft_tokens: u64,
    parameters: usize,
) -> Result<(), AnyError> {
    let weights = output.join("model.safetensors");
    let temporary_weights = output.join("model.safetensors.tmp");
    varmap.save(&temporary_weights)?;
    fs::rename(temporary_weights, weights)?;

    atomic_write(
        &output.join("config.json"),
        &serde_json::to_vec_pretty(model_config)?,
    )?;
    let tokenizer_path = output.join("tokenizer.json");
    let tokenizer_tmp = output.join("tokenizer.json.tmp");
    tokenizer.save(&tokenizer_tmp)?;
    fs::rename(tokenizer_tmp, tokenizer_path)?;

    let state = serde_json::json!({
        "format_version": 4,
        "training_stage": "pretrain",
        "optimizer": "AdamW",
        "optimizer_state_saved": false,
        "optimizer_restart_on_resume": true,
        "stream_resume": "replays prior windows to restore data cursor",
        "optimizer_updates": updates,
        "parameter_count": parameters,
        "pretraining_tokens": tokens,
        "english_pretraining_tokens": english_tokens,
        "spanish_pretraining_tokens": spanish_tokens,
        "supervised_finetuning_tokens": sft_tokens,
        "tokenizer": "Unigram",
        "vocab_size": tokenizer.vocab_size(),
        "language_mix": "alternating English and Spanish documents"
    });
    atomic_write(
        &output.join("training_state.json"),
        &serde_json::to_vec_pretty(&state)?,
    )?;
    Ok(())
}

fn main() -> Result<(), AnyError> {
    let args = Args::parse()?;
    fs::create_dir_all(&args.output)?;

    let weights_path = args.output.join("model.safetensors");
    let config_path = args.output.join("config.json");
    let tokenizer_path = args.output.join("tokenizer.json");
    let state_path = args.output.join("training_state.json");
    let checkpoint_paths = [
        weights_path.as_path(),
        config_path.as_path(),
        tokenizer_path.as_path(),
        state_path.as_path(),
    ];
    let checkpoint_complete = checkpoint_paths.iter().all(|path| path.is_file());
    let checkpoint_started = checkpoint_paths.iter().any(|path| path.exists());

    // A first run can be interrupted after writing tokenizer/config but before
    // the first complete weights checkpoint. Discard that incomplete bootstrap
    // instead of treating it as a resumable model.
    if checkpoint_started && !checkpoint_complete {
        println!("incomplete initial checkpoint detected; restarting model initialization");
        for path in checkpoint_paths {
            if path.exists() {
                fs::remove_file(path)?;
            }
        }
    }
    let resume = checkpoint_complete;

    let tokenizer = if resume {
        UnigramTokenizer::from_file(&tokenizer_path)?
    } else {
        println!("Training one shared Unigram tokenizer from balanced English/Spanish samples...");
        let sample_bytes = args.tokenizer_sample_mb * 1024 * 1024;
        let sample = tokenizer_sample([&args.english, &args.spanish], sample_bytes)?;
        let tokenizer = UnigramTokenizer::train_from_texts(
            sample,
            &UnigramTrainingConfig::default(),
        )?;
        tokenizer.save(&tokenizer_path)?;
        tokenizer
    };

    let model_config = if resume {
        serde_json::from_slice::<ScratchModelConfig>(&fs::read(&config_path)?)?
    } else {
        let mut config = ScratchModelConfig::default();
        config.max_position_embeddings = args.context;
        config.vocab_size = tokenizer.vocab_size();
        config.unk_token_id = tokenizer.unk_id();
        config.bos_token_id = tokenizer.bos_id();
        config.eos_token_id = tokenizer.eos_id();
        config.pad_token_id = tokenizer.pad_id();
        config
    };

    if model_config.vocab_size != tokenizer.vocab_size()
        || model_config.unk_token_id != tokenizer.unk_id()
        || model_config.bos_token_id != tokenizer.bos_id()
        || model_config.eos_token_id != tokenizer.eos_id()
        || model_config.pad_token_id != tokenizer.pad_id()
    {
        return Err(IoError::new(ErrorKind::InvalidData, "model config and tokenizer IDs do not match").into());
    }
    if !resume {
        model_config.validate().map_err(|message| IoError::new(ErrorKind::InvalidInput, message))?;
        atomic_write(&config_path, &serde_json::to_vec_pretty(&model_config)?)?;
    }

    let previous_state = if state_path.is_file() {
        serde_json::from_slice::<Value>(&fs::read(&state_path)?)?
    } else {
        Value::Null
    };
    let mut updates = previous_state["optimizer_updates"].as_u64().unwrap_or(0);
    let mut tokens = previous_state["pretraining_tokens"].as_u64().unwrap_or(0);
    let mut english_tokens = previous_state["english_pretraining_tokens"].as_u64().unwrap_or(0);
    let mut spanish_tokens = previous_state["spanish_pretraining_tokens"].as_u64().unwrap_or(0);
    let sft_tokens = previous_state["supervised_finetuning_tokens"].as_u64().unwrap_or(0);

    let device: Device = select_device().map_err(IoError::other)?;
    println!("device={device:?}");
    println!("resuming={resume}");
    println!("vocab_size={}", tokenizer.vocab_size());
    println!("context={}", model_config.max_position_embeddings);

    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = ScratchTransformer::new(vb, model_config.clone())?;
    if resume {
        varmap.load(&weights_path)?;
    }

    let parameters = varmap.all_vars()
        .iter()
        .map(|variable| variable.as_tensor().elem_count())
        .sum::<usize>();

    let optimizer_config = ParamsAdamW { lr: 3.0e-4, ..Default::default() };
    let mut optimizer = AdamW::new(varmap.all_vars(), optimizer_config)?;
    let mut stream = BilingualStream::new(args.english.clone(), args.spanish.clone())?;
    if updates > 0 {
        println!("Restoring corpus cursor by replaying {updates} previously consumed windows...");
        for skipped in 0..updates {
            let _ = stream.next_window(&tokenizer, model_config.max_position_embeddings)?;
            if (skipped + 1) % 10_000 == 0 {
                println!("resume_cursor={}/{}", skipped + 1, updates);
            }
        }
    }

    for local_step in 1..=args.steps {
        let window = stream.next_window(&tokenizer, model_config.max_position_embeddings)?;
        let input = Tensor::from_vec(
            window.input.clone(),
            (1, window.input.len()),
            &device,
        )?;
        let targets = Tensor::from_vec(
            window.target.clone(),
            (window.target.len(),),
            &device,
        )?;
        let logits = model.forward(&input)?
            .reshape((window.target.len(), model_config.vocab_size))?;
        let loss = candle_nn::loss::cross_entropy(&logits, &targets)?;
        let loss_value = loss.to_vec0::<f32>()?;
        optimizer.backward_step(&loss)?;

        let seen = window.target.len() as u64;
        tokens = tokens.saturating_add(seen);
        if window.language == 0 {
            english_tokens = english_tokens.saturating_add(seen);
        } else {
            spanish_tokens = spanish_tokens.saturating_add(seen);
        }
        updates = updates.saturating_add(1);

        if local_step % 50 == 0 || local_step == 1 {
            println!(
                "step={}/{} total_updates={} tokens={} en_tokens={} es_tokens={} loss={:.4}",
                local_step, args.steps, updates, tokens, english_tokens, spanish_tokens, loss_value
            );
        }
        if local_step % args.checkpoint_every == 0 || local_step == args.steps {
            save_checkpoint(
                &args.output,
                &varmap,
                &model_config,
                &tokenizer,
                updates,
                tokens,
                english_tokens,
                spanish_tokens,
                sft_tokens,
                parameters,
            )?;
            let manifest = serde_json::json!({
                "format_version": 1,
                "training_stage": "pretrain",
                "english_corpus": args.english,
                "spanish_corpus": args.spanish,
                "language_mix": "alternating English and Spanish documents",
                "local_steps_this_run": local_step,
                "total_optimizer_updates": updates,
                "pretraining_tokens": tokens,
                "parameter_count": parameters,
                "checkpoint_interval": args.checkpoint_every,
                "optimizer_state_saved": false
            });
            atomic_write(
                &args.output.join("training_manifest.json"),
                &serde_json::to_vec_pretty(&manifest)?,
            )?;
            println!("checkpoint_saved={}", args.output.display());
        }
    }

    println!("training_complete=true");
    println!("weights={}", args.output.join("model.safetensors").display());
    println!("pretraining_tokens={tokens}");
    println!("optimizer_updates={updates}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{extract_text, usable_document};

    #[test]
    fn extracts_jsonl_text_without_losing_unicode() {
        let text = extract_text(r#"{"text":"La programación funciona: ñandú."}"#).unwrap();
        assert!(text.contains("ñandú"));
    }

    #[test]
    fn rejects_replacement_characters_and_non_text() {
        assert!(!usable_document(&"�".repeat(200)));
        assert!(!usable_document(&"1234567890 ".repeat(30)));
        assert!(usable_document(&"El español y English comparten palabras.".repeat(5)));
    }
}
