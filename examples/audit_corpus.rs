//! Check raw-text corpora before training Numi-Swart.
//!
//! Usage:
//!   cargo run --release --example audit_corpus -- corpus/es.txt corpus/code.txt
//!
//! The audit requires valid UTF-8, reports likely mojibake, and rejects
//! replacement/control characters. It does not claim to measure language quality.

use std::{
    env,
    fs::File,
    io::{self, BufRead, BufReader},
    path::Path,
    process::ExitCode,
};

const MOJIBAKE_MARKERS: [&str; 5] = ["�", "Ã", "Â", "â€", "ðŸ"];

#[derive(Default)]
struct Stats {
    lines: usize,
    non_empty_documents: usize,
    characters: usize,
    replacement_characters: usize,
    control_characters: usize,
    suspicious_lines: usize,
}

fn audit_file(path: &Path) -> io::Result<bool> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut stats = Stats::default();

    for line in reader.lines() {
        // BufRead::lines rejects malformed UTF-8 instead of silently replacing it.
        let line = line?;
        stats.lines += 1;

        if line.trim().is_empty() {
            continue;
        }

        stats.non_empty_documents += 1;
        stats.characters += line.chars().count();
        stats.replacement_characters += line.chars()
            .filter(|character| *character == '\u{FFFD}')
            .count();
        stats.control_characters += line.chars()
            .filter(|character| character.is_control() && !matches!(*character, '\t' | '\r' | '\n'))
            .count();

        if MOJIBAKE_MARKERS.iter().any(|marker| line.contains(marker)) {
            stats.suspicious_lines += 1;
        }
    }

    let failed = stats.non_empty_documents == 0
        || stats.replacement_characters > 0
        || stats.control_characters > 0;

    let status = if failed {
        "FAIL"
    } else if stats.suspicious_lines > 0 {
        "WARN"
    } else {
        "PASS"
    };

    println!("file={}", path.display());
    println!("utf8=OK");
    println!("lines={}", stats.lines);
    println!("non_empty_documents={}", stats.non_empty_documents);
    println!("characters={}", stats.characters);
    println!("replacement_characters={}", stats.replacement_characters);
    println!("control_characters={}", stats.control_characters);
    println!("possible_mojibake_lines={}", stats.suspicious_lines);
    println!("result={status}");

    Ok(!failed)
}

fn main() -> ExitCode {
    let paths = env::args().skip(1).collect::<Vec<_>>();
    if paths.is_empty() {
        eprintln!("Usage: audit_corpus FILE [FILE ...]");
        return ExitCode::FAILURE;
    }

    let mut all_passed = true;
    for path in paths {
        match audit_file(Path::new(&path)) {
            Ok(passed) => all_passed &= passed,
            Err(error) => {
                eprintln!("file={path}");
                eprintln!("utf8_or_io_error={error}");
                all_passed = false;
            }
        }
    }

    if all_passed {
        println!("corpus_audit=PASS");
        ExitCode::SUCCESS
    } else {
        eprintln!("corpus_audit=FAIL");
        ExitCode::FAILURE
    }
}
