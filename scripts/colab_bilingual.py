#!/usr/bin/env python3
"""Prepare balanced English/Spanish text streams and run Numi-Swart on Colab."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset

ROOT = Path("/content/Numi-Swart")
CORPUS_DIR = Path(os.environ.get("NUMI_CORPUS_DIR", "/content/numi-swart-corpus"))
DRIVE_ROOT = Path("/content/drive/MyDrive/Numi-Swart")
CHECKPOINT_DIR = DRIVE_ROOT / "checkpoint"

TARGET_GB = float(os.environ.get("NUMI_CORPUS_GB", "5"))
TARGET_BYTES = int(TARGET_GB * 1024**3)
MAX_SCAN = int(os.environ.get("NUMI_MAX_SCAN", "15000000"))
MIN_CHARS = 300
MAX_CHARS = 50_000
MIN_QUALITY = 0.65
MIN_LANGUAGE_SCORE = 0.98
SHUFFLE_BUFFER = int(os.environ.get("NUMI_SHUFFLE_BUFFER", "128"))

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def memory_snapshot(label: str) -> None:
    try:
        import resource
        own_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        child_peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        # Linux reports KiB; macOS reports bytes.
        own_gib = own_peak / (1024 ** 2)
        child_gib = child_peak / (1024 ** 2)
        print(
            f"[memory] {label}: python_peak_rss={own_gib:.2f} GiB "
            f"max_child_peak_rss={child_gib:.2f} GiB",
            flush=True,
        )
    except Exception:
        pass


def run(command: list[str], **kwargs) -> None:
    print("\\n[stage] " + " ".join(command), flush=True)
    memory_snapshot("before subprocess")
    try:
        subprocess.run(command, check=True, **kwargs)
    except subprocess.CalledProcessError as exc:
        print(f"[failed] exit={exc.returncode}; negative values indicate a signal", flush=True)
        memory_snapshot("after failed subprocess")
        raise
    memory_snapshot("after subprocess")


def ensure_drive() -> None:
    from google.colab import drive

    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
    DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def extract_text(row: dict) -> str:
    text = row.get("text", "")
    return text if isinstance(text, str) else ""


def acceptable(text: str, row: dict, spanish: bool) -> bool:
    if not MIN_CHARS <= len(text) <= MAX_CHARS:
        return False
    if "\ufffd" in text or "\x00" in text:
        return False
    if EMAIL_RE.search(text) or IP_RE.search(text):
        return False

    chars = len(text)
    letters = sum(ch.isalpha() for ch in text)
    if not chars or letters / chars < 0.45:
        return False

    if spanish:
        try:
            if float(row.get("quality_score", 0.0)) < MIN_QUALITY:
                return False
            if float(row.get("language_score", 0.0)) < MIN_LANGUAGE_SCORE:
                return False
            if row.get("language") != "spa" or row.get("language_script") != "Latn":
                return False
        except (TypeError, ValueError):
            return False

    return True


def build_corpus(
    *,
    repo: str,
    config: str,
    output: Path,
    spanish: bool,
    seed: int,
) -> dict:
    if output.is_file() and output.stat().st_size > TARGET_BYTES:
        print(f"Corpus already complete: {output} ({output.stat().st_size:,} bytes)", flush=True)
        meta_path = output.with_suffix(".manifest.json")
        if meta_path.exists():
            return json.loads(meta_path.read_text(encoding="utf-8"))
        return {"file": str(output), "bytes_on_disk": output.stat().st_size, "reused": True}

    partial = output.with_suffix(output.suffix + ".partial")
    state_path = output.with_suffix(output.suffix + ".partial.state.json")
    print(f"\nStreaming {repo} / {config} -> {output}", flush=True)
    print(f"shuffle_buffer={SHUFFLE_BUFFER} documents (small RAM footprint)", flush=True)
    stream = load_dataset(repo, config, split="train", streaming=True)
    stream = stream.shuffle(seed=seed, buffer_size=SHUFFLE_BUFFER)

    documents = scanned = text_bytes = file_bytes = 0
    if partial.is_file() and state_path.is_file():
        try:
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            if (
                saved.get("repo") != repo
                or saved.get("config") != config
                or int(saved.get("seed", -1)) != seed
                or int(saved.get("shuffle_buffer", -1)) != SHUFFLE_BUFFER
            ):
                raise ValueError("partial corpus was created with a different source, seed or shuffle buffer")
            scanned = int(saved["scanned"])
            documents = int(saved["documents"])
            text_bytes = int(saved["text_bytes"])
            file_bytes = int(saved["file_bytes"])
            with partial.open("rb+") as handle:
                if handle.seek(0, os.SEEK_END) < file_bytes:
                    raise ValueError("partial corpus is shorter than saved state")
                handle.truncate(file_bytes)
            stream = stream.skip(scanned)
            print(f"Resuming {output.stem}: scanned={scanned:,}, docs={documents:,}", flush=True)
        except Exception as exc:
            print(f"Discarding invalid partial state: {exc}", flush=True)
            partial.unlink(missing_ok=True)
            state_path.unlink(missing_ok=True)
            documents = scanned = text_bytes = file_bytes = 0
    else:
        partial.unlink(missing_ok=True)
        state_path.unlink(missing_ok=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    mode = "ab" if file_bytes else "wb"
    with partial.open(mode) as handle:
        for row in stream:
            scanned += 1
            text = extract_text(row).strip()
            if acceptable(text, row, spanish):
                encoded_size = len(text.encode("utf-8"))
                if text_bytes + encoded_size <= TARGET_BYTES:
                    line = json.dumps({"text": text}, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
                    handle.write(line)
                    documents += 1
                    text_bytes += encoded_size

            if scanned % 10_000 == 0:
                handle.flush()
                os.fsync(handle.fileno())
                file_bytes = handle.tell()
                state = {
                    "repo": repo,
                    "config": config,
                    "seed": seed,
                    "shuffle_buffer": SHUFFLE_BUFFER,
                    "scanned": scanned,
                    "documents": documents,
                    "text_bytes": text_bytes,
                    "file_bytes": file_bytes,
                }
                temp_state = state_path.with_suffix(state_path.suffix + ".tmp")
                temp_state.write_text(json.dumps(state), encoding="utf-8")
                temp_state.replace(state_path)
                print(
                    f"{output.stem}: scanned={scanned:,} docs={documents:,} "
                    f"text={text_bytes / 1024**3:.2f}/{TARGET_GB:.2f} GiB",
                    flush=True,
                )

            if text_bytes >= TARGET_BYTES or scanned >= MAX_SCAN:
                break

        handle.flush()
        os.fsync(handle.fileno())
        file_bytes = handle.tell()

    if text_bytes < TARGET_BYTES:
        raise RuntimeError(
            f"{repo}/{config}: only collected {text_bytes / 1024**3:.2f} GiB "
            f"after scanning {scanned:,} documents; required {TARGET_GB:.2f} GiB. "
            "The partial corpus was preserved; increase NUMI_MAX_SCAN and rerun."
        )

    partial.replace(output)
    state_path.unlink(missing_ok=True)

    manifest = {
        "source": repo,
        "config": config,
        "split": "train",
        "file": str(output),
        "documents": documents,
        "scanned_documents": scanned,
        "text_bytes": text_bytes,
        "bytes_on_disk": output.stat().st_size,
        "target_text_bytes": TARGET_BYTES,
        "filters": {
            "min_chars": MIN_CHARS,
            "max_chars": MAX_CHARS,
            "letter_ratio_min": 0.45,
            "replacement_characters": "rejected",
            "emails_and_ipv4": "documents rejected",
            "spanish_quality_score_min": MIN_QUALITY if spanish else None,
            "spanish_language_score_min": MIN_LANGUAGE_SCORE if spanish else None,
        },
        "license_reference": "ODC-By 1.0; review source dataset card and Common Crawl terms",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Finished {output}: {documents:,} docs, {text_bytes:,} text bytes", flush=True)
    return manifest


def install_rust() -> None:
    cargo = Path.home() / ".cargo" / "bin" / "cargo"
    if not cargo.exists():
        run([
            "bash", "-lc",
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"
        ])
    os.environ["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:{os.environ.get('PATH', '')}"
    run(["rustc", "--version"])
    run(["cargo", "--version"])


def main() -> None:
    ensure_drive()
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    spanish_manifest = build_corpus(
        repo="epfml/FineWeb2-HQ-Plus",
        config="spa_Latn",
        output=CORPUS_DIR / "spanish.jsonl",
        spanish=True,
        seed=20261224,
    )
    english_manifest = build_corpus(
        repo="HuggingFaceFW/fineweb",
        config="sample-10BT",
        output=CORPUS_DIR / "english.jsonl",
        spanish=False,
        seed=20261225,
    )

    corpus_manifest = {
        "goal": "bilingual English-Spanish raw-text pretraining",
        "spanish": spanish_manifest,
        "english": english_manifest,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (DRIVE_ROOT / "corpus_manifest.json").write_text(
        json.dumps(corpus_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    install_rust()
    os.chdir(ROOT)

    env = os.environ.copy()
    env["NUMI_DEVICE"] = "cuda"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["CARGO_BUILD_JOBS"] = os.environ.get("CARGO_BUILD_JOBS", "1")
    print(f"cargo_build_jobs={env['CARGO_BUILD_JOBS']}", flush=True)
    print(f"shuffle_buffer={SHUFFLE_BUFFER}", flush=True)
    print(f"corpus_dir={CORPUS_DIR}", flush=True)
    print(f"checkpoint_dir={CHECKPOINT_DIR}", flush=True)

    run([
        "cargo", "build", "--release",
        "--example", "train_bilingual_streaming",
        "--no-default-features",
        "--features", "candle-engine cuda",
    ], env=env)

    steps = os.environ.get("NUMI_STEPS", "50000")
    checkpoint_every = os.environ.get("NUMI_CHECKPOINT_EVERY", "1000")
    context = os.environ.get("NUMI_CONTEXT", "512")

    run([
        str(ROOT / "target/release/examples/train_bilingual_streaming"),
        "--english", str(CORPUS_DIR / "english.jsonl"),
        "--spanish", str(CORPUS_DIR / "spanish.jsonl"),
        "--output", str(CHECKPOINT_DIR),
        "--steps", steps,
        "--checkpoint-every", checkpoint_every,
        "--context", context,
        "--tokenizer-sample-mb", os.environ.get("NUMI_TOKENIZER_SAMPLE_MB", "4"),
    ], env=env)

    required = [
        CHECKPOINT_DIR / "model.safetensors",
        CHECKPOINT_DIR / "config.json",
        CHECKPOINT_DIR / "tokenizer.json",
        CHECKPOINT_DIR / "training_state.json",
        CHECKPOINT_DIR / "training_manifest.json",
    ]
    missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise RuntimeError("Checkpoint validation failed: " + ", ".join(missing))

    print("\nCHECKPOINT VALIDATED")
    for path in required:
        print(f"{path} ({path.stat().st_size:,} bytes)")
    print(f"Drive folder: {CHECKPOINT_DIR}")
    print("Rerun this same cell to resume from the last saved model.safetensors.")


if __name__ == "__main__":
    main()
