//! Expected-content patches with path confinement and rollback on write failure.

use std::{
    collections::BTreeSet,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

use super::{
    CoderError,
    workspace::{validate_relative_path, WorkspaceIndex},
};

const MAX_PATCHES: usize = 64;
const MAX_PATCH_TEXT_BYTES: usize = 128 * 1024;
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct TextPatch {
    pub path: String,
    /// Exact old text. It must appear exactly once in the current file.
    pub expected: String,
    pub replacement: String,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct PatchSet {
    pub patches: Vec<TextPatch>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct PatchPreview {
    pub path: String,
    pub changed_lines: usize,
    pub diff: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct PatchApplyReport {
    pub previews: Vec<PatchPreview>,
}

impl PatchSet {
    pub fn validate(&self, index: &WorkspaceIndex) -> Result<(), CoderError> {
        if self.patches.is_empty() || self.patches.len() > MAX_PATCHES {
            return Err(CoderError::InvalidPatch("patch count is empty or exceeds the limit".into()));
        }
        let mut paths = BTreeSet::new();
        for patch in &self.patches {
            validate_relative_path(&patch.path)?;
            if !paths.insert(patch.path.as_str()) {
                return Err(CoderError::InvalidPatch(format!(
                    "multiple independent edits target {}; combine them into one patch",
                    patch.path
                )));
            }
            if index.file(&patch.path).is_none() {
                return Err(CoderError::InvalidPatch(format!(
                    "{} is not present in the current workspace index",
                    patch.path
                )));
            }
            if patch.expected.is_empty()
                || patch.expected.len() > MAX_PATCH_TEXT_BYTES
                || patch.replacement.len() > MAX_PATCH_TEXT_BYTES
            {
                return Err(CoderError::InvalidPatch("patch text is empty or too large".into()));
            }
        }
        Ok(())
    }

    pub fn preview(&self, root: impl AsRef<Path>, index: &WorkspaceIndex)
        -> Result<Vec<PatchPreview>, CoderError>
    {
        self.validate(index)?;
        let root = root.as_ref().canonicalize()?;
        let mut previews = Vec::new();
        for patch in &self.patches {
            let (target, original, updated) = prepare_patch(&root, patch)?;
            previews.push(build_preview(&patch.path, &original, &updated));
            drop(target);
        }
        Ok(previews)
    }

    pub fn apply(&self, root: impl AsRef<Path>, index: &WorkspaceIndex)
        -> Result<PatchApplyReport, CoderError>
    {
        self.validate(index)?;
        let root = root.as_ref().canonicalize()?;
        let mut prepared = Vec::new();

        // Validate every target and expected-content anchor before writing anything.
        for patch in &self.patches {
            let (target, original, updated) = prepare_patch(&root, patch)?;
            prepared.push((patch.path.clone(), target, original, updated));
        }

        let mut committed: Vec<(PathBuf, String)> = Vec::new();
        let mut previews = Vec::new();
        for (relative, target, original, updated) in prepared {
            let preview = build_preview(&relative, &original, &updated);
            if let Err(error) = atomic_replace(&target, updated.as_bytes()) {
                for (rollback_path, old_content) in committed.iter().rev() {
                    let _ = atomic_replace(rollback_path, old_content.as_bytes());
                }
                return Err(error);
            }
            committed.push((target, original));
            previews.push(preview);
        }

        Ok(PatchApplyReport { previews })
    }
}

fn prepare_patch(
    root: &Path,
    patch: &TextPatch,
) -> Result<(PathBuf, String, String), CoderError> {
    let relative = validate_relative_path(&patch.path)?;
    let target = root.join(relative);
    let metadata = fs::symlink_metadata(&target)?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(CoderError::PathOutsideWorkspace(patch.path.clone()));
    }
    let canonical = target.canonicalize()?;
    if !canonical.starts_with(root) {
        return Err(CoderError::PathOutsideWorkspace(patch.path.clone()));
    }
    let original = fs::read_to_string(&canonical)?;
    let matches = original.match_indices(&patch.expected).count();
    if matches != 1 {
        return Err(CoderError::StalePatch {
            path: patch.path.clone(),
            matches,
        });
    }
    let updated = original.replacen(&patch.expected, &patch.replacement, 1);
    Ok((canonical, original, updated))
}

fn build_preview(path: &str, original: &str, updated: &str) -> PatchPreview {
    let old_lines = original.lines().collect::<Vec<_>>();
    let new_lines = updated.lines().collect::<Vec<_>>();
    let prefix = old_lines.iter().zip(&new_lines)
        .take_while(|(left, right)| left == right).count();
    let suffix = old_lines.iter().rev().zip(new_lines.iter().rev())
        .take_while(|(left, right)| left == right).count();
    let old_end = old_lines.len().saturating_sub(suffix);
    let new_end = new_lines.len().saturating_sub(suffix);
    let mut diff = format!("--- a/{path}\n+++ b/{path}\n@@ -{} +{} @@\n", prefix + 1, prefix + 1);
    for line in old_lines.iter().take(prefix) {
        diff.push_str(&format!(" {line}\n"));
    }
    for line in &old_lines[prefix..old_end] {
        diff.push_str(&format!("-{line}\n"));
    }
    for line in &new_lines[prefix..new_end] {
        diff.push_str(&format!("+{line}\n"));
    }
    for line in old_lines.iter().skip(old_end) {
        diff.push_str(&format!(" {line}\n"));
    }
    PatchPreview {
        path: path.to_owned(),
        changed_lines: old_lines.len().abs_diff(new_lines.len())
            + old_lines[prefix..old_end].len()
            + new_lines[prefix..new_end].len(),
        diff,
    }
}

fn atomic_replace(target: &Path, contents: &[u8]) -> Result<(), CoderError> {
    let parent = target.parent().ok_or_else(|| {
        CoderError::InvalidPatch("target has no parent directory".into())
    })?;
    let name = target.file_name().and_then(|value| value.to_str()).unwrap_or("file");
    let temp = loop {
        let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)
            .unwrap_or_default().as_nanos();
        let candidate = parent.join(format!(".{name}.numi-{nonce}-{sequence}.tmp"));
        match OpenOptions::new().write(true).create_new(true).open(&candidate) {
            Ok(mut file) => {
                file.write_all(contents)?;
                file.sync_all()?;
                break candidate;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    };

    #[cfg(windows)]
    {
        let backup = temp.with_extension("backup");
        if let Err(error) = fs::rename(target, &backup) {
            let _ = fs::remove_file(&temp);
            return Err(error.into());
        }
        if let Err(error) = fs::rename(&temp, target) {
            let _ = fs::rename(&backup, target);
            let _ = fs::remove_file(&temp);
            return Err(error.into());
        }
        let _ = fs::remove_file(backup);
    }

    #[cfg(not(windows))]
    {
        if let Err(error) = fs::rename(&temp, target) {
            let _ = fs::remove_file(&temp);
            return Err(error.into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{PatchSet, TextPatch};
    use crate::coder::{workspace::{IndexLimits, WorkspaceIndex}, CoderError};

    #[test]
    fn applies_a_unique_expected_text_patch() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("src.rs"), "fn main() {\n    old();\n}\n").unwrap();
        let index = WorkspaceIndex::build(directory.path(), IndexLimits::default()).unwrap();
        let report = PatchSet { patches: vec![TextPatch {
            path: "src.rs".into(), expected: "old()".into(), replacement: "new()".into(),
        }]}.apply(directory.path(), &index).unwrap();
        assert_eq!(report.previews.len(), 1);
        assert!(std::fs::read_to_string(directory.path().join("src.rs")).unwrap().contains("new()"));
    }

    #[test]
    fn rejects_stale_patch_without_modifying_files() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("src.rs"), "actual").unwrap();
        let index = WorkspaceIndex::build(directory.path(), IndexLimits::default()).unwrap();
        let result = PatchSet { patches: vec![TextPatch {
            path: "src.rs".into(), expected: "old".into(), replacement: "new".into(),
        }]}.apply(directory.path(), &index);
        assert!(matches!(result, Err(CoderError::StalePatch { .. })));
        assert_eq!(std::fs::read_to_string(directory.path().join("src.rs")).unwrap(), "actual");
    }

    #[test]
    fn rejects_parent_traversal() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("src.rs"), "actual").unwrap();
        let index = WorkspaceIndex::build(directory.path(), IndexLimits::default()).unwrap();
        let result = PatchSet { patches: vec![TextPatch {
            path: "../outside.rs".into(), expected: "actual".into(), replacement: "modified".into(),
        }]}.apply(directory.path(), &index);
        assert!(matches!(result, Err(CoderError::PathOutsideWorkspace(_))));
    }
}
