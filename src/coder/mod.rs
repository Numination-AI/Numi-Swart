//! Repository-aware programming tools for Numi-Swart.
//!
//! The model proposes structured actions. The runtime confines file operations
//! to the opened workspace, applies only anchored patches, and exposes fixed
//! validation profiles instead of an unrestricted shell.

mod diagnostics;
mod patch;
mod runtime;
mod workspace;

use thiserror::Error;

pub use diagnostics::{CodeDiagnostic, DiagnosticSeverity, parse_rust_diagnostics};
pub use patch::{PatchApplyReport, PatchPreview, PatchSet, TextPatch};
pub use runtime::{
    CargoValidationRunner, CoderAction, CoderBudget, CoderEnvironment, CoderEvent, CoderRequest,
    CoderRunReport, CoderRunStatus, CoderRuntime, CoderTurn, LocalCoderEnvironment,
    ValidationCommand, ValidationReport, ValidationRunner,
};
pub use workspace::{
    CargoDependency, IndexLimits, IndexedFile, ReferenceKind, SourceReference,
    WorkspaceIndex, validate_relative_path,
};

#[derive(Debug, Error)]
pub enum CoderError {
    #[error("workspace root is not a directory")]
    InvalidWorkspace,
    #[error("workspace index limits must be positive")]
    InvalidLimits,
    #[error("path is outside the opened workspace: {0}")]
    PathOutsideWorkspace(String),
    #[error("invalid patch: {0}")]
    InvalidPatch(String),
    #[error("patch for {path} is stale or ambiguous; expected text matched {matches} times")]
    StalePatch { path: String, matches: usize },
    #[error("workspace I/O error: {0}")]
    Io(#[from] std::io::Error),
}
