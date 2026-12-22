//! Parsers for common Rust/Cargo diagnostics. Text parsing is heuristic;
//! the original command output is retained for authoritative details.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticSeverity {
    Error,
    Warning,
    Note,
    Unknown,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct CodeDiagnostic {
    pub tool: String,
    pub severity: DiagnosticSeverity,
    pub message: String,
    pub path: Option<String>,
    pub line: Option<usize>,
    pub column: Option<usize>,
    pub code: Option<String>,
}

pub fn parse_rust_diagnostics(tool: &str, output: &str) -> Vec<CodeDiagnostic> {
    let mut diagnostics = Vec::new();
    let mut current: Option<CodeDiagnostic> = None;

    for line in output.lines() {
        let trimmed = line.trim();
        let severity = if trimmed.starts_with("error") {
            Some(DiagnosticSeverity::Error)
        } else if trimmed.starts_with("warning") {
            Some(DiagnosticSeverity::Warning)
        } else if trimmed.starts_with("note:") {
            Some(DiagnosticSeverity::Note)
        } else {
            None
        };

        if let Some(severity) = severity {
            if let Some(item) = current.take() {
                diagnostics.push(item);
            }
            let code = trimmed.split_once('[')
                .and_then(|(_, rest)| rest.split_once(']'))
                .map(|(value, _)| value.to_owned());
            let message = trimmed.split_once(": ")
                .map(|(_, value)| value.to_owned())
                .unwrap_or_else(|| trimmed.to_owned());
            current = Some(CodeDiagnostic {
                tool: tool.to_owned(),
                severity,
                message,
                path: None,
                line: None,
                column: None,
                code,
            });
            continue;
        }

        if let Some(location) = trimmed.strip_prefix("--> ") {
            if let (Some(item), Some((path, line, column))) =
                (current.as_mut(), parse_location(location))
            {
                item.path = Some(path);
                item.line = Some(line);
                item.column = Some(column);
            }
        }
    }
    if let Some(item) = current {
        diagnostics.push(item);
    }
    diagnostics
}

fn parse_location(value: &str) -> Option<(String, usize, usize)> {
    let mut parts = value.rsplitn(3, ':');
    let column = parts.next()?.parse().ok()?;
    let line = parts.next()?.parse().ok()?;
    let path = parts.next()?.to_owned();
    if path.is_empty() { return None; }
    Some((path, line, column))
}

#[cfg(test)]
mod tests {
    use super::{DiagnosticSeverity, parse_rust_diagnostics};

    #[test]
    fn parses_rustc_errors_and_source_locations() {
        let output = r#"error[E0425]: cannot find value `unknown` in this scope
 --> src/main.rs:12:9
  |
12 |     unknown();
  |     ^^^^^^^ not found in this scope

warning: unused variable: `value`
 --> src/lib.rs:4:9
  |
4 |     let value = 1;
  |         ^^^^^
"#;
        let diagnostics = parse_rust_diagnostics("cargo check", output);
        assert_eq!(diagnostics.len(), 2);
        assert_eq!(diagnostics[0].severity, DiagnosticSeverity::Error);
        assert_eq!(diagnostics[0].code.as_deref(), Some("E0425"));
        assert_eq!(diagnostics[0].path.as_deref(), Some("src/main.rs"));
        assert_eq!(diagnostics[0].line, Some(12));
        assert_eq!(diagnostics[1].severity, DiagnosticSeverity::Warning);
    }
}
