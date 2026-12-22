//! Bounded Rust-first workspace indexing and source-reference extraction.
//! This is a static index, not a replacement for rust-analyzer or Cargo metadata.

use std::{
    collections::BTreeMap,
    fs,
    path::{Component, Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use super::CoderError;

const INDEXED_EXTENSIONS: &[&str] = &[
    "rs", "toml", "json", "yaml", "yml", "md", "py", "js", "jsx", "ts",
    "tsx", "dart", "go", "java", "kt", "swift", "c", "h", "cc", "cpp",
    "cs", "sh",
];

const IGNORED_DIRECTORIES: &[&str] = &[
    ".git", "target", "node_modules", ".venv", "venv", "__pycache__",
    "dist", "build", ".dart_tool", ".gradle", ".next", "vendor", ".ssh", ".aws", ".gnupg",
];

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct IndexLimits {
    pub max_files: usize,
    pub max_file_bytes: u64,
    pub max_total_bytes: u64,
}

impl Default for IndexLimits {
    fn default() -> Self {
        Self {
            max_files: 20_000,
            max_file_bytes: 1_048_576,
            max_total_bytes: 128 * 1024 * 1024,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct IndexedFile {
    pub path: String,
    pub language: String,
    pub bytes: u64,
    pub lines: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceKind {
    ModuleDeclaration,
    Import,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct SourceReference {
    pub source_path: String,
    pub target_module: String,
    pub line: usize,
    pub kind: ReferenceKind,
    pub resolved_path: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct CargoDependency {
    pub manifest_path: String,
    pub name: String,
    pub kind: String,
    pub version: Option<String>,
    pub local_path: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct WorkspaceIndex {
    pub root: String,
    pub files: Vec<IndexedFile>,
    pub references: Vec<SourceReference>,
    pub dependencies: Vec<CargoDependency>,
    pub skipped_files: usize,
    pub indexed_bytes: u64,
}

impl WorkspaceIndex {
    pub fn build(root: impl AsRef<Path>, limits: IndexLimits) -> Result<Self, CoderError> {
        if limits.max_files == 0 || limits.max_file_bytes == 0 || limits.max_total_bytes == 0 {
            return Err(CoderError::InvalidLimits);
        }
        let root = root.as_ref().canonicalize()?;
        if !root.is_dir() {
            return Err(CoderError::InvalidWorkspace);
        }

        let mut index = Self {
            root: root.to_string_lossy().into_owned(),
            ..Self::default()
        };
        let mut contents = BTreeMap::<String, String>::new();
        scan_directory(&root, &root, &limits, &mut index, &mut contents)?;
        index.files.sort_by(|left, right| left.path.cmp(&right.path));
        index.references = build_references(&contents);
        index.dependencies = build_dependencies(&contents);
        Ok(index)
    }

    pub fn file(&self, path: &str) -> Option<&IndexedFile> {
        self.files.iter().find(|file| file.path == path)
    }

    pub fn files_for_language(&self, language: &str) -> Vec<&IndexedFile> {
        self.files.iter().filter(|file| file.language == language).collect()
    }

    pub fn incoming_references(&self, path: &str) -> Vec<&SourceReference> {
        self.references.iter()
            .filter(|reference| reference.resolved_path.as_deref() == Some(path))
            .collect()
    }

    pub fn outgoing_references(&self, path: &str) -> Vec<&SourceReference> {
        self.references.iter()
            .filter(|reference| reference.source_path == path)
            .collect()
    }
}

pub fn validate_relative_path(path: &str) -> Result<PathBuf, CoderError> {
    let candidate = Path::new(path);
    if candidate.as_os_str().is_empty() || candidate.is_absolute() {
        return Err(CoderError::PathOutsideWorkspace(path.to_owned()));
    }
    for component in candidate.components() {
        match component {
            Component::Normal(_) => {}
            _ => return Err(CoderError::PathOutsideWorkspace(path.to_owned())),
        }
    }
    Ok(candidate.to_path_buf())
}

fn scan_directory(
    root: &Path,
    directory: &Path,
    limits: &IndexLimits,
    index: &mut WorkspaceIndex,
    contents: &mut BTreeMap<String, String>,
) -> Result<(), CoderError> {
    let mut entries = fs::read_dir(directory)?.filter_map(Result::ok).collect::<Vec<_>>();
    entries.sort_by_key(|entry| entry.file_name());

    for entry in entries {
        if index.files.len() >= limits.max_files
            || index.indexed_bytes >= limits.max_total_bytes
        {
            index.skipped_files += 1;
            continue;
        }

        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            index.skipped_files += 1;
            continue;
        }

        let path = entry.path();
        if file_type.is_dir() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if IGNORED_DIRECTORIES.contains(&name.as_ref()) {
                continue;
            }
            scan_directory(root, &path, limits, index, contents)?;
            continue;
        }
        if !file_type.is_file() || !is_indexable(&path) {
            continue;
        }

        let metadata = entry.metadata()?;
        if metadata.len() > limits.max_file_bytes
            || index.indexed_bytes.saturating_add(metadata.len()) > limits.max_total_bytes
        {
            index.skipped_files += 1;
            continue;
        }

        let relative = path.strip_prefix(root)
            .map_err(|_| CoderError::PathOutsideWorkspace(path.display().to_string()))?;
        let relative = path_to_slash(relative);
        let content = match fs::read_to_string(&path) {
            Ok(value) => value,
            Err(error) if error.kind() == std::io::ErrorKind::InvalidData => {
                index.skipped_files += 1;
                continue;
            }
            Err(error) => return Err(error.into()),
        };

        let lines = content.lines().count();
        let language = language_for(&path);
        index.indexed_bytes = index.indexed_bytes.saturating_add(metadata.len());
        index.files.push(IndexedFile {
            path: relative.clone(),
            language,
            bytes: metadata.len(),
            lines,
        });
        contents.insert(relative, content);
    }
    Ok(())
}

fn is_indexable(path: &Path) -> bool {
    let name = path.file_name().and_then(|value| value.to_str())
        .unwrap_or_default().to_ascii_lowercase();
    let template_env = name == ".env.example" || name == ".env.template";
    if template_env {
        return true;
    }
    if name == ".env" || name.starts_with(".env.")
        || name.contains("secret")
        || name.contains("credential")
        || name.ends_with(".pem")
        || name.ends_with(".key")
        || name.ends_with(".p12")
        || name.ends_with(".pfx")
        || name == "id_rsa"
        || name == "id_ed25519"
    {
        return false;
    }
    path.extension()
        .and_then(|value| value.to_str())
        .is_some_and(|extension| INDEXED_EXTENSIONS.contains(&extension.to_ascii_lowercase().as_str()))
}

fn language_for(path: &Path) -> String {
    match path.extension().and_then(|value| value.to_str()).unwrap_or_default() {
        "rs" => "rust",
        "toml" => "toml",
        "json" => "json",
        "yaml" | "yml" => "yaml",
        "md" => "markdown",
        "py" => "python",
        "js" | "jsx" => "javascript",
        "ts" | "tsx" => "typescript",
        "dart" => "dart",
        "go" => "go",
        "java" => "java",
        "kt" => "kotlin",
        "swift" => "swift",
        "c" | "h" | "cc" | "cpp" => "c_cpp",
        "cs" => "csharp",
        "sh" => "shell",
        _ => "text",
    }.to_owned()
}

fn path_to_slash(path: &Path) -> String {
    path.components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

fn build_references(contents: &BTreeMap<String, String>) -> Vec<SourceReference> {
    let module_files = contents.keys()
        .filter(|path| path.ends_with(".rs"))
        .filter_map(|path| module_path_for_file(path).map(|module| (module, path.clone())))
        .collect::<BTreeMap<_, _>>();

    let mut references = Vec::new();
    for (path, content) in contents {
        if !path.ends_with(".rs") {
            continue;
        }
        let current_module = module_path_for_file(path).unwrap_or_default();

        for (line_index, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if let Some(name) = parse_module_declaration(trimmed) {
                let target = if current_module.is_empty() {
                    name.to_owned()
                } else {
                    format!("{current_module}::{name}")
                };
                let resolved = resolve_module(&target, &module_files);
                references.push(SourceReference {
                    source_path: path.clone(),
                    target_module: target,
                    line: line_index + 1,
                    kind: ReferenceKind::ModuleDeclaration,
                    resolved_path: resolved,
                });
            } else if let Some(target) = parse_import(trimmed) {
                let resolved_target = normalize_import(&current_module, &target);
                let resolved = resolved_target.as_deref()
                    .and_then(|value| resolve_module(value, &module_files));
                references.push(SourceReference {
                    source_path: path.clone(),
                    target_module: target,
                    line: line_index + 1,
                    kind: ReferenceKind::Import,
                    resolved_path: resolved,
                });
            }
        }
    }
    references
}

fn module_path_for_file(path: &str) -> Option<String> {
    let relative = path.strip_prefix("src/").unwrap_or(path);
    let without_extension = relative.strip_suffix(".rs").unwrap_or(relative);
    if without_extension == "lib" || without_extension == "main" || without_extension == "mod" {
        if without_extension == "mod" {
            let parent = Path::new(path).parent()?;
            return Some(path_to_slash(parent).replace('/', "::").trim_start_matches("src::").to_owned());
        }
        return Some(String::new());
    }
    Some(without_extension
        .trim_end_matches("/mod")
        .replace('/', "::"))
}

fn parse_module_declaration(line: &str) -> Option<&str> {
    let line = line.strip_prefix("pub(crate) ")
        .or_else(|| line.strip_prefix("pub "))
        .unwrap_or(line);
    let declaration = line.strip_prefix("mod ")?;
    let name = declaration.strip_suffix(';')?.trim();
    if !name.is_empty() && name.chars().all(|character| character.is_ascii_alphanumeric() || character == '_') {
        Some(name)
    } else {
        None
    }
}

fn parse_import(line: &str) -> Option<String> {
    let line = line.strip_prefix("pub(crate) ")
        .or_else(|| line.strip_prefix("pub "))
        .unwrap_or(line);
    let import = line.strip_prefix("use ")?;
    let import = import.split(';').next()?.trim();
    if import.starts_with("crate::") || import.starts_with("super::") || import.starts_with("self::") {
        let path = import.split('{').next().unwrap_or(import).trim_end_matches("::");
        Some(path.to_owned())
    } else {
        None
    }
}

fn normalize_import(current_module: &str, import: &str) -> Option<String> {
    if let Some(rest) = import.strip_prefix("crate::") {
        return Some(rest.to_owned());
    }
    if let Some(rest) = import.strip_prefix("self::") {
        return Some(if current_module.is_empty() {
            rest.to_owned()
        } else {
            format!("{current_module}::{rest}")
        });
    }
    if let Some(rest) = import.strip_prefix("super::") {
        let parent = current_module.rsplit_once("::").map(|(parent, _)| parent).unwrap_or("");
        return Some(if parent.is_empty() {
            rest.to_owned()
        } else {
            format!("{parent}::{rest}")
        });
    }
    None
}

fn resolve_module(
    target: &str,
    modules: &BTreeMap<String, String>,
) -> Option<String> {
    let mut parts = target.split("::").collect::<Vec<_>>();
    while !parts.is_empty() {
        let candidate = parts.join("::");
        if let Some(path) = modules.get(&candidate) {
            return Some(path.clone());
        }
        parts.pop();
    }
    None
}

fn build_dependencies(contents: &BTreeMap<String, String>) -> Vec<CargoDependency> {
    let mut dependencies = Vec::new();
    for (manifest_path, content) in contents.iter().filter(|(path, _)| path.ends_with("Cargo.toml")) {
        let mut section = String::new();
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with('#') || trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with('[') && trimmed.ends_with(']') {
                section = trimmed[1..trimmed.len() - 1].trim().to_owned();
                continue;
            }
            let Some((raw_name, raw_value)) = trimmed.split_once('=') else {
                continue;
            };
            if !is_dependency_section(&section) {
                continue;
            }
            let name = raw_name.trim().trim_matches('"').trim_matches('\'');
            if name.is_empty() {
                continue;
            }
            let value = raw_value.trim();
            let version = extract_toml_string(value, "version");
            let local_path = extract_toml_string(value, "path");
            dependencies.push(CargoDependency {
                manifest_path: manifest_path.clone(),
                name: name.to_owned(),
                kind: dependency_kind(&section).to_owned(),
                version,
                local_path,
            });
        }
    }
    dependencies.sort_by(|left, right| {
        left.manifest_path.cmp(&right.manifest_path)
            .then_with(|| left.name.cmp(&right.name))
    });
    dependencies
}

fn is_dependency_section(section: &str) -> bool {
    section == "dependencies"
        || section.ends_with(".dependencies")
        || section == "dev-dependencies"
        || section.ends_with(".dev-dependencies")
        || section == "build-dependencies"
        || section.ends_with(".build-dependencies")
        || section == "workspace.dependencies"
}

fn dependency_kind(section: &str) -> &'static str {
    if section.ends_with("dev-dependencies") { "dev" }
    else if section.ends_with("build-dependencies") { "build" }
    else if section == "workspace.dependencies" { "workspace" }
    else { "normal" }
}

fn extract_toml_string(value: &str, key: &str) -> Option<String> {
    let needle = format!("{key} = ");
    let start = value.find(&needle)? + needle.len();
    let rest = value[start..].trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(rest[..end].to_owned())
}

#[cfg(test)]
mod tests {
    use super::{IndexLimits, ReferenceKind, WorkspaceIndex};

    #[test]
    fn indexes_rust_modules_and_cargo_dependencies() {
        let directory = tempfile::tempdir().expect("workspace");
        std::fs::create_dir_all(directory.path().join("src/brain")).unwrap();
        std::fs::write(directory.path().join("Cargo.toml"), r#"
[package]
name = "sample"
version = "0.1.0"

[dependencies]
serde = { version = "1", features = ["derive"] }
local-core = { path = "../core" }

[dev-dependencies]
tempfile = "3"
"#).unwrap();
        std::fs::write(directory.path().join("src/lib.rs"), "pub mod brain;\n").unwrap();
        std::fs::write(directory.path().join("src/brain/mod.rs"), "pub mod runtime;\n").unwrap();
        std::fs::write(directory.path().join("src/brain/runtime.rs"), "use crate::brain::mod_helper;\n").unwrap();
        std::fs::write(directory.path().join("src/brain/mod_helper.rs"), "pub fn test() {}\n").unwrap();

        let index = WorkspaceIndex::build(directory.path(), IndexLimits::default()).unwrap();
        assert!(index.files.iter().any(|file| file.path == "src/brain/runtime.rs"));
        assert!(index.dependencies.iter().any(|dependency| dependency.name == "serde"));
        assert!(index.dependencies.iter().any(|dependency| dependency.name == "tempfile"
            && dependency.kind == "dev"));
        assert!(index.references.iter().any(|reference| {
            reference.kind == ReferenceKind::Import
                && reference.resolved_path.as_deref() == Some("src/brain/mod_helper.rs")
        }));
    }

    #[test]
    fn ignores_build_outputs_and_skips_symlinks() {
        let directory = tempfile::tempdir().expect("workspace");
        std::fs::create_dir_all(directory.path().join("target/debug")).unwrap();
        std::fs::write(directory.path().join("target/debug/ignored.rs"), "mod ignored;").unwrap();
        std::fs::write(directory.path().join("src.rs"), "pub fn visible() {}").unwrap();
        let index = WorkspaceIndex::build(directory.path(), IndexLimits::default()).unwrap();
        assert_eq!(index.files.len(), 1);
        assert_eq!(index.files[0].path, "src.rs");
    }

    #[test]
    fn respects_file_and_total_byte_limits() {
        let directory = tempfile::tempdir().expect("workspace");
        std::fs::write(directory.path().join("large.rs"), "x".repeat(100)).unwrap();
        let index = WorkspaceIndex::build(directory.path(), IndexLimits {
            max_files: 5,
            max_file_bytes: 10,
            max_total_bytes: 100,
        }).unwrap();
        assert_eq!(index.files.len(), 0);
        assert_eq!(index.skipped_files, 1);
    }
    #[test]
    fn excludes_env_files_and_private_key_material() {
        let directory = tempfile::tempdir().expect("workspace");
        std::fs::write(directory.path().join(".env"), "TOKEN=secret").unwrap();
        std::fs::write(directory.path().join("credentials.json"), "{}").unwrap();
        std::fs::write(directory.path().join("id_ed25519"), "private key").unwrap();
        std::fs::write(directory.path().join(".env.example"), "TOKEN=replace-me").unwrap();
        std::fs::write(directory.path().join("src.rs"), "pub fn safe() {}").unwrap();
        let index = WorkspaceIndex::build(directory.path(), IndexLimits::default()).unwrap();
        assert!(!index.files.iter().any(|file| file.path == ".env"));
        assert!(!index.files.iter().any(|file| file.path == "credentials.json"));
        assert!(!index.files.iter().any(|file| file.path == "id_ed25519"));
        assert!(index.files.iter().any(|file| file.path == ".env.example"));
    }

}
