//! Rust module staging for corpus cases that import file-backed providers.
//!
//! The Rust and canonical corpus executors build one synthetic Cargo package per Faber case.
//! A Faber `crate::module` path therefore needs the provider's Rust emission beside the entry
//! source. This helper discovers source imports, emits referenced local siblings (and repository
//! `norma:` modules) recursively, and returns the module files/declarations to the lane. It does
//! not assemble general Faber packages or alter product build semantics.

use super::run_bounded;
use radix::module::syntax::StmtKind;
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

/// Rust source for a module needed by the staged case, keyed by Rust module identifier.
pub(super) struct StagedModule {
    /// Root-level module name referenced by generated Rust.
    pub name: String,
    /// Emitted Rust source to write as `src/<name>.rs`.
    pub code: String,
}

/// Emit the source modules referenced by one generated Rust entry module.
///
/// Local imports resolve beside their importing Faber file. The repository's built-in
/// `norma:<module>` imports resolve under `lib/norma/src`; other provider schemes remain owned
/// by their existing product/runtime integration. Only modules actually named as `crate::...`
/// by generated Rust are staged. Dependencies of those modules are visited recursively and
/// deduplicated by Rust module name.
///
/// # Errors
///
/// Returns a description when source parsing, import resolution, a sibling emission, or module
/// naming fails. Missing/unreferenced imports are left to the main emitter's existing diagnostics.
pub(super) fn stage_rust_modules(
    faber: &Path,
    entry_path: &Path,
    entry_source: &str,
    entry_rust: &str,
    working_dir: &Path,
    timeout: Duration,
    format: bool,
) -> Result<Vec<StagedModule>, String> {
    let mut modules = BTreeMap::<String, PathBuf>::new();
    let mut staged = BTreeMap::<String, String>::new();
    let mut queue = VecDeque::from([(
        entry_path.to_path_buf(),
        entry_source.to_owned(),
        entry_rust.to_owned(),
    )]);

    while let Some((source_path, raw_source, rust_code)) = queue.pop_front() {
        let imports = source_imports(&source_path, &raw_source)?;
        for import in imports {
            let Some((name, imported_path)) = resolve_module(&source_path, &import)? else {
                continue;
            };
            if !references_module(&rust_code, &name) {
                continue;
            }
            if let Some(previous) = modules.get(&name) {
                if previous != &imported_path {
                    return Err(format!(
                        "Rust module `{name}` resolves to both {} and {}",
                        previous.display(),
                        imported_path.display()
                    ));
                }
                continue;
            }
            if !imported_path.is_file() {
                return Err(format!(
                    "imported Rust module source does not exist: {}",
                    imported_path.display()
                ));
            }
            let imported_source = fs::read_to_string(&imported_path).map_err(|error| {
                format!(
                    "cannot read imported module {}: {error}",
                    imported_path.display()
                )
            })?;
            let mut command = Command::new(faber);
            command.args(["emit", "-t", "rust"]);
            if format {
                command.arg("--format");
            }
            command.arg(&imported_path).current_dir(working_dir);
            let output = run_bounded(&mut command, Stdio::null(), timeout)
                .map_err(|error| error.describe("Rust sibling emit"))?;
            if !output.status.success() {
                return Err(format!(
                    "Rust sibling emit failed for {}: {}",
                    imported_path.display(),
                    String::from_utf8_lossy(&output.stderr).trim()
                ));
            }
            let emitted_rust = publish_module_items(&String::from_utf8_lossy(&output.stdout));
            modules.insert(name.clone(), imported_path.clone());
            staged.insert(name, emitted_rust.clone());
            queue.push_back((imported_path, imported_source, emitted_rust));
        }
    }

    Ok(staged
        .into_iter()
        .map(|(name, code)| StagedModule { name, code })
        .collect())
}

/// Parse direct file-backed imports from one Faber source document.
fn source_imports(source_path: &Path, raw_source: &str) -> Result<Vec<String>, String> {
    let name = source_path.display().to_string();
    let peeled = radix::module::driver::peel_raw_source(&name, raw_source).map_err(|error| {
        format!(
            "cannot peel imported source {}: {error:?}",
            source_path.display()
        )
    })?;
    let locale = radix::module::driver::split_frontmatter(raw_source)
        .ok()
        .and_then(|frontmatter| frontmatter.frontmatter_text)
        .and_then(|text| text.parse::<toml::Table>().ok())
        .and_then(|table| {
            table
                .get("locale")
                .and_then(toml::Value::as_str)
                .map(str::to_owned)
        });
    let pack = super::package::load_locale_pack_for_input(source_path, locale.as_deref())
        .map_err(|error| {
            format!(
                "cannot load reader locale for {}: {error:?}",
                source_path.display()
            )
        })?
        .ok_or_else(|| format!("no reader locale resolved for {}", source_path.display()))?;
    let lexed = radix::module::lexer::lex_with_locale_pack(peeled.body, &pack);
    let parsed = radix::module::parser::parse(lexed);
    let program = parsed
        .program
        .ok_or_else(|| format!("cannot parse imports in {}", source_path.display()))?;
    if !parsed.errors.is_empty() {
        return Err(format!(
            "cannot parse imports in {}: {:?}",
            source_path.display(),
            parsed.errors
        ));
    }
    Ok(program
        .statements
        .iter()
        .filter_map(|statement| match &statement.kind {
            StmtKind::Import(import) => Some(parsed.interner.resolve(import.path).to_owned()),
            _ => None,
        })
        .collect())
}

/// Resolve a local sibling or built-in `norma:` source module.
fn resolve_module(
    importing_path: &Path,
    specifier: &str,
) -> Result<Option<(String, PathBuf)>, String> {
    let (path, base) = if let Some(relative) = specifier.strip_prefix("./") {
        (
            PathBuf::from(relative),
            importing_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf(),
        )
    } else if let Some(module) = specifier.strip_prefix("norma:") {
        (
            PathBuf::from(module),
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lib/norma/src"),
        )
    } else {
        return Ok(None);
    };
    let mut source = base.join(path);
    if source.extension().is_none() {
        source.set_extension("fab");
    }
    let Some(stem) = source.file_stem().and_then(|stem| stem.to_str()) else {
        return Err(format!(
            "import path `{specifier}` has no UTF-8 module name"
        ));
    };
    let name = stem.replace('-', "_");
    if !valid_module_name(&name) {
        return Err(format!(
            "import path `{specifier}` has unsupported Rust module name `{name}`"
        ));
    }
    Ok(Some((name, source)))
}

/// Promote emitted module items to crate visibility for the synthetic multi-module case crate.
///
/// Standalone Rust emission keeps Faber declarations private because visibility is normally
/// applied by package assembly. The corpus wrapper assembles those generated sources as sibling
/// Rust modules, so crate visibility is the minimum needed to reproduce that package boundary.
fn publish_module_items(source: &str) -> String {
    let mut published = source
        .lines()
        .map(|line| {
            if [
                "fn ",
                "async fn ",
                "const ",
                "static ",
                "struct ",
                "enum ",
                "union ",
                "type ",
                "trait ",
            ]
            .iter()
            .any(|prefix| line.starts_with(prefix))
            {
                format!("pub(crate) {line}")
            } else {
                line.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    published.push('\n');
    published
}

/// Match only an actual root module path in Rust output, not a similarly prefixed identifier.
fn references_module(rust_code: &str, module: &str) -> bool {
    let prefix = format!("crate::{module}");
    rust_code.match_indices(&prefix).any(|(start, _)| {
        rust_code
            .as_bytes()
            .get(start + prefix.len())
            .is_some_and(|next| *next == b':' || *next == b';' || next.is_ascii_whitespace())
    })
}

/// Accept ordinary Rust module identifiers; raw keywords and unusual names are not inferred.
fn valid_module_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|first| first == b'_' || first.is_ascii_alphabetic())
        && bytes.all(|byte| byte == b'_' || byte.is_ascii_alphanumeric())
}

#[cfg(test)]
mod tests {
    use super::{publish_module_items, references_module, resolve_module, valid_module_name};
    use std::path::Path;

    #[test]
    fn module_emission_exposes_declarations_across_the_synthetic_package_boundary() {
        let source = "#![allow(dead_code)]\nfn print() {}\nconst BASE: i32 = 5;\n";
        assert_eq!(
            publish_module_items(source),
            "#![allow(dead_code)]\npub(crate) fn print() {}\npub(crate) const BASE: i32 = 5;\n"
        );
    }

    #[test]
    fn detects_exact_crate_module_paths() {
        assert!(references_module(
            "use crate::constantia::BASE;",
            "constantia"
        ));
        assert!(references_module(
            "crate::console::print(\"x\");",
            "console"
        ));
        assert!(!references_module(
            "crate::constantian::BASE;",
            "constantia"
        ));
        assert!(!references_module("other::constantia::BASE;", "constantia"));
    }

    #[test]
    fn resolves_relative_siblings_and_norma_sources() {
        let entry = Path::new("corpus/reference/keyword/importa/example.fab");
        let (name, path) = resolve_module(entry, "./constantia")
            .expect("valid sibling")
            .expect("sibling");
        assert_eq!(name, "constantia");
        assert_eq!(
            path,
            Path::new("corpus/reference/keyword/importa/constantia.fab")
        );
        let (name, path) = resolve_module(entry, "norma:console")
            .expect("valid builtin")
            .expect("builtin");
        assert_eq!(name, "console");
        assert!(path.ends_with("lib/norma/src/console.fab"));
    }

    #[test]
    fn rejects_non_identifier_module_names() {
        assert!(valid_module_name("constantia"));
        assert!(valid_module_name("module_2"));
        assert!(!valid_module_name("2module"));
        assert!(!valid_module_name("module-name"));
    }
}
