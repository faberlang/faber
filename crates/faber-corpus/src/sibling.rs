//! Rust module staging for corpus cases that import file-backed providers.
//!
//! The Rust and canonical corpus executors build one synthetic Cargo package per Faber case.
//! A Faber `crate::module` path therefore needs the provider's Rust emission beside the entry
//! source. This helper discovers source imports, emits referenced local siblings (and repository
//! `norma:` modules) recursively, and returns the module files/declarations to the lane. It does
//! not assemble general Faber packages or alter product build semantics.

use super::run_bounded;
use super::shared::run_bounded_with_input;
use radix::module::syntax::StmtKind;
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

/// Rust source for a module needed by the staged case, keyed by Rust module identifier.
#[cfg(any(test, feature = "corpus-rust"))]
pub(super) struct StagedModule {
    /// Root-level module name referenced by generated Rust.
    pub name: String,
    /// Emitted Rust source to write as `src/<name>.rs`.
    pub code: String,
}

/// Emit the source modules referenced by one generated Rust entry module.
///
/// Local imports resolve beside their importing Faber file. The repository's built-in
/// `norma:<module>` imports resolve under `native/norma/src`; other provider schemes remain owned
/// by their existing product/runtime integration. Only modules actually named as `crate::...`
/// by generated Rust are staged. Dependencies of those modules are visited recursively and
/// deduplicated by Rust module name.
///
/// # Errors
///
/// Returns a description when source parsing, import resolution, a sibling emission, or module
/// naming fails. Missing/unreferenced imports are left to the main emitter's existing diagnostics.
#[cfg(any(test, feature = "corpus-rust"))]
pub(super) fn stage_rust_modules(
    library_home: Option<&Path>,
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
            // Ignore Norma imports already inlined (or unused) before probing an explicit home.
            if let Some(module) = import
                .strip_prefix("norma:")
                .or_else(|| import.strip_prefix("faber:"))
                && let Some(stem) = Path::new(module).file_stem().and_then(|stem| stem.to_str())
            {
                let name = stem.replace('-', "_");
                if !references_module(&rust_code, &name) || defines_module_inline(&rust_code, &name)
                {
                    continue;
                }
            }
            let Some((name, imported_path)) = resolve_module(&source_path, &import, library_home)?
            else {
                continue;
            };
            if !references_module(&rust_code, &name) {
                continue;
            }
            // The emitter inlines resolved imports into the unit it emits, so a
            // reference to an already-defined module must not also become a
            // sibling file and a `mod name;` declaration.
            if defines_module_inline(&rust_code, &name) {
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
            if !imported_path.is_file()
                && radix_program::stdlib_bundle::embedded_norma_module(&imported_path).is_none()
            {
                return Err(format!(
                    "imported Rust module source does not exist: {}",
                    imported_path.display()
                ));
            }
            let imported_source = read_imported_source(&imported_path)?;
            let mut command = faber_package::cli_command_for(faber);
            command.args(["emit", "-t", "rust"]);
            if format {
                command.arg("--format");
            }
            command.current_dir(working_dir);
            if let Some(home) = library_home {
                command.arg("--library-home").arg(home);
            }
            let output = emit_sibling(&mut command, &imported_path, timeout)
                .map_err(|error| error.describe("Rust sibling emit"))?;
            if !output.status.success() {
                return Err(format!(
                    "Rust sibling emit failed for {}: {}",
                    imported_path.display(),
                    String::from_utf8_lossy(&output.stderr).trim()
                ));
            }
            let emitted_raw = String::from_utf8_lossy(&output.stdout);
            let emitted_rust = publish_module_items(&emitted_raw);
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

/// Read the selected source while preserving explicit checkout precedence.
fn read_imported_source(path: &Path) -> Result<String, String> {
    if let Some(module) = radix_program::stdlib_bundle::embedded_norma_module(path) {
        return Ok(module.source.clone());
    }
    fs::read_to_string(path)
        .map_err(|error| format!("cannot read imported module {}: {error}", path.display()))
}

/// Emit a bundled source through stdin, qualifying its relative imports so
/// they retain the virtual library context in the child process.
fn emit_sibling(
    command: &mut Command,
    path: &Path,
    timeout: Duration,
) -> Result<std::process::Output, super::shared::ChildError> {
    if let Some(module) = radix_program::stdlib_bundle::embedded_norma_module(path) {
        let source = qualify_embedded_imports(path, &module.source);
        command.arg("-");
        return run_bounded_with_input(command, Stdio::piped(), Some(&source), timeout);
    }
    command.arg(path);
    run_bounded(command, Stdio::null(), timeout)
}

fn qualify_embedded_imports(path: &Path, source: &str) -> String {
    let Ok(imports) = source_imports_with_spans(path, source) else {
        return source.to_owned();
    };
    let mut edits = Vec::<(std::ops::Range<usize>, String)>::new();
    for (import, span) in imports {
        if !import.starts_with("./") && !import.starts_with("../") {
            continue;
        }
        let Some(parent) = path.parent() else {
            continue;
        };
        let target = radix_program::paths::normalize_path(&parent.join(&import));
        let Ok(relative) = target.strip_prefix(radix::module::driver::EMBEDDED_NORMA_ROOT) else {
            continue;
        };
        let name = relative.with_extension("");
        let Some(name) = name.to_str() else { continue };
        let Some(stmt_src) = source.get(span.clone()) else {
            continue;
        };
        let needle = format!("\"{import}\"");
        let Some(rel_pos) = stmt_src.find(&needle) else {
            continue;
        };
        let start = span.start + rel_pos;
        edits.push((start..start + needle.len(), format!("\"norma:{name}\"")));
    }
    edits.sort_by_key(|(range, _)| range.start);
    let mut result = source.to_owned();
    for (range, replacement) in edits.into_iter().rev() {
        result.replace_range(range, &replacement);
    }
    result
}

/// Parse direct file-backed imports from one Faber source document.
fn source_imports(source_path: &Path, raw_source: &str) -> Result<Vec<String>, String> {
    source_imports_with_spans(source_path, raw_source)
        .map(|imports| imports.into_iter().map(|(path, _)| path).collect())
}

/// Parse direct file-backed imports together with their raw-source statement byte spans.
fn source_imports_with_spans(
    source_path: &Path,
    raw_source: &str,
) -> Result<Vec<(String, std::ops::Range<usize>)>, String> {
    let name = source_path.display().to_string();
    let peeled = radix::module::driver::peel_raw_source(&name, raw_source).map_err(|error| {
        format!(
            "cannot peel imported source {}: {error:?}",
            source_path.display()
        )
    })?;
    let body_offset = peeled.body_byte_offset as usize;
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
    let pack = if radix_program::stdlib_bundle::embedded_norma_module(source_path).is_some() {
        faber_cli_core::package::embedded_conversion_locale_pack("en")
            .map_err(|error| format!("cannot load English reader: {error:?}"))?
    } else {
        super::package::load_locale_pack_for_input(source_path, locale.as_deref())
            .map_err(|error| {
                format!(
                    "cannot load reader locale for {}: {error:?}",
                    source_path.display()
                )
            })?
            .ok_or_else(|| format!("no reader locale resolved for {}", source_path.display()))?
    };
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
            StmtKind::Import(import) => Some((
                parsed.interner.resolve(import.path).to_owned(),
                (body_offset + statement.span.start as usize)
                    ..(body_offset + statement.span.end as usize),
            )),
            _ => None,
        })
        .collect())
}

/// Resolve a local sibling or built-in `norma:` source module.
fn resolve_module(
    importing_path: &Path,
    specifier: &str,
    library_home: Option<&Path>,
) -> Result<Option<(String, PathBuf)>, String> {
    faber_cli_core::library::install_stdlib_bundle();
    resolve_module_with_fallback(
        importing_path,
        specifier,
        library_home,
        radix::program::norma_fallback_library_home_setting().as_deref(),
    )
}

/// Resolve an import against the explicit home, the installed Norma fallback, and
/// finally the build-time source tree.
fn resolve_module_with_fallback(
    importing_path: &Path,
    specifier: &str,
    library_home: Option<&Path>,
    norma_fallback: Option<&Path>,
) -> Result<Option<(String, PathBuf)>, String> {
    let (path, base) = if let Some(relative) = specifier
        .strip_prefix("./")
        .or_else(|| specifier.strip_prefix("../").map(|_| specifier))
    {
        (
            PathBuf::from(relative),
            importing_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf(),
        )
    } else if specifier.starts_with("norma:") || specifier.starts_with("faber:") {
        let resolved = radix::program::library::LibraryResolver::with_optional_home(
            library_home.map(Path::to_path_buf),
        )
        .with_norma_fallback_home(norma_fallback.map(Path::to_path_buf))
        .resolve(specifier)
        .map_err(|error| format!("cannot resolve {specifier}: {error:?}"))?
        .ok_or_else(|| format!("cannot resolve {specifier}"))?;
        (resolved.interface_path, PathBuf::new())
    } else {
        return Ok(None);
    };
    let mut source = base.join(path);
    if source.extension().is_none() {
        source.set_extension("fab");
    }
    if importing_path.starts_with(radix::module::driver::EMBEDDED_NORMA_ROOT) {
        source = radix_program::paths::normalize_path(&source);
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

#[derive(Debug, PartialEq, Eq)]
pub(super) enum PythonStageError {
    Setup(String),
    Emit { detail: String, diagnostics: String },
}

impl From<String> for PythonStageError {
    fn from(error: String) -> Self {
        Self::Setup(error)
    }
}

/// Emit the Python modules one generated entry imports, beside the staged entry.
///
/// A single-stream `faber emit -t python` writes the entry's `import` statements
/// but only the entry file. Local siblings resolve beside their importer; the
/// repository's `norma:<module>` imports resolve under `native/norma/src` and stage
/// as the `norma` package the emitted imports name. Only imports the emitted
/// Python actually spells (`import <dotted>`/`from <dotted> import`) stage: the
/// single-file emitter inlines the small `norma:` bridges and drops unused
/// imports. Dependencies are visited recursively and deduplicated by dotted
/// module path; two importers that resolve one module path to different files
/// are a collision, not a deduplication.
///
/// # Errors
///
/// Returns the entry Python to write (rewritten to share one `FaberError`
/// identity when modules cross the error channel) or a description when source
/// parsing, import resolution, a sibling emission, or module naming fails.
/// Missing/unreferenced imports are left to the main emitter's existing
/// diagnostics.
pub(super) fn stage_python_modules(
    library_home: Option<&Path>,
    faber: &Path,
    entry_path: &Path,
    entry_source: &str,
    entry_python: &str,
    working_dir: &Path,
    timeout: Duration,
    format: bool,
) -> Result<String, PythonStageError> {
    stage_python_modules_with(
        library_home,
        entry_path,
        entry_source,
        entry_python,
        working_dir,
        |imported_path| {
            let mut command = faber_package::cli_command_for(faber);
            command.args(["emit", "-t", "python"]);
            if format {
                command.arg("--format");
            }
            command.current_dir(working_dir);
            if let Some(home) = library_home {
                command.arg("--library-home").arg(home);
            }
            let output = emit_sibling(&mut command, imported_path, timeout)
                .map_err(|error| error.describe("Python sibling emit"))?;
            if !output.status.success() {
                let diagnostics = String::from_utf8_lossy(&output.stderr).trim().to_owned();
                return Err(PythonStageError::Emit {
                    detail: format!(
                        "Python sibling emit failed for {}: {diagnostics}",
                        imported_path.display()
                    ),
                    diagnostics,
                });
            }
            Ok(output.stdout)
        },
    )
}

/// Stage Python modules through a caller-supplied emitter.
///
/// Discovery, resolution, recursive dependency traversal, package `__init__.py`
/// creation, and destination naming are shared with [`stage_python_modules`];
/// the emitter only turns one resolved source path into the bytes to write.
/// The emitting module's Python travels with its source, so a candidate import
/// the emitted Python never names is skipped before source resolution probes it.
/// The returned string is the entry Python to write.
fn stage_python_modules_with<F>(
    library_home: Option<&Path>,
    entry_path: &Path,
    entry_source: &str,
    entry_python: &str,
    working_dir: &Path,
    mut emit: F,
) -> Result<String, PythonStageError>
where
    F: FnMut(&Path) -> Result<Vec<u8>, PythonStageError>,
{
    let mut staged = BTreeMap::<String, PathBuf>::new();
    let mut staged_files: Vec<(PathBuf, Vec<u8>)> = Vec::new();
    let mut queue = VecDeque::from([(
        entry_path.to_path_buf(),
        entry_source.to_owned(),
        entry_python.to_owned(),
    )]);

    while let Some((source_path, raw_source, emitted_python)) = queue.pop_front() {
        for import in source_imports(&source_path, &raw_source)? {
            // The single-file emitter inlines the small `norma:` bridges and
            // only spells the imports the program runs, so staging a source
            // import the emitted Python never names would add a sibling file
            // and its resolution/emission failure path to an otherwise
            // self-contained program.
            let Some(module_path) = referenced_python_module_path(&import, &emitted_python) else {
                continue;
            };
            let Some((_name, imported_path)) = resolve_module(&source_path, &import, library_home)?
            else {
                continue;
            };
            if let Some(previous) = staged.get(&module_path) {
                if previous != &imported_path {
                    return Err(format!(
                        "Python module `{module_path}` resolves to both {} and {}",
                        previous.display(),
                        imported_path.display()
                    )
                    .into());
                }
                continue;
            }
            if !imported_path.is_file()
                && radix_program::stdlib_bundle::embedded_norma_module(&imported_path).is_none()
            {
                return Err(format!(
                    "imported Python module source does not exist: {}",
                    imported_path.display()
                )
                .into());
            }
            let imported_source = read_imported_source(&imported_path)?;
            let emitted = emit(&imported_path)?;
            let relative = module_path.replace('.', "/") + ".py";
            let destination = working_dir.join(&relative);
            if let Some(parent) = destination.parent() {
                fs::create_dir_all(parent)
                    .map_err(|error| format!("cannot create {}: {error}", parent.display()))?;
                write_python_package_inits(working_dir, parent)?;
            }
            let emitted_python = String::from_utf8_lossy(&emitted).into_owned();
            staged_files.push((destination, emitted));
            staged.insert(module_path, imported_path.clone());
            queue.push_back((imported_path, imported_source, emitted_python));
        }
    }
    // A failable failure crosses a module boundary only when the sender and the
    // handler share one `FaberError` class. Single-file modules each define
    // their own, so a staged graph with two local definitions switches to the
    // package's shared module instead.
    let entry_python = share_faber_error(entry_python, &mut staged_files, working_dir)?;
    for (destination, emitted) in staged_files {
        fs::write(&destination, &emitted)
            .map_err(|error| format!("cannot write {}: {error}", destination.display()))?;
    }
    Ok(entry_python)
}

const SHARED_PYTHON_ERROR_FILE: &str = "_faber_error.py";
const SHARED_PYTHON_ERROR_IMPORT: &str = "from _faber_error import FaberError";
const LOCAL_PYTHON_ERROR_CLASS: &str = "class FaberError(Exception):\n    def __init__(self, value):\n        super().__init__(value)\n        self.value = value\n";

/// Share the generated failure carrier across independently emitted units.
fn share_faber_error(
    entry_python: &str,
    staged_files: &mut [(PathBuf, Vec<u8>)],
    working_dir: &Path,
) -> Result<String, String> {
    let mut entry = entry_python.to_owned();
    let mut siblings: Vec<String> = staged_files
        .iter()
        .map(|(_, emitted)| String::from_utf8_lossy(emitted).into_owned())
        .collect();
    let definitions = usize::from(entry.contains(LOCAL_PYTHON_ERROR_CLASS))
        + siblings
            .iter()
            .filter(|code| code.contains(LOCAL_PYTHON_ERROR_CLASS))
            .count();
    if definitions >= 2 {
        entry = entry.replace(LOCAL_PYTHON_ERROR_CLASS, SHARED_PYTHON_ERROR_IMPORT);
        for code in &mut siblings {
            *code = code.replace(LOCAL_PYTHON_ERROR_CLASS, SHARED_PYTHON_ERROR_IMPORT);
        }
        let shared = working_dir.join(SHARED_PYTHON_ERROR_FILE);
        fs::write(&shared, LOCAL_PYTHON_ERROR_CLASS)
            .map_err(|error| format!("cannot write {}: {error}", shared.display()))?;
        for ((_, emitted), code) in staged_files.iter_mut().zip(siblings) {
            *emitted = code.into_bytes();
        }
    }
    Ok(entry)
}

/// The dotted Python module path an import specifier names, matched against the
/// exact module spelling referenced by `emitted_python` (including the `_faber_`
/// prefix used by `faber-emit-python` for top-level stdlib collisions).
fn referenced_python_module_path(specifier: &str, emitted_python: &str) -> Option<String> {
    let (specifier, prefix) = if let Some(relative) = specifier.strip_prefix("./") {
        (relative, None)
    } else if let Some(module) = specifier
        .strip_prefix("norma:")
        .or_else(|| specifier.strip_prefix("faber:"))
    {
        (module, Some("norma"))
    } else {
        return None;
    };
    let mut segments: Vec<String> = prefix.into_iter().map(str::to_owned).collect();
    for segment in specifier.split('/') {
        let segment = segment.strip_suffix(".fab").unwrap_or(segment);
        let segment = segment.replace('-', "_");
        if segment.is_empty() || segment == "." || segment == ".." {
            return None;
        }
        if !valid_module_name(&segment) {
            return None;
        }
        segments.push(segment);
    }
    let raw = segments.join(".");
    let prefixed = format!("_faber_{raw}");
    if references_python_module(emitted_python, &prefixed) {
        Some(prefixed)
    } else if references_python_module(emitted_python, &raw) {
        Some(raw)
    } else {
        None
    }
}

/// Add the empty `__init__.py` files that make every parent of `directory` an
/// importable package, starting below `root`.
fn write_python_package_inits(root: &Path, directory: &Path) -> Result<(), String> {
    let Ok(relative) = directory.strip_prefix(root) else {
        return Ok(());
    };
    let mut current = root.to_path_buf();
    for component in relative.components() {
        current.push(component);
        let init = current.join("__init__.py");
        if !init.exists() {
            fs::write(&init, "")
                .map_err(|error| format!("cannot write {}: {error}", init.display()))?;
        }
    }
    Ok(())
}

/// Promote emitted module items to crate visibility for the synthetic multi-module case crate.
///
/// Standalone Rust emission keeps Faber declarations private because visibility is normally
/// applied by package assembly. The corpus wrapper assembles those generated sources as sibling
/// Rust modules, so crate visibility is the minimum needed to reproduce that package boundary.
#[cfg(any(test, feature = "corpus-rust"))]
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

/// Whether emitted Rust already defines a root module inline.
///
/// The single-file emitter recursively inlines local and `norma:` imports, so
/// staging one of those again would declare the same Rust module twice.
#[cfg(any(test, feature = "corpus-rust"))]
fn defines_module_inline(rust_code: &str, module: &str) -> bool {
    let block = format!("mod {module} {{");
    let public_block = format!("pub mod {module} {{");
    rust_code
        .lines()
        .map(str::trim_start)
        .any(|line| line.starts_with(&block) || line.starts_with(&public_block))
}

/// Match only an actual root module path in Rust output, not a similarly prefixed identifier.
#[cfg(any(test, feature = "corpus-rust"))]
fn references_module(rust_code: &str, module: &str) -> bool {
    let prefix = format!("crate::{module}");
    rust_code.match_indices(&prefix).any(|(start, _)| {
        rust_code
            .as_bytes()
            .get(start + prefix.len())
            .is_some_and(|next| *next == b':' || *next == b';' || next.is_ascii_whitespace())
    })
}

/// Whether emitted Python already names a dotted module path in an `import`
/// or `from ... import` statement, the only two shapes the emitter spells.
/// A bridge inlined for `norma:json`, `norma:tensor`, or
/// `norma:crypto` imports none of them, and an identifier merely prefixed by
/// the module path is not a reference to it.
fn references_python_module(python_code: &str, module: &str) -> bool {
    let namespace = format!("import {module}");
    let selective = format!("from {module}");
    python_code.lines().any(|line| {
        let line = line.trim_start();
        [namespace.as_str(), selective.as_str()]
            .iter()
            .any(|prefix| {
                line.starts_with(prefix)
                    && !line[prefix.len()..].starts_with(|next: char| {
                        next.is_alphanumeric() || next == '_' || next == '.'
                    })
            })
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
#[path = "sibling_test.rs"]
mod tests;
