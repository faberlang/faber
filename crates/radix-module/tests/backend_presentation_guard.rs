//! No code-emission backend outside `radix-hir-faber` reads `HirPresentation`.
//!
//! Discard-binding identity is a semantic fact
//! (`CodegenAnalysis::discard_binding_exprs`); the presentation sidecar serves
//! the Faber re-emission path and its adapter. This guard scans backend
//! sources so a reintroduced read fails here instead of silently re-coupling a
//! target to authored-form witnesses. `radix-hir-fhir` is not scanned: it is
//! the artifact codec and sidecar validator, not an emission backend. The
//! `air_unroll` presentation pruning in `radix-semantic` and the shared
//! analysis trait in `codegen/input.rs` (which hands the sidecar to the Faber
//! path) are the sanctioned carriers, not backends.

use std::fs;
use std::path::{Path, PathBuf};

/// Leaf emitter crates whose sources must stay presentation-free.
const EMITTER_CRATES: [&str; 12] = [
    "radix-hir-c",
    "radix-hir-cobol",
    "radix-hir-fortran",
    "radix-hir-go",
    "radix-hir-haskell",
    "radix-hir-odin",
    "radix-hir-pascal",
    "radix-hir-python",
    "radix-hir-rust",
    "radix-hir-swift",
    "radix-hir-ts",
    "faber-hir-rust",
];

/// Collect every `.rs` file under `dir`, failing closed when it is unreadable.
fn collect_rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).unwrap_or_else(|err| panic!("read {}: {err}", dir.display()));
    for entry in entries {
        let path = entry
            .unwrap_or_else(|err| panic!("read {}: {err}", dir.display()))
            .path();
        if path.is_dir() {
            collect_rust_files(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
}

/// Report non-comment, non-string code that names `presentation` as a whole
/// word or the `HirPresentation` type. `representation` and prose inside
/// strings never trip the whole-word check.
fn presentation_violations(path: &Path) -> Vec<String> {
    let text = fs::read_to_string(path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    text.lines()
        .filter_map(|line| {
            let code = strip_strings_and_comment(line);
            let names_presentation = code
                .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .any(|word| word == "presentation");
            if names_presentation || code.contains("HirPresentation") {
                Some(line.trim().to_owned())
            } else {
                None
            }
        })
        .collect()
}

/// Drop double-quoted string contents and the trailing `//` comment.
fn strip_strings_and_comment(line: &str) -> String {
    let mut code = String::new();
    let mut chars = line.chars().peekable();
    let mut in_string = false;
    while let Some(c) = chars.next() {
        if in_string {
            if c == '\\' {
                chars.next();
            } else if c == '"' {
                in_string = false;
            }
        } else if c == '"' {
            in_string = true;
        } else if c == '/' && chars.peek() == Some(&'/') {
            break;
        } else {
            code.push(c);
        }
    }
    code
}

fn assert_presentation_free(files: &[PathBuf]) {
    for path in files {
        let violations = presentation_violations(path);
        assert!(
            violations.is_empty(),
            "{} reads the presentation sidecar:\n{}",
            path.display(),
            violations.join("\n")
        );
    }
}

#[test]
fn emitter_leaf_crates_do_not_read_hir_presentation() {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    for name in EMITTER_CRATES {
        let mut files = Vec::new();
        collect_rust_files(&workspace.join(name).join("src"), &mut files);
        assert!(
            !files.is_empty(),
            "{} has no Rust sources to scan",
            workspace.join(name).display()
        );
        assert_presentation_free(&files);
    }
}

#[test]
fn module_and_program_adapters_do_not_read_hir_presentation() {
    let module = Path::new(env!("CARGO_MANIFEST_DIR"));

    // The Faber adapter owns the one sanctioned dispatch arm; the shared
    // analysis trait in `input.rs` hands the sidecar to that arm only.
    let mut codegen_files = Vec::new();
    let entries = fs::read_dir(module.join("src/codegen")).expect("read the codegen adapter directory");
    for entry in entries {
        let path = entry.expect("codegen adapter entry").path();
        let name = path
            .file_name()
            .expect("adapter entry name")
            .to_string_lossy()
            .into_owned();
        if path.is_dir() {
            if name == "faber" {
                continue;
            }
            collect_rust_files(&path, &mut codegen_files);
        } else if path.extension().is_some_and(|ext| ext == "rs") && name != "input.rs" {
            codegen_files.push(path);
        }
    }
    assert_presentation_free(&codegen_files);

    // The package C emitter adapter; `mir/air_specialize.rs` keeps the
    // sanctioned presentation pruning and stays out of the scan.
    let program_c = module.join("../radix-program/src/c.rs");
    assert!(program_c.is_file(), "missing {}", program_c.display());
    assert_presentation_free(&[program_c]);
}
