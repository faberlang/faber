//! Workspace census guard for inline regex literals (ruling d381ae56).
//!
//! The lexer now opens a raw `/.../` body after the regex type word or `_`.
//! No source outside the dedicated regex-literal behavior fixtures and named
//! reference/simulation exemplars may contain those tokens. The failure message
//! lists each offending file and line so a real collision is fixed at the
//! source instead of by weakening this guard.
//!
//! A genuine existing division whose left operand is a `regex` binding (or
//! `_`) is listed in [`ALLOWED_DIVISIONS`] with a comment naming the file and
//! line; nothing else may be skipped. The exemplar added by ruling d381ae56-7
//! is listed in [`LITERAL_EXEMPLARS`]: it deliberately lexes `RegexString`
//! tokens, but its regex issues are still fatal.

use crate::{LexError, TokenKind, lex};
use std::fs;
use std::path::{Path, PathBuf};

/// Existing divisions that the regex-literal rule would reclassify, named by
/// repo-relative path and source line. Empty means no existing file collides;
/// add an entry only with a comment naming the binding and why the `/` is
/// arithmetic.
const ALLOWED_DIVISIONS: &[(&str, u32)] = &[];

/// Existing sources whose regex literals are intentional grammar or feature examples.
/// The behavior directory is a dedicated set of regex-literal regressions; the
/// simulation source exercises the syntax in a real library implementation.
const LITERAL_EXEMPLARS: &[&str] = &[
    "corpus/reference/literal/literal/literal.fab",
    "corpus/simulations/fusion-containment/src/aeqdsk.fab",
];
const LITERAL_EXEMPLAR_DIRECTORIES: &[&str] = &["corpus/behavior/regex-literal-check/"];

/// Issue facts this census treats as a regex-literal regression.
const REGEX_ISSUES: &[&str] = &["unterminated_regex_literal", "empty_regex_literal"];

#[test]
#[ignore = "corpus-wide sweep; run with scripta/corpus-sweeps regex-literal-census"]
fn no_corpus_fab_file_lexes_an_inline_regex_literal() {
    // The minimum guards against an empty walk passing vacuously.
    census("corpus", 500);
}

#[test]
#[ignore = "Norma-wide sweep; run with scripta/norma-sweeps regex-literal-census"]
fn no_norma_fab_file_lexes_an_inline_regex_literal() {
    census("lib/norma", 50);
}

/// Lex every `.fab` file under `dir` (relative to the repository root) and
/// fail on any inline regex literal outside the allowed sites.
fn census(dir: &str, min_files_visited: usize) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("canonicalize repository root");
    let mut files = Vec::new();
    collect_fab_files(&root, &root.join(dir), &mut files);
    assert!(
        files.len() >= min_files_visited,
        "regex census visited only {} .fab files under {}; expected at least {}",
        files.len(),
        root.join(dir).display(),
        min_files_visited
    );

    let mut failures: Vec<String> = Vec::new();
    for path in &files {
        let Ok(source) = fs::read_to_string(path) else {
            continue;
        };
        let result = lex(&source);
        for token in &result.tokens {
            let line = line_of(&source, token.span.start);
            if matches!(token.kind, TokenKind::RegexString(_))
                && !allowed(&root, path, line)
                && !is_literal_exemplar(&root, path)
            {
                failures.push(format!("{}:{line}: RegexString token", path.display()));
            }
        }
        for error in &result.errors {
            let line = line_of(&source, error.span.start);
            if allowed(&root, path, line) {
                continue;
            }
            for issue in REGEX_ISSUES {
                if has_issue(error, issue) {
                    failures.push(format!("{}:{line}: {issue}", path.display()));
                }
            }
        }
    }

    assert!(
        failures.is_empty(),
        "existing .fab files must not lex inline regex literals; offenders:\n{}",
        failures.join("\n")
    );
}

/// Whether `error` carries exactly this `issue` fact.
fn has_issue(error: &LexError, issue: &str) -> bool {
    error
        .args
        .iter()
        .any(|arg| arg.name == "issue" && arg.value.as_str() == issue)
}

/// Recursively collect `.fab` files below `dir`, excluding frozen acceptance
/// receipt snapshots; a missing root is skipped.
fn collect_fab_files(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) {
    if is_frozen_acceptance_receipt(root, dir) {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_fab_files(root, &path, out);
        } else if path.extension().is_some_and(|ext| ext == "fab") {
            out.push(path);
        }
    }
}

/// Whether `path` is inside a frozen `acceptance/**/receipts/**` snapshot.
fn is_frozen_acceptance_receipt(root: &Path, path: &Path) -> bool {
    let relative = relative_path(root, path);
    let components: Vec<&str> = relative.split('/').collect();
    let acceptance_root = components.starts_with(&["acceptance"])
        || components.starts_with(&["corpus", "acceptance"]);
    acceptance_root && components.contains(&"receipts")
}

/// One-based source line containing the byte `offset`.
fn line_of(source: &str, offset: u32) -> u32 {
    let end = usize::try_from(offset)
        .unwrap_or(source.len())
        .min(source.len());
    #[allow(clippy::cast_possible_truncation)]
    let line = source[..end].bytes().filter(|byte| *byte == b'\n').count() as u32 + 1;
    line
}

/// Whether this exact path and line is a consciously allowed division.
fn allowed(root: &Path, path: &Path, line: u32) -> bool {
    let relative = relative_path(root, path);
    ALLOWED_DIVISIONS
        .iter()
        .any(|(allowed_path, allowed_line)| *allowed_path == relative && *allowed_line == line)
}

/// Whether this path is an explicitly named inline-regex-literal example.
fn is_literal_exemplar(root: &Path, path: &Path) -> bool {
    let relative = relative_path(root, path);
    LITERAL_EXEMPLARS.contains(&relative.as_str())
        || LITERAL_EXEMPLAR_DIRECTORIES
            .iter()
            .any(|directory| relative.starts_with(directory))
}

/// Repo-relative, slash-separated path for comparing against census lists.
fn relative_path(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}
