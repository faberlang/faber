//! Ratchet at budget 0: the retired Latin identities of the lifted math,
//! scalar numeric, and tensor/ML intrinsics no longer appear as quoted
//! literals in production sources.
//!
//! Operator ruling 2026-11-25: a clean break with no aliases. The canonical
//! keys `radix`, `radix_cubica`, `exponentia`, `logarithmus`,
//! `logarithmus_decimalis` and `absolutum` became `sqrt`, `cbrt`, `exp`,
//! `ln`, `log10` and `abs`; `signum`, `pavimentum`, `rotunda`, `tectum`,
//! `trunca`, `potentia` and `coercere` became `sign`, `floor`, `round`,
//! `ceiling`, `truncate`, `power` and `clamp`; `activatio_relu`,
//! `activatio_softmax`, `crux_entropia`, `transpone`, `forma`, `planata`,
//! `productum`, `transversum`, `media`, `magnitudines`, `nonnihil` and
//! `normalizata` became `relu`, `softmax`, `cross_entropy`, `transpose`,
//! `reshape`, `flatten`, `dot`, `cross`, `mean`, `shape`, `count_nonzero`
//! and `normalize`; `laminatio` and `rope_norm` became `layer_norm` and
//! `rope`. A later alias or lookup by a retired spelling is a
//! failure here, not a number to raise. `radix`, `signum`, `forma` and
//! `media` are not on the retired list: `radix` is the live annotation
//! keyword and project name, `signum` stays the MIR collection op and
//! runtime symbol name (`MirCollectionOp::Signum`, `inf.signum`), `forma`
//! is the template-literal builtin type, and `media` collides with internal
//! names.
//!
//! Scanned set — every non-test `.rs` file under `crates/`: files ending in
//! `_test.rs`, and files under a `tests/` or `test_support` directory, are
//! exempt (tests may name the retired identities to assert the refusal).

use std::fs;
use std::path::{Path, PathBuf};

/// The retired canonical keys, quoted or bare. `radix`, `signum`, `forma` and
/// `media` are deliberately absent: `radix` is the annotation keyword and
/// project name, `signum` stays the MIR op and runtime symbol name, `forma`
/// is the template-literal builtin type, and `media` collides with internal
/// names.
const RETIRED: &[&str] = &[
    "radix_cubica",
    "exponentia",
    "logarithmus",
    "logarithmus_decimalis",
    "absolutum",
    "pavimentum",
    "rotunda",
    "tectum",
    "trunca",
    "potentia",
    "coercere",
    "activatio_relu",
    "activatio_softmax",
    "crux_entropia",
    "transpone",
    "planata",
    "productum",
    "transversum",
    "magnitudines",
    "nonnihil",
    "normalizata",
    "laminatio",
    "rope_norm",
];

/// One hit: the retired spelling and the file that still quotes it.
#[derive(Debug)]
struct RetiredHit {
    name: &'static str,
    path: PathBuf,
}

/// True when the workspace-relative path is test-only for this scan.
fn is_test_path(path: &Path) -> bool {
    if path.to_string_lossy().ends_with("_test.rs") {
        return true;
    }
    path.components().any(|component| {
        component.as_os_str() == "tests" || component.as_os_str() == "test_support"
    })
}

/// Collect every non-test `.rs` file under `crates/`.
fn production_rs_files(crates: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let entries = match fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(_) => return,
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name == "tests" || name == "test_support" || name == "target" {
                    continue;
                }
                walk(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs")
                && !path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with("_test.rs"))
            {
                out.push(path);
            }
        }
    }
    let mut out = Vec::new();
    walk(crates, &mut out);
    out.sort();
    out
}

/// Extract double-quoted string literal contents from Rust source, skipping
/// line and block comments, char literals and raw-string bodies so a mention
/// in prose is never reported and a quote inside a comment never opens a
/// literal. Raw strings (`r"…"`, `r#"…"#`) are payload too: a retired identity
/// spelled through a raw literal is still a retired identity.
fn quoted_string_contents(source: &str) -> Vec<String> {
    #[derive(Clone, Copy)]
    enum State {
        Code,
        LineComment,
        BlockComment,
        String,
        RawString(usize),
        Char,
    }

    let mut contents = Vec::new();
    let mut current = String::new();
    let mut chars = source.chars().peekable();
    let mut state = State::Code;
    let mut block_depth = 0usize;
    let mut prev_ident = false;

    while let Some(ch) = chars.next() {
        let was_ident = prev_ident;
        prev_ident = ch.is_alphanumeric() || ch == '_';
        match state {
            State::Code => match ch {
                'r' | 'b' if !was_ident => {
                    let (consumed, hashes) = raw_string_open(ch, &mut chars);
                    if consumed > 0 {
                        for _ in 0..consumed {
                            chars.next();
                        }
                        current.clear();
                        state = State::RawString(hashes);
                    }
                }
                '/' if chars.peek() == Some(&'/') => {
                    chars.next();
                    state = State::LineComment;
                }
                '/' if chars.peek() == Some(&'*') => {
                    chars.next();
                    block_depth = 1;
                    state = State::BlockComment;
                }
                '"' => {
                    current.clear();
                    state = State::String;
                }
                '\'' => {
                    // Distinguish lifetimes ('ident) from char literals ('x',
                    // '\n'): a lifetime is skipped without leaving Code, so a
                    // later string literal is still captured.
                    if !matches!(chars.peek(), Some('\\'))
                        && chars
                            .peek()
                            .is_some_and(|&next| next.is_alphanumeric() || next == '_')
                    {
                        while let Some(&c) = chars.peek() {
                            if c.is_alphanumeric() || c == '_' {
                                chars.next();
                            } else {
                                break;
                            }
                        }
                    } else {
                        state = State::Char;
                    }
                }
                _ => {}
            },
            State::LineComment => {
                if ch == '\n' {
                    state = State::Code;
                }
            }
            State::BlockComment => {
                if ch == '/' && chars.peek() == Some(&'*') {
                    chars.next();
                    block_depth += 1;
                } else if ch == '*' && chars.peek() == Some(&'/') {
                    chars.next();
                    block_depth -= 1;
                    if block_depth == 0 {
                        state = State::Code;
                    }
                }
            }
            State::String => match ch {
                '\\' => {
                    if let Some(escaped) = chars.next() {
                        current.push(escaped);
                    }
                }
                '"' => {
                    contents.push(std::mem::take(&mut current));
                    state = State::Code;
                }
                _ => current.push(ch),
            },
            State::RawString(hashes) => {
                if ch == '"' && closes_raw_string(&mut chars, hashes) {
                    contents.push(std::mem::take(&mut current));
                    state = State::Code;
                } else {
                    current.push(ch);
                }
            }
            State::Char => {
                if ch == '\\' {
                    chars.next();
                } else if ch == '\'' {
                    state = State::Code;
                }
            }
        }
    }
    contents
}

/// Detect `r"…"`, `br"…"`, `r#"…"#` and byte variants opened by `ch`.
/// Returns the unconsumed opening quote and the raw-string hash count.
fn raw_string_open(
    ch: char,
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
) -> (usize, usize) {
    if ch == 'b' && matches!(chars.peek(), Some('r')) {
        chars.next();
    }
    let mut hashes = 0usize;
    while matches!(chars.peek(), Some('#')) {
        chars.next();
        hashes += 1;
    }
    if matches!(chars.peek(), Some('"')) {
        (1, hashes)
    } else {
        (0, 0)
    }
}

/// True when the closing hashes after a raw-string quote match the opener.
fn closes_raw_string(chars: &mut std::iter::Peekable<std::str::Chars<'_>>, hashes: usize) -> bool {
    let mut remaining = hashes;
    while remaining > 0 && matches!(chars.peek(), Some('#')) {
        chars.next();
        remaining -= 1;
    }
    remaining == 0
}

/// Scan one source's string literals for the retired spellings.
fn retired_hits_in(source: &str) -> Vec<&'static str> {
    quoted_string_contents(source)
        .into_iter()
        .filter(|content| RETIRED.contains(&content.as_str()))
        .map(|content| {
            RETIRED
                .iter()
                .find(|name| **name == content)
                .copied()
                .expect("filtered to retired names")
        })
        .collect()
}

/// Cargo runs integration tests from the package directory, so resolve the
/// crates directory at runtime: a shared target directory can reuse a test
/// binary built in a removed checkout, whose baked-in manifest directory is
/// gone.
fn crates_dir() -> PathBuf {
    std::env::current_dir()
        .expect("current package directory")
        .parent()
        .expect("radix-hygiene lives under crates/")
        .to_path_buf()
}

#[test]
fn no_production_source_quotes_a_retired_intrinsic_identity() {
    let files = production_rs_files(&crates_dir());
    assert!(
        files.len() > 500,
        "the scan found only {} production files; the walk is broken",
        files.len()
    );
    let hits: Vec<RetiredHit> = files
        .iter()
        .filter_map(|path| {
            let source = fs::read_to_string(path).ok()?;
            let names = retired_hits_in(&source);
            (!names.is_empty())
                .then(|| {
                    names.into_iter().map(|name| RetiredHit {
                        name,
                        path: path.clone(),
                    })
                })
                .map(|hit| hit.into_iter().collect::<Vec<_>>())
        })
        .flatten()
        .collect();
    assert!(
        hits.is_empty(),
        "retired intrinsic identities still quoted in production sources: {hits:?}"
    );
}

#[test]
fn the_matcher_flags_a_planted_retired_literal() {
    let planted =
        r#"fn lookup(name: &str) -> bool { name == "absolutum" } // "exponentia" in prose"#;
    let hits = retired_hits_in(planted);
    assert_eq!(hits, vec!["absolutum"], "comment prose must not be flagged");

    let planted_pair = r#"let keys = ["logarithmus", "radix_cubica"];"#;
    let mut hits = retired_hits_in(planted_pair);
    hits.sort_unstable();
    assert_eq!(hits, vec!["logarithmus", "radix_cubica"]);

    let raw_planted = r##"let key = r#"absolutum"#;"##;
    assert_eq!(
        retired_hits_in(raw_planted),
        vec!["absolutum"],
        "hash-delimited raw strings must be scanned from their first character"
    );

    let renamed = r#"fn f() { let _ = x.sqrt() + x.cbrt() + "absolutum_key"; }"#;
    assert!(
        retired_hits_in(renamed).is_empty(),
        "a longer spelling must not match, and the new keys are not retired"
    );

    assert!(is_test_path(Path::new(
        "crates/radix-semantic/src/lower/expr_test.rs"
    )));
    assert!(is_test_path(Path::new(
        "crates/radix-hygiene/tests/probe.rs"
    )));
    assert!(!is_test_path(Path::new(
        "crates/radix-semantic-passes/src/lower/expr.rs"
    )));
}
