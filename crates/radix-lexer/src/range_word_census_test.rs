//! Workspace census guard for zero-start range heads.
//!
//! A loop head that starts a two-bound range at `0` spells the implied-zero
//! form instead: `for exclusive n` / `for inclusive n` (la `itera ante n` /
//! `itera usque n`). The retired `range-word-codemod` rewrote the corpus once;
//! this guard keeps a later edit from reintroducing `ab 0 ‥ n` / `range 0 … n`
//! outside the sources that deliberately show the long form.
//!
//! The matcher reads the token stream, not raw lines: the lexer emits
//! [`TokenKind::Ident`] for every keyword spelling (`TokenKind::Ab` is a parser
//! identity, never a scanned token), so matching the interned spelling `ab` or
//! `range` is independent of which of the two pack spellings is written and of
//! glyph spacing. Other locale packs spell `ab` differently and are out of
//! scope; the corpus writes only en and la. Comments are never identifiers, so a
//! commented-out head is not a match.
//!
//! [`ALLOWED_HEADS`] lists the conscious long-form survivors by repo-relative
//! path and line, each with its reason. An entry that matches nothing fails the
//! census, so a moved or rewritten line cannot leave a stale exemption behind.
//! Reduction sources (`reduce`/`reducta … from 0 ‥ n`) are out of scope: this
//! guard covers only the `ab`/`range` loop-head spelling.

use crate::{TokenKind, lex};
use std::fs;
use std::path::{Path, PathBuf};

/// Long-form zero-start heads that the corpus keeps on purpose, named by
/// repo-relative path and source line.
const ALLOWED_HEADS: &[(&str, u32, &str)] = &[
    (
        "corpus/behavior/itera-binder/multiple-range-clauses-refuse-apud-with-the-range-coordinate-issue/main.fab",
        8,
        "E0911 reject oracle: the long-form product head is the refused surface",
    ),
    (
        "corpus/behavior/itera-inf/an-explicit-descending-range-walks-a-negative-bound/main.fab",
        10,
        "`0 ‥ -3` walks downward; the implied-zero `exclusive -3` is empty",
    ),
    (
        "corpus/behavior/inf/the-range-loop-binder-is-typed-by-its-bounds/main.fab",
        35,
        "ported typing fixture; the long-form head is the tested surface",
    ),
    (
        "corpus/behavior/inf/the-range-loop-binder-is-typed-by-its-bounds/main.fab",
        42,
        "ported typing fixture; the long-form head is the tested surface",
    ),
    (
        "corpus/behavior/range-head-zero-bounds/english/main.fab",
        67,
        "zero-bound long form: `0 ‥ -3` descends, unlike implied-zero",
    ),
    (
        "corpus/behavior/implied-range/written-and-implied-heads-agree/main.fab",
        11,
        "written-vs-implied comparison is the subject of the fixture",
    ),
    (
        "corpus/behavior/implied-range/written-and-implied-heads-agree/main.fab",
        31,
        "written-vs-implied comparison is the subject of the fixture",
    ),
    (
        "corpus/behavior/implied-range/written-and-implied-heads-agree/main.fab",
        51,
        "written-vs-implied comparison is the subject of the fixture",
    ),
    (
        "corpus/behavior/implied-range/written-and-implied-heads-agree/main.fab",
        92,
        "written-vs-implied comparison is the subject of the fixture",
    ),
    (
        "corpus/behavior/implied-range/written-and-implied-heads-agree/main.fab",
        93,
        "written-vs-implied comparison is the subject of the fixture",
    ),
    (
        "corpus/behavior/implied-range/written-and-implied-heads-agree-la/main.fab",
        9,
        "written-vs-implied comparison is the subject of the fixture",
    ),
    (
        "corpus/behavior/implied-range/explicit-two-bound-ranges-keep-descending/main.fab",
        7,
        "descending `0 ‥ -3` is a semantic pin for the explicit form",
    ),
    (
        "corpus/behavior/implied-range/descending-zero-lists/main.fab",
        20,
        "descending `0 ‥ -3` is a semantic pin for the explicit form",
    ),
    (
        "corpus/behavior/implied-range/descending-zero-lockstep/main.fab",
        22,
        "descending `0 ‥ -3` is a semantic pin for the explicit form",
    ),
    (
        "corpus/behavior/implied-range/zero-and-negative-dynamic-strides/main.fab",
        32,
        "dynamic stride pin over a descending explicit range",
    ),
    (
        "corpus/behavior/implied-range/zero-ante-and-usque-loops-run-empty-or-once/main.fab",
        36,
        "zero/negative long-form bound is the empty-vs-once subject",
    ),
    (
        "corpus/behavior/implied-range/counted-append-clamps-negative-and-zero/main.fab",
        60,
        "negative long-form bound keeps the clamp subject distinct",
    ),
    (
        "corpus/device/device-function-range/src/main.fab",
        31,
        "README documents the deliberate long-form twin of `advance`",
    ),
];

#[test]
#[ignore = "corpus-wide sweep; run with scripta/corpus-sweeps range-word-heads"]
fn no_corpus_fab_file_has_a_zero_start_range_head() {
    // The minimum guards against an empty walk passing vacuously.
    census("corpus", 500, true);
}

#[test]
#[ignore = "Norma-wide sweep; run with scripta/norma-sweeps range-word-heads"]
fn no_norma_fab_file_has_a_zero_start_range_head() {
    census("native/norma", 50, false);
}

/// Lex every `.fab` file under `dir` (relative to the repository root) and fail
/// on any zero-start `ab`/`range` head outside [`ALLOWED_HEADS`].
fn census(dir: &str, min_files_visited: usize, skip_reference: bool) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("canonicalize repository root");
    census_at_root(&root, dir, min_files_visited, skip_reference);
}

fn census_at_root(root: &Path, dir: &str, min_files_visited: usize, skip_reference: bool) {
    let mut files = Vec::new();
    let mut errors = Vec::new();
    collect_fab_files(&root, &root.join(dir), &mut files, &mut errors);
    assert!(
        errors.is_empty(),
        "range-head census could not traverse everything under {}; an unreadable \
         subtree could hide offenders, so the census fails instead of skipping:\n{}",
        root.join(dir).display(),
        errors.join("\n")
    );
    assert!(
        files.len() >= min_files_visited,
        "range-head census visited only {} .fab files under {}; expected at least {}",
        files.len(),
        root.join(dir).display(),
        min_files_visited
    );

    let mut failures: Vec<String> = Vec::new();
    let mut allowed_matched = vec![false; ALLOWED_HEADS.len()];
    for path in &files {
        let relative = relative_path(&root, path);
        if skip_reference
            && (relative == "corpus/reference" || relative.starts_with("corpus/reference/"))
        {
            continue;
        }
        let source = match fs::read_to_string(path) {
            Ok(source) => source,
            Err(error) => {
                errors.push(format!("{relative}: unreadable .fab file: {error}"));
                continue;
            }
        };
        for line in zero_start_head_lines(&source) {
            match ALLOWED_HEADS
                .iter()
                .position(|(allowed_path, allowed_line, _)| {
                    *allowed_path == relative && *allowed_line == line
                }) {
                Some(index) => allowed_matched[index] = true,
                None => failures.push(format!(
                    "{relative}:{line}: zero-start range head; write `for exclusive`/`for inclusive` \
                     (`itera ante`/`itera usque`), or add a reasoned allowlist entry"
                )),
            }
        }
    }

    assert!(
        errors.is_empty(),
        "range-head census could not read .fab files:\n{}",
        errors.join("\n")
    );

    let tree_prefix = format!("{dir}/");
    let in_tree = |path: &str| path == dir || path.starts_with(&tree_prefix);
    let unused: Vec<String> = ALLOWED_HEADS
        .iter()
        .zip(&allowed_matched)
        .filter(|((path, _, _), matched)| in_tree(path) && !**matched)
        .map(|((path, line, _), _)| format!("{path}:{line}"))
        .collect();

    assert!(
        failures.is_empty(),
        "existing .fab files must not keep a zero-start range head outside the allowlist; offenders:\n{}",
        failures.join("\n")
    );
    assert!(
        unused.is_empty(),
        "range-head allowlist entries matched nothing; update or remove them:\n{}",
        unused.join("\n")
    );
}

/// One-based source lines carrying an `ab`/`range` head followed by `0` and a
/// range glyph, read from the token stream so comments and locale-specific
/// spellings cannot pass or fail this guard by accident.
fn zero_start_head_lines(source: &str) -> Vec<u32> {
    let result = lex(source);
    let tokens = &result.tokens;
    let mut lines = Vec::new();
    let mut index = 0;
    while index < tokens.len() {
        let TokenKind::Ident(symbol) = tokens[index].kind else {
            index += 1;
            continue;
        };
        let word = result.interner.resolve(symbol);
        if word != "ab" && word != "range" {
            index += 1;
            continue;
        }
        let mut cursor = next_non_trivia(tokens, index + 1);
        if !matches!(cursor.map(|i| &tokens[i].kind), Some(TokenKind::Integer(0))) {
            index += 1;
            continue;
        }
        cursor = next_non_trivia(tokens, cursor.expect("integer token index") + 1);
        if matches!(
            cursor.map(|i| &tokens[i].kind),
            Some(TokenKind::DotDot | TokenKind::Ellipsis)
        ) {
            lines.push(line_of(source, tokens[index].span.start));
        }
        index += 1;
    }
    lines
}

/// Index of the next token that is not comment or newline trivia.
fn next_non_trivia(tokens: &[crate::Token], start: usize) -> Option<usize> {
    (start..tokens.len()).find(|&index| !tokens[index].kind.is_trivia())
}

/// Recursively collect `.fab` files below `dir`, excluding frozen acceptance
/// receipt snapshots. Fails closed: any directory that cannot be read, entry
/// that cannot be inspected, or file that cannot be classified is reported in
/// `errors` instead of being skipped, so an unreadable subtree can never let
/// the census pass over offenders it could not see.
fn collect_fab_files(root: &Path, dir: &Path, out: &mut Vec<PathBuf>, errors: &mut Vec<String>) {
    if is_frozen_acceptance_receipt(root, dir) {
        return;
    }
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) => {
            errors.push(format!("{}: {error}", dir.display()));
            return;
        }
    };
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                errors.push(format!("{}: {error}", dir.display()));
                continue;
            }
        };
        let path = entry.path();
        let file_type = match entry.file_type() {
            Ok(file_type) => file_type,
            Err(error) => {
                errors.push(format!("{}: {error}", path.display()));
                continue;
            }
        };
        if file_type.is_dir() {
            collect_fab_files(root, &path, out, errors);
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

/// Repo-relative, slash-separated path for comparing against census lists.
fn relative_path(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

#[test]
fn matcher_flags_every_zero_start_head_spelling() {
    assert_eq!(zero_start_head_lines("for range 0 ‥ 3 let i { }"), vec![1]);
    assert_eq!(zero_start_head_lines("itera ab 0‥m sit i { }"), vec![1]);
    assert_eq!(zero_start_head_lines("for range 0 … n let i { }"), vec![1]);
}

#[test]
fn matcher_flags_every_clause_of_a_product_head() {
    assert_eq!(
        zero_start_head_lines("itera ab 0‥m, ab 0‥n sit i, j { }"),
        vec![1, 1]
    );
    assert_eq!(
        zero_start_head_lines("for range 0‥m, range 0‥n let i, j { }"),
        vec![1, 1]
    );
}

#[test]
fn traversal_failures_are_reported_not_skipped() {
    // A directory that cannot be read (here: absent) must surface as an
    // error, never as a quiet short walk that the file-count minimum could
    // paper over.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let missing = root.join("corpus/range-word-census-missing-subtree");
    let mut files = Vec::new();
    let mut errors = Vec::new();
    collect_fab_files(&root, &missing, &mut files, &mut errors);
    assert!(
        !errors.is_empty(),
        "a directory that cannot be traversed must be reported, not skipped"
    );
    assert!(files.is_empty());
}

#[test]
fn unreadable_source_fails_census() {
    let root = std::env::temp_dir().join(format!("range-word-census-{}", std::process::id()));
    let dir = root.join("sample");
    fs::create_dir_all(&dir).expect("create census test directory");
    fs::write(dir.join("invalid.fab"), [0xff]).expect("write invalid UTF-8 source");
    let result = std::panic::catch_unwind(|| census_at_root(&root, "sample", 1, false));
    fs::remove_dir_all(&root).expect("remove census test directory");
    let panic = result.expect_err("an unreadable source must fail the census");
    let message = panic
        .downcast_ref::<String>()
        .expect("census panic message");
    assert!(
        message.contains("sample/invalid.fab: unreadable .fab file"),
        "{message}"
    );
}

#[test]
fn matcher_ignores_non_head_ranges_and_comments() {
    assert!(zero_start_head_lines("let v ← xs[0‥2]").is_empty());
    assert!(zero_start_head_lines("print reduce via sum from 0 ‥ 4 let i { }").is_empty());
    assert!(zero_start_head_lines("# for range 0 ‥ 3 let i { }").is_empty());
    assert!(zero_start_head_lines("for exclusive 3 let i { }").is_empty());
    assert!(zero_start_head_lines("itera ante 3 sit i { }").is_empty());
}
