//! Building blocks for checking trap literals against the English pack's Latin keys.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

fn pack_words(pack: &str) -> HashSet<String> {
    let mut words = HashSet::from(["itera".to_owned()]);
    let mut selected = false;
    for line in pack.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            selected = line == "[keywords]" || line == "[types]";
        } else if selected && !line.starts_with('#') {
            if let Some((key, _)) = line.split_once('=') {
                words.insert(key.trim().to_owned());
            }
        }
    }
    words
}

// Collect only source files; failing roots must never silently become empty scans.
fn production_sources(root: &Path, extensions: &[&str]) -> std::io::Result<Vec<PathBuf>> {
    fn visit(dir: &Path, extensions: &[&str], files: &mut Vec<PathBuf>) -> std::io::Result<()> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let file_type = entry.file_type()?;
            let path = entry.path();
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if file_type.is_dir() {
                if name != "tests" && name != "test" && name != "target" {
                    visit(&path, extensions, files)?;
                }
            } else if file_type.is_file()
                && !name.ends_with("_test.rs")
                && !name.ends_with("_test.go")
                && !name.ends_with(".test.ts")
                && !name.ends_with(".spec.ts")
                && path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| extensions.contains(&ext))
            {
                files.push(path);
            }
        }
        Ok(())
    }
    let mut files = Vec::new();
    visit(root, extensions, &mut files)?;
    if files.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("no source files in {}", root.display()),
        ));
    }
    files.sort();
    Ok(files)
}

#[test]
fn production_source_collection_excludes_tests_and_rejects_missing_roots() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let go = production_sources(&root.join("runtime/go"), &["go"]).unwrap();
    assert!(go.iter().any(|path| path.ends_with("trap.go")));
    assert!(
        go.iter()
            .all(|path| !path.to_string_lossy().ends_with("_test.go"))
    );
    let ts = production_sources(&root.join("runtime/typescript"), &["ts"]).unwrap();
    assert!(ts.iter().any(|path| path.ends_with("sermo.ts")));
    assert!(
        ts.iter()
            .all(|path| !path.to_string_lossy().ends_with(".test.ts"))
    );
    let c = production_sources(&root.join("runtime/c"), &["c", "h", "inc"]).unwrap();
    assert!(c.iter().any(|path| path.ends_with("faber_traps.inc")));
    assert!(
        c.iter()
            .all(|path| !path.components().any(|part| part.as_os_str() == "tests"))
    );
    for dir in [
        "runtime/rust/src",
        "crates/radix-hir-go/src",
        "crates/radix-mir-sexp/src",
    ] {
        let rust = production_sources(&root.join(dir), &["rs"]).unwrap();
        assert!(
            rust.iter()
                .all(|path| !path.to_string_lossy().ends_with("_test.rs"))
        );
        assert!(
            rust.iter()
                .all(|path| !path.components().any(|part| part.as_os_str() == "tests"))
        );
    }
    assert!(production_sources(&root.join("runtime/no-such-root"), &["rs"]).is_err());
    assert!(production_sources(&root.join("runtime/c"), &["no-such-extension"]).is_err());
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Language {
    Rust,
    Go,
    TypeScript,
}

#[derive(Clone)]
struct SourceChars<'a> {
    chars: std::iter::Peekable<std::str::Chars<'a>>,
    offset: usize,
}

impl SourceChars<'_> {
    fn peek(&mut self) -> Option<&char> {
        self.chars.peek()
    }
}

impl Iterator for SourceChars<'_> {
    type Item = char;

    fn next(&mut self) -> Option<char> {
        let ch = self.chars.next()?;
        self.offset += ch.len_utf8();
        Some(ch)
    }
}

// Extract literals and their byte offsets in the original source. This is not
// yet a complete lexer for every source language or emitter context.
fn quoted_literals(source: &str, language: Language) -> Vec<(usize, String)> {
    let mut chars = SourceChars {
        chars: source.chars().peekable(),
        offset: 0,
    };
    let mut literals = Vec::new();
    while let Some(ch) = chars.next() {
        let offset = chars.offset - ch.len_utf8();
        match ch {
            '/' if chars.peek() == Some(&'/') => {
                chars.next();
                for c in chars.by_ref() {
                    if c == '\n' {
                        break;
                    }
                }
            }
            '/' if chars.peek() == Some(&'*') => {
                chars.next();
                let mut depth = 1;
                while let Some(c) = chars.next() {
                    if c == '/' && chars.peek() == Some(&'*') {
                        chars.next();
                        depth += 1;
                    } else if c == '*' && chars.peek() == Some(&'/') {
                        chars.next();
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                }
            }
            'r' if language == Language::Rust
                && (chars.peek() == Some(&'"') || chars.peek() == Some(&'#')) =>
            {
                let mut probe = chars.clone();
                let mut hashes = 0;
                while probe.peek() == Some(&'#') {
                    probe.next();
                    hashes += 1;
                }
                if probe.next() == Some('"') {
                    chars = probe;
                    let mut literal = String::new();
                    while let Some(c) = chars.next() {
                        if c == '"' {
                            let mut end = chars.clone();
                            if (0..hashes).all(|_| end.next() == Some('#')) {
                                chars = end;
                                break;
                            }
                        }
                        literal.push(c);
                    }
                    literals.push((offset, literal));
                }
            }
            '\'' if language != Language::TypeScript => {
                // Consume a character literal, but not a Rust lifetime such as 'a.
                let mut probe = chars.clone();
                if let Some(c) = probe.next() {
                    if c == '\\' {
                        probe.next();
                    }
                    if probe.next() == Some('\'') {
                        chars = probe;
                    }
                }
            }
            '`' if language == Language::Go => {
                let mut literal = String::new();
                for c in chars.by_ref() {
                    if c == '`' {
                        break;
                    }
                    if c != '\r' {
                        literal.push(c);
                    }
                }
                literals.push((offset, literal));
            }
            quote if quote == '"' || (quote == '\'' && language == Language::TypeScript) => {
                let mut literal = String::new();
                while let Some(c) = chars.next() {
                    if c == quote {
                        break;
                    }
                    if c == '\\' {
                        if let Some(escaped) = chars.next() {
                            match escaped {
                                'n' => literal.push('\n'),
                                'r' => literal.push('\r'),
                                't' => literal.push('\t'),
                                '0' if language != Language::Go => literal.push('\0'),
                                '\\' | '\'' | '"' => literal.push(escaped),
                                '0'..='7' if language == Language::Go => {
                                    let mut digits = String::from(escaped);
                                    digits.extend(chars.by_ref().take(2));
                                    if let Ok(value) = u8::from_str_radix(&digits, 8) {
                                        literal.push(char::from(value));
                                    }
                                }
                                'x' => {
                                    let digits: String = chars.by_ref().take(2).collect();
                                    if let Ok(value) = u8::from_str_radix(&digits, 16) {
                                        literal.push(char::from(value));
                                    }
                                }
                                'u' if chars.peek() == Some(&'{') => {
                                    chars.next();
                                    let digits: String = chars
                                        .by_ref()
                                        .take_while(|&c| c != '}')
                                        .filter(|&c| c != '_')
                                        .collect();
                                    if let Some(value) = u32::from_str_radix(&digits, 16)
                                        .ok()
                                        .and_then(char::from_u32)
                                    {
                                        literal.push(value);
                                    }
                                }
                                'u' | 'U' if language != Language::Rust => {
                                    let count = if escaped == 'U' { 8 } else { 4 };
                                    let digits: String = chars.by_ref().take(count).collect();
                                    if let Some(value) = u32::from_str_radix(&digits, 16)
                                        .ok()
                                        .and_then(char::from_u32)
                                    {
                                        literal.push(value);
                                    }
                                }
                                '\r' if chars.peek() == Some(&'\n') => {
                                    chars.next();
                                    while language == Language::Rust
                                        && chars.peek().is_some_and(|c| c.is_ascii_whitespace())
                                    {
                                        chars.next();
                                    }
                                }
                                '\n' => {
                                    while language == Language::Rust
                                        && chars.peek().is_some_and(|c| c.is_ascii_whitespace())
                                    {
                                        chars.next();
                                    }
                                }
                                _ => literal.push(escaped),
                            }
                        }
                    } else {
                        literal.push(c);
                    }
                }
                literals.push((offset, literal));
            }
            _ => {}
        }
    }
    literals
}

// The allowed spellings are matched as whole tokens; they must never hide a
// different forbidden word elsewhere in the same literal.
fn literal_violations(literal: &str, words: &HashSet<String>) -> Vec<String> {
    const ALLOWED: &[&str] = &["ascii", "inf", "decimal", "d64"];
    let is_word = |c: char| c == '_' || c.is_alphanumeric();
    let mut hits = Vec::new();
    let mut offset = 0;
    while offset < literal.len() {
        let rest = &literal[offset..];
        let c = rest.chars().next().unwrap();
        if !is_word(c) {
            offset += c.len_utf8();
            continue;
        }
        if let Some(tail) = rest.strip_prefix("list<b8>") {
            if !tail.chars().next().is_some_and(is_word) {
                offset += "list<b8>".len();
                continue;
            }
        }
        let end = rest.find(|c: char| !is_word(c)).unwrap_or(rest.len());
        let word = &rest[..end];
        if words.contains(word) && !ALLOWED.contains(&word) {
            hits.push(word.to_owned());
        }
        offset += end;
    }
    hits
}

fn violations(source: &str, words: &HashSet<String>) -> Vec<String> {
    quoted_literals(source, Language::Rust)
        .into_iter()
        .flat_map(|(_, literal)| literal_violations(&literal, words))
        .collect()
}

#[test]
fn allowed_tokens_do_not_hide_other_violations() {
    let words = [
        "ascii", "inf", "decimal", "d64", "list", "b8", "numerus", "itera",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    assert_eq!(
        literal_violations("ascii numerus list<b8> inf itera decimal d64", &words),
        ["numerus", "itera"]
    );
    assert!(literal_violations("ascii inf decimal d64", &words).is_empty());
    assert_eq!(literal_violations("list<b8>suffix", &words), ["list", "b8"]);
    assert_eq!(
        literal_violations("numerus numerus", &words),
        ["numerus", "numerus"]
    );
}

// Exception inventories compare multiplicities, not just membership: adding a
// duplicate must be reviewed just as removing an obsolete exception must be.
fn exception_count_mismatches<'a>(
    expected: impl IntoIterator<Item = (&'a str, &'a str, &'a str)>,
    actual: impl IntoIterator<Item = (&'a str, &'a str, &'a str)>,
) -> Vec<(&'a str, &'a str, &'a str)> {
    let mut counts = HashMap::new();
    for key in expected {
        *counts.entry(key).or_insert(0_i64) += 1;
    }
    for key in actual {
        *counts.entry(key).or_insert(0_i64) -= 1;
    }
    let mut mismatches: Vec<_> = counts
        .into_iter()
        .filter_map(|(key, count)| (count != 0).then_some(key))
        .collect();
    mismatches.sort_unstable();
    mismatches
}

#[test]
fn exceptions_are_exact_and_occurrence_counted() {
    let entry = ("runtime/a", "identifier numerus", "numerus");
    let other_literal = ("runtime/a", "numerus overflow", "numerus");
    let other_file = ("runtime/b", "identifier numerus", "numerus");
    assert!(exception_count_mismatches([entry, entry], [entry, entry]).is_empty());
    assert_eq!(exception_count_mismatches([entry], [entry, entry]), [entry]);
    assert_eq!(exception_count_mismatches([entry, entry], [entry]), [entry]);
    assert_eq!(
        exception_count_mismatches([], [other_literal]),
        [other_literal]
    );
    assert_eq!(exception_count_mismatches([], [other_file]), [other_file]);
}

#[test]
fn planted_trap_literal_is_detected() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = fs::read_to_string(root.join("locale/en/pack.toml")).unwrap();
    let words = pack_words(&pack);
    assert!(words.contains("numerus") && words.contains("genus") && words.contains("itera"));
    assert!(!words.contains("sqrt")); // Intrinsics are a separate table.
    let source = r#"// faberFail("genus")
faberFail("numerus overflow"); /* "itera" */
faberFail("numerus_suffix overflow");"#;
    assert_eq!(violations(source, &words), ["numerus"]);
    let raw = r##"let quote = '"'; let lifetime: &'a str = r#"itera overflow"#;"##;
    assert_eq!(violations(raw, &words), ["itera"]);
    let escaped = r#"faberFail("\x6eumerus overflow"); faberFail("\u{69}tera failed");"#;
    assert_eq!(violations(escaped, &words), ["numerus", "itera"]);
    let continuation = "faberFail(\"num\\\n    erus overflow\");";
    assert_eq!(violations(continuation, &words), ["numerus"]);
    let crlf = "faberFail(\"num\\\r\n  erus overflow\");";
    assert_eq!(violations(crlf, &words), ["numerus"]);
    let separated = r#"faberFail("num\nerus overflow");"#;
    assert!(violations(separated, &words).is_empty());
    let raw_escape = r##"faberFail(r#"\x6eumerus overflow"#);"##;
    assert!(violations(raw_escape, &words).is_empty());
}

#[test]
fn literal_positions_survive_escaped_newlines() {
    let source = "faberFail(\"num\\\n  erus\");\nfaberFail(\"itera\");";
    let literals = quoted_literals(source, Language::Rust);
    assert_eq!(literals[0], (source.find('"').unwrap(), "numerus".into()));
    assert_eq!(
        literals[1],
        (source.rfind("\"itera").unwrap(), "itera".into())
    );
}

#[test]
fn go_and_typescript_escaped_literals() {
    let go =
        r#"faberFail("\u006eumerus"); faberFail(`itera`); faberFail("\156umerus"); // "genus""#;
    let literals = quoted_literals(go, Language::Go);
    assert_eq!(
        literals
            .iter()
            .map(|(_, text)| text.as_str())
            .collect::<Vec<_>>(),
        ["numerus", "itera", "numerus"]
    );
    let ts = r#"throw new Error('\u006eumerus'); throw new Error("\x69tera");"#;
    let literals = quoted_literals(ts, Language::TypeScript);
    assert_eq!(
        literals
            .iter()
            .map(|(_, text)| text.as_str())
            .collect::<Vec<_>>(),
        ["numerus", "itera"]
    );
}
