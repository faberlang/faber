//! Building blocks for checking trap literals against the English pack's Latin keys.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    radix_hygiene::workspace_root().expect("locate the workspace for the ratchet")
}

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
// A file root is scanned on its own, still subject to the same guards.
fn production_sources(root: &Path, extensions: &[&str]) -> std::io::Result<Vec<PathBuf>> {
    if root.is_file() {
        let extension = root
            .extension()
            .and_then(|ext| ext.to_str())
            .ok_or_else(|| missing_root_error(root))?;
        if !extensions.contains(&extension) {
            return Err(missing_root_error(root));
        }
        return Ok(vec![root.to_path_buf()]);
    }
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
        return Err(missing_root_error(root));
    }
    files.sort();
    Ok(files)
}

fn missing_root_error(root: &Path) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::NotFound,
        format!("no source files in {}", root.display()),
    )
}

#[test]
fn production_source_collection_excludes_tests_and_rejects_missing_roots() {
    let root = workspace_root();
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

#[derive(Default)]
struct Extracted {
    literals: Vec<(usize, String)>,
    template_prose: Vec<(usize, String)>,
}

// Extract literals and their byte offsets in the original source. This is not
// yet a complete lexer for every source language or emitter context.
fn quoted_literals(source: &str, language: Language) -> Vec<(usize, String)> {
    scan_source(source, language).literals
}

// Extract the prose segments of TypeScript template literals, outside their
// `${...}` interpolations. Interpolation expressions are scanned as source, so
// their quoted literals land in `quoted_literals` and a nested template's prose
// is collected here at any depth.
fn template_prose(source: &str) -> Vec<(usize, String)> {
    scan_source(source, Language::TypeScript).template_prose
}

fn scan_source(source: &str, language: Language) -> Extracted {
    let mut chars = SourceChars {
        chars: source.chars().peekable(),
        offset: 0,
    };
    let mut out = Extracted::default();
    while let Some(ch) = chars.next() {
        let offset = chars.offset - ch.len_utf8();
        match ch {
            '/' if chars.peek() == Some(&'/') => skip_line_comment(&mut chars),
            '/' if chars.peek() == Some(&'*') => skip_block_comment(&mut chars),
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
                    out.literals.push((offset, literal));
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
                out.literals.push((offset, literal));
            }
            '`' if language == Language::TypeScript => scan_template(&mut chars, &mut out),
            quote if quote == '"' || (quote == '\'' && language == Language::TypeScript) => {
                scan_quoted(&mut chars, quote, offset, language, &mut out);
            }
            _ => {}
        }
    }
    out
}

fn skip_line_comment(chars: &mut SourceChars<'_>) {
    chars.next();
    for c in chars.by_ref() {
        if c == '\n' {
            break;
        }
    }
}

fn skip_block_comment(chars: &mut SourceChars<'_>) {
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

fn decode_escape(
    literal: &mut String,
    escaped: char,
    chars: &mut SourceChars<'_>,
    language: Language,
) {
    match escaped {
        'n' => literal.push('\n'),
        'r' => literal.push('\r'),
        't' => literal.push('\t'),
        '0' if language != Language::Go => literal.push('\0'),
        '\\' | '\'' | '"' | '`' | '$' => literal.push(escaped),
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

fn scan_quoted(
    chars: &mut SourceChars<'_>,
    quote: char,
    offset: usize,
    language: Language,
    out: &mut Extracted,
) {
    let mut literal = String::new();
    while let Some(c) = chars.next() {
        if c == quote {
            break;
        }
        if c == '\\' {
            if let Some(escaped) = chars.next() {
                decode_escape(&mut literal, escaped, chars, language);
            }
        } else {
            literal.push(c);
        }
    }
    out.literals.push((offset, literal));
}

fn scan_template(chars: &mut SourceChars<'_>, out: &mut Extracted) {
    let mut prose = String::new();
    let mut prose_offset = chars.offset;
    while let Some(ch) = chars.next() {
        match ch {
            '`' => break,
            '\\' => {
                if let Some(escaped) = chars.next() {
                    decode_escape(&mut prose, escaped, chars, Language::TypeScript);
                }
            }
            '$' if chars.peek() == Some(&'{') => {
                chars.next();
                if !prose.is_empty() {
                    out.template_prose
                        .push((prose_offset, std::mem::take(&mut prose)));
                }
                scan_interpolation(chars, out);
                prose_offset = chars.offset;
            }
            _ => prose.push(ch),
        }
    }
    if !prose.is_empty() {
        out.template_prose.push((prose_offset, prose));
    }
}

// A slash starts a regexp only where an expression can begin. In particular,
// keywords following a dot are property names, not expression prefixes.
fn scan_interpolation(chars: &mut SourceChars<'_>, out: &mut Extracted) {
    let mut depth = 0usize;
    let mut expression_start = true;
    let mut property = false;
    while let Some(ch) = chars.next() {
        let offset = chars.offset - ch.len_utf8();
        match ch {
            c if c.is_whitespace() => {}
            '/' if chars.peek() == Some(&'/') => skip_line_comment(chars),
            '/' if chars.peek() == Some(&'*') => skip_block_comment(chars),
            '/' if expression_start => {
                let mut class = false;
                while let Some(c) = chars.next() {
                    match c {
                        '\\' => {
                            chars.next();
                        }
                        '[' => class = true,
                        ']' => class = false,
                        '/' if !class => break,
                        '\n' | '\r' => break,
                        _ => {}
                    }
                }
                while chars.peek().is_some_and(|c| c.is_ascii_alphabetic()) {
                    chars.next();
                }
                expression_start = false;
                property = false;
            }
            '{' => {
                depth += 1;
                expression_start = true;
                property = false;
            }
            '}' if depth == 0 => return,
            '}' => {
                depth -= 1;
                expression_start = false;
                property = false;
            }
            '`' => {
                scan_template(chars, out);
                expression_start = false;
                property = false;
            }
            '"' | '\'' => {
                scan_quoted(chars, ch, offset, Language::TypeScript, out);
                expression_start = false;
                property = false;
            }
            c if c.is_ascii_alphabetic() || c == '_' || c == '$' => {
                let mut word = String::from(c);
                while chars
                    .peek()
                    .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '$')
                {
                    word.push(chars.next().unwrap());
                }
                expression_start = !property
                    && matches!(
                        word.as_str(),
                        "return"
                            | "throw"
                            | "case"
                            | "delete"
                            | "void"
                            | "typeof"
                            | "instanceof"
                            | "in"
                            | "of"
                            | "yield"
                            | "await"
                            | "new"
                    );
                property = false;
            }
            c if c.is_ascii_digit() => {
                while chars
                    .peek()
                    .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '.')
                {
                    chars.next();
                }
                expression_start = false;
                property = false;
            }
            '.' => {
                property = true;
                expression_start = false;
            }
            '+' | '-' if chars.peek() == Some(&ch) => {
                // Prefix operators still expect an operand; postfix operators do not.
                chars.next();
                property = false;
            }
            ')' | ']' => {
                expression_start = false;
                property = false;
            }
            _ => {
                expression_start = true;
                property = false;
            }
        }
    }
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

// Mapping inputs and the caller inventory are canonical Latin, not emitted text.
// Scan everything else in the module, including literals produced by functions.
fn contract_text_violations(source: &str, words: &HashSet<String>) -> Vec<String> {
    let mut text = source.to_owned();
    for declaration in ["pub fn type_word(", "pub const CALLER_LABELS:"] {
        if let Some(start) = text.find(declaration) {
            let end = if declaration.starts_with("pub fn") {
                let open = start + text[start..].find('{').expect("type_word body missing");
                let chars: Vec<_> = text.char_indices().collect();
                balanced_end(&chars, open, Language::Rust).expect("unclosed type_word body")
            } else {
                start + text[start..].find(';').expect("unclosed caller labels") + 1
            };
            if declaration.starts_with("pub fn") {
                // Exclude only quoted match patterns, not their outputs or other literals.
                let mut body = text[start..end].to_owned();
                let patterns: Vec<_> = quoted_literals(&body, Language::Rust)
                    .into_iter()
                    .filter_map(|(offset, literal)| {
                        let raw = format!("\"{literal}\"");
                        let tail = body.get(offset..)?.strip_prefix(&raw)?;
                        tail.trim_start()
                            .starts_with("=>")
                            .then_some((offset, raw.len()))
                    })
                    .collect();
                for (offset, len) in patterns.into_iter().rev() {
                    body.replace_range(offset..offset + len, " ");
                }
                text.replace_range(start..end, &body);
            } else {
                text.replace_range(start..end, " ");
            }
        }
    }
    violations(&text, words)
}

#[test]
fn contract_trap_text_is_english() {
    let root = workspace_root();
    let mut words = pack_words(&fs::read_to_string(root.join("locale/en/pack.toml")).unwrap());
    // Pack keys also contain ordinary English words, such as "in" and "be".
    words.retain(|word| {
        matches!(
            word.as_str(),
            "numerus"
                | "fractus"
                | "textus"
                | "bivalens"
                | "instans"
                | "littera"
                | "valor"
                | "lista"
                | "tabula"
                | "genus"
                | "nihil"
                | "sermo"
                | "verba"
                | "paginae"
                | "conversio"
                | "potentia"
                | "itera"
        )
    });
    let source =
        fs::read_to_string(root.join("crates/radix-runtime-contract/src/trap.rs")).unwrap();
    let text = source
        .split_once("pub mod text {")
        .unwrap()
        .1
        .split_once("\n}\n")
        .unwrap()
        .0;
    let hits = contract_text_violations(text, &words);
    assert!(hits.is_empty(), "Latin words in contract text: {hits:?}");
}

// Snake-case identifiers are not prose. This module contains only trap text and
// canonical type-word inputs; neither needs an underscore in a string literal.
fn contract_snake_case_literals(source: &str) -> Vec<String> {
    quoted_literals(source, Language::Rust)
        .into_iter()
        .map(|(_, literal)| literal)
        .filter(|literal| {
            let mut in_placeholder = false;
            literal.chars().any(|ch| match ch {
                '{' => {
                    in_placeholder = true;
                    false
                }
                '}' => {
                    in_placeholder = false;
                    false
                }
                '_' => !in_placeholder,
                _ => false,
            })
        })
        .collect()
}

#[test]
fn contract_text_has_no_snake_case_prose() {
    let source =
        fs::read_to_string(workspace_root().join("crates/radix-runtime-contract/src/trap.rs"))
            .unwrap();
    let text = source
        .split_once("pub mod text {")
        .unwrap()
        .1
        .split_once("\n}\n")
        .unwrap()
        .0;
    assert_eq!(contract_snake_case_literals(text), Vec::<String>::new());
    assert_eq!(
        contract_snake_case_literals(r#"pub fn bad() { format!("ascii_pack_width_overflow") }"#),
        ["ascii_pack_width_overflow"]
    );
    assert!(
        contract_snake_case_literals(
            r#"pub fn good() { format!("ascii packing exceeds the available width") }"#
        )
        .is_empty()
    );
}

#[test]
fn contract_text_scan_covers_functions_but_not_mapping_inputs() {
    let words = HashSet::from(["numerus".to_owned(), "itera".to_owned()]);
    let source = r#"
        pub fn type_word(label: &str) -> &str { match label { "numerus" => "integer", other => other } }
        pub const CALLER_LABELS: &[&str] = &["numerus"];
        pub const GOOD: &str = "integer overflow";
        pub fn bad() -> String { format!("itera failed") }
        // "numerus overflow" is not emitted.
    "#;
    assert_eq!(contract_text_violations(source, &words), ["itera"]);
    let bad_output = "pub fn type_word(label: &str) -> &str { match label { \"numerus\" => \"numerus\", _ => label } }";
    assert_eq!(contract_text_violations(bad_output, &words), ["numerus"]);
}

// These Swift refusals are surfaced by the package diagnostic adapter. Select
// the symbolic-capacity family without treating source-language identifiers as prose.
fn swift_symbolic_capacity_violations(source: &str, words: &HashSet<String>) -> Vec<String> {
    quoted_literals(source, Language::Rust)
        .into_iter()
        .filter(|(_, literal)| {
            literal.contains("with a symbolic capacity is not supported in the Swift backend")
        })
        .flat_map(|(_, literal)| literal_violations(&literal, words))
        .collect()
}

#[test]
fn swift_symbolic_capacity_diagnostics_are_english() {
    let source =
        fs::read_to_string(workspace_root().join("crates/radix-hir-swift/src/expr/control.rs"))
            .unwrap();
    let words = HashSet::from(["lista".to_owned()]);
    assert!(swift_symbolic_capacity_violations(&source, &words).is_empty());
    let planted = r#"CodegenError::not_yet("a bounded lista conversion with a symbolic capacity is not supported in the Swift backend", args)"#;
    assert_eq!(
        swift_symbolic_capacity_violations(planted, &words),
        ["lista"]
    );
    let english = planted.replace("lista", "list");
    assert!(swift_symbolic_capacity_violations(&english, &words).is_empty());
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
    let root = workspace_root();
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

#[test]
fn typescript_template_prose_and_interpolation_literals() {
    let source = r#"throw new Error(`channel materialization terminal error: ${String(data)}`);
throw new Error(`route ${route === "processus:exi" ? `inner ${ "numerus" }` : 'itera'} tail`);"#;
    let prose = template_prose(source);
    assert_eq!(
        prose
            .iter()
            .map(|(_, text)| text.as_str())
            .collect::<Vec<_>>(),
        [
            "channel materialization terminal error: ",
            "route ",
            "inner ",
            " tail",
        ]
    );
    assert_eq!(
        prose[0].0,
        source.find("channel materialization").unwrap(),
        "template prose offsets point at the prose, not the opening backtick"
    );
    assert_eq!(
        quoted_literals(source, Language::TypeScript)
            .iter()
            .map(|(_, text)| text.as_str())
            .collect::<Vec<_>>(),
        ["processus:exi", "numerus", "itera"]
    );
}

#[test]
fn typescript_template_escapes_and_nested_expressions() {
    let source = r#"const a = `price \` ${ { key: "genus" } } \${literal} \u006eumerus`;"#;
    let prose = template_prose(source);
    assert_eq!(
        prose
            .iter()
            .map(|(_, text)| text.as_str())
            .collect::<Vec<_>>(),
        ["price ` ", " ${literal} numerus"]
    );
    assert_eq!(
        quoted_literals(source, Language::TypeScript)
            .iter()
            .map(|(_, text)| text.as_str())
            .collect::<Vec<_>>(),
        ["genus"]
    );
}

#[test]
fn typescript_template_prose_is_not_a_quoted_literal() {
    let source =
        "throw new Error(`numerus overflow`); const b = `${a ? \"itera\" : `genus ${c}`}`;";
    assert_eq!(
        template_prose(source)
            .iter()
            .map(|(_, text)| text.as_str())
            .collect::<Vec<_>>(),
        ["numerus overflow", "genus "]
    );
    assert_eq!(
        quoted_literals(source, Language::TypeScript)
            .iter()
            .map(|(_, text)| text.as_str())
            .collect::<Vec<_>>(),
        ["itera"]
    );
}

#[test]
fn typescript_runtime_messages_are_english() {
    let root = workspace_root();
    let pack = fs::read_to_string(root.join("locale/en/pack.toml")).unwrap();
    let mut words = pack_words(&pack);
    // `route` is an English identity key, not Latin runtime prose.
    words.remove("route");
    let sermo = fs::read_to_string(root.join("runtime/typescript/sermo.ts")).unwrap();
    let sermo_literals: Vec<String> = quoted_literals(&sermo, Language::TypeScript)
        .into_iter()
        .map(|(_, text)| text)
        .collect();
    for expected in [
        "send half-stream is closed",
        "channel materialization terminal error",
        "channel materialization cancelled",
        "channel text materialization requires item frames",
        "channel integer materialization requires one item frame",
        "channel integer materialization failed",
        "text to integer conversion failed",
        "text to integer conversion out of range",
        "float to integer conversion out of range",
        "integer conversion out of range",
        "channel boolean materialization requires one item frame",
        "channel instant materialization requires one item frame",
        "channel list materialization requires item frames",
        "inbound request frame is invalid",
        "processus:exi code must be an integer",
        "processus:exi",
        "runtime:echo",
        "cuda:",
        "gpu:",
    ] {
        assert!(
            sermo_literals.iter().any(|text| text == expected),
            "sermo.ts no longer extracts {expected:?}"
        );
    }
    let sermo_prose: Vec<String> = template_prose(&sermo)
        .into_iter()
        .map(|(_, text)| text)
        .collect();
    for expected in [
        "channel materialization terminal error: ",
        "unsupported TypeScript channel route: ",
        "TypeScript cannot synchronously read async handler route ",
    ] {
        assert!(
            sermo_prose.iter().any(|text| text == expected),
            "sermo.ts no longer extracts template prose {expected:?}"
        );
    }
    for text in &sermo_prose {
        assert!(
            literal_violations(text, &words).is_empty(),
            "sermo.ts template prose is not English: {text:?}"
        );
    }

    let instans = fs::read_to_string(root.join("runtime/typescript/instans.ts")).unwrap();
    let instans_literals: Vec<String> = quoted_literals(&instans, Language::TypeScript)
        .into_iter()
        .map(|(_, text)| text)
        .collect();
    for expected in [
        "instant conversion failed",
        "integer to instant conversion out of range",
    ] {
        assert!(
            instans_literals.iter().any(|text| text == expected),
            "instans.ts no longer extracts {expected:?}"
        );
    }

    let fs_routes = fs::read_to_string(root.join("runtime/typescript/leaf/fs.ts")).unwrap();
    let fs_literals: Vec<String> = quoted_literals(&fs_routes, Language::TypeScript)
        .into_iter()
        .map(|(_, text)| text)
        .collect();
    assert!(
        fs_literals.iter().any(|text| text == "solum:lege"),
        "the solum:lege route identifier must stay spelled as the route"
    );

    // Latin display tokens are intentional la-mode output, not runtime prose.
    let display = fs::read_to_string(root.join("runtime/typescript/display.ts")).unwrap();
    assert!(
        display.contains(r#"true_: "verum", false_: "falsum", none: "nihil""#),
        "display.ts LatinTokens must stay intact"
    );
    let go_display = fs::read_to_string(root.join("runtime/go/rt.go")).unwrap();
    assert!(
        go_display.contains(r#"DisplayTokens{True: "verum", False: "falsum", None: "nihil"}"#),
        "rt.go LatinTokens must stay intact"
    );
}

#[test]
fn typescript_interpolation_regex_and_property_division() {
    let source = r#"`before ${obj.return / 2} after ${/"/.test(x) ? "numerus" : "ok"} end`"#;
    let prose = template_prose(source);
    assert_eq!(
        prose.iter().map(|(_, s)| s.as_str()).collect::<Vec<_>>(),
        ["before ", " after ", " end"]
    );
    let literals = quoted_literals(source, Language::TypeScript);
    assert_eq!(
        literals.iter().map(|(_, s)| s.as_str()).collect::<Vec<_>>(),
        ["numerus", "ok"]
    );
    let source = r#"`${/[\/"}]/.test(x) ? "itera" : "ok"}`"#;
    assert_eq!(
        quoted_literals(source, Language::TypeScript)
            .iter()
            .map(|(_, s)| s.as_str())
            .collect::<Vec<_>>(),
        ["itera", "ok"]
    );
}

#[test]
fn typescript_interpolation_postfix_division_preserves_following_literals() {
    for source in [
        r#"`${count++ / 2} ${"numerus"} tail`"#,
        r#"`${count-- / 2} ${"numerus"} tail`"#,
        r#"`${++count / 2} ${"numerus"} tail`"#,
        r#"`${count + /"/.test(x)} ${"numerus"} tail`"#,
    ] {
        assert_eq!(
            quoted_literals(source, Language::TypeScript)
                .iter()
                .map(|(_, s)| s.as_str())
                .collect::<Vec<_>>(),
            ["numerus"],
            "{source}"
        );
        assert_eq!(
            template_prose(source).last().unwrap().1,
            " tail",
            "{source}"
        );
    }
}

// ---------------------------------------------------------------------------
// Production gate: trap and runtime literals carry no la spellings.

fn pack_table(pack: &str, wanted: &str) -> Vec<(String, String)> {
    let mut rows = Vec::new();
    let mut selected = false;
    for line in pack.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            selected = line == wanted;
        } else if selected && !line.is_empty() && !line.starts_with('#') {
            if let Some((key, value)) = line.split_once('=') {
                rows.push((
                    key.trim().to_owned(),
                    value.trim().trim_matches('"').to_owned(),
                ));
            }
        }
    }
    rows
}

// Type and keyword rows whose la key already is the English word (`tensor`,
// `ascii`, `json`, `own`, `copy`, ...) name the same thing in both locales,
// so a trap or runtime message may spell them exactly like this wherever it
// appears. They are never scanned.
fn same_in_both_locales(pack: &str) -> HashSet<String> {
    pack_table(pack, "[keywords]")
        .into_iter()
        .chain(pack_table(pack, "[types]"))
        .filter(|(key, value)| key == value)
        .map(|(key, _)| key)
        .collect()
}

// Latin keywords whose spellings collide with ordinary English function
// words: ergo=then, de=ref, ex=from, in=mut, ut=as, ante=exclusive,
// inter=between, per=step, ab=range, ratio=record, non=not (the English
// negative prefix in "non-negative", "non-finite"). Outside a trap call they
// are almost always English prose ("not supported in the Swift backend");
// inside a trap call's arguments every word is trap text, so they are
// enforced there and nowhere else.
const FUNCTION_COLLISIONS: &[&str] = &[
    "in", "per", "de", "ex", "ut", "ab", "ante", "inter", "ergo", "ratio", "non",
];

fn core_words(pack: &str) -> HashSet<String> {
    let mut words = pack_words(pack);
    words.extend(
        pack_table(pack, "[intrinsics]")
            .into_iter()
            .filter(|(key, value)| key != value && key != "cursor" && key != "divide")
            .map(|(key, _)| key),
    );
    for word in FUNCTION_COLLISIONS {
        words.remove(*word);
    }
    for word in same_in_both_locales(pack) {
        words.remove(&word);
    }
    words
}

// Callee shapes whose arguments are trap text in every backend, named with
// the paren that opens the argument list. `(error ` is the s-expression trap
// form; its paren is the first character of the match. The second block
// covers the emitter crates: the Rust-level helpers whose string arguments
// become generated-code trap calls (`trap_form::fail`, `c_trap_lit`,
// `conversion_fail`) and the generated-code raise shapes the templates spell
// (`FaberTrap`, `__faberRaise`, `faber_fail`).
const PAREN_TRAP_CALLEES: &[&str] = &[
    "TrapFail(",
    "TrapFailWith(",
    "trap::fail(",
    "fail_with(",
    "faberFail(",
    "raise(",
    "faber_trap(",
    "trap(",
    "trap_if(",
    "write_failure(",
    "generate_valor_failure(",
    "generate_conversion_failure_result(",
    "raise FaberError(",
    "(error ",
    "FaberTrap(",
    "__faberRaise(",
    "faber_fail(",
    "c_trap(",
    "c_trap_lit(",
    "c_abort(",
    "c_abort_lit(",
    "trap_form::fail(",
    "trap_form::fail_raw(",
    "trap_form::conversion_fail(",
    "TrapKind::Other(",
    "raise_conversion(",
    "trap_form::abort(",
    "trap_form::abort_raw(",
    "generate_bounded_bridge_conversion(",
    "write_closed_result_conversion_outcome(",
    "write_option_conversion_outcome(",
    "write_result_conversion_outcome_at(",
];

// The s-expression trap prefix. It appears inside decoded string literals,
// where its range runs to the end of the line.
const MARKER_TRAP_CALLEES: &[&str] = &["faber-trap "];

// The bounded bridge helper of the Rust emitter: its `failure_message`
// argument becomes the generated trap call's text, so its arguments are trap
// context like the other emitter helpers. A planted regression test covers
// it (see `planted_bounded_bridge_failure_message_is_enforced`).

// Byte ranges of trap-callee arguments in `source`, plus (recursively, one
// level per nested literal) the ranges inside decoded literal and template
// prose contents, where emitters embed foreign trap calls.
fn trap_ranges(source: &str, language: Language) -> Vec<(usize, usize)> {
    raw_trap_ranges(source, language, 0)
}

fn raw_trap_ranges(source: &str, language: Language, depth: usize) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    if depth > 3 {
        return ranges;
    }
    let chars: Vec<(usize, char)> = source.char_indices().collect();
    let mut index = 0;
    while index < chars.len() {
        let (offset, ch) = chars[index];
        if ch == '/' && chars.get(index + 1).is_some_and(|&(_, c)| c == '/') {
            index = skip_line_comment_index(&chars, index);
            continue;
        }
        if ch == '/' && chars.get(index + 1).is_some_and(|&(_, c)| c == '*') {
            index = skip_block_comment_index(&chars, index);
            continue;
        }
        if is_quote_char(ch, language) {
            let (next, content, content_start) = skip_literal(&chars, index, language);
            for (start, end) in raw_trap_ranges(&content, language, depth + 1) {
                ranges.push((content_start + start, content_start + end));
            }
            index = next;
            continue;
        }
        if language == Language::Rust && ch == 'r' {
            if let Some(next) = skip_raw_string(&chars, index) {
                index = next;
                continue;
            }
        }
        let rest = &source[offset..];
        let mut matched = false;
        // Racket permits whitespace, including newlines, after the callee.
        if let Some(after) = rest.strip_prefix("(faber-trap") {
            if after.starts_with(char::is_whitespace) {
                let end = balanced_end(&chars, offset, language).unwrap_or(source.len());
                ranges.push((offset, end));
                index = char_index_at(&chars, end);
                continue;
            }
        }
        for callee in PAREN_TRAP_CALLEES {
            if rest.starts_with(callee) {
                let open = if callee.starts_with('(') {
                    offset
                } else {
                    offset + callee.len() - 1
                };
                let end = balanced_end(&chars, open, language).unwrap_or(source.len());
                ranges.push((offset, end));
                index = char_index_at(&chars, end);
                matched = true;
                break;
            }
        }
        if matched {
            continue;
        }
        for marker in MARKER_TRAP_CALLEES {
            if rest.starts_with(marker) {
                let end = source[offset..]
                    .find('\n')
                    .map(|at| offset + at)
                    .unwrap_or(source.len());
                ranges.push((offset, end));
                break;
            }
        }
        index += 1;
    }
    ranges
}

fn is_quote_char(ch: char, language: Language) -> bool {
    match language {
        Language::TypeScript => ch == '"' || ch == '\'' || ch == '`',
        Language::Go => ch == '"' || ch == '`',
        Language::Rust => ch == '"' || ch == '\'',
    }
}

// Skip one quoted literal starting at `index`; returns the index just past
// the closing quote, the decoded-content slice, and its byte start. Rust
// character literals are skipped without recursion: they cannot carry words.
fn skip_literal(
    chars: &[(usize, char)],
    index: usize,
    language: Language,
) -> (usize, String, usize) {
    let quote = chars[index].1;
    let start = chars[index].0;
    let mut content = String::new();
    let mut walk = index + 1;
    if quote == '`' && language == Language::Go {
        while walk < chars.len() && chars[walk].1 != '`' {
            content.push(chars[walk].1);
            walk += 1;
        }
        return (walk + 1, content, start + 1);
    }
    if quote == '`' && language == Language::TypeScript {
        // Templates may nest backticks inside interpolations; the nested
        // prose is still covered because every quoted segment recursed into
        // here closes at some backtick, and the raw walk only needs to resync.
        while walk < chars.len() {
            let ch = chars[walk].1;
            if ch == '\\' {
                walk += 2;
                continue;
            }
            if ch == '`' {
                break;
            }
            content.push(ch);
            walk += 1;
        }
        return (walk + 1, content, start + 1);
    }
    if quote == '\''
        && language == Language::Rust
        && chars
            .get(index + 1)
            .is_some_and(|&(_, c)| c.is_ascii_alphabetic() || c == '_')
        && chars.get(index + 2).is_none_or(|&(_, c)| c != '\'')
    {
        // A lifetime such as 'a, not a closed character literal like 'x'.
        return (index + 2, content, start + 1);
    }
    while walk < chars.len() {
        let ch = chars[walk].1;
        if ch == '\\' {
            walk += 2;
            continue;
        }
        if ch == quote {
            break;
        }
        content.push(ch);
        walk += 1;
    }
    (walk + 1, content, start + 1)
}

fn skip_raw_string(chars: &[(usize, char)], index: usize) -> Option<usize> {
    let mut probe = index + 1;
    let mut hashes = 0;
    while chars.get(probe).is_some_and(|&(_, c)| c == '#') {
        probe += 1;
        hashes += 1;
    }
    if chars.get(probe).is_none_or(|&(_, c)| c != '"') {
        return None;
    }
    probe += 1;
    while probe < chars.len() {
        if chars[probe].1 == '"' {
            let mut end = probe + 1;
            let mut closed = true;
            for _ in 0..hashes {
                if chars.get(end).is_none_or(|&(_, c)| c != '#') {
                    closed = false;
                    break;
                }
                end += 1;
            }
            if closed {
                return Some(end);
            }
        }
        probe += 1;
    }
    Some(chars.len())
}

fn skip_line_comment_index(chars: &[(usize, char)], index: usize) -> usize {
    let mut walk = index + 2;
    while walk < chars.len() && chars[walk].1 != '\n' {
        walk += 1;
    }
    walk
}

fn skip_block_comment_index(chars: &[(usize, char)], index: usize) -> usize {
    let mut walk = index + 2;
    let mut depth = 1;
    while walk < chars.len() {
        match chars[walk].1 {
            '/' if chars.get(walk + 1).is_some_and(|&(_, c)| c == '*') => {
                depth += 1;
                walk += 2;
            }
            '*' if chars.get(walk + 1).is_some_and(|&(_, c)| c == '/') => {
                depth -= 1;
                walk += 2;
                if depth == 0 {
                    return walk;
                }
            }
            _ => walk += 1,
        }
    }
    walk
}

// Byte offset past the matching parenthesis or brace, ignoring quotes and comments.
fn balanced_end(chars: &[(usize, char)], open: usize, language: Language) -> Option<usize> {
    let opening = chars[char_index_at(chars, open)].1;
    let closing = match opening {
        '(' => ')',
        '{' => '}',
        _ => return None,
    };
    let mut index = char_index_at(chars, open) + 1;
    let mut depth = 1;
    while index < chars.len() {
        let (offset, ch) = chars[index];
        match ch {
            '/' if chars.get(index + 1).is_some_and(|&(_, c)| c == '/') => {
                index = skip_line_comment_index(chars, index);
            }
            '/' if chars.get(index + 1).is_some_and(|&(_, c)| c == '*') => {
                index = skip_block_comment_index(chars, index);
            }
            'r' if language == Language::Rust && skip_raw_string(chars, index).is_some() => {
                index = skip_raw_string(chars, index).unwrap();
            }
            c if is_quote_char(c, language) => {
                let (next, _, _) = skip_literal(chars, index, language);
                index = next;
            }
            c if c == opening => {
                depth += 1;
                index += 1;
            }
            c if c == closing => {
                depth -= 1;
                index += 1;
                if depth == 0 {
                    return Some(offset + 1);
                }
            }
            _ => index += 1,
        }
    }
    None
}

fn char_index_at(chars: &[(usize, char)], offset: usize) -> usize {
    chars
        .binary_search_by_key(&offset, |&(at, _)| at)
        .unwrap_or_else(|insert| insert.saturating_sub(1))
}

// Remove `#[cfg(test)]`-gated inline test modules from Rust source: the
// attribute group, then either `mod name;` (including a `#[path]` twin
// attribute) or the brace-balanced `mod name { ... }` body. Test-only
// literals are not production trap text.
fn find_cfg_test_marker(source: &str) -> Option<usize> {
    let chars: Vec<(usize, char)> = source.char_indices().collect();
    let mut index = 0;
    while index < chars.len() {
        let (offset, ch) = chars[index];
        if source[offset..].starts_with("#[cfg(test)]") {
            return Some(offset);
        }
        index = match ch {
            '/' if chars.get(index + 1).is_some_and(|&(_, c)| c == '/') => {
                skip_line_comment_index(&chars, index)
            }
            '/' if chars.get(index + 1).is_some_and(|&(_, c)| c == '*') => {
                skip_block_comment_index(&chars, index)
            }
            'r' if skip_raw_string(&chars, index).is_some() => {
                skip_raw_string(&chars, index).unwrap()
            }
            c if is_quote_char(c, Language::Rust) => skip_literal(&chars, index, Language::Rust).0,
            _ => index + 1,
        };
    }
    None
}

fn strip_cfg_test_modules(source: &str) -> String {
    const MARKER: &str = "#[cfg(test)]";
    let mut result = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(at) = find_cfg_test_marker(rest) {
        result.push_str(&rest[..at]);
        let mut after = &rest[at + MARKER.len()..];
        loop {
            let trimmed = after.trim_start();
            if trimmed.starts_with("#[") {
                if let Some(end) = trimmed.find(']') {
                    after = &trimmed[end + 1..];
                    continue;
                }
            }
            break;
        }
        let trimmed = after.trim_start();
        let Some(module) = trimmed.strip_prefix("mod") else {
            rest = after;
            continue;
        };
        let name = module.trim_start();
        let ident_end = name
            .find(|c: char| !(c.is_alphanumeric() || c == '_'))
            .unwrap_or(name.len());
        let tail = name[ident_end..].trim_start();
        if let Some(after_semicolon) = tail.strip_prefix(';') {
            rest = after_semicolon;
        } else if tail.starts_with('{') {
            rest = after_brace_group(tail);
        } else {
            rest = after;
        }
    }
    result.push_str(rest);
    result
}

// The source just past the `}` matching the `{` at the start of `source`.
fn after_brace_group(source: &str) -> &str {
    let chars: Vec<(usize, char)> = source.char_indices().collect();
    match balanced_end(&chars, 0, Language::Rust) {
        Some(end) => &source[end..],
        None => "",
    }
}

// Whole-word violating words in a decoded literal with their byte offsets.
// The allowed spellings are matched as whole tokens; they must never hide a
// different forbidden word elsewhere in the same literal.
fn word_hit_offsets(
    literal: &str,
    core: &HashSet<String>,
    functions: &HashSet<String>,
) -> Vec<(usize, String)> {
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
        if (core.contains(word) || functions.contains(word)) && !ALLOWED.contains(&word) {
            hits.push((offset, word.to_owned()));
        }
        offset += end;
    }
    hits
}

// Every violating word occurrence in `source` with its byte offset, the
// literal (or template prose) that carries it, and trap-context enforcement:
// function-collision words count only inside trap-callee argument ranges.
fn gate_hits(
    source: &str,
    language: Language,
    core: &HashSet<String>,
    functions: &HashSet<String>,
) -> Vec<(usize, String, String)> {
    let extracted = scan_source(source, language);
    let ranges = trap_ranges(source, language);
    let mut hits = Vec::new();
    for (start, text) in extracted
        .literals
        .iter()
        .chain(extracted.template_prose.iter())
    {
        for (inner, word) in word_hit_offsets(text, core, functions) {
            hits.push((start + inner, text.clone(), word));
        }
    }
    hits.retain(|(offset, _, word)| {
        core.contains(word.as_str())
            || ranges
                .iter()
                .any(|(start, end)| start <= offset && offset < end)
    });
    hits
}

// Emitter trap literals: hits retained only inside a trap callee's argument
// range. The emitter crates legitimately spell la display tokens, canonical
// type keys and module names in their other literals (la-mode display and
// wire identifiers), so only the text a raised failure prints is enforced.
fn trap_literal_hits(
    source: &str,
    language: Language,
    core: &HashSet<String>,
    functions: &HashSet<String>,
) -> Vec<(usize, String, String)> {
    let extracted = scan_source(source, language);
    let ranges = trap_ranges(source, language);
    let mut hits = Vec::new();
    for (start, text) in extracted
        .literals
        .iter()
        .chain(extracted.template_prose.iter())
    {
        for (inner, word) in word_hit_offsets(text, core, functions) {
            hits.push((start + inner, text.clone(), word));
        }
    }
    hits.retain(|(offset, _, _)| {
        ranges
            .iter()
            .any(|(start, end)| start <= offset && offset < end)
            || extracted.literals.iter().any(|(start, text)| {
                text.contains("{fail}(") && *start <= *offset && *offset < *start + text.len()
            })
    });
    hits
}

// These label functions supply the words interpolated into conversion traps.
fn trap_label_hits(
    source: &str,
    declaration: &str,
    core: &HashSet<String>,
    functions: &HashSet<String>,
) -> Vec<(usize, String, String)> {
    let start = source
        .find(declaration)
        .expect("trap label function missing");
    let open = start + source[start..].find('{').expect("label body missing");
    let chars: Vec<_> = source.char_indices().collect();
    let end = balanced_end(&chars, open, Language::Rust).expect("unclosed label body");
    let mut hits = Vec::new();
    for (offset, literal) in scan_source(&source[open..end], Language::Rust).literals {
        for (inner, word) in word_hit_offsets(&literal, core, functions) {
            hits.push((open + offset + inner, literal.clone(), word));
        }
    }
    hits
}

// The Rust byte-vector decoder passes this constant through a result wrapper;
// it is not textually inside the generated trap call.
fn byte_vector_label_hits(source: &str, words: &HashSet<String>) -> Vec<String> {
    let declaration = "const BYTES_VECTOR_LENGTH_MISMATCH_MSG:";
    let start = source
        .find(declaration)
        .expect("byte-vector failure constant missing");
    let end = start
        + source[start..]
            .find(';')
            .expect("byte-vector constant has no end");
    quoted_literals(&source[start..end], Language::Rust)
        .into_iter()
        .flat_map(|(_, literal)| literal_violations(&literal, words))
        .collect()
}

// Python's generated unbox helper interpolates these shape-to-word labels.
fn python_conversion_label_hits(
    source: &str,
    core: &HashSet<String>,
    functions: &HashSet<String>,
) -> Vec<(usize, String, String)> {
    let mut hits = Vec::new();
    let mut found = false;
    for (offset, literal) in scan_source(source, Language::Rust).literals {
        if !literal.trim_start().starts_with("words = {") {
            continue;
        }
        found = true;
        for (inner, word) in word_hit_offsets(&literal, core, functions) {
            hits.push((offset + inner, literal.clone(), word));
        }
    }
    assert!(found, "Python conversion label table missing");
    hits
}

// Rust raw literals are not traversed as nested source by the scanner.
fn python_decimal_template_hits(
    source: &str,
    words: &HashSet<String>,
    functions: &HashSet<String>,
) -> Vec<(usize, String, String)> {
    let generated = source
        .split_once("r#\"")
        .expect("decimal helper start")
        .1
        .split_once("\"#;")
        .expect("decimal helper end")
        .0;
    trap_literal_hits(generated, Language::Rust, words, functions)
}

const TRAP_LABEL_FILES: &[(&str, &str)] = &[
    (
        "crates/radix-hir-ts/src/expr/collection.rs",
        "fn list_lift_operation(",
    ),
    (
        "crates/radix-mir-clif/src/lower/lift.rs",
        "fn mismatch_operation(",
    ),
    ("crates/radix-mir-sexp/src/value.rs", "fn label("),
    ("crates/radix-mir-sexp/src/value_carrier.rs", "fn label("),
    (
        "crates/radix-mir-wasm/src/convert.rs",
        "fn flat_tensor_conversion(",
    ),
];

// Root directories (or single files) the gate traverses: the contract trap
// module, the four shipped runtimes minus their tests. mir-llvm is deleted
// from the tree. C headers and Swift sources are scanned with the Rust
// lexer approximation. The emitter crates and mir backends are scanned by
// [`trap_literal_hits`] over [`TRAP_LITERAL_ROOTS`] below.
const ROOTS: &[(&str, &[&str], bool)] = &[
    ("crates/radix-runtime-contract/src/trap.rs", &["rs"], true),
    ("runtime/c", &["c", "h", "inc"], true),
    ("runtime/go", &["go"], false),
    ("runtime/rust/src", &["rs"], true),
    ("runtime/typescript", &["ts"], false),
];

// Emitter and mir-backend roots, scanned for trap literals only: these
// crates legitimately spell la display tokens, canonical type keys and
// module names in non-trap literals (la-mode display, wire identifiers),
// so only the literals inside a trap callee's argument range — the text a
// raised failure prints — are enforced. The eight hir emitter crates and
// the mir sexp and wasm backends are covered; mir-llvm is deleted from the
// tree. C headers and Swift/Python/TS templates are scanned with the Rust
// lexer approximation, which decodes the emitted-code trap calls nested
// inside their template strings.
const TRAP_LITERAL_ROOTS: &[(&str, &[&str], bool)] = &[
    ("crates/radix-hir-c/src", &["rs"], true),
    ("crates/radix-hir-fortran/src", &["rs"], true),
    ("crates/radix-hir-go/src", &["rs"], true),
    ("crates/radix-hir-haskell/src", &["rs"], true),
    ("crates/radix-hir-python/src", &["rs", "py"], true),
    ("crates/radix-hir-rust/src", &["rs"], true),
    ("crates/radix-hir-swift/src", &["rs"], true),
    ("crates/radix-hir-ts/src", &["rs"], true),
    ("crates/radix-mir-sexp/src", &["rs"], true),
    ("crates/radix-mir-wasm/src", &["rs"], true),
];

// Exact (file, literal, word) triples inside emitter trap literals that are
// not la type spellings in trap text: the English function words the trap
// prose carries ("in" of "does not fit in", "non" of "non-negative",
// "non-exhaustive", "non-ASCII"), and the Python tensor error-table lookup
// keys (the printed text is the table's value, not the key). Repeated lines
// are repeated occurrences.
const TRAP_LITERAL_EXCEPTIONS: &[(&str, &str, &str)] = &[
    // The English preposition in the Python decimal store diagnostic.
    (
        "crates/radix-hir-python/src/decimal_helper.rs",
        "{_faber_dec_fmt(a)} does not fit in `d64` ({at}){inferred}",
        "in",
    ),
    // crates/radix-hir-c/src/list.rs
    (
        "crates/radix-hir-c/src/list.rs",
        "if ({from_cell} < 0 || {end_cell} < 0) {{ faber_trap(\"expected non-negative integer index\"); }} if (!({from_cell} <= {guard_end} && {guard_end} <= {len_cell})) {{ char faber_reason[128]; (void)snprintf(faber_reason, sizeof faber_reason, \"list range %\" PRId64 \"‥%\" PRId64 \" outside 0‥%\" PRId64, {from_cell}, {guard_end}, {len_cell}); faber_trap(faber_reason); }} ",
        "non",
    ),
    // crates/radix-hir-fortran/src/helpers.rs
    (
        "crates/radix-hir-fortran/src/helpers.rs",
        "if (i < 0_wk) call faber_fail('expected non-negative integer index')\n        if (i >= int(size(a), wk)) call faber_fail('array index out of bounds')",
        "non",
    ),
    (
        "crates/radix-hir-fortran/src/helpers.rs",
        "\n    ! A store into a sized integer slot: the value must lie in [lo, hi].\n    function faber_fit(x, lo, hi, name) result(r)\n        integer(wk), intent(in) :: x\n        integer(int64), intent(in) :: lo, hi\n        character(len=*), intent(in) :: name\n        integer(int64) :: r\n        character(len=48) :: shown\n        if (x < int(lo, wk) .or. x > int(hi, wk)) then\n            write(shown, '(I0)') x\n            call faber_fail(trim(shown)//' does not fit in `'//name//'`')\n        end if\n        r = int(x, int64)\n    end function faber_fit\n",
        "in",
    ),
    (
        "crates/radix-hir-fortran/src/helpers.rs",
        "\n    ! A store into an i64 slot: the value must fit.\n    function faber_i64(x) result(r)\n        integer(wk), intent(in) :: x\n        integer(int64) :: r\n        character(len=48) :: shown\n        if (x < -9223372036854775807_wk - 1_wk .or. x > 9223372036854775807_wk) then\n            write(shown, '(I0)') x\n            call faber_fail(trim(shown)//' does not fit in `i64`')\n        end if\n        r = int(x, int64)\n    end function faber_i64\n",
        "in",
    ),
    // crates/radix-hir-go/src/expr/access.rs
    (
        "crates/radix-hir-go/src/expr/access.rs",
        "expected non-negative integer index",
        "non",
    ),
    (
        "crates/radix-hir-go/src/expr/access.rs",
        "expected non-negative integer index",
        "non",
    ),
    // crates/radix-hir-go/src/expr/convert/dynamic_numeric.rs
    (
        "crates/radix-hir-go/src/expr/convert/dynamic_numeric.rs",
        "does not fit in `{}` (collection element)",
        "in",
    ),
    // crates/radix-hir-go/src/expr/ops.rs
    (
        "crates/radix-hir-go/src/expr/ops.rs",
        "does not fit in `{name}` (collection element)",
        "in",
    ),
    (
        "crates/radix-hir-go/src/expr/ops.rs",
        "does not fit in `{name}` (collection element)",
        "in",
    ),
    // crates/radix-hir-go/src/stmt.rs
    (
        "crates/radix-hir-go/src/stmt.rs",
        "non-exhaustive match",
        "non",
    ),
    (
        "crates/radix-hir-go/src/stmt.rs",
        "non-exhaustive match",
        "non",
    ),
    (
        "crates/radix-hir-go/src/stmt.rs",
        "non-exhaustive match",
        "non",
    ),
    (
        "crates/radix-hir-go/src/stmt.rs",
        "non-exhaustive match",
        "non",
    ),
    // crates/radix-hir-python/src/intrinsic.rs
    (
        "crates/radix-hir-python/src/intrinsic.rs",
        "        raise FaberTrap(\"expected non-negative integer index\", {})",
        "non",
    ),
    // crates/radix-hir-python/src/store.rs
    (
        "crates/radix-hir-python/src/store.rs",
        "raise FaberTrap(f\"{{text}} does not fit in `{{ty}}` ({{at}}){{inferred}}\", {})",
        "in",
    ),
    (
        "crates/radix-hir-python/src/store.rs",
        "raise FaberTrap(f\"{{value}} does not fit in `i64` ({{at}})\", {})",
        "in",
    ),
    (
        "crates/radix-hir-python/src/store.rs",
        "raise FaberTrap(f\"{{value}} does not fit in `{{ty}}` ({{at}}){{inferred}}{{note}}\", {})",
        "in",
    ),
    (
        "crates/radix-hir-python/src/store.rs",
        "raise FaberTrap(f\"NaN does not fit in `saturating<{{ty}}>`{{' (' + at + ')' if at else ''}}{{inferred}}\", {})",
        "in",
    ),
    // crates/radix-hir-python/src/tensor_runtime.py: lookup keys of the
    // generated error table, not trap text.
    (
        "crates/radix-hir-python/src/tensor_runtime.py",
        "accipe",
        "accipe",
    ),
    (
        "crates/radix-hir-python/src/tensor_runtime.py",
        "accipe",
        "accipe",
    ),
    (
        "crates/radix-hir-python/src/tensor_runtime.py",
        "accipe",
        "accipe",
    ),
    (
        "crates/radix-hir-python/src/tensor_runtime.py",
        "accipe",
        "accipe",
    ),
    (
        "crates/radix-hir-python/src/tensor_runtime.py",
        "accipe",
        "accipe",
    ),
    (
        "crates/radix-hir-python/src/tensor_runtime.py",
        "accipe",
        "accipe",
    ),
    (
        "crates/radix-hir-python/src/tensor_runtime.py",
        "accipe",
        "accipe",
    ),
    (
        "crates/radix-hir-python/src/tensor_runtime.py",
        "accipe",
        "accipe",
    ),
    (
        "crates/radix-hir-python/src/tensor_runtime.py",
        "accipe",
        "accipe",
    ),
    (
        "crates/radix-hir-python/src/tensor_runtime.py",
        "ponde",
        "ponde",
    ),
    (
        "crates/radix-hir-python/src/tensor_runtime.py",
        "ponde",
        "ponde",
    ),
    (
        "crates/radix-hir-python/src/tensor_runtime.py",
        "ponde",
        "ponde",
    ),
    (
        "crates/radix-hir-python/src/tensor_runtime.py",
        "ponde",
        "ponde",
    ),
    (
        "crates/radix-hir-python/src/tensor_runtime.py",
        "sectio",
        "sectio",
    ),
    // crates/radix-hir-rust/src/expr/register_lift.rs
    (
        "crates/radix-hir-rust/src/expr/register_lift.rs",
        "if {}.len() != {}.len() {{ faber::trap::fail(\"list operands differ in length\") }} ",
        "in",
    ),
    // crates/radix-hir-swift/src/expr/collection.rs
    (
        "crates/radix-hir-swift/src/expr/collection.rs",
        "guard {indices}.allSatisfy({{ $0 >= 0 }}) else {{ faberFail(\"sparse index must be non-negative\", 70) }}; ",
        "non",
    ),
    // crates/radix-hir-swift/src/expr/control.rs
    (
        "crates/radix-hir-swift/src/expr/control.rs",
        "faberFail(\"non-exhaustive match\", 70)",
        "non",
    ),
    // crates/radix-hir-ts/src/expr/control.rs
    (
        "crates/radix-hir-ts/src/expr/control.rs",
        "throw __faberRaise(\"non-exhaustive match\",70,false);",
        "non",
    ),
    (
        "crates/radix-hir-ts/src/expr/control.rs",
        "((__s, __i) => { const __c = Array.from(__s); if (__i < 0) throw __faberRaise(\"expected non-negative integer index\",70,false); if (__i >= __c.length) throw __faberRaise(\"text index out of bounds\",70,false); return __c[__i]; })(",
        "non",
    ),
];

// Exact (file, literal, word) triples still in the tree, compared by
// occurrence count. Genuine non-trap strings, and canonical-label projection
// inputs passed to the trap text module. No unmapped Latin trap text is
// exempted. See the groups below for the categories.
const EXCEPTIONS: &[(&str, &str, &str)] = &[
    // Canonical conversion labels carried by callers and projected to English
    // by `text::type_word` (verba → words, paginae → pages); two occurrences
    // each (`type_word` arm + `CALLER_LABELS` row).
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "verba",
        "verba",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "verba",
        "verba",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "paginae",
        "paginae",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "paginae",
        "paginae",
    ),
    // Existing process wire identifiers now also share an await keyword spelling.
    (
        "runtime/go/leaf_process.go",
        "processus:exspecta",
        "exspecta",
    ),
    (
        "runtime/go/leaf_process.go",
        "processus:exspecta",
        "exspecta",
    ),
    (
        "runtime/typescript/leaf/process.ts",
        "processus:exspecta",
        "exspecta",
    ),
    ("runtime/typescript/leaf/process.ts", "exspecta", "exspecta"),
    (
        "runtime/typescript/leaf/process_worker.ts",
        "exspecta",
        "exspecta",
    ),
    // Stable leaf runtime wire identifiers, not user-facing trap text.
    ("runtime/go/leaf_fs_path.go", "solum:crea", "crea"),
    ("runtime/go/leaf_fs_path.go", "solum:crea", "crea"),
    ("runtime/go/leaf_fs_path.go", "solum:dele", "dele"),
    ("runtime/go/leaf_fs_path.go", "solum:dele", "dele"),
    ("runtime/go/leaf_process.go", "processus:muta", "muta"),
    ("runtime/go/leaf_process.go", "processus:muta", "muta"),
    ("runtime/go/leaf_tcp.go", "caelum:accipe", "accipe"),
    ("runtime/go/leaf_tcp.go", "caelum:accipe", "accipe"),
    ("runtime/typescript/leaf/fs.ts", "solum:crea", "crea"),
    ("runtime/typescript/leaf/fs.ts", "solum:dele", "dele"),
    (
        "runtime/typescript/leaf/process.ts",
        "processus:muta",
        "muta",
    ),
    // Exact (file, literal, word) triples still in the tree, compared by
    // occurrence count. Genuine non-trap strings, and canonical-label
    // projection inputs to the trap text module. No unmapped Latin trap text
    // is exempted. Categories, in order: contract trap translator tables and
    // Latin fault-type names; la display tokens emitted in la mode;
    // solum:/processus:/consolum:/machina: wire identifiers, route names, and
    // module paths naming la-named modules; runtime formatter labels; and
    // English collisions inside trap text (the non- prefix, English "in", the
    // English math word "modulus"). Repeated lines are repeated occurrences.
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "numerus",
        "numerus",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "fractus",
        "fractus",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "textus",
        "textus",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "bivalens",
        "bivalens",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "instans",
        "instans",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "littera",
        "littera",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "valor",
        "valor",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "lista",
        "lista",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ranged lista",
        "lista",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "tabula",
        "tabula",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "genus",
        "genus",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "nihil",
        "nihil",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "sermo",
        "sermo",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "bivalens",
        "bivalens",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "fractus",
        "fractus",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "instans",
        "instans",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "lista",
        "lista",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "littera",
        "littera",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "nihil",
        "nihil",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "numerus",
        "numerus",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ranged lista",
        "lista",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "sermo",
        "sermo",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "tabula",
        "tabula",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "textus",
        "textus",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "valor",
        "valor",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ConversioFault",
        "ConversioFault",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ConversioFault",
        "ConversioFault",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ConversioFault",
        "ConversioFault",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ConversioFault",
        "ConversioFault",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ConversioFault",
        "ConversioFault",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "crates/radix-runtime-contract/src/trap.rs",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    // runtime/c/faber_exact.inc
    // runtime/c/faber_faults.inc
    (
        "runtime/c/faber_faults.inc",
        "ConversioFault",
        "ConversioFault",
    ),
    (
        "runtime/c/faber_faults.inc",
        "ConversioFault",
        "ConversioFault",
    ),
    (
        "runtime/c/faber_faults.inc",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "runtime/c/faber_faults.inc",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "runtime/c/faber_faults.inc",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "runtime/c/faber_faults.inc",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "runtime/c/faber_faults.inc",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "runtime/c/faber_faults.inc",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    // runtime/c/faber_list_ops.inc
    (
        "runtime/c/faber_list_ops.inc",
        "expected non-negative integer index",
        "non",
    ),
    (
        "runtime/c/faber_list_ops.inc",
        "expected non-negative integer index",
        "non",
    ),
    // runtime/c/faber_lists.inc
    (
        "runtime/c/faber_lists.inc",
        "expected non-negative integer index",
        "non",
    ),
    // runtime/c/faber_magnus.h
    (
        "runtime/c/faber_magnus.h",
        "inf value does not fit in the exact conversion carrier",
        "in",
    ),
    (
        "runtime/c/faber_magnus.h",
        "invalid Magnus modulus width",
        "modulus",
    ),
    // runtime/c/faber_tensor.inc
    (
        "runtime/c/faber_tensor.inc",
        "tensor shape dimension must be non-negative",
        "non",
    ),
    // runtime/c/faber_text_ops.inc
    (
        "runtime/c/faber_text_ops.inc",
        "expected non-negative integer index",
        "non",
    ),
    // runtime/go/dec.go
    ("runtime/go/dec.go", " does not fit in `d64` (", "in"),
    // runtime/go/exact.go
    // runtime/go/inf.go
    ("runtime/go/inf.go", "summa", "summa"),
    // runtime/go/leaf_fs.go
    ("runtime/go/leaf_fs.go", "solum:lege", "solum"),
    ("runtime/go/leaf_fs.go", "solum:lege", "lege"),
    ("runtime/go/leaf_fs.go", "solum:hauri", "solum"),
    ("runtime/go/leaf_fs.go", "solum:hauriet", "solum"),
    ("runtime/go/leaf_fs.go", "solum:digere", "solum"),
    ("runtime/go/leaf_fs.go", "solum:partem", "solum"),
    ("runtime/go/leaf_fs.go", "solum:inveni", "solum"),
    ("runtime/go/leaf_fs.go", "solum:carpe", "solum"),
    ("runtime/go/leaf_fs.go", "solum:carpiet", "solum"),
    ("runtime/go/leaf_fs.go", "solum:scribe", "solum"),
    ("runtime/go/leaf_fs.go", "solum:scribe", "scribe"),
    ("runtime/go/leaf_fs.go", "solum:scribet", "solum"),
    ("runtime/go/leaf_fs.go", "solum:funde", "solum"),
    ("runtime/go/leaf_fs.go", "solum:conde", "solum"),
    ("runtime/go/leaf_fs.go", "solum:appone", "solum"),
    ("runtime/go/leaf_fs.go", "solum:apponet", "solum"),
    ("runtime/go/leaf_fs.go", "solum:exstat", "solum"),
    ("runtime/go/leaf_fs.go", "solum:exstabit", "solum"),
    ("runtime/go/leaf_fs.go", "solum:directoriumne", "solum"),
    ("runtime/go/leaf_fs.go", "solum:regularene", "solum"),
    ("runtime/go/leaf_fs.go", "solum:legibilene", "solum"),
    ("runtime/go/leaf_fs.go", "solum:vinculumne", "solum"),
    ("runtime/go/leaf_fs.go", "solum:mensura", "solum"),
    ("runtime/go/leaf_fs.go", "solum:modus", "solum"),
    ("runtime/go/leaf_fs.go", "solum:status", "solum"),
    ("runtime/go/leaf_fs.go", "solum:status_async", "solum"),
    ("runtime/go/leaf_fs.go", "solum", "solum"),
    ("runtime/go/leaf_fs.go", "solum:lege", "solum"),
    ("runtime/go/leaf_fs.go", "solum:lege", "lege"),
    ("runtime/go/leaf_fs.go", "solum:hauri", "solum"),
    ("runtime/go/leaf_fs.go", "solum:digere", "solum"),
    ("runtime/go/leaf_fs.go", "solum:partem", "solum"),
    ("runtime/go/leaf_fs.go", "solum:inveni", "solum"),
    ("runtime/go/leaf_fs.go", "solum:carpe", "solum"),
    ("runtime/go/leaf_fs.go", "solum:scribe", "solum"),
    ("runtime/go/leaf_fs.go", "solum:scribe", "scribe"),
    ("runtime/go/leaf_fs.go", "solum:funde", "solum"),
    ("runtime/go/leaf_fs.go", "solum:conde", "solum"),
    ("runtime/go/leaf_fs.go", "solum:appone", "solum"),
    ("runtime/go/leaf_fs.go", "solum:exstat", "solum"),
    ("runtime/go/leaf_fs.go", "solum:directoriumne", "solum"),
    ("runtime/go/leaf_fs.go", "solum:regularene", "solum"),
    ("runtime/go/leaf_fs.go", "solum:legibilene", "solum"),
    ("runtime/go/leaf_fs.go", "solum:vinculumne", "solum"),
    ("runtime/go/leaf_fs.go", "solum:mensura", "solum"),
    ("runtime/go/leaf_fs.go", "solum:modus", "solum"),
    ("runtime/go/leaf_fs.go", "solum:status", "solum"),
    // runtime/go/leaf_fs_path.go
    ("runtime/go/leaf_fs_path.go", "solum:sequere", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:sequetur", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:vincula", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:dele", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:delet", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:copy", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:copy_async", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:renomina", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:renominabit", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:tange", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:tanget", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:modum", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:crea", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:creabit", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:enumera", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:enumerabit", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:amputa", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:amputabit", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:iunge", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:parens", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:nomen", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:nomen", "nomen"),
    ("runtime/go/leaf_fs_path.go", "solum:suffixum", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:absolve", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:domus", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:temporarium", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:parens", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:nomen", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:nomen", "nomen"),
    ("runtime/go/leaf_fs_path.go", "solum:suffixum", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:absolve", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:sequere", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:vincula", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:dele", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:copy", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:renomina", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:tange", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:modum", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:crea", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:enumera", "solum"),
    ("runtime/go/leaf_fs_path.go", "solum:amputa", "solum"),
    // runtime/go/leaf_machine.go
    ("runtime/go/leaf_machine.go", "machina:specimen", "machina"),
    ("runtime/go/leaf_machine.go", "machina:specimen", "machina"),
    // runtime/go/leaf_process.go
    ("runtime/go/leaf_process.go", "processus:captura", "captura"),
    ("runtime/go/leaf_process.go", "processus:captura", "captura"),
    ("runtime/go/leaf_process.go", "processus:lege", "lege"),
    (
        "runtime/go/leaf_process.go",
        "processus:argumenta",
        "argumenta",
    ),
    ("runtime/go/leaf_process.go", "processus:lege", "lege"),
    // runtime/go/leaf_stdio.go
    ("runtime/go/leaf_stdio.go", "consolum:lege", "lege"),
    // runtime/go/leaf_stdio_write.go
    ("runtime/go/leaf_stdio_write.go", "consolum:mone", "mone"),
    ("runtime/go/leaf_stdio_write.go", "consolum:mone", "mone"),
    // runtime/go/matrix.go
    (
        "runtime/go/matrix.go",
        "tensor shape dimension must be non-negative",
        "non",
    ),
    // runtime/go/rt.go
    ("runtime/go/rt.go", "verum", "verum"),
    ("runtime/go/rt.go", "falsum", "falsum"),
    ("runtime/go/rt.go", "nihil", "nihil"),
    // runtime/go/sermo.go
    ("runtime/go/sermo.go", "unsupported ad route `%s`", "ad"),
    // runtime/go/vector.go
    (
        "runtime/go/vector.go",
        "does not fit in `i8` (collection element)",
        "in",
    ),
    (
        "runtime/go/vector.go",
        "does not fit in `u8` (collection element)",
        "in",
    ),
    (
        "runtime/go/vector.go",
        "does not fit in `i16` (collection element)",
        "in",
    ),
    (
        "runtime/go/vector.go",
        "does not fit in `u16` (collection element)",
        "in",
    ),
    (
        "runtime/go/vector.go",
        "does not fit in `i32` (collection element)",
        "in",
    ),
    (
        "runtime/go/vector.go",
        "does not fit in `u32` (collection element)",
        "in",
    ),
    // runtime/rust/src/contract/trap.rs
    (
        "runtime/rust/src/contract/trap.rs",
        "ConversioFault",
        "ConversioFault",
    ),
    (
        "runtime/rust/src/contract/trap.rs",
        "ConversioFault",
        "ConversioFault",
    ),
    (
        "runtime/rust/src/contract/trap.rs",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "runtime/rust/src/contract/trap.rs",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "runtime/rust/src/contract/trap.rs",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "runtime/rust/src/contract/trap.rs",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "runtime/rust/src/contract/trap.rs",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    (
        "runtime/rust/src/contract/trap.rs",
        "ArithmeticaFault",
        "ArithmeticaFault",
    ),
    // runtime/rust/src/dec.rs
    (
        "runtime/rust/src/dec.rs",
        "{} does not fit in `d64` ({at}){inferred}",
        "in",
    ),
    // runtime/rust/src/display.rs
    ("runtime/rust/src/display.rs", "verum", "verum"),
    ("runtime/rust/src/display.rs", "falsum", "falsum"),
    ("runtime/rust/src/display.rs", "nihil", "nihil"),
    ("runtime/rust/src/display.rs", "iuncta", "iuncta"),
    ("runtime/rust/src/display.rs", "vacuum", "vacuum"),
    // runtime/rust/src/exact.rs
    (
        "runtime/rust/src/exact.rs",
        "{value} does not fit in `{ty}` ({at}){inferred}{note}",
        "in",
    ),
    // runtime/rust/src/inf.rs
    (
        "runtime/rust/src/inf.rs",
        "inf size exhausted in shift",
        "in",
    ),
    (
        "runtime/rust/src/inf.rs",
        "inf size exhausted in multiplication: the work exceeds the ceiling of 134217728 limb products",
        "in",
    ),
    (
        "runtime/rust/src/inf.rs",
        "inf size exhausted in multiplication: the value would exceed the ceiling of 2147483648 bits",
        "in",
    ),
    (
        "runtime/rust/src/inf.rs",
        "{value} does not fit in `{ty}` ({at}){inferred}{note}",
        "in",
    ),
    // runtime/rust/src/json.rs
    // runtime/rust/src/trap.rs
    (
        "runtime/rust/src/trap.rs",
        "ConversioFault",
        "ConversioFault",
    ),
    (
        "runtime/rust/src/trap.rs",
        "ConversioFault",
        "ConversioFault",
    ),
    // runtime/typescript/console.ts
    ("runtime/typescript/console.ts", "./valor.ts", "valor"),
    ("runtime/typescript/console.ts", "consolum:lege", "lege"),
    ("runtime/typescript/console.ts", "consolum:mone", "mone"),
    // runtime/typescript/display.ts
    ("runtime/typescript/display.ts", "textus", "textus"),
    ("runtime/typescript/display.ts", "numerus", "numerus"),
    ("runtime/typescript/display.ts", "fractus", "fractus"),
    ("runtime/typescript/display.ts", "bivalens", "bivalens"),
    ("runtime/typescript/display.ts", "nihil", "nihil"),
    ("runtime/typescript/display.ts", "vacuum", "vacuum"),
    ("runtime/typescript/display.ts", "valor", "valor"),
    ("runtime/typescript/display.ts", "instans", "instans"),
    ("runtime/typescript/display.ts", "lista", "lista"),
    ("runtime/typescript/display.ts", "sparsa", "sparsa"),
    ("runtime/typescript/display.ts", "verum", "verum"),
    ("runtime/typescript/display.ts", "falsum", "falsum"),
    ("runtime/typescript/display.ts", "nihil", "nihil"),
    ("runtime/typescript/display.ts", "lista", "lista"),
    ("runtime/typescript/display.ts", "sparsa", "sparsa"),
    ("runtime/typescript/display.ts", "vacuum", "vacuum"),
    ("runtime/typescript/display.ts", "vacuum", "vacuum"),
    ("runtime/typescript/display.ts", "bivalens", "bivalens"),
    ("runtime/typescript/display.ts", "fractus", "fractus"),
    ("runtime/typescript/display.ts", "nihil", "nihil"),
    ("runtime/typescript/display.ts", "vacuum", "vacuum"),
    ("runtime/typescript/display.ts", "vacuum", "vacuum"),
    ("runtime/typescript/display.ts", "valor", "valor"),
    ("runtime/typescript/display.ts", "textus", "textus"),
    ("runtime/typescript/display.ts", "instans", "instans"),
    ("runtime/typescript/display.ts", "numerus", "numerus"),
    ("runtime/typescript/display.ts", "valor", "valor"),
    ("runtime/typescript/display.ts", "valor", "valor"),
    ("runtime/typescript/display.ts", "textus", "textus"),
    ("runtime/typescript/display.ts", "valor", "valor"),
    ("runtime/typescript/display.ts", "valor", "valor"),
    ("runtime/typescript/display.ts", "textus", "textus"),
    ("runtime/typescript/display.ts", "valor", "valor"),
    // runtime/typescript/index.ts
    ("runtime/typescript/index.ts", "./modulus.ts", "modulus"),
    ("runtime/typescript/index.ts", "./sparsa.ts", "sparsa"),
    (
        "runtime/typescript/index.ts",
        "./intervallum.ts",
        "intervallum",
    ),
    ("runtime/typescript/index.ts", "./instans.ts", "instans"),
    ("runtime/typescript/index.ts", "./valor.ts", "valor"),
    ("runtime/typescript/index.ts", "./sermo.ts", "sermo"),
    // runtime/typescript/leaf/fs.ts
    ("runtime/typescript/leaf/fs.ts", "solum:lege", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:lege", "lege"),
    ("runtime/typescript/leaf/fs.ts", "solum:hauri", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:hauriet", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:digere", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:partem", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:inveni", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:carpe", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:carpiet", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:scribe", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:scribe", "scribe"),
    ("runtime/typescript/leaf/fs.ts", "solum:scribet", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:funde", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:conde", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:appone", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:apponet", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:exstat", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:exstabit", "solum"),
    (
        "runtime/typescript/leaf/fs.ts",
        "solum:directoriumne",
        "solum",
    ),
    ("runtime/typescript/leaf/fs.ts", "solum:regularene", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:legibilene", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:vinculumne", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:mensura", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:modus", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:status", "solum"),
    (
        "runtime/typescript/leaf/fs.ts",
        "solum:status_async",
        "solum",
    ),
    ("runtime/typescript/leaf/fs.ts", "solum:sequere", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:sequetur", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:vincula", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:dele", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:delet", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:copy", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:copy_async", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:renomina", "solum"),
    (
        "runtime/typescript/leaf/fs.ts",
        "solum:renominabit",
        "solum",
    ),
    ("runtime/typescript/leaf/fs.ts", "solum:tange", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:tanget", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:modum", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:crea", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:creabit", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:enumera", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:enumerabit", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:amputa", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:amputabit", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:iunge", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:parens", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:nomen", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:nomen", "nomen"),
    ("runtime/typescript/leaf/fs.ts", "solum:suffixum", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:absolve", "solum"),
    ("runtime/typescript/leaf/fs.ts", "solum:domus", "solum"),
    (
        "runtime/typescript/leaf/fs.ts",
        "solum:temporarium",
        "solum",
    ),
    // runtime/typescript/leaf/process.ts
    (
        "runtime/typescript/leaf/process.ts",
        "processus:captura",
        "captura",
    ),
    (
        "runtime/typescript/leaf/process.ts",
        "processus:lege",
        "lege",
    ),
    (
        "runtime/typescript/leaf/process.ts",
        "processus:argumenta",
        "argumenta",
    ),
    // English collision words in TypeScript trap prose, not Latin spellings.
    (
        "runtime/typescript/exact.ts",
        " (a negative value cannot be stored in an unsigned slot)",
        "in",
    ),
    ("runtime/typescript/exact.ts", " does not fit in `", "in"),
    (
        "runtime/typescript/exact.ts",
        " (a negative value cannot be stored in an unsigned slot)",
        "in",
    ),
    ("runtime/typescript/exact.ts", " does not fit in `", "in"),
    (
        "runtime/typescript/sparsa.ts",
        "sparse shape dimension must be non-negative",
        "non",
    ),
    (
        "runtime/typescript/tensor.ts",
        "tensor shape dimension must be non-negative",
        "non",
    ),
    (
        "runtime/typescript/dec.ts",
        " does not fit in `d64` (",
        "in",
    ),
    (
        "runtime/typescript/exact.ts",
        " (a negative value cannot be stored in an unsigned slot)",
        "in",
    ),
    ("runtime/typescript/exact.ts", " does not fit in `", "in"),
    (
        "runtime/typescript/exact.ts",
        " does not fit in `i64`",
        "in",
    ),
    (
        "runtime/typescript/inf.ts",
        " (a negative value cannot be stored in an unsigned slot)",
        "in",
    ),
    ("runtime/typescript/inf.ts", " does not fit in `", "in"),
    (
        "runtime/typescript/sparsa.ts",
        "sparse index must be non-negative",
        "non",
    ),
    (
        "runtime/typescript/sparsa.ts",
        "sparse shape dimension must be non-negative",
        "non",
    ),
    ("runtime/typescript/tensor.ts", " non-finite", "non"),
    ("runtime/typescript/tensor.ts", " non-finite input", "non"),
    (
        "runtime/typescript/tensor.ts",
        "gelu non-finite input",
        "non",
    ),
    (
        "runtime/typescript/tensor.ts",
        "tensor cross_entropy requires non-empty tensor",
        "non",
    ),
    (
        "runtime/typescript/tensor.ts",
        "tensor layer_norm non-finite input",
        "non",
    ),
    (
        "runtime/typescript/tensor.ts",
        "tensor layer_norm requires non-empty tensor",
        "non",
    ),
    (
        "runtime/typescript/tensor.ts",
        "tensor rms_norm gamma non-finite",
        "non",
    ),
    (
        "runtime/typescript/tensor.ts",
        "tensor rms_norm non-finite input",
        "non",
    ),
    (
        "runtime/typescript/tensor.ts",
        "tensor rms_norm requires non-empty tensor",
        "non",
    ),
    (
        "runtime/typescript/tensor.ts",
        "tensor rope requires non-empty tensor",
        "non",
    ),
    (
        "runtime/typescript/tensor.ts",
        "tensor shape dimension must be non-negative",
        "non",
    ),
];

#[test]
fn trap_and_runtime_literals_carry_no_la_spellings() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = fs::read_to_string(root.join("locale/en/pack.toml")).unwrap();
    let core = core_words(&pack);
    let functions: HashSet<String> = FUNCTION_COLLISIONS
        .iter()
        .map(|word| (*word).to_owned())
        .collect();
    let mut actual: Vec<(String, String, String)> = Vec::new();
    for (dir, extensions, rust) in ROOTS {
        let path = root.join(dir);
        let files = production_sources(&path, extensions)
            .unwrap_or_else(|error| panic!("production root {dir} unreadable or empty: {error}"));
        for file in files {
            let source = fs::read_to_string(&file).unwrap();
            let source = if *rust {
                strip_cfg_test_modules(&source)
            } else {
                source
            };
            let language = match file.extension().and_then(|ext| ext.to_str()).unwrap() {
                "go" => Language::Go,
                "ts" | "mjs" => Language::TypeScript,
                _ => Language::Rust,
            };
            let rel = file
                .strip_prefix(&root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            for (_, literal, word) in gate_hits(&source, language, &core, &functions) {
                actual.push((rel.clone(), literal, word));
            }
        }
    }
    let mismatches = exception_count_mismatches(
        EXCEPTIONS.iter().copied(),
        actual
            .iter()
            .map(|(file, literal, word)| (file.as_str(), literal.as_str(), word.as_str())),
    );
    assert!(
        mismatches.is_empty(),
        "trap-text Latin exceptions drifted (+ in tree but not ledger, - in ledger but not tree): {mismatches:#?}"
    );

    // The emitter and mir-backend roots carry legitimate la spellings in
    // non-trap literals, so only their trap literals are enforced.
    let mut emitter_actual: Vec<(String, String, String)> = Vec::new();
    // The retired byte-buffer word is no longer a pack key, but still must not
    // reappear in user-visible traps. Identifiers are not whole-word hits.
    let mut emitter_core = core.clone();
    emitter_core.insert("octeti".to_owned());
    // The retired intrinsic spelling is no longer a pack key.
    emitter_core.insert("potentia".to_owned());
    for (dir, extensions, rust) in TRAP_LITERAL_ROOTS {
        let path = root.join(dir);
        let files = production_sources(&path, extensions)
            .unwrap_or_else(|error| panic!("emitter root {dir} unreadable or empty: {error}"));
        for file in files {
            let source = fs::read_to_string(&file).unwrap();
            let source = if *rust {
                strip_cfg_test_modules(&source)
            } else {
                source
            };
            let language = match file.extension().and_then(|ext| ext.to_str()).unwrap() {
                "go" => Language::Go,
                "ts" | "mjs" => Language::TypeScript,
                _ => Language::Rust,
            };
            let rel = file
                .strip_prefix(&root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            for (_, literal, word) in
                trap_literal_hits(&source, language, &emitter_core, &functions)
            {
                emitter_actual.push((rel.clone(), literal, word));
            }
        }
    }
    // Rust raw strings are opaque to the Rust source lexer. Scan the emitted
    // Python helper itself, where FaberTrap calls contain user-visible text.
    let decimal_helper = "crates/radix-hir-python/src/decimal_helper.rs";
    let source = fs::read_to_string(root.join(decimal_helper)).unwrap();
    for (_, literal, word) in python_decimal_template_hits(&source, &emitter_core, &functions) {
        emitter_actual.push((decimal_helper.to_owned(), literal, word));
    }
    for (file, declaration) in TRAP_LABEL_FILES {
        let source = fs::read_to_string(root.join(file)).unwrap();
        for (_, literal, word) in trap_label_hits(&source, declaration, &core, &functions) {
            emitter_actual.push(((*file).to_owned(), literal, word));
        }
    }
    let byte_vector = "crates/radix-hir-rust/src/expr/convert/bytes_vector.rs";
    let source = fs::read_to_string(root.join(byte_vector)).unwrap();
    for word in byte_vector_label_hits(&source, &emitter_core) {
        emitter_actual.push((
            byte_vector.to_owned(),
            "byte-vector failure constant".to_owned(),
            word,
        ));
    }
    let python_labels = "crates/radix-hir-python/src/valor.rs";
    let source = fs::read_to_string(root.join(python_labels)).unwrap();
    for (_, literal, word) in python_conversion_label_hits(&source, &core, &functions) {
        emitter_actual.push((python_labels.to_owned(), literal, word));
    }
    let emitter_mismatches = exception_count_mismatches(
        TRAP_LITERAL_EXCEPTIONS.iter().copied(),
        emitter_actual
            .iter()
            .map(|(file, literal, word)| (file.as_str(), literal.as_str(), word.as_str())),
    );
    assert!(
        emitter_mismatches.is_empty(),
        "emitter trap-literal Latin exceptions drifted (+ in tree but not ledger, - in ledger but not tree): {emitter_mismatches:#?}"
    );
}

fn planted_words_and_tables() -> (HashSet<String>, HashSet<String>) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = fs::read_to_string(root.join("locale/en/pack.toml")).unwrap();
    let functions: HashSet<String> = FUNCTION_COLLISIONS
        .iter()
        .map(|word| (*word).to_owned())
        .collect();
    (core_words(&pack), functions)
}

fn hit_words(hits: Vec<(usize, String, String)>) -> Vec<String> {
    hits.into_iter().map(|(_, _, word)| word).collect()
}

#[test]
fn planted_single_word_and_multiline_trap_arguments_are_detected() {
    let (core, functions) = planted_words_and_tables();
    // Direct single-word arguments at the two callees a production review
    // caught bypassing an earlier prose filter.
    let go = r#"func f() { TrapFail("numerus") }"#;
    assert_eq!(
        hit_words(gate_hits(go, Language::Go, &core, &functions)),
        ["numerus"]
    );
    let rust = "fn f() { crate::trap::fail(\"numerus\"); }";
    assert_eq!(
        hit_words(gate_hits(rust, Language::Rust, &core, &functions)),
        ["numerus"]
    );
    // One representative per remaining callee family, single-word included.
    for (source, language) in [
        ("raise FaberError(`numerus`)", Language::TypeScript),
        (
            r#"return generate_valor_failure("numerus");"#,
            Language::Rust,
        ),
        (
            r#"return generate_conversion_failure_result("numerus");"#,
            Language::Rust,
        ),
        (r#"ctx.write_failure("numerus");"#, Language::Rust),
        (
            r#"trap_form::kind(TrapKind::Other("numerus"))"#,
            Language::Rust,
        ),
        (r#"fail_with(Fault::Broken, "numerus")"#, Language::Rust),
        (r#"(error "numerus" 1)"#, Language::Rust),
    ] {
        assert_eq!(
            hit_words(gate_hits(source, language, &core, &functions)),
            ["numerus"],
            "{source}"
        );
    }
    // A trap argument spanning lines is still one argument range.
    let multiline = "faberFail(\"numerus\noverflow\");";
    assert_eq!(
        hit_words(gate_hits(multiline, Language::Rust, &core, &functions)),
        ["numerus"]
    );
    // A translator input is ledgered, never silently exempted.
    assert!(EXCEPTIONS.contains(&(
        "crates/radix-runtime-contract/src/trap.rs",
        "numerus",
        "numerus"
    )));
}

#[test]
fn swift_json_value_helper_trap_text_is_english() {
    let source = fs::read_to_string(workspace_root().join("crates/radix-hir-swift/src/lib.rs"))
        .expect("read Swift helpers");
    let helper = source
        .split_once("const JSON_VALOR_HELPERS: &str = r#\"")
        .expect("JSON value helper")
        .1
        .split_once("\"#;")
        .expect("end of JSON value helper")
        .0;
    let pack = fs::read_to_string(workspace_root().join("locale/en/pack.toml")).unwrap();
    let words = pack_words(&pack);
    let functions = HashSet::new();
    assert!(trap_literal_hits(helper, Language::Rust, &words, &functions).is_empty());
    let planted = r#"faberFail("JSON number is outside the valor range", 65)"#;
    assert_eq!(
        hit_words(trap_literal_hits(
            planted,
            Language::Rust,
            &words,
            &functions
        )),
        ["valor"]
    );
    let display = r#"let label = "valor""#;
    assert!(trap_literal_hits(display, Language::Rust, &words, &functions).is_empty());
}

#[test]
fn planted_emitter_trap_literals_are_enforced_and_scoped() {
    let (core, functions) = planted_words_and_tables();
    // An emitter template embedding a foreign trap call is trap context, even
    // though the la spelling sits inside a decoded string literal.
    let mut retired = core.clone();
    retired.insert("octeti".to_owned());
    assert_eq!(
        hit_words(trap_literal_hits(
            r#"raise FaberError("octeti vector length mismatch")"#,
            Language::Rust,
            &retired,
            &functions
        )),
        ["octeti"]
    );
    assert!(
        trap_literal_hits(
            r#"let octeti_src = data; faberFail("list<b8> to vector length mismatch", 65)"#,
            Language::Rust,
            &retired,
            &functions
        )
        .is_empty()
    );
    let mut power_words = core.clone();
    power_words.insert("potentia".to_owned());
    assert_eq!(
        hit_words(trap_literal_hits(
            r#"raise FaberTrap("potentia exponent must not be negative", 70)"#,
            Language::Rust,
            &power_words,
            &functions,
        )),
        ["potentia"]
    );
    assert!(
        trap_literal_hits(
            r#"raise FaberTrap("integer power failed: negative exponent", 70)"#,
            Language::Rust,
            &power_words,
            &functions,
        )
        .is_empty()
    );
    for source in [
        r#"crate::trap_form::fail(codegen, "potentia exponent must not be negative")"#,
        r#"writer.write("throw __faberRaise(\"potentia exponent must not be negative\",70,false);")"#,
    ] {
        assert_eq!(
            hit_words(trap_literal_hits(
                source,
                Language::Rust,
                &power_words,
                &functions
            )),
            ["potentia"]
        );
    }
    assert_eq!(
        hit_words(python_decimal_template_hits(
            "const HELPER: &str = r#\"raise FaberTrap(\"potentia exponent\", 70)\"#;",
            &power_words,
            &functions,
        )),
        ["potentia"]
    );
    assert_eq!(
        hit_words(python_decimal_template_hits(
            "const HELPER: &str = r#\"raise FaberTrap(\"numerus in lista\", 70)\"#;",
            &power_words,
            &functions,
        )),
        ["numerus", "in", "lista"]
    );
    assert!(
        python_decimal_template_hits(
            "const HELPER: &str = r#\"raise FaberTrap(\"integer power failed\", 70)\"#;",
            &power_words,
            &functions,
        )
        .is_empty()
    );
    let template = r#"writer.write("faberFail(\"numerus overflow\", 70)");"#;
    assert_eq!(
        hit_words(trap_literal_hits(
            template,
            Language::Rust,
            &core,
            &functions
        )),
        ["numerus"]
    );
    // The same la spelling outside a trap callee is an la display token, not
    // trap text, so the emitter scan does not enforce it.
    let display = r#"writer.write("const LABEL: &str = \"numerus\";");"#;
    assert!(trap_literal_hits(display, Language::Rust, &core, &functions).is_empty());
    // The Rust-level emitter helpers whose arguments become trap calls count
    // too, in every spelling the emitters use.
    for source in [
        r#"crate::trap_form::fail(codegen, "textus to numerus conversion failed")"#,
        r#"crate::expr::trap_form::raise_conversion("text", "bivalens")"#,
        r#"crate::trap::c_trap_lit("no ordo member has this value", kind)"#,
        r#"writer.write("throw __faberRaise(\"vector conversio width mismatch\",70,false);")"#,
        r#"write_closed_result_conversion_outcome(emitter, mark, recovery, "bounded lista literal exceeds capacity", abort)"#,
        r#"write_option_conversion_outcome(emitter, mark, recovery, "lista literal exceeds capacity")"#,
        r#"write_result_conversion_outcome_at(emitter, mark, recovery, "valor to genus conversion failed", abort)"#,
    ] {
        assert!(!trap_literal_hits(source, Language::Rust, &core, &functions).is_empty());
    }
}

#[test]
fn planted_byte_vector_failure_constant_is_enforced() {
    let (mut words, _) = planted_words_and_tables();
    words.insert("octeti".to_owned());
    assert_eq!(
        byte_vector_label_hits(
            r#"const BYTES_VECTOR_LENGTH_MISMATCH_MSG: &str = "octeti vector length mismatch";"#,
            &words
        ),
        ["octeti"]
    );
    assert!(byte_vector_label_hits(r#"const BYTES_VECTOR_LENGTH_MISMATCH_MSG: &str = "list<b8> to vector length mismatch";"#, &words).is_empty());
    assert!(
        byte_vector_label_hits(
            "const BYTES_VECTOR_LENGTH_MISMATCH_MSG: &str = text::BYTES_VECTOR_LENGTH_MISMATCH;",
            &words
        )
        .is_empty()
    );
}

#[test]
fn planted_bounded_bridge_failure_message_is_enforced() {
    let (core, functions) = planted_words_and_tables();
    // The bounded bridge helper's `failure_message` argument is trap text:
    // the la type spelling in it fires (the regression that let
    // "bounded lista to bounded list<b8> conversion failed" through).
    let latin = r#"generate_bounded_bridge_conversion(
    emitter,
    source,
    &format!("faber::OctetiN::<{capacity}>::try_from_octeti(&("),
    ").to_lista()",
    "bounded lista to bounded list<b8> conversion failed",
    recovery,
)"#;
    assert_eq!(
        hit_words(trap_literal_hits(latin, Language::Rust, &core, &functions)),
        ["lista"]
    );
    // The English wording is clean: only the message carries words, and
    // the generated-code fragments carry no la type spelling.
    let english = r#"generate_bounded_bridge_conversion(
    emitter,
    source,
    &format!("faber::OctetiN::<{capacity}>::try_from_octeti(&("),
    ").to_lista()",
    "bounded list to bounded list<b8> conversion failed",
    recovery,
)"#;
    assert!(trap_literal_hits(english, Language::Rust, &core, &functions).is_empty());
    // The generated-code method-path arguments are clean without an
    // exception: `lista_range`, `try_from_octeti` and `to_lista` are single
    // underscore-joined tokens, not la type spellings, and the English
    // message carries no core word.
    let method_path = r#"generate_bounded_bridge_conversion(
    emitter,
    source,
    "faber::lista_range::checked(&(",
    &format!("), {min}, {max}"),
    "list to ranged list conversion failed",
    recovery,
)"#;
    assert!(trap_literal_hits(method_path, Language::Rust, &core, &functions).is_empty());
}

#[test]
fn planted_trap_label_is_detected() {
    let (core, functions) = planted_words_and_tables();
    let source = r#"fn label(self) -> &'static str { match self { Self::Number => "numerus" } }"#;
    assert_eq!(
        hit_words(trap_label_hits(source, "fn label(", &core, &functions)),
        ["numerus"]
    );
    let english = r#"fn label(self) -> &'static str { match self { Self::Number => "integer" } }"#;
    assert!(trap_label_hits(english, "fn label(", &core, &functions).is_empty());

    for name in ["list_lift_operation", "mismatch_operation"] {
        let operation = format!("fn {name}() -> &'static str {{ \"itera\" }}");
        let declaration = format!("fn {name}(");
        assert_eq!(
            hit_words(trap_label_hits(&operation, &declaration, &core, &functions)),
            ["itera"],
        );
        assert!(
            trap_label_hits(
                &operation.replace("itera", "add"),
                &declaration,
                &core,
                &functions
            )
            .is_empty()
        );
    }

    let flat_tensor = "fn flat_tensor_conversion(";
    let wasm = r#"fn flat_tensor_conversion() { let source_label = "itera"; }"#;
    assert_eq!(
        hit_words(trap_label_hits(wasm, flat_tensor, &core, &functions)),
        ["itera"]
    );
    assert!(
        trap_label_hits(
            &wasm.replace("itera", "matrix"),
            flat_tensor,
            &core,
            &functions
        )
        .is_empty()
    );
}

#[test]
fn planted_interpolated_fail_call_is_detected() {
    let (core, functions) = planted_words_and_tables();
    let bad =
        r#"writer.write(&format!("if bad { {fail}(\"matrix conversio length mismatch\"); }"))"#;
    assert_eq!(
        hit_words(trap_literal_hits(bad, Language::Rust, &core, &functions)),
        ["conversio"]
    );
    let good =
        r#"writer.write(&format!("if bad { {fail}(\"list to matrix conversion failed\"); }"))"#;
    assert!(trap_literal_hits(good, Language::Rust, &core, &functions).is_empty());
}

#[test]
fn planted_python_conversion_label_is_detected() {
    let (core, functions) = planted_words_and_tables();
    let latin = r#"writer.writeln("    words = {\"i\": \"numerus\"}");"#;
    assert_eq!(
        hit_words(python_conversion_label_hits(latin, &core, &functions)),
        ["numerus"]
    );
    let english = r#"writer.writeln("    words = {\"i\": \"integer\"}");"#;
    assert!(python_conversion_label_hits(english, &core, &functions).is_empty());
}

#[test]
fn planted_homographs_are_enforced_only_inside_trap_calls() {
    let (core, functions) = planted_words_and_tables();
    let outside = r#"let reason = "does not fit in the carrier width";"#;
    assert!(gate_hits(outside, Language::Rust, &core, &functions).is_empty());
    assert_eq!(
        hit_words(gate_hits(
            r#"throw raise("ratio", 70)"#,
            Language::TypeScript,
            &core,
            &functions
        )),
        ["ratio"]
    );
    let inside = r#"faberFail("does not fit in the carrier width");"#;
    assert_eq!(
        hit_words(gate_hits(inside, Language::Rust, &core, &functions)),
        ["in"]
    );
    for (source, language) in [
        ("raise FaberError(`no lanes in pool`)", Language::TypeScript),
        (r#"emit("(error \"broken in transit\" 2)")"#, Language::Rust),
        (
            r#"format!("(faber-trap \"out of range in axis\")")"#,
            Language::Rust,
        ),
    ] {
        assert_eq!(
            hit_words(gate_hits(source, language, &core, &functions)),
            ["in"],
            "{source}"
        );
    }
    // The s-expression's closing parenthesis must end trap context; later
    // English prose is not an argument of the error form.
    let sexp = "(error \"in\" (detail 1))\n(display \"in\")";
    assert_eq!(
        hit_words(gate_hits(sexp, Language::Rust, &core, &functions)),
        ["in"]
    );
    // Multiline s-expressions end at their closing parenthesis, not the line.
    let sexp = "(faber-trap\n \"in\")\n(display \"in\")";
    assert_eq!(
        hit_words(gate_hits(sexp, Language::Rust, &core, &functions)),
        ["in"]
    );
    let same_line = "(faber-trap \"in\") (display \"in\")";
    assert_eq!(
        hit_words(gate_hits(same_line, Language::Rust, &core, &functions)),
        ["in"]
    );
    // The same prose inside a decoded C trap argument is trap context too.
    let embedded = r#"format!("faber_trap(\"width in excess\");")"#;
    assert_eq!(
        hit_words(gate_hits(embedded, Language::Rust, &core, &functions)),
        ["in"]
    );
}

#[test]
fn planted_inline_cfg_test_modules_are_stripped() {
    let (core, functions) = planted_words_and_tables();
    let source = "fn f() { crate::trap::fail(\"numerus\"); }\n\
        #[cfg(test)]\n\
        mod tests {\n\
        #[test]\n\
        fn t() {\n\
        let brace = \"}\"; // }\n\
        let raw = r###\"\" } \"\"###;\n\
        let letter = 'x'; let underscore = '_'; let escaped = '\\'';\n\
        let borrowed: &'a str = \"test\";\n\
        faberFail(\"numerus overflow\");\n\
        }\n\
        }\n\
        #[cfg(test)]\n\
        #[path = \"tensor_test.rs\"]\n\
        mod tensor_test;\n\
        fn production() { crate::trap::fail(\"numerus\"); }\n";
    let stripped = strip_cfg_test_modules(source);
    assert!(!stripped.contains("numerus overflow"));
    assert_eq!(
        hit_words(gate_hits(&stripped, Language::Rust, &core, &functions)),
        ["numerus", "numerus"]
    );
}

#[test]
fn cfg_test_markers_in_literals_and_comments_do_not_hide_production() {
    let (core, functions) = planted_words_and_tables();
    let source = r##"
        // #[cfg(test)] mod hidden { }
        const EXAMPLE: &str = "#[cfg(test)] mod hidden {}";
        const RAW: &str = r#"#[cfg(test)] mod hidden {}"#;
        fn production() { crate::trap::fail("numerus"); }
    "##;
    let stripped = strip_cfg_test_modules(source);
    assert_eq!(stripped, source);
    assert_eq!(
        hit_words(gate_hits(&stripped, Language::Rust, &core, &functions)),
        ["numerus"]
    );
}

#[test]
fn planted_intrinsic_words_are_detected() {
    let (core, functions) = planted_words_and_tables();
    for word in ["accipe", "ponde"] {
        let source = format!("crate::trap::fail(\"{word}\");");
        assert_eq!(
            hit_words(gate_hits(&source, Language::Rust, &core, &functions)),
            [word]
        );
    }
}

#[test]
fn retired_tensor_construction_word_is_not_runtime_prose() {
    let words = HashSet::from(["structa".to_owned()]);
    assert_eq!(
        literal_violations("tensor structa element count", &words),
        ["structa"]
    );
    assert!(
        literal_violations("tensor construction and structa_helper list<b8>", &words).is_empty()
    );
    let root = workspace_root();
    for (file, language) in [
        ("runtime/typescript/tensor.ts", Language::TypeScript),
        (
            "runtime/swift/Sources/FaberRuntime/Tensor.swift",
            Language::Rust,
        ),
        ("crates/radix-hir-python/src/decl.rs", Language::Rust),
        ("crates/radix-runtime-contract/src/trap.rs", Language::Rust),
    ] {
        let source = fs::read_to_string(root.join(file)).unwrap();
        for (_, literal) in quoted_literals(&source, language) {
            assert!(
                literal_violations(&literal, &words).is_empty(),
                "{file}: {literal}"
            );
        }
    }
}

// These interpreter details reach the package diagnostic and device trap boundary.
// Check the message argument only; the following legacy issue is an identity.
fn interpreter_internal_detail_hits(source: &str, words: &HashSet<String>) -> Vec<String> {
    let mut hits = Vec::new();
    let chars: Vec<_> = source.char_indices().collect();
    for callee in [
        "RunnerError::internal(",
        "super::internal_with_legacy_issue(",
    ] {
        for (offset, _) in source.match_indices(callee) {
            let open = offset + callee.len() - 1;
            let Some(end) = balanced_end(&chars, open, Language::Rust) else {
                continue;
            };
            let tail = &source[open + 1..end];
            if let Some((_, detail)) = quoted_literals(tail, Language::Rust).first() {
                hits.extend(literal_violations(detail, words));
            }
        }
    }
    hits
}

#[test]
fn interpreter_internal_details_are_english() {
    let root = workspace_root();
    let words = core_words(&fs::read_to_string(root.join("locale/en/pack.toml")).unwrap());
    for file in ["bits_list.rs", "complex.rs"] {
        let source = fs::read_to_string(
            root.join("crates/radix-mir-interpreter/src/conversio")
                .join(file),
        )
        .unwrap();
        assert_eq!(
            interpreter_internal_detail_hits(&source, &words),
            Vec::<String>::new(),
            "{file}"
        );
    }
    assert_eq!(
        interpreter_internal_detail_hits(
            "RunnerError::internal(span, \"bounded lista requires a literal capacity\")",
            &words
        ),
        ["lista"]
    );
    assert!(interpreter_internal_detail_hits("super::internal_with_legacy_issue(span, \"bounded list requires a literal capacity\", \"runner_bounded_lista\".to_owned())", &words).is_empty());
    assert_eq!(
        interpreter_internal_detail_hits(
            "RunnerError::internal(span, format!(\"bits list to textus conversio failed: {value}\"))",
            &words
        ),
        ["textus", "conversio"]
    );
    assert!(
        interpreter_internal_detail_hits(
            "RunnerError::internal(span, \"list<b8> ascii inf decimal d64\")",
            &words
        )
        .is_empty()
    );
    assert!(
        interpreter_internal_detail_hits(
            "RunnerError::internal(span, message); let x = \"lista\";",
            &words
        )
        .is_empty()
    );
}

// These gather messages are interpolated before reaching the trap boundary.
fn tensor_gather_text_hits(source: &str, words: &HashSet<String>) -> Vec<String> {
    quoted_literals(source, Language::Rust)
        .into_iter()
        .filter(|(_, text)| text.starts_with("tensor gather id is not"))
        .flat_map(|(_, text)| literal_violations(&text, words))
        .collect()
}

#[test]
fn tensor_gather_trap_text_is_english() {
    let root = workspace_root();
    let words = core_words(&fs::read_to_string(root.join("locale/en/pack.toml")).unwrap());
    for file in [
        "crates/radix-runtime-contract/src/trap.rs",
        "runtime/clif/src/tensor.rs",
        "crates/faber/src/package/clif_tensor_indexed.rs",
        "crates/faber/src/package/clif_tensor_rows.rs",
        "crates/radix-mir-interpreter/src/runtime/tensor_layers.rs",
    ] {
        let source = fs::read_to_string(root.join(file)).unwrap();
        assert!(
            tensor_gather_text_hits(&source, &words).is_empty(),
            "{file}"
        );
    }
    assert_eq!(
        tensor_gather_text_hits(
            r#"format!("tensor gather id is not numerus: {value:?}")"#,
            &words
        ),
        ["numerus"]
    );
    assert!(
        tensor_gather_text_hits(
            r#"format!("tensor gather id is not an integer: {value:?}")"#,
            &words
        )
        .is_empty()
    );
}

// CLIF's native runtime and package bridge use the same fixed-English boundary.
#[test]
fn clif_trap_calls_use_english() {
    let root = workspace_root();
    let pack = fs::read_to_string(root.join("locale/en/pack.toml")).unwrap();
    let core = core_words(&pack);
    let no_collisions = HashSet::new();
    for path in [
        "runtime/clif/src",
        "crates/radix-mir-clif/src/lower",
        "crates/faber/src/package/clif_device.rs",
        "crates/faber/src/package/clif_device_cells.rs",
    ] {
        for file in production_sources(&root.join(path), &["rs"]).unwrap() {
            let source = strip_cfg_test_modules(&fs::read_to_string(&file).unwrap());
            let hits = trap_literal_hits(&source, Language::Rust, &core, &no_collisions);
            assert!(hits.is_empty(), "{}: {hits:?}", file.display());
        }
    }
    let hits = |source| {
        hit_words(trap_literal_hits(
            source,
            Language::Rust,
            &core,
            &no_collisions,
        ))
    };
    assert_eq!(
        hits(r#"trap(arena, "device bridge genus cell metadata")"#),
        ["genus"]
    );
    assert_eq!(
        hits(r#"self.trap_if(failed, &format!("itera failed: {count}"))"#),
        ["itera"]
    );
    assert!(hits(r#"let key = "genus"; exact_trap("list<b8> ascii inf decimal d64")"#).is_empty());
}
