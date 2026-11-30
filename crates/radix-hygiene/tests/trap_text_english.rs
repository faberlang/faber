//! Building blocks for checking trap literals against the English pack's Latin keys.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Cargo runs integration tests from the package directory, so resolve the
/// workspace at runtime: a shared target directory can reuse a test binary
/// built in a removed checkout, whose baked-in manifest directory is gone.
fn workspace_root() -> PathBuf {
    std::env::current_dir()
        .expect("current package directory")
        .join("../..")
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

// Check constant initializers separately from the Latin input keys in type_word.
fn contract_constant_violations(source: &str, words: &HashSet<String>) -> Vec<String> {
    let mut in_constant = false;
    let mut declaration = String::new();
    let mut hits = Vec::new();
    for line in source.lines() {
        if !in_constant
            && line.trim_start().starts_with("pub const ")
            && !line.trim_start().starts_with("pub const CALLER_LABELS:")
        {
            in_constant = true;
        }
        if in_constant {
            declaration.push_str(line);
            declaration.push('\n');
            if line.contains(';') {
                hits.extend(violations(&declaration, words));
                declaration.clear();
                in_constant = false;
            }
        }
    }
    hits
}

#[test]
fn contract_trap_constants_are_english() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut words = pack_words(&fs::read_to_string(root.join("locale/en/pack.toml")).unwrap());
    // These canonical type labels are unambiguous in runtime prose. Other pack
    // keys include ordinary English words such as "in" and "be".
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
    let hits = contract_constant_violations(text, &words);
    assert!(
        hits.is_empty(),
        "Latin words in contract constants: {hits:?}"
    );
}

#[test]
fn contract_constant_scan_detects_multiline_literals() {
    let words = HashSet::from(["numerus".to_owned(), "itera".to_owned()]);
    let source = "pub const BAD: &str =\n    \"numerus overflow\";\npub const GOOD: &str = \"integer overflow\";\n// pub const COMMENT: &str = \"itera\";\n";
    assert_eq!(contract_constant_violations(source, &words), ["numerus"]);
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
    let words = pack_words(&pack);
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
