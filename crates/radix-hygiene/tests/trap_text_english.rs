//! Building blocks for checking trap literals against the English pack's Latin keys.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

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

// Extract quoted literals from a Rust-like source, skipping comments and
// character literals. Other source languages still need their own lexing rules.
fn quoted_literals(source: &str) -> Vec<String> {
    let mut chars = source.chars().peekable();
    let mut literals = Vec::new();
    while let Some(ch) = chars.next() {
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
            'r' if chars.peek() == Some(&'"') || chars.peek() == Some(&'#') => {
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
                    literals.push(literal);
                }
            }
            '\'' => {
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
            '"' => {
                let mut literal = String::new();
                while let Some(c) = chars.next() {
                    if c == '"' {
                        break;
                    }
                    if c == '\\' {
                        if let Some(escaped) = chars.next() {
                            match escaped {
                                'n' => literal.push('\n'),
                                'r' => literal.push('\r'),
                                't' => literal.push('\t'),
                                '0' => literal.push('\0'),
                                '\\' | '\'' | '"' => literal.push(escaped),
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
                                '\r' if chars.peek() == Some(&'\n') => {
                                    chars.next();
                                    while chars.peek().is_some_and(|c| c.is_ascii_whitespace()) {
                                        chars.next();
                                    }
                                }
                                '\n' => {
                                    while chars.peek().is_some_and(|c| c.is_ascii_whitespace()) {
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
                literals.push(literal);
            }
            _ => {}
        }
    }
    literals
}

fn violations(source: &str, words: &HashSet<String>) -> Vec<String> {
    quoted_literals(source)
        .into_iter()
        .flat_map(|literal| {
            literal
                .split(|c: char| c != '_' && !c.is_alphanumeric())
                .filter(|word| words.contains(*word))
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .collect()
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
