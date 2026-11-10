use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

const BUDGETS: &str = include_str!("naming_budgets.toml");
const ROWLESS_LATIN_STEMS: &[&str] = &[
    "octeti",
    "forma",
    "exemplum",
    "nativum",
    "proba",
    "assertio",
    // Additional rowless Latin words found in Rust identifiers.
    "causa",
    "exempla",
    "figura",
    "genera",
    "membrum",
    "nexum",
    "nuntius",
    "punctum",
    "signum",
    "structa",
    "activatio",
];

#[test]
fn declaration_scan_covers_functions_types_modules_variants_and_test_names() {
    let source = r"
        mod rowless_module {
            fn emit_filum_sum() {}
            struct OctetiBuffer;
            enum Fixture {
                #[cfg(test)] LatinVariant { value: u8 },
                PlainVariant,
                TupleVariant(u8),
            }
            #[test]
            fn rowless_test_name() {}
        }
    ";
    let scrubbed = radix_hygiene::scrub_rust_source(source);
    let names = declaration_identifiers(&scrubbed);

    for expected in [
        "rowless_module",
        "emit_filum_sum",
        "OctetiBuffer",
        "Fixture",
        "LatinVariant",
        "PlainVariant",
        "TupleVariant",
        "rowless_test_name",
    ] {
        assert!(
            names.iter().any(|name| name == expected),
            "missing {expected}: {names:?}"
        );
    }
}

#[test]
fn spelling_matcher_uses_word_boundaries_and_omits_placeholders() {
    assert!(contains_words("emit_filum_thread", "filum"));
    assert!(contains_words("emitFilumThread", "thread"));
    assert!(!contains_words("emitfilumthread", "filum"));
    assert!(!contains_words(
        &without_placeholders("use {filum} in English"),
        "filum"
    ));
}

#[test]
fn workspace_identifiers_follow_naming_ratchets() {
    let root = workspace_root();
    let pairs = construct_spelling_pairs(&root);
    let identifiers = collect_workspace_identifiers(&root);
    assert!(
        !identifiers.is_empty(),
        "workspace Rust identifier scan found no declarations"
    );

    let identifier_words = identifiers
        .iter()
        .map(|name| words(name))
        .collect::<Vec<_>>();
    let pair_words = pairs
        .iter()
        .map(|(la, en)| (words(la), words(en)))
        .collect::<Vec<_>>();
    let mixed_pairs = identifier_words
        .iter()
        .filter(|identifier| {
            pair_words.iter().any(|(la, en)| {
                contains_sequence(identifier, la) && contains_sequence(identifier, en)
            })
        })
        .count();
    let rowless_words = ROWLESS_LATIN_STEMS
        .iter()
        .map(|stem| words(stem))
        .collect::<Vec<_>>();
    let rowless = identifier_words
        .iter()
        .filter(|identifier| {
            rowless_words
                .iter()
                .any(|stem| contains_sequence(identifier, stem))
        })
        .count();

    println!(
        "naming baselines: mixed_pair_identifiers={mixed_pairs}, rowless_latin_identifiers={rowless}"
    );
    assert_ratchet("mixed_pair_identifiers", mixed_pairs, &root);
    assert_ratchet("rowless_latin_identifiers", rowless, &root);
}

#[test]
fn en_pack_messages_follow_latin_placeholder_ratchet() {
    let root = workspace_root();
    let pairs = construct_spelling_pairs(&root);
    let mut contaminated = Vec::new();
    let pack = root.join("locale/en/pack.toml");

    for (line_number, message) in pack_message_fields(&pack) {
        let outside_placeholders = without_placeholders(&message);
        let matched = pairs
            .iter()
            .map(|(la, _)| la)
            // Very short spellings (for example `non`, `per`, and `de`) are
            // ordinary English words too; matching them mechanically counts
            // unrelated English prose such as "non-negative". This conservative
            // inventory counts unambiguous Latin spellings of five or more
            // letters, using whole-word boundaries.
            .filter(|spelling| spelling.chars().count() >= 5)
            .filter(|spelling| contains_words(&outside_placeholders, spelling))
            .cloned()
            .collect::<BTreeSet<_>>();
        if !matched.is_empty() {
            contaminated.push((line_number, matched));
        }
    }

    let observed = contaminated.len();
    println!("en_message_strings baseline: {observed}");
    let budget = budget("en_message_strings");
    assert!(
        observed <= budget,
        "en pack message/help ratchet exceeded: found {observed} strings, budget {budget}; replace hard-coded la spellings with placeholders. Lines and spellings: {contaminated:?}"
    );
    assert!(
        observed >= budget,
        "en pack message/help count fell to {observed} from budget {budget}; lower en_message_strings in crates/radix-hygiene/tests/naming_budgets.toml"
    );
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("radix-hygiene lives under crates/")
        .to_path_buf()
}

fn budget(name: &str) -> usize {
    BUDGETS
        .lines()
        .filter_map(|line| line.split_once('='))
        .find_map(|(key, value)| {
            (key.trim() == name).then(|| {
                value
                    .trim()
                    .parse()
                    .unwrap_or_else(|_| panic!("invalid {name} value in naming_budgets.toml"))
            })
        })
        .unwrap_or_else(|| panic!("missing {name} in naming_budgets.toml"))
}

fn assert_ratchet(name: &str, observed: usize, root: &Path) {
    let ceiling = budget(name);
    assert!(
        observed <= ceiling,
        "{name} ratchet exceeded: found {observed}, budget {ceiling}; use the internal English spelling and remove rowless Latin words"
    );

    // radix-mir-metal is private-only and omitted by the public export, so its
    // presence distinguishes the private workspace from the exported tree.
    if root.join("crates/radix-mir-metal").is_dir() {
        assert!(
            observed >= ceiling,
            "{name} count fell to {observed} from budget {ceiling}; lower {name} in crates/radix-hygiene/tests/naming_budgets.toml"
        );
    } else {
        let public_floor = budget(&format!("{name}_public_floor"));
        assert!(
            observed >= public_floor,
            "{name} count fell to {observed} from public-export floor {public_floor}; update {name}_public_floor in crates/radix-hygiene/tests/naming_budgets.toml"
        );
    }
}

fn construct_spelling_pairs(root: &Path) -> Vec<(String, String)> {
    let la = pack_rows(&root.join("locale/la/pack.toml"));
    let en = pack_rows(&root.join("locale/en/pack.toml"));
    let mut pairs = BTreeSet::new();
    for (section, key, la_spelling) in la {
        if !matches!(section.as_str(), "keywords" | "types" | "intrinsics") {
            continue;
        }
        if let Some((_, _, en_spelling)) = en
            .iter()
            .find(|(en_section, en_key, _)| en_section == &section && en_key == &key)
            && la_spelling != *en_spelling
        {
            pairs.insert((la_spelling, en_spelling.clone()));
        }
    }
    pairs.into_iter().collect()
}

fn pack_rows(path: &Path) -> Vec<(String, String, String)> {
    let content = fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
    let mut section = String::new();
    let mut rows = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            trimmed[1..trimmed.len() - 1].clone_into(&mut section);
        } else if let Some((key, value)) = trimmed.split_once('=')
            && let Some(value) = parse_toml_string(value.trim())
        {
            rows.push((section.clone(), key.trim().to_owned(), value));
        }
    }
    rows
}

fn pack_message_fields(path: &Path) -> Vec<(usize, String)> {
    let content = fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
    let mut section = String::new();
    let mut messages = Vec::new();
    for (index, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            trimmed[1..trimmed.len() - 1].clone_into(&mut section);
        } else if section.starts_with("diagnostics.")
            && let Some((key, value)) = trimmed.split_once('=')
            && matches!(key.trim(), "message" | "help")
            && let Some(value) = parse_toml_string(value.trim())
        {
            messages.push((index + 1, value));
        }
    }
    messages
}

/// Parse the single-line TOML basic/literal strings used for pack rows and templates.
fn parse_toml_string(value: &str) -> Option<String> {
    let quote = value.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let mut chars = value[quote.len_utf8()..].chars();
    let mut result = String::new();
    while let Some(ch) = chars.next() {
        if ch == quote {
            return Some(result);
        }
        if quote == '"' && ch == '\\' {
            let escaped = chars.next()?;
            result.push(match escaped {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                'b' => '\u{0008}',
                'f' => '\u{000c}',
                other => other,
            });
        } else {
            result.push(ch);
        }
    }
    None
}

fn without_placeholders(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut in_placeholder = false;
    for ch in text.chars() {
        match ch {
            '{' if !in_placeholder => in_placeholder = true,
            '}' if in_placeholder => in_placeholder = false,
            _ if !in_placeholder => result.push(ch),
            _ => {}
        }
    }
    result
}

/// Match a spelling as underscore/camel-case-delimited identifier words or prose words.
fn contains_words(text: &str, spelling: &str) -> bool {
    contains_sequence(&words(text), &words(spelling))
}

fn contains_sequence(text: &[String], spelling: &[String]) -> bool {
    !spelling.is_empty()
        && text
            .windows(spelling.len())
            .any(|window| window == spelling)
}

fn words(text: &str) -> Vec<String> {
    let chars = text.chars().collect::<Vec<_>>();
    let mut result = Vec::new();
    let mut word = String::new();
    for (index, ch) in chars.iter().copied().enumerate() {
        if !ch.is_ascii_alphanumeric() {
            if !word.is_empty() {
                result.push(word.to_ascii_lowercase());
                word.clear();
            }
            continue;
        }
        if ch.is_ascii_uppercase() && !word.is_empty() {
            let previous = chars[index - 1];
            let next_is_lower = chars.get(index + 1).is_some_and(char::is_ascii_lowercase);
            if previous.is_ascii_lowercase()
                || previous.is_ascii_digit()
                || (previous.is_ascii_uppercase() && next_is_lower)
            {
                result.push(word.to_ascii_lowercase());
                word.clear();
            }
        }
        word.push(ch);
    }
    if !word.is_empty() {
        result.push(word.to_ascii_lowercase());
    }
    result
}

#[derive(Debug)]
struct Token {
    text: String,
    identifier: bool,
}

fn collect_workspace_identifiers(root: &Path) -> Vec<String> {
    let mut files = Vec::new();
    collect_rust_files(root, &mut files);
    files.sort();
    let mut identifiers = Vec::new();
    for path in files {
        let Ok(source) = fs::read_to_string(&path) else {
            continue;
        };
        let scrubbed = radix_hygiene::scrub_rust_source(&source);
        identifiers.extend(declaration_identifiers(&scrubbed));
    }
    identifiers
}

fn collect_rust_files(directory: &Path, files: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            if path.file_name().is_some_and(|name| {
                matches!(
                    name.to_str(),
                    Some(".git" | "target" | ".claude" | ".codex")
                )
            }) {
                continue;
            }
            collect_rust_files(&path, files);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            files.push(path);
        }
    }
}

fn declaration_identifiers(source: &str) -> Vec<String> {
    let tokens = rust_tokens(source);
    let mut result = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        let next = tokens.get(index + 1);
        if matches!(
            token.text.as_str(),
            "fn" | "mod" | "struct" | "enum" | "union" | "trait" | "type"
        ) && let Some(name) = next.filter(|token| token.identifier)
        {
            result.push(name.text.clone());
        }
        if token.text == "enum" {
            result.extend(enum_variants(&tokens, index));
        }
    }
    result
}

fn enum_variants(tokens: &[Token], enum_index: usize) -> Vec<String> {
    let Some(open) = tokens
        .iter()
        .enumerate()
        .skip(enum_index + 2)
        .find_map(|(index, token)| (token.text == "{").then_some(index))
    else {
        return Vec::new();
    };
    let mut depth = 1_usize;
    let mut segment_start = open + 1;
    let mut variants = Vec::new();
    for index in open + 1..tokens.len() {
        match tokens[index].text.as_str() {
            "{" | "(" | "[" => depth += 1,
            "}" => {
                depth -= 1;
                if depth == 0 {
                    if let Some(name) = first_variant_name(&tokens[segment_start..index]) {
                        variants.push(name);
                    }
                    return variants;
                }
            }
            ")" | "]" => depth = depth.saturating_sub(1),
            "," if depth == 1 => {
                if let Some(name) = first_variant_name(&tokens[segment_start..index]) {
                    variants.push(name);
                }
                segment_start = index + 1;
            }
            _ => {}
        }
    }
    variants
}

fn first_variant_name(segment: &[Token]) -> Option<String> {
    let mut index = 0;
    while index < segment.len() {
        if segment[index].text == "#"
            && segment
                .get(index + 1)
                .is_some_and(|token| token.text == "[")
        {
            index += 2;
            let mut depth = 1_usize;
            while index < segment.len() && depth > 0 {
                match segment[index].text.as_str() {
                    "[" => depth += 1,
                    "]" => depth -= 1,
                    _ => {}
                }
                index += 1;
            }
        } else if segment[index].identifier {
            return Some(segment[index].text.clone());
        } else {
            index += 1;
        }
    }
    None
}

fn rust_tokens(source: &str) -> Vec<Token> {
    let bytes = source.as_bytes();
    let mut tokens = Vec::new();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index].is_ascii_whitespace() {
            index += 1;
        } else if bytes[index].is_ascii_alphabetic() || bytes[index] == b'_' {
            let start = index;
            index += 1;
            while index < bytes.len()
                && (bytes[index].is_ascii_alphanumeric() || bytes[index] == b'_')
            {
                index += 1;
            }
            tokens.push(Token {
                text: source[start..index].to_owned(),
                identifier: true,
            });
        } else if bytes[index].is_ascii() {
            tokens.push(Token {
                text: char::from(bytes[index]).to_string(),
                identifier: false,
            });
            index += 1;
        } else {
            // UTF-8 punctuation and glyphs are irrelevant to Rust declaration names or braces.
            index += 1;
        }
    }
    tokens
}
