//! Public-export eligibility policy for embedded corpus paths.
//!
//! In a `radix` checkout, rules are parsed directly from
//! `scripta/export-public/paths.txt` so the build tracks export-policy changes
//! automatically. In an exported public mirror (where `scripta/export-public/`
//! is not shipped), `export.py` has already stripped all private paths, so
//! every present file under [`PUBLIC_CORPUS_SUITES`] is permitted.

use std::fs;
use std::path::Path;

/// Public-eligible corpus suites under `corpus/`. Private suites (`behavior`,
/// `device`, `baselines`, etc.) are never scanned or watched by `build.rs`.
pub const PUBLIC_CORPUS_SUITES: &[&str] = &["reference", "norma", "product"];

/// Authoritative public-export eligibility rules for `corpus/` paths.
pub enum PublicCorpusPolicy {
    /// Enforced against parsed `corpus/` rules from `scripta/export-public/paths.txt`.
    Rules(Vec<CorpusPathRule>),
    /// Exported public tree without `scripta/export-public/paths.txt`.
    ExportedPublicTree,
}

pub enum CorpusPathRule {
    /// Plain path rule (directory prefix ending in `/`, or exact corpus-relative file).
    Prefix(String),
    /// `regex:^corpus/<prefix>(?!<excluded>)` rule parsed from `paths.txt`.
    PrefixExcluding {
        prefix: String,
        excluded: Vec<String>,
    },
}

/// Private-tree markers absent from the public export (matching
/// `explain_test::private_workspace` and `scripta/export-public/paths.txt`).
const PRIVATE_TREE_MARKERS: &[&str] = &[
    "crates/radix-hir-rust",
    "corpus/behavior",
    "corpus/reference/kernel/cuda",
];

impl PublicCorpusPolicy {
    pub fn load(repo_root: &Path) -> Self {
        let policy_path = repo_root.join("scripta/export-public/paths.txt");
        if !policy_path.is_file() {
            let private_marker = PRIVATE_TREE_MARKERS
                .iter()
                .find(|marker| repo_root.join(marker).exists());
            assert!(
                private_marker.is_none(),
                "open-core boundary policy {} is missing in a private checkout (found private marker {:?})",
                policy_path.display(),
                private_marker
            );
            return Self::ExportedPublicTree;
        }
        println!("cargo:rerun-if-changed={}", policy_path.display());
        let text = fs::read_to_string(&policy_path).unwrap_or_else(|err| {
            panic!("read {}: {err}", policy_path.display());
        });
        let mut rules = Vec::new();
        for (line_no, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(rest) = line.strip_prefix("corpus/") {
                rules.push(CorpusPathRule::Prefix(rest.to_owned()));
            } else if let Some(regex_body) = line.strip_prefix("regex:")
                && (regex_body.starts_with("^corpus/") || regex_body.starts_with("^(corpus/"))
            {
                rules.push(parse_corpus_regex_rule(regex_body, line_no + 1));
            }
        }
        assert!(
            !rules.is_empty(),
            "no corpus/ rules found in {}",
            policy_path.display()
        );
        Self::Rules(rules)
    }

    /// Whether `corpus_rel` (relative to `corpus/`, forward-slash separated) is
    /// permitted in the public export.
    pub fn allows(&self, corpus_rel: &str) -> bool {
        match self {
            Self::ExportedPublicTree => PUBLIC_CORPUS_SUITES
                .iter()
                .any(|suite| corpus_rel.starts_with(&format!("{suite}/"))),
            Self::Rules(rules) => rules.iter().any(|rule| rule.matches(corpus_rel)),
        }
    }
}

impl CorpusPathRule {
    fn matches(&self, corpus_rel: &str) -> bool {
        match self {
            Self::Prefix(rule) => {
                if rule.ends_with('/') {
                    corpus_rel.starts_with(rule)
                } else {
                    corpus_rel == rule
                }
            }
            Self::PrefixExcluding { prefix, excluded } => {
                let Some(tail) = corpus_rel.strip_prefix(prefix) else {
                    return false;
                };
                !excluded.iter().any(|ex| {
                    if ex.ends_with('/') {
                        tail.starts_with(ex)
                    } else {
                        tail == ex || tail.starts_with(ex)
                    }
                })
            }
        }
    }
}

/// Parse `^corpus/<prefix>(?!<neg_expr>)$?` from `scripta/export-public/paths.txt`.
///
/// Panics loudly on any unrecognized `corpus/` regex syntax so export-policy
/// changes can never silently misclassify private content.
fn parse_corpus_regex_rule(regex_body: &str, line_no: usize) -> CorpusPathRule {
    let body = regex_body.strip_suffix('$').unwrap_or(regex_body);
    let rest = body.strip_prefix("^corpus/").unwrap_or_else(|| {
        panic!(
            "unsupported corpus regex in scripta/export-public/paths.txt:{line_no}: {regex_body}"
        )
    });
    if let Some((prefix, neg_tail)) = rest.split_once("(?!") {
        let neg_expr = neg_tail.strip_suffix(')').unwrap_or_else(|| {
            panic!(
                "unclosed negative lookahead in scripta/export-public/paths.txt:{line_no}: {regex_body}"
            )
        });
        assert!(
            is_simple_regex_literal(prefix),
            "unsupported prefix syntax in scripta/export-public/paths.txt:{line_no}: {regex_body}"
        );
        let excluded = expand_regex_alternations(neg_expr, line_no, regex_body);
        return CorpusPathRule::PrefixExcluding {
            prefix: unescape_regex_literal(prefix),
            excluded,
        };
    }
    assert!(
        is_simple_regex_literal(rest),
        "unsupported corpus regex in scripta/export-public/paths.txt:{line_no}: {regex_body}"
    );
    CorpusPathRule::Prefix(unescape_regex_literal(rest))
}

fn is_simple_regex_literal(text: &str) -> bool {
    let mut escaped = false;
    for ch in text.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if matches!(
            ch,
            '(' | ')' | '[' | ']' | '{' | '}' | '|' | '*' | '+' | '?' | '^' | '$' | '.'
        ) {
            return false;
        }
    }
    !escaped
}

fn unescape_regex_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut escaped = false;
    for ch in text.chars() {
        if escaped {
            out.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else {
            out.push(ch);
        }
    }
    out
}

/// Expand a simple literal/group/alternation regex like `kernel/(cuda/|cross/)`
/// into concrete excluded prefixes. Panics on unsupported regex metacharacters.
fn expand_regex_alternations(expr: &str, line_no: usize, full: &str) -> Vec<String> {
    let mut results = Vec::new();
    for branch in split_top_level_alternations(expr, line_no, full) {
        results.extend(expand_regex_concat(branch, line_no, full));
    }
    results
}

fn split_top_level_alternations<'a>(expr: &'a str, line_no: usize, full: &str) -> Vec<&'a str> {
    let mut branches = Vec::new();
    let mut depth = 0usize;
    let mut escaped = false;
    let mut start = 0usize;
    for (idx, ch) in expr.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' => escaped = true,
            '(' => depth += 1,
            ')' => {
                assert!(
                    depth > 0,
                    "unbalanced ')' in scripta/export-public/paths.txt:{line_no}: {full}"
                );
                depth -= 1;
            }
            '|' if depth == 0 => {
                branches.push(&expr[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    assert!(
        depth == 0 && !escaped,
        "unbalanced regex in scripta/export-public/paths.txt:{line_no}: {full}"
    );
    branches.push(&expr[start..]);
    branches
}

fn expand_regex_concat(branch: &str, line_no: usize, full: &str) -> Vec<String> {
    let mut acc = vec![String::new()];
    let mut idx = 0usize;
    let bytes = branch.as_bytes();
    while idx < bytes.len() {
        let ch = branch[idx..].chars().next().expect("char at boundary");
        if ch == '(' {
            let group_start = idx + 1;
            let mut depth = 1usize;
            let mut escaped = false;
            let mut group_end = None;
            for (rel, inner_ch) in branch[group_start..].char_indices() {
                if escaped {
                    escaped = false;
                    continue;
                }
                match inner_ch {
                    '\\' => escaped = true,
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 {
                            group_end = Some(group_start + rel);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let end = group_end.unwrap_or_else(|| {
                panic!("unclosed '(' in scripta/export-public/paths.txt:{line_no}: {full}")
            });
            let inner = &branch[group_start..end];
            assert!(
                !inner.starts_with('?'),
                "unsupported regex group in scripta/export-public/paths.txt:{line_no}: {full}"
            );
            let expansions = expand_regex_alternations(inner, line_no, full);
            let mut next = Vec::with_capacity(acc.len() * expansions.len());
            for prefix in &acc {
                for suffix in &expansions {
                    next.push(format!("{prefix}{suffix}"));
                }
            }
            acc = next;
            idx = end + 1;
        } else if ch == '\\' {
            idx += 1;
            let esc = branch[idx..].chars().next().unwrap_or_else(|| {
                panic!("dangling escape in scripta/export-public/paths.txt:{line_no}: {full}")
            });
            for item in &mut acc {
                item.push(esc);
            }
            idx += esc.len_utf8();
        } else {
            assert!(
                !matches!(
                    ch,
                    '[' | ']' | '{' | '}' | '*' | '+' | '?' | '^' | '$' | '.'
                ),
                "unsupported regex metacharacter {ch:?} in scripta/export-public/paths.txt:{line_no}: {full}"
            );
            for item in &mut acc {
                item.push(ch);
            }
            idx += ch.len_utf8();
        }
    }
    acc
}
