//! Deterministic, collision-free flat URL slugs for `faber explain` entries.
//!
//! Converts canonical display terms (including non-ASCII operator glyphs and compound type forms)
//! into pure ASCII `[a-z0-9-]` slugs suitable for `/releases/current/explain/<slug>`.
//!
//! Slug assignment is total and never fails: unlisted glyphs fall back to `u<hex>` codepoint
//! tags, and any base-slug collisions auto-disambiguate deterministically (preserving an exact
//! bare lowercase ASCII word when one exists, appending `-<kind>` to colliding entries, and
//! falling back to numeric suffixes if needed). No files, locales, or processes are accessed.

use crate::explain::{Entry, Kind};
use std::collections::{BTreeMap, BTreeSet};

/// Compute the raw ASCII base slug for one display term before registry-wide disambiguation.
///
/// The result is always non-empty and restricted to `[a-z0-9-]` without leading, trailing, or
/// repeated hyphens. Unlisted non-ASCII characters fall back to `u<hex>` so newly introduced
/// operators never produce empty slugs.
#[must_use]
pub fn base_slug(term: &str) -> String {
    if let Some(exact) = exact_term_override(term) {
        return exact.to_owned();
    }

    let mut segments: Vec<String> = Vec::new();
    let mut buf = String::new();
    for ch in term.chars() {
        if ch.is_ascii_alphanumeric() {
            buf.push(ch.to_ascii_lowercase());
        } else if !ch.is_ascii() {
            flush_segment(&mut buf, &mut segments);
            if let Some(name) = glyph_name(ch) {
                segments.push(name.to_owned());
            } else {
                segments.push(format!("u{:04x}", u32::from(ch)));
            }
        } else {
            flush_segment(&mut buf, &mut segments);
        }
    }
    flush_segment(&mut buf, &mut segments);

    if !segments.is_empty() {
        return segments.join("-");
    }

    let fallback: Vec<String> = term
        .chars()
        .filter(|ch| !ch.is_whitespace())
        .map(|ch| {
            ascii_punct_name(ch).map_or_else(|| format!("u{:02x}", u32::from(ch)), str::to_owned)
        })
        .collect();
    if fallback.is_empty() {
        "entry".to_owned()
    } else {
        fallback.join("-")
    }
}

/// Assign unique, deterministic flat ASCII slugs to every canonical entry in `entries`.
///
/// Non-canonical entries (such as legacy redirects) receive an empty slug so only canonical
/// reference pages claim URL slugs. Collisions are resolved deterministically without returning
/// an error:
/// 1. If a single colliding entry's exact term equals the base slug (for example `range` vs
///    `‥`, or `bits` vs `Bits`), that entry keeps the bare slug and the others gain `-<kind>`.
/// 2. Otherwise every entry in the colliding group gains `-<kind>`.
/// 3. If a candidate still collides with an earlier assigned slug, `-2`, `-3`, … is appended in
///    deterministic `(candidate, term)` order.
pub fn assign_slugs(entries: &mut [Entry]) {
    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, entry) in entries.iter_mut().enumerate() {
        entry.slug.clear();
        if !entry.canonical {
            continue;
        }
        groups.entry(base_slug(&entry.term)).or_default().push(idx);
    }

    // Build initial candidates; mark exact bare-term winners so they claim their slug first.
    let mut planned: Vec<(bool, String, String, usize)> = Vec::new();
    for (base, indices) in groups {
        if indices.len() == 1 {
            let idx = indices[0];
            let is_exact = entries[idx].term == base;
            planned.push((!is_exact, base, entries[idx].term.clone(), idx));
            continue;
        }

        let exact_matches: Vec<usize> = indices
            .iter()
            .copied()
            .filter(|&idx| entries[idx].term == base)
            .collect();
        let exact_winner = (exact_matches.len() == 1).then(|| exact_matches[0]);

        for idx in indices {
            if exact_winner == Some(idx) {
                planned.push((false, base.clone(), entries[idx].term.clone(), idx));
            } else {
                let qualified = format!("{base}-{}", kind_slug(entries[idx].kind));
                planned.push((true, qualified, entries[idx].term.clone(), idx));
            }
        }
    }

    // Sort deterministically: exact bare matches first, then candidate slug, then raw term.
    planned.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| left.1.cmp(&right.1))
            .then_with(|| left.2.cmp(&right.2))
    });

    let mut used: BTreeSet<String> = BTreeSet::new();
    for (_, candidate, _, idx) in planned {
        if used.insert(candidate.clone()) {
            entries[idx].slug = candidate;
            continue;
        }
        let mut suffix: usize = 2;
        loop {
            let disambiguated = format!("{candidate}-{suffix}");
            if used.insert(disambiguated.clone()) {
                entries[idx].slug = disambiguated;
                break;
            }
            suffix = suffix.saturating_add(1);
        }
    }
}

fn flush_segment(buf: &mut String, segments: &mut Vec<String>) {
    if !buf.is_empty() {
        segments.push(std::mem::take(buf));
    }
}

/// Stable kebab-case kind suffix used only when auto-disambiguating a slug collision.
fn kind_slug(kind: Kind) -> &'static str {
    match kind {
        Kind::Keyword => "keyword",
        Kind::Operator => "operator",
        Kind::Annotation => "annotation",
        Kind::Literal => "literal",
        Kind::Type => "type",
        Kind::Modifier => "modifier",
        Kind::Legacy => "legacy",
        Kind::Concept => "concept",
        Kind::Conversion => "conversion",
    }
}

/// Exact overrides for standalone ASCII operator tokens where punctuation is the whole term.
fn exact_term_override(term: &str) -> Option<&'static str> {
    match term {
        "<" => Some("angle-open"),
        ">" => Some("angle-close"),
        "+" => Some("plus"),
        "=" => Some("equals"),
        "@" => Some("annotation"),
        "/" => Some("slash"),
        "[]" => Some("empty-list"),
        "!(" => Some("bang-paren"),
        "!." => Some("bang-dot"),
        "![" => Some("bang-bracket"),
        "?(" => Some("question-paren"),
        "?." => Some("question-dot"),
        "?[" => Some("question-bracket"),
        _ => None,
    }
}

/// English-first canonical slug names for Faber's non-ASCII glyphs.
fn glyph_name(ch: char) -> Option<&'static str> {
    match ch {
        '§' => Some("text-hole"),
        '¬' => Some("logical-not"),
        '¶' => Some("pilcrow"),
        '×' => Some("cross"),
        '÷' => Some("obelus"),
        'π' => Some("pi"),
        '‥' => Some("range"),
        '…' => Some("ellipsis"),
        '⁇' => Some("coalesce-glyph"),
        'ⅈ' => Some("imaginary"),
        '←' => Some("assign"),
        '↑' => Some("post-inc"),
        '→' => Some("arrow"),
        '↓' => Some("post-dec"),
        '↞' => Some("conversion-shaped-assign"),
        '↠' => Some("conversion-shaped"),
        '↢' => Some("await-assign"),
        '↤' => Some("conversion-assign"),
        '↦' => Some("conversion"),
        '⇇' => Some("transfer"),
        '⇐' => Some("bitwise-shl"),
        '⇒' => Some("bitwise-shr"),
        '⇜' => Some("sink-into"),
        '⇥' => Some("exit-arrow"),
        '∀' => Some("for-all"),
        '∃' => Some("exists"),
        '∇' => Some("nabla"),
        '∈' => Some("element-of"),
        '∉' => Some("not-element-of"),
        '∏' => Some("product"),
        '∑' => Some("sum"),
        '√' => Some("sqrt"),
        '∛' => Some("cbrt"),
        '∜' => Some("fourth-root"),
        '∞' => Some("infinity"),
        '∧' => Some("bitwise-and"),
        '∨' => Some("bitwise-or"),
        '∩' => Some("cap"),
        '∪' => Some("cup"),
        '∴' => Some("therefore"),
        '∷' => Some("ascription"),
        '∼' => Some("bitwise-not"),
        '≅' => Some("approx-eq"),
        '≇' => Some("approx-not-eq"),
        '≈' => Some("fuzzy-eq"),
        '≉' => Some("fuzzy-not-eq"),
        '≡' => Some("eq-eq"),
        '≢' => Some("bang-eq"),
        '≺' => Some("lt"),
        '≻' => Some("gt"),
        '≼' => Some("lt-eq"),
        '≽' => Some("gt-eq"),
        '⊂' => Some("subset"),
        '⊃' => Some("supset"),
        '⊆' => Some("subset-eq"),
        '⊇' => Some("supset-eq"),
        '⊏' => Some("square-below"),
        '⊐' => Some("square-above"),
        '⊑' => Some("square-below-eq"),
        '⊒' => Some("square-above-eq"),
        '⊓' => Some("minimum"),
        '⊔' => Some("maximum"),
        '⊗' => Some("circled-times"),
        '⊘' => Some("circled-divide"),
        '⊙' => Some("circled-dot"),
        '⊚' => Some("circled-ring"),
        '⊛' => Some("circled-asterisk"),
        '⊜' => Some("circled-equals"),
        '⊥' => Some("up-tack"),
        '⊨' => Some("satisfies"),
        '⊭' => Some("not-satisfies"),
        '⊺' => Some("transpose"),
        '⊻' => Some("bitwise-xor"),
        '⋅' => Some("middle-dot"),
        '⌈' => Some("ceil-open"),
        '⌉' => Some("ceil-close"),
        '⌊' => Some("floor-open"),
        '⌋' => Some("floor-close"),
        '✓' => Some("check"),
        '✗' => Some("ballot"),
        _ => None,
    }
}

/// Fallback names for an unrecognized ASCII-punctuation-only term.
fn ascii_punct_name(ch: char) -> Option<&'static str> {
    match ch {
        '!' => Some("bang"),
        '?' => Some("question"),
        '.' => Some("dot"),
        ',' => Some("comma"),
        ':' => Some("colon"),
        ';' => Some("semicolon"),
        '(' => Some("paren-open"),
        ')' => Some("paren-close"),
        '[' => Some("bracket-open"),
        ']' => Some("bracket-close"),
        '{' => Some("brace-open"),
        '}' => Some("brace-close"),
        '<' => Some("angle-open"),
        '>' => Some("angle-close"),
        '+' => Some("plus"),
        '-' => Some("minus"),
        '*' => Some("star"),
        '/' => Some("slash"),
        '=' => Some("equals"),
        '@' => Some("at"),
        '|' => Some("pipe"),
        '&' => Some("amp"),
        '^' => Some("caret"),
        '~' => Some("tilde"),
        '%' => Some("percent"),
        '#' => Some("hash"),
        '$' => Some("dollar"),
        '\\' => Some("backslash"),
        _ => None,
    }
}

#[cfg(test)]
#[path = "explain_slug_test.rs"]
mod explain_slug_test;
