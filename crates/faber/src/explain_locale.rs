//! Reader-spelling projection of embedded language-reference entries before registry indexing.
//!
//! `reference` supplies entries keyed by canonical identities. A `Projection` uses a supplied
//! locale pack to rename display terms, replacement/related keys, and selected words in explanatory
//! text. It does not parse or translate Faber examples, change locale packs, or decide what source
//! the compiler accepts. `reference` then sorts the entries and constructs the validated registry
//! in `explain`; only that later construction establishes key uniqueness and reference integrity.
//!
//! Shared spellings are ranked by identity-equals-spelling, category, then identity. The first
//! keeps the bare spelling; later entries gain ` (category)`. This reduces collisions but cannot
//! guarantee uniqueness for arbitrary categories or legacy redirects, so registry construction can
//! still fail. `Kind::Legacy` entries retain historical term keys. Aliases/legacy lists are not
//! translated; aliases identical to their new entry term are removed.
//!
//! Text substitution is lexical, not a Markdown parser: prose rewrites paired backtick spans,
//! syntax rewrites ASCII identifier words, and body rewriting stops at the first `fab` fence
//! marker. Everything from that marker onward remains unchanged. No I/O or diagnostics occur here;
//! the caller must apply one projection to the same identity corpus used to build it before
//! indexing. A projection owns its computed strings rather than borrowing the pack; later changes
//! to a pack do not update an existing projection or a registry built from it.

use crate::explain::{Entry, Kind};
use radix::module::locale::LocalePack;
use std::collections::BTreeMap;

/// Identity-to-spelling projection for one reader pack.
///
/// The term map qualifies competing display keys, while the word map uses bare pack spellings.
/// Prose must remain readable language rather than acquiring category-qualified lookup keys.
pub(crate) struct Projection {
    /// Final display term for each projected entry identity.
    terms: BTreeMap<String, String>,
    /// Identity word to spelling, for rewriting running text.
    words: BTreeMap<String, String>,
}

impl Projection {
    /// Compute display-term and text-word maps without mutating entries or validating a registry.
    /// Missing pack rows use the identity as the candidate display spelling; collision handling
    /// may still qualify it. The corpus must use identity terms: projecting already projected
    /// entries can select different rows or rewrite names again. Absence from the pack is not a
    /// projection error and does not establish reader support for the identity.
    pub(crate) fn new(entries: &[Entry], pack: &LocalePack) -> Self {
        Self {
            terms: project_terms(entries, pack),
            words: pack_words(pack),
        }
    }

    /// Borrow final display terms keyed by identity, including unchanged and qualified spellings.
    /// Excludes `Kind::Legacy` entries; callers filter unchanged values for miss hints.
    pub(crate) fn terms(&self) -> &BTreeMap<String, String> {
        &self.terms
    }

    /// Rewrite the matching identity corpus in place before any indexes are constructed.
    ///
    /// Renames non-legacy terms, related/replacement keys, summaries, syntax, and leading body
    /// prose. Removes aliases equal to the new term but otherwise leaves alias/legacy keys,
    /// category, grammar, and structured examples unchanged. Does not validate the result or
    /// guarantee idempotence; `reference` constructs a fresh registry after one application.
    /// Historical handling is selected by `Kind::Legacy`, not by the `canonical` boolean; these
    /// represent taxonomy and redirect policy separately.
    pub(crate) fn apply(&self, entries: &mut [Entry]) {
        for entry in entries {
            if entry.kind != Kind::Legacy {
                if let Some(term) = self.terms.get(&entry.term) {
                    entry.term.clone_from(term);
                }
            }
            // Retain the authored query vocabulary except for a key that now duplicates its own
            // term. Renaming every alias would change what users can ask for, not just display.
            entry.aliases = entry
                .aliases
                .iter()
                .filter(|alias| **alias != entry.term)
                .cloned()
                .collect();
            for related in &mut entry.related {
                *related = self.term_of(related);
            }
            if let Some(canonical) = &mut entry.canonical_term {
                *canonical = self.term_of(canonical);
            }
            entry.summary = rewrite_prose(&entry.summary, &self.words);
            entry.syntax = rewrite_words(&entry.syntax, &self.words, 0);
            entry.body = self.rewrite_body(&entry.body);
        }
    }

    /// Preserve keys absent from the projection, including historical redirect spellings.
    fn term_of(&self, identity: &str) -> String {
        self.terms
            .get(identity)
            .cloned()
            .unwrap_or_else(|| identity.to_owned())
    }

    /// Rewrite the prose that precedes the first `fab` example. The example is source in its own
    /// locale and is never touched, nor is any later prose or example. The split is a literal
    /// substring search for the fence prefix, not a Markdown language-tag parse.
    fn rewrite_body(&self, body: &str) -> String {
        match body.find("```fab") {
            Some(split) => {
                let (prose, rest) = body.split_at(split);
                format!(
                    "{}{rest}",
                    rewrite_prose_with_bare_words(prose, &self.words, Some(5))
                )
            }
            None => rewrite_prose_with_bare_words(body, &self.words, Some(5)),
        }
    }
}

/// The selected pack row's canonical spelling, including a spelling identical to the identity.
/// `None` means no matching row in any of the consulted namespaces.
///
/// A type entry consults the type rows first, every other entry the keyword rows first; intrinsic
/// rows are the last resort.
fn spelling<'p>(pack: &'p LocalePack, entry: &Entry) -> Option<&'p str> {
    let keyword = pack
        .keywords
        .get(&entry.term)
        .map(|row| row.canonical.as_str());
    let ty = pack
        .types
        .get(&entry.term)
        .map(|row| row.canonical.as_str());
    let intrinsic = pack
        .intrinsics
        .get(&entry.term)
        .map(|row| row.canonical.as_str());
    if entry.kind == Kind::Type {
        ty.or(keyword).or(intrinsic)
    } else {
        keyword.or(ty).or(intrinsic)
    }
}

/// Assign deterministic display keys while retaining every non-legacy entry in the map. Category
/// qualification is only a candidate disambiguation; registry validation rejects any collisions
/// left by repeated categories, qualified literal terms, or historical keys.
fn project_terms(entries: &[Entry], pack: &LocalePack) -> BTreeMap<String, String> {
    // Rank collisions as a group so the bare-key winner is independent of corpus input order.
    let mut groups: BTreeMap<String, Vec<&Entry>> = BTreeMap::new();
    for entry in entries.iter().filter(|entry| entry.kind != Kind::Legacy) {
        let display = spelling(pack, entry).unwrap_or(&entry.term).to_owned();
        groups.entry(display).or_default().push(entry);
    }

    let mut terms = BTreeMap::new();
    for (display, mut group) in groups {
        group.sort_by(|left, right| {
            (left.term != display)
                .cmp(&(right.term != display))
                .then_with(|| left.category.cmp(&right.category))
                .then_with(|| left.term.cmp(&right.term))
        });
        for (rank, entry) in group.into_iter().enumerate() {
            let term = if rank == 0 {
                display.clone()
            } else {
                format!("{display} ({})", entry.category)
            };
            terms.insert(entry.term.clone(), term);
        }
    }
    terms
}

/// Build text replacements from renamed ASCII identifier-like keyword/type keys. Intrinsic-only
/// rows can rename terms but are deliberately not included in running-text edits. Type rows occur
/// last, so they win if both namespaces define the same key.
fn pack_words(pack: &LocalePack) -> BTreeMap<String, String> {
    let keywords = pack
        .keywords
        .iter()
        .map(|(key, row)| (key, row.canonical.as_str()));
    let types = pack
        .types
        .iter()
        .map(|(key, row)| (key, row.canonical.as_str()));
    keywords
        .chain(types)
        .filter(|(key, spelling)| key.as_str() != *spelling && is_word(key))
        .map(|(key, spelling)| (key.clone(), spelling.to_owned()))
        .collect()
}

/// Restrict substitutions to the ASCII word boundaries used by `rewrite_words`.
fn is_word(text: &str) -> bool {
    !text.is_empty()
        && text
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

/// Rewrite prose: only the words inside backtick spans.
///
/// Bare prose words are left exactly as written: several identities are ordinary English words, so
/// a bare word cannot be told from an identifier. A span's leading article (an `itera`) is made to
/// agree with its new spelling. A trailing unmatched backtick span is preserved, and this
/// split-based treatment does not implement Markdown escapes or multi-backtick delimiters. It
/// returns text without I/O.
pub(crate) fn rewrite_prose(text: &str, words: &BTreeMap<String, String>) -> String {
    rewrite_prose_with_bare_words(text, words, None)
}

/// Rewrite prose and, when `bare_min_len` is `Some`, bare words at least that long.
///
/// Corpus summaries are authored prose over canonical identifiers, so a long bare word can be
/// localized; short bare words remain untouched because several identities are ordinary English
/// words. Backtick spans always use every mapped word, as in [`rewrite_prose`].
pub(crate) fn rewrite_prose_with_bare_words(
    text: &str,
    words: &BTreeMap<String, String>,
    bare_min_len: Option<usize>,
) -> String {
    let rewrite = |segment: &str| match bare_min_len {
        Some(min_len) => rewrite_words(segment, words, min_len),
        None => segment.to_owned(),
    };
    let mut out = String::with_capacity(text.len());
    let mut segments = text.split('`');
    if let Some(first) = segments.next() {
        let rewritten = rewrite(first);
        if rewritten != first {
            agree_article(&mut out, &rewritten);
        }
        out.push_str(&rewritten);
    }
    // After the first split segment, segments alternate span, prose, span, ... An unterminated
    // final span is treated as prose, as it renders.
    let rest: Vec<&str> = segments.collect();
    for (index, segment) in rest.iter().enumerate() {
        let is_span = index % 2 == 0 && index + 1 < rest.len();
        if is_span {
            let rewritten = rewrite_words(segment, words, 0);
            if rewritten != *segment {
                agree_article(&mut out, &rewritten);
            }
            out.push('`');
            out.push_str(&rewritten);
            out.push('`');
        } else if index % 2 == 0 {
            out.push('`');
            out.push_str(segment);
        } else {
            let rewritten = rewrite(segment);
            if rewritten != *segment {
                agree_article(&mut out, &rewritten);
            }
            out.push_str(&rewritten);
        }
    }
    out
}

/// Replace maximal ASCII alphanumeric/underscore words whose scalar count is at least `min_len`.
///
/// Lookup is exact and case-sensitive; non-word characters are retained. `min_len == 0` permits
/// every mapped word. Replacement text is appended once, not rescanned. Leading indefinite articles
/// can be adjusted to the replacement's first letter; this is not source tokenization. Unicode
/// letters split these ASCII words rather than extending them, so this is only suitable for the
/// identity-key prose and syntax descriptions, never for rewriting arbitrary identifiers.
pub(crate) fn rewrite_words(
    text: &str,
    words: &BTreeMap<String, String>,
    min_len: usize,
) -> String {
    let mut out = String::with_capacity(text.len());
    let mut word = String::new();
    let flush = |word: &mut String, out: &mut String| {
        if word.is_empty() {
            return;
        }
        match words.get(word.as_str()) {
            Some(spelling) if word.chars().count() >= min_len => {
                agree_article(out, spelling);
                out.push_str(spelling);
            }
            _ => out.push_str(word),
        }
        word.clear();
    };
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            word.push(ch);
        } else {
            flush(&mut word, &mut out);
            out.push(ch);
        }
    }
    flush(&mut word, &mut out);
    out
}

/// Make a trailing indefinite article in `out` agree with the word about to be appended (`an itera`
/// becomes `a for` once `itera` is spelled `for`). Only standalone `a`/`an`/`A`/`An` immediately
/// followed by a space are recognized. Uses the first letter's membership in ASCII `aeiou`, not
/// pronunciation or general locale grammar.
fn agree_article(out: &mut String, next: &str) {
    let wants_an = next
        .chars()
        .next()
        .is_some_and(|ch| "aeiouAEIOU".contains(ch));
    for (article, other) in [("an ", "a "), ("a ", "an "), ("An ", "A "), ("A ", "An ")] {
        let Some(head) = out.strip_suffix(article) else {
            continue;
        };
        let at_boundary = head
            .chars()
            .next_back()
            .is_none_or(|ch| !ch.is_ascii_alphanumeric() && ch != '_');
        let is_an = article.trim_end().eq_ignore_ascii_case("an");
        if at_boundary && is_an != wants_an {
            let head_len = head.len();
            out.truncate(head_len);
            out.push_str(other);
        }
        return;
    }
}
