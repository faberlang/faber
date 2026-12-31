//! Causal attribution of convert failures to target-locale keyword collisions.
//!
//! Presence of a keyword-named identifier is not proof: contextual keywords
//! are routinely valid identifiers in the target locale. Attribution therefore
//! probes counterfactually: renaming every candidate identifier in the source
//! (by lexer token span, never by raw text search) must make re-emission
//! succeed, and leaving a single candidate unrenamed must make it fail again.

use crate::driver::{Session, peel_raw_source, resolve_peeled_lex_pack};
use crate::locale::LocalePack;
use radix_lexer::{KeywordPack, TokenKind, lex, lex_with_locale_pack};
use std::collections::{HashMap, HashSet};

/// Maximum prioritized candidates probed; bounds reanalysis work.
const MAX_CANDIDATES: usize = 16;

/// Prefix for generated probe identifiers; suffixed with an ascending counter.
const PROBE_PREFIX: &str = "faberCollisionProbe";

fn is_target_locale_keyword(pack: &LocalePack, name: &str) -> bool {
    pack.keyword_latin_key(name).is_some()
        || pack.deprecated_keyword_spelling(name).is_some()
        || (pack.metadata.id == "la" && radix_lexer::lookup_keyword_spec(name).is_some())
}

fn is_pack_reserved(pack: &LocalePack, name: &str) -> bool {
    pack.keyword_latin_key(name).is_some()
        || pack.deprecated_keyword_spelling(name).is_some()
        || pack.type_latin_key(name).is_some()
        || pack.deprecated_type_spelling(name).is_some()
}

#[doc(hidden)]
pub fn is_reserved_surface(
    source_pack: Option<&LocalePack>,
    emit_pack: &LocalePack,
    name: &str,
) -> bool {
    source_pack.is_some_and(|pack| is_pack_reserved(pack, name))
        || is_pack_reserved(emit_pack, name)
        || radix_lexer::lookup_keyword_spec(name).is_some()
        || radix_lexer::lookup_foreign_keyword_surfaces(name)
            .next()
            .is_some()
        || radix_lexer::lookup_foreign_type_surfaces(name)
            .next()
            .is_some()
        || radix_lexer::lookup_foreign_import_field_surfaces(name)
            .next()
            .is_some()
        || radix_types::lookup_primitive_type_spec(name).is_some()
        || radix_types::lookup_collection_type_spec(name).is_some()
        || radix_types::lookup_tensor_family_type_spec(name).is_some()
}

fn allocate_probe_names<'a>(
    rename_set: &'a [String],
    occupied: &HashSet<&str>,
    source_pack: Option<&LocalePack>,
    emit_pack: &LocalePack,
) -> HashMap<&'a str, String> {
    let mut mapping: HashMap<&'a str, String> = HashMap::with_capacity(rename_set.len());
    let mut allocated: HashSet<String> = HashSet::with_capacity(rename_set.len());
    let mut suffix: usize = 0;

    for candidate in rename_set {
        if mapping.contains_key(candidate.as_str()) {
            continue;
        }
        loop {
            let probe = format!("{PROBE_PREFIX}{suffix}");
            suffix += 1;
            if occupied.contains(probe.as_str())
                || allocated.contains(&probe)
                || is_reserved_surface(source_pack, emit_pack, &probe)
            {
                continue;
            }
            allocated.insert(probe.clone());
            mapping.insert(candidate.as_str(), probe);
            break;
        }
    }

    mapping
}

/// Distinct user-identifier spellings in `source` (encounter order, capped)
/// that are plain identifiers in the source locale but keywords in `emit_pack`.
#[doc(hidden)]
pub fn candidates(
    session: &Session,
    name: &str,
    source: &str,
    emit_pack: &LocalePack,
) -> Vec<String> {
    let Ok(peeled) = peel_raw_source(name, source) else {
        return Vec::new();
    };
    let mut diags = Vec::new();
    let source_pack = resolve_peeled_lex_pack(session, &peeled, &mut diags)
        .ok()
        .flatten();
    let lexed = match source_pack.as_ref() {
        Some(pack) => lex_with_locale_pack(peeled.body, pack),
        None => lex(peeled.body),
    };
    let mut out: Vec<String> = Vec::new();
    for token in &lexed.tokens {
        let TokenKind::Ident(sym) = token.kind else {
            continue;
        };
        let word = lexed.interner.resolve(sym).to_owned();
        // Real source-locale keywords/types are not user identifiers here.
        if source_pack.as_ref().is_some_and(|p| {
            p.keyword_latin_key(&word).is_some() || p.type_latin_key(&word).is_some()
        }) {
            continue;
        }
        if emit_pack.type_latin_key(&word).is_some() {
            continue;
        }
        if !is_target_locale_keyword(emit_pack, &word) {
            continue;
        }
        if !out.contains(&word) {
            out.push(word);
            if out.len() >= MAX_CANDIDATES {
                break;
            }
        }
    }
    out
}

/// Rename every occurrence of each name in `rename_set` to a distinct fresh
/// probe identifier absent from source identifiers and reserved surfaces,
/// replacing only lexer `Ident` token spans in the source body.
#[doc(hidden)]
pub fn renamed_source(
    session: &Session,
    name: &str,
    source: &str,
    emit_pack: &LocalePack,
    rename_set: &[String],
) -> String {
    if rename_set.is_empty() {
        return source.to_owned();
    }
    let Ok(peeled) = peel_raw_source(name, source) else {
        return source.to_owned();
    };
    let mut diags = Vec::new();
    let source_pack = resolve_peeled_lex_pack(session, &peeled, &mut diags)
        .ok()
        .flatten();
    let lexed = match source_pack.as_ref() {
        Some(pack) => lex_with_locale_pack(peeled.body, pack),
        None => lex(peeled.body),
    };
    let mut occupied: HashSet<&str> = lexed
        .tokens
        .iter()
        .filter_map(|token| match token.kind {
            TokenKind::Ident(sym) => Some(lexed.interner.resolve(sym)),
            _ => None,
        })
        .collect();
    occupied.extend(rename_set.iter().map(String::as_str));
    let probe_names = allocate_probe_names(rename_set, &occupied, source_pack.as_ref(), emit_pack);
    let offset = peeled.body_byte_offset as usize;
    let mut edits: Vec<(usize, usize, &str)> = Vec::new();
    for token in &lexed.tokens {
        let TokenKind::Ident(sym) = token.kind else {
            continue;
        };
        let word = lexed.interner.resolve(sym);
        if let Some(probe) = probe_names.get(word) {
            edits.push((
                offset + token.span.start as usize,
                offset + token.span.end as usize,
                probe.as_str(),
            ));
        }
    }
    let mut result = source.to_owned();
    for (start, end, probe) in edits.into_iter().rev() {
        if start <= end
            && end <= result.len()
            && result.is_char_boundary(start)
            && result.is_char_boundary(end)
        {
            result.replace_range(start..end, probe);
        }
    }
    result
}

/// Prove a single offender by counterfactual probing. `probe_ok(source)`
/// returns true when re-emitting the (renamed) source into the target locale
/// succeeds. Returns `None` when renaming all candidates does not fix the
/// failure (not a keyword collision) or there are no candidates.
#[doc(hidden)]
pub fn attribute<F: FnMut(&str) -> bool>(
    session: &Session,
    name: &str,
    source: &str,
    emit_pack: &LocalePack,
    candidates: &[String],
    mut probe_ok: F,
) -> Option<String> {
    if candidates.is_empty() {
        return None;
    }
    let all = renamed_source(session, name, source, emit_pack, candidates);
    if !probe_ok(&all) {
        return None;
    }
    if candidates.len() == 1 {
        return candidates.first().cloned();
    }
    for c in candidates {
        let rest: Vec<String> = candidates.iter().filter(|x| *x != c).cloned().collect();
        let src = renamed_source(session, name, source, emit_pack, &rest);
        if !probe_ok(&src) {
            return Some(c.clone());
        }
    }
    candidates.first().cloned()
}
