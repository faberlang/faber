//! Diagnostic-only name suggestions and Unicode edit-distance folding for resolution.
//!
//! Suggestions never alter lexical lookup, bind names, or repair expressions. The
//! resolver's interior fold cache stores per-symbol normalized keys across calls while
//! candidate visibility is recomputed from the active scope on every query.

use crate::{Resolver, SemanticError, SemanticErrorKind};
use radix_lexer::Interner;
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

/// Construct an unresolved-value diagnostic with an optional visible-name suggestion.
///
/// Output-statement spellings get a dedicated callee diagnostic instead. Suggestions
/// are advisory text only; no candidate is installed as a binding or used to repair
/// the expression, and a distant candidate leaves the generic error unchanged.
pub(super) fn undefined_identifier_error(
    resolver: &Resolver,
    interner: &Interner,
    ident: &radix_syntax::Ident,
    in_call_callee: bool,
) -> SemanticError {
    let spelling = interner.resolve(ident.name);
    if resolver.is_scribe_family_surface(spelling) {
        return SemanticError::from_id(
            radix_diagnostics::DiagnosticId::WriteCallee,
            SemanticErrorKind::VariableUndefined,
            ident.span,
        )
        .with_arg("spelling", spelling.to_owned());
    }
    if in_call_callee && resolver.is_retired_prefix_not_surface(spelling) {
        return SemanticError::from_id(
            radix_diagnostics::DiagnosticId::PrefixNotRetired,
            SemanticErrorKind::VariableUndefined,
            ident.span,
        )
        .with_arg("operator", spelling.to_owned());
    }
    if radix_lexer::is_retired_nan_value_spelling(spelling) {
        return SemanticError::from_id(
            radix_diagnostics::DiagnosticId::RetiredNanValueSpelling,
            SemanticErrorKind::VariableUndefined,
            ident.span,
        )
        .with_arg("spelling", spelling.to_owned());
    }

    // A test section's unresolved name may be a private member of its own
    // program section: name that, so the error does not read as a missing
    // test helper. Tests see only `@ public` items.
    if let Some(issue) = resolver.self_test_rejection_issue(ident.name) {
        let id = match issue {
            "test_section_module_private" => {
                radix_diagnostics::DiagnosticId::TestSectionModulePrivate
            }
            _ => {
                debug_assert!(false, "unregistered self-test rejection issue: {issue}");
                radix_diagnostics::DiagnosticId::TestSectionModulePrivate
            }
        };
        return SemanticError::from_id(id, SemanticErrorKind::VariableUndefined, ident.span)
            .with_arg("name", spelling.to_owned());
    }

    let mut error = SemanticError::from_id(
        radix_diagnostics::DiagnosticId::UnknownIdentifier,
        SemanticErrorKind::VariableUndefined,
        ident.span,
    );

    if let Some(suggestion) = semantic_name_suggestion(resolver, interner, spelling) {
        error = error
            .with_arg("spelling", spelling.to_owned())
            .with_arg("suggestion", suggestion);
    }

    error
}

/// Borrowed near-match ranked by distance and then the original source spelling.
struct NameSuggestionCandidate<'a> {
    /// Candidate text from the matching interner, not the normalized comparison key.
    spelling: &'a str,
    /// Unit-cost Unicode-scalar edit distance between normalized spellings.
    distance: usize,
}

/// Fold an interned symbol's spelling for the per-Symbol suggestion cache.
///
/// Runs only on a cache miss, i.e. at most once per distinct symbol per
/// resolver lifetime, because the caller serves folds from
/// `Resolver::name_suggestion_folds` (the fold is a pure function of the
/// interned string, so the cache never goes stale across scope changes).
fn fold_interned_symbol(interner: &Interner, name: radix_lexer::Symbol) -> String {
    name_suggestion_key(interner.resolve(name))
}

/// Suggest a visible value spelling without changing resolution or identifier identity.
///
/// Returns `None` when no other visible value is close enough. Exact normalized
/// matches win; remaining candidates are ranked by edit distance then original
/// spelling, making ties independent of hash-table order. Only candidate spellings
/// are cached, not visibility: each call obtains the current lexical environment.
/// The resolver/interner pair must be coherent. Mutates the resolver's interior
/// fold cache. No binding, type, or diagnostic is created. Normalization is comparison-only:
/// returned text is always a candidate's original spelling.
///
/// # Panics
///
/// Panics if the resolver's fold cache is already borrowed, or a visible symbol is out of
/// bounds in `interner`. Foreign in-range symbols are not detected and can give unrelated
/// suggestions. The internal `expect` relies on every candidate being cached during the
/// first pass; the cache is held borrowed until candidate selection finishes.
pub(in crate::passes) fn semantic_name_suggestion(
    resolver: &Resolver,
    interner: &Interner,
    spelling: &str,
) -> Option<String> {
    let folded = name_suggestion_key(spelling);

    // Cache only spelling folds: caching the winner would be wrong when a scope
    // introduces or hides a candidate. Rebuild the visible index for each query,
    // borrowing candidate strings from the interner rather than cloning them.
    // Even an exact-fold query therefore visits the current visible-name set.
    //
    // Fill the cache before taking references into its entries: inserting while
    // retaining such references could reallocate the hash table. The one mutable
    // cache borrow spans both passes, so those references remain valid during ranking.
    let visible = resolver.visible_value_names();
    let mut folds = resolver.name_suggestion_folds.borrow_mut();
    for &name in &visible {
        let candidate: &str = interner.resolve(name);
        if candidate == spelling {
            continue;
        }
        folds
            .entry(name)
            .or_insert_with(|| fold_interned_symbol(interner, name));
    }

    let mut exact_by_fold: handroll::FxHashMap<&str, &str> = handroll::FxHashMap::default();
    let mut folded_candidates: Vec<(&str, &str)> = Vec::new();
    for &name in &visible {
        let candidate: &str = interner.resolve(name);
        if candidate == spelling {
            continue;
        }
        let candidate_fold: &str = folds
            .get(&name)
            .expect("visible-name fold cached in the first pass");
        exact_by_fold
            .entry(candidate_fold)
            .and_modify(|best| {
                if candidate < *best {
                    *best = candidate;
                }
            })
            .or_insert(candidate);
        folded_candidates.push((candidate_fold, candidate));
    }

    if let Some(&exact) = exact_by_fold.get(folded.as_str()) {
        return Some(exact.to_owned());
    }

    let input_len = folded.chars().count();
    folded_candidates
        .into_iter()
        .filter_map(|(candidate_fold, candidate)| {
            let threshold = name_suggestion_distance_threshold(candidate_fold);
            let candidate_len = candidate_fold.chars().count();
            if input_len.abs_diff(candidate_len) > threshold {
                return None;
            }
            let distance = edit_distance(&folded, candidate_fold);
            (distance <= threshold).then_some(NameSuggestionCandidate {
                spelling: candidate,
                distance,
            })
        })
        .min_by(|left, right| {
            left.distance
                .cmp(&right.distance)
                .then_with(|| left.spelling.cmp(right.spelling))
        })
        .map(|candidate| candidate.spelling.to_owned())
}

/// Normalize for diagnostic comparison only: compatibility fold, strip accents, lowercase.
///
/// This does not change identifier identity or lexical lookup. Compatibility
/// normalization precedes canonical decomposition and combining-mark removal.
pub(super) fn name_suggestion_key(text: &str) -> String {
    text.nfkc()
        .flat_map(|ch| ch.to_string().nfd().collect::<Vec<_>>())
        .filter(|ch| !is_combining_mark(*ch))
        .flat_map(char::to_lowercase)
        .collect()
}

/// Allow one edit for folded candidates of at most four Unicode scalars, else two.
pub(super) fn name_suggestion_distance_threshold(folded_spelling: &str) -> usize {
    if folded_spelling.chars().count() <= 4 {
        1
    } else {
        2
    }
}

/// Compute unit-cost Levenshtein distance over Unicode scalars, not UTF-8 bytes.
///
/// Two rows bound dynamic-programming storage to the right operand's length.
/// Time is proportional to the product of the two scalar counts.
pub(super) fn edit_distance(left: &str, right: &str) -> usize {
    let left: Vec<char> = left.chars().collect();
    let right: Vec<char> = right.chars().collect();
    let mut previous: Vec<usize> = (0..=right.len()).collect();
    let mut current = vec![0; right.len() + 1];

    for (left_index, left_ch) in left.iter().enumerate() {
        current[0] = left_index + 1;
        for (right_index, right_ch) in right.iter().enumerate() {
            let substitution = previous[right_index] + usize::from(left_ch != right_ch);
            let insertion = current[right_index] + 1;
            let deletion = previous[right_index + 1] + 1;
            current[right_index + 1] = substitution.min(insertion).min(deletion);
        }
        std::mem::swap(&mut previous, &mut current);
    }

    previous[right.len()]
}
