//! Case selection and domain-tag validation for `faber corpus`.
//!
//! The suite loader in `corpus.rs` supplies the manifest's `[domains]` map and ordered `Case`
//! records. `DomainTable` rejects empty domains and repeated categories, then `tag_cases` checks
//! every case and fills its domain from its category. A table partitions declared categories;
//! categories and domains need not have any cases. With no table, cases must be untagged.
//!
//! `select` consumes those validated cases and keeps the union of `--domain`, `--category`,
//! `--case`, and `--filter` matches, preserving input order. No selectors means keep everything,
//! even an empty input; an explicit selection with no matches is an error. Names are exact and
//! case-sensitive, while the filter is a literal case-ID substring, not a path glob.
//!
//! This module performs no I/O and neither executes nor judges cases. Manifest/tag errors return
//! strings to the suite loader; selector errors return `SelectionError` to `cmd_corpus`, which
//! reports both variants as usage errors before dispatching to a target executor. Tagging is
//! in-place and does not roll back earlier cases on error; callers must discard a failed suite.

use super::Case;
use std::collections::{BTreeMap, BTreeSet};

/// Validated domain-to-category partition, independent of any particular case list.
///
/// Construction guarantees a nonempty category list per domain and one occurrence of each
/// category across the entire table. It does not require every category to be used by a case.
pub(super) struct DomainTable {
    /// Manifest category lists, keyed lexicographically by domain name.
    domains: BTreeMap<String, Vec<String>>,
    /// Reverse index built with the forward map; each category has exactly one owning domain.
    category_domain: BTreeMap<String, String>,
}

impl DomainTable {
    /// Validate a manifest's `[domains]` partition without inspecting cases.
    ///
    /// An empty map returns `Ok(None)`, meaning the suite has no domain table. Names and category
    /// list order are retained without trimming or spelling validation.
    ///
    /// # Errors
    ///
    /// Returns a message if any domain lists no categories or any category occurs more than once,
    /// including repetition within the same domain.
    pub(super) fn from_manifest(
        domains: BTreeMap<String, Vec<String>>,
    ) -> Result<Option<Self>, String> {
        if domains.is_empty() {
            return Ok(None);
        }
        let mut category_domain = BTreeMap::new();
        for (domain, categories) in &domains {
            if categories.is_empty() {
                return Err(format!("domain {domain:?} lists no categories"));
            }
            for category in categories {
                if let Some(previous) = category_domain.insert(category.clone(), domain.clone()) {
                    return Err(format!(
                        "category {category:?} is in more than one domain: {previous:?} and {domain:?}"
                    ));
                }
            }
        }
        Ok(Some(Self {
            domains,
            category_domain,
        }))
    }

    /// Copy domain names in lexicographic order for selection tests, not manifest insertion order.
    #[cfg(test)]
    pub(super) fn domain_names(&self) -> Vec<String> {
        self.domains.keys().cloned().collect()
    }

    /// Whether the table knows this category. The suite loader uses it to
    /// check the `product_categories` mapping against the partition.
    pub(super) fn has_category(&self, category: &str) -> bool {
        self.category_domain.contains_key(category)
    }

    /// Check every case's tags against the table and fill each case's domain.
    ///
    /// With no table, a case that declares a category or domain is an error:
    /// the tags only mean something to select against. With a table, every
    /// case must declare a category the table knows, and a case that also
    /// writes a domain must write the one its category belongs to. On success
    /// each case's `domain` field is filled from the table, so `select` can compare case tags
    /// directly. Categories are checked but never inferred or rewritten.
    ///
    /// # Errors
    ///
    /// Returns the first case-specific message for missing, unknown, or inconsistent tags. Cases
    /// visited before the error may already have their domains filled; no rollback is performed.
    #[cfg(test)]
    pub(super) fn tag_cases(table: Option<&Self>, cases: &mut [Case]) -> Result<(), String> {
        for case in cases {
            Self::tag_case_fields(table, &case.id, case.category.as_deref(), &mut case.domain)?;
        }
        Ok(())
    }

    /// Validate one case's category/domain tags and fill its domain from the table.
    ///
    /// # Errors
    ///
    /// Returns a case-specific message for missing, unknown, or inconsistent tags.
    pub(super) fn tag_case_fields(
        table: Option<&Self>,
        id: &str,
        category: Option<&str>,
        domain: &mut Option<String>,
    ) -> Result<(), String> {
        let Some(table) = table else {
            if category.is_some() || domain.is_some() {
                return Err(format!(
                    "{id}: category/domain need a [domains] table in corpus.toml"
                ));
            }
            return Ok(());
        };
        let category = category.ok_or_else(|| format!("{id}: case has no category"))?;
        let resolved = table
            .category_domain
            .get(category)
            .ok_or_else(|| format!("{id}: category {category:?} is in no domain"))?;
        if domain.as_deref().is_some_and(|written| written != resolved) {
            return Err(format!(
                "{id}: domain {:?} disagrees with category {category:?}, which is in {resolved:?}",
                domain.as_deref().unwrap_or_default()
            ));
        }
        *domain = Some(resolved.clone());
        Ok(())
    }
}

/// Borrowed identity and validated domain/category tags for selector matching.
pub(super) struct CaseTags<'a> {
    pub(super) id: &'a str,
    pub(super) domain: Option<&'a str>,
    pub(super) category: Option<&'a str>,
}

/// Selector arguments for one invocation; their union determines membership, not output order.
///
/// Empty lists contribute no matches. Duplicates do not duplicate results. `is_empty` distinguishes
/// an absent filter from an explicit empty substring, which matches every case ID.
#[derive(Default)]
pub(super) struct Selectors {
    /// Exact `--domain` names; an empty list imposes no domain selection.
    pub domains: Vec<String>,
    /// Exact `--category` names; an empty list imposes no category selection.
    pub categories: Vec<String>,
    /// Exact `--case` IDs; these are report identities, not necessarily paths.
    pub cases: Vec<String>,
    /// Literal case-ID substring from `--filter`; `None` disables it, `Some("")` matches all IDs.
    pub filter: Option<String>,
}

impl Selectors {
    /// True when no selector was given: selection keeps every case.
    pub(super) fn is_empty(&self) -> bool {
        self.domains.is_empty()
            && self.categories.is_empty()
            && self.cases.is_empty()
            && self.filter.is_none()
    }
}

/// A rejected invocation, with a display-ready reason for the command's usage diagnostic.
///
/// The distinction preserves whether validation failed or a valid selection had no matches;
/// `cmd_corpus` currently assigns both the same usage exit status.
pub(super) enum SelectionError {
    /// A named selector is unknown, or domain/category selection was requested without a table.
    Usage(String),
    /// All supplied names were valid, but the explicit selector union matched no cases.
    Empty(String),
}

/// Select the union of the named domains, categories, case IDs, and filter substring.
///
/// `cases` must already have passed `DomainTable::tag_cases` with this table; selection does not
/// revalidate their tags. Keeps input order and retains each input element at most once, even if
/// several selectors match it. With no selectors, returns `cases` unchanged, including if empty.
/// Domain/category names are validated against the table, not against populated case tags, so a
/// known but unused category is a valid selector. Case IDs must occur in this input case list.
///
/// # Errors
///
/// Returns `Usage` for unknown domain, category, or case names, or domain/category selectors with
/// no table. Returns `Empty` when explicit selectors pass validation but match no case. A filter
/// itself is never invalid; it may simply match nothing. The caller turns either error into a
/// usage exit. No partial case list is returned.
pub(super) fn select(
    cases: Vec<Case>,
    table: Option<&DomainTable>,
    selectors: &Selectors,
) -> Result<Vec<Case>, SelectionError> {
    if selectors.is_empty() {
        return Ok(cases);
    }
    let tags: Vec<CaseTags<'_>> = cases
        .iter()
        .map(|case| CaseTags {
            id: &case.id,
            domain: case.domain.as_deref(),
            category: case.category.as_deref(),
        })
        .collect();
    let keep = select_indices(&tags, table, selectors)?;
    let mut keep_flags = vec![false; cases.len()];
    for index in keep {
        keep_flags[index] = true;
    }
    Ok(cases
        .into_iter()
        .enumerate()
        .filter_map(|(index, case)| keep_flags[index].then_some(case))
        .collect())
}

/// Select the indices matching the union of `selectors`, preserving input order.
///
/// # Errors
///
/// Returns `Usage` for unknown domain, category, or case names, or domain/category selectors with
/// no table. Returns `Empty` when explicit selectors pass validation but match no entry.
pub(super) fn select_indices(
    items: &[CaseTags<'_>],
    table: Option<&DomainTable>,
    selectors: &Selectors,
) -> Result<Vec<usize>, SelectionError> {
    if selectors.is_empty() {
        return Ok((0..items.len()).collect());
    }
    if !(selectors.domains.is_empty() && selectors.categories.is_empty()) && table.is_none() {
        return Err(SelectionError::Usage(
            "--domain and --category need a suite whose corpus.toml defines [domains]".to_owned(),
        ));
    }
    // Validate every named arm before evaluating the union: a broad filter must not hide a typo
    // in a domain, category, or explicit case selector.
    if let Some(table) = table {
        for domain in &selectors.domains {
            if !table.domains.contains_key(domain) {
                return Err(SelectionError::Usage(format!("unknown domain {domain:?}")));
            }
        }
        for category in &selectors.categories {
            if !table.category_domain.contains_key(category) {
                return Err(SelectionError::Usage(format!(
                    "unknown category {category:?}"
                )));
            }
        }
    }
    let known: BTreeSet<&str> = items.iter().map(|item| item.id).collect();
    for id in &selectors.cases {
        if !known.contains(id.as_str()) {
            return Err(SelectionError::Usage(format!("unknown case id {id:?}")));
        }
    }
    let wanted_domains: BTreeSet<&str> = selectors.domains.iter().map(String::as_str).collect();
    let wanted_categories: BTreeSet<&str> =
        selectors.categories.iter().map(String::as_str).collect();
    let wanted_cases: BTreeSet<&str> = selectors.cases.iter().map(String::as_str).collect();
    let selected: Vec<usize> = items
        .iter()
        .enumerate()
        .filter_map(|(index, item)| {
            let matches = item
                .domain
                .is_some_and(|domain| wanted_domains.contains(domain))
                || item
                    .category
                    .is_some_and(|category| wanted_categories.contains(category))
                || wanted_cases.contains(item.id)
                || selectors
                    .filter
                    .as_deref()
                    .is_some_and(|filter| item.id.contains(filter));
            matches.then_some(index)
        })
        .collect();
    if selected.is_empty() {
        return Err(SelectionError::Empty(
            "no cases match the selectors".to_owned(),
        ));
    }
    Ok(selected)
}
