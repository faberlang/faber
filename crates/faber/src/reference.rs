//! Embedded Faber reference for `faber explain`.
//!
//! The build script embeds every corpus exemplum whose frontmatter declares
//! `explains = [...]`, plus `legacy-redirects.toml`. The reference is therefore
//! always the corpus of the commit this binary was built from: there is no
//! on-disk pack, no index file, and nothing to drift from the compiler.
//!
//! This module owns the term table: which exemplum explains which term, which
//! legacy spellings redirect where, and the raw source of every contributing
//! exemplum. Parsing one exemplum into an entry lives in
//! `crate::reference_parse`; indexing and validating entries into the
//! lookup structure lives in [`crate::explain`]. Building is strict — a term
//! explained by two files, a duplicated redirect, or a redirect whose
//! canonical term nothing explains is an error — because half-correct help
//! output is worse than a failed build. Nothing here reads or writes the
//! filesystem: sources arrive as strings and the pack is pure data.

use crate::explain::{Entry, ExplainError, Registry};
use crate::explain_locale::Projection;
use radix::module::driver::split_frontmatter;
use radix::module::locale::LocalePack;
use serde::Deserialize;
use std::collections::BTreeMap;

pub use crate::reference_parse::{entry_from_exempla, legacy_entry_from_redirect};

include!(concat!(env!("OUT_DIR"), "/reference_embedded.rs"));

/// One explain term and the exemplum that owns it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermRecord {
    /// The term a user may ask `faber explain` for: a canonical identity as
    /// authored in the corpus, not a locale-projected spelling.
    pub term: String,
    /// Corpus-relative path of the exemplum whose `explains` lists this term.
    pub primary: String,
}

/// One legacy redirect from `legacy-redirects.toml`: a historical or
/// familiar spelling that resolves to a canonical term.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegacyRedirect {
    /// The spelling being redirected away from; the query a user may type.
    pub term: String,
    /// The canonical term the redirect resolves to. Guaranteed to exist in
    /// the term table by [`ReferencePack::from_sources`].
    pub canonical: String,
    /// One-line guidance, shown as the redirect entry's summary.
    pub message: String,
}

/// Resolved lookup against the term table (before exempla parsing).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedTerm<'a> {
    /// The query is itself a term the corpus explains.
    Canonical(&'a TermRecord),
    /// The query is a legacy spelling: `redirect` names it and `canonical`
    /// is the entry to use instead.
    Legacy {
        /// The matched redirect row.
        redirect: &'a LegacyRedirect,
        /// The canonical term the redirect points at.
        canonical: &'a TermRecord,
    },
}

/// Term table built from exempla frontmatter.
///
/// Invariants established by [`Self::from_sources`]: every term is explained
/// by exactly one file, every legacy term appears once and points at a term
/// that exists, and `terms` is sorted by term so registry order does not
/// depend on file order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferencePack {
    /// Term records, sorted by term string.
    terms: Vec<TermRecord>,
    /// Term string to index into `terms`.
    term_index: BTreeMap<String, usize>,
    /// Raw exemplum sources, kept only for files that explain at least one
    /// term (the ones entry building needs).
    sources: BTreeMap<String, String>,
    /// Legacy redirects in file order.
    legacy: Vec<LegacyRedirect>,
    /// Legacy term to index into `legacy`.
    legacy_index: BTreeMap<String, usize>,
}

/// Failure building the reference from its sources.
///
/// One human-readable message: the reference is built once per process from
/// embedded strings, so there is no code, issue, or span to attach — unlike
/// compiler diagnostics, these errors are for maintainers fixing the corpus.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceError {
    /// What went wrong, prefixed with the corpus-relative path when known.
    pub message: String,
}

impl std::fmt::Display for ReferenceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ReferenceError {}

impl ReferenceError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

// Reference failures surface through the error type the explain command
// already reports, so callers need no second handling path.
impl From<ReferenceError> for ExplainError {
    fn from(error: ReferenceError) -> Self {
        ExplainError::new(error.message)
    }
}

/// The `explains` key of an exemplum's frontmatter. Its absence means the
/// exemplum explains nothing and contributes no terms.
#[derive(Debug, Default, Deserialize)]
struct ExplainsFrontmatter {
    #[serde(default)]
    explains: Vec<String>,
}

/// On-disk shape of `legacy-redirects.toml`.
#[derive(Debug, Deserialize)]
struct LegacyRedirectsFile {
    redirects: Vec<LegacyRedirectRow>,
}

/// One `[[redirects]]` row.
#[derive(Debug, Deserialize)]
struct LegacyRedirectRow {
    term: String,
    canonical: String,
    message: String,
}

impl ReferencePack {
    /// The reference compiled into this binary, built from the exempla and
    /// legacy-redirect tables the build script generated into `OUT_DIR`.
    ///
    /// # Errors
    ///
    /// Returns an error if the embedded exempla or legacy-redirect sources fail
    /// to parse (see [`Self::from_sources`]).
    pub fn embedded() -> Result<Self, ReferenceError> {
        Self::from_sources(EMBEDDED_EXEMPLA, EMBEDDED_LEGACY_REDIRECTS)
    }

    /// Build the term table from `(corpus-relative path, source)` pairs.
    ///
    /// A file contributes the terms its frontmatter lists under `explains`;
    /// files without that key are ignored, and their source text is not kept.
    /// Terms are ordered by term string so the registry does not depend on
    /// file order.
    ///
    /// # Errors
    ///
    /// Returns an error when a source's frontmatter cannot be split or parsed as
    /// TOML, when one term is explained by more than one file, when the legacy
    /// redirects do not parse, when a legacy redirect is duplicated, or when it
    /// points at a term no file explains.
    pub fn from_sources(files: &[(&str, &str)], legacy_toml: &str) -> Result<Self, ReferenceError> {
        let mut terms = Vec::new();
        let mut sources = BTreeMap::new();
        for (path, source) in files {
            let explains = explains_of(path, source)?;
            if explains.is_empty() {
                continue;
            }
            sources.insert((*path).to_owned(), (*source).to_owned());
            for term in explains {
                terms.push(TermRecord {
                    term,
                    primary: (*path).to_owned(),
                });
            }
        }
        terms.sort_by(|left, right| left.term.cmp(&right.term));

        let mut term_index = BTreeMap::new();
        for (index, record) in terms.iter().enumerate() {
            if let Some(previous) = term_index.insert(record.term.clone(), index) {
                let other: &TermRecord = &terms[previous];
                return Err(ReferenceError::new(format!(
                    "term {:?} is explained by both {} and {}",
                    record.term, other.primary, record.primary
                )));
            }
        }

        let legacy = parse_legacy_redirects(legacy_toml)?;
        let mut legacy_index = BTreeMap::new();
        for (index, redirect) in legacy.iter().enumerate() {
            if legacy_index.insert(redirect.term.clone(), index).is_some() {
                return Err(ReferenceError::new(format!(
                    "duplicate legacy redirect {:?}",
                    redirect.term
                )));
            }
            if !term_index.contains_key(&redirect.canonical) {
                return Err(ReferenceError::new(format!(
                    "legacy redirect {:?} points to missing canonical term {:?}",
                    redirect.term, redirect.canonical
                )));
            }
        }

        Ok(Self {
            terms,
            term_index,
            sources,
            legacy,
            legacy_index,
        })
    }

    /// Every term record, sorted by term string.
    pub fn terms(&self) -> &[TermRecord] {
        &self.terms
    }

    /// Number of distinct terms; one record per term, so this equals the
    /// table's size.
    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    /// Every legacy redirect, in file order.
    pub fn legacy_redirects(&self) -> &[LegacyRedirect] {
        &self.legacy
    }

    /// The record for a canonical term, or `None` when no file explains it.
    pub fn term(&self, name: &str) -> Option<&TermRecord> {
        self.term_index.get(name).map(|index| &self.terms[*index])
    }

    /// Raw embedded source of a corpus exemplum, by its primary path.
    ///
    /// Only files whose frontmatter carries a non-empty `explains` list are
    /// retained, so this returns `None` for any other path.
    #[cfg(test)]
    pub(crate) fn source(&self, primary_path: &str) -> Option<&str> {
        self.sources.get(primary_path).map(String::as_str)
    }

    /// The redirect for a legacy spelling, or `None` when the name is not one.
    pub fn legacy_redirect(&self, name: &str) -> Option<&LegacyRedirect> {
        self.legacy_index
            .get(name)
            .map(|index| &self.legacy[*index])
    }

    /// Resolve a canonical term or legacy spelling. `None` means the query is
    /// neither: the caller reports the miss, not a broken redirect chain
    /// (every redirect's target exists by construction).
    pub fn resolve_term(&self, query: &str) -> Option<ResolvedTerm<'_>> {
        if let Some(record) = self.term(query) {
            return Some(ResolvedTerm::Canonical(record));
        }

        let redirect = self.legacy_redirect(query)?;
        let canonical = self.term(&redirect.canonical)?;
        Some(ResolvedTerm::Legacy {
            redirect,
            canonical,
        })
    }

    /// Parse exempla entries and build the identity [`Registry`].
    ///
    /// # Errors
    ///
    /// Returns an error if an exempla entry or a legacy redirect entry fails to
    /// build, or if the assembled registry fails validation.
    pub fn build_registry(&self) -> Result<Registry, ExplainError> {
        Registry::from_entries(self.build_entries()?)
    }

    /// Parse exempla entries and build a [`Registry`] projected through one
    /// reader locale pack (see `crate::explain_locale`).
    ///
    /// # Errors
    ///
    /// Returns an error if an entry fails to build, or if the projected
    /// registry fails validation (for example a projected spelling that
    /// collides with a legacy redirect).
    pub fn build_registry_for(&self, pack: &LocalePack) -> Result<Registry, ExplainError> {
        let mut entries = self.build_entries()?;
        let projection = Projection::new(&entries, pack);
        projection.apply(&mut entries);
        // Registry order is list order: keep it sorted by the spelling shown.
        entries.sort_by(|left, right| left.term.cmp(&right.term));
        let renamed = projection
            .terms()
            .iter()
            .filter(|(identity, term)| identity != term)
            .map(|(identity, term)| (identity.clone(), term.clone()))
            .collect();
        let mut registry = Registry::from_entries(entries)?;
        registry.set_renamed(renamed);
        Ok(registry)
    }

    /// One entry per term, then one derived entry per legacy redirect. A
    /// redirect entry borrows its syntax and example from the canonical entry
    /// it points at, so the canonicals are collected into a term-keyed map
    /// before the redirects are built.
    fn build_entries(&self) -> Result<Vec<Entry>, ExplainError> {
        let mut entries = Vec::new();

        for record in &self.terms {
            let source = &self.sources[&record.primary];
            entries.push(entry_from_exempla(&record.primary, source, &record.term)?);
        }

        let canonical_by_term: BTreeMap<String, Entry> = entries
            .iter()
            .map(|entry| (entry.term.clone(), entry.clone()))
            .collect();

        for redirect in &self.legacy {
            let canonical = &canonical_by_term[&redirect.canonical];
            entries.push(legacy_entry_from_redirect(
                &redirect.term,
                &redirect.canonical,
                &redirect.message,
                canonical,
            )?);
        }

        Ok(entries)
    }
}

/// The `explains` terms of one exemplum: no frontmatter or no `explains` key
/// means none. A frontmatter that is present but malformed is an error, so a
/// mis-edited exemplum cannot silently drop out of the reference.
fn explains_of(path: &str, source: &str) -> Result<Vec<String>, ReferenceError> {
    let split = split_frontmatter(source)
        .map_err(|error| ReferenceError::new(format!("{path}: {error}")))?;
    let Some(frontmatter_text) = split.frontmatter_text else {
        return Ok(Vec::new());
    };
    let frontmatter: ExplainsFrontmatter = toml::from_str(frontmatter_text)
        .map_err(|error| ReferenceError::new(format!("{path}: {error}")))?;
    Ok(frontmatter.explains)
}

/// Parse `legacy-redirects.toml`; shape errors name the file.
fn parse_legacy_redirects(text: &str) -> Result<Vec<LegacyRedirect>, ReferenceError> {
    let file: LegacyRedirectsFile = toml::from_str(text)
        .map_err(|err| ReferenceError::new(format!("invalid legacy-redirects.toml: {err}")))?;

    Ok(file
        .redirects
        .into_iter()
        .map(|row| LegacyRedirect {
            term: row.term,
            canonical: row.canonical,
            message: row.message,
        })
        .collect())
}
