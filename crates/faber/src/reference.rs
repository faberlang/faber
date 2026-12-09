//! Term ownership and legacy redirects for the embedded `faber explain` reference.
//!
//! The build script supplies corpus-relative path/source pairs and `legacy-redirects.toml` as
//! strings; `from_sources` accepts equivalent caller data. This module retains contributing
//! sources, sorted term records, and vector-local indexes. Paths are labels, not files to open.
//! Embedded help reflects build-time corpus contents rather than later disk edits. There is no
//! compiler analysis, source-file I/O, diagnostic printing, or process execution here.
//!
//! Construction rejects repeated terms/redirects and missing redirect targets, returning
//! `ReferenceError` instead of partial state. This proves ownership-table integrity only: an
//! exact table identity is not necessarily a canonical entry, alias, or accepted source spelling.
//! Source path labels must be unique; repeated labels are rejected rather than allowing a later
//! source to change the content associated with earlier terms. Terms refer to that map, not to
//! copies per record. `reference_parse` extracts content into owned `Entry` values; `explain` then
//! indexes aliases and checks replacement/related keys. The localized route projects fresh entries
//! before that indexing step, so displayed names and indexes agree. Errors propagate to the explain
//! caller; no constructor caches a partially built pack or registry.

use crate::explain::{Entry, ExplainError, Registry};
use crate::explain_grammar::GrammarCatalog;
use crate::explain_locale::Projection;
use radix::module::driver::split_frontmatter;
use radix::module::locale::LocalePack;
use serde::Deserialize;
use std::collections::BTreeMap;

/// Entry-content constructors owned by `reference_parse`; these do not build term indexes or
/// perform registry-wide reference validation.
pub use crate::reference_parse::{entry_from_exempla, legacy_entry_from_redirect};

include!(concat!(env!("OUT_DIR"), "/reference_embedded.rs"));

/// One exact explain identity and the exemplum that owns its entry content.
///
/// A record alone is not validated; a `ReferencePack` checks term uniqueness, while entry
/// parsing and registry construction separately check content and references.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermRecord {
    /// The term a user may ask `faber explain` for: a canonical identity as
    /// authored in the corpus, not a locale-projected spelling. Matching is exact; this record
    /// does not trim, case-fold, or reject an empty term.
    pub term: String,
    /// Corpus-relative path label of the exemplum whose `explains` lists this term. A pack uses
    /// it as the source-map key; it need not exist on the caller's filesystem.
    pub primary: String,
}

/// One legacy redirect from `legacy-redirects.toml`: a historical or
/// familiar spelling that resolves to a canonical term.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegacyRedirect {
    /// The exact historical query key, matched without trimming or case folding. A constructed
    /// pack enforces uniqueness among redirects, but not separation from term-table keys.
    pub term: String,
    /// The canonical term the redirect resolves to. Guaranteed to exist in
    /// the term table by [`ReferencePack::from_sources`]. That check establishes existence,
    /// not the target entry's `canonical` flag, which is checked when building a registry.
    pub canonical: String,
    /// Guidance used as the redirect entry's summary, trimmed and period-terminated during
    /// entry construction. This data type itself does not enforce one-line or nonempty text.
    pub message: String,
}

/// Resolved lookup borrowing the term table and, for a legacy spelling, its redirect row.
///
/// This is an ownership lookup before content parsing, not the registry's alias-aware lookup.
/// Neither variant proves the selected entry has valid syntax text or an executable example.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedTerm<'a> {
    /// The query is an exact term-table identity, taking precedence over any redirect with
    /// the same spelling. This does not inspect the eventual entry's `canonical` flag.
    Canonical(&'a TermRecord),
    /// The query is a legacy spelling: `redirect` names it and `canonical`
    /// is the entry to use instead.
    Legacy {
        /// The matched redirect row.
        redirect: &'a LegacyRedirect,
        /// The ownership record targeted by the redirect, borrowed from the same pack. Its
        /// eventual entry's canonical flag is not established by this lookup.
        canonical: &'a TermRecord,
    },
}

/// Term table built from exempla frontmatter.
///
/// Invariants established by [`Self::from_sources`]: every term is explained
/// by exactly one file, every legacy term appears once and points at a term
/// that exists, and `terms` is sorted by term so registry order does not
/// depend on file order. These are table invariants only: content, aliases, canonical-entry
/// status, and related keys are not validated until registry construction. Empty inputs with
/// an empty redirect list produce a valid empty pack. Term and redirect indexes are separate:
/// the same key may occur once in each table, although building a registry from both will
/// reject the resulting duplicate entry term.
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
/// Carries a human-readable corpus/schema failure rather than a compiler code, issue, or
/// source span. Constructors return it without reporting; reference commands can convert it
/// into `ExplainError` for their existing error path. Construction is not cached here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceError {
    /// What went wrong, prefixed with the corpus-relative path when known.
    pub message: String,
}

impl std::fmt::Display for ReferenceError {
    /// Render the stored message verbatim, without appending a newline or corpus context.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ReferenceError {}

impl ReferenceError {
    /// Store a maintainer-facing failure message without printing it or adding source context.
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

// Reference failures surface through the error type the explain command
// already reports, so callers need no second handling path.
impl From<ReferenceError> for ExplainError {
    /// Transfer the reference failure's message into the explain command's error channel.
    fn from(error: ReferenceError) -> Self {
        ExplainError::new(error.message)
    }
}

/// The `explains` key of an exemplum's frontmatter. Its absence means the
/// exemplum explains nothing and contributes no terms.
#[derive(Debug, Default, Deserialize)]
struct ExplainsFrontmatter {
    /// Exact ownership keys contributed by this source; absent or empty retains no source.
    #[serde(default)]
    explains: Vec<String>,
}

/// On-disk shape of `legacy-redirects.toml`; the `redirects` key is required even when empty.
#[derive(Debug, Deserialize)]
struct LegacyRedirectsFile {
    /// Rows in authored order, preserved through registry entry construction.
    redirects: Vec<LegacyRedirectRow>,
}

/// One `[[redirects]]` row; all three strings are required, and extra keys are ignored.
#[derive(Debug, Deserialize)]
struct LegacyRedirectRow {
    /// Exact historical query key, checked for duplication during pack construction.
    term: String,
    /// Exact term-table target; entry canonicality is checked later by the registry.
    canonical: String,
    /// Summary guidance passed to the content parser for normalization.
    message: String,
}

impl ReferencePack {
    /// The reference compiled into this binary, built from the exempla and
    /// legacy-redirect tables the build script generated into `OUT_DIR`. Each call constructs a
    /// fresh owned pack without disk access; it does not cache or validate full entry content.
    ///
    /// # Errors
    ///
    /// Returns the same schema and term/redirect-integrity errors as [`Self::from_sources`].
    /// These are runtime construction errors, not necessarily build-script failures.
    pub fn embedded() -> Result<Self, ReferenceError> {
        Self::from_sources(EMBEDDED_EXEMPLA, EMBEDDED_LEGACY_REDIRECTS)
    }

    /// Build the term table from `(corpus-relative path, source)` pairs.
    ///
    /// A file contributes the terms its frontmatter lists under `explains`;
    /// files without that key are ignored, and their source text is not kept.
    /// Terms are ordered by term string so the registry does not depend on
    /// file order. Input paths must uniquely identify source contents; repeated path labels
    /// are rejected. Paths are labels, not files to open. Unknown frontmatter keys are tolerated,
    /// and empty term strings are not rejected at this layer. No aliases or locale spellings are
    /// indexed here. Terms and redirects retain their strings verbatim, so whitespace and case
    /// affect both duplicate detection and target lookup. An empty redirect list is written as
    /// `redirects = []`, not an empty TOML document.
    ///
    /// # Errors
    ///
    /// Returns an error when a source's frontmatter cannot be split or parsed as
    /// TOML, when a contributing path label is repeated, when a term is repeated (even within the
    /// same file), when the legacy redirects do not parse, when a legacy redirect is duplicated,
    /// or when it points at a term no file explains.
    pub fn from_sources(files: &[(&str, &str)], legacy_toml: &str) -> Result<Self, ReferenceError> {
        let mut terms = Vec::new();
        let mut sources = BTreeMap::new();
        for (path, source) in files {
            let explains = explains_of(path, source)?;
            if explains.is_empty() {
                continue;
            }
            if sources.contains_key(*path) {
                return Err(ReferenceError::new(format!(
                    "duplicate source path label {:?}",
                    path
                )));
            }
            sources.insert((*path).to_owned(), (*source).to_owned());
            for term in explains {
                terms.push(TermRecord {
                    term,
                    primary: (*path).to_owned(),
                });
            }
        }
        // Sort before allocating indexes: stored positions must identify the final sorted
        // vector, not source traversal ordinals that would change meaning after sorting.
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

    /// Borrow every exact term record in lexicographic string order. An empty slice means no
    /// source contributed terms, not a failed or deferred parse. This excludes legacy redirect
    /// rows unless the same spelling is independently present in the term table.
    pub fn terms(&self) -> &[TermRecord] {
        &self.terms
    }

    /// The total number of ownership keys, excluding legacy redirects and aliases. This is not
    /// a source-file count: one exemplum may own several terms.
    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    /// Borrow every legacy redirect in authored table order; empty means no redirects.
    pub fn legacy_redirects(&self) -> &[LegacyRedirect] {
        &self.legacy
    }

    /// Look up an exact identity, case-sensitively and without trimming. `None` means no source
    /// explains that key; aliases, redirects, and locale spellings are not consulted.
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

    /// Look up a legacy spelling exactly, without following it or consulting the term table.
    /// `None` means no redirect row has that key; matching is case- and whitespace-sensitive.
    pub fn legacy_redirect(&self, name: &str) -> Option<&LegacyRedirect> {
        self.legacy_index
            .get(name)
            .map(|index| &self.legacy[*index])
    }

    /// Resolve a canonical term or legacy spelling. `None` means the query is
    /// neither: the caller reports the miss, not a broken redirect chain
    /// (every redirect's target exists by construction). Exact term keys win over redirect
    /// keys. No trimming, case folding, alias lookup, or locale projection is performed; the
    /// result borrows this pack and does not parse the exemplum body.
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
    /// Canonical table entries appear in term order, followed by redirects in file order.
    /// Construction is fresh on each call and leaves the pack unchanged. Alias and replacement
    /// validation belongs to the registry; examples are extracted as text, not compiled. The
    /// term table itself is not projected or modified; a later call can build a different locale
    /// registry from the same pack.
    ///
    /// # Errors
    ///
    /// Returns an error if an exempla entry or a legacy redirect entry fails to build, or if the
    /// assembled registry has duplicate term/alias keys, missing related keys, or replacement
    /// targets that are absent or non-canonical. A redirect to another redirect is not followed
    /// as a chain: registry validation requires its immediate target entry to be canonical.
    pub fn build_registry(&self) -> Result<Registry, ExplainError> {
        let mut entries = self.build_entries()?;
        let grammar = GrammarCatalog::embedded()?;
        attach_grammar_rules(&mut entries, &grammar)?;
        Registry::from_entries(entries)
    }

    /// Parse exempla entries and build a [`Registry`] projected through one
    /// reader locale pack (see `crate::explain_locale`).
    ///
    /// Starts from fresh identity entries, projects display/reference keys and selected prose,
    /// then sorts by displayed term before indexing. Example source is not translated. Renamed
    /// identity hints are installed only after registry validation succeeds. The supplied pack
    /// is used as-is; no locale lookup or I/O occurs.
    ///
    /// # Errors
    ///
    /// Returns an error if an entry fails to build, or if the projected
    /// registry fails validation (for example a projected spelling that
    /// collides with a legacy redirect). Missing locale rows are not an error by themselves;
    /// projection keeps the identity spelling unless collision qualification changes it.
    pub fn build_registry_for(&self, pack: &LocalePack) -> Result<Registry, ExplainError> {
        let mut entries = self.build_entries()?;
        let grammar = GrammarCatalog::for_pack(pack)?;
        attach_grammar_rules(&mut entries, &grammar)?;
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
        registry.set_renamed(renamed, &pack.metadata.id);
        Ok(registry)
    }

    /// One entry per term, then one derived entry per legacy redirect. A redirect entry copies
    /// its syntax and example from its target, so the term entries are collected into a keyed
    /// map before redirects are built. Multiple terms from one file parse that source
    /// independently, allowing aliases to attach only to its primary term. Private pack fields
    /// ensure every indexed source/redirect target exists, justifying the direct map indexing.
    /// The map owns clones rather than references so new redirect entries can be appended to
    /// `entries` without borrowing that vector.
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

/// Resolve each entry's authored `productions = [...]` IDs against the supplied grammar catalog.
fn attach_grammar_rules(
    entries: &mut [Entry],
    grammar: &GrammarCatalog,
) -> Result<(), ExplainError> {
    for entry in entries {
        if entry.production_ids.is_empty() {
            continue;
        }
        entry.grammar_rules = grammar.resolve_ids(&entry.term, &entry.production_ids)?;
    }
    Ok(())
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

/// Parse redirect rows in authored order; shape errors name `legacy-redirects.toml`.
/// Unknown row keys are ignored by deserialization. Duplicate keys and missing targets are
/// checked by `from_sources`, not this schema conversion.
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
