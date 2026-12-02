//! Embedded opt-in corpus index, search, source lookup, and cache materialization.
//!
//! `build.rs` compiles `corpus_index.postcard` (uncompressed metadata) and
//! `corpus_archive.postcard.gz` (gzipped source files) into the binary. Metadata
//! listing and tag filtering read only the index without decompressing payloads;
//! full-text search, `show`, `emit`, and `run` decompress the archive on demand
//! once per process.

use crate::corpus_index::{CorpusArchive, CorpusEntryMeta};
use crate::explain_locale::rewrite_prose;
use flate2::read::GzDecoder;
use radix::module::locale::LocalePack;
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

include!(concat!(env!("OUT_DIR"), "/corpus_embedded.rs"));

pub(crate) const COMPLETE_MARKER: &str = ".faber-corpus-complete";

static INDEX_CACHE: OnceLock<Result<Vec<CorpusEntryMeta>, String>> = OnceLock::new();
static ARCHIVE_CACHE: OnceLock<Result<BTreeMap<String, Vec<u8>>, String>> = OnceLock::new();

/// Filter criteria for `faber corpus list` and `faber corpus search`.
#[derive(Debug, Default, Clone)]
pub struct CorpusFilter {
    /// Restrict to a specific suite (`reference`, `norma`, `product`).
    pub suite: Option<String>,
    /// Match entries whose `term` matches (case-insensitive substring, raw or locale-projected).
    pub term: Option<String>,
    /// Match entries whose `kind` matches (case-insensitive exact).
    pub kind: Option<String>,
    /// Match entries whose `category` matches (case-insensitive exact).
    pub category: Option<String>,
    /// Match entries listing this grammar production (case-insensitive substring).
    pub grammar: Option<String>,
    /// Match entries listing this related term (case-insensitive exact, raw or locale-projected).
    pub related: Option<String>,
    /// Match entries expecting this diagnostic code (implies `include_reject`).
    pub diagnostic: Option<String>,
    /// Include expected-failure (`is_reject`) and non-canonical entries.
    pub include_reject: bool,
}

/// Locale spelling maps derived from one reader [`LocalePack`] (Latin canonical
/// identity → reader locale spelling).
pub struct LocaleProjection {
    pack: LocalePack,
    prose_words: BTreeMap<String, String>,
}

impl LocaleProjection {
    /// Load a projection for `locale`. Returns `None` for the canonical identity
    /// locale (`la`) or when `locale` is `None` or not embedded.
    #[must_use]
    pub fn load(locale: Option<&str>) -> Option<Self> {
        let loc = locale.filter(|loc| !loc.eq_ignore_ascii_case("la"))?;
        let pack = crate::package::embedded_conversion_locale_pack(loc).ok()?;
        let prose_words = prose_word_map(&pack);
        Some(Self { pack, prose_words })
    }

    /// Project a corpus entry's canonical `term` into this reader locale.
    #[must_use]
    pub fn term_for<'a>(&'a self, entry: &'a CorpusEntryMeta) -> &'a str {
        self.spelling_for(&entry.term, entry.kind.eq_ignore_ascii_case("type"))
            .unwrap_or(&entry.term)
    }

    /// Project a canonical identity token (e.g., a `related` key) into this reader locale.
    #[must_use]
    pub fn related_for<'a>(&'a self, identity: &'a str) -> &'a str {
        self.spelling_for(identity, false).unwrap_or(identity)
    }

    /// Project backtick-delimited canonical identifiers in an entry's `summary`.
    #[must_use]
    pub fn summary_for(&self, summary: &str) -> String {
        if summary.is_empty() {
            return String::new();
        }
        rewrite_prose(summary, &self.prose_words)
    }

    fn spelling_for(&self, identity: &str, prefer_type: bool) -> Option<&str> {
        let keyword = self
            .pack
            .keywords
            .get(identity)
            .map(|row| row.canonical.as_str());
        let ty = self
            .pack
            .types
            .get(identity)
            .map(|row| row.canonical.as_str());
        let intrinsic = self
            .pack
            .intrinsics
            .get(identity)
            .map(|row| row.canonical.as_str());
        if prefer_type {
            ty.or(keyword).or(intrinsic)
        } else {
            keyword.or(ty).or(intrinsic)
        }
    }
}

fn prose_word_map(pack: &LocalePack) -> BTreeMap<String, String> {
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
        .filter(|(key, spelling)| {
            key.as_str() != *spelling
                && !key.is_empty()
                && key
                    .chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
        })
        .map(|(key, spelling)| (key.clone(), spelling.to_owned()))
        .collect()
}

/// Return the decoded metadata index for all embedded corpus entries.
///
/// # Errors
/// Returns an error if the build-time embedded index bytes cannot be decoded.
pub fn index() -> Result<&'static [CorpusEntryMeta], String> {
    INDEX_CACHE
        .get_or_init(|| {
            postcard::from_bytes::<Vec<CorpusEntryMeta>>(EMBEDDED_CORPUS_INDEX_BYTES)
                .map_err(|err| format!("decode embedded corpus index: {err}"))
        })
        .as_deref()
        .map_err(Clone::clone)
}

/// Return the FNV-1a hex digest of the embedded corpus archive.
#[must_use]
pub fn digest() -> &'static str {
    EMBEDDED_CORPUS_DIGEST
}

/// Resolve the active reader locale: explicit flag, active package manifest, or default (`en`).
#[must_use]
pub fn resolve_active_locale(explicit: Option<&str>) -> String {
    if let Some(locale) = explicit {
        return locale.to_owned();
    }
    crate::package::manifest_locale(Path::new("."))
        .unwrap_or_else(|| crate::package::DEFAULT_CODE_LOCALE.to_owned())
}

fn archive_files() -> Result<&'static BTreeMap<String, Vec<u8>>, &'static str> {
    ARCHIVE_CACHE
        .get_or_init(|| {
            let mut decoder = GzDecoder::new(EMBEDDED_CORPUS_ARCHIVE_GZ);
            let mut raw = Vec::new();
            decoder
                .read_to_end(&mut raw)
                .map_err(|err| format!("decompress embedded corpus archive: {err}"))?;
            let archive = postcard::from_bytes::<CorpusArchive>(&raw)
                .map_err(|err| format!("decode embedded corpus archive: {err}"))?;
            let mut map = BTreeMap::new();
            for entry in archive.files {
                map.insert(entry.path, entry.bytes);
            }
            Ok(map)
        })
        .as_ref()
        .map_err(String::as_str)
}

/// Read the raw UTF-8 source of an embedded corpus entry's primary `.fab` file.
///
/// # Errors
/// Returns an error if the embedded archive cannot be decoded, the entry's source
/// file is missing, or the bytes are not valid UTF-8.
pub fn read_source(entry: &CorpusEntryMeta) -> Result<&'static str, String> {
    let files = archive_files().map_err(str::to_owned)?;
    let bytes = files
        .get(&entry.entry_file)
        .ok_or_else(|| format!("missing embedded source for {}", entry.id))?;
    std::str::from_utf8(bytes).map_err(|err| {
        format!(
            "embedded source {} is not valid UTF-8: {err}",
            entry.entry_file
        )
    })
}

/// Search and filter embedded corpus entries.
///
/// When `query` is `None`, only the uncompressed metadata index is consulted.
/// When `query` is `Some`, both locale-projected metadata (`term`, `related`,
/// `summary`) and source text are searched.
///
/// # Errors
/// Returns an error if the embedded corpus index cannot be decoded.
pub fn search(
    query: Option<&str>,
    filter: &CorpusFilter,
    locale: Option<&str>,
) -> Result<Vec<&'static CorpusEntryMeta>, String> {
    let entries = index()?;
    let include_reject = filter.include_reject || filter.diagnostic.is_some();
    let projection = LocaleProjection::load(locale);
    let query_lower = query
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .map(str::to_ascii_lowercase);

    Ok(entries
        .iter()
        .filter(|entry| matches_filter(entry, filter, include_reject, projection.as_ref()))
        .filter(|entry| {
            let Some(q) = query_lower.as_deref() else {
                return true;
            };
            matches_query(entry, q, projection.as_ref())
        })
        .collect())
}

fn matches_filter(
    entry: &CorpusEntryMeta,
    filter: &CorpusFilter,
    include_reject: bool,
    projection: Option<&LocaleProjection>,
) -> bool {
    if !include_reject && (entry.is_reject || !entry.canonical) {
        return false;
    }
    if let Some(suite) = filter.suite.as_deref()
        && !entry.suite.eq_ignore_ascii_case(suite)
    {
        return false;
    }
    if let Some(term) = filter.term.as_deref() {
        let needle = term.to_ascii_lowercase();
        let raw_match = entry.term.to_ascii_lowercase().contains(&needle);
        let projected_match = projection
            .is_some_and(|proj| proj.term_for(entry).to_ascii_lowercase().contains(&needle));
        if !raw_match && !projected_match {
            return false;
        }
    }
    if let Some(kind) = filter.kind.as_deref()
        && !entry.kind.eq_ignore_ascii_case(kind)
    {
        return false;
    }
    if let Some(category) = filter.category.as_deref()
        && !entry.category.eq_ignore_ascii_case(category)
    {
        return false;
    }
    if let Some(grammar) = filter.grammar.as_deref() {
        let needle = grammar.to_ascii_lowercase();
        if !entry
            .grammar
            .iter()
            .any(|g| g.to_ascii_lowercase().contains(&needle))
        {
            return false;
        }
    }
    if let Some(related) = filter.related.as_deref()
        && !entry.related.iter().any(|r| {
            r.eq_ignore_ascii_case(related)
                || projection.is_some_and(|proj| proj.related_for(r).eq_ignore_ascii_case(related))
        })
    {
        return false;
    }
    if let Some(diagnostic) = filter.diagnostic.as_deref()
        && !entry
            .diagnostics
            .iter()
            .any(|d| d.eq_ignore_ascii_case(diagnostic))
    {
        return false;
    }
    true
}

fn matches_query(
    entry: &CorpusEntryMeta,
    query_lower: &str,
    projection: Option<&LocaleProjection>,
) -> bool {
    if entry.id.to_ascii_lowercase().contains(query_lower)
        || entry.term.to_ascii_lowercase().contains(query_lower)
        || entry.category.to_ascii_lowercase().contains(query_lower)
        || entry.summary.to_ascii_lowercase().contains(query_lower)
        || entry
            .grammar
            .iter()
            .any(|g| g.to_ascii_lowercase().contains(query_lower))
        || entry
            .related
            .iter()
            .any(|r| r.to_ascii_lowercase().contains(query_lower))
    {
        return true;
    }
    if let Some(proj) = projection {
        if proj
            .term_for(entry)
            .to_ascii_lowercase()
            .contains(query_lower)
        {
            return true;
        }
        if entry.related.iter().any(|r| {
            proj.related_for(r)
                .to_ascii_lowercase()
                .contains(query_lower)
        }) {
            return true;
        }
        if !entry.summary.is_empty()
            && proj
                .summary_for(&entry.summary)
                .to_ascii_lowercase()
                .contains(query_lower)
        {
            return true;
        }
    }
    if let Ok(source) = read_source(entry)
        && source.to_ascii_lowercase().contains(query_lower)
    {
        return true;
    }
    false
}

/// Resolve an embedded corpus entry by full ID, stem, unique path suffix, or term.
///
/// # Errors
/// Returns an error if the ID is empty, ambiguous, or matches no embedded entry.
pub fn resolve_entry(id_or_term: &str) -> Result<&'static CorpusEntryMeta, String> {
    resolve_entry_in_locale(id_or_term, None)
}

/// Resolve an embedded corpus entry by full ID, stem, unique path suffix, raw term,
/// or locale-projected term.
///
/// # Errors
/// Returns an error if the ID is empty, ambiguous, or matches no embedded entry.
pub fn resolve_entry_in_locale(
    id_or_term: &str,
    locale: Option<&str>,
) -> Result<&'static CorpusEntryMeta, String> {
    let normalized = id_or_term
        .trim()
        .trim_start_matches("corpus/")
        .trim_end_matches('/');
    if normalized.is_empty() {
        return Err("corpus entry ID cannot be empty".to_owned());
    }
    let entries = index()?;

    if let Some(exact) = entries.iter().find(|e| e.id == normalized) {
        return Ok(exact);
    }
    let with_fab = format!("{normalized}.fab");
    if let Some(exact_fab) = entries.iter().find(|e| e.id == with_fab) {
        return Ok(exact_fab);
    }

    let suffix_matches: Vec<&CorpusEntryMeta> = entries
        .iter()
        .filter(|e| {
            e.id.ends_with(&format!("/{normalized}"))
                || e.id.ends_with(&format!("/{normalized}.fab"))
        })
        .collect();
    if suffix_matches.len() == 1 {
        return Ok(suffix_matches[0]);
    }
    if suffix_matches.len() > 1 {
        let sample = suffix_matches
            .iter()
            .take(5)
            .map(|e| e.id.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "ambiguous corpus ID '{id_or_term}' ({} matches, e.g.: {sample})",
            suffix_matches.len()
        ));
    }

    let projection = LocaleProjection::load(locale);
    let term_matches: Vec<&CorpusEntryMeta> = entries
        .iter()
        .filter(|e| {
            e.term.eq_ignore_ascii_case(normalized)
                || projection
                    .as_ref()
                    .is_some_and(|proj| proj.term_for(e).eq_ignore_ascii_case(normalized))
        })
        .collect();
    if term_matches.len() == 1 {
        return Ok(term_matches[0]);
    }
    if term_matches.len() > 1 {
        let canonical_pos: Vec<&CorpusEntryMeta> = term_matches
            .iter()
            .copied()
            .filter(|e| e.canonical && !e.is_reject)
            .collect();
        if canonical_pos.len() == 1 {
            return Ok(canonical_pos[0]);
        }
        let sample = term_matches
            .iter()
            .take(5)
            .map(|e| e.id.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "multiple corpus entries match term '{id_or_term}' ({} matches, e.g.: {sample})",
            term_matches.len()
        ));
    }

    Err(format!("no embedded corpus entry matches '{id_or_term}'"))
}

/// Materialize the embedded corpus into `cache_dir()/faber-corpus-{DIGEST}`
/// and return the root directory containing the embedded suites (e.g. `reference/`).
///
/// # Errors
/// Returns an error if the archive cannot be decoded or the cache directory cannot be written.
pub fn materialize_corpus_root() -> Result<PathBuf, String> {
    materialize_corpus_root_in(&crate::package::embedded_runtime::cache_dir())
}

pub(crate) fn materialize_corpus_root_in(parent: &Path) -> Result<PathBuf, String> {
    let root = parent.join(format!("faber-corpus-{EMBEDDED_CORPUS_DIGEST}"));
    if root.join(COMPLETE_MARKER).is_file() {
        return Ok(root);
    }
    let files = archive_files().map_err(str::to_owned)?;
    materialize(parent, &root, files)
        .map_err(|err| format!("failed to materialize embedded corpus: {err}"))?;
    if root.join(COMPLETE_MARKER).is_file() {
        Ok(root)
    } else {
        Err("embedded corpus materialization completed without marker".to_owned())
    }
}

fn discard_staging(staging: &Path) {
    fs::remove_dir_all(staging).ok();
}

fn materialize(parent: &Path, root: &Path, files: &BTreeMap<String, Vec<u8>>) -> io::Result<()> {
    static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);
    fs::create_dir_all(parent)?;
    let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
    let staging = parent.join(format!(
        ".faber-corpus-staging-{}-{}-{seq}",
        EMBEDDED_CORPUS_DIGEST,
        std::process::id()
    ));
    if staging.exists() {
        discard_staging(&staging);
    }
    fs::create_dir_all(&staging)?;

    let write_result = (|| -> io::Result<()> {
        for (rel, bytes) in files {
            let dest = staging.join(rel);
            if let Some(dir) = dest.parent() {
                fs::create_dir_all(dir)?;
            }
            fs::write(&dest, bytes)?;
        }
        fs::write(staging.join(COMPLETE_MARKER), b"ok\n")?;
        Ok(())
    })();

    if let Err(err) = write_result {
        discard_staging(&staging);
        return Err(err);
    }

    match fs::rename(&staging, root) {
        Ok(()) => Ok(()),
        Err(err) => {
            discard_staging(&staging);
            if root.join(COMPLETE_MARKER).is_file() {
                Ok(())
            } else {
                Err(err)
            }
        }
    }
}
