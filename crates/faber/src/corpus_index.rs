//! Shared schema for the build-time embedded corpus index and archive.
//!
//! `build.rs` and `embedded_corpus` both compile this module so the serialized
//! metadata index (`corpus_index.postcard`) and compressed file archive
//! (`corpus_archive.postcard.gz`) share one layout without duplicating definitions.

use serde::{Deserialize, Serialize};

/// Metadata for one embedded corpus entry, stored uncompressed in the index
/// so listing and metadata filtering avoid decompressing source payloads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusEntryMeta {
    /// Corpus-relative identifier without the leading `corpus/` prefix
    /// (for example, `reference/grammar/verbum/verbum-01.fab`).
    pub id: String,
    /// Top-level corpus suite name (for example, `reference`, `norma`, `product`).
    pub suite: String,
    /// Primary term from frontmatter `term` (or case stem if absent).
    pub term: String,
    /// Entry kind from frontmatter `kind` (for example, `case`, `reject`, `keyword`).
    pub kind: String,
    /// Category from frontmatter `category`.
    pub category: String,
    /// Grammar production identifiers from frontmatter `grammar`.
    pub grammar: Vec<String>,
    /// Related terms or entries from frontmatter `related`.
    pub related: Vec<String>,
    /// One-line summary from frontmatter `summary`.
    pub summary: String,
    /// Authoring locale from frontmatter `locale` (defaults to `en`).
    pub locale: String,
    /// Whether this entry uses canonical syntax (defaults to `true`).
    pub canonical: bool,
    /// Expected diagnostic codes from frontmatter `diagnostic` / `diagnostics`.
    pub diagnostics: Vec<String>,
    /// Whether this entry is an expected-failure / reject case.
    pub is_reject: bool,
    /// Whether this entry is a multi-file package directory rather than a single `.fab` file.
    pub is_package: bool,
    /// Corpus-relative path of the primary `.fab` file for this entry.
    pub entry_file: String,
}

/// One raw file stored inside the gzip-compressed embedded corpus archive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusArchiveEntry {
    /// Corpus-relative path using forward slashes (for example, `reference/corpus.toml`).
    pub path: String,
    /// Exact file bytes.
    pub bytes: Vec<u8>,
}

/// Complete gzip-compressed embedded corpus payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusArchive {
    /// FNV-1a 64-bit hex digest over all archived paths and bytes.
    pub digest: String,
    /// Sorted list of all embedded corpus files.
    pub files: Vec<CorpusArchiveEntry>,
}
