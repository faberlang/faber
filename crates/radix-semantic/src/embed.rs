//! Driver-supplied contents and rejection reasons for build-time file embeds.
//!
//! `radix-module` resolves authored `insere` paths before analysis and supplies
//! `InsereFiles` through pass configuration. That driver owns file access,
//! package-root discovery, path containment, and build-input tracking; this
//! module stores its answers without normalizing paths or reading files. A
//! supplied answer is trusted data, not proof that the driver enforced its path
//! policy; callers constructing a table must uphold that boundary themselves.
//!
//! Keys are exact authored path spellings for one source module. Missing keys
//! fail closed as `NoSourceRoot`, including analysis without driver context.
//! Typechecking determines the embed's expected type; `passes/insere_fold.rs`
//! consumes these answers, validates UTF-8 for text, and replaces embeds with
//! literals or recovery errors. The helpers here encode literal payloads, not
//! complete source tokens. They emit no diagnostics or runtime I/O; the fold
//! pass reports embed failures through SEM061 and stable issue identities.

use std::collections::BTreeMap;

/// Why the driver could not supply an embedded file.
/// No source span is stored: the fold attaches each occurrence's span when it
/// reports a shared path's rejection. Other fold failures, such as invalid UTF-8
/// or an unsupported slot type, are not driver rejections in this enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InsereRejection {
    /// The path is absolute; embeds are package-relative only.
    AbsolutePath,
    /// The path leaves the package root (through `..` or a symlink).
    EscapesPackage,
    /// No file exists at the resolved path, or the authored path normalizes to empty.
    Missing,
    /// The path could not be resolved or read (for example, a directory or
    /// insufficient permissions).
    Unreadable,
    /// No usable source-file root was supplied (for example, stdin or in-memory
    /// analysis). Also used by `InsereFiles::get` for an omitted table entry.
    NoSourceRoot,
}

impl InsereRejection {
    /// Stable SEM061 issue argument for this rejection, independent of locale.
    /// This returns a key only; it does not construct or emit a diagnostic.
    #[must_use]
    pub const fn issue(self) -> &'static str {
        match self {
            Self::AbsolutePath => "insere_path_absolute",
            Self::EscapesPackage => "insere_path_escapes_package",
            Self::Missing => "insere_file_missing",
            Self::Unreadable => "insere_file_unreadable",
            Self::NoSourceRoot => "insere_no_source_root",
        }
    }

    /// Central-registry diagnostic identity for this SEM061 rejection.
    #[must_use]
    pub const fn diagnostic_id(self) -> radix_diagnostics::DiagnosticId {
        match self {
            Self::AbsolutePath => radix_diagnostics::DiagnosticId::EmbedPathAbsolute,
            Self::EscapesPackage => radix_diagnostics::DiagnosticId::EmbedPathEscapesPackage,
            Self::Missing => radix_diagnostics::DiagnosticId::EmbedFileMissing,
            Self::Unreadable => radix_diagnostics::DiagnosticId::EmbedFileUnreadable,
            Self::NoSourceRoot => radix_diagnostics::DiagnosticId::EmbedNoSourceRoot,
        }
    }
}

/// Owned driver answer for one authored embed path.
/// Byte contents have not yet been validated against the expected semantic type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InsereSource {
    /// Successfully read raw contents; empty bytes represent a valid empty file.
    Bytes(Vec<u8>),
    /// Resolution or reading failed; no partial contents are supplied.
    Rejected(InsereRejection),
}

/// Embed answers for one source module, keyed by exact authored path spelling.
///
/// The table does not verify path policy or provenance of supplied bytes.
/// Repeated uses of the same spelling share one answer; an empty table rejects
/// every lookup through the `NoSourceRoot` fallback.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InsereFiles {
    /// Exact authored keys, not canonical filesystem paths; no spans or dependency list.
    entries: BTreeMap<String, InsereSource>,
}

impl InsereFiles {
    /// Create an empty table without accessing the filesystem.
    /// Until populated, every lookup returns `Rejected(NoSourceRoot)`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Record an answer under an exact authored spelling, replacing any prior one.
    /// The caller owns path validation; no normalization or filesystem access occurs.
    pub fn insert(&mut self, path: impl Into<String>, source: InsereSource) {
        self.entries.insert(path.into(), source);
    }

    /// Borrow an answer by exact authored spelling, without normalizing it.
    ///
    /// Missing entries borrow a static `Rejected(NoSourceRoot)` sentinel, not
    /// `None`. This is also used if a supplied table omitted this particular
    /// path; it does not prove that the entire analysis lacked driver context.
    #[must_use]
    pub fn get(&self, path: &str) -> &InsereSource {
        const UNRESOLVED: InsereSource = InsereSource::Rejected(InsereRejection::NoSourceRoot);
        self.entries.get(path).unwrap_or(&UNRESOLVED)
    }
}

/// Render embedded UTF-8 text as a `textus` literal payload.
///
/// Returns contents without surrounding quotes or a literal prefix, suitable
/// for interning as a HIR string literal. The interner stores source escapes,
/// so raw embedded text must use that representation as well. Backslash, quote,
/// newline, carriage return, tab, and NUL are escaped; other Unicode scalars
/// are retained. Empty input produces an empty payload. This performs no UTF-8
/// validation because `text` is already a Rust string. Input must be decoded
/// text, not an already escaped literal payload: existing backslashes are escaped
/// again. This helper does not normalize newlines or Unicode.
#[must_use]
pub fn textus_literal_payload(text: &str) -> String {
    let mut payload = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\\' => payload.push_str("\\\\"),
            '"' => payload.push_str("\\\""),
            '\n' => payload.push_str("\\n"),
            '\r' => payload.push_str("\\r"),
            '\t' => payload.push_str("\\t"),
            '\0' => payload.push_str("\\u{0}"),
            other => payload.push(other),
        }
    }
    payload
}

/// Encode bytes as a lowercase, contiguous hexadecimal literal payload.
///
/// Returns exactly two digits per byte, including leading zeroes, with no
/// prefix, quotes, separators, or UTF-8 interpretation. Empty input produces
/// an empty payload, suitable for interning as a HIR byte literal. Unlike text
/// escaping, each input byte is encoded independently; embedded NUL and arbitrary
/// non-UTF-8 data require no special failure path.
#[must_use]
pub fn octeti_literal_payload(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut payload = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        payload.push(char::from(HEX[usize::from(byte >> 4)]));
        payload.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    payload
}
