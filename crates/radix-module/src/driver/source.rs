//! Raw-source preparation and body-relative byte indexing for diagnostics.
//!
//! Callers supply UTF-8 text and an origin label; even the path-based constructor does not read
//! a file. `frontmatter` owns delimiter splitting and `file_frontmatter` owns TOML decoding.
//! This adapter retains both raw text and the program-only slice, plus its raw byte offset.
//! Validated text fixtures remain borrowed in `PeeledSource`; reader-pack selection and lexing
//! occur later in `driver`, not during construction here.
//!
//! The line index always begins with zero, including for empty input. It indexes the peeled
//! body in bytes, and lookup returns one-based, byte-based lines/columns rather than display
//! cell or Unicode scalar columns. Raw-file line adjustment belongs to the driver. Pass body
//! offsets to lookup without adding `body_byte_offset`: that offset translates a body byte
//! position to the raw document, not a line number. Keeping the index coherent requires callers
//! not to mutate `content` after construction.
//!
//! Malformed frontmatter and unrepresentable recorded offsets return `SourceLoadError`; no
//! diagnostic is emitted automatically. `source_load_diagnostic` supplies the driver's parse
//! diagnostic wrapper. Line lookup uses binary search without I/O. The index checks newline
//! positions for `u32` representability, not the length of a final line with no newline.

use super::file_frontmatter::{FileFrontmatter, parse_file_frontmatter};
use super::frontmatter::{
    DocumentSection, ExplainSection, FrontmatterError, IrSection, LeanSection, LicenseSection, SectionFormat,
    SectionStream, SectionWarning, SexpIrKind, SignatureSection, StreamSection, TestSection, split_frontmatter,
};
use crate::diagnostics::{Diagnostic, DiagnosticPhase};
use std::path::PathBuf;

/// Errors while constructing a [`SourceFile`] from raw text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceLoadError {
    /// Section splitting failed: a malformed, misplaced or duplicate marker, a missing or empty
    /// program, a BOM, or an unrepresentable offset. Carries the source label and the named error.
    Frontmatter(String, FrontmatterError),
    /// Frontmatter could be split but its contents were not valid TOML.
    /// The string contains the source label and parser detail.
    Toml(String),
    /// A recorded body line start exceeds `u32::MAX`; the string is display-ready detail.
    /// This does not detect an oversized final line with no following newline.
    TooLarge(String),
}

impl std::fmt::Display for SourceLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Frontmatter(name, error) => write!(f, "{name}: {error}"),
            Self::Toml(message) | Self::TooLarge(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for SourceLoadError {}

/// Borrowed Faber body plus owned frontmatter metadata from a single raw document.
///
/// Results from `peel_raw_source` borrow an unchanged slice of the caller's raw text: peeling
/// does not normalize bytes or resolve a reader locale. Public fields allow manual construction,
/// so callers constructing this carrier themselves must preserve the body/offset relationship.
#[derive(Debug, Clone, PartialEq)]
pub struct PeeledSource<'a> {
    /// Optional shebang as written on the first line.
    pub shebang: Option<&'a str>,
    /// Program-only slice; a labelled file may bound it before later fixture sections.
    pub body: &'a str,
    /// Parsed table; `None` means no frontmatter, while `Some(empty)` means an empty block.
    pub frontmatter: Option<FileFrontmatter>,
    /// Program start in the raw document, in bytes; zero when no prefix is peeled.
    pub body_byte_offset: u32,
    /// The file's `+++ faber test` section, if present.
    pub test: Option<TestSection<'a>>,
    /// Whether an authored program body is present.
    pub has_program: bool,
    /// Auxiliary sections in original document order.
    pub sections: Vec<DocumentSection<'a>>,
    /// Non-fatal section findings; see [`section_warning_diagnostics`].
    pub warnings: Vec<SectionWarning>,
}

impl<'a> PeeledSource<'a> {
    /// Sections with the given registered format, in document order.
    pub fn sections_by_format<'s>(&'s self, format: &'s str) -> impl Iterator<Item = &'s DocumentSection<'a>> + 's {
        self.sections
            .iter()
            .filter(move |section| section.format == format)
    }
    /// Typed IR sections in document order.
    #[must_use]
    pub fn ir_sections(&self) -> Vec<IrSection<'a>> {
        self.sections
            .iter()
            .filter_map(DocumentSection::as_ir)
            .collect()
    }
    /// Typed Lean sections in document order.
    #[must_use]
    pub fn lean_sections(&self) -> Vec<LeanSection<'a>> {
        self.sections
            .iter()
            .filter_map(DocumentSection::as_lean)
            .collect()
    }
    /// Typed license sections in document order.
    #[must_use]
    pub fn license_sections(&self) -> Vec<LicenseSection<'a>> {
        self.sections
            .iter()
            .filter_map(DocumentSection::as_license)
            .collect()
    }
    /// Typed stream sections in document order.
    #[must_use]
    pub fn stream_sections(&self) -> Vec<StreamSection<'a>> {
        self.sections
            .iter()
            .filter_map(DocumentSection::as_stream)
            .collect()
    }
    /// Optional explanation section.
    #[must_use]
    pub fn explain_section(&self) -> Option<ExplainSection<'a>> {
        self.sections.iter().find_map(DocumentSection::as_explain)
    }
    /// Typed terminal signature sections in document order.
    #[must_use]
    pub fn signature_sections(&self) -> Vec<SignatureSection<'a>> {
        self.sections
            .iter()
            .filter_map(DocumentSection::as_signature)
            .collect()
    }
}

/// Owned coordinates for an IR payload in an unchanged raw source document.
///
/// Values produced by peeling index the original UTF-8 document. Callers constructing
/// `IrSection` manually must also supply coherent offsets and content.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceIrSectionRange {
    /// Compiler tier named by the marker.
    pub kind: SexpIrKind,
    /// Marker digest, without its prefix, if supplied.
    pub digest: Option<String>,
    /// Inclusive payload start in the raw file.
    pub start: usize,
    /// Exclusive payload end in the raw file.
    pub end: usize,
    /// One-based marker line in the raw file.
    pub line: usize,
}

impl From<IrSection<'_>> for SourceIrSectionRange {
    fn from(section: IrSection<'_>) -> Self {
        let start = section.byte_offset as usize;
        Self {
            kind: section.kind,
            digest: section.digest.map(str::to_owned),
            start,
            end: start.saturating_add(section.content.len()),
            line: section.line,
        }
    }
}

/// Byte range of a validated text-section payload in [`SourceFile::raw_content`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceSectionRange {
    /// How the payload is written.
    pub format: SectionFormat,
    /// Which stream it describes.
    pub stream: SectionStream,
    /// Inclusive payload start in the raw file.
    pub start: usize,
    /// Exclusive payload end in the raw file.
    pub end: usize,
}

/// Wrap any source-load error as a parse-phase `PARSE052` diagnostic for `file`.
///
/// A section-splitting failure carries its own issue, physical line, named facts and help, so each
/// marker error is identifiable without reading prose. TOML and size failures use the
/// `invalid_frontmatter` issue. `file` labels the diagnostic independently of any name already in
/// the error; pass matching labels to avoid attributing one document's failure to another.
#[must_use]
pub fn source_load_diagnostic(file: &str, error: &SourceLoadError) -> Diagnostic {
    let SourceLoadError::Frontmatter(_, split) = error else {
        return Diagnostic::from_id_bridged_with_message(
            crate::diagnostics::DiagnosticId::InvalidFrontmatter,
            error.to_string(),
        )
        .with_phase(DiagnosticPhase::Parse)
        .with_file(file.to_owned())
        .with_help("the +++ toml header must contain valid TOML");
    };
    let id = frontmatter_error_diagnostic_id(split);
    let mut diagnostic = Diagnostic::from_id_bridged_with_message(id, error.to_string())
        .with_phase(DiagnosticPhase::Parse)
        .with_file(file.to_owned())
        .with_help(split.help());
    for (name, value) in split.facts() {
        diagnostic = diagnostic.with_arg(name, value);
    }
    diagnostic.line = split.line().and_then(|line| u32::try_from(line).ok());
    diagnostic
}

fn frontmatter_error_diagnostic_id(error: &FrontmatterError) -> crate::diagnostics::DiagnosticId {
    use crate::diagnostics::DiagnosticId;
    match error {
        FrontmatterError::ByteOrderMark => DiagnosticId::ByteOrderMark,
        FrontmatterError::UnterminatedLegacyHeader => DiagnosticId::UnterminatedLegacyHeader,
        FrontmatterError::SourceTooLarge => DiagnosticId::SourceTooLarge,
        FrontmatterError::MalformedMarker { .. } => DiagnosticId::MalformedSectionMarker,
        FrontmatterError::UnknownFormat { .. } => DiagnosticId::UnknownSectionFormat,
        FrontmatterError::UnknownName { format, .. } if format == "sexp" => DiagnosticId::MalformedSectionMarker,
        FrontmatterError::UnknownName { .. } => DiagnosticId::UnknownSectionName,
        FrontmatterError::DuplicateSection { .. } => DiagnosticId::DuplicateSection,
        FrontmatterError::TomlNotFirstLine { .. } => DiagnosticId::TomlNotFirstLine,
        FrontmatterError::StrayBareMarker { .. } => DiagnosticId::StrayBareMarker,
        FrontmatterError::MarkerInsideLegacyHeader { .. } => DiagnosticId::MarkerInsideLegacyHeader,
        FrontmatterError::TomlClosedByBareMarker { .. } => DiagnosticId::TomlClosedByBareMarker,
        FrontmatterError::MissingProgram => DiagnosticId::MissingFaberSection,
        FrontmatterError::EmptyProgram { .. } => DiagnosticId::EmptyFaberSection,
        FrontmatterError::EmptyTest { .. } => DiagnosticId::EmptyFaberTestSection,
        FrontmatterError::EmptySexpIrSection { .. } => DiagnosticId::EmptySexpIrSection,
        FrontmatterError::EmptyLeanSection { .. } => DiagnosticId::EmptyLeanSection,
        FrontmatterError::EmptyLicenseSection { .. } => DiagnosticId::EmptyLicenseSection,
        FrontmatterError::EmptySection { .. } => DiagnosticId::EmptyDocumentSection,
        FrontmatterError::Base64HashMissing { .. } => DiagnosticId::Base64HashMissing,
        FrontmatterError::Base64HashMismatch { .. } => DiagnosticId::Base64HashMismatch,
        FrontmatterError::InvalidBase64 { .. } => DiagnosticId::InvalidBase64,
        FrontmatterError::SectionAfterSignature { .. } => DiagnosticId::SectionAfterSignature,
        FrontmatterError::SignedDocumentImmutable { .. } => DiagnosticId::SignedDocumentImmutable,
    }
}

/// Section warnings as parse-phase `PARSE052` warning diagnostics for `file`, each with its issue,
/// physical line and help. They never stop compilation.
#[must_use]
pub fn section_warning_diagnostics(file: &str, warnings: &[SectionWarning]) -> Vec<Diagnostic> {
    use crate::diagnostics::DiagnosticId;
    warnings
        .iter()
        .map(|warning| {
            let id = match warning {
                SectionWarning::Base64OverCap { .. } => DiagnosticId::Base64SectionOverCap,
                SectionWarning::Base64LineTooLong { .. } => DiagnosticId::Base64LineTooLong,
            };
            let mut diagnostic = Diagnostic::from_id_bridged_with_message(id, format!("{file}: {warning}"))
                .with_phase(DiagnosticPhase::Parse)
                .with_file(file.to_owned())
                .with_help(warning.help());
            diagnostic.line = u32::try_from(warning.line()).ok();
            diagnostic
        })
        .collect()
}

/// Peel optional frontmatter from raw source without constructing a [`SourceFile`].
///
/// `name` labels errors only. This performs no file or locale lookup and builds no line index.
/// Success preserves the program's byte positions within `raw`: `body` is
/// `&raw[body_byte_offset as usize..][..body.len()]`, and sections may follow it. Frontmatter is parsed as TOML, not checked
/// against a compiler schema; metadata with an invalid locale type can fail in a later phase.
///
/// # Errors
///
/// Malformed file sections, a BOM, or unrepresentable program/section offsets return
/// `SourceLoadError::Frontmatter`; invalid TOML returns `SourceLoadError::Toml`.
/// This function does not check the peeled program's length.
pub fn peel_raw_source<'a>(name: &str, raw: &'a str) -> Result<PeeledSource<'a>, SourceLoadError> {
    let split = split_frontmatter(raw).map_err(|error| SourceLoadError::Frontmatter(name.to_owned(), error))?;

    let frontmatter = if let Some(text) = split.frontmatter_text {
        Some(parse_file_frontmatter(text).map_err(|error| SourceLoadError::Toml(format!("{name}: {error}")))?)
    } else {
        None
    };

    Ok(PeeledSource {
        shebang: split.shebang,
        body: split.body,
        frontmatter,
        body_byte_offset: split.body_byte_offset,
        test: split.test,
        has_program: split.has_program,
        sections: split.sections,
        warnings: split.warnings,
    })
}

/// Owned source text and body-relative lookup table needed for diagnostic rendering.
///
/// Constructors establish index/text coherence. Public fields permit inspection and ownership
/// transfer, but mutating `content` does not rebuild the private index; reconstruct the source
/// instead when changing text. `raw_content`, metadata, and body offset should describe the
/// same document for callers that translate positions back to raw source.
#[derive(Debug)]
pub struct SourceFile {
    /// Filesystem origin supplied by the caller; empty for inline sources.
    /// This is provenance only: constructors do not establish that the path exists.
    pub path: PathBuf,

    /// User-facing name used in diagnostics.
    pub name: String,

    /// Program-only source slice passed to the lexer and parser; it can end before the file ends.
    pub content: String,

    /// Original source text before optional frontmatter peeling.
    pub raw_content: String,

    /// Parsed frontmatter when a `+++` block was present on line 1.
    /// `None` means no block; an explicitly empty block yields `Some` with an empty table.
    pub frontmatter: Option<FileFrontmatter>,

    /// Validated text fixtures as byte ranges into `raw_content`, in original file order.
    pub sections: Vec<SourceSectionRange>,

    /// Byte offset in `raw_content` where the program begins; zero without a prefix or header.
    pub body_byte_offset: u32,

    /// Sorted body-relative byte starts, including zero and a final empty line after `\n`.
    line_starts: Vec<u32>,
}

impl SourceFile {
    /// Build a source file labelled with a filesystem path from already supplied raw contents.
    /// The path need not exist; this constructor never opens it.
    ///
    /// The display name is derived from the final path component so diagnostics
    /// stay readable even when callers pass absolute paths.
    ///
    /// # Errors
    ///
    /// Returns `SourceLoadError` for invalid frontmatter/TOML or a body-start/recorded line
    /// offset exceeding `u32::MAX`. Final-line length alone is not checked.
    pub fn new(path: PathBuf, raw_content: String) -> Result<Self, SourceLoadError> {
        let name = path
            .file_name()
            .map_or_else(|| "<unknown>".to_owned(), |s| s.to_string_lossy().into_owned());

        Self::from_raw(path, name, raw_content)
    }

    /// Build an inline source file with no filesystem path.
    ///
    /// Inline inputs are used by string compilation, tests, and tool surfaces
    /// where diagnostics still need a stable source name.
    ///
    /// # Errors
    ///
    /// Returns `SourceLoadError` for invalid frontmatter/TOML or a body-start/recorded line
    /// offset exceeding `u32::MAX`. Final-line length alone is not checked.
    pub fn inline(name: impl Into<String>, raw_content: String) -> Result<Self, SourceLoadError> {
        Self::from_raw(PathBuf::new(), name.into(), raw_content)
    }

    /// Construct a source file from raw text with independently chosen origin and display name.
    ///
    /// No path/name consistency or filesystem existence is required. Copies the peeled body
    /// while retaining the raw string, then indexes body line starts once.
    ///
    /// # Errors
    ///
    /// Returns `SourceLoadError` for invalid frontmatter/TOML or a body-start/recorded line
    /// offset exceeding `u32::MAX`. Final-line length alone is not checked.
    pub fn from_raw(path: PathBuf, name: String, raw_content: String) -> Result<Self, SourceLoadError> {
        let peeled = peel_raw_source(&name, &raw_content)?;
        let body_byte_offset = peeled.body_byte_offset;
        // Own both views: diagnostics and source-preserving consumers need the raw document,
        // while lexer spans and this line index must share the unchanged peeled body.
        let sections = peeled
            .stream_sections()
            .iter()
            .map(|section| {
                let start = section.byte_offset as usize;
                SourceSectionRange {
                    format: section.format,
                    stream: section.stream,
                    start,
                    end: start + section.content.len(),
                }
            })
            .collect();
        let frontmatter = peeled.frontmatter;
        let content = peeled.body.to_owned();
        let line_starts = compute_line_starts(&content)
            .ok_or_else(|| SourceLoadError::TooLarge(format!("{name}: source exceeds the 4 GB size limit")))?;

        Ok(Self { path, name, content, raw_content, frontmatter, sections, body_byte_offset, line_starts })
    }

    /// Convert a body-relative byte offset to one-based line and column numbers.
    ///
    /// Offsets past EOF are not rejected or clamped: they extend the last recorded line's
    /// column. Offsets inside a UTF-8 sequence are also accepted because columns count bytes.
    /// Empty input maps offset zero to `(1, 1)`. A newline byte belongs to the preceding
    /// line; the byte immediately after it begins the next line at column one.
    ///
    /// # Panics
    ///
    /// Panics if the line index cannot fit `u32`. One-based line/column arithmetic can also
    /// overflow with overflow checks enabled, notably column `u32::MAX + 1` for a far-out offset.
    #[must_use]
    pub fn offset_to_line_col(&self, offset: u32) -> (u32, u32) {
        // Equality belongs to the new line, including the empty line after a trailing newline.
        // The index always contains zero, so saturating subtraction also covers empty input.
        let line = self
            .line_starts
            .partition_point(|&start| start <= offset)
            .saturating_sub(1);

        let line_start = self.line_starts.get(line).copied().unwrap_or(0);
        let column = offset - line_start;

        (
            u32::try_from(line).expect("line index fits u32 (4 GB source limit)") + 1,
            column + 1,
        )
    }

    /// Return one display line by one-based line number from the peeled body.
    ///
    /// The returned slice trims the trailing line feed so diagnostic renderers
    /// can place carets without carrying source line endings into output. A carriage return
    /// in CRLF input remains. Zero and out-of-range line numbers return `None`; an empty
    /// body still has line one, and a trailing newline creates a final empty line.
    ///
    /// # Panics
    ///
    /// Panics if stored line-start offsets no longer delimit valid UTF-8 slices of `content`,
    /// including offsets beyond its length. Constructors establish this invariant, but direct
    /// mutation of the public body string can invalidate it without updating the index.
    #[must_use]
    pub fn line_content(&self, line: u32) -> Option<&str> {
        let line_idx = line.checked_sub(1)? as usize;
        let start = *self.line_starts.get(line_idx)? as usize;
        let end = self
            .line_starts
            .get(line_idx + 1)
            .map_or(self.content.len(), |&e| e as usize);

        Some(self.content[start..end].trim_end_matches('\n'))
    }
}

/// Compute byte offsets of each line start for binary-search lookup.
///
/// CRLF input records the byte after `\n`; any preceding `\r` remains
/// part of the line slice because display trimming only removes the line feed.
///
/// Returns `None` when a recorded line start exceeds `u32::MAX`. The scan does not check
/// `content.len()`, so a final overlong line without a following newline is not refused.
fn compute_line_starts(content: &str) -> Option<Vec<u32>> {
    let mut starts = vec![0];

    for (i, c) in content.char_indices() {
        if c == '\n' {
            starts.push(u32::try_from(i + 1).ok()?);
        }
    }

    Some(starts)
}

#[cfg(test)]
#[path = "source_test.rs"]
mod tests;
