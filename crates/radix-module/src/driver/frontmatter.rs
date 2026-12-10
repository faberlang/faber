//! Splitting and validation of source-file sections before lexing.
//!
//! A `.fab` file may label parts of itself with whole-line markers `+++ <format> [<name>] [hash]`:
//! an optional `+++ toml` header (line 1 only), an optional `+++ latex explain` documentation
//! section, the `+++ faber` program, the `+++ faber test` tests, IR sections
//! `+++ sexp <hir|mir|kir> [sha256:<hex>]`, Lean verification sections
//! `+++ lean model [sha256:<hex>]` and `+++ lean proof`, and stream sections
//! `+++ <text|json|jsonl|base64> <stdin|stdout|stderr>`. A `base64`
//! section carries its decoded bytes' digest as a third word, `sha256:<hex>`, checked here. Every
//! marker opens a section that runs to the next marker or the end of the file; the one empty line
//! immediately before a marker is a separator and is not part of the section, while any earlier
//! empty lines remain in the section. Each section, and each stream, appears at most once, in any order. The legacy bare `+++` pair on line 1 reads
//! exactly as `+++ toml` … `+++ faber`; it is still accepted while files migrate, and
//! `faber format` rewrites it to the labelled form.
//!
//! Where the program is: without markers the whole file is the program; code before the first
//! marker is the program; once a marker has appeared, the program needs its own `+++ faber`.
//! `test` is reserved on `faber` sections beside the stream names: a file may hold one
//! `+++ faber test` section alongside its program, in any order, and a file whose only section
//! is `+++ faber test` (its first line) is a test-only file. Markers require at least one Faber
//! section, program or test, unless they include an IR section.
//!
//! All returned slices borrow the original UTF-8 source and no bytes are rewritten, so offsets stay
//! valid for diagnostic translation. The program has both a start (`body_byte_offset`) and an end
//! (`body_byte_offset + body.len()`); it is no longer always the file's tail.
//!
//! WHY: marker recognition is physical-line based and has no Faber or TOML lexical context. A
//! marker-shaped line inside a multi-line string still splits the file and fails loudly; the help
//! text says to build such a line with a template hole. This module performs no I/O, does not parse
//! TOML, and emits no diagnostics: `source::source_load_diagnostic` turns errors into `PARSE052`.

/// Exact bare delimiter of the legacy header pair; surrounding spaces are not accepted.
const DELIMITER: &str = "+++";
/// Rejected at byte zero so a hidden prefix cannot change marker recognition.
const BOM: char = '\u{FEFF}';
/// Help appended to marker-spelling errors, since a multi-line string is the usual accident.
const STRING_HINT: &str =
    "a line inside a multi-line string can't start with +++; build it with a template hole or a helper";

/// Decoded bytes above which a `base64` section draws a warning. Embedded payloads are for test
/// cases, not an embedded file system; a larger one is the author's call.
pub const BASE64_SECTION_CAP: usize = 64 * 1024;

/// Borrowed stream-section payload and its byte offset in the original source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamSection<'a> {
    /// How the payload is written and compared.
    pub format: SectionFormat,
    /// Which stream the section describes.
    pub stream: SectionStream,
    /// Exact bytes after its marker line, excluding the one empty-line separator before the next
    /// marker; original line endings and any further trailing empty lines are kept.
    pub content: &'a str,
    /// Byte offset at which `content` begins in the original file.
    pub byte_offset: u32,
}

/// Borrowed `+++ latex explain` payload and its position in the original source.
///
/// Holds verbatim LaTeX documentation for `faber explain` (both built-in reference exempla and
/// `faber explain --path`). Compilation, testing, and runtime execution ignore this section,
/// while formatting and conversion preserve it verbatim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExplainSection<'a> {
    /// Exact LaTeX payload after the marker line, excluding the one empty-line separator before
    /// the next marker; further trailing empty lines remain content.
    pub content: &'a str,
    /// Byte offset at which `content` begins in the original file.
    pub byte_offset: u32,
    /// One-based physical line of the `+++ latex explain` marker.
    pub line: usize,
}

/// Borrowed `+++ faber test` payload and its position in the original source.
///
/// The test section is source text, not a compared fixture: `faber test` parses and runs it
/// against the file's program section, while `faber build`, `faber run` and importers of the
/// file never compile it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TestSection<'a> {
    /// Exact Faber test source after the marker line, excluding the one empty-line separator before
    /// the next marker; further trailing empty lines remain content.
    pub content: &'a str,
    /// Byte offset at which `content` begins in the original file.
    pub byte_offset: u32,
    /// One-based physical line of the `+++ faber test` marker.
    pub line: usize,
}

impl StreamSection<'_> {
    /// The payload's bytes: decoded for `base64` (already validated by the splitter), the raw
    /// text otherwise.
    #[must_use]
    pub fn bytes(&self) -> Vec<u8> {
        match self.format {
            SectionFormat::Base64 => handroll::base64::decode(self.content).unwrap_or_default(),
            SectionFormat::Text | SectionFormat::Json | SectionFormat::Jsonl => self.content.as_bytes().to_vec(),
        }
    }
}

/// The compiler tier carried by an S-expression IR section.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SexpIrKind {
    /// High-level IR.
    Hir,
    /// Mid-level IR.
    Mir,
    /// Kernel IR.
    Kir,
}

impl SexpIrKind {
    /// Marker spelling of this tier.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Hir => "hir",
            Self::Mir => "mir",
            Self::Kir => "kir",
        }
    }

    /// Parse a complete marker line (without its line ending), returning its optional digest hex.
    #[must_use]
    pub fn parse_marker(text: &str) -> Option<(Self, Option<&str>)> {
        parse_sexp_marker(text, 0).ok()
    }
}

/// Classify an IR marker.
fn parse_sexp_marker(text: &str, line: usize) -> Result<(SexpIrKind, Option<&str>), FrontmatterError> {
    let malformed = || FrontmatterError::MalformedMarker { line, marker: text.to_owned() };
    let rest = text.strip_prefix("+++ sexp ").ok_or_else(malformed)?;
    let mut words = rest.split(' ');
    let name = words.next().unwrap_or("");
    if name.is_empty() || name.contains('\t') {
        return Err(malformed());
    }
    let kind = match name {
        "hir" => SexpIrKind::Hir,
        "mir" => SexpIrKind::Mir,
        "kir" => SexpIrKind::Kir,
        _ => return Err(FrontmatterError::UnknownName { line, format: "sexp".to_owned(), name: name.to_owned() }),
    };
    let digest = match words.next() {
        Some(word) => Some(sha256_digest(word).ok_or_else(malformed)?),
        None => None,
    };
    if words.next().is_some() {
        return Err(malformed());
    }
    Ok((kind, digest))
}

/// The role carried by a Lean 4 verification section.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LeanSectionKind {
    /// Machine-emitted Lean 4 model (`+++ lean model [sha256:<hex>]`).
    Model,
    /// Authored Lean 4 proof (`+++ lean proof`).
    Proof,
}

impl LeanSectionKind {
    /// Marker spelling of this Lean section role.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Proof => "proof",
        }
    }

    /// Parse a complete marker line (without its line ending), returning its optional digest hex.
    #[must_use]
    pub fn parse_marker(text: &str) -> Option<(Self, Option<&str>)> {
        parse_lean_marker(text, 0).ok()
    }
}

/// Classify a Lean marker (`+++ lean model [sha256:<hex>]` or `+++ lean proof`).
fn parse_lean_marker(text: &str, line: usize) -> Result<(LeanSectionKind, Option<&str>), FrontmatterError> {
    let malformed = || FrontmatterError::MalformedMarker { line, marker: text.to_owned() };
    let rest = text.strip_prefix("+++ ").ok_or_else(malformed)?;
    if rest == "lean" {
        return Err(FrontmatterError::UnknownName { line, format: "lean".to_owned(), name: String::new() });
    }
    let after = rest.strip_prefix("lean ").ok_or_else(malformed)?;
    let words: Vec<&str> = after.split(' ').collect();
    if words
        .iter()
        .any(|word| word.is_empty() || word.contains('\t'))
    {
        return Err(malformed());
    }
    match words.as_slice() {
        ["model"] => Ok((LeanSectionKind::Model, None)),
        ["model", word] => Ok((LeanSectionKind::Model, Some(sha256_digest(word).ok_or_else(malformed)?))),
        ["model", _, _, ..] => Err(malformed()),
        ["proof"] => Ok((LeanSectionKind::Proof, None)),
        ["proof", _, ..] => Err(malformed()),
        [name, ..] => Err(FrontmatterError::UnknownName { line, format: "lean".to_owned(), name: (*name).to_owned() }),
        [] => Err(malformed()),
    }
}

/// How a stream section's payload is written, and so how it is fed or compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SectionFormat {
    /// Text under the section whitespace rule ([`normalize_section_text`]).
    Text,
    /// One JSON document, compared by value.
    Json,
    /// One JSON document per non-blank line, compared line by line by value.
    Jsonl,
    /// Exact bytes, written as MIME-wrapped Base64 with a `sha256:` digest on the marker.
    Base64,
}

impl SectionFormat {
    /// The marker spelling of the format.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Json => "json",
            Self::Jsonl => "jsonl",
            Self::Base64 => "base64",
        }
    }
}

/// The reserved stream names a stream section can describe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SectionStream {
    /// Input fed to the program's standard input.
    Stdin,
    /// Expected standard output.
    Stdout,
    /// Expected standard error.
    Stderr,
}

impl SectionStream {
    /// The marker spelling of the stream.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Stdin => "stdin",
            Self::Stdout => "stdout",
            Self::Stderr => "stderr",
        }
    }
}

/// Non-fatal findings about a file's sections; reported as `PARSE052` warnings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SectionWarning {
    /// A `base64` section decodes to more than [`BASE64_SECTION_CAP`] bytes.
    Base64OverCap { line: usize, bytes: usize },
    /// A `base64` payload line is wider than the MIME width of 76 characters.
    Base64LineTooLong { line: usize },
}

impl SectionWarning {
    /// Stable `PARSE052` issue name.
    #[must_use]
    pub const fn issue(&self) -> &'static str {
        match self {
            Self::Base64OverCap { .. } => "base64_section_over_cap",
            Self::Base64LineTooLong { .. } => "base64_line_too_long",
        }
    }

    /// One-based source line the warning points at.
    #[must_use]
    pub const fn line(&self) -> usize {
        match self {
            Self::Base64OverCap { line, .. } | Self::Base64LineTooLong { line } => *line,
        }
    }

    /// English help text.
    #[must_use]
    pub fn help(&self) -> String {
        match self {
            Self::Base64OverCap { .. } => format!(
                "embedded payloads are for test cases; keep a base64 section under {} KiB",
                BASE64_SECTION_CAP / 1024
            ),
            Self::Base64LineTooLong { .. } => format!(
                "wrap base64 at {} characters per line, as in email",
                handroll::base64::MIME_LINE_WIDTH
            ),
        }
    }
}

impl std::fmt::Display for SectionWarning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Base64OverCap { line, bytes } => {
                write!(f, "line {line}: the base64 section decodes to {bytes} bytes")
            }
            Self::Base64LineTooLong { line } => write!(f, "line {line}: base64 line is wider than 76 characters"),
        }
    }
}

/// Borrowed S-expression IR payload and its original position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IrSection<'a> {
    /// Compiler tier.
    pub kind: SexpIrKind,
    /// Optional digest hex, without the prefix.
    pub digest: Option<&'a str>,
    /// Exact payload, excluding the separator before the next marker.
    pub content: &'a str,
    /// Byte offset of the payload.
    pub byte_offset: u32,
    /// One-based marker line.
    pub line: usize,
}

/// Borrowed `+++ lean <model|proof>` payload and its position in the original source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeanSection<'a> {
    /// Lean section role (`model` or `proof`).
    pub kind: LeanSectionKind,
    /// Optional freshness digest hex, without the `sha256:` prefix (`model` only).
    pub digest: Option<&'a str>,
    /// Exact Lean payload after the marker line, excluding the one empty-line separator before
    /// the next marker; original line endings and any further trailing empty lines are kept.
    pub content: &'a str,
    /// Byte offset of the payload.
    pub byte_offset: u32,
    /// One-based marker line.
    pub line: usize,
}

/// Borrowed slices and original-text offsets from [`split_frontmatter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitFrontmatter<'a> {
    /// Optional Unix `#!...` shebang on physical line 1, including its line ending when present.
    /// Peeled before section recognition so `+++ toml` may open on line 2 and diagnostic offsets
    /// stay exact.
    pub shebang: Option<&'a str>,
    /// Unparsed TOML from the legacy pair or the `+++ toml` section, excluding the one separator
    /// line before the next marker; `None` means no header and `Some("")` is explicitly empty.
    pub frontmatter_text: Option<&'a str>,
    /// Program-only slice. Sections may follow it, so it is not necessarily the source suffix.
    /// Empty for a test-only or IR-only file, or an empty marker-free program.
    pub body: &'a str,
    /// Whether a program is structurally present, including an empty marker-free program.
    pub has_program: bool,
    /// Byte offset at which `body` begins in the original source; zero for a code-first file.
    /// For a test-only or IR-only file this points at the first relevant section's content.
    pub body_byte_offset: u32,
    /// The file's `+++ latex explain` documentation section, when it has one.
    pub explain: Option<ExplainSection<'a>>,
    /// The file's `+++ faber test` section, when it has one.
    pub test: Option<TestSection<'a>>,
    /// IR sections in file order.
    pub ir: Vec<IrSection<'a>>,
    /// Lean verification sections (`model` and `proof`) in file order.
    pub lean: Vec<LeanSection<'a>>,
    /// Validated stream sections in file order.
    pub sections: Vec<StreamSection<'a>>,
    /// Non-fatal findings, in file order.
    pub warnings: Vec<SectionWarning>,
}

impl SplitFrontmatter<'_> {
    /// Whether this file has IR but no source program or test.
    #[must_use]
    pub fn is_ir_only(&self) -> bool {
        self.body.trim().is_empty() && self.test.is_none() && !self.ir.is_empty()
    }

    /// The HIR section, if present.
    #[must_use]
    pub fn hir_section(&self) -> Option<&IrSection<'_>> {
        self.ir.iter().find(|s| s.kind == SexpIrKind::Hir)
    }
    /// The MIR section, if present.
    #[must_use]
    pub fn mir_section(&self) -> Option<&IrSection<'_>> {
        self.ir.iter().find(|s| s.kind == SexpIrKind::Mir)
    }
    /// The KIR section, if present.
    #[must_use]
    pub fn kir_section(&self) -> Option<&IrSection<'_>> {
        self.ir.iter().find(|s| s.kind == SexpIrKind::Kir)
    }
    /// The `+++ lean model` section, if present.
    #[must_use]
    pub fn lean_model_section(&self) -> Option<&LeanSection<'_>> {
        self.lean.iter().find(|s| s.kind == LeanSectionKind::Model)
    }
    /// The `+++ lean proof` section, if present.
    #[must_use]
    pub fn lean_proof_section(&self) -> Option<&LeanSection<'_>> {
        self.lean.iter().find(|s| s.kind == LeanSectionKind::Proof)
    }

    /// Whether the file is test-only: it has a test section and no program. Such a file must
    /// start with the `+++ faber test` marker (the first line declares what the file is);
    /// nothing imports it and `faber run` refuses it.
    #[must_use]
    pub fn is_test_only(&self) -> bool {
        self.test.is_some() && self.body.trim().is_empty()
    }
}

/// Structural source-file failures, before TOML or Faber parsing.
///
/// Each variant is a named `PARSE052` issue ([`FrontmatterError::issue`]). Lines are one-based
/// physical lines of the original file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrontmatterError {
    /// The source starts with a UTF-8 byte order mark.
    ByteOrderMark,
    /// A bare `+++` on line 1 opens the legacy header but no second bare `+++` closes it.
    UnterminatedLegacyHeader,
    /// A recorded offset does not fit in `u32`.
    SourceTooLarge,
    /// A line starts with `+++` but is not spelled `+++ <format> [<name>]` with single spaces.
    MalformedMarker { line: usize, marker: String },
    /// The marker names a format other than `toml`, `faber` or `text`.
    UnknownFormat { line: usize, format: String },
    /// The marker's name is missing, unexpected, or not reserved for its format.
    UnknownName { line: usize, format: String, name: String },
    /// A section appears a second time.
    DuplicateSection { line: usize, section: String },
    /// `+++ toml` appears below line 1.
    TomlNotFirstLine { line: usize },
    /// A bare `+++` appears outside the line-1 legacy pair.
    StrayBareMarker { line: usize },
    /// A labelled marker appears inside the legacy header, before its closing bare `+++`.
    MarkerInsideLegacyHeader { line: usize },
    /// `+++ toml` is closed by a bare `+++` instead of `+++ faber`.
    TomlClosedByBareMarker { line: usize },
    /// Markers were found but no Faber section: neither code before them, a `+++ faber`
    /// section, nor a `+++ faber test` section.
    MissingProgram,
    /// The program section holds only whitespace. `line` is its marker line.
    EmptyProgram { line: usize },
    /// The `+++ faber test` section holds only whitespace. `line` is its marker line.
    EmptyTest { line: usize },
    /// An S-expression IR section holds only whitespace.
    EmptySexpIrSection { line: usize },
    /// A Lean verification section (`model` or `proof`) holds only whitespace.
    EmptyLeanSection { line: usize },
    /// A `base64` marker has no `sha256:` digest; `actual` is the payload's digest.
    Base64HashMissing { line: usize, actual: String },
    /// A `base64` marker's digest does not match the decoded payload's, `actual`.
    Base64HashMismatch { line: usize, actual: String },
    /// A `base64` payload does not decode.
    InvalidBase64 { line: usize, reason: String },
}

impl FrontmatterError {
    /// Stable `PARSE052` issue name.
    #[must_use]
    pub const fn issue(&self) -> &'static str {
        match self {
            Self::ByteOrderMark => "byte_order_mark",
            Self::UnterminatedLegacyHeader => "unterminated_legacy_header",
            Self::SourceTooLarge => "source_too_large",
            Self::MalformedMarker { .. } => "malformed_section_marker",
            Self::UnknownFormat { .. } => "unknown_section_format",
            Self::UnknownName { .. } => "unknown_section_name",
            Self::DuplicateSection { .. } => "duplicate_section",
            Self::TomlNotFirstLine { .. } => "toml_not_first_line",
            Self::StrayBareMarker { .. } => "stray_bare_marker",
            Self::MarkerInsideLegacyHeader { .. } => "marker_inside_legacy_header",
            Self::TomlClosedByBareMarker { .. } => "toml_closed_by_bare_marker",
            Self::MissingProgram => "missing_faber_section",
            Self::EmptyProgram { .. } => "empty_faber_section",
            Self::EmptyTest { .. } => "empty_faber_test_section",
            Self::EmptySexpIrSection { .. } => "empty_sexp_ir_section",
            Self::EmptyLeanSection { .. } => "empty_lean_section",
            Self::Base64HashMissing { .. } => "base64_hash_missing",
            Self::Base64HashMismatch { .. } => "base64_hash_mismatch",
            Self::InvalidBase64 { .. } => "invalid_base64",
        }
    }

    /// One-based source line the error points at, when it has one.
    #[must_use]
    pub const fn line(&self) -> Option<usize> {
        match self {
            Self::MalformedMarker { line, .. }
            | Self::UnknownFormat { line, .. }
            | Self::UnknownName { line, .. }
            | Self::DuplicateSection { line, .. }
            | Self::TomlNotFirstLine { line }
            | Self::StrayBareMarker { line }
            | Self::MarkerInsideLegacyHeader { line }
            | Self::TomlClosedByBareMarker { line }
            | Self::EmptyProgram { line }
            | Self::EmptyTest { line }
            | Self::EmptySexpIrSection { line }
            | Self::EmptyLeanSection { line }
            | Self::Base64HashMissing { line, .. }
            | Self::Base64HashMismatch { line, .. }
            | Self::InvalidBase64 { line, .. } => Some(*line),
            Self::ByteOrderMark | Self::UnterminatedLegacyHeader | Self::SourceTooLarge | Self::MissingProgram => None,
        }
    }

    /// Named facts for locale templates, in addition to `issue`.
    #[must_use]
    pub fn facts(&self) -> Vec<(&'static str, String)> {
        match self {
            Self::MalformedMarker { marker, .. } => vec![("marker", marker.clone())],
            Self::UnknownFormat { format, .. } => vec![("format", format.clone())],
            Self::UnknownName { format, name, .. } => vec![("format", format.clone()), ("name", name.clone())],
            Self::DuplicateSection { section, .. } => vec![("section", section.clone())],
            Self::Base64HashMissing { actual, .. } | Self::Base64HashMismatch { actual, .. } => {
                vec![("actual", actual.clone())]
            }
            Self::InvalidBase64 { reason, .. } => vec![("reason", reason.clone())],
            Self::ByteOrderMark
            | Self::UnterminatedLegacyHeader
            | Self::SourceTooLarge
            | Self::TomlNotFirstLine { .. }
            | Self::StrayBareMarker { .. }
            | Self::MarkerInsideLegacyHeader { .. }
            | Self::TomlClosedByBareMarker { .. }
            | Self::MissingProgram
            | Self::EmptyProgram { .. }
            | Self::EmptyTest { .. }
            | Self::EmptySexpIrSection { .. }
            | Self::EmptyLeanSection { .. } => Vec::new(),
        }
    }

    /// English help text; locale packs carry the same rows under `PARSE052.issues`.
    #[must_use]
    pub fn help(&self) -> String {
        match self {
            Self::ByteOrderMark => "save the file as UTF-8 without a byte order mark".to_owned(),
            Self::UnterminatedLegacyHeader => {
                "close the header with a second bare +++ line, or write +++ toml … +++ faber".to_owned()
            }
            Self::SourceTooLarge => "split the file; sections must start within the first 4 GiB".to_owned(),
            Self::MalformedMarker { .. } | Self::StrayBareMarker { .. } => format!(
                "write a marker as +++ toml, +++ latex explain, +++ faber, +++ lean <model|proof>, or +++ <text|json|jsonl|base64> <stdin|stdout|stderr>, with single spaces and sha256:<hex> after a base64 stream; {STRING_HINT}"
            ),
            Self::UnknownFormat { .. } => {
                format!("section formats are toml, latex, faber, lean, sexp, text, json, jsonl and base64; {STRING_HINT}")
            }
            Self::UnknownName { .. } => {
                "stream sections are named stdin, stdout or stderr; toml takes no name, latex takes only explain, faber takes only test, and lean takes model or proof"
                    .to_owned()
            }
            Self::DuplicateSection { .. } => {
                format!("each section may appear once; merge or remove the repeat; {STRING_HINT}")
            }
            Self::TomlNotFirstLine { .. } => format!("move the +++ toml header to line 1; {STRING_HINT}"),
            Self::MarkerInsideLegacyHeader { .. } => {
                "close the bare +++ header before starting another section".to_owned()
            }
            Self::TomlClosedByBareMarker { .. } => {
                "start the program with +++ faber; a bare +++ closes only a bare +++ header".to_owned()
            }
            Self::MissingProgram => {
                "once a file has section markers, introduce the program with +++ faber or the tests with +++ faber test"
                    .to_owned()
            }
            Self::EmptyProgram { .. } => "add Faber source to the program section".to_owned(),
            Self::EmptyTest { .. } => "add Faber test source to the test section".to_owned(),
            Self::EmptySexpIrSection { .. } => "add S-expression IR to the section".to_owned(),
            Self::EmptyLeanSection { .. } => "add Lean content to the section".to_owned(),
            Self::Base64HashMissing { actual, .. } | Self::Base64HashMismatch { actual, .. } => {
                format!("end the marker with the payload's digest: sha256:{actual}")
            }
            Self::InvalidBase64 { .. } => {
                "write standard Base64 with = padding, wrapped at 76 characters per line".to_owned()
            }
        }
    }
}

impl std::fmt::Display for FrontmatterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ByteOrderMark => f.write_str("a byte order mark is not allowed at the start of a source file"),
            Self::UnterminatedLegacyHeader => {
                f.write_str("unterminated frontmatter: the bare +++ header on line 1 is never closed")
            }
            Self::SourceTooLarge => f.write_str("a section offset exceeds the 4 GiB source limit"),
            Self::MalformedMarker { line, marker } => write!(f, "line {line}: malformed section marker `{marker}`"),
            Self::UnknownFormat { line, format } => write!(f, "line {line}: unknown section format `{format}`"),
            Self::UnknownName { line, format, name } => {
                write!(f, "line {line}: `{name}` is not a section name for format `{format}`")
            }
            Self::DuplicateSection { line, section } => write!(f, "line {line}: duplicate section `+++ {section}`"),
            Self::TomlNotFirstLine { line } => write!(f, "line {line}: the +++ toml header must be on line 1"),
            Self::StrayBareMarker { line } => {
                write!(f, "line {line}: a bare +++ is valid only as the line-1 header pair")
            }
            Self::MarkerInsideLegacyHeader { line } => {
                write!(f, "line {line}: section marker inside the bare +++ header")
            }
            Self::TomlClosedByBareMarker { line } => {
                write!(f, "line {line}: a bare +++ cannot close a +++ toml header")
            }
            Self::MissingProgram => {
                f.write_str("the file has section markers but no +++ faber program or test section")
            }
            Self::EmptyProgram { line } => write!(f, "line {line}: the program section is empty"),
            Self::EmptyTest { line } => write!(f, "line {line}: the test section is empty"),
            Self::EmptySexpIrSection { line } => write!(f, "line {line}: the S-expression IR section is empty"),
            Self::EmptyLeanSection { line } => write!(f, "line {line}: the lean section is empty"),
            Self::Base64HashMissing { line, .. } => write!(f, "line {line}: base64 section has no sha256 digest"),
            Self::Base64HashMismatch { line, .. } => {
                write!(f, "line {line}: base64 section digest does not match its payload")
            }
            Self::InvalidBase64 { line, reason } => write!(f, "line {line}: invalid base64: {reason}"),
        }
    }
}

impl std::error::Error for FrontmatterError {}

/// Apply the section whitespace rule used to compare `text` sections with real output.
///
/// WHY: visible whitespace counts, invisible whitespace does not. CRLF reads as LF; trailing
/// spaces and tabs on every line, blank lines at either edge, and the final newline are dropped.
/// Indentation, spacing inside a line, interior blank lines, and every other character are kept
/// exactly; there is no Unicode normalization. Apply it to both sides of a comparison.
#[must_use]
pub fn normalize_section_text(text: &str) -> String {
    let unified = text.replace("\r\n", "\n");
    let lines: Vec<&str> = unified
        .split('\n')
        .map(|line| line.trim_end_matches([' ', '\t']))
        .collect();
    let start = lines
        .iter()
        .position(|line| !line.is_empty())
        .unwrap_or(lines.len());
    let end = lines
        .iter()
        .rposition(|line| !line.is_empty())
        .map_or(start, |index| index + 1);
    lines[start..end].join("\n")
}

/// The payload of `source`'s `stream` section as the text a program prints or reads, for tests
/// and tools that compare a run with the expectation a file carries.
///
/// A `text`, `json` or `jsonl` section is normalized with [`normalize_section_text`] and ended by
/// one newline (nothing for a blank section); a `base64` section is its decoded bytes read as
/// text. `None` when the source does not split or has no such section.
#[must_use]
pub fn stream_section_text(source: &str, stream: SectionStream) -> Option<String> {
    let split = split_frontmatter(source).ok()?;
    let section = split
        .sections
        .iter()
        .find(|section| section.stream == stream)?;
    if section.format == SectionFormat::Base64 {
        return Some(String::from_utf8_lossy(&section.bytes()).into_owned());
    }
    let mut text = normalize_section_text(section.content);
    if !text.is_empty() {
        text.push('\n');
    }
    Some(text)
}

/// What one marker line opens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MarkerKind<'a> {
    Bare,
    Toml,
    LatexExplain,
    Faber,
    FaberTest,
    SexpIr {
        kind: SexpIrKind,
        digest: Option<&'a str>,
    },
    Lean {
        kind: LeanSectionKind,
        digest: Option<&'a str>,
    },
    /// A stream section; `digest` is the hex after `sha256:`, present only on `base64`.
    Stream {
        format: SectionFormat,
        stream: SectionStream,
        digest: Option<&'a str>,
    },
}

impl MarkerKind<'_> {
    /// Spelling after `+++ ` used in duplicate-section errors.
    fn section(self) -> String {
        match self {
            Self::Bare => String::new(),
            Self::Toml => "toml".to_owned(),
            Self::LatexExplain => "latex explain".to_owned(),
            Self::Faber => "faber".to_owned(),
            Self::FaberTest => "faber test".to_owned(),
            Self::SexpIr { kind, .. } => format!("sexp {}", kind.name()),
            Self::Lean { kind, .. } => format!("lean {}", kind.name()),
            Self::Stream { format, stream, .. } => format!("{} {}", format.name(), stream.name()),
        }
    }
}

/// One recognized marker line.
#[derive(Debug, Clone, Copy)]
struct Marker<'a> {
    kind: MarkerKind<'a>,
    /// Byte offset of the marker line's first byte.
    start: usize,
    /// Byte offset just past the marker line and its line ending.
    after_line: usize,
    /// One-based physical line.
    line: usize,
}

/// Peel an optional `#!...` shebang on physical line 1, returning the borrowed line (including its
/// line ending when present), the byte offset immediately after it, and the physical line on which
/// a `+++ toml` or legacy `+++` header may open.
fn shebang_prefix(source: &str) -> (Option<&str>, usize, usize) {
    if !source.starts_with("#!") {
        return (None, 0, 1);
    }
    let end = source.find('\n').map_or(source.len(), |index| index + 1);
    (Some(&source[..end]), end, 2)
}

/// Split a source file into optional TOML metadata, one program slice, and stream sections.
///
/// GRAMMAR: `fab_file` in `grammar/sources/source.fg`. Marker-free input is returned unchanged as
/// the program. An optional `#!...` shebang on physical line 1 is peeled into
/// [`SplitFrontmatter::shebang`] so `+++ toml` may open on line 2 while diagnostic offsets stay
/// exact. Markers are recognized on physical lines with LF or CRLF endings; payloads are never
/// normalized or copied.
///
/// # Errors
///
/// Returns a named [`FrontmatterError`] for a leading BOM, malformed, unknown, misplaced or
/// duplicate markers, a missing or empty program, a `base64` payload that does not decode or match
/// its digest, or an unrepresentable offset.
pub fn split_frontmatter(source: &str) -> Result<SplitFrontmatter<'_>, FrontmatterError> {
    if source.starts_with(BOM) {
        return Err(FrontmatterError::ByteOrderMark);
    }
    let (shebang, content_start, first_header_line) = shebang_prefix(source);
    let markers = scan_markers(source)?;
    let Some(first) = markers.first().copied() else {
        let body_byte_offset = u32::try_from(content_start).map_err(|_| FrontmatterError::SourceTooLarge)?;
        return Ok(SplitFrontmatter {
            shebang,
            frontmatter_text: None,
            body: &source[content_start..],
            has_program: true,
            body_byte_offset,
            explain: None,
            test: None,
            ir: Vec::new(),
            lean: Vec::new(),
            sections: Vec::new(),
            warnings: Vec::new(),
        });
    };

    let mut split = SectionCollector::new(source, shebang, first_header_line);
    let rest = if first.kind == MarkerKind::Bare && first.line == first_header_line {
        split.legacy_header(&markers)?
    } else {
        if !source[content_start..first.start].trim().is_empty() {
            // EDGE: code before the first marker is the program; a later `+++ faber` duplicates it.
            split.program = Some((content_start, content_end(source, content_start, first.start)));
        }
        &markers[..]
    };
    for (index, marker) in rest.iter().copied().enumerate() {
        let end = rest
            .get(index + 1)
            .map_or(source.len(), |next| content_end(source, marker.after_line, next.start));
        split.section(marker, end, first.kind == MarkerKind::Toml)?;
    }
    split.finish()
}

/// Accumulates sections while enforcing the at-most-once and placement rules.
struct SectionCollector<'a> {
    source: &'a str,
    shebang: Option<&'a str>,
    first_header_line: usize,
    frontmatter_text: Option<&'a str>,
    /// Program start and end; the program may precede other sections.
    program: Option<(usize, usize)>,
    explain: Option<ExplainSection<'a>>,
    test: Option<TestSection<'a>>,
    ir: Vec<IrSection<'a>>,
    lean: Vec<LeanSection<'a>>,
    sections: Vec<StreamSection<'a>>,
    warnings: Vec<SectionWarning>,
}

impl<'a> SectionCollector<'a> {
    const fn new(source: &'a str, shebang: Option<&'a str>, first_header_line: usize) -> Self {
        Self {
            source,
            shebang,
            first_header_line,
            frontmatter_text: None,
            program: None,
            explain: None,
            test: None,
            ir: Vec::new(),
            lean: Vec::new(),
            sections: Vec::new(),
            warnings: Vec::new(),
        }
    }

    /// Consume the line-1 bare pair, record its header and program, and return the markers after it.
    fn legacy_header<'m>(&mut self, markers: &'m [Marker<'a>]) -> Result<&'m [Marker<'a>], FrontmatterError> {
        let (opener, rest) = markers
            .split_first()
            .ok_or(FrontmatterError::UnterminatedLegacyHeader)?;
        let (close, after) = rest
            .split_first()
            .ok_or(FrontmatterError::UnterminatedLegacyHeader)?;
        if close.kind != MarkerKind::Bare {
            return Err(FrontmatterError::MarkerInsideLegacyHeader { line: close.line });
        }
        let header_end = content_end(self.source, opener.after_line, close.start);
        self.frontmatter_text = Some(&self.source[opener.after_line..header_end]);
        let end = after
            .first()
            .map_or(self.source.len(), |next| content_end(self.source, close.after_line, next.start));
        self.set_program(*close, end)?;
        Ok(after)
    }

    /// Record one labelled section running from `marker` to `end`, where `end` already excludes
    /// a preceding separator line when one was present.
    fn section(&mut self, marker: Marker<'a>, end: usize, opened_with_toml: bool) -> Result<(), FrontmatterError> {
        match marker.kind {
            MarkerKind::Bare if opened_with_toml && self.program.is_none() => {
                Err(FrontmatterError::TomlClosedByBareMarker { line: marker.line })
            }
            MarkerKind::Bare => Err(FrontmatterError::StrayBareMarker { line: marker.line }),
            MarkerKind::Toml if marker.line != self.first_header_line => {
                Err(FrontmatterError::TomlNotFirstLine { line: marker.line })
            }
            MarkerKind::Toml => {
                self.frontmatter_text = Some(&self.source[marker.after_line..end]);
                Ok(())
            }
            MarkerKind::LatexExplain if self.explain.is_some() => Err(duplicate(marker)),
            MarkerKind::LatexExplain => self.set_explain(marker, end),
            MarkerKind::Faber if self.program.is_some() => Err(duplicate(marker)),
            MarkerKind::Faber => self.set_program(marker, end),
            MarkerKind::FaberTest if self.test.is_some() => Err(duplicate(marker)),
            MarkerKind::FaberTest => self.set_test(marker, end),
            MarkerKind::SexpIr { kind, digest } => self.ir_section(marker, kind, digest, end),
            MarkerKind::Lean { kind, digest } => self.lean_section(marker, kind, digest, end),
            MarkerKind::Stream { format, stream, digest } => self.stream(marker, (format, stream, digest), end),
        }
    }

    fn set_program(&mut self, marker: Marker<'a>, end: usize) -> Result<(), FrontmatterError> {
        if self.source[marker.after_line..end].trim().is_empty() {
            return Err(FrontmatterError::EmptyProgram { line: marker.line });
        }
        self.program = Some((marker.after_line, end));
        Ok(())
    }

    /// Record the `+++ latex explain` documentation section running from `marker` to `end`.
    fn set_explain(&mut self, marker: Marker<'a>, end: usize) -> Result<(), FrontmatterError> {
        let byte_offset = u32::try_from(marker.after_line).map_err(|_| FrontmatterError::SourceTooLarge)?;
        self.explain =
            Some(ExplainSection { content: &self.source[marker.after_line..end], byte_offset, line: marker.line });
        Ok(())
    }

    /// Record the `+++ faber test` section running from `marker` to `end`.
    fn set_test(&mut self, marker: Marker<'a>, end: usize) -> Result<(), FrontmatterError> {
        if self.source[marker.after_line..end].trim().is_empty() {
            return Err(FrontmatterError::EmptyTest { line: marker.line });
        }
        let byte_offset = u32::try_from(marker.after_line).map_err(|_| FrontmatterError::SourceTooLarge)?;
        self.test = Some(TestSection { content: &self.source[marker.after_line..end], byte_offset, line: marker.line });
        Ok(())
    }

    fn ir_section(
        &mut self,
        marker: Marker<'a>,
        kind: SexpIrKind,
        digest: Option<&'a str>,
        end: usize,
    ) -> Result<(), FrontmatterError> {
        if self.ir.iter().any(|section| section.kind == kind) {
            return Err(duplicate(marker));
        }
        let content = &self.source[marker.after_line..end];
        if content.trim().is_empty() {
            return Err(FrontmatterError::EmptySexpIrSection { line: marker.line });
        }
        let byte_offset = u32::try_from(marker.after_line).map_err(|_| FrontmatterError::SourceTooLarge)?;
        self.ir
            .push(IrSection { kind, digest, content, byte_offset, line: marker.line });
        Ok(())
    }

    fn lean_section(
        &mut self,
        marker: Marker<'a>,
        kind: LeanSectionKind,
        digest: Option<&'a str>,
        end: usize,
    ) -> Result<(), FrontmatterError> {
        if self.lean.iter().any(|section| section.kind == kind) {
            return Err(duplicate(marker));
        }
        let content = &self.source[marker.after_line..end];
        if content.trim().is_empty() {
            return Err(FrontmatterError::EmptyLeanSection { line: marker.line });
        }
        let byte_offset = u32::try_from(marker.after_line).map_err(|_| FrontmatterError::SourceTooLarge)?;
        self.lean
            .push(LeanSection { kind, digest, content, byte_offset, line: marker.line });
        Ok(())
    }

    fn stream(
        &mut self,
        marker: Marker<'a>,
        (format, stream, digest): (SectionFormat, SectionStream, Option<&str>),
        end: usize,
    ) -> Result<(), FrontmatterError> {
        if self.sections.iter().any(|section| section.stream == stream) {
            return Err(duplicate(marker));
        }
        let content = &self.source[marker.after_line..end];
        if format == SectionFormat::Base64 {
            self.check_base64(marker.line, content, digest)?;
        }
        let byte_offset = u32::try_from(marker.after_line).map_err(|_| FrontmatterError::SourceTooLarge)?;
        self.sections
            .push(StreamSection { format, stream, content, byte_offset });
        Ok(())
    }

    /// Decode a `base64` payload, check its digest, and note cap and wrap-width warnings.
    fn check_base64(&mut self, line: usize, content: &str, digest: Option<&str>) -> Result<(), FrontmatterError> {
        let bytes = handroll::base64::decode(content)
            .map_err(|error| FrontmatterError::InvalidBase64 { line, reason: error.to_string() })?;
        let actual = handroll::sha256_hex(&bytes);
        match digest {
            None => return Err(FrontmatterError::Base64HashMissing { line, actual }),
            Some(digest) if digest != actual => return Err(FrontmatterError::Base64HashMismatch { line, actual }),
            Some(_) => {}
        }
        if bytes.len() > BASE64_SECTION_CAP {
            self.warnings
                .push(SectionWarning::Base64OverCap { line, bytes: bytes.len() });
        }
        if content
            .lines()
            .any(|text| text.trim_end().len() > handroll::base64::MIME_LINE_WIDTH)
        {
            self.warnings
                .push(SectionWarning::Base64LineTooLong { line });
        }
        Ok(())
    }

    fn finish(self) -> Result<SplitFrontmatter<'a>, FrontmatterError> {
        // Files without a program may carry a test section or IR sections instead.
        let (body, body_byte_offset) = match self.program {
            Some((start, end)) => {
                let offset = u32::try_from(start).map_err(|_| FrontmatterError::SourceTooLarge)?;
                (&self.source[start..end], offset)
            }
            None => match self.test {
                Some(test) => ("", test.byte_offset),
                None => match self.ir.first() {
                    Some(ir) => ("", ir.byte_offset),
                    None => return Err(FrontmatterError::MissingProgram),
                },
            },
        };
        Ok(SplitFrontmatter {
            shebang: self.shebang,
            frontmatter_text: self.frontmatter_text,
            body,
            has_program: self.program.is_some(),
            body_byte_offset,
            explain: self.explain,
            test: self.test,
            ir: self.ir,
            lean: self.lean,
            sections: self.sections,
            warnings: self.warnings,
        })
    }
}

fn content_end(source: &str, start: usize, end: usize) -> usize {
    let ending_len = if source[start..end].ends_with("\r\n") {
        2
    } else if source[start..end].ends_with('\n') {
        1
    } else {
        return end;
    };
    let ending_start = end - ending_len;
    let line_start = source[start..ending_start]
        .rfind('\n')
        .map_or(start, |offset| start + offset + 1);
    let line = source[line_start..ending_start]
        .strip_suffix('\r')
        .unwrap_or(&source[line_start..ending_start]);
    if line.is_empty() { ending_start } else { end }
}

fn duplicate(marker: Marker<'_>) -> FrontmatterError {
    FrontmatterError::DuplicateSection { line: marker.line, section: marker.kind.section() }
}

/// Find every line that starts with `+++` and classify it; any such line is a marker or an error.
fn scan_markers(source: &str) -> Result<Vec<Marker<'_>>, FrontmatterError> {
    let mut markers = Vec::new();
    let mut start = 0;
    for (index, line) in source.split_inclusive('\n').enumerate() {
        let after_line = start + line.len();
        let text = line.strip_suffix('\n').unwrap_or(line);
        let text = text.strip_suffix('\r').unwrap_or(text);
        if text.starts_with(DELIMITER) {
            let kind = parse_marker(text, index + 1)?;
            markers.push(Marker { kind, start, after_line, line: index + 1 });
        }
        start = after_line;
    }
    Ok(markers)
}

/// Classify one `+++`-prefixed line as `+++ <format> [<name>] [hash]` with single spaces.
fn parse_marker(text: &str, line: usize) -> Result<MarkerKind<'_>, FrontmatterError> {
    if text == DELIMITER {
        return Ok(MarkerKind::Bare);
    }
    let malformed = || FrontmatterError::MalformedMarker { line, marker: text.to_owned() };
    let rest = text.strip_prefix("+++ ").ok_or_else(malformed)?;
    if rest == "sexp" || rest.starts_with("sexp ") {
        let (kind, digest) = parse_sexp_marker(text, line)?;
        return Ok(MarkerKind::SexpIr { kind, digest });
    }
    if rest == "lean" || rest.starts_with("lean ") {
        let (kind, digest) = parse_lean_marker(text, line)?;
        return Ok(MarkerKind::Lean { kind, digest });
    }
    let words: Vec<&str> = rest.split(' ').collect();
    if words
        .iter()
        .any(|word| word.is_empty() || word.contains('\t'))
    {
        return Err(malformed());
    }
    let unknown_name = |format: &str, name: &str| FrontmatterError::UnknownName {
        line,
        format: format.to_owned(),
        name: name.to_owned(),
    };
    match words.as_slice() {
        ["toml"] => Ok(MarkerKind::Toml),
        ["latex", "explain"] => Ok(MarkerKind::LatexExplain),
        ["latex"] => Err(unknown_name("latex", "")),
        ["latex", name, ..] => Err(unknown_name("latex", name)),
        ["faber"] => Ok(MarkerKind::Faber),
        ["faber", "test"] => Ok(MarkerKind::FaberTest),
        [format @ ("toml" | "faber"), name, ..] => Err(unknown_name(format, name)),
        [format, rest @ ..] => {
            let format = stream_format(format)
                .ok_or_else(|| FrontmatterError::UnknownFormat { line, format: (*format).to_owned() })?;
            let (name, digest) = match (format, rest) {
                (_, []) => return Err(unknown_name(format.name(), "")),
                (SectionFormat::Base64, [name, hash]) => (*name, Some(sha256_digest(hash).ok_or_else(malformed)?)),
                (_, [name]) => (*name, None),
                _ => return Err(malformed()),
            };
            let stream = stream_name(name).ok_or_else(|| unknown_name(format.name(), name))?;
            Ok(MarkerKind::Stream { format, stream, digest })
        }
        [] => Err(malformed()),
    }
}

fn stream_format(word: &str) -> Option<SectionFormat> {
    match word {
        "text" => Some(SectionFormat::Text),
        "json" => Some(SectionFormat::Json),
        "jsonl" => Some(SectionFormat::Jsonl),
        "base64" => Some(SectionFormat::Base64),
        _ => None,
    }
}

fn stream_name(word: &str) -> Option<SectionStream> {
    match word {
        "stdin" => Some(SectionStream::Stdin),
        "stdout" => Some(SectionStream::Stdout),
        "stderr" => Some(SectionStream::Stderr),
        _ => None,
    }
}

/// The lowercase hex of a `sha256:<64 hex>` word, or `None` when it is not spelled that way.
fn sha256_digest(word: &str) -> Option<&str> {
    let hex = word.strip_prefix("sha256:")?;
    (hex.len() == 64
        && hex
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')))
    .then_some(hex)
}

/// Return the exact `body` slice that [`splice_hir_section`] will leave in the
/// rewritten document.
///
/// When `source` has no existing `+++ sexp hir` section and lacks a trailing
/// newline at the end of `split.body`, appending a section marker requires
/// terminating the final source line with `\n` before the blank separator.
/// Computing the freshness stamp over this body ensures the written dual cache
/// is immediately fresh and idempotent.
#[must_use]
pub fn body_after_hir_splice<'a>(source: &'a str, split: &SplitFrontmatter<'a>) -> std::borrow::Cow<'a, str> {
    if split.hir_section().is_some() || source.ends_with('\n') {
        return std::borrow::Cow::Borrowed(split.body);
    }
    let body_end = (split.body_byte_offset as usize).saturating_add(split.body.len());
    if body_end == source.len() {
        let mut owned = String::with_capacity(split.body.len() + 1);
        owned.push_str(split.body);
        owned.push('\n');
        std::borrow::Cow::Owned(owned)
    } else {
        std::borrow::Cow::Borrowed(split.body)
    }
}

/// Insert or replace the `+++ sexp hir sha256:<stamp>` section in `source`,
/// preserving every byte, separator, and line ending outside the HIR section.
///
/// - When `source` already contains a `+++ sexp hir` section, replaces only
///   that section's marker line and payload in place.
/// - Otherwise appends a blank-line-separated `+++ sexp hir` section at EOF.
///
/// # Errors
///
/// Returns [`FrontmatterError`] if `source` has invalid or duplicate sections,
/// or if `payload` contains only whitespace.
pub fn splice_hir_section(source: &str, stamp: &str, payload: &str) -> Result<String, FrontmatterError> {
    splice_hir_cache_section(source, Some(stamp), payload)
}

/// Insert or replace a dual document's HIR section, without claiming freshness
/// when `stamp` is `None`. The driver uses the authored body for unstamped caches.
///
/// # Errors
/// Returns [`FrontmatterError`] under the same conditions as [`splice_hir_section`].
pub fn splice_hir_cache_section(source: &str, stamp: Option<&str>, payload: &str) -> Result<String, FrontmatterError> {
    let split = split_frontmatter(source)?;
    if payload.trim().is_empty() {
        return Err(FrontmatterError::EmptySexpIrSection { line: 1 });
    }
    let write_marker = |out: &mut String| {
        out.push_str("+++ sexp hir");
        if let Some(stamp) = stamp {
            out.push_str(" sha256:");
            out.push_str(stamp);
        }
        out.push('\n');
    };
    if split.hir_section().is_some() {
        let markers = scan_markers(source)?;
        if let Some((index, marker)) = markers
            .iter()
            .copied()
            .enumerate()
            .find(|(_, marker)| matches!(marker.kind, MarkerKind::SexpIr { kind: SexpIrKind::Hir, .. }))
        {
            let end = markers
                .get(index + 1)
                .map_or(source.len(), |next| content_end(source, marker.after_line, next.start));
            let mut out = String::with_capacity(source.len() + payload.len() + 96);
            out.push_str(&source[..marker.start]);
            write_marker(&mut out);
            out.push_str(payload);
            if !payload.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&source[end..]);
            return Ok(out);
        }
    }

    let mut out = String::with_capacity(source.len() + payload.len() + 96);
    out.push_str(source);
    if !source.is_empty() {
        if source.ends_with('\n') {
            out.push('\n');
        } else {
            out.push_str("\n\n");
        }
    }
    write_marker(&mut out);
    out.push_str(payload);
    if !payload.ends_with('\n') {
        out.push('\n');
    }
    Ok(out)
}

/// Return the exact `body` slice that [`splice_lean_model_section`] will leave in the
/// rewritten document.
///
/// When `source` has neither `+++ lean model` nor `+++ lean proof` and lacks a trailing
/// newline at the end of `split.body`, appending `+++ lean model` at EOF requires terminating
/// the final source line with `\n` before the blank separator. Computing the freshness digest
/// over this body ensures the written cache is immediately fresh and idempotent.
#[must_use]
pub fn body_after_lean_model_splice<'a>(source: &'a str, split: &SplitFrontmatter<'a>) -> std::borrow::Cow<'a, str> {
    if split.lean_model_section().is_some() || split.lean_proof_section().is_some() || source.ends_with('\n') {
        return std::borrow::Cow::Borrowed(split.body);
    }
    let body_end = (split.body_byte_offset as usize).saturating_add(split.body.len());
    if body_end == source.len() {
        let mut owned = String::with_capacity(split.body.len() + 1);
        owned.push_str(split.body);
        owned.push('\n');
        std::borrow::Cow::Owned(owned)
    } else {
        std::borrow::Cow::Borrowed(split.body)
    }
}

/// Insert or replace the `+++ lean model [sha256:<stamp>]` section in `source`, preserving every
/// byte, separator, and line ending outside the Lean model section (including any `+++ lean proof`).
///
/// - When `source` already contains `+++ lean model`, replaces only that section's marker line
///   and payload in place.
/// - Otherwise, when `source` contains `+++ lean proof`, inserts `+++ lean model` immediately
///   ahead of `+++ lean proof` with a blank-line separator so canonical order is preserved.
/// - Otherwise appends a blank-line-separated `+++ lean model` section at EOF.
///
/// # Errors
///
/// Returns [`FrontmatterError`] if `source` has invalid or duplicate sections, or if `payload`
/// contains only whitespace.
pub fn splice_lean_model_section(source: &str, stamp: Option<&str>, payload: &str) -> Result<String, FrontmatterError> {
    let split = split_frontmatter(source)?;
    if payload.trim().is_empty() {
        return Err(FrontmatterError::EmptyLeanSection { line: 1 });
    }
    let write_marker = |out: &mut String| {
        out.push_str("+++ lean model");
        if let Some(stamp) = stamp {
            out.push_str(" sha256:");
            out.push_str(stamp);
        }
        out.push('\n');
    };
    if split.lean_model_section().is_some() {
        let markers = scan_markers(source)?;
        if let Some((index, marker)) = markers
            .iter()
            .copied()
            .enumerate()
            .find(|(_, marker)| matches!(marker.kind, MarkerKind::Lean { kind: LeanSectionKind::Model, .. }))
        {
            let end = markers
                .get(index + 1)
                .map_or(source.len(), |next| content_end(source, marker.after_line, next.start));
            let mut out = String::with_capacity(source.len() + payload.len() + 96);
            out.push_str(&source[..marker.start]);
            write_marker(&mut out);
            out.push_str(payload);
            if !payload.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&source[end..]);
            return Ok(out);
        }
    }

    if split.lean_proof_section().is_some() {
        let markers = scan_markers(source)?;
        if let Some(proof_marker) = markers
            .iter()
            .copied()
            .find(|marker| matches!(marker.kind, MarkerKind::Lean { kind: LeanSectionKind::Proof, .. }))
        {
            let prefix = &source[..proof_marker.start];
            let mut out = String::with_capacity(source.len() + payload.len() + 96);
            out.push_str(prefix);
            if !prefix.is_empty() && !prefix.ends_with("\n\n") && !prefix.ends_with("\r\n\r\n") {
                if prefix.ends_with('\n') {
                    out.push('\n');
                } else {
                    out.push_str("\n\n");
                }
            }
            write_marker(&mut out);
            out.push_str(payload);
            if !payload.ends_with('\n') {
                out.push('\n');
            }
            out.push('\n');
            out.push_str(&source[proof_marker.start..]);
            return Ok(out);
        }
    }

    let mut out = String::with_capacity(source.len() + payload.len() + 96);
    out.push_str(source);
    if !source.is_empty() {
        if source.ends_with('\n') {
            out.push('\n');
        } else {
            out.push_str("\n\n");
        }
    }
    write_marker(&mut out);
    out.push_str(payload);
    if !payload.ends_with('\n') {
        out.push('\n');
    }
    Ok(out)
}

#[cfg(test)]
#[path = "frontmatter_test.rs"]
mod tests;
