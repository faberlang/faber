//! Splitting and validation of source-file sections before lexing.
//!
//! A `.fab` file may label parts of itself with whole-line markers `+++ <format> [<name>] [hash]`:
//! an optional `+++ toml` header (line 1 only), an optional `+++ latex explain` documentation
//! section, the `+++ faber` program, the `+++ faber test` tests, IR sections
//! `+++ sexp <hir|mir|kir> [sha256:<hex>]`, Lean verification sections
//! `+++ lean model [sha256:<hex>]` and `+++ lean proof`, license sections
//! `+++ license <type>`, stream sections `+++ <text|json|jsonl|base64> <stdin|stdout|stderr>`,
//! and repeatable terminal whole-document signature trailers
//! `+++ signature <signing_alg> <digest_alg>:<hex>`.
//! A `base64` section carries its decoded bytes' digest as a third word, `sha256:<hex>`, checked here.
//! Every marker opens a section that runs to the next marker or the end of the file; the one empty
//! line immediately before a marker is a separator and is not part of the section, while any earlier
//! empty lines remain in the section. For the first `+++ signature` marker, the Single-EOL Separator
//! Law strips exactly the one line ending immediately preceding the marker so unsigned prefix bytes
//! are recovered verbatim (even when lacking a trailing newline). Each ordinary section, and each
//! stream, appears at most once, in any order; a license section appears once per distinct `<type>`;
//! signature sections are repeatable and terminal-only (no non-signature section may follow one). The legacy bare `+++` pair on line 1
//! reads exactly as `+++ toml` … `+++ faber`; it is still accepted while files migrate, and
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
//! WHY: marker recognition is physical-line based. Through a Faber section the splitter carries the
//! literal state a line break can leave open (a backtick template or a guillemet block string), so a
//! marker-shaped line inside one is payload, not a marker; no other payload holds Faber literals.
//! This module performs no I/O, does not parse TOML, and emits no diagnostics:
//! `source::source_load_diagnostic` turns errors into `PARSE052`.

/// Exact bare delimiter of the legacy header pair; surrounding spaces are not accepted.
const DELIMITER: &str = "+++";
/// Rejected at byte zero so a hidden prefix cannot change marker recognition.
const BOM: char = '\u{FEFF}';
/// Help appended to marker-spelling errors, since a line that only looks like a marker is the
/// usual accident: only a Faber section's own open multi-line literal hides a `+++` line.
const STRING_HINT: &str = "inside a faber section, a +++ line within an open «…» or backtick literal is string payload; anywhere else a line starting with +++ is a marker";

/// Decoded bytes above which a `base64` section draws a warning. Embedded payloads are for test
/// cases, not an embedded file system; a larger one is the author's call.
pub const BASE64_SECTION_CAP: usize = 64 * 1024;

// Stream formats share a multiplicity group: only one encoding of each stream is allowed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Multiplicity {
    AtMostOne,
    UniqueBySubname,
    Repeatable,
}

#[derive(Clone, Copy)]
enum EmptyPolicy {
    Allow,
    Faber,
    Sexp,
    Lean,
    License,
    Generic,
}

impl EmptyPolicy {
    fn error(self, line: usize, format: &str, name: &str) -> Option<FrontmatterError> {
        match self {
            Self::Allow => None,
            Self::Faber if name == "test" => Some(FrontmatterError::EmptyTest { line }),
            Self::Faber => Some(FrontmatterError::EmptyProgram { line }),
            Self::Sexp => Some(FrontmatterError::EmptySexpIrSection { line }),
            Self::Lean => Some(FrontmatterError::EmptyLeanSection { line }),
            Self::License => Some(FrontmatterError::EmptyLicenseSection { line }),
            Self::Generic => Some(FrontmatterError::EmptySection { line, format: format.to_owned() }),
        }
    }
}

// Generic rules are used by future registry entries; current syntax stays unchanged.
#[allow(dead_code)]
#[derive(Clone, Copy)]
enum SubnamePolicy {
    None,
    Fixed(&'static [&'static str]),
    AnyToken,
    OptionalToken,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
enum DigestPolicy {
    Forbidden,
    Optional,
    Required,
    OptionalExcept(&'static str),
}

impl DigestPolicy {
    fn allows(self, name: &str) -> bool {
        match self {
            Self::Forbidden => false,
            Self::Optional | Self::Required => true,
            Self::OptionalExcept(excluded) => name != excluded,
        }
    }
}

impl SubnamePolicy {
    fn accepts(self, name: &str) -> bool {
        match self {
            Self::None => name.is_empty(),
            Self::Fixed(allowed) => allowed.contains(&name),
            Self::AnyToken => !name.is_empty(),
            Self::OptionalToken => true,
        }
    }
}

#[derive(Clone, Copy)]
enum MarkerParser {
    Toml,
    Faber,
    Latex,
    Sexp,
    Lean,
    License,
    Signature,
    Stream(SectionFormat),
    #[allow(dead_code)] // No new format is admitted until a language ruling.
    Generic,
}

#[derive(Clone, Copy)]
struct SectionSpec {
    format: &'static str,
    parser: MarkerParser,
    subname: SubnamePolicy,
    digest: DigestPolicy,
    group: &'static str,
    multiplicity: Multiplicity,
    ranks: &'static [(&'static str, u8)],
    empty: EmptyPolicy,
}

const STREAM_RANKS: &[(&str, u8)] = &[("stdin", 5), ("stdout", 6), ("stderr", 7)];
const SECTION_SPECS: &[SectionSpec] = &[
    SectionSpec {
        empty: EmptyPolicy::Allow,
        format: "toml",
        parser: MarkerParser::Toml,
        subname: SubnamePolicy::None,
        digest: DigestPolicy::Forbidden,
        group: "toml",
        multiplicity: Multiplicity::AtMostOne,
        ranks: &[("", 0)],
    },
    SectionSpec {
        empty: EmptyPolicy::License,
        format: "license",
        parser: MarkerParser::License,
        subname: SubnamePolicy::AnyToken,
        digest: DigestPolicy::Forbidden,
        group: "license",
        multiplicity: Multiplicity::UniqueBySubname,
        ranks: &[("*", 1)],
    },
    SectionSpec {
        empty: EmptyPolicy::Allow,
        format: "latex",
        parser: MarkerParser::Latex,
        subname: SubnamePolicy::Fixed(&["explain"]),
        digest: DigestPolicy::Forbidden,
        group: "latex",
        multiplicity: Multiplicity::AtMostOne,
        ranks: &[("explain", 2)],
    },
    SectionSpec {
        empty: EmptyPolicy::Faber,
        format: "faber",
        parser: MarkerParser::Faber,
        subname: SubnamePolicy::Fixed(&["", "test"]),
        digest: DigestPolicy::Forbidden,
        group: "faber",
        multiplicity: Multiplicity::UniqueBySubname,
        ranks: &[("", 3), ("test", 4)],
    },
    SectionSpec {
        empty: EmptyPolicy::Allow,
        format: "text",
        parser: MarkerParser::Stream(SectionFormat::Text),
        subname: SubnamePolicy::Fixed(&["stdin", "stdout", "stderr"]),
        digest: DigestPolicy::Forbidden,
        group: "stream",
        multiplicity: Multiplicity::UniqueBySubname,
        ranks: STREAM_RANKS,
    },
    SectionSpec {
        empty: EmptyPolicy::Allow,
        format: "json",
        parser: MarkerParser::Stream(SectionFormat::Json),
        subname: SubnamePolicy::Fixed(&["stdin", "stdout", "stderr"]),
        digest: DigestPolicy::Forbidden,
        group: "stream",
        multiplicity: Multiplicity::UniqueBySubname,
        ranks: STREAM_RANKS,
    },
    SectionSpec {
        empty: EmptyPolicy::Allow,
        format: "jsonl",
        parser: MarkerParser::Stream(SectionFormat::Jsonl),
        subname: SubnamePolicy::Fixed(&["stdin", "stdout", "stderr"]),
        digest: DigestPolicy::Forbidden,
        group: "stream",
        multiplicity: Multiplicity::UniqueBySubname,
        ranks: STREAM_RANKS,
    },
    SectionSpec {
        empty: EmptyPolicy::Allow,
        format: "base64",
        parser: MarkerParser::Stream(SectionFormat::Base64),
        subname: SubnamePolicy::Fixed(&["stdin", "stdout", "stderr"]),
        digest: DigestPolicy::Optional,
        group: "stream",
        multiplicity: Multiplicity::UniqueBySubname,
        ranks: STREAM_RANKS,
    },
    SectionSpec {
        empty: EmptyPolicy::Sexp,
        format: "sexp",
        parser: MarkerParser::Sexp,
        subname: SubnamePolicy::Fixed(&["hir", "air", "mir", "kir", "lir"]),
        digest: DigestPolicy::Optional,
        group: "sexp",
        multiplicity: Multiplicity::UniqueBySubname,
        ranks: &[("hir", 8), ("air", 9), ("mir", 10), ("kir", 11), ("lir", 12)],
    },
    SectionSpec {
        empty: EmptyPolicy::Lean,
        format: "lean",
        parser: MarkerParser::Lean,
        subname: SubnamePolicy::Fixed(&["model", "proof"]),
        digest: DigestPolicy::OptionalExcept("proof"),
        group: "lean",
        multiplicity: Multiplicity::UniqueBySubname,
        ranks: &[("model", 13), ("proof", 14)],
    },
    SectionSpec {
        empty: EmptyPolicy::Generic,
        format: "signature",
        parser: MarkerParser::Signature,
        subname: SubnamePolicy::AnyToken,
        digest: DigestPolicy::Required,
        group: "signature",
        multiplicity: Multiplicity::Repeatable,
        ranks: &[("*", 15)],
    },
];

fn section_spec(format: &str) -> Option<&'static SectionSpec> {
    SECTION_SPECS.iter().find(|spec| spec.format == format)
}

fn is_duplicate(spec: &SectionSpec, name: &str, seen: &[(&str, &str)]) -> bool {
    match spec.multiplicity {
        Multiplicity::AtMostOne => seen.iter().any(|(group, _)| *group == spec.group),
        Multiplicity::UniqueBySubname => seen
            .iter()
            .any(|(group, previous)| *group == spec.group && *previous == name),
        Multiplicity::Repeatable => false,
    }
}

/// Rank a marker for stable canonical ordering, or return `None` for an unknown heading.
///
/// This deliberately preserves the formatter's permissive base64 digest recognition.
#[must_use]
pub fn section_rank(marker: &str) -> Option<u8> {
    section_rank_with_specs(marker, SECTION_SPECS)
}

fn section_rank_with_specs(marker: &str, specs: &'static [SectionSpec]) -> Option<u8> {
    let rest = marker.strip_prefix("+++ ")?;
    let mut words = rest.split(' ');
    let format = words.next()?;
    let mut name = words.next().unwrap_or("");
    if rest.ends_with(' ') {
        return None;
    }
    let spec = specs.iter().find(|spec| spec.format == format)?;
    let valid = match spec.parser {
        MarkerParser::License => parse_license_marker_with_spec(marker, 0, spec).is_ok(),
        MarkerParser::Sexp => parse_sexp_marker_with_spec(marker, 0, spec).is_ok(),
        MarkerParser::Lean => parse_lean_marker_with_spec(marker, 0, spec).is_ok(),
        MarkerParser::Signature => match parse_signature_marker_with_spec(marker, 0, spec) {
            Ok((signing_alg, _)) => {
                name = signing_alg;
                true
            }
            Err(_) => false,
        },
        MarkerParser::Stream(SectionFormat::Base64) => {
            words
                .next()
                .is_some_and(|digest| digest.starts_with("sha256:"))
                && words.next().is_none()
        }
        MarkerParser::Generic => match parse_marker(marker, 0, specs) {
            Ok(MarkerKind::Auxiliary { name: parsed, .. }) => {
                name = parsed;
                true
            }
            _ => false,
        },
        _ => words.next().is_none(),
    };
    if !valid {
        return None;
    }
    spec.ranks
        .iter()
        .find_map(|&(n, rank)| (n == name || n == "*").then_some(rank))
}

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

/// Borrowed `+++ license <type>` payload and its position in the original source.
///
/// Holds one structured license notice, such as the text of `mit` or `Apache-2.0`. Compilation,
/// testing, and runtime execution ignore this section, while formatting and conversion preserve
/// it verbatim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LicenseSection<'a> {
    /// The marker's license identifier, exactly as written (`mit`, `Apache-2.0`, ...).
    pub license_type: &'a str,
    /// Exact payload after the marker line, excluding the one empty-line separator before the
    /// next marker; original line endings and any further trailing empty lines are kept.
    pub content: &'a str,
    /// Byte offset at which `content` begins in the original file.
    pub byte_offset: u32,
    /// One-based physical line of the `+++ license <type>` marker.
    pub line: usize,
}

impl LicenseSection<'_> {
    /// The license type named by a complete `+++ license <type>` marker line (without its line
    /// ending), or `None` when the line is not such a marker.
    #[must_use]
    pub fn parse_marker(text: &str) -> Option<&str> {
        parse_license_marker(text, 0).ok()
    }
}

/// Borrowed terminal `+++ signature <signing_alg> <digest_alg>:<hex>` payload and its position.
///
/// Signature sections never supply executable code, TOML metadata, locale overrides, or diagnostic
/// expectations. See `docs/design/document-signing-v1.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SignatureSection<'a> {
    /// Signing algorithm token (for example `"ed25519"`).
    pub signing_alg: &'a str,
    /// Digest algorithm token (for example `"sha256"`).
    pub digest_alg: &'a str,
    /// Declared lowercase hex digest, without the `<digest_alg>:` prefix.
    pub digest: &'a str,
    /// Exact payload after the marker line, excluding the one empty-line separator before the
    /// next signature marker; original line endings and any further trailing empty lines are kept.
    pub content: &'a str,
    /// Byte offset at which `content` begins in the original file.
    pub byte_offset: u32,
    /// One-based physical line of the `+++ signature` marker.
    pub line: usize,
}

impl SignatureSection<'_> {
    /// Parse a complete `+++ signature <signing_alg> <digest_alg>:<hex>` marker line (without its
    /// line ending), returning `(signing_alg, digest_alg, digest_hex)`.
    #[must_use]
    pub fn parse_marker(text: &str) -> Option<(&str, &str, &str)> {
        let (signing_alg, digest_word) = parse_signature_marker(text, 0).ok()?;
        let (digest_alg, digest_hex) = digest_word.split_once(':')?;
        Some((signing_alg, digest_alg, digest_hex))
    }
}

/// The compiler tier carried by an S-expression IR section.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SexpIrKind {
    /// High-level IR.
    Hir,
    /// Pure analytic IR (post-admission, pre-MIR).
    Air,
    /// Mid-level IR.
    Mir,
    /// Kernel IR.
    Kir,
    /// Low-level host/CPU IR.
    Lir,
}

/// How source analysis classifies an S-expression IR section when present in a `.fab` document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SexpIrAnalysisRole {
    /// Source analysis may consume a fresh section instead of re-parsing the authored body.
    Used,
    /// Source analysis ignores the section and analyzes the authored `+++ faber` source;
    /// downstream lowering or emission phases decide whether to consume it.
    Ignored,
}

impl SexpIrKind {
    /// Marker spelling of this tier.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Hir => "hir",
            Self::Air => "air",
            Self::Mir => "mir",
            Self::Kir => "kir",
            Self::Lir => "lir",
        }
    }

    /// Classify whether source analysis consumes or ignores a present section of this tier.
    #[must_use]
    pub const fn analysis_role(self) -> SexpIrAnalysisRole {
        match self {
            Self::Hir => SexpIrAnalysisRole::Used,
            Self::Air | Self::Mir | Self::Kir | Self::Lir => SexpIrAnalysisRole::Ignored,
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
    let spec =
        section_spec("sexp").ok_or_else(|| FrontmatterError::MalformedMarker { line, marker: text.to_owned() })?;
    parse_sexp_marker_with_spec(text, line, spec)
}

fn parse_sexp_marker_with_spec<'a>(
    text: &'a str,
    line: usize,
    spec: &SectionSpec,
) -> Result<(SexpIrKind, Option<&'a str>), FrontmatterError> {
    let malformed = || FrontmatterError::MalformedMarker { line, marker: text.to_owned() };
    let rest = text.strip_prefix("+++ sexp ").ok_or_else(malformed)?;
    let mut words = rest.split(' ');
    let name = words.next().unwrap_or("");
    if name.is_empty() || name.contains('\t') {
        return Err(malformed());
    }
    if !spec.subname.accepts(name) {
        return Err(FrontmatterError::UnknownName { line, format: "sexp".to_owned(), name: name.to_owned() });
    }
    let kind = sexp_name(name).ok_or_else(|| FrontmatterError::UnknownName {
        line,
        format: "sexp".to_owned(),
        name: name.to_owned(),
    })?;
    let digest = match words.next() {
        Some(word) if spec.digest.allows(name) => Some(sha256_digest(word).ok_or_else(malformed)?),
        Some(_) => return Err(malformed()),
        None if !matches!(spec.digest, DigestPolicy::Required) => None,
        None => return Err(malformed()),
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
    let spec =
        section_spec("lean").ok_or_else(|| FrontmatterError::MalformedMarker { line, marker: text.to_owned() })?;
    parse_lean_marker_with_spec(text, line, spec)
}

fn parse_lean_marker_with_spec<'a>(
    text: &'a str,
    line: usize,
    spec: &SectionSpec,
) -> Result<(LeanSectionKind, Option<&'a str>), FrontmatterError> {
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
    let name = words[0];
    if !spec.subname.accepts(name) {
        return Err(FrontmatterError::UnknownName { line, format: "lean".to_owned(), name: name.to_owned() });
    }
    let digest = match words.as_slice() {
        [_] if !matches!(spec.digest, DigestPolicy::Required) => None,
        [_, word] if spec.digest.allows(name) => Some(sha256_digest(word).ok_or_else(malformed)?),
        _ => return Err(malformed()),
    };
    let kind = lean_name(name).ok_or_else(|| FrontmatterError::UnknownName {
        line,
        format: "lean".to_owned(),
        name: name.to_owned(),
    })?;
    Ok((kind, digest))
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

/// An auxiliary document section, borrowing its marker data and payload from the source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DocumentSection<'a> {
    /// Registered marker format.
    pub format: &'static str,
    /// Marker subname, or the empty string when absent.
    pub name: &'a str,
    /// Digest hex without its prefix, if present; for `signature` sections retains `<digest_alg>:<hex>`.
    pub digest: Option<&'a str>,
    /// Unmodified payload.
    pub content: &'a str,
    /// Payload byte offset in the original document.
    pub byte_offset: u32,
    /// One-based marker line.
    pub line: usize,
}

impl<'a> DocumentSection<'a> {
    /// Project an IR section to its typed view.
    #[must_use]
    pub fn as_ir(&self) -> Option<IrSection<'a>> {
        if self.format != "sexp" {
            return None;
        }
        Some(IrSection {
            kind: sexp_name(self.name)?,
            digest: self.digest,
            content: self.content,
            byte_offset: self.byte_offset,
            line: self.line,
        })
    }
    /// Project a Lean section to its typed view.
    #[must_use]
    pub fn as_lean(&self) -> Option<LeanSection<'a>> {
        if self.format != "lean" {
            return None;
        }
        Some(LeanSection {
            kind: lean_name(self.name)?,
            digest: self.digest,
            content: self.content,
            byte_offset: self.byte_offset,
            line: self.line,
        })
    }
    /// Project a license section to its typed view.
    #[must_use]
    pub fn as_license(&self) -> Option<LicenseSection<'a>> {
        (self.format == "license").then_some(LicenseSection {
            license_type: self.name,
            content: self.content,
            byte_offset: self.byte_offset,
            line: self.line,
        })
    }
    /// Project a stream section to its typed view.
    #[must_use]
    pub fn as_stream(&self) -> Option<StreamSection<'a>> {
        Some(StreamSection {
            format: stream_format(self.format)?,
            stream: stream_name(self.name)?,
            content: self.content,
            byte_offset: self.byte_offset,
        })
    }
    /// Project an explanation section to its typed view.
    #[must_use]
    pub fn as_explain(&self) -> Option<ExplainSection<'a>> {
        (self.format == "latex" && self.name == "explain").then_some(ExplainSection {
            content: self.content,
            byte_offset: self.byte_offset,
            line: self.line,
        })
    }
    /// Project a terminal signature section to its typed view.
    #[must_use]
    pub fn as_signature(&self) -> Option<SignatureSection<'a>> {
        if self.format != "signature" {
            return None;
        }
        let (digest_alg, digest) = self.digest?.split_once(':')?;
        Some(SignatureSection {
            signing_alg: self.name,
            digest_alg,
            digest,
            content: self.content,
            byte_offset: self.byte_offset,
            line: self.line,
        })
    }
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
    /// The file's `+++ faber test` section, when it has one.
    pub test: Option<TestSection<'a>>,
    /// Auxiliary sections in original document order.
    pub sections: Vec<DocumentSection<'a>>,
    /// Non-fatal findings, in file order.
    pub warnings: Vec<SectionWarning>,
}

impl<'a> SplitFrontmatter<'a> {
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
    /// Whether this file has IR but no source program or test.
    #[must_use]
    pub fn is_ir_only(&self) -> bool {
        self.body.trim().is_empty() && self.test.is_none() && self.sections.iter().any(|s| s.format == "sexp")
    }
    /// The HIR section, if present.
    #[must_use]
    pub fn hir_section(&self) -> Option<IrSection<'a>> {
        self.sections
            .iter()
            .filter_map(DocumentSection::as_ir)
            .find(|s| s.kind == SexpIrKind::Hir)
    }
    /// The AIR section, if present.
    #[must_use]
    pub fn air_section(&self) -> Option<IrSection<'a>> {
        self.sections
            .iter()
            .filter_map(DocumentSection::as_ir)
            .find(|s| s.kind == SexpIrKind::Air)
    }
    /// The MIR section, if present.
    #[must_use]
    pub fn mir_section(&self) -> Option<IrSection<'a>> {
        self.sections
            .iter()
            .filter_map(DocumentSection::as_ir)
            .find(|s| s.kind == SexpIrKind::Mir)
    }
    /// The KIR section, if present.
    #[must_use]
    pub fn kir_section(&self) -> Option<IrSection<'a>> {
        self.sections
            .iter()
            .filter_map(DocumentSection::as_ir)
            .find(|s| s.kind == SexpIrKind::Kir)
    }
    /// The LIR section, if present.
    #[must_use]
    pub fn lir_section(&self) -> Option<IrSection<'a>> {
        self.sections
            .iter()
            .filter_map(DocumentSection::as_ir)
            .find(|s| s.kind == SexpIrKind::Lir)
    }
    /// The Lean model section, if present.
    #[must_use]
    pub fn lean_model_section(&self) -> Option<LeanSection<'a>> {
        self.sections
            .iter()
            .filter_map(DocumentSection::as_lean)
            .find(|s| s.kind == LeanSectionKind::Model)
    }
    /// The Lean proof section, if present.
    #[must_use]
    pub fn lean_proof_section(&self) -> Option<LeanSection<'a>> {
        self.sections
            .iter()
            .filter_map(DocumentSection::as_lean)
            .find(|s| s.kind == LeanSectionKind::Proof)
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
    /// A `+++ license <type>` section holds only whitespace.
    EmptyLicenseSection { line: usize },
    /// An auxiliary section registered as nonempty has no payload.
    EmptySection { line: usize, format: String },
    /// A `base64` marker has no `sha256:` digest; `actual` is the payload's digest.
    Base64HashMissing { line: usize, actual: String },
    /// A `base64` marker's digest does not match the decoded payload's, `actual`.
    Base64HashMismatch { line: usize, actual: String },
    /// A `base64` payload does not decode.
    InvalidBase64 { line: usize, reason: String },
    /// A non-signature section marker appeared after a terminal `+++ signature` marker.
    SectionAfterSignature { line: usize, section: String },
    /// An in-place section splice refused to mutate a document carrying a `+++ signature` trailer.
    SignedDocumentImmutable { line: usize },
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
            Self::EmptyLicenseSection { .. } => "empty_license_section",
            Self::EmptySection { .. } => "empty_section",
            Self::Base64HashMissing { .. } => "base64_hash_missing",
            Self::Base64HashMismatch { .. } => "base64_hash_mismatch",
            Self::InvalidBase64 { .. } => "invalid_base64",
            Self::SectionAfterSignature { .. } => "section_after_signature",
            Self::SignedDocumentImmutable { .. } => "signed_document_immutable",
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
            | Self::EmptyLicenseSection { line }
            | Self::EmptySection { line, .. }
            | Self::Base64HashMissing { line, .. }
            | Self::Base64HashMismatch { line, .. }
            | Self::InvalidBase64 { line, .. }
            | Self::SectionAfterSignature { line, .. }
            | Self::SignedDocumentImmutable { line } => Some(*line),
            Self::ByteOrderMark | Self::UnterminatedLegacyHeader | Self::SourceTooLarge | Self::MissingProgram => None,
        }
    }

    /// Named facts for locale templates, in addition to `issue`.
    #[must_use]
    pub fn facts(&self) -> Vec<(&'static str, String)> {
        match self {
            Self::MalformedMarker { marker, .. } => vec![("marker", marker.clone())],
            Self::UnknownFormat { format, .. } | Self::EmptySection { format, .. } => vec![("format", format.clone())],
            Self::UnknownName { format, name, .. } => vec![("format", format.clone()), ("name", name.clone())],
            Self::DuplicateSection { section, .. } => vec![("section", section.clone())],
            Self::Base64HashMissing { actual, .. } | Self::Base64HashMismatch { actual, .. } => {
                vec![("actual", actual.clone())]
            }
            Self::InvalidBase64 { reason, .. } => vec![("reason", reason.clone())],
            Self::SectionAfterSignature { section, .. } => vec![("section", section.clone())],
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
            | Self::EmptyLeanSection { .. }
            | Self::EmptyLicenseSection { .. }
            | Self::SignedDocumentImmutable { .. } => Vec::new(),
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
                "write a marker as +++ toml, +++ license <type>, +++ latex explain, +++ faber, +++ lean <model|proof>, +++ <text|json|jsonl|base64> <stdin|stdout|stderr>, or +++ signature <signing_alg> <digest_alg>:<hex>, with single spaces and sha256:<hex> after a base64 stream; {STRING_HINT}"
            ),
            Self::UnknownFormat { .. } => {
                format!("section formats are toml, license, latex, faber, lean, sexp, text, json, jsonl, base64 and signature; {STRING_HINT}")
            }
            Self::UnknownName { .. } => {
                "stream sections are named stdin, stdout or stderr; toml takes no name, license takes one identifier such as mit, latex takes only explain, faber takes only test, and lean takes model or proof"
                    .to_owned()
            }
            Self::DuplicateSection { .. } => {
                format!("each section may appear once, a license section once per type; merge or remove the repeat; {STRING_HINT}")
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
            Self::EmptyLicenseSection { .. } => "add license text to the section".to_owned(),
            Self::EmptySection { .. } => "add content to the section".to_owned(),
            Self::Base64HashMissing { actual, .. } | Self::Base64HashMismatch { actual, .. } => {
                format!("end the marker with the payload's digest: sha256:{actual}")
            }
            Self::InvalidBase64 { .. } => {
                "write standard Base64 with = padding, wrapped at 76 characters per line".to_owned()
            }
            Self::SectionAfterSignature { .. } => {
                "signature trailers must be terminal; only additional +++ signature sections may follow".to_owned()
            }
            Self::SignedDocumentImmutable { .. } => {
                "remove signatures explicitly or write an unsigned out-of-place copy before modifying sections".to_owned()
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
            Self::EmptyLicenseSection { line } => write!(f, "line {line}: the license section is empty"),
            Self::EmptySection { line, format } => write!(f, "line {line}: the {format} section is empty"),
            Self::Base64HashMissing { line, .. } => write!(f, "line {line}: base64 section has no sha256 digest"),
            Self::Base64HashMismatch { line, .. } => {
                write!(f, "line {line}: base64 section digest does not match its payload")
            }
            Self::InvalidBase64 { line, reason } => write!(f, "line {line}: invalid base64: {reason}"),
            Self::SectionAfterSignature { line, section } => {
                if section.is_empty() {
                    write!(f, "line {line}: section marker `+++` cannot follow a signature trailer")
                } else {
                    write!(f, "line {line}: section `+++ {section}` cannot follow a signature trailer")
                }
            }
            Self::SignedDocumentImmutable { line } => {
                write!(
                    f,
                    "line {line}: cannot splice sections into a document with a signature trailer"
                )
            }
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
        .stream_sections()
        .into_iter()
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
    Faber,
    FaberTest,
    Auxiliary {
        format: &'static str,
        name: &'a str,
        digest: Option<&'a str>,
    },
}

impl MarkerKind<'_> {
    /// Spelling after `+++ ` used in duplicate-section errors.
    fn section(self) -> String {
        match self {
            Self::Bare => String::new(),
            Self::Toml => "toml".to_owned(),
            Self::Faber => "faber".to_owned(),
            Self::FaberTest => "faber test".to_owned(),
            Self::Auxiliary { format, name: "", .. } => format.to_owned(),
            Self::Auxiliary { format, name, .. } => format!("{format} {name}"),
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
    split_frontmatter_with_specs(source, SECTION_SPECS)
}

fn split_frontmatter_with_specs<'a>(
    source: &'a str,
    specs: &'static [SectionSpec],
) -> Result<SplitFrontmatter<'a>, FrontmatterError> {
    if source.starts_with(BOM) {
        return Err(FrontmatterError::ByteOrderMark);
    }
    let (shebang, content_start, first_header_line) = shebang_prefix(source);
    let markers = scan_markers_with_specs(source, specs)?;
    let Some(first) = markers.first().copied() else {
        let body_byte_offset = u32::try_from(content_start).map_err(|_| FrontmatterError::SourceTooLarge)?;
        return Ok(SplitFrontmatter {
            shebang,
            frontmatter_text: None,
            body: &source[content_start..],
            has_program: true,
            body_byte_offset,
            test: None,
            sections: Vec::new(),
            warnings: Vec::new(),
        });
    };

    let mut split = SectionCollector::new(source, shebang, first_header_line, specs);
    let rest = if first.kind == MarkerKind::Bare && first.line == first_header_line {
        split.legacy_header(&markers)?
    } else {
        if !source[content_start..first.start].trim().is_empty() {
            // EDGE: code before the first marker is the program; a later `+++ faber` duplicates it.
            let end = if is_signature_marker(first.kind) {
                unsigned_end_before_signature(source, content_start, first.start)
            } else {
                content_end(source, content_start, first.start)
            };
            split.program = Some((content_start, end));
        }
        &markers[..]
    };
    for (index, marker) in rest.iter().copied().enumerate() {
        let end = rest.get(index + 1).map_or(source.len(), |next| {
            if !is_signature_marker(marker.kind) && is_signature_marker(next.kind) {
                unsigned_end_before_signature(source, marker.after_line, next.start)
            } else {
                content_end(source, marker.after_line, next.start)
            }
        });
        split.section(marker, end, first.kind == MarkerKind::Toml)?;
    }
    split.finish()
}

/// Accumulates sections while enforcing the at-most-once and placement rules.
struct SectionCollector<'a> {
    source: &'a str,
    shebang: Option<&'a str>,
    first_header_line: usize,
    specs: &'static [SectionSpec],
    frontmatter_text: Option<&'a str>,
    /// Program start and end; the program may precede other sections.
    program: Option<(usize, usize)>,
    test: Option<TestSection<'a>>,
    sections: Vec<DocumentSection<'a>>,
    warnings: Vec<SectionWarning>,
    seen: Vec<(&'static str, &'a str)>,
    saw_signature: bool,
}

impl<'a> SectionCollector<'a> {
    const fn new(
        source: &'a str,
        shebang: Option<&'a str>,
        first_header_line: usize,
        specs: &'static [SectionSpec],
    ) -> Self {
        Self {
            source,
            shebang,
            first_header_line,
            specs,
            frontmatter_text: None,
            program: None,
            test: None,
            sections: Vec::new(),
            warnings: Vec::new(),
            seen: Vec::new(),
            saw_signature: false,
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
        let end = after.first().map_or(self.source.len(), |next| {
            if is_signature_marker(next.kind) {
                unsigned_end_before_signature(self.source, close.after_line, next.start)
            } else {
                content_end(self.source, close.after_line, next.start)
            }
        });
        self.set_program(*close, end)?;
        Ok(after)
    }

    /// Record one labelled section running from `marker` to `end`, where `end` already excludes
    /// a preceding separator line when one was present.
    fn section(&mut self, marker: Marker<'a>, end: usize, opened_with_toml: bool) -> Result<(), FrontmatterError> {
        if self.saw_signature && !is_signature_marker(marker.kind) {
            return Err(FrontmatterError::SectionAfterSignature { line: marker.line, section: marker.kind.section() });
        }
        // Core sections retain their special handling (including implicit and legacy programs).
        // Auxiliary multiplicity is shared across encodings through the registry group.
        if let MarkerKind::Auxiliary { format, name, .. } = marker.kind {
            let spec = self
                .specs
                .iter()
                .find(|spec| spec.format == format)
                .ok_or_else(|| FrontmatterError::UnknownFormat { line: marker.line, format: format.to_owned() })?;
            if is_duplicate(spec, name, &self.seen) {
                return Err(duplicate(marker));
            }
            if self.source[marker.after_line..end].trim().is_empty() {
                if let Some(error) = spec.empty.error(marker.line, format, name) {
                    return Err(error);
                }
            }
            self.seen.push((spec.group, name));
        }
        if is_signature_marker(marker.kind) {
            self.saw_signature = true;
        }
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
            MarkerKind::Faber if self.program.is_some() => Err(duplicate(marker)),
            MarkerKind::Faber => self.set_program(marker, end),
            MarkerKind::FaberTest if self.test.is_some() => Err(duplicate(marker)),
            MarkerKind::FaberTest => self.set_test(marker, end),
            MarkerKind::Auxiliary { format, name, digest } => {
                let content = &self.source[marker.after_line..end];
                if format == "base64" {
                    self.check_base64(marker.line, content, digest)?;
                }
                let byte_offset = u32::try_from(marker.after_line).map_err(|_| FrontmatterError::SourceTooLarge)?;
                self.sections
                    .push(DocumentSection { format, name, digest, content, byte_offset, line: marker.line });
                Ok(())
            }
        }
    }

    fn set_program(&mut self, marker: Marker<'a>, end: usize) -> Result<(), FrontmatterError> {
        if self.source[marker.after_line..end].trim().is_empty() {
            return Err(section_spec("faber")
                .and_then(|spec| spec.empty.error(marker.line, "faber", ""))
                .unwrap_or(FrontmatterError::EmptyProgram { line: marker.line }));
        }
        self.program = Some((marker.after_line, end));
        Ok(())
    }

    /// Record the `+++ faber test` section running from `marker` to `end`.
    fn set_test(&mut self, marker: Marker<'a>, end: usize) -> Result<(), FrontmatterError> {
        if self.source[marker.after_line..end].trim().is_empty() {
            return Err(section_spec("faber")
                .and_then(|spec| spec.empty.error(marker.line, "faber", "test"))
                .unwrap_or(FrontmatterError::EmptyTest { line: marker.line }));
        }
        let byte_offset = u32::try_from(marker.after_line).map_err(|_| FrontmatterError::SourceTooLarge)?;
        self.test = Some(TestSection { content: &self.source[marker.after_line..end], byte_offset, line: marker.line });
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
                None => match self.sections.iter().find(|s| s.format == "sexp") {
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
            test: self.test,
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

/// Recover the exact unsigned prefix end before the first `+++ signature` marker line under the
/// Single-EOL Separator Law (`docs/design/document-signing-v1.md` §1.3).
fn unsigned_end_before_signature(source: &str, start: usize, m0: usize) -> usize {
    let eol_len = if source[start..m0].ends_with("\r\n") {
        2
    } else if source[start..m0].ends_with('\n') {
        1
    } else {
        0
    };
    m0 - eol_len
}

fn is_signature_marker(kind: MarkerKind<'_>) -> bool {
    matches!(kind, MarkerKind::Auxiliary { format: "signature", .. })
}

fn duplicate(marker: Marker<'_>) -> FrontmatterError {
    FrontmatterError::DuplicateSection { line: marker.line, section: marker.kind.section() }
}

/// Find every line that starts a section and classify it; any such line is a marker or an error.
fn scan_markers(source: &str) -> Result<Vec<Marker<'_>>, FrontmatterError> {
    scan_markers_with_specs(source, SECTION_SPECS)
}

fn scan_markers_with_specs<'a>(
    source: &'a str,
    specs: &'static [SectionSpec],
) -> Result<Vec<Marker<'a>>, FrontmatterError> {
    let (_, _, first_header_line) = shebang_prefix(source);
    let mut markers = Vec::new();
    for (start, after_line, text, line) in MarkerLines::new(source, first_header_line) {
        let kind = parse_marker(text, line, specs)?;
        markers.push(Marker { kind, start, after_line, line });
    }
    Ok(markers)
}

/// Byte offsets and text of every physical line that starts a section, as [`split_frontmatter`]
/// sees them: a line starting with `+++` where no multi-line literal of a Faber section is open.
///
/// Each entry is the line's start offset, the byte just past its line ending, and its text without
/// that ending.
#[must_use]
pub fn section_marker_lines(source: &str) -> Vec<(usize, usize, &str)> {
    let (_, _, first_header_line) = shebang_prefix(source);
    MarkerLines::new(source, first_header_line)
        .map(|(start, after_line, text, _)| (start, after_line, text))
        .collect()
}

/// Walks the physical lines of a source, yielding each one that starts a section as
/// `(line start, byte after the line ending, text without its ending, one-based line)`.
///
/// Literal state is carried only through Faber sections: the code before the first marker,
/// `+++ faber`, `+++ faber test`, and the program a bare header pair closes on. A `+++` line
/// inside an open literal there is payload; every other payload is not Faber and is not tracked.
struct MarkerLines<'a> {
    lines: std::str::SplitInclusive<'a, char>,
    start: usize,
    line: usize,
    first_header_line: usize,
    in_faber: bool,
    literal: LiteralState,
}

impl<'a> MarkerLines<'a> {
    fn new(source: &'a str, first_header_line: usize) -> Self {
        Self {
            lines: source.split_inclusive('\n'),
            start: 0,
            line: 0,
            first_header_line,
            in_faber: true,
            literal: LiteralState::Code,
        }
    }
}

impl<'a> Iterator for MarkerLines<'a> {
    type Item = (usize, usize, &'a str, usize);

    fn next(&mut self) -> Option<Self::Item> {
        while let Some(raw) = self.lines.next() {
            self.line += 1;
            let after_line = self.start + raw.len();
            let text = raw.strip_suffix('\n').unwrap_or(raw);
            let text = text.strip_suffix('\r').unwrap_or(text);
            let item = if text.starts_with(DELIMITER) && !(self.in_faber && self.literal.is_open()) {
                self.in_faber = opens_faber_section(text, self.line, self.first_header_line);
                self.literal = LiteralState::Code;
                Some((self.start, after_line, text, self.line))
            } else {
                if self.in_faber {
                    self.literal = self.literal.after_line(text);
                }
                None
            };
            self.start = after_line;
            if item.is_some() {
                return item;
            }
        }
        None
    }
}

/// Whether the section a marker opens holds Faber source: the program, the tests, or the program
/// a bare header pair closes on (a bare `+++` anywhere else is refused later, by classification).
fn opens_faber_section(text: &str, line: usize, first_header_line: usize) -> bool {
    match text {
        "+++ faber" | "+++ faber test" => true,
        DELIMITER => line != first_header_line,
        _ => false,
    }
}

/// Which multi-line literal is open where a physical line of a Faber section begins.
///
/// Mirrors the lexer: a backtick template may span lines and a backslash escapes the next
/// character; a guillemet block string nests by balanced depth and a backslash is payload; `"…"`
/// and `'…'` literals and `#` comments end at their line break, so they are skipped within their
/// line and never carry state across one.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum LiteralState {
    /// No multi-line literal is open.
    #[default]
    Code,
    /// A backtick template is open.
    Backtick,
    /// A guillemet block string is open at this nesting depth.
    Guillemet(usize),
}

impl LiteralState {
    /// Whether a line beginning in this state starts inside a literal.
    const fn is_open(self) -> bool {
        !matches!(self, Self::Code)
    }

    /// The state after one physical line of Faber source that begins in this state.
    fn after_line(self, line: &str) -> Self {
        let mut state = self;
        let mut chars = line.chars();
        while let Some(c) = chars.next() {
            match (state, c) {
                (Self::Code, '#') => break,
                (Self::Code, '"' | '\'') => skip_single_line_literal(&mut chars, c),
                (Self::Code, '`') => state = Self::Backtick,
                (Self::Code, '«') => state = Self::Guillemet(1),
                (Self::Backtick, '\\') => {
                    chars.next();
                }
                (Self::Backtick, '`') => state = Self::Code,
                (Self::Guillemet(depth), '«') => state = Self::Guillemet(depth + 1),
                (Self::Guillemet(1), '»') => state = Self::Code,
                (Self::Guillemet(depth), '»') => state = Self::Guillemet(depth - 1),
                _ => {}
            }
        }
        state
    }
}

/// Skip the payload of a single-line `"…"` or `'…'` literal; a backslash escapes the next
/// character, and the line's end closes it as the lexer's recovery does.
fn skip_single_line_literal(chars: &mut std::str::Chars<'_>, quote: char) {
    while let Some(c) = chars.next() {
        if c == '\\' {
            chars.next();
        } else if c == quote {
            break;
        }
    }
}

/// Classify one `+++`-prefixed line as `+++ <format> [<name>] [hash]` with single spaces.
fn parse_marker<'a>(
    text: &'a str,
    line: usize,
    specs: &'static [SectionSpec],
) -> Result<MarkerKind<'a>, FrontmatterError> {
    if text == DELIMITER {
        return Ok(MarkerKind::Bare);
    }
    let malformed = || FrontmatterError::MalformedMarker { line, marker: text.to_owned() };
    let rest = text.strip_prefix("+++ ").ok_or_else(malformed)?;
    // The specialized parsers preserve their existing diagnostic identities and precedence.
    let format = rest.split(' ').next().unwrap_or("");
    if let Some(spec) = specs.iter().find(|spec| spec.format == format) {
        match spec.parser {
            MarkerParser::Sexp => {
                let (kind, digest) = parse_sexp_marker_with_spec(text, line, spec)?;
                return Ok(MarkerKind::Auxiliary { format: spec.format, name: kind.name(), digest });
            }
            MarkerParser::Lean => {
                let (kind, digest) = parse_lean_marker_with_spec(text, line, spec)?;
                return Ok(MarkerKind::Auxiliary { format: spec.format, name: kind.name(), digest });
            }
            MarkerParser::License => {
                return parse_license_marker_with_spec(text, line, spec).map(|name| MarkerKind::Auxiliary {
                    format: spec.format,
                    name,
                    digest: None,
                });
            }
            MarkerParser::Signature => {
                let (signing_alg, digest_word) = parse_signature_marker_with_spec(text, line, spec)?;
                return Ok(MarkerKind::Auxiliary { format: spec.format, name: signing_alg, digest: Some(digest_word) });
            }
            _ => {}
        }
    }
    let words: Vec<&str> = rest.split(' ').collect();
    if words
        .iter()
        .any(|word| word.is_empty() || word.contains('\t'))
    {
        return Err(malformed());
    }
    // Use the same registered first keywords as canonical ordering, while retaining the
    // format-specific diagnostics and payload checks below.
    let spec = specs
        .iter()
        .find(|spec| spec.format == words[0])
        .ok_or_else(|| FrontmatterError::UnknownFormat { line, format: words[0].to_owned() })?;
    let unknown_name = |format: &str, name: &str| FrontmatterError::UnknownName {
        line,
        format: format.to_owned(),
        name: name.to_owned(),
    };
    match (spec.parser, words.as_slice()) {
        (MarkerParser::Generic, [_, tail @ ..]) => {
            let subname = spec.subname;
            let digest = spec.digest;
            let mut tail = tail.iter().copied().peekable();
            let name = match subname {
                SubnamePolicy::None => "",
                SubnamePolicy::Fixed(allowed) => {
                    let name = tail.next().unwrap_or("");
                    if !allowed.contains(&name) {
                        return Err(unknown_name(spec.format, name));
                    }
                    name
                }
                SubnamePolicy::AnyToken => tail.next().ok_or_else(malformed)?,
                SubnamePolicy::OptionalToken
                    if !matches!(digest, DigestPolicy::Forbidden)
                        && tail.peek().is_some_and(|word| word.starts_with("sha256:")) =>
                {
                    ""
                }
                SubnamePolicy::OptionalToken => tail.next().unwrap_or(""),
            };
            let hash = match (digest, tail.next()) {
                (DigestPolicy::Forbidden, None) | (DigestPolicy::Optional | DigestPolicy::OptionalExcept(_), None) => {
                    None
                }
                (policy, Some(word)) if policy.allows(name) => Some(sha256_digest(word).ok_or_else(malformed)?),
                _ => return Err(malformed()),
            };
            if tail.next().is_some() {
                return Err(malformed());
            }
            Ok(MarkerKind::Auxiliary { format: spec.format, name, digest: hash })
        }
        (MarkerParser::Toml, [_]) if spec.subname.accepts("") => Ok(MarkerKind::Toml),
        (MarkerParser::Latex, [_, name]) if spec.subname.accepts(name) => {
            Ok(MarkerKind::Auxiliary { format: spec.format, name, digest: None })
        }
        (MarkerParser::Faber, [_]) if spec.subname.accepts("") => Ok(MarkerKind::Faber),
        (MarkerParser::Faber, [_, "test"]) if spec.subname.accepts("test") => Ok(MarkerKind::FaberTest),
        (MarkerParser::Latex, [_]) => Err(unknown_name(spec.format, "")),
        (MarkerParser::Toml | MarkerParser::Faber | MarkerParser::Latex, [_, name, ..]) => {
            Err(unknown_name(spec.format, name))
        }
        (MarkerParser::Stream(format), [_, rest @ ..]) => {
            let (name, digest) = match (format, rest) {
                (_, []) => return Err(unknown_name(format.name(), "")),
                (_, [name, hash]) if spec.digest.allows(name) => {
                    (*name, Some(sha256_digest(hash).ok_or_else(malformed)?))
                }
                (_, [name]) if !matches!(spec.digest, DigestPolicy::Required) => (*name, None),
                _ => return Err(malformed()),
            };
            if !spec.subname.accepts(name) {
                return Err(unknown_name(format.name(), name));
            }
            let stream = stream_name(name).ok_or_else(|| unknown_name(format.name(), name))?;
            Ok(MarkerKind::Auxiliary { format: spec.format, name: stream.name(), digest })
        }
        _ => Err(malformed()),
    }
}

/// Whether a `+++ license <type>` type word is one SPDX-like identifier: `[A-Za-z0-9._+-]+`.
fn is_license_type(word: &str) -> bool {
    !word.is_empty()
        && word
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'+' | b'-'))
}

/// Classify a license marker (`+++ license <type>`), returning its type word.
///
/// A bare `+++ license`, extra or empty words, a tab, or a type outside `[A-Za-z0-9._+-]+` is a
/// malformed marker: the type is not a fixed vocabulary, so it has no unknown-name error.
fn parse_license_marker(text: &str, line: usize) -> Result<&str, FrontmatterError> {
    let spec =
        section_spec("license").ok_or_else(|| FrontmatterError::MalformedMarker { line, marker: text.to_owned() })?;
    parse_license_marker_with_spec(text, line, spec)
}

fn parse_license_marker_with_spec<'a>(
    text: &'a str,
    line: usize,
    spec: &SectionSpec,
) -> Result<&'a str, FrontmatterError> {
    let malformed = || FrontmatterError::MalformedMarker { line, marker: text.to_owned() };
    let license_type = text.strip_prefix("+++ license ").ok_or_else(malformed)?;
    if !spec.subname.accepts(license_type) || license_type.contains([' ', '\t']) || !is_license_type(license_type) {
        return Err(malformed());
    }
    Ok(license_type)
}

/// Whether a signature algorithm or digest algorithm token matches `[a-z][a-z0-9-]*`.
fn is_signature_alg_token(token: &str) -> bool {
    let mut bytes = token.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    first.is_ascii_lowercase() && bytes.all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

/// Classify a signature trailer marker (`+++ signature <signing_alg> <digest_alg>:<hex>`),
/// returning `(signing_alg, digest_word)`.
fn parse_signature_marker(text: &str, line: usize) -> Result<(&str, &str), FrontmatterError> {
    let spec =
        section_spec("signature").ok_or_else(|| FrontmatterError::MalformedMarker { line, marker: text.to_owned() })?;
    parse_signature_marker_with_spec(text, line, spec)
}

fn parse_signature_marker_with_spec<'a>(
    text: &'a str,
    line: usize,
    spec: &SectionSpec,
) -> Result<(&'a str, &'a str), FrontmatterError> {
    let malformed = || FrontmatterError::MalformedMarker { line, marker: text.to_owned() };
    let rest = text.strip_prefix("+++ signature ").ok_or_else(malformed)?;
    if rest.ends_with(' ') {
        return Err(malformed());
    }
    let mut words = rest.split(' ');
    let signing_alg = words.next().ok_or_else(malformed)?;
    let digest_word = words.next().ok_or_else(malformed)?;
    if words.next().is_some() {
        return Err(malformed());
    }
    if !spec.subname.accepts(signing_alg) || !is_signature_alg_token(signing_alg) {
        return Err(malformed());
    }
    let (digest_alg, digest_hex) = digest_word.split_once(':').ok_or_else(malformed)?;
    if !is_signature_alg_token(digest_alg) {
        return Err(malformed());
    }
    let valid_len = if digest_alg == "sha256" {
        digest_hex.len() == 64
    } else {
        (32..=256).contains(&digest_hex.len()) && digest_hex.len().is_multiple_of(2)
    };
    if !valid_len
        || !digest_hex
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(malformed());
    }
    Ok((signing_alg, digest_word))
}

fn sexp_name(name: &str) -> Option<SexpIrKind> {
    match name {
        "hir" => Some(SexpIrKind::Hir),
        "air" => Some(SexpIrKind::Air),
        "mir" => Some(SexpIrKind::Mir),
        "kir" => Some(SexpIrKind::Kir),
        "lir" => Some(SexpIrKind::Lir),
        _ => None,
    }
}

fn lean_name(name: &str) -> Option<LeanSectionKind> {
    match name {
        "model" => Some(LeanSectionKind::Model),
        "proof" => Some(LeanSectionKind::Proof),
        _ => None,
    }
}

fn stream_format(format: &str) -> Option<SectionFormat> {
    match format {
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
/// - Otherwise inserts before the first AIR, MIR, KIR, LIR, or Lean section,
///   or appends a blank-line-separated section at EOF when none is present.
///
/// # Errors
///
/// Returns [`FrontmatterError`] if `source` has invalid or duplicate sections,
/// or if `payload` contains only whitespace.
pub fn splice_hir_section(source: &str, stamp: &str, payload: &str) -> Result<String, FrontmatterError> {
    splice_hir_cache_section(source, Some(stamp), payload)
}

fn refuse_signed_splice(split: &SplitFrontmatter<'_>) -> Result<(), FrontmatterError> {
    if let Some(first) = split.signature_sections().first() {
        return Err(FrontmatterError::SignedDocumentImmutable { line: first.line });
    }
    Ok(())
}

/// Insert or replace a dual document's HIR section, without claiming freshness
/// when `stamp` is `None`. The driver uses the authored body for unstamped caches.
///
/// # Errors
/// Returns [`FrontmatterError`] under the same conditions as [`splice_hir_section`].
pub fn splice_hir_cache_section(source: &str, stamp: Option<&str>, payload: &str) -> Result<String, FrontmatterError> {
    let split = split_frontmatter(source)?;
    refuse_signed_splice(&split)?;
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
            .find(|(_, marker)| matches!(marker.kind, MarkerKind::Auxiliary { format: "sexp", name: "hir", .. }))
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

    let markers = scan_markers(source)?;
    if let Some(insert_at) = markers.iter().copied().find(|marker| match marker.kind {
        MarkerKind::Auxiliary { format: "sexp", name: "air" | "mir" | "kir" | "lir", .. } => true,
        MarkerKind::Auxiliary { format: "lean", .. } => true,
        _ => false,
    }) {
        let prefix = &source[..insert_at.start];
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
        out.push_str(&source[insert_at.start..]);
        return Ok(out);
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
/// the final source line with `\n` before the blank separator. Computing the Lean freshness
/// digest over this body (together with the toml header and imported-interface digests) ensures
/// the written cache is immediately fresh and idempotent.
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
    refuse_signed_splice(&split)?;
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
            .find(|(_, marker)| matches!(marker.kind, MarkerKind::Auxiliary { format: "lean", name: "model", .. }))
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
            .find(|marker| matches!(marker.kind, MarkerKind::Auxiliary { format: "lean", name: "proof", .. }))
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

/// Return the exact `body` slice that [`splice_air_section`] will leave in the
/// rewritten document (same newline-termination rule as the HIR splicer).
#[must_use]
pub fn body_after_air_splice<'a>(source: &'a str, split: &SplitFrontmatter<'a>) -> std::borrow::Cow<'a, str> {
    if split.air_section().is_some() || source.ends_with('\n') {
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

/// Insert or replace the `+++ sexp air [sha256:<stamp>]` section in `source`,
/// preserving every byte outside the AIR section.
///
/// - When `source` already contains `+++ sexp air`, replaces that section in place.
/// - Otherwise inserts ahead of the first Mir/Kir/Lir/Lean section when one is
///   present, so canonical IR order stays Hir < Air < Mir….
/// - Otherwise appends a blank-line-separated AIR section at EOF.
///
/// # Errors
///
/// Returns [`FrontmatterError`] if `source` has invalid or duplicate sections,
/// or if `payload` contains only whitespace.
pub fn splice_air_section(source: &str, stamp: Option<&str>, payload: &str) -> Result<String, FrontmatterError> {
    let split = split_frontmatter(source)?;
    refuse_signed_splice(&split)?;
    if payload.trim().is_empty() {
        return Err(FrontmatterError::EmptySexpIrSection { line: 1 });
    }
    let write_marker = |out: &mut String| {
        out.push_str("+++ sexp air");
        if let Some(stamp) = stamp {
            out.push_str(" sha256:");
            out.push_str(stamp);
        }
        out.push('\n');
    };
    if split.air_section().is_some() {
        let markers = scan_markers(source)?;
        if let Some((index, marker)) = markers
            .iter()
            .copied()
            .enumerate()
            .find(|(_, marker)| matches!(marker.kind, MarkerKind::Auxiliary { format: "sexp", name: "air", .. }))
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

    let markers = scan_markers(source)?;
    if let Some(insert_at) = markers.iter().copied().find(|marker| match marker.kind {
        MarkerKind::Auxiliary { format: "sexp", name: "mir" | "kir" | "lir", .. } => true,
        MarkerKind::Auxiliary { format: "lean", .. } => true,
        _ => false,
    }) {
        let prefix = &source[..insert_at.start];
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
        out.push_str(&source[insert_at.start..]);
        return Ok(out);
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

/// Return the exact `body` slice that [`splice_lir_section`] will leave in the
/// rewritten document.
///
/// When `source` has neither `+++ sexp lir` nor any `+++ lean` section and lacks
/// a trailing newline at the end of `split.body`, appending `+++ sexp lir` at EOF
/// terminates the final body line with `\n` before the blank separator. Computing
/// the LIR freshness stamp over this body ensures the written cache is immediately
/// fresh and idempotent.
#[must_use]
pub fn body_after_lir_splice<'a>(source: &'a str, split: &SplitFrontmatter<'a>) -> std::borrow::Cow<'a, str> {
    if split.lir_section().is_some() || !split.lean_sections().is_empty() || source.ends_with('\n') {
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

/// Insert or replace the `+++ sexp lir [sha256:<stamp>]` section in `source`,
/// preserving every byte outside the LIR section.
///
/// - When `source` already contains `+++ sexp lir`, replaces that section in place.
/// - Otherwise inserts ahead of the first `+++ lean model` or `+++ lean proof`
///   section when one is present, so canonical order stays `... < Lir < Lean Model < Lean Proof`.
/// - Otherwise appends a blank-line-separated LIR section at EOF.
///
/// # Errors
///
/// Returns [`FrontmatterError`] if `source` has invalid or duplicate sections,
/// or if `payload` contains only whitespace.
pub fn splice_lir_section(source: &str, stamp: Option<&str>, payload: &str) -> Result<String, FrontmatterError> {
    let split = split_frontmatter(source)?;
    refuse_signed_splice(&split)?;
    if payload.trim().is_empty() {
        return Err(FrontmatterError::EmptySexpIrSection { line: 1 });
    }
    let write_marker = |out: &mut String| {
        out.push_str("+++ sexp lir");
        if let Some(stamp) = stamp {
            out.push_str(" sha256:");
            out.push_str(stamp);
        }
        out.push('\n');
    };
    if split.lir_section().is_some() {
        let markers = scan_markers(source)?;
        if let Some((index, marker)) = markers
            .iter()
            .copied()
            .enumerate()
            .find(|(_, marker)| matches!(marker.kind, MarkerKind::Auxiliary { format: "sexp", name: "lir", .. }))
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

    let markers = scan_markers(source)?;
    if let Some(insert_at) = markers
        .iter()
        .copied()
        .find(|marker| matches!(marker.kind, MarkerKind::Auxiliary { format: "lean", .. }))
    {
        let prefix = &source[..insert_at.start];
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
        out.push_str(&source[insert_at.start..]);
        return Ok(out);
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

#[cfg(test)]
#[path = "frontmatter_license_test.rs"]
mod license_tests;

#[cfg(test)]
#[path = "frontmatter_literal_test.rs"]
mod literal_tests;

#[cfg(test)]
#[path = "frontmatter_registry_test.rs"]
mod registry_tests;

#[cfg(test)]
#[path = "frontmatter_signing_vectors_test.rs"]
mod signing_vectors_tests;
