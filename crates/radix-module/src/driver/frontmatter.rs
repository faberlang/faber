//! Splitting and validation of source-file sections before lexing.
//!
//! A `.fab` file may label parts of itself with whole-line markers `+++ <format> [<name>]`:
//! an optional `+++ toml` header (line 1 only), the `+++ faber` program, and `+++ text stdin`,
//! `+++ text stdout` and `+++ text stderr` fixtures. Every marker opens a section that runs to the
//! next marker or the end of the file; each section appears at most once, in any order. The legacy
//! bare `+++` pair on line 1 is exactly `+++ toml` … `+++ faber` and stays valid permanently.
//!
//! Where the program is: without markers the whole file is the program; code before the first
//! marker is the program; once a marker has appeared, the program needs its own `+++ faber`.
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

/// Borrowed text-section payload and its byte offset in the original source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextSection<'a> {
    /// Which stream the section describes.
    pub kind: TextSectionKind,
    /// Exact bytes after its marker line and before the next marker, original line endings kept.
    pub content: &'a str,
    /// Byte offset at which `content` begins in the original file.
    pub byte_offset: u32,
}

/// The reserved `text` section names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextSectionKind {
    /// Input fed to the program's standard input.
    Stdin,
    /// Expected standard output.
    Stdout,
    /// Expected standard error.
    Stderr,
}

impl TextSectionKind {
    /// The marker spelling, as written after `+++ `.
    #[must_use]
    pub const fn marker(self) -> &'static str {
        match self {
            Self::Stdin => "text stdin",
            Self::Stdout => "text stdout",
            Self::Stderr => "text stderr",
        }
    }
}

/// Borrowed slices and original-text offsets from [`split_frontmatter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitFrontmatter<'a> {
    /// Unparsed TOML from the legacy pair or the `+++ toml` section, original endings included.
    /// `None` means no header; `Some("")` is an explicitly empty header.
    pub frontmatter_text: Option<&'a str>,
    /// Program-only slice. Sections may follow it, so it is not necessarily the source suffix.
    pub body: &'a str,
    /// Byte offset at which `body` begins in the original source; zero for a code-first file.
    pub body_byte_offset: u32,
    /// Validated `text` sections in file order.
    pub sections: Vec<TextSection<'a>>,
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
    /// Markers were found but no program: neither code before them nor a `+++ faber` section.
    MissingProgram,
    /// The program section holds only whitespace. `line` is its marker line.
    EmptyProgram { line: usize },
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
            | Self::EmptyProgram { line } => Some(*line),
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
            Self::ByteOrderMark
            | Self::UnterminatedLegacyHeader
            | Self::SourceTooLarge
            | Self::TomlNotFirstLine { .. }
            | Self::StrayBareMarker { .. }
            | Self::MarkerInsideLegacyHeader { .. }
            | Self::TomlClosedByBareMarker { .. }
            | Self::MissingProgram
            | Self::EmptyProgram { .. } => Vec::new(),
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
                "write a marker as +++ toml, +++ faber, or +++ text stdin|stdout|stderr, with single spaces; {STRING_HINT}"
            ),
            Self::UnknownFormat { .. } => {
                format!("section formats are toml, faber and text; {STRING_HINT}")
            }
            Self::UnknownName { .. } => {
                "text sections are named stdin, stdout or stderr; toml and faber take no name".to_owned()
            }
            Self::DuplicateSection { .. } => "each section may appear once; merge or remove the repeat".to_owned(),
            Self::TomlNotFirstLine { .. } => "move the +++ toml header to line 1".to_owned(),
            Self::MarkerInsideLegacyHeader { .. } => {
                "close the bare +++ header before starting another section".to_owned()
            }
            Self::TomlClosedByBareMarker { .. } => {
                "start the program with +++ faber; a bare +++ closes only a bare +++ header".to_owned()
            }
            Self::MissingProgram => "once a file has section markers, introduce the program with +++ faber".to_owned(),
            Self::EmptyProgram { .. } => "add Faber source to the program section".to_owned(),
        }
    }
}

impl std::fmt::Display for FrontmatterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ByteOrderMark => f.write_str("a byte order mark is not allowed at the start of a source file"),
            Self::UnterminatedLegacyHeader => f.write_str("the bare +++ header on line 1 is never closed"),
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
            Self::MissingProgram => f.write_str("the file has section markers but no +++ faber program section"),
            Self::EmptyProgram { line } => write!(f, "line {line}: the program section is empty"),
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

/// What one marker line opens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MarkerKind {
    Bare,
    Toml,
    Faber,
    Text(TextSectionKind),
}

impl MarkerKind {
    /// Spelling after `+++ ` used in duplicate-section errors.
    const fn section(self) -> &'static str {
        match self {
            Self::Bare => "",
            Self::Toml => "toml",
            Self::Faber => "faber",
            Self::Text(kind) => kind.marker(),
        }
    }
}

/// One recognized marker line.
#[derive(Debug, Clone, Copy)]
struct Marker {
    kind: MarkerKind,
    /// Byte offset of the marker line's first byte.
    start: usize,
    /// Byte offset just past the marker line and its line ending.
    after_line: usize,
    /// One-based physical line.
    line: usize,
}

/// Split a source file into optional TOML metadata, one program slice, and text sections.
///
/// GRAMMAR: `fab_file` in `grammar/sources/source.fg`. Marker-free input is returned unchanged as
/// the program. Markers are recognized on physical lines with LF or CRLF endings; payloads are
/// never normalized or copied.
///
/// # Errors
///
/// Returns a named [`FrontmatterError`] for a leading BOM, malformed, unknown, misplaced or
/// duplicate markers, a missing or empty program, or an unrepresentable offset.
pub fn split_frontmatter(source: &str) -> Result<SplitFrontmatter<'_>, FrontmatterError> {
    if source.starts_with(BOM) {
        return Err(FrontmatterError::ByteOrderMark);
    }
    let markers = scan_markers(source)?;
    let Some(first) = markers.first().copied() else {
        return Ok(SplitFrontmatter {
            frontmatter_text: None,
            body: source,
            body_byte_offset: 0,
            sections: Vec::new(),
        });
    };

    let mut split = SectionCollector::new(source);
    let rest = if first.kind == MarkerKind::Bare && first.line == 1 {
        split.legacy_header(&markers)?
    } else {
        if !source[..first.start].trim().is_empty() {
            // EDGE: code before the first marker is the program; a later `+++ faber` duplicates it.
            split.program = Some((0, first.start, 1));
        }
        &markers[..]
    };
    for (index, marker) in rest.iter().copied().enumerate() {
        let end = rest.get(index + 1).map_or(source.len(), |next| next.start);
        split.section(marker, end, first.kind == MarkerKind::Toml)?;
    }
    split.finish()
}

/// Accumulates sections while enforcing the at-most-once and placement rules.
struct SectionCollector<'a> {
    source: &'a str,
    frontmatter_text: Option<&'a str>,
    /// Program start, end, and the one-based line its marker sits on (1 for code-first).
    program: Option<(usize, usize, usize)>,
    sections: Vec<TextSection<'a>>,
}

impl<'a> SectionCollector<'a> {
    const fn new(source: &'a str) -> Self {
        Self { source, frontmatter_text: None, program: None, sections: Vec::new() }
    }

    /// Consume the line-1 bare pair, record its header and program, and return the markers after it.
    fn legacy_header<'m>(&mut self, markers: &'m [Marker]) -> Result<&'m [Marker], FrontmatterError> {
        let (opener, rest) = markers
            .split_first()
            .ok_or(FrontmatterError::UnterminatedLegacyHeader)?;
        let (close, after) = rest
            .split_first()
            .ok_or(FrontmatterError::UnterminatedLegacyHeader)?;
        if close.kind != MarkerKind::Bare {
            return Err(FrontmatterError::MarkerInsideLegacyHeader { line: close.line });
        }
        self.frontmatter_text = Some(&self.source[opener.after_line..close.start]);
        let end = after.first().map_or(self.source.len(), |next| next.start);
        self.set_program(*close, end)?;
        Ok(after)
    }

    /// Record one labelled section running from `marker` to `end`.
    fn section(&mut self, marker: Marker, end: usize, opened_with_toml: bool) -> Result<(), FrontmatterError> {
        match marker.kind {
            MarkerKind::Bare if opened_with_toml && self.program.is_none() => {
                Err(FrontmatterError::TomlClosedByBareMarker { line: marker.line })
            }
            MarkerKind::Bare => Err(FrontmatterError::StrayBareMarker { line: marker.line }),
            MarkerKind::Toml if marker.line != 1 => Err(FrontmatterError::TomlNotFirstLine { line: marker.line }),
            MarkerKind::Toml => {
                self.frontmatter_text = Some(&self.source[marker.after_line..end]);
                Ok(())
            }
            MarkerKind::Faber if self.program.is_some() => Err(duplicate(marker)),
            MarkerKind::Faber => self.set_program(marker, end),
            MarkerKind::Text(kind) => self.text(marker, kind, end),
        }
    }

    fn set_program(&mut self, marker: Marker, end: usize) -> Result<(), FrontmatterError> {
        if self.source[marker.after_line..end].trim().is_empty() {
            return Err(FrontmatterError::EmptyProgram { line: marker.line });
        }
        self.program = Some((marker.after_line, end, marker.line));
        Ok(())
    }

    fn text(&mut self, marker: Marker, kind: TextSectionKind, end: usize) -> Result<(), FrontmatterError> {
        if self.sections.iter().any(|section| section.kind == kind) {
            return Err(duplicate(marker));
        }
        let byte_offset = u32::try_from(marker.after_line).map_err(|_| FrontmatterError::SourceTooLarge)?;
        self.sections
            .push(TextSection { kind, content: &self.source[marker.after_line..end], byte_offset });
        Ok(())
    }

    fn finish(self) -> Result<SplitFrontmatter<'a>, FrontmatterError> {
        let (start, end, _) = self.program.ok_or(FrontmatterError::MissingProgram)?;
        let body_byte_offset = u32::try_from(start).map_err(|_| FrontmatterError::SourceTooLarge)?;
        Ok(SplitFrontmatter {
            frontmatter_text: self.frontmatter_text,
            body: &self.source[start..end],
            body_byte_offset,
            sections: self.sections,
        })
    }
}

fn duplicate(marker: Marker) -> FrontmatterError {
    FrontmatterError::DuplicateSection { line: marker.line, section: marker.kind.section().to_owned() }
}

/// Find every line that starts with `+++` and classify it; any such line is a marker or an error.
fn scan_markers(source: &str) -> Result<Vec<Marker>, FrontmatterError> {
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

/// Classify one `+++`-prefixed line as `+++ <format> [<name>]` with single spaces between words.
fn parse_marker(text: &str, line: usize) -> Result<MarkerKind, FrontmatterError> {
    if text == DELIMITER {
        return Ok(MarkerKind::Bare);
    }
    let malformed = || FrontmatterError::MalformedMarker { line, marker: text.to_owned() };
    let rest = text.strip_prefix("+++ ").ok_or_else(malformed)?;
    let words: Vec<&str> = rest.split(' ').collect();
    if words
        .iter()
        .any(|word| word.is_empty() || word.contains('\t'))
    {
        return Err(malformed());
    }
    match words.as_slice() {
        ["toml"] => Ok(MarkerKind::Toml),
        ["faber"] => Ok(MarkerKind::Faber),
        ["text", "stdin"] => Ok(MarkerKind::Text(TextSectionKind::Stdin)),
        ["text", "stdout"] => Ok(MarkerKind::Text(TextSectionKind::Stdout)),
        ["text", "stderr"] => Ok(MarkerKind::Text(TextSectionKind::Stderr)),
        [format @ ("toml" | "faber" | "text"), name] => {
            Err(FrontmatterError::UnknownName { line, format: (*format).to_owned(), name: (*name).to_owned() })
        }
        ["text"] => Err(FrontmatterError::UnknownName { line, format: "text".to_owned(), name: String::new() }),
        [format] | [format, _] => Err(FrontmatterError::UnknownFormat { line, format: (*format).to_owned() }),
        _ => Err(malformed()),
    }
}

#[cfg(test)]
#[path = "frontmatter_test.rs"]
mod tests;
