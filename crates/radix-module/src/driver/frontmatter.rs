//! Splitting and validation of source-file sections before lexing.
//!
//! A `.fab` file may contain an optional TOML header and labelled `text` sections.
//! The program is either the whole file, the code preceding the first marker, or
//! the payload of an explicit `+++ faber` marker. All returned slices borrow the
//! original UTF-8 source, so offsets remain suitable for diagnostic translation.
//!
//! Marker recognition is deliberately physical-line based and does not account
//! for strings or comments: a valid marker-looking line always ends its section.

/// Rejected at byte zero so a hidden prefix cannot change marker recognition.
const BOM: char = '\u{FEFF}';

/// Borrowed section payload and its byte offset in the original source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextSection<'a> {
    /// Which stream the section describes.
    pub kind: TextSectionKind,
    /// Exact bytes after its marker line and before the next marker.
    pub content: &'a str,
    /// Byte offset at which `content` begins in the original file.
    pub byte_offset: u32,
}

/// Supported text section names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextSectionKind {
    Stdin,
    Stdout,
    Stderr,
}

/// Borrowed slices and original-text offset from [`split_frontmatter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitFrontmatter<'a> {
    /// Unparsed TOML between its marker line and the next marker, including original endings.
    /// `None` means there was no TOML header; `Some("")` is an explicitly empty header.
    pub frontmatter_text: Option<&'a str>,
    /// Program-only source slice. It is a bounded subslice when sections follow it.
    pub body: &'a str,
    /// Byte offset into the original source at which `body` begins; zero for a code-first file.
    pub body_byte_offset: u32,
    /// Validated `text stdin`, `text stdout`, and `text stderr` payloads, in file order.
    pub sections: Vec<TextSection<'a>>,
}

/// Structural source-file failures, before TOML or Faber parsing.
///
/// Variants are intentionally specific so a caller can report a named error
/// rather than forwarding a marker to the Faber lexer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrontmatterError {
    ByteOrderMark,
    OpeningDelimiterNotFirstLine,
    Unterminated,
    SourceTooLarge,
    MalformedMarker { line: usize, marker: String },
    UnknownFormat { line: usize, format: String },
    UnknownName { line: usize, format: String, name: String },
    DuplicateSection { line: usize, section: String },
    TomlNotFirstLine { line: usize },
    MissingProgram,
    EmptyProgram { line: usize },
    LegacyHeaderNeedsFaber { line: usize },
}

impl std::fmt::Display for FrontmatterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ByteOrderMark => {
                f.write_str("invalid_source_bom: a byte order mark is not allowed before file sections")
            }
            Self::OpeningDelimiterNotFirstLine => f.write_str(
                "invalid_source_marker: a TOML header marker must be on line 1; move it to line 1 or remove it",
            ),
            Self::Unterminated => f.write_str(
                "unterminated_legacy_header: the bare +++ header needs a second bare +++ line before the program",
            ),
            Self::SourceTooLarge => f.write_str("source_too_large: a section offset exceeds the 4 GB source limit"),
            Self::MalformedMarker { line, marker } => write!(
                f,
                "malformed_section_marker: line {line} has invalid marker {marker:?}; use +++ toml, +++ faber, or +++ text stdin|stdout|stderr",
            ),
            Self::UnknownFormat { line, format } => write!(
                f,
                "unknown_section_format: line {line} uses unsupported format {format:?}; supported markers include +++ toml, +++ faber, and +++ text stdout (bare +++ remains valid for the legacy header pair)",
            ),
            Self::UnknownName { line, format, name } => write!(
                f,
                "unknown_section_name: line {line} uses name {name:?} for format {format:?}; text names are stdin, stdout, and stderr",
            ),
            Self::DuplicateSection { line, section } => write!(
                f,
                "duplicate_section: line {line} repeats {section}; each section may appear at most once",
            ),
            Self::TomlNotFirstLine { line } => {
                write!(f, "toml_header_not_first_line: +++ toml is on line {line}; put it on line 1",)
            }
            Self::MissingProgram => f.write_str(
                "missing_faber_section: section markers require a non-empty program, introduced with +++ faber",
            ),
            Self::EmptyProgram { line } => write!(
                f,
                "empty_faber_section: the program section at line {line} is empty; add Faber source after +++ faber",
            ),
            Self::LegacyHeaderNeedsFaber { line } => write!(
                f,
                "legacy_header_closed_with_bare_marker: line {line} cannot close +++ toml; use +++ faber (or use the legacy bare +++ pair)",
            ),
        }
    }
}

impl std::error::Error for FrontmatterError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MarkerKind {
    Bare,
    Toml,
    Faber,
    Text(TextSectionKind),
}

#[derive(Debug, Clone, Copy)]
struct Marker {
    kind: MarkerKind,
    start: usize,
    after_line: usize,
    line: usize,
}

/// Split a source file into optional TOML metadata, one program slice, and text fixtures.
///
/// No-marker input is returned unchanged as the program. Marker lines are recognized
/// on physical lines, with LF and CRLF endings; payloads are never normalized or copied.
/// The legacy `+++` / `+++` header pair remains supported. In all other files, a bare
/// marker is invalid. TOML may only begin on line 1. Sections can otherwise appear in
/// any order and each supported section may occur once.
///
/// # Errors
///
/// Returns a named [`FrontmatterError`] for malformed, unsupported, misplaced, duplicate,
/// or incomplete markers, empty explicit program sections, a leading BOM, or unrepresentable
/// offsets. Marker recognition is independent of Faber lexical context.
pub fn split_frontmatter(source: &str) -> Result<SplitFrontmatter<'_>, FrontmatterError> {
    if source.starts_with(BOM) {
        return Err(FrontmatterError::ByteOrderMark);
    }

    let markers = scan_markers(source)?;
    if markers.is_empty() {
        return Ok(SplitFrontmatter {
            frontmatter_text: None,
            body: source,
            body_byte_offset: 0,
            sections: Vec::new(),
        });
    }

    // Preserve the historical bare-delimiter header. Its second bare line is the
    // program boundary and is equivalent to the explicit +++ faber marker.
    if markers[0].kind == MarkerKind::Bare && markers[0].line == 1 {
        return split_legacy_header(source, &markers);
    }

    for marker in &markers {
        if marker.kind == MarkerKind::Toml && marker.line != 1 {
            return Err(FrontmatterError::TomlNotFirstLine { line: marker.line });
        }
    }
    if let Some(bare) = markers
        .iter()
        .find(|marker| marker.kind == MarkerKind::Bare)
    {
        if markers[0].kind == MarkerKind::Toml {
            return Err(FrontmatterError::LegacyHeaderNeedsFaber { line: bare.line });
        }
        return Err(FrontmatterError::MalformedMarker { line: bare.line, marker: "+++".to_owned() });
    }

    let first = markers[0];
    let mut frontmatter_text = None;
    let mut program: Option<(usize, usize, usize)> = None;
    let mut start_marker_index = 0;

    if first.kind == MarkerKind::Toml {
        let next = markers.get(1).copied();
        let end = next.map_or(source.len(), |marker| marker.start);
        let payload_start = first.after_line;
        frontmatter_text = Some(&source[payload_start..end]);
        start_marker_index = 1;
    } else if first.start > 0 && !source[..first.start].trim().is_empty() {
        // Code-first files retain the historic convenient layout: their prefix is
        // the program, and following markers describe fixtures or metadata errors.
        program = Some((0, first.start, 0));
    }

    let mut section_seen = [false; 4]; // faber, stdin, stdout, stderr
    for (index, marker) in markers.iter().copied().enumerate().skip(start_marker_index) {
        let next_start = markers
            .get(index + 1)
            .map_or(source.len(), |next| next.start);
        let payload = &source[marker.after_line..next_start];
        let payload_offset = u32::try_from(marker.after_line).map_err(|_| FrontmatterError::SourceTooLarge)?;
        match marker.kind {
            MarkerKind::Bare => unreachable!("bare markers are rejected above"),
            MarkerKind::Toml => {
                return Err(FrontmatterError::DuplicateSection { line: marker.line, section: "toml".into() });
            }
            MarkerKind::Faber => {
                if section_seen[0] || program.is_some() {
                    return Err(FrontmatterError::DuplicateSection { line: marker.line, section: "faber".into() });
                }
                section_seen[0] = true;
                if payload.trim().is_empty() {
                    return Err(FrontmatterError::EmptyProgram { line: marker.line });
                }
                program = Some((marker.after_line, next_start, payload_offset as usize));
            }
            MarkerKind::Text(kind) => {
                let (slot, name) = match kind {
                    TextSectionKind::Stdin => (1, "text stdin"),
                    TextSectionKind::Stdout => (2, "text stdout"),
                    TextSectionKind::Stderr => (3, "text stderr"),
                };
                if section_seen[slot] {
                    return Err(FrontmatterError::DuplicateSection { line: marker.line, section: name.into() });
                }
                section_seen[slot] = true;
            }
        }
    }

    let Some((program_start, program_end, offset)) = program else {
        return Err(FrontmatterError::MissingProgram);
    };
    let body_byte_offset = u32::try_from(offset).map_err(|_| FrontmatterError::SourceTooLarge)?;
    let body = &source[program_start..program_end];
    let sections = collect_text_sections(source, &markers, start_marker_index)?;

    Ok(SplitFrontmatter { frontmatter_text, body, body_byte_offset, sections })
}

fn split_legacy_header<'a>(source: &'a str, markers: &[Marker]) -> Result<SplitFrontmatter<'a>, FrontmatterError> {
    let Some(close_index) = markers
        .iter()
        .enumerate()
        .skip(1)
        .find_map(|(index, marker)| (marker.kind == MarkerKind::Bare).then_some(index))
    else {
        return Err(FrontmatterError::Unterminated);
    };
    let opener = markers[0];
    let close = markers[close_index];
    if markers[1..close_index]
        .iter()
        .any(|marker| marker.kind != MarkerKind::Bare)
    {
        let marker = markers[1..close_index]
            .iter()
            .find(|marker| marker.kind != MarkerKind::Bare)
            .expect("checked marker exists");
        return Err(FrontmatterError::MalformedMarker {
            line: marker.line,
            marker: "section marker inside legacy TOML header".to_owned(),
        });
    }
    let frontmatter_text = Some(&source[opener.after_line..close.start]);
    let body_start = close.after_line;
    let body_end = markers
        .get(close_index + 1)
        .map_or(source.len(), |marker| marker.start);
    if source[body_start..body_end].trim().is_empty() {
        return Err(FrontmatterError::EmptyProgram { line: close.line });
    }

    let mut seen = [false; 4];
    let mut sections = Vec::new();
    for (index, marker) in markers.iter().copied().enumerate().skip(close_index + 1) {
        let next_start = markers
            .get(index + 1)
            .map_or(source.len(), |next| next.start);
        match marker.kind {
            MarkerKind::Bare => {
                return Err(FrontmatterError::MalformedMarker { line: marker.line, marker: "+++".into() });
            }
            MarkerKind::Toml => return Err(FrontmatterError::TomlNotFirstLine { line: marker.line }),
            MarkerKind::Faber => {
                return Err(FrontmatterError::DuplicateSection { line: marker.line, section: "faber".into() });
            }
            MarkerKind::Text(kind) => {
                let (slot, name) = match kind {
                    TextSectionKind::Stdin => (1, "text stdin"),
                    TextSectionKind::Stdout => (2, "text stdout"),
                    TextSectionKind::Stderr => (3, "text stderr"),
                };
                if seen[slot] {
                    return Err(FrontmatterError::DuplicateSection { line: marker.line, section: name.into() });
                }
                seen[slot] = true;
                let byte_offset = u32::try_from(marker.after_line).map_err(|_| FrontmatterError::SourceTooLarge)?;
                sections.push(TextSection { kind, content: &source[marker.after_line..next_start], byte_offset });
            }
        }
    }
    let body_byte_offset = u32::try_from(body_start).map_err(|_| FrontmatterError::SourceTooLarge)?;
    Ok(SplitFrontmatter { frontmatter_text, body: &source[body_start..body_end], body_byte_offset, sections })
}

fn collect_text_sections<'a>(
    source: &'a str,
    markers: &[Marker],
    start_marker_index: usize,
) -> Result<Vec<TextSection<'a>>, FrontmatterError> {
    let mut sections = Vec::new();
    for (index, marker) in markers.iter().copied().enumerate().skip(start_marker_index) {
        let MarkerKind::Text(kind) = marker.kind else { continue };
        let next_start = markers
            .get(index + 1)
            .map_or(source.len(), |next| next.start);
        let byte_offset = u32::try_from(marker.after_line).map_err(|_| FrontmatterError::SourceTooLarge)?;
        sections.push(TextSection { kind, content: &source[marker.after_line..next_start], byte_offset });
    }
    Ok(sections)
}

fn scan_markers(source: &str) -> Result<Vec<Marker>, FrontmatterError> {
    let mut result = Vec::new();
    let mut start = 0;
    let mut line_number = 1;
    while start < source.len() {
        let relative_end = source[start..].find('\n');
        let after_line = relative_end.map_or(source.len(), |end| start + end + 1);
        let mut content_end = relative_end.map_or(source.len(), |end| start + end);
        if relative_end.is_some() && content_end > start && source.as_bytes()[content_end - 1] == b'\r' {
            content_end -= 1;
        }
        let line = &source[start..content_end];
        if line.starts_with("+++") {
            let kind = parse_marker(line, line_number)?;
            result.push(Marker { kind, start, after_line, line: line_number });
        }
        start = after_line;
        line_number += 1;
    }
    // An empty source has no physical line, and a final newline does not add an
    // extra candidate marker line. Neither distinction changes section slicing.
    Ok(result)
}

fn parse_marker(line: &str, line_number: usize) -> Result<MarkerKind, FrontmatterError> {
    if line == "+++" {
        return Ok(MarkerKind::Bare);
    }
    let Some(rest) = line.strip_prefix("+++ ") else {
        return Err(FrontmatterError::MalformedMarker { line: line_number, marker: line.to_owned() });
    };
    if rest.is_empty() || rest.starts_with(' ') || rest.ends_with(' ') || rest.contains("  ") || rest.contains('\t') {
        return Err(FrontmatterError::MalformedMarker { line: line_number, marker: line.to_owned() });
    }
    let mut words = rest.split(' ');
    let format = words.next().unwrap_or_default();
    let name = words.next();
    if words.next().is_some() {
        return Err(FrontmatterError::MalformedMarker { line: line_number, marker: line.to_owned() });
    }
    match (format, name) {
        ("toml", None) => Ok(MarkerKind::Toml),
        ("faber", None) => Ok(MarkerKind::Faber),
        ("text", Some("stdin")) => Ok(MarkerKind::Text(TextSectionKind::Stdin)),
        ("text", Some("stdout")) => Ok(MarkerKind::Text(TextSectionKind::Stdout)),
        ("text", Some("stderr")) => Ok(MarkerKind::Text(TextSectionKind::Stderr)),
        ("text", None) => Err(FrontmatterError::UnknownName {
            line: line_number,
            format: format.to_owned(),
            name: "<missing>".to_owned(),
        }),
        ("text", Some(name)) => {
            Err(FrontmatterError::UnknownName { line: line_number, format: format.to_owned(), name: name.to_owned() })
        }
        ("toml" | "faber", Some(_)) => {
            Err(FrontmatterError::MalformedMarker { line: line_number, marker: line.to_owned() })
        }
        (unknown, _) => Err(FrontmatterError::UnknownFormat { line: line_number, format: unknown.to_owned() }),
    }
}

#[cfg(test)]
#[path = "frontmatter_test.rs"]
mod tests;
