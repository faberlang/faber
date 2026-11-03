//! Delimiter-only splitting of optional source-file frontmatter before lexing.
//!
//! Takes borrowed UTF-8 source and returns borrowed TOML/body slices plus the
//! body's byte offset into the original text. No bytes are rewritten: CRLF and
//! LF are accepted, and an empty TOML block or empty body is permitted. A missing
//! block returns the whole source as the body with offset zero.
//!
//! An opening delimiter must be exactly `+++` on the first line. A leading BOM
//! is rejected even without frontmatter; a recognized delimiter on a later line
//! is rejected if there was no opening delimiter on line one. With an opening line,
//! the next recognized delimiter ends metadata, even inside a TOML multiline
//! string: delimiter discovery has no TOML context. Closing/later-line matching
//! strips trailing carriage returns, not just one CRLF pair.
//!
//! This module returns structural errors, does not parse TOML, and performs no
//! I/O or diagnostic emission. `file_frontmatter` decodes the extracted text;
//! `source::peel_raw_source` composes the two steps. Lexer spans then address the
//! body; callers retain the offset to relate diagnostics to the original file.

/// Exact delimiter spelling; surrounding spaces are not accepted.
const DELIMITER: &str = "+++";
/// Rejected at byte zero so a hidden prefix cannot change delimiter recognition.
const BOM: char = '\u{FEFF}';

/// Borrowed slices and original-text offset from `split_frontmatter`.
///
/// For results produced by the splitter, `body` is exactly the suffix beginning
/// at `body_byte_offset`. The offset is in bytes, not lines or Unicode scalars.
/// It bounds the metadata prefix only; this type does not prove a body-size limit.
/// The fields are public, so manually constructed values need not satisfy the
/// splitter's offset/slice invariant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitFrontmatter<'a> {
    /// Unparsed text between delimiter lines, including its original line endings.
    /// `None` means no opening block; `Some("")` means an explicitly empty block.
    pub frontmatter_text: Option<&'a str>,
    /// Source after the closing delimiter line, or the full source without a block.
    /// May be empty and is not checked for Faber syntax here. Further delimiter
    /// lines in this body are not inspected once a metadata block has closed.
    pub body: &'a str,
    /// Byte offset into the original source at which `body` begins; zero without a block.
    /// Includes both delimiter lines and the closing line ending, when present.
    pub body_byte_offset: u32,
}

/// Structural frontmatter failures, before TOML or Faber parsing.
///
/// These carry no source span; `Display` supplies a human-readable explanation
/// for the source-loading layer to wrap in a diagnostic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrontmatterError {
    /// The source starts with a UTF-8 BOM, whether or not a metadata block follows.
    ByteOrderMark,
    /// A recognized delimiter line occurs later, but the first line is not a delimiter.
    OpeningDelimiterNotFirstLine,
    /// The first line opens metadata but no subsequent closing delimiter is found.
    Unterminated,
    /// The metadata prefix puts the body offset beyond `u32::MAX` bytes.
    /// This check does not measure the body's length or the complete source size.
    SourceTooLarge,
}

impl std::fmt::Display for FrontmatterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::ByteOrderMark => "byte order mark is not allowed before frontmatter",
            Self::OpeningDelimiterNotFirstLine => {
                "opening +++ must be on the first line of the file (comments and whitespace before it are not allowed)"
            }
            Self::Unterminated => "unterminated frontmatter",
            Self::SourceTooLarge => "source is too large (frontmatter body offset exceeds 4 GB)",
        })
    }
}

impl std::error::Error for FrontmatterError {}

/// Split optional `+++` metadata without copying or validating its contents.
///
/// Delimiters occupy an entire line, with LF or CRLF endings; the closing line
/// may end at EOF. The returned body begins after that line and its ending, if
/// present. Without a first-line opener, input is unchanged unless a later
/// delimiter line is recognized. Non-delimiter text, including padded `+++`, is not
/// itself a structural error. Closing and later-line detection remove all trailing
/// carriage returns before matching; this is more permissive than a single CRLF.
/// TOML decoding belongs to `parse_file_frontmatter`. A delimiter line inside a
/// TOML multiline string still closes the block; this splitter cannot distinguish it.
///
/// # Errors
///
/// Returns [`FrontmatterError`] for a leading BOM, a later delimiter without a
/// first-line opener, an unclosed block, or a body offset beyond `u32::MAX`.
/// Does not check body length or enforce a size limit on the complete source.
pub fn split_frontmatter(source: &str) -> Result<SplitFrontmatter<'_>, FrontmatterError> {
    if source.starts_with(BOM) {
        return Err(FrontmatterError::ByteOrderMark);
    }

    let first_line = source.lines().next();
    if first_line != Some(DELIMITER) {
        if let Some(index) = delimiter_line_index(source)
            && index > 0
        {
            return Err(FrontmatterError::OpeningDelimiterNotFirstLine);
        }

        return Ok(SplitFrontmatter { frontmatter_text: None, body: source, body_byte_offset: 0 });
    }

    // Count original bytes rather than rebuilding lines: source offsets must
    // include both bytes of a CRLF and preserve the exact body suffix.
    let after_open = source
        .char_indices()
        .find(|(_, ch)| *ch == '\n')
        .map_or(source.len(), |(index, _)| index + 1);

    let mut cursor = after_open;
    let mut frontmatter_end = after_open;
    let mut body_start = None;

    for line in source[after_open..].split_inclusive('\n') {
        // Match delimiters before TOML parsing. This intentionally keeps splitting
        // independent of metadata decoding, including TOML string boundaries.
        let trimmed = line.trim_end_matches('\n').trim_end_matches('\r');
        if trimmed == DELIMITER {
            body_start = Some(cursor + line.len());
            break;
        }
        cursor += line.len();
        frontmatter_end = cursor;
    }

    // A closing delimiter at EOF legitimately produces an empty body. Only
    // absence of a closing line is an error, not absence of program text.
    let body_start = body_start.ok_or(FrontmatterError::Unterminated)?;
    let body_byte_offset = u32::try_from(body_start).map_err(|_| FrontmatterError::SourceTooLarge)?;
    let frontmatter_text = &source[after_open..frontmatter_end];

    Ok(SplitFrontmatter { frontmatter_text: Some(frontmatter_text), body: &source[body_start..], body_byte_offset })
}

/// Find the first recognized delimiter's zero-based line number without TOML context.
/// Trailing carriage returns are stripped before comparison, as for closing lines.
/// Used only without a first-line opener, so later delimiters cannot silently
/// pass through to lexing as if they were ordinary program text.
fn delimiter_line_index(source: &str) -> Option<usize> {
    source
        .lines()
        .enumerate()
        .find_map(|(index, line)| (line.trim_end_matches('\r') == DELIMITER).then_some(index))
}

#[cfg(test)]
#[path = "frontmatter_test.rs"]
mod tests;
