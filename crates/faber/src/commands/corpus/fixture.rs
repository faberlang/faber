//! Fixture sources for `faber corpus`: files beside a case manifest, or `text` sections that
//! travel inside the `.fab` input itself.
//!
//! A `Fixture` is where a stdin stream or a golden stream comes from. Keeping both origins behind
//! one type means the executors read, feed, and compare a fixture the same way whatever its
//! source, and only this module knows that a section is compared under the section whitespace
//! rule while a file keeps its historical comparison.
//!
//! A section golden compares by its format, the same way on both sides:
//! - `text`: the section whitespace rule (`normalize_section_text`): CRLF reads as LF, trailing
//!   spaces and tabs, edge blank lines and the final newline are ignored; indentation, interior
//!   spacing, interior blank lines and every other character count. No Unicode normalization.
//! - `json`: one document, compared by value (`handroll::json`): key order and whitespace are
//!   ignored, arrays keep their order, numbers compare by exact decimal value.
//! - `jsonl`: one document per non-blank line, compared line by line by value.
//! - `base64`: the decoded bytes, compared exactly.
//!
//! Output that is not valid JSON against a `json`/`jsonl` golden is its own failure reason.

#[cfg(test)]
#[path = "fixture_test.rs"]
mod fixture_test;

use super::normalize_stdout;
pub(super) use radix::module::driver::normalize_section_text;
use radix::module::driver::{SectionFormat, SectionStream, split_frontmatter};
use std::fs;
use std::io::{self, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;

/// Where one stream fixture comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Fixture {
    /// A file beside the case manifest (or a sidecar of a bare input), read at execution time.
    File(PathBuf),
    /// A stream section in the case's `.fab` input, read at load time.
    Section {
        /// Human label naming the file and section, e.g. `<input path>: +++ text stdout`.
        origin: String,
        /// How the payload compares and feeds.
        format: SectionFormat,
        /// Payload bytes: decoded for `base64`, the exact section text otherwise. Normalization
        /// happens at use, never here.
        bytes: Vec<u8>,
    },
}

impl From<PathBuf> for Fixture {
    fn from(path: PathBuf) -> Self {
        Self::File(path)
    }
}

impl Fixture {
    /// Name this fixture in a message: the file path, or the section's origin label.
    pub(super) fn describe(&self) -> String {
        match self {
            Self::File(path) => path.display().to_string(),
            Self::Section { origin, .. } => origin.clone(),
        }
    }

    /// Read the fixture as a golden. A file read can fail; a section is already in memory.
    pub(super) fn read(&self) -> io::Result<Golden> {
        match self {
            Self::File(path) => fs::read(path).map(|bytes| Golden {
                bytes,
                section: None,
            }),
            Self::Section { format, bytes, .. } => Ok(Golden {
                bytes: bytes.clone(),
                section: Some(*format),
            }),
        }
    }

    /// Open the fixture as a child's stdin stream.
    ///
    /// A file is streamed as-is, and so is a `base64` section's decoded bytes. A text, `json`
    /// or `jsonl` section is normalized first (LF endings, no trailing whitespace, no edge blank
    /// lines, exactly one final newline). Sections reach the child through an unnamed temporary
    /// file, so it sees a closed, finite stream.
    fn open_stdin(&self) -> io::Result<Stdio> {
        let (format, bytes) = match self {
            Self::File(path) => return fs::File::open(path).map(Stdio::from),
            Self::Section { format, bytes, .. } => (*format, bytes),
        };
        let fed = match format {
            SectionFormat::Base64 => bytes.clone(),
            SectionFormat::Text | SectionFormat::Json | SectionFormat::Jsonl => {
                normalize_section_stdin(&String::from_utf8_lossy(bytes)).into_bytes()
            }
        };
        let mut file = tempfile::tempfile()?;
        file.write_all(&fed)?;
        file.rewind()?;
        Ok(Stdio::from(file))
    }
}

/// A fixture's bytes plus the rule that compares them with real output.
#[derive(Debug)]
pub(super) struct Golden {
    /// Exact fixture bytes (decoded for a `base64` section).
    bytes: Vec<u8>,
    /// The section format the bytes came from; `None` for a file golden.
    section: Option<SectionFormat>,
}

impl Golden {
    /// The exact fixture bytes, for comparisons that are byte-exact regardless of origin.
    pub(super) fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Whether actual stdout matches; see [`Golden::stdout_mismatch`].
    pub(super) fn stdout_matches(&self, actual: &[u8]) -> bool {
        self.stdout_mismatch(actual).is_none()
    }

    /// Whether actual stderr matches; see [`Golden::stderr_mismatch`].
    pub(super) fn stderr_matches(&self, actual: &[u8]) -> bool {
        self.stderr_mismatch(actual).is_none()
    }

    /// Compare against actual stdout: a file golden goes through `normalize_stdout` (newline
    /// shape only), a section golden by its format. `None` is a match; otherwise the reason.
    pub(super) fn stdout_mismatch(&self, actual: &[u8]) -> Option<String> {
        match self.section {
            Some(format) => section_mismatch(format, &self.bytes, actual, "stdout"),
            None => (normalize_stdout(&self.bytes) != normalize_stdout(actual))
                .then(|| "stdout mismatch".to_owned()),
        }
    }

    /// Compare against actual stderr: a file golden is byte-exact, a section golden compares
    /// by its format. `None` is a match; otherwise the reason.
    pub(super) fn stderr_mismatch(&self, actual: &[u8]) -> Option<String> {
        match self.section {
            Some(format) => section_mismatch(format, &self.bytes, actual, "stderr"),
            None => (self.bytes != actual).then(|| "stderr mismatch".to_owned()),
        }
    }
}

/// Compare a section golden with actual output by the section's format; `None` is a match.
fn section_mismatch(
    format: SectionFormat,
    golden: &[u8],
    actual: &[u8],
    stream: &str,
) -> Option<String> {
    let text = String::from_utf8_lossy;
    let differs = match format {
        // EDGE: base64 payloads may be binary, so they compare before any UTF-8 conversion.
        SectionFormat::Base64 => golden != actual,
        SectionFormat::Text => {
            normalize_section_text(&text(golden)) != normalize_section_text(&text(actual))
        }
        SectionFormat::Json => match handroll::json::parse(&text(actual)) {
            Err(error) => return Some(format!("{stream} is not valid JSON: {error}")),
            // The golden was validated at load time.
            Ok(value) => handroll::json::parse(&text(golden)).ok() != Some(value),
        },
        SectionFormat::Jsonl => match handroll::json::parse_lines(&text(actual)) {
            Err((line, error)) => {
                return Some(format!("{stream} line {line} is not valid JSON: {error}"));
            }
            Ok(values) => handroll::json::parse_lines(&text(golden)).ok() != Some(values),
        },
    };
    differs.then(|| format!("{stream} mismatch"))
}

/// Stdin for a child: the fixture when there is one, otherwise a closed empty stream. Never the
/// harness's own stdin.
pub(super) fn stdin_stream(fixture: Option<&Fixture>) -> io::Result<Stdio> {
    fixture.map_or_else(|| Ok(Stdio::null()), Fixture::open_stdin)
}

/// Section text as fed to stdin: the normalized text with exactly one final newline, or nothing
/// at all when the section is blank.
pub(super) fn normalize_section_stdin(text: &str) -> String {
    let mut normalized = normalize_section_text(text);
    if !normalized.is_empty() {
        normalized.push('\n');
    }
    normalized
}

/// The streams a `.fab` input declares through its stream sections.
#[derive(Debug, Default)]
pub(super) struct InputSections {
    /// `+++ <format> stdin`, fed to the child.
    pub(super) stdin: Option<Fixture>,
    /// `+++ <format> stdout`, the stdout oracle.
    pub(super) stdout: Option<Fixture>,
    /// `+++ <format> stderr`, the stderr oracle.
    pub(super) stderr: Option<Fixture>,
}

/// Read the stream sections of `input` when it is an existing `.fab` file.
///
/// Anything else (a package directory, a missing file, another extension) declares no sections:
/// a missing unrooted input is reported later by the executor, as it always was.
///
/// # Errors
///
/// Returns a message naming the file when it cannot be read, its sections do not split, or a
/// `json`/`jsonl` oracle is not itself valid JSON.
pub(super) fn read_input_sections(input: &Path) -> Result<InputSections, String> {
    if !input.is_file() || input.extension().is_none_or(|ext| ext != "fab") {
        return Ok(InputSections::default());
    }
    let source = fs::read_to_string(input)
        .map_err(|error| format!("cannot read {}: {error}", input.display()))?;
    let split =
        split_frontmatter(&source).map_err(|error| format!("{}: {error}", input.display()))?;
    let mut sections = InputSections::default();
    for section in &split.sections {
        let slot = match section.stream {
            SectionStream::Stdin => &mut sections.stdin,
            SectionStream::Stdout => &mut sections.stdout,
            SectionStream::Stderr => &mut sections.stderr,
        };
        let origin = format!(
            "{}: +++ {} {}",
            input.display(),
            section.format.name(),
            section.stream.name()
        );
        check_json_golden(section.format, section.content, &origin)?;
        *slot = Some(Fixture::Section {
            origin,
            format: section.format,
            bytes: section.bytes(),
        });
    }
    Ok(sections)
}

/// A `json`/`jsonl` section must itself be valid JSON, or no output could ever match it.
fn check_json_golden(format: SectionFormat, content: &str, origin: &str) -> Result<(), String> {
    match format {
        SectionFormat::Json => handroll::json::parse(content)
            .map(drop)
            .map_err(|error| format!("{origin}: not valid JSON: {error}")),
        SectionFormat::Jsonl => handroll::json::parse_lines(content)
            .map(drop)
            .map_err(|(line, error)| format!("{origin}: line {line} is not valid JSON: {error}")),
        SectionFormat::Text | SectionFormat::Base64 => Ok(()),
    }
}
