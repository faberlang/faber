//! Fixtures for `faber corpus`: the stream sections that travel inside a case's own `.fab` input.
//!
//! A `Fixture` is where a stdin stream or a golden stream comes from. Every expectation of a case
//! lives in its input file, so a fixture is always one section of that file, read at load time.
//! A stream the file has no section for is not fed or not compared.
//!
//! A present-but-empty `text` section is an oracle, not an absence (operator decision 2026-11-04):
//! it expects the stream to be exactly empty at run — empty *after* the section whitespace rule
//! below, so output that is nothing but trailing spaces and tabs, blank lines and line endings
//! still passes, while any visible character fails. A missing section stays unchecked.
//!
//! A section golden compares by its format, the same way on both sides:
//! - `text`: the section whitespace rule (`normalize_section_text`): CRLF reads as LF, trailing
//!   spaces and tabs, edge blank lines and the final newline are ignored; indentation, interior
//!   spacing, interior blank lines and every other character count. No Unicode normalization.
//!   An empty golden means the normalized actual output must be the empty string.
//! - `json`: one document, compared by value (`handroll::json`): key order and whitespace are
//!   ignored, arrays keep their order, numbers compare by exact decimal value.
//! - `jsonl`: one document per non-blank line, compared line by line by value.
//! - `base64`: the decoded bytes, compared exactly.
//!
//! Output that is not valid JSON against a `json`/`jsonl` golden is its own failure reason.

#[cfg(test)]
#[path = "fixture_test.rs"]
mod fixture_test;

pub(super) use radix::module::driver::normalize_section_text;
use radix::module::driver::{SectionFormat, SectionStream, split_frontmatter};
use std::fs;
use std::io::{self, Seek, Write};
use std::path::Path;
use std::process::Stdio;

/// One stream section of a case's `.fab` input.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Fixture {
    /// Human label naming the file and section, e.g. `<input path>: +++ text stdout`.
    pub(super) origin: String,
    /// How the payload compares and feeds.
    #[serde(with = "fixture_format")]
    pub(super) format: SectionFormat,
    /// Payload bytes: decoded for `base64`, the exact section text otherwise. Normalization
    /// happens at use, never here.
    pub(super) bytes: Vec<u8>,
}

impl Fixture {
    /// A `text` section holding `text`, for tests that build cases without an input file.
    #[cfg(test)]
    pub(super) fn text(text: &str) -> Self {
        Self {
            origin: "test: +++ text".to_owned(),
            format: SectionFormat::Text,
            bytes: text.as_bytes().to_vec(),
        }
    }

    /// The section as a golden to compare real output against.
    pub(super) fn read(&self) -> Golden {
        Golden {
            bytes: self.bytes.clone(),
            section: self.format,
        }
    }

    /// Open the fixture as a child's stdin stream.
    ///
    /// A `base64` section's decoded bytes are fed as-is. A text, `json` or `jsonl` section is
    /// normalized first (LF endings, no trailing whitespace, no edge blank lines, exactly one
    /// final newline). The bytes reach the child through an unnamed temporary file, so it sees a
    /// closed, finite stream.
    fn open_stdin(&self) -> io::Result<Stdio> {
        let fed = match self.format {
            SectionFormat::Base64 => self.bytes.clone(),
            SectionFormat::Text | SectionFormat::Json | SectionFormat::Jsonl => {
                normalize_section_stdin(&String::from_utf8_lossy(&self.bytes)).into_bytes()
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
    /// The section format the bytes came from.
    section: SectionFormat,
}

impl Golden {
    /// Whether actual stdout matches; see [`Golden::stdout_mismatch`].
    #[cfg(any(test, feature = "corpus-rust"))]
    pub(super) fn stdout_matches(&self, actual: &[u8]) -> bool {
        self.stdout_mismatch(actual).is_none()
    }

    /// Whether actual stderr matches; see [`Golden::stderr_mismatch`].
    pub(super) fn stderr_matches(&self, actual: &[u8]) -> bool {
        self.stderr_mismatch(actual).is_none()
    }

    /// Compare against actual stdout by the section's format. `None` is a match; otherwise the
    /// reason.
    pub(super) fn stdout_mismatch(&self, actual: &[u8]) -> Option<String> {
        section_mismatch(self.section, &self.bytes, actual, "stdout")
    }

    /// Compare against actual stderr by the section's format. `None` is a match; otherwise the
    /// reason.
    pub(super) fn stderr_mismatch(&self, actual: &[u8]) -> Option<String> {
        section_mismatch(self.section, &self.bytes, actual, "stderr")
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

/// The streams a `.fab` input declares through its stream sections, and its raw file header.
#[derive(Clone, Debug, Default)]
pub(super) struct InputSections {
    /// `+++ <format> stdin`, fed to the child.
    pub(super) stdin: Option<Fixture>,
    /// `+++ <format> stdout`, the stdout oracle.
    pub(super) stdout: Option<Fixture>,
    /// `+++ <format> stderr`, the stderr oracle.
    pub(super) stderr: Option<Fixture>,
    /// The file's TOML header text (`+++ toml`, or the legacy pair), unparsed: only a
    /// single-file case reads it, for its `[case]` table.
    pub(super) header: Option<String>,
    /// The file has a `+++ faber test` section, which `faber test` runs on the runner lane.
    pub(super) has_tests: bool,
    /// The file's only Faber section is its test section: there is no program to run.
    pub(super) test_only: bool,
}

/// Read the stream sections and header of `input` when it is an existing `.fab` file.
///
/// Anything else (a package directory, a missing file, another extension) declares nothing:
/// a missing unrooted input is reported later by the executor, as it always was. For a package,
/// the caller passes the package's entry unit.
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
    let mut sections = InputSections {
        header: split.frontmatter_text.map(str::to_owned),
        has_tests: split.test.is_some(),
        test_only: split.is_test_only(),
        ..InputSections::default()
    };
    for section in &split.stream_sections() {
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
        *slot = Some(Fixture {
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

mod fixture_format {
    use radix::module::driver::SectionFormat;
    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(
        value: &SectionFormat,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(value.name())
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<SectionFormat, D::Error> {
        match String::deserialize(deserializer)?.as_str() {
            "text" => Ok(SectionFormat::Text),
            "json" => Ok(SectionFormat::Json),
            "jsonl" => Ok(SectionFormat::Jsonl),
            "base64" => Ok(SectionFormat::Base64),
            _ => Err(serde::de::Error::custom("invalid fixture format")),
        }
    }
}
