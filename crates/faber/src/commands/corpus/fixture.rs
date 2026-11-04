//! Fixture sources for `faber corpus`: files beside a case manifest, or `text` sections that
//! travel inside the `.fab` input itself.
//!
//! A `Fixture` is where a stdin stream or a golden stream comes from. Keeping both origins behind
//! one type means the executors read, feed, and compare a fixture the same way whatever its
//! source, and only this module knows that a section is compared under the section whitespace
//! rule while a file keeps its historical comparison.
//!
//! Section whitespace rule (`normalize_section_text`), applied to both the golden and the actual
//! output when the golden came from a section: CRLF reads as LF, trailing spaces and tabs are
//! dropped from every line, blank lines at the start and end are dropped, and a final newline is
//! optional. Indentation, spacing inside a line, interior blank lines, and every non-whitespace
//! character stay significant; there is no Unicode normalization.

#[cfg(test)]
#[path = "fixture_test.rs"]
mod fixture_test;

use super::normalize_stdout;
use radix::module::driver::{TextSectionKind, split_frontmatter};
use std::fs;
use std::io::{self, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;

/// Where one stream fixture comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Fixture {
    /// A file beside the case manifest (or a sidecar of a bare input), read at execution time.
    File(PathBuf),
    /// The raw payload of a `text` section in the case's `.fab` input, read at load time.
    Section {
        /// Human label naming the file and section, e.g. `<input path>: +++ text stdout`.
        origin: String,
        /// Exact section payload; normalization happens at use, never here.
        text: String,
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
                section: false,
            }),
            Self::Section { text, .. } => Ok(Golden {
                bytes: text.clone().into_bytes(),
                section: true,
            }),
        }
    }

    /// Open the fixture as a child's stdin stream.
    ///
    /// A file is streamed as-is. A section is normalized first (LF endings, no trailing
    /// whitespace, no edge blank lines, exactly one final newline) and handed over through an
    /// unnamed temporary file, so the child sees a closed, finite stream.
    fn open_stdin(&self) -> io::Result<Stdio> {
        match self {
            Self::File(path) => fs::File::open(path).map(Stdio::from),
            Self::Section { text, .. } => {
                let mut file = tempfile::tempfile()?;
                file.write_all(normalize_section_stdin(text).as_bytes())?;
                file.rewind()?;
                Ok(Stdio::from(file))
            }
        }
    }
}

/// A fixture's bytes plus the rule that compares them with real output.
#[derive(Debug)]
pub(super) struct Golden {
    /// Exact fixture bytes.
    bytes: Vec<u8>,
    /// Whether the bytes came from a section and so compare under the section whitespace rule.
    section: bool,
}

impl Golden {
    /// The exact fixture bytes, for comparisons that are byte-exact regardless of origin.
    pub(super) fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Compare against actual stdout: a file golden goes through `normalize_stdout` (newline
    /// shape only), a section golden through `normalize_section_text` on both sides.
    pub(super) fn stdout_matches(&self, actual: &[u8]) -> bool {
        if self.section {
            self.section_matches(actual)
        } else {
            normalize_stdout(&self.bytes) == normalize_stdout(actual)
        }
    }

    /// Compare against actual stderr: a file golden is byte-exact, a section golden goes
    /// through `normalize_section_text` on both sides.
    pub(super) fn stderr_matches(&self, actual: &[u8]) -> bool {
        if self.section {
            self.section_matches(actual)
        } else {
            self.bytes == actual
        }
    }

    /// Section comparison shared by both streams.
    fn section_matches(&self, actual: &[u8]) -> bool {
        normalize_section_text(&String::from_utf8_lossy(&self.bytes))
            == normalize_section_text(&String::from_utf8_lossy(actual))
    }
}

/// Stdin for a child: the fixture when there is one, otherwise a closed empty stream. Never the
/// harness's own stdin.
pub(super) fn stdin_stream(fixture: Option<&Fixture>) -> io::Result<Stdio> {
    fixture.map_or_else(|| Ok(Stdio::null()), Fixture::open_stdin)
}

/// Apply the section whitespace rule: CRLF as LF, no trailing spaces or tabs per line, no blank
/// lines at either edge, and no final newline. Interior structure is untouched.
pub(super) fn normalize_section_text(text: &str) -> String {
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

/// Section text as fed to stdin: the normalized text with exactly one final newline, or nothing
/// at all when the section is blank.
pub(super) fn normalize_section_stdin(text: &str) -> String {
    let mut normalized = normalize_section_text(text);
    if !normalized.is_empty() {
        normalized.push('\n');
    }
    normalized
}

/// The streams a `.fab` input declares through its `text` sections.
#[derive(Debug, Default)]
pub(super) struct InputSections {
    /// `+++ text stdin`, fed to the child.
    pub(super) stdin: Option<Fixture>,
    /// `+++ text stdout`, the stdout oracle.
    pub(super) stdout: Option<Fixture>,
    /// `+++ text stderr`, the stderr oracle.
    pub(super) stderr: Option<Fixture>,
}

/// Read the `text` sections of `input` when it is an existing `.fab` file.
///
/// Anything else (a package directory, a missing file, another extension) declares no sections:
/// a missing unrooted input is reported later by the executor, as it always was.
///
/// # Errors
///
/// Returns a message naming the file when it cannot be read or its sections do not split.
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
        let (slot, name) = match section.kind {
            TextSectionKind::Stdin => (&mut sections.stdin, "stdin"),
            TextSectionKind::Stdout => (&mut sections.stdout, "stdout"),
            TextSectionKind::Stderr => (&mut sections.stderr, "stderr"),
        };
        *slot = Some(Fixture::Section {
            origin: format!("{}: +++ text {name}", input.display()),
            text: section.content.to_owned(),
        });
    }
    Ok(sections)
}
