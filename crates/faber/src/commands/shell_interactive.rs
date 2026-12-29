//! Interactive paste-first TTY sandbox for bare `fsh` / `faber shell`.
//!
//! Designed for humans pasting LLM-generated Faber snippets (which contain Unicode glyphs that are
//! awkward to type by hand). Supports terminal bracketed paste (`\x1b[?2004h`), manual `:paste`
//! multi-line fallback for dumb terminals, automatic markdown fence stripping, snippet shape
//! classification (raw program, wrapped statements, or test-only), isolated per-paste child-process
//! execution on the Cranelift JIT, and plain-ASCII meta-commands (`:rerun`, `:save`, `:test`,
//! `:locale`, `:paste`, `:help`, `:quit`).

#![cfg_attr(not(unix), allow(dead_code))]

use faber_cli::package;
#[cfg(all(feature = "run", feature = "mir-clif"))]
use faber_cli::package::DeviceChoice;
use radix::module::driver::split_frontmatter;
use std::collections::VecDeque;
#[cfg(all(feature = "run", feature = "mir-clif"))]
use std::io::BufRead;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

#[cfg(all(feature = "run", feature = "mir-clif"))]
use super::shell::{ShellRequest, is_fsh_program_name};

/// Escape sequence to enable terminal bracketed paste mode.
pub(crate) const BRACKETED_PASTE_ENABLE: &[u8] = b"\x1b[?2004h";
/// Escape sequence to disable terminal bracketed paste mode.
pub(crate) const BRACKETED_PASTE_DISABLE: &[u8] = b"\x1b[?2004l";
/// Escape sequence emitted by terminals at the start of a bracketed paste.
pub(crate) const PASTE_START: &[u8] = b"\x1b[200~";
/// Escape sequence emitted by terminals at the end of a bracketed paste.
pub(crate) const PASTE_END: &[u8] = b"\x1b[201~";

/// How a pasted or entered snippet should be executed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PasteMode {
    /// Execute verbatim as a complete Faber program (`-e -`).
    Raw,
    /// Wrap bare statements in the active locale's entry keyword (`-c -`).
    Wrap,
    /// Test-only snippet (contains tests and no entry block): run via `faber test`.
    TestOnly,
}

/// Plain-ASCII meta-command typed at the interactive prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MetaCommand {
    /// Print interactive command help.
    Help,
    /// Exit the interactive sandbox.
    Quit,
    /// Re-run the last pasted snippet with optional forwarded arguments.
    Rerun(Vec<String>),
    /// Save the last pasted snippet to a file path (`chmod +x` if starting with `#!`).
    Save(PathBuf),
    /// Run `faber test` on the last pasted snippet.
    Test,
    /// Print the active default reader locale.
    LocaleShow,
    /// Switch the active default reader locale for unmarked pastes.
    LocaleSet(String),
    /// Enter manual multi-line paste mode (`:run` or Ctrl-D to finish).
    PasteStart,
    /// Missing required argument for a known command.
    UsageError(String),
    /// Unrecognized `:command`.
    Unknown(String),
}

/// Terminal input event produced by [`PasteDecoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InputEvent {
    /// Atomic bracketed paste payload with normalized `\n` line endings.
    Paste(String),
    /// Single interactively typed line (without trailing newline).
    Line(String),
    /// Ctrl-C pressed.
    Interrupt,
    /// End of input (Ctrl-D on an empty line or closed stream).
    Eof,
}

/// Outcome of processing one [`InputEvent`] inside [`InteractiveSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SessionStep {
    /// Keep prompting for the next event.
    Continue,
    /// Exit the interactive loop cleanly.
    Exit,
}

/// Execution seam for running pasted snippets and `:test` in an isolated child process.
pub(crate) trait SnippetRunner {
    /// Execute `source` with the given `mode`, optional reader `locale_override`, and script `args`.
    ///
    /// # Errors
    ///
    /// Returns a human-readable error if the child process cannot be spawned or fed stdin.
    fn run_snippet(
        &mut self,
        source: &str,
        mode: PasteMode,
        locale_override: Option<&str>,
        args: &[String],
    ) -> Result<i32, String>;

    /// Execute `faber test` against a staged temporary copy of `source`.
    ///
    /// # Errors
    ///
    /// Returns a human-readable error if staging or spawning `faber test` fails.
    fn run_test(&mut self, source: &str) -> Result<i32, String>;
}

/// Strip outer markdown code fences (```` ```faber ... ``` ```` or ```` ``` ... ``` ````) if
/// present, preserving interior indentation and newlines.
pub(crate) fn strip_markdown_fences(raw: &str) -> String {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let lines: Vec<&str> = normalized.split('\n').collect();

    let Some(first_non_empty) = lines.iter().position(|line| !line.trim().is_empty()) else {
        return String::new();
    };
    let Some(last_non_empty) = lines.iter().rposition(|line| !line.trim().is_empty()) else {
        return String::new();
    };

    let first_trimmed = lines[first_non_empty].trim();
    let last_trimmed = lines[last_non_empty].trim();

    if first_non_empty < last_non_empty
        && let Some(fence_len) = opening_fence_backtick_count(first_trimmed)
        && is_closing_fence(last_trimmed, fence_len)
    {
        let body = &lines[first_non_empty + 1..last_non_empty];
        if body.is_empty() {
            return String::new();
        }
        let mut out = body.join("\n");
        out.push('\n');
        return out;
    }

    let slice = &lines[first_non_empty..=last_non_empty];
    let mut out = slice.join("\n");
    out.push('\n');
    out
}

fn opening_fence_backtick_count(line: &str) -> Option<usize> {
    let ticks = line.bytes().take_while(|&b| b == b'`').count();
    if ticks < 3 {
        return None;
    }
    let info = line[ticks..].trim();
    // Markdown fenced-code info strings cannot contain backticks.
    if info.contains('`') {
        return None;
    }
    Some(ticks)
}

fn is_closing_fence(line: &str, min_ticks: usize) -> bool {
    let ticks = line.bytes().take_while(|&b| b == b'`').count();
    ticks >= min_ticks && line[ticks..].trim().is_empty()
}

/// Whether `source` carries a frontmatter header that explicitly sets `locale = ...`.
pub(crate) fn snippet_declares_frontmatter_locale(source: &str) -> bool {
    let Ok(parts) = split_frontmatter(source) else {
        return false;
    };
    let Some(header) = parts.frontmatter_text else {
        return false;
    };
    let Ok(table) = toml::from_str::<toml::Table>(header) else {
        return false;
    };
    table
        .get("locale")
        .and_then(toml::Value::as_str)
        .is_some_and(|value| !value.trim().is_empty())
}

/// Extract the frontmatter `locale` value if present and valid.
fn frontmatter_locale(source: &str) -> Option<String> {
    let parts = split_frontmatter(source).ok()?;
    let header = parts.frontmatter_text?;
    let table = toml::from_str::<toml::Table>(header).ok()?;
    table
        .get("locale")
        .and_then(toml::Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

/// Classify a cleaned snippet into raw program execution, statement wrapping, or test-only run.
pub(crate) fn classify_snippet(source: &str, active_locale: &str) -> PasteMode {
    let trimmed_start = source.trim_start();
    if trimmed_start.is_empty() {
        return PasteMode::Wrap;
    }

    let effective_locale = frontmatter_locale(source);
    let lookup_locale = effective_locale.as_deref().unwrap_or(active_locale);
    let keywords = LocaleTopLevelKeywords::for_locale(lookup_locale);

    // Check section-structured files (including optional line-1 `#!` shebang) via the compiler's
    // own frontmatter splitter.
    let (body_to_scan, has_test_section, has_header_or_shebang) = match split_frontmatter(source) {
        Ok(parts) => {
            let has_structure = parts.frontmatter_text.is_some()
                || parts.test.is_some()
                || !parts.sections.is_empty()
                || parts.shebang.is_some();
            (parts.body, parts.test.is_some(), has_structure)
        }
        Err(_) => {
            let has_prefix = trimmed_start.starts_with("#!") || trimmed_start.starts_with("+++");
            (source, false, has_prefix)
        }
    };

    let scan = scan_top_level(body_to_scan, &keywords);

    if has_test_section {
        return if scan.has_entry {
            PasteMode::Raw
        } else {
            PasteMode::TestOnly
        };
    }

    if scan.has_entry {
        return PasteMode::Raw;
    }

    if scan.has_test_decl {
        return PasteMode::TestOnly;
    }

    if has_header_or_shebang || scan.has_top_level_decl {
        return PasteMode::Raw;
    }

    PasteMode::Wrap
}

/// Prepare a snippet for `faber test`, injecting the active session locale when it is non-default
/// and the snippet does not already declare `locale = ...` in frontmatter (including structured
/// snippets that carry `+++ faber` / `+++ faber test` or a locale-less `+++ toml` header).
pub(crate) fn prepare_test_source(source: &str, active_locale: &str) -> String {
    if active_locale == package::DEFAULT_CODE_LOCALE || snippet_declares_frontmatter_locale(source)
    {
        return source.to_owned();
    }
    let locale_line = format!("locale = \"{active_locale}\"\n");
    let (shebang, rest) = if source.starts_with("#!") {
        match source.find('\n') {
            Some(idx) => (&source[..=idx], &source[idx + 1..]),
            None => return source.to_owned(),
        }
    } else {
        ("", source)
    };

    if let Some(after_toml) = rest.strip_prefix("+++ toml\n") {
        return format!("{shebang}+++ toml\n{locale_line}{after_toml}");
    }
    if let Some(after_toml) = rest.strip_prefix("+++ toml\r\n") {
        return format!("{shebang}+++ toml\r\n{locale_line}{after_toml}");
    }
    if let Some(after_bare) = rest.strip_prefix("+++\n") {
        return format!("{shebang}+++\n{locale_line}{after_bare}");
    }
    if let Some(after_bare) = rest.strip_prefix("+++\r\n") {
        return format!("{shebang}+++\r\n{locale_line}{after_bare}");
    }
    if rest.starts_with("+++") {
        return format!("{shebang}+++ toml\n{locale_line}\n{rest}");
    }
    format!("{shebang}+++ toml\n{locale_line}\n+++ faber\n{rest}")
}

struct LocaleTopLevelKeywords {
    entry: String,
    decls: Vec<String>,
    tests: Vec<String>,
}

impl LocaleTopLevelKeywords {
    fn for_locale(locale: &str) -> Self {
        let pack = package::embedded_conversion_locale_pack(locale)
            .or_else(|_| package::embedded_conversion_locale_pack(package::DEFAULT_CODE_LOCALE));
        let Ok(pack) = pack else {
            return Self {
                entry: "main".to_owned(),
                decls: vec![
                    "import".to_owned(),
                    "fn".to_owned(),
                    "kernel".to_owned(),
                    "class".to_owned(),
                    "interface".to_owned(),
                    "enum".to_owned(),
                    "union".to_owned(),
                    "type".to_owned(),
                ],
                tests: vec!["test".to_owned(), "describe".to_owned()],
            };
        };

        use radix::module::lexer::KeywordId;
        let kw = |id: KeywordId| -> Option<String> {
            pack.keywords
                .get(id.canonical_key())
                .map(|binding| binding.canonical.clone())
        };

        let entry =
            kw(KeywordId::Incipit).unwrap_or_else(|| KeywordId::Incipit.canonical_key().to_owned());
        let decl_ids = [
            KeywordId::Importa,
            KeywordId::Functio,
            KeywordId::Nucleum,
            KeywordId::Genus,
            KeywordId::Implendum,
            KeywordId::Ordo,
            KeywordId::Discretio,
            KeywordId::Typus,
            KeywordId::Schema,
            KeywordId::Regio,
        ];
        let decls = decl_ids.iter().filter_map(|&id| kw(id)).collect();
        let tests = [KeywordId::Proba, KeywordId::Probandum]
            .iter()
            .filter_map(|&id| kw(id))
            .collect();

        Self {
            entry,
            decls,
            tests,
        }
    }
}

struct TopLevelScan {
    has_entry: bool,
    has_top_level_decl: bool,
    has_test_decl: bool,
}

fn scan_top_level(body: &str, keywords: &LocaleTopLevelKeywords) -> TopLevelScan {
    let mut scan = TopLevelScan {
        has_entry: false,
        has_top_level_decl: false,
        has_test_decl: false,
    };
    let mut brace_depth: usize = 0;

    for raw_line in body.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") {
            continue;
        }

        if brace_depth == 0 {
            if trimmed.starts_with('@') {
                scan.has_top_level_decl = true;
            } else if let Some(word) = first_identifier_word(trimmed) {
                if word == keywords.entry {
                    scan.has_entry = true;
                } else if keywords.tests.iter().any(|kw| kw == word) {
                    scan.has_test_decl = true;
                } else if keywords.decls.iter().any(|kw| kw == word) {
                    scan.has_top_level_decl = true;
                }
            }
        }

        update_brace_depth(trimmed, &mut brace_depth);
    }

    scan
}

pub(crate) fn first_identifier_word(line: &str) -> Option<&str> {
    let end = line
        .char_indices()
        .find(|&(_, ch)| ch.is_whitespace() || matches!(ch, '{' | '(' | '<' | '[' | ':' | ';'))
        .map_or(line.len(), |(idx, _)| idx);
    if end == 0 { None } else { Some(&line[..end]) }
}

fn update_brace_depth(line: &str, depth: &mut usize) {
    let mut in_string = false;
    let mut in_guillemet = false;
    let mut escaped = false;

    for ch in line.chars() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        if in_guillemet {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '»' {
                in_guillemet = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '«' => in_guillemet = true,
            '#' => break,
            '{' => *depth = depth.saturating_add(1),
            '}' => *depth = depth.saturating_sub(1),
            _ => {}
        }
    }
}

/// Split command arguments supporting simple `'...'` and `"..."` quoting for `:rerun` and `:save`.
pub(crate) fn split_shell_words(input: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut escaped = false;

    for ch in input.chars() {
        if escaped {
            current.push(ch);
            in_token = true;
            escaped = false;
            continue;
        }
        if let Some(q) = quote {
            if q == '"' && ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            } else {
                current.push(ch);
            }
            continue;
        }
        match ch {
            '\\' => {
                escaped = true;
                in_token = true;
            }
            '\'' | '"' => {
                quote = Some(ch);
                in_token = true;
            }
            c if c.is_whitespace() => {
                if in_token {
                    words.push(std::mem::take(&mut current));
                    in_token = false;
                }
            }
            other => {
                current.push(other);
                in_token = true;
            }
        }
    }
    if in_token {
        words.push(current);
    }
    words
}

/// Parse a `:`-prefixed meta-command line; returns `None` for ordinary Faber input.
pub(crate) fn parse_meta_command(line: &str) -> Option<MetaCommand> {
    let trimmed = line.trim();
    let body = trimmed.strip_prefix(':')?;
    let (cmd, rest) = match body.find(char::is_whitespace) {
        Some(idx) => (&body[..idx], body[idx..].trim()),
        None => (body, ""),
    };

    Some(match cmd {
        "help" | "h" | "?" => MetaCommand::Help,
        "quit" | "q" | "exit" => MetaCommand::Quit,
        "rerun" | "r" => MetaCommand::Rerun(split_shell_words(rest)),
        "save" | "s" => {
            let mut words = split_shell_words(rest);
            if words.is_empty() {
                MetaCommand::UsageError("usage: :save <path>".to_owned())
            } else if words.len() > 1 {
                MetaCommand::UsageError(
                    "usage: :save <path> (quote paths containing spaces)".to_owned(),
                )
            } else {
                MetaCommand::Save(PathBuf::from(words.remove(0)))
            }
        }
        "test" | "t" => MetaCommand::Test,
        "locale" | "l" => {
            if rest.is_empty() {
                MetaCommand::LocaleShow
            } else {
                let mut words = split_shell_words(rest);
                if words.len() == 1 {
                    MetaCommand::LocaleSet(words.remove(0))
                } else {
                    MetaCommand::UsageError("usage: :locale [LOCALE]".to_owned())
                }
            }
        }
        "paste" | "p" => MetaCommand::PasteStart,
        other => MetaCommand::Unknown(other.to_owned()),
    })
}

/// Streaming byte decoder that handles terminal bracketed paste sequences (`\x1b[200~` ..
/// `\x1b[201~`) as well as interactively typed ASCII lines and UTF-8 text.
#[derive(Debug, Default)]
pub(crate) struct PasteDecoder {
    pending: VecDeque<u8>,
    state: DecoderState,
    line: Vec<u8>,
    skip_next_lf: bool,
    eof_reached: bool,
}

#[derive(Debug, Default)]
enum DecoderState {
    #[default]
    Normal,
    Escape(Vec<u8>),
    SkipCsi,
    InPaste {
        data: Vec<u8>,
        tail: Vec<u8>,
    },
}

impl PasteDecoder {
    /// Construct a fresh decoder.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Read the next [`InputEvent`] from `input`, optionally echoing typed characters to `echo`.
    ///
    /// # Errors
    ///
    /// Propagates underlying I/O errors from `input` (except `Interrupted`, which is retried).
    pub(crate) fn read_event(
        &mut self,
        input: &mut dyn Read,
        mut echo: Option<&mut dyn Write>,
    ) -> io::Result<InputEvent> {
        loop {
            let Some(byte) = self.next_byte(input)? else {
                return Ok(self.finish_on_eof());
            };
            if let Some(event) = self.feed_byte(byte, &mut echo) {
                return Ok(event);
            }
        }
    }

    fn next_byte(&mut self, input: &mut dyn Read) -> io::Result<Option<u8>> {
        if let Some(byte) = self.pending.pop_front() {
            return Ok(Some(byte));
        }
        if self.eof_reached {
            return Ok(None);
        }
        let mut buf = [0_u8; 256];
        loop {
            match input.read(&mut buf) {
                Ok(0) => {
                    self.eof_reached = true;
                    return Ok(None);
                }
                Ok(count) => {
                    self.pending.extend(&buf[..count]);
                    return Ok(self.pending.pop_front());
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) => return Err(err),
            }
        }
    }

    fn finish_on_eof(&mut self) -> InputEvent {
        let state = std::mem::take(&mut self.state);
        match state {
            DecoderState::InPaste { mut data, tail } => {
                data.extend_from_slice(&tail);
                if !data.is_empty() {
                    return InputEvent::Paste(normalize_paste_bytes(&data));
                }
            }
            DecoderState::Normal | DecoderState::Escape(_) | DecoderState::SkipCsi => {
                if !self.line.is_empty() {
                    let bytes = std::mem::take(&mut self.line);
                    return InputEvent::Line(String::from_utf8_lossy(&bytes).into_owned());
                }
            }
        }
        InputEvent::Eof
    }

    fn feed_byte(&mut self, byte: u8, echo: &mut Option<&mut dyn Write>) -> Option<InputEvent> {
        if self.skip_next_lf {
            self.skip_next_lf = false;
            if byte == b'\n' {
                return None;
            }
        }

        let state = std::mem::take(&mut self.state);
        match state {
            DecoderState::Normal => self.feed_normal(byte, echo),
            DecoderState::Escape(mut seq) => {
                seq.push(byte);
                if seq == PASTE_START {
                    let data = std::mem::take(&mut self.line);
                    self.state = DecoderState::InPaste {
                        data,
                        tail: Vec::new(),
                    };
                } else if PASTE_START.starts_with(&seq) {
                    self.state = DecoderState::Escape(seq);
                } else if seq.len() == 2 && seq[1] == b'[' {
                    self.state = DecoderState::SkipCsi;
                } else if seq.len() > 2 && seq[1] == b'[' && !(0x40..=0x7e).contains(&byte) {
                    self.state = DecoderState::SkipCsi;
                } else {
                    self.state = DecoderState::Normal;
                }
                None
            }
            DecoderState::SkipCsi => {
                if !(0x40..=0x7e).contains(&byte) {
                    self.state = DecoderState::SkipCsi;
                }
                None
            }
            DecoderState::InPaste { mut data, mut tail } => {
                if tail.is_empty() && byte != 0x1b {
                    data.push(byte);
                    self.state = DecoderState::InPaste { data, tail };
                    return None;
                }
                tail.push(byte);
                if tail == PASTE_END {
                    return Some(InputEvent::Paste(normalize_paste_bytes(&data)));
                }
                if PASTE_END.starts_with(&tail) {
                    self.state = DecoderState::InPaste { data, tail };
                    return None;
                }
                // `tail` diverged from PASTE_END; flush prefix into `data`, keeping a trailing
                // ESC if the diverging byte itself started a new escape sequence.
                if byte == 0x1b {
                    data.extend_from_slice(&tail[..tail.len() - 1]);
                    tail.clear();
                    tail.push(0x1b);
                } else {
                    data.extend_from_slice(&tail);
                    tail.clear();
                }
                self.state = DecoderState::InPaste { data, tail };
                None
            }
        }
    }

    fn feed_normal(&mut self, byte: u8, echo: &mut Option<&mut dyn Write>) -> Option<InputEvent> {
        match byte {
            0x03 => {
                self.line.clear();
                if let Some(out) = echo.as_deref_mut() {
                    write_best_effort(out, b"^C\n");
                }
                Some(InputEvent::Interrupt)
            }
            0x04 => {
                if self.line.is_empty() {
                    if let Some(out) = echo.as_deref_mut() {
                        write_best_effort(out, b"\n");
                    }
                    Some(InputEvent::Eof)
                } else {
                    None
                }
            }
            b'\r' | b'\n' => {
                if byte == b'\r' {
                    self.skip_next_lf = true;
                }
                if let Some(out) = echo.as_deref_mut() {
                    write_best_effort(out, b"\n");
                }
                let bytes = std::mem::take(&mut self.line);
                Some(InputEvent::Line(
                    String::from_utf8_lossy(&bytes).into_owned(),
                ))
            }
            0x7f | 0x08 => {
                if pop_utf8_char(&mut self.line)
                    && let Some(out) = echo.as_deref_mut()
                {
                    write_best_effort(out, b"\x08 \x08");
                }
                None
            }
            0x1b => {
                self.state = DecoderState::Escape(vec![0x1b]);
                None
            }
            b'\t' | 0x20..=0x7e | 0x80..=0xff => {
                self.line.push(byte);
                if let Some(out) = echo.as_deref_mut() {
                    write_best_effort(out, &[byte]);
                }
                None
            }
            _ => None,
        }
    }
}

fn normalize_paste_bytes(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    text.replace("\r\n", "\n").replace('\r', "\n")
}

fn pop_utf8_char(buf: &mut Vec<u8>) -> bool {
    if buf.is_empty() {
        return false;
    }
    while let Some(byte) = buf.pop() {
        // UTF-8 continuation bytes have top bits `10xxxxxx`.
        if (byte & 0b1100_0000) != 0b1000_0000 {
            break;
        }
    }
    true
}

fn write_best_effort(out: &mut dyn Write, bytes: &[u8]) {
    if out.write_all(bytes).is_ok() {
        drop(out.flush());
    }
}

/// Interactive paste-first session state machine.
pub(crate) struct InteractiveSession {
    program: String,
    locale: String,
    last_snippet: Option<String>,
    last_mode: PasteMode,
    in_manual_paste: bool,
    manual_paste_lines: Vec<String>,
}

impl InteractiveSession {
    /// Create a new interactive session with the given program label and initial locale.
    pub(crate) fn new(program: impl Into<String>, locale: impl Into<String>) -> Self {
        Self {
            program: program.into(),
            locale: locale.into(),
            last_snippet: None,
            last_mode: PasteMode::Wrap,
            in_manual_paste: false,
            manual_paste_lines: Vec::new(),
        }
    }

    /// Active default reader locale for unmarked pastes.
    #[cfg(test)]
    pub(crate) fn locale(&self) -> &str {
        &self.locale
    }

    /// Last captured snippet, if any.
    #[cfg(test)]
    pub(crate) fn last_snippet(&self) -> Option<&str> {
        self.last_snippet.as_deref()
    }

    /// Print the opening one-line banner.
    pub(crate) fn write_banner(&self, out: &mut dyn Write) {
        let line = format!(
            "{} {} (locale: {}) — paste a Faber snippet to run, or type :help\n",
            self.program,
            env!("FABER_DISPLAY_VERSION"),
            self.locale
        );
        write_best_effort(out, line.as_bytes());
    }

    /// Render the active prompt string.
    pub(crate) fn prompt(&self) -> String {
        if self.in_manual_paste {
            "...> ".to_owned()
        } else if self.locale == package::DEFAULT_CODE_LOCALE {
            format!("{}> ", self.program)
        } else {
            format!("{}[{}]> ", self.program, self.locale)
        }
    }

    /// Process one [`InputEvent`], invoking `runner` when a snippet or `:test` should execute.
    pub(crate) fn handle_event(
        &mut self,
        event: InputEvent,
        out: &mut dyn Write,
        err: &mut dyn Write,
        runner: &mut dyn SnippetRunner,
    ) -> SessionStep {
        if self.in_manual_paste {
            return self.handle_manual_paste_event(event, out, err, runner);
        }

        match event {
            InputEvent::Eof => SessionStep::Exit,
            InputEvent::Interrupt => SessionStep::Continue,
            InputEvent::Paste(raw) => {
                let cleaned = strip_markdown_fences(&raw);
                if cleaned.trim().is_empty() {
                    return SessionStep::Continue;
                }
                let line_count = cleaned.lines().count();
                let noun = if line_count == 1 { "line" } else { "lines" };
                write_best_effort(out, format!("[pasted {line_count} {noun}]\n").as_bytes());
                self.run_captured_snippet(cleaned, &[], err, runner);
                SessionStep::Continue
            }
            InputEvent::Line(line) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    return SessionStep::Continue;
                }
                if let Some(command) = parse_meta_command(trimmed) {
                    return self.handle_meta_command(command, out, err, runner);
                }
                let cleaned = strip_markdown_fences(&line);
                if !cleaned.trim().is_empty() {
                    self.run_captured_snippet(cleaned, &[], err, runner);
                }
                SessionStep::Continue
            }
        }
    }

    fn handle_manual_paste_event(
        &mut self,
        event: InputEvent,
        out: &mut dyn Write,
        err: &mut dyn Write,
        runner: &mut dyn SnippetRunner,
    ) -> SessionStep {
        match event {
            InputEvent::Interrupt => {
                self.in_manual_paste = false;
                self.manual_paste_lines.clear();
                write_best_effort(out, b"[paste cancelled]\n");
                SessionStep::Continue
            }
            InputEvent::Eof => {
                self.in_manual_paste = false;
                let joined = std::mem::take(&mut self.manual_paste_lines).join("\n");
                let cleaned = strip_markdown_fences(&joined);
                if !cleaned.trim().is_empty() {
                    self.run_captured_snippet(cleaned, &[], err, runner);
                }
                SessionStep::Continue
            }
            InputEvent::Paste(raw) => {
                let line_count = raw.lines().count().max(1);
                let noun = if line_count == 1 { "line" } else { "lines" };
                write_best_effort(out, format!("[pasted {line_count} {noun}]\n").as_bytes());
                self.manual_paste_lines.push(raw);
                SessionStep::Continue
            }
            InputEvent::Line(line) => match line.trim() {
                ":run" => {
                    self.in_manual_paste = false;
                    let joined = std::mem::take(&mut self.manual_paste_lines).join("\n");
                    let cleaned = strip_markdown_fences(&joined);
                    if cleaned.trim().is_empty() {
                        write_best_effort(out, b"[empty paste]\n");
                    } else {
                        self.run_captured_snippet(cleaned, &[], err, runner);
                    }
                    SessionStep::Continue
                }
                ":cancel" => {
                    self.in_manual_paste = false;
                    self.manual_paste_lines.clear();
                    write_best_effort(out, b"[paste cancelled]\n");
                    SessionStep::Continue
                }
                _ => {
                    self.manual_paste_lines.push(line);
                    SessionStep::Continue
                }
            },
        }
    }

    fn handle_meta_command(
        &mut self,
        command: MetaCommand,
        out: &mut dyn Write,
        err: &mut dyn Write,
        runner: &mut dyn SnippetRunner,
    ) -> SessionStep {
        match command {
            MetaCommand::Help => {
                write_best_effort(out, help_text().as_bytes());
                SessionStep::Continue
            }
            MetaCommand::Quit => SessionStep::Exit,
            MetaCommand::Rerun(args) => {
                let Some(snippet) = self.last_snippet.clone() else {
                    write_best_effort(
                        err,
                        "nothing to rerun yet — paste a Faber snippet first\n".as_bytes(),
                    );
                    return SessionStep::Continue;
                };
                self.execute_snippet(&snippet, self.last_mode, &args, err, runner);
                SessionStep::Continue
            }
            MetaCommand::Save(path) => {
                let Some(snippet) = self.last_snippet.as_deref() else {
                    write_best_effort(
                        err,
                        "nothing to save yet — paste a Faber snippet first\n".as_bytes(),
                    );
                    return SessionStep::Continue;
                };
                match save_snippet(&path, snippet) {
                    Ok(executable) => {
                        let suffix = if executable { " (executable)" } else { "" };
                        let msg = format!(
                            "saved {} bytes to {}{suffix}\n",
                            snippet.len(),
                            path.display()
                        );
                        write_best_effort(out, msg.as_bytes());
                    }
                    Err(message) => {
                        write_best_effort(err, format!("error: {message}\n").as_bytes());
                    }
                }
                SessionStep::Continue
            }
            MetaCommand::Test => {
                let Some(snippet) = self.last_snippet.as_deref() else {
                    write_best_effort(
                        err,
                        "nothing to test yet — paste a Faber snippet first\n".as_bytes(),
                    );
                    return SessionStep::Continue;
                };
                let prepared = prepare_test_source(snippet, &self.locale);
                report_run_result(runner.run_test(&prepared), err);
                SessionStep::Continue
            }
            MetaCommand::LocaleShow => {
                write_best_effort(out, format!("locale: {}\n", self.locale).as_bytes());
                SessionStep::Continue
            }
            MetaCommand::LocaleSet(next_locale) => {
                match package::embedded_conversion_locale_pack(&next_locale) {
                    Ok(pack) => {
                        let entry_key = radix::module::lexer::KeywordId::Incipit.canonical_key();
                        let entry = pack
                            .keywords
                            .get(entry_key)
                            .map_or(entry_key, |binding| binding.canonical.as_str());
                        self.locale = next_locale;
                        let msg = format!("locale set to {} (entry: {entry})\n", self.locale);
                        write_best_effort(out, msg.as_bytes());
                    }
                    Err(_) => {
                        let available = package::available_locales().join(", ");
                        let msg =
                            format!("error: unknown locale `{next_locale}` (try {available})\n");
                        write_best_effort(err, msg.as_bytes());
                    }
                }
                SessionStep::Continue
            }
            MetaCommand::PasteStart => {
                self.in_manual_paste = true;
                self.manual_paste_lines.clear();
                write_best_effort(
                    out,
                    b"paste mode: enter :run on its own line (or Ctrl-D) to execute, :cancel to abort\n",
                );
                SessionStep::Continue
            }
            MetaCommand::UsageError(message) => {
                write_best_effort(err, format!("{message}\n").as_bytes());
                SessionStep::Continue
            }
            MetaCommand::Unknown(name) => {
                let msg = format!("unknown command `:{name}` (type :help for commands)\n");
                write_best_effort(err, msg.as_bytes());
                SessionStep::Continue
            }
        }
    }

    fn run_captured_snippet(
        &mut self,
        cleaned: String,
        args: &[String],
        err: &mut dyn Write,
        runner: &mut dyn SnippetRunner,
    ) {
        let mode = classify_snippet(&cleaned, &self.locale);
        self.last_snippet = Some(cleaned.clone());
        self.last_mode = mode;
        self.execute_snippet(&cleaned, mode, args, err, runner);
    }

    fn execute_snippet(
        &self,
        source: &str,
        mode: PasteMode,
        args: &[String],
        err: &mut dyn Write,
        runner: &mut dyn SnippetRunner,
    ) {
        if split_frontmatter(source).is_ok_and(|split| split.is_ir_only()) {
            write_best_effort(
                err,
                b"error: cannot run an IR-only file; S-expression IR input is not supported\n",
            );
            return;
        }
        let result = match mode {
            PasteMode::TestOnly => {
                let prepared = prepare_test_source(source, &self.locale);
                runner.run_test(&prepared)
            }
            PasteMode::Raw | PasteMode::Wrap => {
                let locale_override = if snippet_declares_frontmatter_locale(source) {
                    None
                } else {
                    Some(self.locale.as_str())
                };
                runner.run_snippet(source, mode, locale_override, args)
            }
        };
        report_run_result(result, err);
    }
}

fn report_run_result(result: Result<i32, String>, err: &mut dyn Write) {
    match result {
        Ok(0) => {}
        Ok(code) => {
            write_best_effort(err, format!("[exit {code}]\n").as_bytes());
        }
        Err(message) => {
            write_best_effort(err, format!("error: {message}\n").as_bytes());
        }
    }
}

/// Write `snippet` to `path`; on Unix, make it executable (`0o755`) if it starts with `#!`.
pub(crate) fn save_snippet(path: &Path, snippet: &str) -> Result<bool, String> {
    std::fs::write(path, snippet)
        .map_err(|err| format!("cannot write `{}`: {err}", path.display()))?;
    #[cfg(unix)]
    if snippet.starts_with("#!") {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(path)
            .map_err(|err| format!("cannot read permissions for `{}`: {err}", path.display()))?
            .permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(path, perms)
            .map_err(|err| format!("cannot set executable bit on `{}`: {err}", path.display()))?;
        return Ok(true);
    }
    Ok(false)
}

fn help_text() -> &'static str {
    "\
Paste any Faber snippet directly (bracketed paste) to run it in a fresh JIT process.
Outer ``` markdown fences are stripped automatically; bare statements wrap in main/incipit.

Commands:
  :rerun [ARGS...]    Re-run the last snippet (optionally with argv arguments)
  :save <PATH>        Save the last snippet to disk (chmod +x if starting with #!)
  :test               Run `faber test` on the last snippet
  :locale [LOCALE]    Show or switch the default reader locale (en, la, zh-Hans, ar, ...)
  :paste              Manual multi-line paste mode (:run or Ctrl-D to execute)
  :help               Show this help
  :quit               Exit (or press Ctrl-D)
"
}

/// Isolated child-process runner backed by the current `faber` executable.
#[cfg(all(feature = "run", feature = "mir-clif"))]
struct ChildProcessRunner {
    exe: PathBuf,
    invoked_as_fsh_binary: bool,
    library_home: Option<PathBuf>,
    device: Option<DeviceChoice>,
}

#[cfg(all(feature = "run", feature = "mir-clif"))]
impl ChildProcessRunner {
    fn from_current_exe(request: &ShellRequest) -> Result<Self, String> {
        let raw_exe = std::env::current_exe()
            .map_err(|err| format!("cannot resolve current executable: {err}"))?;
        let exe = std::fs::canonicalize(&raw_exe).unwrap_or(raw_exe);
        let invoked_as_fsh_binary =
            !crate::cli_reentry_configured() && is_fsh_program_name(exe.as_os_str());
        Ok(Self {
            exe,
            invoked_as_fsh_binary,
            library_home: request.library_home.clone(),
            device: request.device,
        })
    }

    fn device_flag_value(device: DeviceChoice) -> &'static str {
        match device {
            DeviceChoice::Cpu => "cpu",
            DeviceChoice::Metal => "metal",
            DeviceChoice::Cuda => "cuda",
            DeviceChoice::Amd => "amd",
            DeviceChoice::Interpreter => "interpreter",
        }
    }
}

/// Temporarily ignore `SIGINT` in the interactive sandbox while a child snippet or test process
/// owns the foreground terminal so Ctrl-C interrupts the child without terminating `fsh`.
#[cfg(all(unix, feature = "run", feature = "mir-clif"))]
struct IgnoreSigintGuard {
    previous: libc::sighandler_t,
}

#[cfg(all(unix, feature = "run", feature = "mir-clif"))]
impl IgnoreSigintGuard {
    fn enter() -> Self {
        // SAFETY: `SIG_IGN` is a valid signal disposition for `SIGINT`.
        let previous = unsafe { libc::signal(libc::SIGINT, libc::SIG_IGN) };
        Self { previous }
    }
}

#[cfg(all(unix, feature = "run", feature = "mir-clif"))]
impl Drop for IgnoreSigintGuard {
    fn drop(&mut self) {
        if self.previous != libc::SIG_ERR {
            // SAFETY: `self.previous` was returned by `libc::signal(SIGINT, ...)` above.
            let _rc = unsafe { libc::signal(libc::SIGINT, self.previous) };
        }
    }
}

#[cfg(all(feature = "run", feature = "mir-clif"))]
fn exit_code_from_status(status: std::process::ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            return 128 + sig;
        }
    }
    1
}

#[cfg(all(feature = "run", feature = "mir-clif"))]
fn spawn_with_default_sigint(cmd: &mut std::process::Command, label: &str) -> Result<i32, String> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Restore default SIGINT disposition inside the child right before exec so Ctrl-C
        // terminates the running snippet even while the parent ignores SIGINT.
        // SAFETY: `libc::signal(SIGINT, SIG_DFL)` is async-signal-safe.
        unsafe {
            cmd.pre_exec(|| {
                let _rc = libc::signal(libc::SIGINT, libc::SIG_DFL);
                Ok(())
            });
        }
    }
    #[cfg(unix)]
    let _sigint_guard = IgnoreSigintGuard::enter();
    let status = cmd
        .status()
        .map_err(|err| format!("failed to launch {label}: {err}"))?;
    Ok(exit_code_from_status(status))
}

#[cfg(all(feature = "run", feature = "mir-clif"))]
impl SnippetRunner for ChildProcessRunner {
    fn run_snippet(
        &mut self,
        source: &str,
        mode: PasteMode,
        locale_override: Option<&str>,
        args: &[String],
    ) -> Result<i32, String> {
        use std::process::Stdio;

        // Pass the snippet outside stdin so the executed child inherits the real terminal on stdin
        // (allowing pasted programs to call `norma:console.read_line()` interactively). For normal
        // paste sizes we pass `-c <SOURCE>` / `-e <SOURCE>` directly so `faber shell` keeps CWD
        // relative-import resolution; for oversized pastes exceeding the safe argv threshold we
        // stage to a temporary file while still inheriting terminal stdin.
        const MAX_INLINE_ARG_BYTES: usize = 64 * 1024;

        let mut cmd = crate::cli_reentry_command().map_err(|err| err.to_string())?;
        if !self.invoked_as_fsh_binary {
            cmd.arg("shell");
        }
        if let Some(locale) = locale_override {
            cmd.args(["-l", locale]);
        }
        if let Some(library_home) = &self.library_home {
            cmd.arg("--library-home").arg(library_home);
        }
        if let Some(device) = self.device {
            cmd.args(["--device", Self::device_flag_value(device)]);
        }

        let staged_dir = if source.len() <= MAX_INLINE_ARG_BYTES {
            // Ensure a literal `"-"` payload is never misinterpreted as the stdin sentinel.
            let inline_payload = if source == "-" { "-\n" } else { source };
            match mode {
                PasteMode::Wrap => cmd.args(["-c", inline_payload]),
                PasteMode::Raw | PasteMode::TestOnly => cmd.args(["-e", inline_payload]),
            };
            None
        } else {
            let dir = tempfile::Builder::new()
                .prefix("faber-shell-paste-")
                .tempdir()
                .map_err(|err| format!("cannot create temporary directory for paste: {err}"))?;
            let file_path = dir.path().join("snippet.fab");
            let file_contents = match mode {
                PasteMode::Wrap => super::shell::wrap_inline_statements(source, locale_override)
                    .map_err(|diag| diag.message)?,
                PasteMode::Raw | PasteMode::TestOnly => source.to_owned(),
            };
            std::fs::write(&file_path, file_contents)
                .map_err(|err| format!("cannot stage temporary paste file: {err}"))?;
            cmd.arg(&file_path);
            Some(dir)
        };

        cmd.args(args);
        cmd.stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());

        let result = spawn_with_default_sigint(&mut cmd, &format!("`{}`", self.exe.display()));
        drop(staged_dir);
        result
    }

    fn run_test(&mut self, source: &str) -> Result<i32, String> {
        use std::process::{Command, Stdio};

        let dir = tempfile::Builder::new()
            .prefix("faber-shell-test-")
            .tempdir()
            .map_err(|err| format!("cannot create temporary directory for :test: {err}"))?;
        let file_path = dir.path().join("snippet.fab");
        std::fs::write(&file_path, source)
            .map_err(|err| format!("cannot stage temporary test file: {err}"))?;

        let mut cmd = if self.invoked_as_fsh_binary {
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                // `fsh` is the same multi-call binary as `faber`; setting `argv[0]` to `"faber"`
                // dispatches directly to `faber test` even when `fsh` is a hardlink or renamed
                // copy with no sibling `faber` executable.
                let mut command = Command::new(&self.exe);
                command.arg0("faber");
                command
            }
            #[cfg(not(unix))]
            {
                let sibling = self
                    .exe
                    .parent()
                    .map(|parent| parent.join("faber.exe"))
                    .filter(|candidate| candidate.is_file());
                let Some(faber_exe) = sibling else {
                    return Err(
                        "cannot invoke `faber test`: no sibling `faber` executable found alongside `fsh`"
                            .to_owned(),
                    );
                };
                Command::new(faber_exe)
            }
        } else {
            crate::cli_reentry_command().map_err(|err| err.to_string())?
        };
        cmd.arg("test");
        if let Some(library_home) = &self.library_home {
            cmd.arg("--library-home").arg(library_home);
        }
        if let Some(device) = self.device {
            cmd.args(["--device", Self::device_flag_value(device)]);
        }
        cmd.arg(&file_path);
        cmd.stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());

        let result = spawn_with_default_sigint(&mut cmd, "`faber test`");
        drop(dir);
        result
    }
}

/// RAII guard that enables Unix non-canonical raw input + bracketed paste for a single prompt read
/// and unconditionally restores the original terminal state on drop (before child execution or
/// exit).
#[cfg(all(unix, feature = "run", feature = "mir-clif"))]
struct RawTermGuard {
    fd: libc::c_int,
    original: libc::termios,
}

#[cfg(all(unix, feature = "run", feature = "mir-clif"))]
impl RawTermGuard {
    fn enter(fd: libc::c_int, out: &mut dyn Write) -> Option<Self> {
        let mut original = std::mem::MaybeUninit::<libc::termios>::uninit();
        // SAFETY: `original` is a valid aligned pointer to `libc::termios` and `fd` is stdin.
        let rc = unsafe { libc::tcgetattr(fd, original.as_mut_ptr()) };
        if rc != 0 {
            return None;
        }
        // SAFETY: `tcgetattr` returned 0, so `original` is initialized.
        let original = unsafe { original.assume_init() };
        let mut raw = original;
        // Disable canonical line buffering, local echo (we echo typed lines ourselves while
        // keeping pasted blocks quiet), and terminal-generated signals so Ctrl-C arrives as 0x03.
        // Keep output post-processing (`OPOST`) intact so `\n` renders cleanly.
        raw.c_lflag &= !(libc::ICANON | libc::ECHO | libc::ISIG);
        raw.c_iflag &= !(libc::IXON | libc::ICRNL);
        raw.c_cc[libc::VMIN] = 1;
        raw.c_cc[libc::VTIME] = 0;

        // SAFETY: `raw` is a valid initialized `libc::termios` derived from `tcgetattr`.
        let set_rc = unsafe { libc::tcsetattr(fd, libc::TCSANOW, &raw) };
        if set_rc != 0 {
            return None;
        }
        write_best_effort(out, BRACKETED_PASTE_ENABLE);
        Some(Self { fd, original })
    }
}

#[cfg(all(unix, feature = "run", feature = "mir-clif"))]
impl Drop for RawTermGuard {
    fn drop(&mut self) {
        let mut stdout = io::stdout();
        write_best_effort(&mut stdout, BRACKETED_PASTE_DISABLE);
        // SAFETY: `self.original` was initialized by `tcgetattr` on `self.fd`.
        let _rc = unsafe { libc::tcsetattr(self.fd, libc::TCSANOW, &self.original) };
    }
}

/// Entry point for bare `fsh` / `faber shell` when stdin is an interactive terminal.
#[cfg(all(feature = "run", feature = "mir-clif"))]
pub(crate) fn run_interactive(program: &str, request: &ShellRequest) {
    let initial_locale = request
        .locale
        .as_deref()
        .map_or(package::DEFAULT_CODE_LOCALE, str::trim);

    if let Err(diagnostic) = package::embedded_conversion_locale_pack(initial_locale) {
        let status = faber_cli::exit_status::status_for_run_diagnostic(&diagnostic);
        super::run::eprint_run_diagnostics(
            std::slice::from_ref(diagnostic.as_ref()),
            radix::services::DiagnosticMode::Diagnostics,
            None,
            super::run::eprint_route_diagnostics,
        );
        std::process::exit(status);
    }

    let mut runner = match ChildProcessRunner::from_current_exe(request) {
        Ok(runner) => runner,
        Err(message) => {
            eprintln!("error: {message}");
            faber_cli::exit_status::exit_software();
        }
    };

    let mut session = InteractiveSession::new(program, initial_locale);
    let mut stdout = io::stdout();
    let mut stderr = io::stderr();
    session.write_banner(&mut stdout);

    #[cfg(unix)]
    run_interactive_unix(&mut session, &mut runner, &mut stdout, &mut stderr);

    #[cfg(not(unix))]
    run_interactive_line_fallback(&mut session, &mut runner, &mut stdout, &mut stderr);
}

#[cfg(all(unix, feature = "run", feature = "mir-clif"))]
fn run_interactive_unix(
    session: &mut InteractiveSession,
    runner: &mut dyn SnippetRunner,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) {
    use std::os::unix::io::AsRawFd;

    let stdin = io::stdin();
    let fd = stdin.as_raw_fd();
    let mut decoder = PasteDecoder::new();

    loop {
        let guard = RawTermGuard::enter(fd, stdout);
        if guard.is_none() {
            // Terminal does not accept termios raw mode; fall back to cooked line reading.
            run_interactive_line_fallback(session, runner, stdout, stderr);
            return;
        }
        write_best_effort(stdout, session.prompt().as_bytes());
        let mut handle = stdin.lock();
        let event = match decoder.read_event(&mut handle, Some(stdout)) {
            Ok(event) => event,
            Err(err) => {
                drop(guard);
                write_best_effort(
                    stderr,
                    format!("error: cannot read terminal: {err}\n").as_bytes(),
                );
                return;
            }
        };
        drop(handle);
        // Restore cooked terminal mode and disable bracketed paste BEFORE executing the child
        // process so child output and child stdin prompts behave normally.
        drop(guard);

        if session.handle_event(event, stdout, stderr, runner) == SessionStep::Exit {
            return;
        }
    }
}

#[cfg(all(feature = "run", feature = "mir-clif"))]
fn run_interactive_line_fallback(
    session: &mut InteractiveSession,
    runner: &mut dyn SnippetRunner,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) {
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();

    loop {
        write_best_effort(stdout, session.prompt().as_bytes());
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => {
                if session.handle_event(InputEvent::Eof, stdout, stderr, runner)
                    == SessionStep::Exit
                {
                    return;
                }
            }
            Ok(_) => {
                let trimmed_line = line.trim_end_matches(['\r', '\n']).to_owned();
                if session.handle_event(InputEvent::Line(trimmed_line), stdout, stderr, runner)
                    == SessionStep::Exit
                {
                    return;
                }
            }
            Err(err) => {
                write_best_effort(
                    stderr,
                    format!("error: cannot read stdin: {err}\n").as_bytes(),
                );
                return;
            }
        }
    }
}
