//! Best-effort writes at CLI presentation boundaries.
//!
//! Explain renderers append lines to owned strings; REPL callers write prompts to an arbitrary
//! `io::Write` sink. Formatting and write/flush errors are discarded rather than becoming compiler
//! diagnostics. These helpers do not determine command success; callers needing reliable artifact
//! writes must use a fallible output path instead.

use std::fmt::Write;
use std::io;

/// Append a display value and newline to an in-memory explain buffer.
///
/// A formatting error is ignored and may leave partial text. Normal `String` writes are infallible,
/// but a caller-provided `Display` implementation can fail or panic; neither is recovered here.
pub(crate) fn writeln_buf(out: &mut String, args: impl std::fmt::Display) {
    writeln!(out, "{args}").ok();
}

/// Write a REPL prompt to `out` and attempt to flush it, even if writing failed.
///
/// No newline is added. Both I/O results are discarded, including broken-pipe errors, so prompt
/// delivery does not decide session success. `out` need not be stdout; a partial write may remain.
/// Panics in the supplied writer are not caught.
pub fn write_prompt<W: io::Write>(out: &mut W, prompt: &str) {
    write!(out, "{prompt}").ok();
    out.flush().ok();
}
