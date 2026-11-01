//! Crate-local formatted appends for MIR text dumps.
//!
//! These helpers append owned formatted text to a caller's `String`, with an optional
//! newline. They allocate a temporary formatted string; they are not streaming writers.
//! No I/O, diagnostics, or shared state is involved. Unlike a general `fmt::Write` sink,
//! a `String` append has no recoverable write error, so the helpers return no result.
//! Formatting implementations must obey the standard formatting contract; a formatter
//! returning `fmt::Error` still causes `fmt::format` to panic. Dump assembly lives in `dump`.

use std::fmt;

/// Format `args` into a temporary string, then append it to `out` without a newline.
///
/// # Panics
/// Panics if an argument's formatting implementation returns `fmt::Error`. Allocation
/// failures follow the allocator's normal failure policy; no recoverable error is exposed.
pub(crate) fn append_args(out: &mut String, args: fmt::Arguments<'_>) {
    out.push_str(&fmt::format(args));
}

/// Append formatted text to a `String` (the `write!` replacement).
macro_rules! push_fmt {
    ($out:expr, $($arg:tt)*) => {
        $crate::text::append_args(&mut $out, format_args!($($arg)*))
    };
}

/// Append formatted text and one newline to a `String` (the `writeln!` replacement).
/// Call sites must use a stable output place: `$out` occurs in both the formatting append
/// and the newline append, so an effectful expression would be evaluated twice.
macro_rules! push_line {
    ($out:expr, $($arg:tt)*) => {{
        $crate::text::append_args(&mut $out, format_args!($($arg)*));
        $out.push('\n');
    }};
}

/// Crate-local access to the formatted append macro.
pub(crate) use push_fmt;
/// Crate-local access to the formatted line append macro.
pub(crate) use push_line;
