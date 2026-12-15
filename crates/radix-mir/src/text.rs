//! Crate-local in-memory formatting for MIR dumps, names, and generated text.
//!
//! These helpers append owned formatted text to a caller's `String`, with an optional
//! newline. They allocate a temporary formatted string; they are not streaming writers.
//! The existing prefix is retained, and callers own indentation and line-ending policy.
//! No I/O, diagnostics, or shared state is involved. Unlike a general `fmt::Write` sink,
//! a `String` append has no recoverable write error, so the helpers return no result.
//! Formatting implementations must obey the standard formatting contract; a formatter
//! returning `fmt::Error` still causes `fmt::format` to panic. Dump structure lives in
//! `crate::dump`; device-plan text assembly lives with its producing modules.

use std::fmt;

/// Format `args` into a temporary string, then append it to `out` without a newline.
///
/// `out` need not be empty. Formatting finishes before it is appended, so a formatting panic
/// does not leave partially formatted text in the destination. The helpers do not trim or
/// escape formatted arguments; the producing dump/emitter owns that representation.
///
/// # Panics
/// Panics if an argument's formatting implementation returns `fmt::Error`. Allocation
/// failures follow the allocator's normal failure policy; no recoverable error is exposed.
pub fn append_args(out: &mut String, args: fmt::Arguments<'_>) {
    out.push_str(&fmt::format(args));
}

/// Append formatted text to a `String` (the `write!` replacement).
/// Formatting arguments use Rust's normal `format_args!` rules. Panics propagate from
/// `append_args`; no `fmt::Result` is produced for callers to discard.
#[macro_export]
macro_rules! push_fmt {
    ($out:expr, $($arg:tt)*) => {
        $crate::text::append_args(&mut $out, format_args!($($arg)*))
    };
}

/// Append formatted text and one newline to a `String` (the `writeln!` replacement).
/// The newline is always `\n`, even when the formatted text already ends with one. A
/// formatting panic propagates before that newline is appended.
/// Call sites must use a stable output place: `$out` occurs in both the formatting append
/// and the newline append, so an effectful expression would be evaluated twice.
#[macro_export]
macro_rules! push_line {
    ($out:expr, $($arg:tt)*) => {{
        $crate::text::append_args(&mut $out, format_args!($($arg)*));
        $out.push('\n');
    }};
}

/// Crate-local access to the formatted append macro.
pub use push_fmt;
/// Crate-local access to the formatted line append macro.
pub use push_line;
