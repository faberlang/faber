//! Rust identifier policy for source names.
//!
//! A Faber local, parameter, field, function or method may be spelled like a
//! Rust keyword (`box`, `type`, `match`, `yield`, …). Rust has no way to use a
//! keyword as a plain name, so the emitter writes every such spelling as a raw
//! identifier (`r#box`). Four keywords cannot be raw identifiers (`self`,
//! `Self`, `super`, `crate`); those take a trailing underscore instead.
//!
//! The list is the complete Rust strict plus reserved set: every word a
//! future edition may start using is reserved today (`gen` since edition 2024).
//! A raw identifier is valid in every edition, so the policy does not depend
//! on the edition the generated crate compiles under.
//!
//! INVARIANTS
//! ==========
//! - Only identifier positions go through [`rust_ident`]; display text (Debug
//!   output, diagnostics, literals) keeps the authored spelling.
//! - Declaration and use sites agree: both reach the same spelling through
//!   `RustCodegen::resolve_def` / `RustCodegen::rust_ident`.

use std::borrow::Cow;

/// Rust strict keywords (edition 2021+) and reserved words.
const KEYWORDS: &[&str] = &[
    // Strict.
    "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum", "extern",
    "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub",
    "ref", "return", "self", "Self", "static", "struct", "super", "trait", "true", "type",
    "unsafe", "use", "where", "while", // Reserved.
    "abstract", "become", "box", "do", "final", "gen", "macro", "override", "priv", "try",
    "typeof", "unsized", "virtual", "yield",
];

/// Keywords that Rust rejects as raw identifiers.
const NOT_RAW: &[&str] = &["self", "Self", "super", "crate"];

/// The spelling to write for `name` in an identifier position.
#[must_use]
pub(crate) fn rust_ident(name: &str) -> Cow<'_, str> {
    // Semantic lowering gives positional `?` holes synthetic symbols such as
    // `p_?`. They never have a value use, so emit them as Rust wildcard
    // bindings rather than an identifier that Rust cannot parse.
    if name.contains('?') {
        Cow::Borrowed("_")
    } else if !KEYWORDS.contains(&name) {
        Cow::Borrowed(name)
    } else if NOT_RAW.contains(&name) {
        Cow::Owned(format!("{name}_"))
    } else {
        Cow::Owned(format!("r#{name}"))
    }
}

#[cfg(test)]
#[path = "ident_test.rs"]
mod tests;
