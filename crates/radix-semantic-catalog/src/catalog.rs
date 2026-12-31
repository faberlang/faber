//! Named-argument lookup and presentation quoting shared by diagnostic catalogs.
//!
//! Inputs are borrowed `DiagnosticArg` slices; outputs are a borrowed value or an owned quoted
//! string. Names match exactly, the first duplicate wins, and empty values remain present. No
//! schema validation or escaping occurs. An absent name returns `None`; renderers decide whether
//! to omit optional text, choose a fallback, or decline to render a message.
//!
//! Foundation metadata comes from `radix-diagnostics`; `catalog_syntax` and `catalog_semantic`
//! own phase-specific codes and rendering. These helpers neither select a locale nor emit a
//! diagnostic. Lookup allocates nothing; quoting allocates its result. Neither mutates inputs,
//! accesses files, launches processes, nor deliberately panics for malformed argument contents.

#![allow(dead_code)]

use radix_diagnostics::DiagnosticArg;
/// Foundation diagnostic code/help metadata and the locale-spelling advisory spec, owned by
/// `radix-diagnostics`. Re-exporting them adds no message rendering or argument validation.
pub use radix_diagnostics::{DiagnosticSpec, locale_suggestion_spec};

/// Borrow the first value whose argument name exactly matches `name`.
///
/// Comparison is case-sensitive and performs no normalization or schema lookup. Producers should
/// supply each key once; duplicates are accepted and resolved in slice order. The returned text
/// borrows from `args`, not `name`, and is neither copied nor escaped. `Some("")` is a present
/// empty value; `None` means no matching key, including an empty slice. Arbitrary names and values
/// are accepted without diagnostics or content-dependent panics.
#[must_use]
pub fn arg_value<'a>(args: &'a [DiagnosticArg], name: &str) -> Option<&'a str> {
    Some(args.iter().find(|arg| arg.name == name)?.value.as_str())
}

/// Allocate a named argument's value surrounded by literal single quotes.
///
/// Uses [`arg_value`]'s exact-name, first-match lookup and propagates absence as `None`. A present
/// empty value becomes `Some("''")`. Embedded quotes, newlines, and control characters are copied
/// unchanged: this is message presentation, not terminal sanitization, Rust/Faber literal
/// encoding, or shell escaping. Use the unquoted value for identity comparisons. There is no
/// content validation or content-dependent panic.
#[must_use]
pub fn quote_arg(args: &[DiagnosticArg], name: &str) -> Option<String> {
    arg_value(args, name).map(|value| format!("'{value}'"))
}
