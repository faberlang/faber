//! Lexical identifier cleanup and bounded name selection for text emission.
//!
//! These pure helpers accept already-resolved strings and return owned sanitized
//! text or a static candidate. They do not resolve HIR, consult symbol tables,
//! reserve names, or diagnose collisions. Sanitization is lossy; callers still
//! own uniqueness, target keywords, and validation of fallback names.
//!
//! Structured frame builders in `frame` use the candidate policy below. It checks
//! exact string equality with three supplied names, not identifiers embedded in
//! expressions or other declarations in scope. No I/O or shared mutation occurs.

/// Map text to ASCII identifier characters, replacing invalid scalars with `_`.
///
/// Keeps ASCII letters, digits, and underscores, prefixing `_` before an initial
/// digit. Each invalid Unicode scalar becomes one underscore. Empty input returns
/// `fallback` verbatim, without sanitizing it. Target keywords and collisions are
/// not handled, so the result alone is not a target-valid unique identifier.
#[must_use]
pub fn sanitize_ident(raw: &str, fallback: &str) -> String {
    let mut out = String::new();
    for (idx, ch) in raw.chars().enumerate() {
        let valid = ch == '_' || ch.is_ascii_alphanumeric();
        if idx == 0 && ch.is_ascii_digit() {
            out.push('_');
        }
        out.push(if valid { ch } else { '_' });
    }
    if out.is_empty() {
        fallback.to_owned()
    } else {
        out
    }
}

/// Normalize a module-path segment using the shared Rust emission spelling.
///
/// Keeps ASCII alphanumeric characters and `_`, replacing other Unicode scalars
/// with `_`, then trims leading and trailing underscores. Empty/all-underscore
/// results become `m`; an initial digit gains `m_`. The package assembler and
/// import renderer must use the same policy to agree on module names.
///
/// Does not escape Rust keywords or distinguish segments that normalize alike.
/// Callers must supply any additional validity and collision policy.
#[must_use]
pub fn sanitize_rust_module_ident(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len().max(1));
    for c in segment.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            out.push(c);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    let mut ident = if trimmed.is_empty() {
        "m".to_owned()
    } else {
        trimmed.to_owned()
    };
    if ident.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        ident = format!("m_{ident}");
    }
    ident
}

/// Returns the output resource name, avoiding collision with the kernel input
/// parameter when the parameter happens to be named `output`.
#[must_use]
pub fn output_resource_name(param_name: &str) -> &'static str {
    if param_name == "output" {
        "output_buffer"
    } else {
        "output"
    }
}

/// Static local-name candidates for structured value joins, in preference order.
///
/// Selection uses [`unclaimed_name`]; these strings are not globally reserved.
pub const VALUE_JOIN_CANDIDATES: &[&str] =
    &["faber_joined", "faber_joined_value", "faber_joined_scalar"];

/// Fallback value-join local when every [`VALUE_JOIN_CANDIDATES`] entry is
/// claimed by a kernel binding.
pub const VALUE_JOIN_FALLBACK: &str = "faber_joined_result";

/// Static scalar-loop local candidates, in preference order.
///
/// Uses the same exact-string claim rule as [`VALUE_JOIN_CANDIDATES`].
pub const SCALAR_LOOP_CANDIDATES: &[&str] =
    &["faber_loop", "faber_loop_value", "faber_loop_scalar"];

/// Fallback scalar-loop local when every [`SCALAR_LOOP_CANDIDATES`] entry is
/// claimed by a kernel binding.
pub const SCALAR_LOOP_FALLBACK: &str = "faber_loop_result";

/// Select the first candidate unequal to all three supplied claim strings.
///
/// If the slice is empty or all candidates are claimed, return `fallback`
/// without checking it. The caller must keep that fallback free. `index_expr`
/// is compared as a whole string; names embedded in an expression are not
/// detected. The function does not reserve its result for subsequent calls.
#[must_use]
pub fn unclaimed_name(
    candidates: &[&'static str],
    param_name: &str,
    output_buffer: &str,
    index_expr: &str,
    fallback: &'static str,
) -> &'static str {
    candidates
        .iter()
        .copied()
        .find(|candidate| {
            *candidate != param_name && *candidate != output_buffer && *candidate != index_expr
        })
        .unwrap_or(fallback)
}

#[cfg(test)]
#[path = "ident_test.rs"]
mod tests;
