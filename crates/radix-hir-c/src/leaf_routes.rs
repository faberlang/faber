//! Textual route-to-wrapper naming and explicit C header admission.
//!
//! `expr` supplies resolved route text after the driver's shared leaf gate. Naming a wrapper is
//! not admission: the prefix must also be declared here before `expr` requests its header from
//! `helpers`. The table is currently empty, so every route through this path is refused.
//! Builtin routes are excluded from wrapper naming and handled elsewhere or rejected by the caller.
//! These pure helpers do no target lookup, filesystem probing, diagnostics, or runtime dispatch.

/// Prefixes explicitly admitted to the C wrapper path, currently none.
///
/// Each entry must have a matching `runtime/c/<prefix>.h` and `faber_route_*` declarations.
/// This is a prefix-level contract, not a per-route signature registry or a filesystem scan.
pub(crate) const DECLARED_PREFIXES: &[&str] = &[];

/// Derive a candidate wrapper symbol, independently of prefix admission.
///
/// `<prefix>:<name>` becomes `faber_route_<prefix>_<name>` when both parts are nonempty ASCII
/// alphanumeric/underscore strings. Digits may begin either part because the wrapper adds a
/// letter prefix. Additional colons, punctuation, and non-ASCII characters return `None`, as do
/// `runtime:*` and exactly `processus:exi`. `Some` does not prove a wrapper or header exists.
pub(crate) fn route_symbol(route: &str) -> Option<String> {
    if route.starts_with("runtime:") || route == "processus:exi" {
        return None;
    }
    let (prefix, name) = route.split_once(':')?;
    if !is_ident_part(prefix) || !is_ident_part(name) {
        return None;
    }
    Some(format!("faber_route_{prefix}_{name}"))
}

/// Format `<prefix>.h` for inclusion from the C runtime include directory.
///
/// Does not sanitize or validate `prefix`; callers must first obtain an admitted prefix. No file
/// is opened and even an empty or undeclared input is formatted verbatim.
pub(crate) fn route_header(prefix: &str) -> String {
    format!("{prefix}.h")
}

/// Test exact, case-sensitive membership in `DECLARED_PREFIXES`.
/// Unknown and empty prefixes return `false`; header existence is not checked.
pub(crate) fn declared(prefix: &str) -> bool {
    DECLARED_PREFIXES.contains(&prefix)
}

/// Recover the table-owned static spelling of an exactly matching admitted prefix.
///
/// Returns `None` for undeclared inputs. `Helper::LeafHeader` stores this spelling without
/// borrowing the source route string; this lookup does not independently validate a route name.
pub(crate) fn declared_prefix(prefix: &str) -> Option<&'static str> {
    DECLARED_PREFIXES
        .iter()
        .copied()
        .find(|declared| *declared == prefix)
}

/// Check a nonempty ASCII alphanumeric/underscore component of a prefixed C identifier.
/// Leading digits are allowed here; this is not a validator for standalone C identifiers.
fn is_ident_part(text: &str) -> bool {
    !text.is_empty() && text.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}
