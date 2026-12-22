//! Pure route-to-wrapper naming and fail-closed C runtime-header admission.
//!
//! `expr.rs` supplies resolved stream-route text after the driver's shared leaf gate. A valid
//! candidate symbol is not admission: `ad_route` also requires an explicitly declared prefix,
//! obtains its static spelling here, and requests `Helper::LeafHeader` plus `Helper::Arena`.
//! `helpers.rs` turns those requests into ordered includes; wrapper implementation lives in the
//! corresponding runtime header, not in this table. The table is currently empty, so this path
//! refuses every route even if its spelling is valid. Builtin routes never name these wrappers.
//!
//! Inputs are strings, not HIR identities or target facts. Malformed or undeclared strings yield
//! `None`/`false`; only the caller creates `CodegenError`. Header formatting alone is unchecked.
//! These functions do not resolve capabilities, probe the filesystem, mutate state, or dispatch
//! runtime effects, and never imply that a named wrapper exists merely by constructing its name.

/// Prefixes explicitly admitted to the C wrapper path, currently none.
///
/// Each entry must have a matching `runtime/c/<prefix>.h` and `faber_route_*` declarations.
/// Prefixes must be nonempty ASCII alphanumeric/underscore components with no duplicates.
/// Wrapper names must exclude builtin routes; membership lookup itself enforces neither the
/// spelling rule nor wrapper availability.
/// This is a prefix-level contract, not a per-route signature registry or a filesystem scan.
pub(crate) const DECLARED_PREFIXES: &[&str] = &[];

/// Derive a candidate wrapper symbol, independently of prefix admission.
///
/// `<prefix>:<name>` becomes `faber_route_<prefix>_<name>` when both parts are nonempty ASCII
/// alphanumeric/underscore strings. Digits may begin either part because the wrapper adds a
/// letter prefix. Additional colons, punctuation, and non-ASCII characters return `None`, as do
/// `runtime:*` and exactly `processus:exi`. `Some` does not prove a wrapper or header exists.
/// No escaping or reservation occurs: `a_b:c` and `a:b_c` yield the same symbol. Runtime headers
/// and admitted routes must avoid ambiguous names; this routine does not reject such collisions.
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
/// Unknown and empty prefixes return `false` with the current table; header existence is not
/// checked. This is independent of route syntax and the driver's target-capability gate.
pub(crate) fn declared(prefix: &str) -> bool {
    DECLARED_PREFIXES.contains(&prefix)
}

/// Recover the table-owned static spelling of an exactly matching admitted prefix.
///
/// Returns `None` for undeclared inputs. `Helper::LeafHeader` stores this spelling without
/// borrowing the source route string; this lookup does not independently validate a route name.
/// Matching is case-sensitive and uses the same table as `declared`, so successful membership
/// and spelling lookup agree as long as both see this fixed declaration table.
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
