//! Byte-order hint classification shared by emitters and execution consumers.
//!
//! These pure probes classify already-resolved names; they do not read locale
//! packs or validate hint combinations. Only `Be`/`be` and `Le`/`le` are recognized.
//! The generic scan preserves parameter order and returns the first recognized
//! hint, leaving duplicate or contradictory hints to upstream validation.

/// Byte order selected by a recognized conversion hint.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum EndianHint {
    /// Most-significant byte first.
    Be,
    /// Least-significant byte first.
    Le,
}

/// Narrow classification used to scan heterogeneous hint parameters.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum HintKind {
    /// A recognized big-endian hint.
    Be,
    /// A recognized little-endian hint.
    Le,
    /// Anything else, ignored by the byte-order scan rather than diagnosed.
    Other,
}

/// Classify only `Be`/`be` and `Le`/`le`; all other spellings are `Other`.
///
/// The input must already be resolved text. No case folding or locale lookup
/// is performed, so mixed-case `bE` and uppercase `BE` do not match.
#[must_use]
pub fn classify(name: &str) -> HintKind {
    match name {
        "be" | "Be" => HintKind::Be,
        "le" | "Le" => HintKind::Le,
        _ => HintKind::Other,
    }
}

/// Return the first byte-order hint in parameter order, or `None` if absent.
///
/// Calls `classify_param` until a recognized hint is found; later parameters
/// are not visited. Empty input returns `None`. Conflicts are not diagnosed.
#[must_use]
pub fn endian_hint<S, F>(params: &[S], mut classify_param: F) -> Option<EndianHint>
where
    F: FnMut(&S) -> HintKind,
{
    params.iter().find_map(|param| match classify_param(param) {
        HintKind::Be => Some(EndianHint::Be),
        HintKind::Le => Some(EndianHint::Le),
        HintKind::Other => None,
    })
}
