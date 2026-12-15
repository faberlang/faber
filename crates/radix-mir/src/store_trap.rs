//! Static message fragments for implicit-store range traps.
//!
//! Callers supply an analyzed `HirStoreSite`, a slot name resolved with its interner, and the
//! destination type's display spelling. This module produces the English suffix appended after
//! a runtime-formatted value; it does not test the value's range, resolve symbols, or raise a
//! trap. Inference-origin wording comes from `HirStoreSite::inferred_origin`.
//!
//! The runner constructs its structured store error in `radix-mir-interpreter/src/store.rs`;
//! `radix-mir-clif/src/lower.rs` uses this suffix for native runtime traps. Returning a string
//! has no diagnostic or I/O effects and does not attach an error code or source span.

use crate::text::push_fmt;
use radix_hir::{HirStoreKind, HirStoreSite};

/// Return the fixed English store-position phrase for an unnamed site.
///
/// All `HirStoreKind` variants have a phrase; this does not consult a locale or allocate a
/// string. Named declaration, assignment, argument, field, and await-binding forms are added
/// by [`store_trap_suffix`] instead.
#[must_use]
pub fn store_kind_phrase(kind: HirStoreKind) -> &'static str {
    match kind {
        HirStoreKind::Declaration => "declaration",
        HirStoreKind::Assignment => "assignment",
        HirStoreKind::Argument => "argument",
        HirStoreKind::ParameterDefault => "parameter default",
        HirStoreKind::Return => "return",
        HirStoreKind::Yield => "yield",
        HirStoreKind::Throw => "throw",
        HirStoreKind::Field => "field",
        HirStoreKind::Element => "collection element",
        HirStoreKind::TuplePosition => "tuple position",
        HirStoreKind::ConversionDefault => "conversion default",
        HirStoreKind::AwaitBinding => "await-binding",
    }
}

/// Build the message suffix after the runtime-formatted value, beginning with one space.
///
/// The suffix names `ty` in backticks and describes the store position. `slot` must be resolved
/// by the caller from the site's interner; `site.slot` itself is not read. `Some` names only
/// declaration, assignment, argument, field, and await-binding positions; other kinds keep the
/// bare phrase. `None` uses that phrase and names `the slot` in any inference note.
///
/// An inference note appears only when `site.inferred_from` is present: quoted source text wins
/// over a byte-range description, as defined by `HirStoreSite::inferred_origin`. The caller sets
/// `negative_unsigned` only when a negative value is being stored in an unsigned destination;
/// the flag appends an explanation but performs no signedness or range check. Names and type
/// spellings are inserted verbatim, without escaping, and no trap or diagnostic is emitted.
#[must_use]
pub fn store_trap_suffix(
    site: &HirStoreSite,
    slot: Option<&str>,
    ty: &str,
    negative_unsigned: bool,
) -> String {
    let position = match (site.kind, slot) {
        (HirStoreKind::Declaration, Some(slot)) => format!("declaration of `{slot}`"),
        (HirStoreKind::Assignment, Some(slot)) => format!("assignment to `{slot}`"),
        (HirStoreKind::Argument, Some(slot)) => format!("argument `{slot}`"),
        (HirStoreKind::Field, Some(slot)) => format!("field `{slot}`"),
        (HirStoreKind::AwaitBinding, Some(slot)) => format!("await-binding `{slot}`"),
        (kind, _) => store_kind_phrase(kind).to_owned(),
    };
    let mut message = format!(" does not fit in `{ty}` ({position})");
    if let Some(origin) = site.inferred_origin() {
        let name = slot.unwrap_or("the slot");
        push_fmt!(
            message,
            "; `{name}` was inferred as `{ty}` from {origin}, declare its type"
        );
    }
    if negative_unsigned {
        message.push_str(" (a negative value cannot be stored in an unsigned slot)");
    }
    message
}
