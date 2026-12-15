//! Raw-bits admission and conversion-shape checks before target emission.
//!
//! The type gate reads the type arena's authored-bits marker, not every seeded
//! carrier. Conversion probes read source and destination IDs in that same arena,
//! peeling aliases and one access marker; they recognize unbounded arrays only.
//! They return diagnostic labels, not converted values or a proof of type legality.
//!
//! Rejection helpers construct `CodegenError` values without emitting diagnostics
//! or performing I/O. The caller chooses when to apply conversion refusals and
//! must diagnose missing source types elsewhere: `None` is deliberately ignored.
//! The target allowlist is policy, not a check that a backend is compiled in.
//! See `radix-module` codegen dispatch for type admission and the consuming emitter
//! for conversion lowering.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_target::Target;
use radix_types::{BitsWidth, Primitive, Type, TypeId, TypeTable};

const ISSUE: &str = "bits_type_unsupported_on_target";
const NON_BYTE_BITS_ISSUE: &str = "non_byte_bits_target_unsupported_not_yet";
const WIDE_BITS_ISSUE: &str = "wide_bits_target_unsupported_not_yet";

/// Level of raw-bits admission on a target.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BitsAdmission {
    None,
    ByteAlignedUpTo64,
    ByteAlignedUpTo64WithPageBlock,
    ByteAlignedUpTo128,
    UpTo64,
    All,
}

/// Target admission level for authored raw-bits types.
///
/// This is independent of feature availability and does not inspect lowering.
/// C and Metal validate their supported carriers and conversions in their
/// respective backends; the Faber path preserves source form, and the
/// interpreter route does not use HIR source emission.
fn target_bits_admission(target: Target) -> BitsAdmission {
    if target.is_python() {
        return BitsAdmission::ByteAlignedUpTo64WithPageBlock;
    }
    match target {
        Target::HirFaber | Target::MirStepper | Target::MirClif => BitsAdmission::All,
        Target::MirMetal => BitsAdmission::UpTo64,
        Target::HirRust => BitsAdmission::ByteAlignedUpTo128,
        Target::HirTypeScript => BitsAdmission::ByteAlignedUpTo64WithPageBlock,
        Target::HirGo | Target::HirC | Target::HirSwift | Target::MirWasm => {
            BitsAdmission::ByteAlignedUpTo64
        }
        _ => BitsAdmission::None,
    }
}

/// Reject an authored raw-bits marker on a target outside the admission list.
///
/// A seeded byte-list carrier alone does not cause rejection. If several widths
/// were authored, the diagnostic names the narrowest recorded width. Success
/// proves only this policy check, not backend availability or conversion support.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `bits_type_unsupported_on_target` (or
/// `non_byte_bits_target_unsupported_not_yet` for non-byte `bits[W]` /
/// `wide_bits_target_unsupported_not_yet` for wide `bits[W]` beyond the target's
/// maximum width), the marker, and the target's canonical CLI spelling when an authored
/// width is refused.
pub fn reject_bits_type(types: &TypeTable, target: Target) -> Result<(), CodegenError> {
    match target_bits_admission(target) {
        BitsAdmission::None => {
            // `first_authored_bits` names only a written raw-bits marker: the seeded
            // `lista<b8>` behind the `octeti` word is not one.
            let Some(marker) = types.first_authored_bits().map(BitsWidth::faber_marker) else {
                return Ok(());
            };
            Err(CodegenError::not_yet(
                format!("the raw-bits type `{marker}` has no carrier on the {target} target"),
                vec![
                    DiagnosticArg::new("issue", ISSUE),
                    DiagnosticArg::new("type", marker),
                    DiagnosticArg::new("target", target.as_str()),
                ],
            ))
        }
        BitsAdmission::ByteAlignedUpTo64 => {
            if let Some(width) = types.first_wide_bits() {
                let marker = width.faber_marker();
                return Err(CodegenError::not_yet(
                    format!(
                        "the wide raw-bits type `{marker}` is not yet supported on the {target} target"
                    ),
                    vec![
                        DiagnosticArg::new("issue", WIDE_BITS_ISSUE),
                        DiagnosticArg::new("type", marker),
                        DiagnosticArg::new("target", target.as_str()),
                    ],
                ));
            }
            if let Some(width) = types.first_non_byte_bits() {
                let marker = width.faber_marker();
                return Err(CodegenError::not_yet(
                    format!(
                        "the non-byte-aligned raw-bits type `{marker}` is not yet supported on the {target} target"
                    ),
                    vec![
                        DiagnosticArg::new("issue", NON_BYTE_BITS_ISSUE),
                        DiagnosticArg::new("type", marker),
                        DiagnosticArg::new("target", target.as_str()),
                    ],
                ));
            }
            Ok(())
        }
        BitsAdmission::ByteAlignedUpTo64WithPageBlock => {
            // TS/Python admit `bits[1024]` only as the `pages[N]` block carrier
            // paired with an authored pages type; any other wide width refuses.
            let pages_present = types.first_authored_pages().is_some();
            let page_block_ok = pages_present && !types.authored_page_width();
            let unsupported_wide = (0..types.type_count()).find_map(|index| {
                let id = TypeId(u32::try_from(index).ok()?);
                match types.get(id) {
                    Type::Bits(width)
                        if width.is_wide()
                            && !(page_block_ok && *width == BitsWidth::Width(1024)) =>
                    {
                        Some(*width)
                    }
                    _ => None,
                }
            });
            if let Some(width) = unsupported_wide {
                let marker = width.faber_marker();
                return Err(CodegenError::not_yet(
                    format!(
                        "the wide raw-bits type `{marker}` is not yet supported on the {target} target"
                    ),
                    vec![
                        DiagnosticArg::new("issue", WIDE_BITS_ISSUE),
                        DiagnosticArg::new("type", marker),
                        DiagnosticArg::new("target", target.as_str()),
                    ],
                ));
            }
            if let Some(width) = types
                .first_non_byte_bits()
                .filter(|w| !(page_block_ok && *w == BitsWidth::Width(1024)))
            {
                let marker = width.faber_marker();
                return Err(CodegenError::not_yet(
                    format!(
                        "the non-byte-aligned raw-bits type `{marker}` is not yet supported on the {target} target"
                    ),
                    vec![
                        DiagnosticArg::new("issue", NON_BYTE_BITS_ISSUE),
                        DiagnosticArg::new("type", marker),
                        DiagnosticArg::new("target", target.as_str()),
                    ],
                ));
            }
            Ok(())
        }
        BitsAdmission::ByteAlignedUpTo128 => {
            // `w32` (`bits[1024]`) is the 128-byte block carrier (`[u32; 32]`) paired with
            // `faber::Paginae<N>` on `HirRust`; every other `> 128`-bit width stays refused,
            // even when `bits[1024]` was interned earlier in the same type table.
            let pages_present = types.first_authored_pages().is_some();
            let unsupported_wide = types.first_over_128_bits().and_then(|first| {
                if !(pages_present
                    && first == BitsWidth::Width(1024)
                    && !types.authored_page_width())
                {
                    return Some(first);
                }
                (0..types.type_count()).find_map(|index| {
                    let id = TypeId(u32::try_from(index).ok()?);
                    match types.get(id) {
                        Type::Bits(width)
                            if width.is_over_128() && *width != BitsWidth::Width(1024) =>
                        {
                            Some(*width)
                        }
                        _ => None,
                    }
                })
            });
            if let Some(width) = unsupported_wide {
                let marker = width.faber_marker();
                return Err(CodegenError::not_yet(
                    format!(
                        "the wide raw-bits type `{marker}` is not yet supported on the {target} target"
                    ),
                    vec![
                        DiagnosticArg::new("issue", WIDE_BITS_ISSUE),
                        DiagnosticArg::new("type", marker),
                        DiagnosticArg::new("target", target.as_str()),
                    ],
                ));
            }
            if let Some(width) = types.first_non_byte_up_to_128_bits() {
                let marker = width.faber_marker();
                return Err(CodegenError::not_yet(
                    format!(
                        "the non-byte-aligned raw-bits type `{marker}` is not yet supported on the {target} target"
                    ),
                    vec![
                        DiagnosticArg::new("issue", NON_BYTE_BITS_ISSUE),
                        DiagnosticArg::new("type", marker),
                        DiagnosticArg::new("target", target.as_str()),
                    ],
                ));
            }
            Ok(())
        }
        BitsAdmission::UpTo64 => {
            if let Some(width) = types.first_wide_bits() {
                let marker = width.faber_marker();
                return Err(CodegenError::not_yet(
                    format!(
                        "the wide raw-bits type `{marker}` is not yet supported on the {target} target"
                    ),
                    vec![
                        DiagnosticArg::new("issue", WIDE_BITS_ISSUE),
                        DiagnosticArg::new("type", marker),
                        DiagnosticArg::new("target", target.as_str()),
                    ],
                ));
            }
            Ok(())
        }
        BitsAdmission::All => Ok(()),
    }
}

const LIST_DECODE_ISSUE: &str = "bits_conversion_unsupported_on_target";

/// Return `(is_raw_bits, fixed_width_in_bits)` after peeling the element type.
///
/// An unknown width is `None`, including unsized numeric and nonnumeric types;
/// the boolean distinguishes raw-bit carriers from equally wide numeric ones.
fn element_bits(types: &TypeTable, ty: TypeId) -> (bool, Option<u32>) {
    use radix_types::NumericWidth as W;
    let ty = types.peel_access_marker(ty).1;
    match types.get(ty) {
        Type::Bits(width) => (true, Some(width.bits())),
        Type::SizedNumeric(_, width) => (
            false,
            match width {
                W::I8 | W::U8 => Some(8),
                W::I16 | W::U16 | W::F16 | W::BF16 => Some(16),
                W::I32 | W::U32 | W::F32 => Some(32),
                W::I64 | W::U64 | W::F64 | W::D64 => Some(64),
                W::SignedBits(bits) | W::UnsignedBits(bits) => Some(u32::from(*bits)),
                W::FloatBits(format) => Some(u32::from(format.total_bits())),
                W::DecimalBits(format) => Some(u32::from(format.bits())),
                W::Inf => None,
            },
        ),
        _ => (false, None),
    }
}

/// Diagnostic spelling for a peeled element type; not a source serializer.
fn element_label(types: &TypeTable, ty: TypeId) -> String {
    let ty = types.peel_access_marker(ty).1;
    match types.get(ty) {
        Type::Bits(width) => width.faber_marker().into_owned(),
        Type::SizedNumeric(_, width) => format!("{width:?}").to_lowercase(),
        Type::Primitive(primitive) => format!("{primitive:?}").to_lowercase(),
        other => format!("{other:?}"),
    }
}

/// Label two unbounded list types needing a raw-bits width-change check.
///
/// Both IDs must belong to `types`. At least one peeled element must be raw
/// bits. Equal known widths return `None`; an unknown width on the other side
/// still matches. Non-array pairs and numeric-only pairs also return `None`.
/// This probe does not inspect an endian hint or validate conversion legality.
#[must_use]
pub fn list_width_change(
    types: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<(String, String)> {
    let (Type::Array(from), Type::Array(to)) = (
        types.get(types.peel_access_marker(source).1),
        types.get(types.peel_access_marker(target).1),
    ) else {
        return None;
    };
    let ((from_bits, from_width), (to_bits, to_width)) =
        (element_bits(types, *from), element_bits(types, *to));
    if !(from_bits || to_bits) {
        return None;
    }
    if matches!((from_width, to_width), (Some(a), Some(b)) if a == b) {
        return None;
    }
    Some((
        format!("list<{}>", element_label(types, *from)),
        format!("list<{}>", element_label(types, *to)),
    ))
}

/// Refuse a hinted raw-bits list width change recognized by [`list_width_change`].
///
/// Byte-stream regrouping cannot be replaced with a per-element numeric cast.
/// Callers with a suitable lowering omit this refusal; this function has no
/// target allowlist. `backend` is copied verbatim into the diagnostic. A missing
/// source type or absent endian hint returns success, leaving typing to analysis.
///
/// # Errors
///
/// Returns a [`CodegenError`] (`bits_conversion_unsupported_on_target`) for a
/// width-changing list conversion with an endian hint.
pub fn reject_list_width_decode(
    types: &TypeTable,
    source: Option<TypeId>,
    target: TypeId,
    has_endian_hint: bool,
    backend: &str,
) -> Result<(), CodegenError> {
    if !has_endian_hint {
        return Ok(());
    }
    let Some(source) = source else {
        return Ok(());
    };
    let Some((from, to)) = list_width_change(types, source, target) else {
        return Ok(());
    };
    Err(CodegenError::not_yet(
        format!(
            "the conversion `{from}` to `{to}` through a byte order (`via le` or `via be`) \
             is not supported on the {backend} target yet"
        ),
        vec![
            DiagnosticArg::new("issue", LIST_DECODE_ISSUE),
            DiagnosticArg::new("from", from),
            DiagnosticArg::new("to", to),
            DiagnosticArg::new("target", backend),
        ],
    ))
}

/// Label a conversion between an unbounded raw-bits list and text, either way.
///
/// IDs must belong to `types`; aliases and one access marker are peeled on
/// each side and on list elements. Returns `None` for every other pair. Any raw
/// bits width matches, including `b64`: this is a refusal probe, not a guarantee
/// that the width has a text encoding. Returned labels use `list<...>` and
/// `string` for diagnostics, independently of reader locale.
#[must_use]
pub fn list_text_conversion(
    types: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<(String, String)> {
    let side = |ty: TypeId| match types.get(types.peel_access_marker(ty).1) {
        Type::Array(element) => element_bits(types, *element)
            .0
            .then(|| (true, format!("list<{}>", element_label(types, *element)))),
        Type::Primitive(Primitive::String) => Some((false, "string".to_owned())),
        _ => None,
    };
    let ((from_list, from), (to_list, to)) = (side(source)?, side(target)?);
    (from_list != to_list).then_some((from, to))
}

/// Recognize exactly the unbounded `lista<b8>`/text pair in either direction.
///
/// Uses the same arena and peeling rules as [`list_text_conversion`]. An emitter
/// with UTF-8 support can exempt this pair while refusing other raw-bits widths;
/// this predicate itself neither validates nor performs UTF-8 conversion.
#[must_use]
pub fn is_byte_text_conversion(types: &TypeTable, source: TypeId, target: TypeId) -> bool {
    let bytes = |ty: TypeId| match types.get(types.peel_access_marker(ty).1) {
        Type::Array(element) => matches!(
            types.get(types.peel_access_marker(*element).1),
            Type::Bits(width) if width.bits() == 8
        ),
        _ => false,
    };
    let text = |ty: TypeId| {
        matches!(
            types.get(types.peel_access_marker(ty).1),
            Type::Primitive(Primitive::String)
        )
    };
    (bytes(source) && text(target)) || (text(source) && bytes(target))
}

/// Refuse a pair recognized by [`list_text_conversion`] for the named backend.
///
/// Stringification and carrier casts are not text encoding or decoding. Callers
/// choose which pairs their backend implements before applying this refusal.
/// `backend` is used verbatim; `source == None` returns success without a check.
///
/// # Errors
///
/// Returns a [`CodegenError`] (`bits_conversion_unsupported_on_target`) for a
/// list-of-bits and text conversion.
pub fn reject_list_text_conversion(
    types: &TypeTable,
    source: Option<TypeId>,
    target: TypeId,
    backend: &str,
) -> Result<(), CodegenError> {
    let Some(source) = source else {
        return Ok(());
    };
    let Some((from, to)) = list_text_conversion(types, source, target) else {
        return Ok(());
    };
    Err(CodegenError::not_yet(
        format!(
            "the conversion `{from}` to `{to}` (UTF-8, UTF-16 or UTF-32 text) \
             is not supported on the {backend} target yet"
        ),
        vec![
            DiagnosticArg::new("issue", LIST_DECODE_ISSUE),
            DiagnosticArg::new("from", from),
            DiagnosticArg::new("to", to),
            DiagnosticArg::new("target", backend),
        ],
    ))
}

#[cfg(test)]
#[path = "bits_gate_test.rs"]
mod tests;
