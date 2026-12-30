//! Typed `ConversioFault` delivery for Swift conversion failures.
//!
//! A conversion site whose active error channel (`current_err_ty`: a handler
//! binding or a failable function's declared error type) is the built-in
//! `ConversioFault` union — directly, or as a member of a tagged value union —
//! throws the fault member itself instead of the text-channel
//! `FaberRuntimeError.error(...)` payload. The member conforms to `Error`, so
//! the catch binding for a direct channel casts the caught error straight to
//! `ConversioFault`, and the catch reconstruction for a union channel re-wraps
//! the member into the union carrier. Every other channel keeps its existing
//! text, trap, or recovery spelling.
//!
//! Validation mirrors the Rust emitter's analogue
//! (`emitters-rs/rust/src/expr/conversion_outcome.rs`): the type must be an
//! enum named `ConversioFault` carrying both `Failed` and `OutOfRange`
//! variants, each with exactly a string `from` and a string `to` field. A
//! same-named enum of any other shape is not a fault channel.

use radix_codegen_shared::CodeWriter;
use radix_types::{Primitive, Type, TypeId};

use crate::SwiftCodegen;

/// Which `ConversioFault` variant a conversion failure carries.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FaultVariant {
    Failed,
    OutOfRange,
}

impl FaultVariant {
    fn name(self) -> &'static str {
        match self {
            Self::Failed => "Failed",
            Self::OutOfRange => "OutOfRange",
        }
    }
}

/// A validated `ConversioFault` channel: the enum's Swift path plus each
/// variant's payload labels in declaration order (Swift requires labeled
/// associated values in declaration order, so a `to`-first declaration is
/// spelled `to:` before `from:`).
pub(crate) struct ConversioFaultTarget {
    enum_path: String,
    failed_labels: Vec<(String, bool)>,
    out_of_range_labels: Vec<(String, bool)>,
}

/// Peel alias and reference wrappers, as every other Swift channel check does.
fn resolved_type(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> TypeId {
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            _ => return ty,
        }
    }
}

fn is_string_type(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    matches!(
        codegen.types.get(resolved_type(codegen, ty)),
        Type::Primitive(Primitive::String)
    )
}

/// The label list of one variant when it carries exactly string `from`/`to`
/// fields: `(swift_ident, is_from)` in declaration order.
fn variant_labels(
    codegen: &SwiftCodegen<'_>,
    commune_fields: &[radix_hir::HirVariantField],
    variant: &radix_hir::HirVariant,
) -> Option<Vec<(String, bool)>> {
    let fields: Vec<&radix_hir::HirVariantField> =
        commune_fields.iter().chain(variant.fields.iter()).collect();
    if fields.len() != 2 {
        return None;
    }
    let mut labels = Vec::with_capacity(2);
    let mut has_from = false;
    let mut has_to = false;
    for field in fields {
        if !is_string_type(codegen, field.ty) {
            return None;
        }
        let is_from = match codegen.resolve_symbol(field.name) {
            "from" => {
                has_from = true;
                true
            }
            "to" => {
                has_to = true;
                false
            }
            _ => return None,
        };
        labels.push((codegen.resolve_ident(field.name).into_owned(), is_from));
    }
    (has_from && has_to).then_some(labels)
}

/// The validated fault target for `ty` itself when it is the built-in
/// `ConversioFault` enum shape.
pub(crate) fn fault_target_for_enum(
    codegen: &SwiftCodegen<'_>,
    ty: TypeId,
) -> Option<ConversioFaultTarget> {
    let resolved = resolved_type(codegen, ty);
    let Type::Enum(def_id) = codegen.types.get(resolved) else {
        return None;
    };
    let def_id = *def_id;
    let enum_item = codegen.enum_item(def_id)?;
    if codegen.resolve_symbol(enum_item.name) != "ConversioFault" {
        return None;
    }
    let mut failed_labels = None;
    let mut out_of_range_labels = None;
    for variant in &enum_item.variants {
        let Some(labels) = variant_labels(codegen, &enum_item.commune_fields, variant) else {
            continue;
        };
        match codegen.resolve_symbol(variant.name) {
            "Failed" => failed_labels = Some(labels),
            "OutOfRange" => out_of_range_labels = Some(labels),
            _ => {}
        }
    }
    let enum_path = crate::types::type_to_swift(codegen, resolved).ok()?;
    Some(ConversioFaultTarget {
        enum_path,
        failed_labels: failed_labels?,
        out_of_range_labels: out_of_range_labels?,
    })
}

/// The fault target of the active error channel, when it resolves directly to
/// `ConversioFault` or to a tagged union carrying it.
pub(crate) fn enclosing_conversio_fault_target(
    codegen: &SwiftCodegen<'_>,
) -> Option<ConversioFaultTarget> {
    let err_ty = codegen.current_err_ty()?;
    if let Some(target) = fault_target_for_enum(codegen, err_ty) {
        return Some(target);
    }
    let members = codegen.union_members_for_type(err_ty)?;
    // Only a tagged carrier re-wraps a thrown member at the catch (the union
    // reconstruction in `write_catch_binding`); a nullable or shared-protocol
    // union has no such reconstruction, so it keeps its existing channel.
    codegen.union_carrier_name_for(&members)?;
    members
        .iter()
        .find_map(|member| fault_target_for_enum(codegen, *member))
}

/// The fault-text name of a conversion target type (mirroring the Rust
/// emitter's parse target names and this backend's `valor_target_name`):
/// integer widths — `inf` included — read `integer`, floats read `float`.
pub(crate) fn fault_target_name(codegen: &SwiftCodegen<'_>, target_ty: TypeId) -> &'static str {
    match codegen.ty(resolved_type(codegen, target_ty)) {
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned) => "integer",
        Type::Primitive(Primitive::Float) => "float",
        Type::Primitive(Primitive::String) => "text",
        Type::Primitive(Primitive::Bool) => "bool",
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => "decimal",
        Type::SizedNumeric(Primitive::Int, _) => "integer",
        Type::SizedNumeric(Primitive::Float, _) => "float",
        Type::ModularWord(_) | Type::SaturatingWord(_) => "integer",
        _ => "target",
    }
}

/// Write `throw <Enum>.<Variant>(<labels...>)` for one failure. `from`/`to`
/// are the conversion site's fixed type names; the offending runtime value is
/// not carried, matching the fault union's own contract.
pub(crate) fn write_throw(
    writer: &mut CodeWriter,
    target: &ConversioFaultTarget,
    variant: FaultVariant,
    from: &str,
    to: &str,
) {
    let labels = match variant {
        FaultVariant::Failed => &target.failed_labels,
        FaultVariant::OutOfRange => &target.out_of_range_labels,
    };
    writer.write("throw ");
    writer.write(&target.enum_path);
    writer.write(".");
    writer.write(variant.name());
    writer.write("(");
    for (index, (ident, is_from)) in labels.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        writer.write(ident);
        writer.write(": ");
        writer.write(&super::literal::escape_swift_string(if *is_from {
            from
        } else {
            to
        }));
    }
    writer.write(")");
}

#[cfg(test)]
#[path = "conversio_fault_test.rs"]
mod tests;
