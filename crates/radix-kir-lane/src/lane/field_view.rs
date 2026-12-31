//! Lane-side classification and deliberate target refusals for bounded scalar
//! domain-indexed fields (`#4459`).
//!
//! Compact and positional masked views over native dense scalars map directly to
//! their existing scalar KIR buffer cell type. Mapping-point elements/domains
//! (`#4460`) and writable bit-packed words (`#4458`) are refused by name.

use super::types::{internal, not_yet, resolve_id};
use crate::{LowerError, RefusalClass};
use radix_kir::ScalarType;
use radix_kir_plan::{ScalarFieldViewDescriptor, ScalarFieldViewError};
use radix_types::{CompactScalarFieldKind, FieldLayout, SpaceRef, TypeId, TypeTable};

/// Validated KIR buffer binding metadata for one bounded scalar field parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KirFieldBinding {
    /// Underlying dense scalar cell type of the backing buffer.
    pub cell: ScalarType,
    /// Handle-free descriptor validated against the domain and element layout.
    pub descriptor: ScalarFieldViewDescriptor,
}

/// Map a [`CompactScalarFieldKind`] to its exact KIR scalar cell type.
#[must_use]
pub const fn scalar_field_kir_cell(kind: CompactScalarFieldKind) -> ScalarType {
    match kind {
        CompactScalarFieldKind::F32 => ScalarType::F32,
        CompactScalarFieldKind::F64 => ScalarType::F64,
        CompactScalarFieldKind::I32 => ScalarType::I32,
        CompactScalarFieldKind::I64 => ScalarType::I64,
        CompactScalarFieldKind::U8 => ScalarType::U8,
        CompactScalarFieldKind::U32 => ScalarType::U32,
        CompactScalarFieldKind::U64 => ScalarType::U64,
        CompactScalarFieldKind::Bool => ScalarType::Bool,
    }
}

/// Classify and validate a device field parameter for lane-kernel lowering.
///
/// # Errors
/// Returns named [`LowerError::Unsupported`] refusals for mapping-point elements/domains
/// (`#4460`), bit-packed word RMW writes (`#4458`), non-positional masked domains, and
/// other unsupported element types.
pub fn lower_scalar_field_binding(
    types: &TypeTable,
    domain: &SpaceRef,
    element: TypeId,
    layout: FieldLayout,
    field_id: u64,
    semantic_version: u64,
    writable: bool,
) -> Result<KirFieldBinding, LowerError> {
    let resolved = resolve_id(types, element);
    if matches!(types.get(resolved), radix_types::Type::Point(_)) {
        return Err(not_yet(
            "mapping-point device field element codec belongs to #4460",
        ));
    }
    if writable && radix_types::space_mapping::is_mapping_ref(domain, types) {
        return Err(not_yet(
            "mapping-domain device field lowering belongs to #4460",
        ));
    }
    if let radix_types::Type::SizedNumeric(radix_types::Primitive::Int, width) = types.get(resolved)
        && radix_mir::non_native_int_width(*width).is_some()
        && writable
    {
        return Err(LowerError::Unsupported {
            form: "packed-word writable field lane RMW conflict remains rejected (#4458)"
                .to_owned(),
            class: RefusalClass::Impossible,
        });
    }
    let descriptor = ScalarFieldViewDescriptor::from_domain(
        types,
        domain,
        resolved,
        layout,
        field_id,
        semantic_version,
        writable,
    )
    .map_err(|err| match err {
        ScalarFieldViewError::MappingDomain => {
            not_yet("mapping-domain device field lowering belongs to #4460")
        }
        ScalarFieldViewError::UnsupportedElement => {
            not_yet("non-scalar device field element lowering is not implemented yet")
        }
        ScalarFieldViewError::NotPositional => {
            not_yet("non-positional masked device field domain is not supported")
        }
        ScalarFieldViewError::LayoutInvalid => {
            not_yet("device field layout exceeds supported bounds or overflows")
        }
        ScalarFieldViewError::InvalidSemanticVersion => {
            internal("device field descriptor requires a nonzero semantic version")
        }
        ScalarFieldViewError::ShapeMismatch { .. }
        | ScalarFieldViewError::MaskLengthMismatch { .. }
        | ScalarFieldViewError::MaskDisagreement { .. } => {
            internal("unexpected backing error while validating field descriptor")
        }
    })?;
    Ok(KirFieldBinding {
        cell: scalar_field_kir_cell(descriptor.kind),
        descriptor,
    })
}

#[cfg(test)]
#[path = "field_view_test.rs"]
mod field_view_test;
