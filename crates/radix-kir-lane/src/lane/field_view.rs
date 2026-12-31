//! Lane-side classification and deliberate target refusals for bounded scalar
//! and mapping-point domain-indexed fields (`#4459`, `#4460`).
//!
//! Compact and positional masked views over native dense scalars and bounded
//! finite mapping points (`u8`, `u32`, `u64` carriers; `u16` widened to `u32`)
//! map directly to their exact scalar KIR buffer cell type. Oversized (`> u64`),
//! closure-backed, mismatched-carrier, and writable bit-packed words (`#4458`)
//! are refused by name.

use super::types::{impossible, internal, not_yet, resolve_id};
use crate::{LowerError, RefusalClass};
use radix_kir::ScalarType;
use radix_kir_plan::{ScalarFieldViewDescriptor, ScalarFieldViewError};
use radix_types::space_mapping_device::MappingSource;
use radix_types::{CompactScalarFieldKind, FieldLayout, SpaceRef, TypeId, TypeTable};

/// Validated KIR buffer binding metadata for one bounded scalar or mapping-point
/// field parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KirFieldBinding {
    /// Underlying dense scalar cell type of the backing buffer.
    pub cell: ScalarType,
    /// Handle-free descriptor validated against the domain and element/payload layout.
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

/// Classify and validate a device scalar field parameter for lane-kernel lowering.
///
/// # Errors
/// Returns named [`LowerError::Unsupported`] refusals for mapping-point elements
/// (use [`lower_mapping_point_field_binding`]), bit-packed word RMW writes (`#4458`),
/// non-positional masked domains, and other unsupported element types.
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
    .map_err(map_field_view_error)?;
    Ok(KirFieldBinding {
        cell: scalar_field_kir_cell(descriptor.kind),
        descriptor,
    })
}

/// Classify and validate a device field parameter carrying bounded finite
/// mapping-point elements (`field<D, point<M>>`, `#4460`).
///
/// Maps `M` to its canonical unsigned dense KIR buffer cell (`ScalarType::U8`,
/// `ScalarType::U32`, or `ScalarType::U64`; `u16` widens to `u32`). Refuses
/// oversized (`> 2^64`), closure-backed, mismatched-carrier, bit-packed writable,
/// non-mapping point, and mapping-domain key forms by name.
///
/// # Errors
/// Returns named [`LowerError::Unsupported`] refusals for any rejected width,
/// source, carrier, or domain contract.
#[allow(clippy::too_many_arguments)]
pub fn lower_mapping_point_field_binding(
    types: &TypeTable,
    domain: &SpaceRef,
    element: TypeId,
    backing_carrier_ty: Option<TypeId>,
    source: MappingSource,
    layout: FieldLayout,
    field_id: u64,
    semantic_version: u64,
    writable: bool,
) -> Result<KirFieldBinding, LowerError> {
    let resolved = resolve_id(types, element);
    let resolved_carrier = backing_carrier_ty.map(|ty| resolve_id(types, ty));
    if let Some(carrier_ty) = resolved_carrier
        && let radix_types::Type::SizedNumeric(radix_types::Primitive::Int, width) =
            types.get(carrier_ty)
        && radix_mir::non_native_int_width(*width).is_some()
        && writable
    {
        return Err(LowerError::Unsupported {
            form: "packed-word writable mapping field lane RMW conflict remains rejected (#4458)"
                .to_owned(),
            class: RefusalClass::Impossible,
        });
    }
    let descriptor = ScalarFieldViewDescriptor::from_mapping_point_domain(
        types,
        domain,
        resolved,
        resolved_carrier,
        source,
        layout,
        field_id,
        semantic_version,
        writable,
    )
    .map_err(map_field_view_error)?;
    Ok(KirFieldBinding {
        cell: scalar_field_kir_cell(descriptor.kind),
        descriptor,
    })
}

fn map_field_view_error(err: ScalarFieldViewError) -> LowerError {
    match err {
        ScalarFieldViewError::OversizedMappingCarrier => impossible(
            "mapping-point device field carrier exceeds u64 (no arbitrary-precision/inf handle across device ABI)",
        ),
        ScalarFieldViewError::ClosureMappingRefused => {
            impossible("closure-backed mapping point cannot cross device ABI")
        }
        ScalarFieldViewError::CarrierTypeMismatch => impossible(
            "mapping-point device field backing carrier type does not match canonical unsigned width",
        ),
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
        | ScalarFieldViewError::MaskDisagreement { .. }
        | ScalarFieldViewError::NonCanonicalPayload { .. }
        | ScalarFieldViewError::AlignmentMismatch { .. } => {
            internal("unexpected backing error while validating field descriptor")
        }
    }
}

#[cfg(test)]
#[path = "field_view_test.rs"]
mod field_view_test;
