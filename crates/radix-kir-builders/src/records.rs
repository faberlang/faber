//! KIR record layouts from MIR's record layout resolver.
//!
//! `radix_mir_core::resolve_struct_layout` is the single source of record offsets
//! for the kernel ABI, record projections and the runner's row codec. KIR owns
//! its [`Record`] type (so `radix-kir` has no MIR edge), and this module is
//! the one translation: field order, offsets, sizes and alignment are taken
//! from the resolver unchanged and the field types are mapped to KIR types.
//!
//! What has no KIR type is refused by name ([`LowerError::RecordField`]):
//! `f16` (KIR has `bf16` for storage but no `f16`), an inline fixed-size
//! array field (a bounded scalar row, whose byte size is more than one
//! element): [`radix_kir::Type`] has no array member, and a nested record
//! field (nested KIR lowering is a follow-up). The resolver itself already
//! refuses `bool`, `f64`, text, tensors and nullable fields; those arrive as
//! [`LowerError::Layout`].

use crate::{LowerError, RefusalClass};
use radix_kir::types::{Field, VectorWidth};
use radix_kir::{Record, ScalarType, Type};
use radix_mir_core::{
    MirDeviceViewElement, MirScalarLayout, MirStructField, MirStructLayout, MirType,
    MirValidationContext, resolve_struct_layout,
};

/// The KIR scalar for a MIR scalar layout, or the reason there is none.
#[doc(hidden)]
pub fn scalar(layout: MirScalarLayout) -> Result<ScalarType, &'static str> {
    match layout {
        MirScalarLayout::F32 => Ok(ScalarType::F32),
        MirScalarLayout::F16 => Ok(ScalarType::F16),
        MirScalarLayout::Bf16 => Ok(ScalarType::Bf16),
        MirScalarLayout::I8 => Ok(ScalarType::I8),
        MirScalarLayout::I16 => Ok(ScalarType::I16),
        MirScalarLayout::I32 => Ok(ScalarType::I32),
        MirScalarLayout::I64 => Ok(ScalarType::I64),
        MirScalarLayout::U8 => Ok(ScalarType::U8),
        MirScalarLayout::U16 => Ok(ScalarType::U16),
        MirScalarLayout::U32 => Ok(ScalarType::U32),
        MirScalarLayout::U64 => Ok(ScalarType::U64),
        MirScalarLayout::F64 => Ok(ScalarType::F64),
        MirScalarLayout::Bool => Ok(ScalarType::Bool),
        MirScalarLayout::D64 => Ok(ScalarType::I64),
        MirScalarLayout::I128
        | MirScalarLayout::U128
        | MirScalarLayout::Magnus
        | MirScalarLayout::WideLimbs
        | MirScalarLayout::Rational => Err("this scalar has no KIR record field type"),
    }
}

fn field_type(field: &MirStructField) -> Result<Type, &'static str> {
    match field.element {
        MirDeviceViewElement::Scalar(layout) => {
            let ty = scalar(layout)?;
            if field.size == ty.size_bytes() {
                Ok(Type::Scalar(ty))
            } else {
                Err("an inline fixed-size array field has no KIR type")
            }
        }
        MirDeviceViewElement::Vector(vector) => {
            let elem = scalar(vector.element)?;
            let width = match vector.width {
                2 => VectorWidth::W2,
                4 => VectorWidth::W4,
                _ => return Err("only vectors of width 2 and 4 have a KIR type"),
            };
            let ty = Type::Vector { elem, width };
            if field.size == ty.size_bytes() {
                Ok(ty)
            } else {
                Err("a vector field whose size is not its element size times its width")
            }
        }
        MirDeviceViewElement::Record(_) => Err("a nested record field has no KIR type"),
        // A bit-packed integer element is a tensor fact (prior work Phase 2); it is
        // never a struct field, so it has no KIR record type.
        MirDeviceViewElement::PackedInt { .. } => Err("a packed-integer field has no KIR type"),
    }
}

/// Build the KIR record `name` from a resolved layout. `field_names` are the
/// field names in declaration order (one per layout field).
///
/// # Errors
///
/// [`LowerError::RecordField`] for a field with no KIR type, or when the name
/// list does not match the layout.
pub fn record_from_layout<N: AsRef<str>>(
    name: &str,
    layout: &MirStructLayout,
    field_names: &[N],
) -> Result<Record, LowerError> {
    if field_names.len() != layout.fields.len() {
        return Err(LowerError::RecordField {
            field: name.to_owned(),
            reason: "the field name list does not match the layout",
            class: RefusalClass::Internal,
        });
    }
    let mut fields = Vec::with_capacity(layout.fields.len());
    for (field, field_name) in layout.fields.iter().zip(field_names) {
        let field_name = field_name.as_ref().to_owned();
        let ty = field_type(field).map_err(|reason| LowerError::RecordField {
            field: field_name.clone(),
            reason,
            class: RefusalClass::Impossible,
        })?;
        fields.push(Field {
            name: field_name,
            offset: field.offset,
            ty,
        });
    }
    let record = Record {
        name: name.to_owned(),
        size: layout.size,
        align: layout.align,
        fields,
    };
    if !record.is_consistent() {
        return Err(LowerError::RecordField {
            field: name.to_owned(),
            reason: "the resolved layout is not a consistent KIR record",
            class: RefusalClass::Internal,
        });
    }
    Ok(record)
}

/// Resolve the record layout of the genus type `ty` with MIR's resolver and
/// build its KIR record, naming fields through the context's interner.
///
/// # Errors
///
/// [`LowerError::Layout`] when the resolver refuses the genus,
/// [`LowerError::NoInterner`] when the context has no interner, and
/// [`LowerError::RecordField`] as for [`record_from_layout`].
pub fn record_for_genus(
    name: &str,
    ty: MirType,
    ctx: &MirValidationContext<'_>,
) -> Result<Record, LowerError> {
    record_for_genus_fields(name, ty, None, ctx)
}

/// Resolve either the full genus layout or a selected subset of uniform fields
/// (`uniform_fields == Some(...)`) into a KIR record, naming fields through
/// the context's interner.
///
/// # Errors
///
/// [`LowerError::Layout`] when the resolver refuses the genus,
/// [`LowerError::NoInterner`] when the context has no interner, and
/// [`LowerError::RecordField`] as for [`record_from_layout`].
pub fn record_for_genus_fields(
    name: &str,
    ty: MirType,
    uniform_fields: Option<&[radix_lexer::Symbol]>,
    ctx: &MirValidationContext<'_>,
) -> Result<Record, LowerError> {
    let layout = match uniform_fields {
        Some(fields) => radix_mir_core::resolve_struct_uniform_layout(ty, ctx, fields)?,
        None => resolve_struct_layout(ty, ctx)?,
    };
    let interner = ctx.interner.as_interner().ok_or(LowerError::NoInterner)?;
    record_from_resolved_layout(name, &layout, interner)
}

fn record_from_resolved_layout(
    name: &str,
    layout: &MirStructLayout,
    interner: &radix_lexer::Interner,
) -> Result<Record, LowerError> {
    let mut fields = Vec::with_capacity(layout.fields.len());
    for field in &layout.fields {
        let field_name = interner.resolve(field.name).to_owned();
        let ty = match field.element {
            MirDeviceViewElement::Record(_) => {
                let nested_layout =
                    field
                        .nested_layout
                        .as_deref()
                        .ok_or_else(|| LowerError::RecordField {
                            field: field_name.clone(),
                            reason: "the resolved nested record has no layout",
                            class: RefusalClass::Internal,
                        })?;
                let nested_name = format!("{name}_{field_name}");
                Type::Record(record_from_resolved_layout(
                    &nested_name,
                    nested_layout,
                    interner,
                )?)
            }
            _ => field_type(field).map_err(|reason| LowerError::RecordField {
                field: field_name.clone(),
                reason,
                class: RefusalClass::Impossible,
            })?,
        };
        fields.push(Field {
            name: field_name,
            offset: field.offset,
            ty,
        });
    }
    let record = Record {
        name: name.to_owned(),
        size: layout.size,
        align: layout.align,
        fields,
    };
    if !record.is_consistent() {
        return Err(LowerError::RecordField {
            field: name.to_owned(),
            reason: "the resolved layout is not a consistent KIR record",
            class: RefusalClass::Internal,
        });
    }
    Ok(record)
}

#[cfg(test)]
#[path = "records_test.rs"]
mod tests;
