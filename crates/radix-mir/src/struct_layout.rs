//! Byte layout of plain `genus` records shared by device admission, the kernel ABI,
//! record projections, and the runner's record-row codec. General semantic-to-layout
//! classification lives in `layout`; it cannot resolve fields without validation metadata.
//!
//! `resolve_struct_layout` reads a direct struct type and the matching type/layout tables,
//! declaration-order list, field-type map, generic parameters, and optional/opaque flags in
//! `MirValidationContext`. Field symbols belong to the accompanying interner. The order list,
//! not map iteration or symbol order, determines offsets; callers must supply coherent facts.
//!
//! Admitted scalars and literal-capacity scalar arrays use their byte alignment. Vectors with
//! four-byte elements admit widths two and four, aligned to their size. Width three is refused:
//! its packed field layout would differ from the register alignment reported by `layout`.
//! Each field starts at its next aligned offset; the final size is padded to the maximum
//! field alignment and limited to `MAX_STRUCT_LAYOUT_BYTES`.
//!
//! Resolution returns a named refusal rather than guessing a representation. It allocates an
//! owned layout but does not mutate the context, emit diagnostics, or perform I/O. Type/index
//! IDs must be valid in the supplied arenas and field aliases must terminate. Cumulative padded
//! field arithmetic must fit `u32`; the size ceiling is checked only after packing. The resulting
//! layout accompanies ABI resource reflection; resolving it alone does not admit a device program.
//! Device layout admission uses it from `abi/resource.rs`, while record-row serialization lives
//! in `radix-mir-interpreter/src/dense.rs` (`RecordLayout`). Neither consumer should infer field order
//! from a map.

use crate::{
    MirDeviceVectorLayout, MirDeviceViewElement, MirLayoutKind, MirScalarLayout, MirType,
    MirValidationContext,
};
use radix_lexer::Symbol;
use radix_types::{IndexExpr, IndexId, Primitive, Type, TypeId};
use serde::{Deserialize, Serialize};

/// Maximum padded record size in bytes accepted by `resolve_struct_layout`; equality is allowed.
/// This is this resolver's admission ceiling, not a target's universal buffer or parameter limit.
pub const MAX_STRUCT_LAYOUT_BYTES: u32 = 4096;

/// One declaration-ordered field in a resolved record's byte layout.
///
/// Values returned by `resolve_struct_layout` have aligned, non-overlapping field ranges.
/// Public construction and deserialization do not themselves enforce those properties.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirStructField {
    /// Field identity in the validation context's interner, not a sort key.
    pub name: Symbol,
    /// Byte offset from the start of the record, including preceding padding.
    pub offset: u32,
    /// Field byte size, excluding padding before or after this field.
    pub size: u32,
    /// Required byte alignment; nonzero for layouts returned by the resolver.
    pub align: u32,
    /// Scalar or vector carrier; for a bounded scalar array this names the cell, not its count.
    /// Array length must be recovered from `size` and cell width or from semantic field facts;
    /// this record has no separate array-capacity tag.
    pub element: MirDeviceViewElement,
}

/// Owned layout of a plain record, usable for parameters and record-valued buffer cells.
///
/// Resolver-produced layouts retain declaration order and round the total size to `align`.
/// They contain at least one field, although zero-capacity array fields can have zero size.
/// A record consisting solely of zero-capacity arrays can therefore have size zero and a
/// nonzero alignment. This is a storage description, not proof that every ABI accepts it by value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirStructLayout {
    /// Instance fields in the order supplied by `struct_field_order`, never symbol order.
    /// Extra field-map entries absent from that order list do not appear in the layout.
    pub fields: Vec<MirStructField>,
    /// Padded record size in bytes; at most `MAX_STRUCT_LAYOUT_BYTES` on successful resolution.
    pub size: u32,
    /// Maximum field alignment in bytes, also the alignment of the whole record.
    pub align: u32,
}

/// Named reason why the shared record-layout resolver cannot supply a byte layout.
///
/// These reasons describe this resolver's admitted subset, not language-level type errors.
/// Missing arena entries and nonterminating aliases are caller errors, not refusal variants;
/// a refusal contains neither a field symbol nor a source span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StructLayoutRefusal {
    /// The type is not a `genus` (`Type::Struct`).
    NotAGenus,
    /// The genus has no recorded field facts or a declared field has no type.
    UnknownFields,
    /// The genus is opaque (runtime-owned), not a plain data record.
    OpaqueGenus,
    /// A genus with no instance fields.
    EmptyGenus,
    /// A scalar boolean has no admitted record-field encoding here.
    Bool,
    /// A double-precision field is outside the admitted record scalar set.
    F64,
    /// An inline nested struct would require recursive record layout.
    NestedGenus,
    /// A generic genus, a generic type parameter, or `Type::Applied`.
    Generic,
    /// A positional tuple field has no record-field layout here.
    Tuple,
    /// A structural record field has no record-field layout here.
    Record,
    /// An unbounded or ranged array field is not a fixed scalar row.
    List,
    /// A map or ledger requires runtime-owned storage.
    Map,
    /// A set requires runtime-owned storage.
    Set,
    /// A dense or sparse tensor field is not an inline scalar/vector field.
    Tensor,
    /// A `sponte` (optional) or nullable (`T ∪ none`) field.
    Nullable,
    /// Text, ASCII, or character fields are not admitted record data.
    Text,
    /// A width-three vector field, refused before scalar-element classification. The packed
    /// 12-byte/align-4 representation is only exercised by the test-only packer.
    Vec3PackedNotYet,
    /// The struct exceeds [`MAX_STRUCT_LAYOUT_BYTES`].
    TooLarge,
    /// Any other field type with no admitted device layout.
    UnsupportedField,
}

impl StructLayoutRefusal {
    /// Stable machine-readable identifier for this refusal, independent of its prose.
    /// Never includes a field name, source span, or localized detail.
    #[must_use]
    pub fn identifier(self) -> &'static str {
        match self {
            Self::NotAGenus => "not_a_genus",
            Self::UnknownFields => "unknown_fields",
            Self::OpaqueGenus => "opaque_genus",
            Self::EmptyGenus => "empty_genus",
            Self::Bool => "bool",
            Self::F64 => "f64",
            Self::NestedGenus => "nested_genus",
            Self::Generic => "generic",
            Self::Tuple => "tuple",
            Self::Record => "record",
            Self::List => "list",
            Self::Map => "map",
            Self::Set => "set",
            Self::Tensor => "tensor",
            Self::Nullable => "nullable",
            Self::Text => "text",
            Self::Vec3PackedNotYet => "vec3_packed_not_yet",
            Self::TooLarge => "too_large",
            Self::UnsupportedField => "unsupported_field",
        }
    }

    /// Fixed lowercase explanation used by `Display`; no record or field identity is included.
    /// Prefer [`Self::identifier`] when a consumer needs a machine-readable category.
    #[must_use]
    pub fn reason(self) -> &'static str {
        match self {
            Self::NotAGenus => "not a genus",
            Self::UnknownFields => "genus field facts are missing",
            Self::OpaqueGenus => "opaque genus",
            Self::EmptyGenus => "empty genus",
            Self::Bool => "bool field",
            Self::F64 => "f64 field",
            Self::NestedGenus => "nested genus field",
            Self::Generic => "generic field or genus",
            Self::Tuple => "tuple field",
            Self::Record => "record field",
            Self::List => "list field",
            Self::Map => "map field",
            Self::Set => "set field",
            Self::Tensor => "tensor field",
            Self::Nullable => "sponte or nullable field",
            Self::Text => "text field",
            Self::Vec3PackedNotYet => "vec3 field (packed layout not yet admitted)",
            Self::TooLarge => "struct larger than 4096 bytes",
            Self::UnsupportedField => "unsupported field type",
        }
    }
}

impl std::fmt::Display for StructLayoutRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.reason())
    }
}

impl std::error::Error for StructLayoutRefusal {}

/// Size, alignment and element of one admitted field type.
#[derive(Debug, Clone, Copy)]
struct FieldSpec {
    name: Symbol,
    size: u32,
    align: u32,
    element: MirDeviceViewElement,
}

/// Resolve a direct `Type::Struct` using the context's declaration-ordered field facts.
///
/// The top-level type is not alias-unwrapped; field types and bounded-array element types
/// are. Field `MirType` layout hints are ignored in favor of semantic type classification.
/// The result owns its rows and borrows nothing from `ctx`; the context is unchanged.
/// Callers must keep cumulative padded field arithmetic within `u32`; this is not checked
/// incrementally by the packer, even though the final size has a much smaller ceiling.
/// `struct_field_order` must list each instance field exactly once, with matching map entries;
/// duplicate names are packed repeatedly and extra map entries are ignored rather than
/// diagnosed. An absent generic-parameter row is treated like an empty one. The resolver does
/// not require an interner lookup or attach the returned layout to the context's layout table.
///
/// # Errors
/// Returns a whole-record refusal for a non-struct, opaque/generic/empty record, or missing
/// field facts. Otherwise returns the first field refusal in declaration order. Optional or
/// nullable field flags take precedence over field classification. Packing can return
/// `TooLarge`; an oversized individual bounded array instead returns `UnsupportedField`.
///
/// # Panics
/// Panics if a referenced type or index ID is outside the context's arenas. Padding/offset
/// overflow can also panic when arithmetic overflow checks are enabled. Callers must supply
/// consistent declaration metadata and terminating alias chains.
pub fn resolve_struct_layout(
    ty: MirType,
    ctx: &MirValidationContext<'_>,
) -> Result<MirStructLayout, StructLayoutRefusal> {
    let types = ctx.types.as_table();
    let def_id = match types.get(ty.semantic_id()) {
        Type::Struct(def_id) => *def_id,
        Type::Applied(_, _) | Type::Param(_) => return Err(StructLayoutRefusal::Generic),
        _ => return Err(StructLayoutRefusal::NotAGenus),
    };
    if ctx.opaque_structs.contains(&def_id) {
        return Err(StructLayoutRefusal::OpaqueGenus);
    }
    if ctx
        .struct_type_params
        .get(&def_id)
        .is_some_and(|params| !params.is_empty())
    {
        return Err(StructLayoutRefusal::Generic);
    }
    let (Some(order), Some(fields)) = (
        ctx.struct_field_order.get(&def_id),
        ctx.struct_fields.get(&def_id),
    ) else {
        return Err(StructLayoutRefusal::UnknownFields);
    };
    if order.is_empty() {
        return Err(StructLayoutRefusal::EmptyGenus);
    }
    let mut specs = Vec::with_capacity(order.len());
    // Declaration order is part of the ABI: map iteration could silently change both field
    // offsets and the layout used by host codecs. Nullable flags must be checked before the
    // base field type, which otherwise looks like an ordinary admitted scalar.
    for name in order {
        let Some(field_ty) = fields.get(name) else {
            return Err(StructLayoutRefusal::UnknownFields);
        };
        let nullable = ctx
            .optional_struct_fields
            .get(&def_id)
            .is_some_and(|set| set.contains(name))
            || ctx
                .nullable_struct_fields
                .get(&def_id)
                .is_some_and(|set| set.contains(name));
        if nullable {
            return Err(StructLayoutRefusal::Nullable);
        }
        specs.push(field_spec(ctx, *name, field_ty.semantic_id())?);
    }
    pack_fields(&specs)
}

/// Classify aliases before layout lookup so unsupported aggregate families retain named
/// refusals rather than collapsing into a generic layout-table error.
fn field_spec(
    ctx: &MirValidationContext<'_>,
    name: Symbol,
    ty: TypeId,
) -> Result<FieldSpec, StructLayoutRefusal> {
    let types = ctx.types.as_table();
    let mut ty = ty;
    while let Type::Alias(_, target) = types.get(ty) {
        ty = *target;
    }
    match types.get(ty) {
        Type::Struct(_) => return Err(StructLayoutRefusal::NestedGenus),
        Type::Applied(_, _) | Type::Param(_) => return Err(StructLayoutRefusal::Generic),
        Type::Tuple(_) => return Err(StructLayoutRefusal::Tuple),
        Type::Record(_) => return Err(StructLayoutRefusal::Record),
        Type::Array(_) | Type::RangedArray { .. } => return Err(StructLayoutRefusal::List),
        Type::BoundedArray { element, capacity } => {
            return bounded_array_spec(ctx, name, *element, *capacity);
        }
        Type::Map(_, _) | Type::Ledger(_, _) => return Err(StructLayoutRefusal::Map),
        Type::Set(_) => return Err(StructLayoutRefusal::Set),
        Type::Tensor(_, _) | Type::Sparsa(_, _) => return Err(StructLayoutRefusal::Tensor),
        Type::Option(_) => return Err(StructLayoutRefusal::Nullable),
        Type::BoundedTextus { .. }
        | Type::BoundedAscii { .. }
        | Type::Primitive(Primitive::Textus | Primitive::Littera | Primitive::Ascii) => {
            return Err(StructLayoutRefusal::Text);
        }
        _ => {}
    }
    let Ok(layout) = ctx.layouts.layout_for_type(MirType::semantic(ty)) else {
        return Err(StructLayoutRefusal::UnsupportedField);
    };
    match layout.kind {
        MirLayoutKind::Scalar(scalar) => {
            let (size, align) = scalar_size_align(scalar)?;
            Ok(FieldSpec {
                name,
                size,
                align,
                element: MirDeviceViewElement::Scalar(scalar),
            })
        }
        MirLayoutKind::DeviceVector(vector) => vector_spec(name, vector),
        _ => Err(StructLayoutRefusal::UnsupportedField),
    }
}

/// Inline a literal-capacity row of admitted scalar cells. The element tag remains scalar;
/// the field's total byte size carries the capacity. Nonliteral, overflowing, or oversized
/// rows are refused before packing; a literal zero capacity is not rejected here.
fn bounded_array_spec(
    ctx: &MirValidationContext<'_>,
    name: Symbol,
    element: TypeId,
    capacity: IndexId,
) -> Result<FieldSpec, StructLayoutRefusal> {
    let types = ctx.types.as_table();
    let IndexExpr::Literal(n) = types.get_index(capacity) else {
        return Err(StructLayoutRefusal::UnsupportedField);
    };
    let mut element = element;
    while let Type::Alias(_, target) = types.get(element) {
        element = *target;
    }
    let Ok(layout) = ctx.layouts.layout_for_type(MirType::semantic(element)) else {
        return Err(StructLayoutRefusal::UnsupportedField);
    };
    let MirLayoutKind::Scalar(scalar) = layout.kind else {
        return Err(StructLayoutRefusal::UnsupportedField);
    };
    let (size, align) = scalar_size_align(scalar)?;
    let Some(total) = u32::try_from(*n).ok().and_then(|n| size.checked_mul(n)) else {
        return Err(StructLayoutRefusal::UnsupportedField);
    };
    if total > MAX_STRUCT_LAYOUT_BYTES {
        return Err(StructLayoutRefusal::UnsupportedField);
    }
    Ok(FieldSpec {
        name,
        size: total,
        align,
        element: MirDeviceViewElement::Scalar(scalar),
    })
}

/// Record storage widths are explicit here: a register/value layout does not by itself
/// establish a field encoding, particularly for booleans and wide numeric types.
fn scalar_size_align(scalar: MirScalarLayout) -> Result<(u32, u32), StructLayoutRefusal> {
    match scalar {
        MirScalarLayout::F32 | MirScalarLayout::I32 | MirScalarLayout::U32 => Ok((4, 4)),
        MirScalarLayout::I64 | MirScalarLayout::U64 | MirScalarLayout::D64 => Ok((8, 8)),
        MirScalarLayout::Bool => Err(StructLayoutRefusal::Bool),
        MirScalarLayout::I8 | MirScalarLayout::U8 => Ok((1, 1)),
        MirScalarLayout::I16
        | MirScalarLayout::U16
        | MirScalarLayout::F16
        | MirScalarLayout::Bf16 => Ok((2, 2)),
        MirScalarLayout::F64 => Err(StructLayoutRefusal::F64),
        MirScalarLayout::I128 | MirScalarLayout::Magnus => {
            Err(StructLayoutRefusal::UnsupportedField)
        }
    }
}

/// Vector fields: width 2 is 8/8 and width 4 is 16/16 (4-byte elements only);
/// width 3 is refused by name WITHOUT reading `MirDeviceVectorLayout::align`,
/// which is the 16-byte register alignment for width 3.
fn vector_spec(
    name: Symbol,
    vector: MirDeviceVectorLayout,
) -> Result<FieldSpec, StructLayoutRefusal> {
    if vector.width == 3 {
        return Err(StructLayoutRefusal::Vec3PackedNotYet);
    }
    let (element_size, _) = scalar_size_align(vector.element)?;
    if element_size != 4 || !matches!(vector.width, 2 | 4) {
        return Err(StructLayoutRefusal::UnsupportedField);
    }
    let size = element_size * u32::from(vector.width);
    Ok(FieldSpec {
        name,
        size,
        align: size,
        element: MirDeviceViewElement::Vector(vector),
    })
}

/// Pack already-admitted field specs in declaration order, including final tail padding.
/// Specs must have nonzero alignments and arithmetic must fit `u32`; the aggregate size
/// ceiling is checked after packing, not after each field.
fn pack_fields(specs: &[FieldSpec]) -> Result<MirStructLayout, StructLayoutRefusal> {
    let mut fields = Vec::with_capacity(specs.len());
    let mut offset = 0u32;
    let mut struct_align = 1u32;
    for spec in specs {
        let at = offset.next_multiple_of(spec.align);
        fields.push(MirStructField {
            name: spec.name,
            offset: at,
            size: spec.size,
            align: spec.align,
            element: spec.element,
        });
        offset = at + spec.size;
        struct_align = struct_align.max(spec.align);
    }
    // Tail padding makes adjacent array cells preserve every field's alignment. The same
    // padding counts toward the ceiling, even when the last field's payload ends below it.
    let size = offset.next_multiple_of(struct_align);
    if size > MAX_STRUCT_LAYOUT_BYTES {
        return Err(StructLayoutRefusal::TooLarge);
    }
    Ok(MirStructLayout {
        fields,
        size,
        align: struct_align,
    })
}

/// Table-only packer for the packed-vec3 arithmetic rows: `vector<_, size 3>` is
/// 12 bytes, align 4. Not product behaviour; the resolver refuses width 3.
#[cfg(test)]
pub(crate) fn pack_table_with_packed_vec3(
    rows: &[(Symbol, MirDeviceViewElement)],
) -> Result<MirStructLayout, StructLayoutRefusal> {
    let mut specs = Vec::with_capacity(rows.len());
    for (name, element) in rows {
        let spec = match element {
            MirDeviceViewElement::Vector(vector) if vector.width == 3 => FieldSpec {
                name: *name,
                size: 12,
                align: 4,
                element: *element,
            },
            MirDeviceViewElement::Vector(vector) => vector_spec(*name, *vector)?,
            MirDeviceViewElement::Scalar(scalar) => {
                let (size, align) = scalar_size_align(*scalar)?;
                FieldSpec {
                    name: *name,
                    size,
                    align,
                    element: *element,
                }
            }
            // A record has no table-only packed-vec3 spec; the row packer is
            // test-only and admits only scalars and vectors.
            MirDeviceViewElement::Record(_) => return Err(StructLayoutRefusal::UnsupportedField),
        };
        specs.push(spec);
    }
    pack_fields(&specs)
}
