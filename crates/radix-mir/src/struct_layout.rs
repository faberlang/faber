//! Byte layout of plain `genus` records and structural records shared by device
//! admission, the kernel ABI, record projections, and the runner's record-row codec.
//! General semantic-to-layout classification lives in `layout`; it cannot resolve
//! fields without validation metadata.
//!
//! `resolve_struct_layout` reads a direct struct type and the matching type/layout tables,
//! declaration-order list, field-type map, generic parameters, and optional/opaque flags in
//! `MirValidationContext`. Field symbols belong to the accompanying interner. The order list,
//! not map iteration or symbol order, determines a genus's offsets; callers must supply
//! coherent facts. A structural `Type::Record` is laid out from its `RecordLeafSchema`
//! instead, in lexical label order per level, which requires the context's interner. Field
//! order in a resolved layout is declaration order for genus, lexical label order for
//! records; an internal ABI fact, not a language promise.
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
//! in `radix-mir-values/src/dense.rs` (`RecordLayout`). Neither consumer should infer field order
//! from a map.

use crate::{
    MirDeviceVectorLayout, MirDeviceViewElement, MirLayoutKind, MirScalarLayout, MirType,
    MirValidationContext,
};
use radix_lexer::{Interner, Symbol};
use radix_types::record_projection::{RecordLeaf, RecordLeafSchema};
use radix_types::{IndexExpr, IndexId, Primitive, Type, TypeId};
use serde::{Deserialize, Serialize};

/// Maximum padded record size in bytes accepted by `resolve_struct_layout`; equality is allowed.
/// This is this resolver's admission ceiling, not a target's universal buffer or parameter limit.
pub const MAX_STRUCT_LAYOUT_BYTES: u32 = 4096;

/// One declaration-ordered field in a resolved record's byte layout.
///
/// Values returned by `resolve_struct_layout` have aligned, non-overlapping field ranges.
/// Public construction and deserialization do not themselves enforce those properties.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
    /// Recursive byte layout for an inline class or structural record field.
    #[serde(default)]
    pub nested_layout: Option<Box<MirStructLayout>>,
    /// Nominal class identity required when unpacking an inline nested value.
    #[serde(default)]
    pub nested_def: Option<radix_hir::DefId>,
}

/// Owned layout of a plain record, usable for parameters and record-valued buffer cells.
///
/// Resolver-produced layouts retain their field order — declaration order for genus,
/// lexical label order for records — and round the total size to `align`. They contain
/// at least one field, although zero-capacity array fields can have zero size.
/// A record consisting solely of zero-capacity arrays can therefore have size zero and a
/// nonzero alignment. This is a storage description, not proof that every ABI accepts it by value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirStructLayout {
    /// Genus fields in the order supplied by `struct_field_order`, never symbol order;
    /// structural-record fields in lexical label order. Field order is an internal ABI
    /// fact, not a language promise. Extra field-map entries absent from the order list
    /// do not appear in the layout.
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
    NotAClass,
    /// The genus has no recorded field facts or a declared field has no type.
    UnknownFields,
    /// The genus is opaque (runtime-owned), not a plain data record.
    OpaqueClass,
    /// A genus with no instance fields, or a structural record with no leaves.
    EmptyClass,
    /// A scalar boolean has no admitted record-field encoding here.
    Bool,
    /// A double-precision field is outside the admitted record scalar set.
    F64,
    /// A nested class expansion revisited a class already on the recursion stack.
    NestedClass,
    /// A genus whose declared size/type parameters are not bound by the parameter's own
    /// application, a generic type parameter, or a `Type::Applied` without a nominal class base.
    Generic,
    /// A positional tuple field has no record-field layout here.
    Tuple,
    /// Retained consumer-facing category for a structural record field; the resolver
    /// itself now lays records out and no longer produces this refusal.
    Record,
    /// A structural record needs the context's interner to order its labels lexically.
    RecordNeedsInterner,
    /// The record's leaf schema cannot be established from the type arena (an
    /// unsupported leaf such as a tensor, an unresolved shape, or a cycle).
    RecordSchema,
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
            Self::NotAClass => "not_a_genus",
            Self::UnknownFields => "unknown_fields",
            Self::OpaqueClass => "opaque_genus",
            Self::EmptyClass => "empty_genus",
            Self::Bool => "bool",
            Self::F64 => "f64",
            Self::NestedClass => "nested_genus",
            Self::Generic => "generic",
            Self::Tuple => "tuple",
            Self::Record => "record",
            Self::RecordNeedsInterner => "record_needs_interner",
            Self::RecordSchema => "record_schema",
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
            Self::NotAClass => "not a genus",
            Self::UnknownFields => "genus field facts are missing",
            Self::OpaqueClass => "opaque genus",
            Self::EmptyClass => "empty genus",
            Self::Bool => "bool field",
            Self::F64 => "f64 field",
            Self::NestedClass => "nested genus field",
            Self::Generic => "generic field or genus",
            Self::Tuple => "tuple field",
            Self::Record => "record field",
            Self::RecordNeedsInterner => "record requires an interner",
            Self::RecordSchema => "record schema unavailable",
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
#[derive(Debug, Clone)]
struct FieldSpec {
    name: Symbol,
    size: u32,
    align: u32,
    element: MirDeviceViewElement,
    nested_layout: Option<Box<MirStructLayout>>,
    nested_def: Option<radix_hir::DefId>,
}

/// Whether `ty` resolves (through aliases) to a nominal class (`Type::Struct`).
#[must_use]
pub fn is_struct_type(ty: MirType, ctx: &MirValidationContext<'_>) -> bool {
    let types = ctx.types.as_table();
    let mut id = ty.semantic_id();
    while let Type::Alias(_, target) = types.get(id) {
        id = *target;
    }
    matches!(types.get(id), Type::Struct(_))
}

/// Whether `ty` resolves (through aliases) to a dense tensor (`Type::Tensor`).
#[must_use]
pub fn is_tensor_field_type(ty: MirType, ctx: &MirValidationContext<'_>) -> bool {
    let types = ctx.types.as_table();
    let mut id = ty.semantic_id();
    while let Type::Alias(_, target) = types.get(id) {
        id = *target;
    }
    matches!(types.get(id), Type::Tensor(_, _))
}

/// Resolve a filtered subset of fields of a nominal class parameter (`Type::Struct`) into packed
/// uniform bytes, preserving declaration order. Used by dead-field stripping and flattened kernel
/// ABIs where tensor fields travel separately as storage-buffer bindings.
///
/// # Errors
///
/// Returns [`StructLayoutRefusal`] if the struct is opaque, generic, missing field metadata, or
/// if any selected field has an unsupported, nullable, or overflowing layout, or if `selected`
/// yields zero fields (`EmptyGenus`).
pub fn resolve_struct_uniform_layout(
    ty: MirType,
    ctx: &MirValidationContext<'_>,
    selected: &[Symbol],
) -> Result<MirStructLayout, StructLayoutRefusal> {
    resolve_struct_layout_selected(ty, ctx, Some(selected), None)
}

/// Resolve a direct `Type::Struct` or `Type::Record` into its byte layout.
///
/// The top-level type is not alias-unwrapped; field types and bounded-array element types
/// are. Field `MirType` layout hints are ignored in favor of semantic type classification.
/// Class fields resolve recursively; a nested genus cycle is refused. Structural-record
/// fields are laid out from `RecordLeafSchema` and need the context's interner. The result
/// owns its rows and borrows nothing from `ctx`; the context is unchanged. Cumulative field
/// arithmetic is checked and overflow returns `TooLarge`.
/// `struct_field_order` must list each genus instance field exactly once, with matching map
/// entries; duplicate names are packed repeatedly and extra map entries are ignored rather
/// than diagnosed. An absent generic-parameter row is treated like an empty one. The genus
/// path requires no interner lookup and does not attach the returned layout to the context's
/// layout table.
///
/// # Errors
/// Returns a whole-record refusal for a non-struct, opaque/generic/empty record, or missing
/// genus field facts. A structural record without an interner is refused `RecordNeedsInterner`;
/// one whose schema cannot be established is refused `RecordSchema`. Otherwise returns the
/// first field refusal in field order. Optional or nullable genus field flags take precedence
/// over field classification. Packing can return `TooLarge`; an oversized individual bounded
/// array instead returns `UnsupportedField`.
///
/// # Panics
/// Panics if a referenced type or index ID is outside the context's arenas. Padding/offset
/// overflow can also panic when arithmetic overflow checks are enabled. Callers must supply
/// consistent declaration metadata and terminating alias chains.
pub fn resolve_struct_layout(
    ty: MirType,
    ctx: &MirValidationContext<'_>,
) -> Result<MirStructLayout, StructLayoutRefusal> {
    resolve_struct_layout_selected(ty, ctx, None, None)
}

/// Like [`resolve_struct_layout`], reusing a caller-held [`crate::generic::ExistingTypeIndex`]
/// built from `ctx.types`.
pub fn resolve_struct_layout_with_index(
    ty: MirType,
    ctx: &MirValidationContext<'_>,
    index: &crate::generic::ExistingTypeIndex,
) -> Result<MirStructLayout, StructLayoutRefusal> {
    resolve_struct_layout_selected(ty, ctx, None, Some(index))
}

fn resolve_struct_layout_selected(
    ty: MirType,
    ctx: &MirValidationContext<'_>,
    selected: Option<&[Symbol]>,
    index: Option<&crate::generic::ExistingTypeIndex>,
) -> Result<MirStructLayout, StructLayoutRefusal> {
    resolve_struct_layout_inner(ty, ctx, selected, index, &mut Vec::new())
}

fn resolve_struct_layout_inner(
    ty: MirType,
    ctx: &MirValidationContext<'_>,
    selected: Option<&[Symbol]>,
    index: Option<&crate::generic::ExistingTypeIndex>,
    visiting: &mut Vec<radix_hir::DefId>,
) -> Result<MirStructLayout, StructLayoutRefusal> {
    let types = ctx.types.as_table();
    let mut raw_id = ty.semantic_id();
    while let Type::Alias(_, target) = types.get(raw_id) {
        raw_id = *target;
    }
    // A specialized application (`Type::Applied` over a nominal class) resolves through its
    // own arguments: the declared field types instantiate per application before layout, so
    // two sizes of one class pack their scalars identically without sharing layout rows.
    // A `Type::Param`, a plain genus that still declares parameters, and an application
    // without a nominal class base stay refused as generic.
    let application = match types.get(raw_id) {
        Type::Applied(_, _) => match crate::class_param::applied_class_of_type(ty, ctx) {
            Some(applied) if applied.args.is_some() => Some(applied),
            _ => return Err(StructLayoutRefusal::Generic),
        },
        _ => None,
    };
    let def_id = match application {
        Some(applied) => applied.def_id,
        None => match types.get(raw_id) {
            Type::Struct(def_id) => *def_id,
            Type::Record(_) if selected.is_none() => {
                return resolve_record_layout(ty, ctx, visiting);
            }
            Type::Record(_) => return Err(StructLayoutRefusal::NotAClass),
            Type::Applied(_, _) | Type::Param(_) => return Err(StructLayoutRefusal::Generic),
            _ => return Err(StructLayoutRefusal::NotAClass),
        },
    };
    if visiting.contains(&def_id) {
        return Err(StructLayoutRefusal::NestedClass);
    }
    if ctx.opaque_structs.contains(&def_id) {
        return Err(StructLayoutRefusal::OpaqueClass);
    }
    let instantiated_fields = application
        .map(|applied| {
            let pairs = match index {
                Some(index) => {
                    crate::class_param::applied_class_field_types_with_index(applied, ctx, index)
                }
                None => crate::class_param::applied_class_field_types(applied, ctx),
            };
            pairs.ok_or(StructLayoutRefusal::UnknownFields)
        })
        .transpose()?;
    if instantiated_fields.is_none()
        && ctx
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
        return Err(StructLayoutRefusal::EmptyClass);
    }
    let chosen: Vec<Symbol> = match selected {
        Some(wanted) => order
            .iter()
            .copied()
            .filter(|name| wanted.contains(name))
            .collect(),
        None => order.clone(),
    };
    if chosen.is_empty() {
        return Err(StructLayoutRefusal::EmptyClass);
    }
    visiting.push(def_id);
    let resolved = (|| {
        let mut specs = Vec::with_capacity(chosen.len());
        // Declaration order is part of the genus ABI: map iteration could silently change both
        // field offsets and the layout used by host codecs. Nullable flags must be checked before
        // the base field type, which otherwise looks like an ordinary admitted scalar.
        for name in &chosen {
            let Some(field_ty) = (match &instantiated_fields {
                Some(pairs) => pairs
                    .iter()
                    .find(|(field, _)| field == name)
                    .map(|(_, ty)| ty),
                None => fields.get(name),
            }) else {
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
            specs.push(field_spec(ctx, *name, field_ty.semantic_id(), visiting)?);
        }
        pack_fields(&specs)
    })();
    visiting.pop();
    resolved
}

/// Resolve a structural record (`Type::Record`) into its byte layout.
///
/// Records carry no declaration-order facts in the validation context, so their layout
/// follows [`RecordLeafSchema`]'s lexical label order at every level, making it independent
/// of the order labels were interned in. Two structurally identical records interned in
/// opposite label orders resolve to identical offsets. This is an internal ABI fact for
/// device admission and codecs, not a language promise about source field order.
fn resolve_record_layout(
    ty: MirType,
    ctx: &MirValidationContext<'_>,
    visiting: &mut Vec<radix_hir::DefId>,
) -> Result<MirStructLayout, StructLayoutRefusal> {
    record_layout_for(ty.semantic_id(), ctx, visiting)
}

/// Layout a record type (possibly under aliases) from its leaf schema. Nested record
/// groups resolve recursively into one [`MirDeviceViewElement::Record`] field carrying
/// the nested size and alignment; scalar leaves classify through [`field_spec`], which
/// keeps the named per-leaf refusals.
fn record_layout_for(
    raw_ty: TypeId,
    ctx: &MirValidationContext<'_>,
    visiting: &mut Vec<radix_hir::DefId>,
) -> Result<MirStructLayout, StructLayoutRefusal> {
    let Some(interner) = ctx.interner.as_interner() else {
        return Err(StructLayoutRefusal::RecordNeedsInterner);
    };
    let types = ctx.types.as_table();
    let mut record_ty = raw_ty;
    while let Type::Alias(_, target) = types.get(record_ty) {
        record_ty = *target;
    }
    let schema = RecordLeafSchema::extract_shape(record_ty, types, interner)
        .map_err(|_| StructLayoutRefusal::RecordSchema)?;
    let specs = record_field_specs(ctx, schema.leaves(), 0, record_ty, interner, visiting)?;
    pack_fields(&specs)
}

/// Group lexically ordered leaves per level under `record_ty`, the way a record's own
/// leaf schema groups (`radix_types::record_projection`'s `build_record`). `depth` is
/// this level's index into each leaf's path; the leaf slice contains exactly the leaves
/// beneath `record_ty`. A field whose group is empty is an empty nested record and is
/// refused; a scalar leaf classifies through `field_spec`; a deeper group resolves its
/// nested record type recursively into one field.
fn record_field_specs(
    ctx: &MirValidationContext<'_>,
    leaves: &[RecordLeaf],
    depth: usize,
    record_ty: TypeId,
    interner: &Interner,
    visiting: &mut Vec<radix_hir::DefId>,
) -> Result<Vec<FieldSpec>, StructLayoutRefusal> {
    let types = ctx.types.as_table();
    let Type::Record(fields) = types.get(record_ty) else {
        return Err(StructLayoutRefusal::RecordSchema);
    };
    if fields.is_empty() {
        return Err(StructLayoutRefusal::EmptyClass);
    }
    let mut ordered: Vec<_> = fields.iter().collect();
    ordered.sort_by_key(|(label, _)| interner.resolve(**label));
    let mut specs = Vec::with_capacity(ordered.len());
    // The schema's lexical order makes each label's leaves one contiguous run.
    let mut start = 0usize;
    for (label, field_ty) in ordered {
        let Some(begin) = leaves[start..]
            .iter()
            .position(|leaf| leaf.key.path[depth] == *label)
            .map(|at| start + at)
        else {
            // Only an empty nested record produces no leaves.
            return Err(StructLayoutRefusal::EmptyClass);
        };
        let mut end = begin + 1;
        while end < leaves.len() && leaves[end].key.path[depth] == *label {
            end += 1;
        }
        let group = &leaves[begin..end];
        start = end;
        if group[0].key.path.len() == depth + 1 {
            specs.push(field_spec(ctx, *label, group[0].ty, visiting)?);
            continue;
        }
        // Nested record: resolve its own type, normalizing aliases the way the
        // schema's visit did, then lay the group out one level deeper.
        let mut nested = *field_ty;
        while let Type::Alias(_, target) = types.get(nested) {
            nested = *target;
        }
        if !matches!(types.get(nested), Type::Record(_)) {
            return Err(StructLayoutRefusal::RecordSchema);
        }
        let nested_layout = record_field_specs(ctx, group, depth + 1, nested, interner, visiting)
            .and_then(|nested| pack_fields(&nested))?;
        specs.push(FieldSpec {
            name: *label,
            size: nested_layout.size,
            align: nested_layout.align,
            element: MirDeviceViewElement::Record(nested),
            nested_layout: Some(Box::new(nested_layout)),
            nested_def: None,
        });
    }
    Ok(specs)
}

/// Classify aliases before layout lookup so unsupported aggregate families retain named
/// refusals rather than collapsing into a generic layout-table error.
fn field_spec(
    ctx: &MirValidationContext<'_>,
    name: Symbol,
    ty: TypeId,
    visiting: &mut Vec<radix_hir::DefId>,
) -> Result<FieldSpec, StructLayoutRefusal> {
    let types = ctx.types.as_table();
    let mut ty = ty;
    while let Type::Alias(_, target) = types.get(ty) {
        ty = *target;
    }
    match types.get(ty) {
        Type::Struct(def) => {
            let layout =
                resolve_struct_layout_inner(MirType::semantic(ty), ctx, None, None, visiting)?;
            return Ok(FieldSpec {
                name,
                size: layout.size,
                align: layout.align,
                element: MirDeviceViewElement::Record(ty),
                nested_layout: Some(Box::new(layout)),
                nested_def: Some(*def),
            });
        }
        Type::Applied(_, _) | Type::Param(_) => return Err(StructLayoutRefusal::Generic),
        Type::Tuple(_) => return Err(StructLayoutRefusal::Tuple),
        Type::Record(_) => {
            // A structural record field inlines its own lexically ordered layout as
            // one `Record`-element field; record needs an interner, hence these named
            // refusals instead of the retired `Record` category.
            let layout = record_layout_for(ty, ctx, visiting)?;
            return Ok(FieldSpec {
                name,
                size: layout.size,
                align: layout.align,
                element: MirDeviceViewElement::Record(ty),
                nested_layout: Some(Box::new(layout)),
                nested_def: None,
            });
        }
        Type::Array(_) | Type::RangedArray { .. } => return Err(StructLayoutRefusal::List),
        Type::BoundedArray { element, capacity } => {
            return bounded_array_spec(ctx, name, *element, *capacity);
        }
        Type::Map(_, _) | Type::Ledger(_, _) => return Err(StructLayoutRefusal::Map),
        Type::Set(_) => return Err(StructLayoutRefusal::Set),
        Type::Tensor(_, _) | Type::Sparse(_, _) => return Err(StructLayoutRefusal::Tensor),
        Type::Option(_) => return Err(StructLayoutRefusal::Nullable),
        Type::BoundedString { .. }
        | Type::BoundedAscii { .. }
        | Type::Primitive(Primitive::String | Primitive::Ascii) => {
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
                nested_layout: None,
                nested_def: None,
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
        nested_layout: None,
        nested_def: None,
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
        MirScalarLayout::I128
        | MirScalarLayout::U128
        | MirScalarLayout::Magnus
        | MirScalarLayout::Rational
        | MirScalarLayout::WideLimbs => Err(StructLayoutRefusal::UnsupportedField),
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
        nested_layout: None,
        nested_def: None,
    })
}

fn align_up(value: u32, align: u32) -> Option<u32> {
    if align == 0 {
        return None;
    }
    let remainder = value % align;
    if remainder == 0 {
        Some(value)
    } else {
        value.checked_add(align - remainder)
    }
}

/// Pack already-admitted field specs in declaration order, including final tail padding.
/// Specs must have nonzero alignments; cumulative offset overflow is a named size refusal.
fn pack_fields(specs: &[FieldSpec]) -> Result<MirStructLayout, StructLayoutRefusal> {
    let mut fields = Vec::with_capacity(specs.len());
    let mut offset = 0u32;
    let mut struct_align = 1u32;
    for spec in specs {
        let at = align_up(offset, spec.align).ok_or(StructLayoutRefusal::TooLarge)?;
        fields.push(MirStructField {
            name: spec.name,
            offset: at,
            size: spec.size,
            align: spec.align,
            element: spec.element,
            nested_layout: spec.nested_layout.clone(),
            nested_def: spec.nested_def,
        });
        offset = at
            .checked_add(spec.size)
            .ok_or(StructLayoutRefusal::TooLarge)?;
        struct_align = struct_align.max(spec.align);
    }
    let size = align_up(offset, struct_align).ok_or(StructLayoutRefusal::TooLarge)?;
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
                nested_layout: None,
                nested_def: None,
            },
            MirDeviceViewElement::Vector(vector) => vector_spec(*name, *vector)?,
            MirDeviceViewElement::Scalar(scalar) => {
                let (size, align) = scalar_size_align(*scalar)?;
                FieldSpec {
                    name: *name,
                    size,
                    align,
                    element: *element,
                    nested_layout: None,
                    nested_def: None,
                }
            }
            // A record has no table-only packed-vec3 spec; the row packer is
            // test-only and admits only scalars and vectors. A packed integer
            // element is a tensor fact and never a struct field.
            MirDeviceViewElement::Record(_) | MirDeviceViewElement::PackedInt { .. } => {
                return Err(StructLayoutRefusal::UnsupportedField);
            }
        };
        specs.push(spec);
    }
    pack_fields(&specs)
}

#[cfg(test)]
#[path = "struct_layout_record_stack_test.rs"]
mod record_stack_test;
