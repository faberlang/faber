//! Field and index access lowering for Rust expressions.
//!
//! HIR v1 G2 access policy: plain list/text/map access **traps** on absence
//! (out of range / missing key). Optional lookup is `accipe` (and tensor
//! bracket sugar). Silent empty/default lowering is not allowed for plain
//! access.
//!
//! `textus` indexes by character position via `.chars()` (not Rust byte index).

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Same-arm mapping arms mirror distinct HIR shapes.
// Guarded known-range casts.
// Uniform result channel for caller symmetry.
#![allow(
    clippy::match_same_arms,
    clippy::cast_possible_truncation,
    clippy::unnecessary_wraps
)]
use super::super::type_shape::option_inner_or_self;
use super::trap_form::{self, TrapKind};
use super::{
    CodegenError, DefId, ExprEmitter, HirArrayElement, HirExpression, HirExpressionKind, HirId,
    HirLiteral, HirRangeKind, Primitive, Symbol, TensorLoopAccessRole, Type, TypeId, TypeTable,
    type_from_id,
};
use crate::scratch::Scratch;
use radix_codegen_shared::CodeWriter;
use radix_intrinsics::IntrinsicId;

/// Emit `<operand> as usize` for an index, range bound or step.
///
/// WHY: a non-negative integer literal is a `usize` literal (`0usize`, never
/// `(0) as usize`); any other operand gets parentheses only where Rust's
/// `as` precedence needs them (the shared `rust_as_operand_needs_parens`
/// rule), so a plain identifier or call reads `i as usize`.
pub(super) fn write_usize_cast(
    emitter: &mut ExprEmitter<'_, '_>,
    operand: &HirExpression,
) -> Result<(), CodegenError> {
    if matches!(operand.kind, HirExpressionKind::Literal(HirLiteral::Int(_))) {
        // Probe the real bytes: only a bare decimal literal becomes `Nusize`
        // (an inf-typed or u64-suffixed literal keeps the cast).
        let mut scratch = CodeWriter::new();
        ExprEmitter {
            codegen: emitter.codegen,
            types: emitter.types,
            writer: &mut scratch,
            expected_ty: emitter.expected_ty,
            policy: emitter.policy,
            counted_list_reservation: None,
            counted_list_fill: None,
            expr_overrides: Vec::new(),
            peeled_witness_args: Vec::new(),
            in_wrapping_store_value: false,
        }
        .expr(operand)?;
        let text = scratch.finish();
        if !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()) {
            emitter.writer.write(&text);
            emitter.writer.write("usize");
            return Ok(());
        }
    }
    write_as_cast(emitter, operand, "usize")
}

/// Give checked list lookups a checked index when the range rules infer an
/// arithmetic tree wider than a `usize` cast can take: over 128 bits it is
/// exact even where Rust cannot store it, and a 128-bit intermediate must
/// not truncate (`as usize` would turn `24 * 2^61` into `0` on a 64-bit host
/// before `.get` sees it). Map conversion failure to `usize::MAX`: it is out
/// of bounds even for a list of maximal length.
pub(super) fn try_write_wide_list_index(
    emitter: &mut ExprEmitter<'_, '_>,
    index: &HirExpression,
) -> Result<bool, CodegenError> {
    use super::exact_int::{
        fixed_tree_limbs, integer_width, needs_magnus_tree, wide_precision_error, write_exact,
        write_fixed_tree,
    };

    let Some(width) = integer_width(index, emitter.types)
        .filter(|width| width.int_bit_width().is_some_and(|bits| bits >= 128))
    else {
        return Ok(false);
    };
    if needs_magnus_tree(emitter, index) {
        emitter.writer.write("(");
        if let Some(limbs) = fixed_tree_limbs(emitter, index, width)? {
            write_fixed_tree(emitter, index, width, limbs)?;
        } else {
            return Err(wide_precision_error(width));
        }
        emitter.writer.write(
            ").to_i128().and_then(|value| usize::try_from(value).ok()).unwrap_or(usize::MAX)",
        );
    } else {
        emitter.writer.write("usize::try_from(");
        write_exact(emitter, index, false)?;
        emitter.writer.write(").unwrap_or(usize::MAX)");
    }
    Ok(true)
}

/// `<operand> as <ty>`, parenthesizing the operand only where Rust's `as`
/// precedence needs it (the shared `rust_as_operand_needs_parens` rule).
fn write_as_cast(
    emitter: &mut ExprEmitter<'_, '_>,
    operand: &HirExpression,
    ty: &str,
) -> Result<(), CodegenError> {
    // Both scalar indices and checked window bounds can have Option storage
    // after flow analysis has narrowed the expression to an integer.
    if super::expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, operand) {
        emitter.generate_narrowed_use(operand)?;
    } else if super::ops::rust_as_operand_needs_parens(operand, emitter.types, emitter.codegen) {
        emitter.writer.write("(");
        emitter.expr_unwrapped(operand)?;
        emitter.writer.write(")");
    } else {
        emitter.expr_unwrapped(operand)?;
    }
    emitter.writer.write(&format!(" as {ty}"));
    Ok(())
}

/// Whether a window step is a bare positive integer literal, which has no
/// effects and cannot fail the positivity check.
fn is_positive_step_literal(step: &HirExpression) -> bool {
    matches!(step.kind, HirExpressionKind::Literal(HirLiteral::Int(n)) if n > 0)
}

/// Emit the stride of a text window `s[a‥b step n]`: `1usize` unstepped, a
/// positive literal as a `usize` literal, and any computed step through
/// `faber::textus::range_step`, which dies on a step <= 0 like the MIR runner
/// (a zero or negative step never clamps and never wraps through `as usize`).
/// A computed step's value was bound to `{d}` by [`write_window_step_value`]
/// before the window validation, so only its positivity is decided here.
fn write_window_step(
    emitter: &mut ExprEmitter<'_, '_>,
    step: Option<&HirExpression>,
    d: &str,
) -> Result<(), CodegenError> {
    let Some(step) = step else {
        emitter.writer.write("1usize");
        return Ok(());
    };
    if is_positive_step_literal(step) {
        return write_usize_cast(emitter, step);
    }
    emitter
        .writer
        .write(&format!("faber::textus::range_step({d})"));
    Ok(())
}

/// `; let {d} = <step> as i128` for a computed window step, written by
/// [`write_checked_window_bounds`] after the receiver and both bound values
/// and before their checks: the receiver, bounds and step are each evaluated
/// once, in that order, before any window check traps, as the MIR runner
/// evaluates the whole range value first. A negative bound therefore never
/// suppresses the effects of the step expression. Nothing is written for an
/// unstepped window or a positive literal step.
fn write_window_step_value(
    emitter: &mut ExprEmitter<'_, '_>,
    step: Option<&HirExpression>,
    d: &str,
) -> Result<(), CodegenError> {
    if let Some(step) = step
        && !is_positive_step_literal(step)
    {
        emitter.writer.write(&format!("; let {d} = "));
        write_as_cast(emitter, step, "i128")?;
    }
    Ok(())
}

pub(super) fn generate_field_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    field: Symbol,
    owned: bool,
    use_hir_id: HirId,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if matches!(
        object.ty.map(|ty| type_from_id(ty, emitter.types)),
        Some(Type::Primitive(Primitive::String | Primitive::Unknown))
    ) && emitter.codegen.resolve_symbol(field) == "nuntius"
    {
        emitter.generate_narrowed_use(object)?;
        return Ok(());
    }

    // `capsula.schema_versio`: an imported-namespace const is a rust path,
    // not a field load on the import binding (`capsula` is not in scope).
    if try_emit_imported_namespace_const(emitter, object, field)? {
        // A const `lista`/`octeti` member renders as a `&'static [..]`
        // slice; an owned use site (a `lista` local's initializer) rebuilds
        // the `Vec`, the same adaptation the declaring module's own uses
        // apply (`write_const_list_owned_suffix`).
        if owned
            && !emitter.policy.in_const_item
            && matches!(
                result_ty.map(|ty| type_from_id(ty, emitter.types)),
                Some(Type::Primitive(Primitive::Bytes) | Type::Array(_))
            )
        {
            super::write_const_list_owned_suffix(emitter, result_ty);
        }
        return Ok(());
    }

    if let Some(Type::Vector(..)) = object.ty.map(|ty| type_from_id(ty, emitter.types))
        && let name = emitter.codegen.resolve_symbol(field)
        && (1..=4).contains(&name.len())
        && let Some(lanes) = name
            .chars()
            .map(|ch| "xyzw".find(ch))
            .collect::<Option<Vec<_>>>()
    {
        // A coordinate field reads the receiver once, even for repeated lanes.
        emitter.writer.write("{ let __faber_v = ");
        emitter.generate_narrowed_use(object)?;
        emitter.writer.write("; ");
        let values = lanes
            .iter()
            .map(|i| format!("__faber_v[{i}]"))
            .collect::<Vec<_>>()
            .join(", ");
        if lanes.len() == 1 {
            emitter.writer.write(&values);
        } else {
            emitter.writer.write(&format!("[{values}]"));
        }
        emitter.writer.write(" }");
        return Ok(());
    }

    // Builtin length "fields" (xs.longitudo) typecheck like methods but must
    // not emit a Rust field load (E0609). Lower like the zero-arg method form.
    if IntrinsicId::from_canonical_key(emitter.codegen.resolve_symbol(field))
        == Some(IntrinsicId::Length)
        && try_emit_longitudo_field(emitter, object)?
    {
        return Ok(());
    }

    if let Some(Type::Map(key_ty, _)) = object.ty.map(|ty| type_from_id(ty, emitter.types))
        && matches!(
            type_from_id(key_ty, emitter.types),
            Type::Primitive(Primitive::String)
        )
    {
        // Plain field sugar for text-keyed maps traps on missing key.
        emitter.writer.write(&trap_form::some_open());
        emitter.generate_narrowed_use(object)?;
        emitter.writer.write(".get(\"");
        emitter.writer.write(emitter.codegen.resolve_symbol(field));
        emitter.writer.write(&format!(
            "\").cloned(){}",
            trap_form::some_close(TrapKind::LedgerKey)
        ));
        return Ok(());
    }

    // Tuple element access: iuncta fields are numeric indices that lower to
    // Rust native tuple syntax `tuple.0`, `tuple.1`.
    if let Some(Type::Tuple(elems)) = object.ty.map(|ty| type_from_id(ty, emitter.types)) {
        let field_str = emitter.codegen.resolve_symbol(field);
        if let Ok(idx) = field_str.parse::<usize>()
            && idx < elems.len()
        {
            emitter.generate_narrowed_use(object)?;
            emitter.writer.write(".");
            emitter.writer.write(&idx.to_string());
            // Tuples implement Copy for element types that are Copy, so
            // cloned loads are unnecessary and may fail to compile when the
            // tuple itself is not Clone.
            return Ok(());
        }
    }

    if let Some(enum_def) = field_access_enum_def(emitter, object)
        && emitter.codegen.shared_field_field(enum_def, field)
    {
        return generate_shared_field_field_expr(emitter, object, enum_def, field);
    }

    // U4: a nominal-union receiver (`A ∪ B`) is a sealed `__U_…` wrapper; a
    // shared-field projection must match over the wrapper's member variants.
    // A bare `.message` load on the wrapper is rustc E0609.
    if let Some(members) = field_access_union_members(emitter, object) {
        return generate_union_field_expr(emitter, object, &members, field);
    }

    if let Some(boxed) = boxed_field_of_object(emitter, object, field) {
        return generate_boxed_field_load(emitter, object, field, boxed, owned, use_hir_id);
    }

    // A field's use-site type is refined by a null guard, while the Rust
    // field still stores Option<T>. Only unwrap when its declared payload
    // matches the non-optional HIR use-site type.
    let narrowed_field = field_is_narrowed(emitter, object, field, result_ty);
    let shared = field_is_shared(emitter, object, field);
    if shared && owned {
        emitter.writer.write("(*");
        emitter.generate_narrowed_use(object)?;
        emitter.writer.write(".");
        emitter
            .writer
            .write(&emitter.codegen.rust_field_ident(field));
        emitter.writer.write(".borrow())");
        if field_load_needs_clone(emitter, object, field) {
            emitter.writer.write(".clone()");
        }
        if narrowed_field {
            emitter.writer.write(".unwrap()");
        }
        return Ok(());
    }
    if shared || !write_indexed_list_element_borrow(emitter, object)? {
        emitter.generate_narrowed_use(object)?;
    }
    emitter.writer.write(".");
    emitter
        .writer
        .write(&emitter.codegen.rust_field_ident(field));
    if shared {
        emitter.writer.write(".borrow()");
    }
    // Value uses of non-Copy fields clone so the root is not partially moved.
    // Method/index receivers (`owned = false`) keep the field as a place so
    // `a.data.get(i)` does not deep-clone the carrier per access.
    // SCR-07: the plan decides duplicate-then-own at this use site when
    // attached; the struct-shape query remains only as the unplanned fallback.
    if owned {
        let planned_clones = match super::planned_clone_at(emitter.codegen, use_hir_id)? {
            Some(planned) => planned,
            None => field_load_needs_clone(emitter, object, field),
        };
        if planned_clones || (narrowed_field && field_load_needs_clone(emitter, object, field)) {
            emitter.writer.write(".clone()");
        }
    }
    if narrowed_field {
        emitter.writer.write(if owned {
            ".unwrap()"
        } else {
            ".as_ref().unwrap()"
        });
    }
    Ok(())
}

/// The use-site type proves an optional field was refined to its payload.
pub(super) fn field_is_narrowed(
    emitter: &ExprEmitter<'_, '_>,
    object: &HirExpression,
    field: Symbol,
    result_ty: Option<TypeId>,
) -> bool {
    result_ty.is_some_and(|result| {
        field_access_object_type(emitter, object)
            .and_then(|ty| struct_def_id_of(ty, emitter.types))
            .and_then(|def| emitter.codegen.struct_field_info(def, field))
            .and_then(|info| crate::type_shape::optional_value_type(info.ty, emitter.types))
            .is_some_and(|inner| {
                emitter
                    .types
                    .equals(inner, emitter.types.peel_access_marker(result).1)
            })
    })
}

/// Emit a checked borrow of a genus stored in a list when `object` is that
/// list's indexed element. The caller appends the projected field, avoiding
/// materializing (and cloning) the complete genus value.
pub(super) fn write_indexed_list_element_borrow(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Index(list, _) = &object.kind else {
        return Ok(false);
    };
    let Some(list_ty) = list.ty else {
        return Ok(false);
    };
    let Some(element_ty) = list_element_type(list_ty, emitter.types) else {
        return Ok(false);
    };
    let Some(element_def) = struct_def_id_of(element_ty, emitter.types) else {
        return Ok(false);
    };
    let Some(object_ty) = object.ty else {
        return Ok(false);
    };
    if struct_def_id_of(object_ty, emitter.types) != Some(element_def) {
        return Ok(false);
    }
    write_indexed_list_borrow(emitter, object)
}

/// Emit a checked borrowed list element, recursively borrowing indexed list
/// containers instead of cloning each intermediate list in a nested path.
fn write_indexed_list_borrow(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Index(list, index) = &object.kind else {
        return Ok(false);
    };
    let Some(list_ty) = list.ty else {
        return Ok(false);
    };
    let Some(element_ty) = list_element_type(list_ty, emitter.types) else {
        return Ok(false);
    };
    let Some(object_ty) = object.ty else {
        return Ok(false);
    };
    let same_struct = matches!(
        (struct_def_id_of(element_ty, emitter.types), struct_def_id_of(object_ty, emitter.types)),
        (Some(element), Some(object)) if element == object
    );
    if element_ty != object_ty && !same_struct {
        return Ok(false);
    }

    emitter.writer.write(&trap_form::some_open());
    if !write_indexed_list_borrow(emitter, list)? {
        emitter.generate_narrowed_use(list)?;
    }
    emitter.writer.write(".get(");
    if !try_write_wide_list_index(emitter, index)? {
        write_usize_cast(emitter, index)?;
    }
    emitter.writer.write(")");
    emitter
        .writer
        .write(&trap_form::some_close(TrapKind::ListIndex));
    Ok(true)
}

fn list_element_type(type_id: TypeId, types: &TypeTable) -> Option<TypeId> {
    match type_from_id(type_id, types) {
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. } => Some(element),
        Type::Alias(_, resolved) | Type::Ref(_, resolved) | Type::Applied(resolved, _) => {
            list_element_type(resolved, types)
        }
        _ => None,
    }
}

fn field_access_enum_def(emitter: &ExprEmitter<'_, '_>, object: &HirExpression) -> Option<DefId> {
    let object_ty = field_access_object_type(emitter, object)?;
    enum_def_id_of(object_ty, emitter.types)
}

fn enum_def_id_of(type_id: TypeId, types: &TypeTable) -> Option<DefId> {
    match type_from_id(type_id, types) {
        Type::Enum(def_id) => Some(def_id),
        Type::Alias(_, resolved) => enum_def_id_of(resolved, types),
        Type::Ref(_, inner) | Type::Applied(inner, _) => enum_def_id_of(inner, types),
        _ => None,
    }
}

/// Shared union fields are not a single Rust place. Emit a match over every
/// variant so `e.message` reads the commune payload without a hand-written
/// mirror function.
fn generate_shared_field_field_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    enum_def: DefId,
    field: Symbol,
) -> Result<(), CodegenError> {
    emitter.writer.write("match &(");
    emitter.generate_narrowed_use(object)?;
    emitter.writer.write(") {");
    write_shared_field_field_arms(emitter, enum_def, field)
}

/// The commune projection match body: one qualified arm per variant row plus
/// the exhaustive fallback (U3), then the closing brace.
fn write_shared_field_field_arms(
    emitter: &mut ExprEmitter<'_, '_>,
    enum_def: DefId,
    field: Symbol,
) -> Result<(), CodegenError> {
    let variants = emitter.codegen.enum_variant_infos(enum_def);
    if variants.is_empty() {
        return Err(CodegenError {
            message: "Rust commune field emission is missing enum variant metadata".to_owned(),
            args: Vec::new(),
        });
    }

    // Arms qualify under the scrutinee's own union. Variant rows can be
    // registered from an imported sibling that shares the field; naming the
    // path from the row's parent def would disagree with the scrutinee (E0308).
    let enum_path = emitter.codegen.rust_type_path_for_def(enum_def);
    let binding = &emitter.codegen.scratch(Scratch::SharedField);
    for variant in variants {
        emitter.writer.write(" ");
        emitter.writer.write(&enum_path);
        emitter.writer.write("::");
        emitter
            .writer
            .write(emitter.codegen.resolve_def(variant.variant_def));
        emitter.writer.write(" { ");
        emitter
            .writer
            .write(&emitter.codegen.rust_field_ident(field));
        emitter.writer.write(": ");
        emitter.writer.write(binding);
        emitter.writer.write(", .. } => ");
        emitter.writer.write(binding);
        emitter.writer.write(".clone(),");
    }
    // Every declared variant has a row — import keeps the row even when a
    // payload field fails consumer-side remap — so these arms are exhaustive
    // and the match closes without a fallback.
    emitter.writer.write(" }");
    Ok(())
}

/// Shared-field projection on a nominal-union receiver (U4). The value is a
/// sealed wrapper enum, so each member gets an arm; enum members project
/// through the U2/U3 commune match under their own union, text members
/// answer `nuntius` with the text itself, and any member that cannot expose
/// the field traps (semantic's common-member rule already rejects those
/// programs — the arm keeps emission fail-closed).
fn generate_union_field_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    members: &[TypeId],
    field: Symbol,
) -> Result<(), CodegenError> {
    let wrapper = emitter
        .codegen
        .union_wrapper_name_for(members, emitter.types);
    let binding = &emitter.codegen.scratch(Scratch::UnionMember);
    emitter.writer.write("match &(");
    emitter.generate_narrowed_use(object)?;
    emitter.writer.write(") {");
    for member in members {
        let variant = crate::heritage::union_member_variant_name(
            emitter.codegen,
            members,
            *member,
            emitter.types,
        );
        let shape = union_member_projection_shape(emitter, *member, field);
        emitter.writer.write(" ");
        emitter.writer.write(&wrapper);
        emitter.writer.write("::");
        emitter.writer.write(&variant);
        emitter.writer.write("(");
        match shape {
            UnionMemberShape::Commune(enum_def) => {
                emitter.writer.write(binding);
                emitter.writer.write(") => match ");
                emitter.writer.write(binding);
                emitter.writer.write(" {");
                write_shared_field_field_arms(emitter, enum_def, field)?;
            }
            UnionMemberShape::SelfText => {
                // Message of a text is the text itself (same law as the
                // plain text/ignotum receiver path).
                emitter.writer.write(binding);
                emitter.writer.write(") => ");
                emitter.writer.write(binding);
                emitter.writer.write(".clone()");
            }
            UnionMemberShape::StructField => {
                emitter.writer.write(binding);
                emitter.writer.write(") => ");
                emitter.writer.write(binding);
                emitter.writer.write(".");
                emitter
                    .writer
                    .write(&emitter.codegen.rust_field_ident(field));
                emitter.writer.write(".clone()");
            }
            UnionMemberShape::Trap => {
                emitter.writer.write(&format!(
                    "_) => {}\"commune field trap\")",
                    trap_form::fail_open()
                ));
            }
        }
        emitter.writer.write(",");
    }
    // One arm per member covers the synthesized wrapper exactly, so this
    // match also closes without a fallback.
    emitter.writer.write(" }");
    Ok(())
}

enum UnionMemberShape {
    /// Enum member carrying the field as a commune field: project through
    /// the U2/U3 commune match.
    Commune(DefId),
    /// text/ignotum member asked for `nuntius`: the value is its own
    /// message.
    SelfText,
    /// Genus member with a plain field of that name.
    StructField,
    /// Member cannot expose the field: trap.
    Trap,
}

fn union_member_projection_shape(
    emitter: &ExprEmitter<'_, '_>,
    member: TypeId,
    field: Symbol,
) -> UnionMemberShape {
    if let Some(enum_def) = enum_def_id_of(member, emitter.types)
        && emitter.codegen.shared_field_field(enum_def, field)
    {
        return UnionMemberShape::Commune(enum_def);
    }
    if matches!(
        type_from_id(member, emitter.types),
        Type::Primitive(Primitive::String | Primitive::Unknown)
    ) && emitter.codegen.resolve_symbol(field) == "nuntius"
    {
        return UnionMemberShape::SelfText;
    }
    if let Some(struct_def) = struct_def_id_of(member, emitter.types)
        && emitter
            .codegen
            .struct_field_info(struct_def, field)
            .is_some()
    {
        return UnionMemberShape::StructField;
    }
    UnionMemberShape::Trap
}

/// Member set when the receiver is a structural union (`A ∪ B`), peeling
/// aliases and references like the enum/struct lookups.
pub(super) fn field_access_union_members(
    emitter: &ExprEmitter<'_, '_>,
    object: &HirExpression,
) -> Option<Vec<TypeId>> {
    let object_ty = field_access_object_type(emitter, object)?;
    let members = union_members_of_type(object_ty, emitter.types)?;
    // All-primitive unions keep the dynamic value boundary — no wrapper.
    if crate::heritage::union_is_nominal(&members, emitter.types) {
        Some(members)
    } else {
        None
    }
}

fn union_members_of_type(type_id: TypeId, types: &TypeTable) -> Option<Vec<TypeId>> {
    match type_from_id(type_id, types) {
        Type::Union(members) => Some(members.clone()),
        Type::Alias(_, resolved) => union_members_of_type(resolved, types),
        Type::Ref(_, inner) => union_members_of_type(inner, types),
        _ => None,
    }
}

/// Qualify an imported-namespace const (`capsula.schema_versio`) as
/// `crate::model::capsule::schema_versio`. The import binding is not a Rust
/// value; a field load is rustc E0425.
fn try_emit_imported_namespace_const(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    field: Symbol,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Path(receiver_def) = object.kind else {
        return Ok(false);
    };
    let Some(module_path) = emitter.codegen.imported_namespace_module(receiver_def) else {
        return Ok(false);
    };
    let member = emitter.codegen.resolve_symbol(field);
    let canonical = emitter
        .codegen
        .imported_member_canonical(receiver_def, member);
    // A function member used as a value is the boxed callable carrier, not a
    // bare fn item. A direct call invokes the item in place.
    let is_function = emitter
        .codegen
        .imported_namespace_identity(receiver_def, member)
        .is_some_and(|ns_def| {
            emitter
                .codegen
                .imported_namespace_member_is_function(ns_def, member)
        });
    let wrap_callable = is_function && !emitter.codegen.take_callee_position();
    if wrap_callable {
        emitter.writer.write("std::rc::Rc::new(");
    }
    emitter.writer.write("crate");
    for segment in module_path {
        emitter.writer.write("::");
        emitter.writer.write(segment);
    }
    emitter.writer.write("::");
    emitter.writer.write(canonical);
    if wrap_callable {
        emitter.writer.write(")");
    }
    Ok(true)
}

/// Whether `object.field` is an imported-namespace `textus` const (`&'static str`).
pub(super) fn imported_namespace_const_is_static_str(
    emitter: &ExprEmitter<'_, '_>,
    object: &HirExpression,
    expr_ty: Option<TypeId>,
) -> bool {
    let HirExpressionKind::Path(receiver_def) = object.kind else {
        return false;
    };
    if emitter
        .codegen
        .imported_namespace_module(receiver_def)
        .is_none()
    {
        return false;
    }
    matches!(
        expr_ty.map(|ty| type_from_id(ty, emitter.types)),
        Some(Type::Primitive(Primitive::String))
    )
}

/// Emit `.longitudo` field form for collection/text receivers.
/// Returns `true` when handled; `false` to fall through to structural field load.
fn try_emit_longitudo_field(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
) -> Result<bool, CodegenError> {
    let Some(object_ty) = object.ty.map(|ty| type_from_id(ty, emitter.types)) else {
        return Ok(false);
    };
    // A reference receiver peels to its target: Rust auto-derefs for `.len()`
    // and the char count, so the same spelling applies.
    let peeled = match object_ty {
        Type::Ref(_, inner) => type_from_id(inner, emitter.types),
        other => other,
    };
    let spelling = match peeled {
        // WHY: text counts Unicode scalars, not UTF-8 bytes (same as method form).
        Type::Primitive(Primitive::String) => ".chars().count() as i64",
        Type::BoundedString { .. } => ".longitudo()",
        Type::Array(_)
        | Type::Map(_, _)
        | Type::Set(_)
        | Type::Tensor(_, _)
        | Type::Sparse(_, _)
        | Type::Primitive(Primitive::Bytes) => ".len() as i64",
        _ => return Ok(false),
    };
    emitter.generate_narrowed_use(object)?;
    emitter.writer.write(spelling);
    Ok(true)
}

/// The boxed carrier of `object.field` when the field closes a type cycle
/// (D12.2). The storage owner is the object's struct `DefId`.
pub(super) fn boxed_field_of_object(
    emitter: &ExprEmitter<'_, '_>,
    object: &HirExpression,
    field: Symbol,
) -> Option<crate::recursive_fields::BoxedField> {
    let object_ty = field_access_object_type(emitter, object)?;
    let (_, payload) = emitter.types.peel_access_marker(object_ty);
    let owner = struct_def_id_of(option_inner_or_self(payload, emitter.types), emitter.types)?;
    emitter.codegen.boxed_field(owner, field)
}

/// Load a boxed recursive field in its unboxed Faber carrier. Direct storage
/// derefs to the `T` place (`(*o.f)`), which stays a place for receivers and
/// clones like any other non-Copy field load. Nullable storage lends its payload
/// for a receiver/place use and clones only for an owned value use.
fn generate_boxed_field_load(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    field: Symbol,
    boxed: crate::recursive_fields::BoxedField,
    owned: bool,
    use_hir_id: HirId,
) -> Result<(), CodegenError> {
    let rust_field = emitter.codegen.rust_field_ident(field);
    match boxed {
        crate::recursive_fields::BoxedField::Direct => {
            emitter.writer.write("(*");
            if !write_indexed_list_element_borrow(emitter, object)? {
                emitter.generate_narrowed_use(object)?;
            }
            emitter.writer.write(".");
            emitter.writer.write(&rust_field);
            emitter.writer.write(")");
            if owned && super::planned_clone_at(emitter.codegen, use_hir_id)?.unwrap_or(true) {
                emitter.writer.write(".clone()");
            }
        }
        crate::recursive_fields::BoxedField::Nullable => {
            if !write_indexed_list_element_borrow(emitter, object)? {
                emitter.generate_narrowed_use(object)?;
            }
            emitter.writer.write(".");
            emitter.writer.write(&rust_field);
            emitter.writer.write(if owned {
                ".as_deref().cloned()"
            } else {
                ".as_deref()"
            });
        }
    }
    Ok(())
}

pub(super) fn field_is_shared(
    emitter: &ExprEmitter<'_, '_>,
    object: &HirExpression,
    field: Symbol,
) -> bool {
    field_access_object_type(emitter, object)
        .and_then(|ty| struct_def_id_of(ty, emitter.types))
        .and_then(|def| emitter.codegen.struct_field_info(def, field))
        .is_some_and(|info| info.shared)
}

pub(super) fn field_load_needs_clone(
    emitter: &ExprEmitter<'_, '_>,
    object: &HirExpression,
    field: Symbol,
) -> bool {
    let Some(object_ty) = field_access_object_type(emitter, object) else {
        return false;
    };
    // Structural records (including CLI argument records) have the same
    // non-moving field-read contract as nominal structs.
    let (_, payload) = emitter.types.peel_access_marker(object_ty);
    if let Type::Record(fields) = type_from_id(payload, emitter.types) {
        return fields
            .get(&field)
            .is_none_or(|ty| !type_is_trivially_copy(*ty, emitter.types));
    }
    let Some(struct_def) = struct_def_id_of(object_ty, emitter.types) else {
        return false;
    };
    let Some(field_info) = emitter.codegen.struct_field_info(struct_def, field) else {
        // Unknown field metadata — clone conservatively.
        return true;
    };
    if type_is_trivially_copy(field_info.ty, emitter.types) {
        return false;
    }
    // de/in bases are Rust references; non-Copy field loads must clone.
    // Owned bases also need clones so projecting a field does not partially
    // move the root (e.g. `Store { slots = other.slots }` then use `other`).
    true
}

/// The declared carrier of a `object.field` read, before semantic retypes the
/// read to its destination width: a sized field read into a wider slot needs
/// the same bare widening a `Path` use of a narrow binding gets.
pub(super) fn declared_field_ty(
    emitter: &ExprEmitter<'_, '_>,
    object: &HirExpression,
    field: Symbol,
) -> Option<TypeId> {
    let object_ty = field_access_object_type(emitter, object)?;
    let (_, payload) = emitter.types.peel_access_marker(object_ty);
    let def = struct_def_id_of(payload, emitter.types)?;
    emitter
        .codegen
        .struct_field_info(def, field)
        .map(|info| info.ty)
}

fn field_access_object_type(
    emitter: &ExprEmitter<'_, '_>,
    object: &HirExpression,
) -> Option<TypeId> {
    let raw = match &object.kind {
        HirExpressionKind::Path(def_id) => emitter
            .codegen
            .binding_type(*def_id)
            .or(object.ty)
            .or_else(|| emitter.codegen.binding_type_by_generated_name(*def_id)),
        HirExpressionKind::NonNull(inner, _) => {
            let inner_ty = field_access_object_type(emitter, inner).or(inner.ty)?;
            Some(option_inner_or_self(inner_ty, emitter.types))
        }
        _ => object.ty,
    }?;
    Some(option_inner_or_self(raw, emitter.types))
}

fn struct_def_id_of(type_id: TypeId, types: &TypeTable) -> Option<DefId> {
    match type_from_id(type_id, types) {
        Type::Struct(def_id) => Some(def_id),
        Type::Alias(_, resolved) => struct_def_id_of(resolved, types),
        Type::Ref(_, inner) => struct_def_id_of(inner, types),
        _ => None,
    }
}

fn type_is_trivially_copy(type_id: TypeId, types: &TypeTable) -> bool {
    match type_from_id(type_id, types) {
        Type::Primitive(
            Primitive::Int
            | Primitive::Signed
            | Primitive::Unsigned
            | Primitive::Float
            | Primitive::Bool
            | Primitive::None
            | Primitive::Void,
        ) => true,
        // The unbounded `inf` is a heap bignum: cloned, never copied.
        Type::SizedNumeric(_, width) => !width.is_unbounded(),
        Type::Alias(_, resolved) => type_is_trivially_copy(resolved, types),
        Type::Option(inner) => type_is_trivially_copy(inner, types),
        _ => false,
    }
}

fn list_element_needs_clone(type_id: TypeId, types: &TypeTable) -> bool {
    match type_from_id(type_id, types) {
        Type::Bits(_)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::PolicyFloat(..)
        | Type::RangedFloat { .. }
        | Type::Ref(..) => false,
        Type::Alias(_, resolved) | Type::Option(resolved) => {
            list_element_needs_clone(resolved, types)
        }
        Type::SizedNumeric(_, width) => width.is_unbounded(),
        _ => !type_is_trivially_copy(type_id, types),
    }
}

/// A non-lazy const list of scalar elements, which a read can index through
/// its `&'static [T]` storage without owning a `Vec` copy.
fn const_list_of_copy_elements(
    emitter: &ExprEmitter<'_, '_>,
    object: &HirExpression,
    object_ty: Option<&Type>,
) -> bool {
    let HirExpressionKind::Path(def_id) = &object.kind else {
        return false;
    };
    let Some(Type::Array(element)) = object_ty else {
        return false;
    };
    !emitter.codegen.const_item_is_lazy(*def_id)
        && super::use_site_ownership(emitter, object) == super::UseSiteOwnership::BorrowedConstList
        && matches!(
            type_from_id(*element, emitter.types),
            Type::Primitive(
                Primitive::Int
                    | Primitive::Signed
                    | Primitive::Unsigned
                    | Primitive::Float
                    | Primitive::Bool,
            ) | Type::SizedNumeric(..)
                | Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::RangedInt { .. }
        )
}

fn is_leading_axis_window(
    emitter: &ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
    result_ty: Option<TypeId>,
) -> bool {
    let is_tensor = |ty| {
        crate::tensor_bracket::is_tensor_type(emitter.types, emitter.types.peel_access_marker(ty).1)
    };
    object.ty.is_some_and(is_tensor)
        && result_ty.is_some_and(is_tensor)
        && !matches!(
            index.kind,
            HirExpressionKind::Array(_) | HirExpressionKind::Range { .. }
        )
        && !index.ty.is_some_and(|ty| {
            let ty = emitter.types.peel_access_marker(ty).1;
            crate::tensor_bracket::is_bracket_index_list_type(emitter.types, ty)
                || matches!(emitter.types.get(ty), Type::Range(..))
        })
}

pub(super) fn refuse_tensor_window_destination(
    emitter: &ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    let window = match &expr.kind {
        HirExpressionKind::Index(object, index) => {
            is_leading_axis_window(emitter, object, index, expr.ty)
        }
        HirExpressionKind::MethodCall(receiver, method, generics, args, _) => receiver
            .ty
            .filter(|ty| {
                crate::tensor_bracket::is_tensor_type(
                    emitter.types,
                    emitter.types.peel_access_marker(*ty).1,
                )
            })
            .and_then(|ty| {
                radix_intrinsics::lookup_method_for_type_id(
                    ty,
                    emitter.types,
                    emitter.codegen.resolve_symbol(*method),
                    args.len(),
                )
            })
            .is_some_and(|entry| {
                matches!(
                    entry.mir_kind,
                    radix_intrinsics::IntrinsicMirKind::TensorSliceView
                ) || (!generics.is_empty()
                    && args.is_empty()
                    && radix_intrinsics::IntrinsicId::from_canonical_key(entry.faber_name)
                        == Some(radix_intrinsics::IntrinsicId::View))
            }),
        _ => false,
    };
    if window {
        return Err(tensor_window_not_lowered(
            "writable tensor windows are not lowered on Rust",
        ));
    }
    Ok(())
}

fn tensor_window_not_lowered(message: &str) -> CodegenError {
    CodegenError {
        message: message.to_owned(),
        args: vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            radix_codegen_shared::not_yet_issue("rust_tensor_window_unsupported"),
        )],
    }
}

pub(super) fn generate_index_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if is_leading_axis_window(emitter, object, index, result_ty) {
        return Err(tensor_window_not_lowered(
            "leading-axis tensor windows are not lowered on Rust",
        ));
    }
    let object_ty = object.ty.map(|ty| type_from_id(ty, emitter.types));
    // A mut/ref list parameter wraps its collection carrier in an access marker.
    let object_value_ty = object.ty.map(|ty| {
        let mut value = type_from_id(emitter.types.peel_access_marker(ty).1, emitter.types);
        // HIR can retain nested reference wrappers on a mut parameter's use
        // expression. Strip those wrappers as well as the declared access
        // marker before selecting the checked list-read path.
        loop {
            match value {
                Type::Ref(_, inner) => value = type_from_id(inner, emitter.types),
                Type::Alias(_, inner) => value = type_from_id(inner, emitter.types),
                _ => break value,
            }
        }
    });
    let object_ty = object_ty.map(|ty| match ty {
        // A ref parameter or ref-projected field still has the carrier's
        // checked index semantics; only the Rust expression itself needs the
        // borrow/deref spelling.
        Type::Ref(_, inner) => type_from_id(inner, emitter.types),
        other => other,
    });
    if matches!(object_ty, Some(Type::Primitive(Primitive::String))) {
        return generate_text_index_expr(emitter, object, index);
    }
    if matches!(object_ty, Some(Type::BoundedString { .. })) {
        return generate_bounded_text_index_expr(emitter, object, index);
    }
    if matches!(object_ty, Some(Type::Primitive(Primitive::Ascii))) {
        return generate_ascii_index_expr(emitter, object, index);
    }
    if matches!(object_ty, Some(Type::BoundedAscii { .. })) {
        return generate_bounded_ascii_index_expr(emitter, object, index);
    }
    if matches!(object_ty, Some(Type::Primitive(Primitive::Bytes))) {
        return generate_bytes_index_expr(emitter, object, index);
    }
    // The byte window `bytes[lo‥hi]` of a `lista<b8>` is the window the
    // retired `octeti` word had (need 6a13d711): a fresh `Vec<u8>` copied from
    // the range, in bounds or a trap.
    if let Some(
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. },
    ) = &object_value_ty
        && (matches!(index.kind, HirExpressionKind::Range { .. })
            || matches!(
                index.ty.map(|ty| type_from_id(ty, emitter.types)),
                Some(Type::Range(..))
            ))
    {
        // The list window of any element type: the byte window's copy, with the
        // list's own index trap for an element list.
        let bytes = matches!(
            type_from_id(*element, emitter.types),
            Type::Bits(radix_types::BitsWidth::B8)
        );
        let trap = if bytes {
            TrapKind::BytesIndex
        } else {
            TrapKind::ListIndex
        };
        return generate_window_index_expr(emitter, object, index, trap);
    }
    if matches!(object_ty, Some(Type::BoundedBytes { .. })) {
        return generate_bounded_bytes_index_expr(emitter, object, index);
    }
    if super::ops::tensor_element_through_refs(emitter, object).is_some() {
        if is_tensor_range_index(index) {
            return generate_tensor_range_index_expr(emitter, object, index);
        }
        return generate_tensor_index_expr(emitter, object, index);
    }
    if matches!(object_value_ty, Some(Type::Matrix(..))) && !is_tensor_range_index(index) {
        return generate_matrix_index_expr(emitter, object, index);
    }
    if let Some(Type::Bits(width)) = object_value_ty
        && let Some(word_count) = width.word_count()
    {
        emitter.writer.write("({ let __w = ");
        emitter.generate_narrowed_use(object)?;
        emitter.writer.write("; let __i = ");
        write_usize_cast(emitter, index)?;
        if width == radix_types::BitsWidth::Width(1024) {
            emitter.writer.write(&format!(
                "; if __i >= {word_count} {{ panic!(\"word index out of bounds\"); }} __w[__i] }})"
            ));
        } else {
            emitter.writer.write(&format!(
                "; if __i >= {word_count} {{ panic!(\"word index out of bounds\"); }} ((__w >> (__i * 32)) & 0xffff_ffff) as u32 }})"
            ));
        }
        return Ok(());
    }
    if matches!(object_value_ty, Some(Type::Pages { .. })) {
        emitter.writer.write("({ let __p = &(");
        emitter.generate_narrowed_use(object)?;
        emitter.writer.write("); let __i = ");
        write_usize_cast(emitter, index)?;
        emitter.writer.write("; __p.block(__i) })");
        return Ok(());
    }
    if let Some(Type::Vector(element, _)) = object_value_ty
        && let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } = &index.kind
    {
        return generate_vector_slice_expr(
            emitter,
            object,
            element,
            start,
            end,
            step.as_deref(),
            *kind,
        );
    }
    // A run-time lane select on a vector register value (`[T; N]`): the same
    // checked get as a list (the checked-index law). A literal lane stays the
    // native index; typecheck already bounded it against the literal width.
    let runtime_vector_lane = matches!(object_value_ty, Some(Type::Vector(..)))
        && !matches!(index.kind, HirExpressionKind::Literal(HirLiteral::Int(_)));
    if runtime_vector_lane
        || matches!(
            object_value_ty,
            Some(Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. })
        )
    {
        // Bracket indexing always checks bounds, even when the element or
        // destination is nullable. Rust's `get` adds a separate outer Option.
        if emitter.codegen.range_list_index_is_proven(object, index)
            && let Some(element_ty) = match object_value_ty.as_ref() {
                Some(
                    Type::Array(element)
                    | Type::BoundedArray { element, .. }
                    | Type::RangedArray { element, .. },
                ) => Some(*element),
                _ => None,
            }
        {
            emitter.generate_narrowed_use(object)?;
            emitter.writer.write("[");
            write_usize_cast(emitter, index)?;
            emitter.writer.write("]");
            if list_element_needs_clone(element_ty, emitter.types) {
                emitter.writer.write(".clone()");
            }
            return Ok(());
        }
        emitter.writer.write(&trap_form::some_open());
        if const_list_of_copy_elements(emitter, object, object_ty.as_ref()) {
            // A const list is a `&'static [T]`: read the element in place.
            // Owning it first would copy the whole table for one element.
            if let HirExpressionKind::Path(def_id) = &object.kind {
                emitter.writer.write(emitter.codegen.resolve_def(*def_id));
            }
        } else {
            emitter.generate_narrowed_use(object)?;
        }
        emitter.writer.write(".get(");
        if !try_write_wide_list_index(emitter, index)? {
            write_usize_cast(emitter, index)?;
        }
        emitter.writer.write(").cloned()");
        emitter
            .writer
            .write(&trap_form::some_close(TrapKind::ListIndex));
        return Ok(());
    }

    // Tuple element access via index: iuncta[N] lowers to tuple.N.
    if let Some(Type::Tuple(ref elems)) = object_ty
        && let HirExpressionKind::Literal(HirLiteral::Int(idx)) = index.kind
    {
        let idx = idx as usize;
        if idx < elems.len() {
            emitter.generate_narrowed_use(object)?;
            emitter.writer.write(".");
            emitter.writer.write(&idx.to_string());
            return Ok(());
        }
    }

    // Plain tabula: get + expect traps on missing key (not Index panic alone).
    if let Some(Type::Map(key_ty, _)) = object_ty {
        if emitter.codegen.uses_shared_collection_handles()
            && matches!(object.kind, HirExpressionKind::Field(..))
            && !super::expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, object)
        {
            // Capture the receiver first, evaluate the key next, and borrow
            // the map only after key evaluation. The key can mutate the map.
            emitter.writer.write("({ let __map = (");
            super::generate_postfix_receiver(emitter, object)?;
            emitter.writer.write(").clone(); let __key = ");
            let text_literal = matches!(
                type_from_id(key_ty, emitter.types),
                Type::Primitive(Primitive::String)
            ) && matches!(
                index.kind,
                HirExpressionKind::Literal(HirLiteral::String(_))
            );
            if text_literal {
                emitter.expr_as_type(index, key_ty)?;
            } else {
                emitter.writer.write("&(");
                emitter.expr(index)?;
                emitter.writer.write(")");
            }
            emitter.writer.write("; let __value = ");
            emitter.writer.write(&trap_form::some_open());
            emitter.writer.write("__map.borrow().get(");
            if text_literal {
                emitter.writer.write("&__key");
            } else {
                emitter.writer.write("__key");
            }
            emitter.writer.write(").cloned()");
            emitter
                .writer
                .write(&trap_form::some_close(TrapKind::LedgerKey));
            emitter.writer.write("; __value })");
            return Ok(());
        }
        emitter.writer.write(&trap_form::some_open());
        emitter.generate_narrowed_use(object)?;
        emitter.writer.write(".get(");
        let text_key = matches!(
            type_from_id(key_ty, emitter.types),
            Type::Primitive(Primitive::String)
        );
        let literal_key = matches!(
            index.kind,
            HirExpressionKind::Literal(HirLiteral::String(_))
        );
        // WHY: a string-literal key emits as `&str` and already satisfies
        // `HashMap::get(&Q)`; every other key emits as a value and needs `&`.
        // Adding `&` to the literal path would yield `&&str`, which has no
        // `String: Borrow<Q>` impl and fails rustc (E0277).
        if !text_key || !literal_key {
            emitter.writer.write("&");
        }
        emitter.generate_narrowed_use(index)?;
        emitter.writer.write(&format!(
            ").cloned(){}",
            trap_form::some_close(TrapKind::LedgerKey)
        ));
        return Ok(());
    }

    emitter.generate_narrowed_use(object)?;
    emitter.writer.write("[");
    emitter.expr(index)?;
    emitter.writer.write("]");
    Ok(())
}

/// Range-bracket read on a register vector (`v[lo ‥ hi]` / `v[lo … hi step k]`):
/// typecheck has already proven static bounds and step, so emit a fixed-size
/// `[T; K]` array reading each selected lane from a single-evaluation borrow.
fn generate_vector_slice_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    element: TypeId,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    kind: HirRangeKind,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Literal(HirLiteral::Int(start_val)) = start.kind else {
        return Err(CodegenError {
            message: "vector bracket range needs literal start bound".to_owned(),
            args: Vec::new(),
        });
    };
    let HirExpressionKind::Literal(HirLiteral::Int(end_val)) = end.kind else {
        return Err(CodegenError {
            message: "vector bracket range needs literal end bound".to_owned(),
            args: Vec::new(),
        });
    };
    let step_val = match step {
        Some(step_expr) => {
            let HirExpressionKind::Literal(HirLiteral::Int(step_val)) = step_expr.kind else {
                return Err(CodegenError {
                    message: "vector bracket range needs literal step".to_owned(),
                    args: Vec::new(),
                });
            };
            step_val
        }
        None => 1,
    };
    if step_val == 0 {
        return Err(CodegenError {
            message: "vector bracket range step must be positive".to_owned(),
            args: Vec::new(),
        });
    }
    let end_eff = match kind {
        HirRangeKind::Exclusive => end_val,
        HirRangeKind::Inclusive => end_val.saturating_add(1),
    };
    let vec_tmp = emitter.codegen.temp_name('v', object.id.0);
    let clone_suffix = if list_element_needs_clone(element, emitter.types) {
        ".clone()"
    } else {
        ""
    };
    emitter.writer.write(&format!("{{ let {vec_tmp} = &("));
    emitter.generate_narrowed_use(object)?;
    emitter.writer.write("); [");
    let mut lane = start_val;
    let mut first = true;
    while lane < end_eff {
        if !first {
            emitter.writer.write(", ");
        }
        first = false;
        emitter
            .writer
            .write(&format!("{vec_tmp}[{lane}]{clone_suffix}"));
        lane = match lane.checked_add(step_val) {
            Some(next) => next,
            None => break,
        };
    }
    emitter.writer.write("] }");
    Ok(())
}

/// Coordinate reads of the nested register carrier evaluate the receiver and
/// both coordinates once. Literal coordinate lists stay stack arrays; bound
/// lists keep their runtime length check and every access remains checked.
fn generate_matrix_index_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
) -> Result<(), CodegenError> {
    let matrix = emitter.codegen.temp_name('m', object.id.0);
    let coordinates = emitter.codegen.temp_name('c', index.id.0);
    emitter.writer.write(&format!("{{ let {matrix} = &("));
    emitter.generate_narrowed_use(object)?;
    emitter.writer.write(&format!("); let {coordinates} = "));
    write_tensor_bracket_index_list(emitter, index)?;
    emitter.writer.write("; ");
    emitter.writer.write(&trap_form::some_open());
    emitter.writer.write(&format!(
        "(if {coordinates}.len() == 2 {{ \
         {matrix}.get({coordinates}[0] as usize).and_then(|row| \
         row.get({coordinates}[1] as usize)).cloned() \
         }} else {{ None }})"
    ));
    emitter.writer.write(&trap_form::some_close(TrapKind::Other(
        crate::runtime_contract_tensor::ERR_INDEX_OUT_OF_BOUNDS,
    )));
    emitter.writer.write(" }");
    Ok(())
}

/// Tensor bracket read (`t[i]`) is the FATAL index form (K11-c): a plain `T`
/// or a panic with the runner's fault text, never a `Result` channel. It
/// emits the runtime `index_get` carrier, so an enclosing `⇥` function cannot
/// catch or propagate it. The index may be scalar (rank-1 only, wrapped to a
/// one-element `[i64; 1]`) or an integer list (passed through the runtime
/// boundary helper).
pub(super) fn generate_tensor_index_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
) -> Result<(), CodegenError> {
    if let Some((role, access)) = emitter.codegen.tensor_loop_access_binding(object) {
        let proof = emitter.codegen.tensor_loop_index_proof(index);
        // The plain-slice kernel body (§5.1): a proven own-coordinate read
        // addresses the slot's slice through the per-iteration linear
        // binding. Destination reads keep their accessor (a written slot may
        // be read back through `destination_get_lane`'s own semantics).
        if role == TensorLoopAccessRole::Source
            && let Some(linear) = emitter.codegen.tensor_loop_plain_linear()
            && proof.is_some()
        {
            emitter.writer.write(&access);
            emitter.writer.write(".lane_at(");
            emitter.writer.write(&linear);
            emitter.writer.write(")");
            return Ok(());
        }
        if let Some(rows) = emitter.codegen.tensor_loop_rows()
            && let Some(proof) = &proof
        {
            // The admitted rank-two range body: proven reads address the
            // per-row plain slices borrowed before the column loop. The
            // shape proof ties both loop ends below the shape extents, so an
            // axis-one neighbour stays inside the row slice; plain indexing
            // keeps the generated loop safe and LLVM drops the bounds
            // checks given that proof.
            let column = rows.column.as_str();
            let indexed =
                |slice: &Option<String>, arithmetic: &str| -> Result<String, CodegenError> {
                    let slice = slice.as_ref().ok_or_else(|| CodegenError {
                        message: "tensor loop rows addressing lacks the used row slice".to_owned(),
                        args: Vec::new(),
                    })?;
                    Ok(format!("{slice}[{column} as usize{arithmetic}]"))
                };
            let expression = match (role, proof.offset) {
                (TensorLoopAccessRole::Source, None) => indexed(&rows.mid, "")?,
                (TensorLoopAccessRole::Source, Some((0, -1))) => indexed(&rows.up, "")?,
                (TensorLoopAccessRole::Source, Some((0, 1))) => indexed(&rows.down, "")?,
                (TensorLoopAccessRole::Source, Some((1, -1))) => indexed(&rows.mid, " - 1")?,
                (TensorLoopAccessRole::Source, Some((1, 1))) => indexed(&rows.mid, " + 1")?,
                (TensorLoopAccessRole::Destination, None) => {
                    format!("{}[{column} as usize]", rows.out)
                }
                _ => {
                    return Err(CodegenError {
                        message: "tensor loop rows addressing cannot express this access"
                            .to_owned(),
                        args: Vec::new(),
                    });
                }
            };
            emitter.writer.write(&expression);
            return Ok(());
        }
        if let Some(proof) = &proof
            && let Some((axis, offset)) = proof.offset
            && role == TensorLoopAccessRole::Source
        {
            emitter.writer.write(&access);
            emitter.writer.write(".source_get_lane_axis_offset(&[");
            for (position, coordinate) in proof.coordinates.iter().enumerate() {
                if position > 0 {
                    emitter.writer.write(", ");
                }
                emitter
                    .writer
                    .write(emitter.codegen.resolve_def(*coordinate));
            }
            emitter
                .writer
                .write(&format!("], {axis}usize, {offset}i64)"));
            return Ok(());
        }
        emitter.writer.write(&access);
        emitter.writer.write(match (role, proof.is_some()) {
            (TensorLoopAccessRole::Source, true) => ".source_get_lane(&",
            (TensorLoopAccessRole::Destination, true) => ".destination_get_lane(&",
            (TensorLoopAccessRole::Source, false) => ".source_get(&",
            (TensorLoopAccessRole::Destination, false) => ".destination_get(&",
        });
        write_tensor_bracket_index_list(emitter, index)?;
        emitter.writer.write(")");
        return Ok(());
    }
    if let Some(rewritten) = super::read_region_access::rewrite_read(emitter, object, index)? {
        return Ok(rewritten);
    }
    emitter.generate_narrowed_use(object)?;
    // A bit-packed tensor reads through the element's native carrier: the
    // generic accessor needs the carrier pinned at the call.
    let packed_carrier = super::ops::tensor_element_through_refs(emitter, object)
        .and_then(|elem| crate::types::packed_tensor_element_width(elem, emitter.types))
        .map(|(_, carrier)| format!(".index_get::<{carrier}>(&"));
    match packed_carrier {
        Some(prefix) => emitter.writer.write(&prefix),
        None => emitter.writer.write(".index_get(&"),
    }
    write_tensor_bracket_index_list(emitter, index)?;
    emitter.writer.write(")");
    Ok(())
}

/// Whether a bracket index is the range form of a tensor slice: a single
/// `Intervallum` (rank-1) or an all-`Expr` array holding at least one
/// `Intervallum` (per-slot, one entry per axis).
fn is_tensor_range_index(index: &HirExpression) -> bool {
    match &index.kind {
        HirExpressionKind::Range { .. } => true,
        HirExpressionKind::Array(elements) => {
            !elements.is_empty()
                && elements
                    .iter()
                    .all(|element| matches!(element, HirArrayElement::Expr(_)))
                && elements.iter().any(|element| {
                    matches!(
                        element,
                        HirArrayElement::Expr(element)
                            if matches!(element.kind, HirExpressionKind::Range { ..})
                    )
                })
        }
        _ => false,
    }
}

/// Tensor bracket range (`t[1 ‥ 3]`, `t[[1, 0 ‥ 3]]`) is the FATAL slice form:
/// the runtime `index_slice_nd` carrier returns the view directly and traps on
/// an invalid bound, never a `Result` channel.
///
/// One slot is written per axis, uniform for both brace forms: an
/// `Intervallum` slot contributes `(start, end, step-or-1, keep = true,
/// inclusive = kind)`, an integer slot contributes `(k, k, 1, keep = false,
/// inclusive = true)` so the runtime end stays `k + 1`.
///
/// WHY: bounds render as bare decimal literals when the operand is a literal
/// (the `&[i64]` parameter infers the type); any computed bound keeps the
/// `(expr) as i64` widening.
fn generate_tensor_range_index_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
) -> Result<(), CodegenError> {
    let mut columns = TensorRangeColumns::default();
    match &index.kind {
        HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } => columns.push_range(emitter, start, end, step.as_deref(), *kind)?,
        HirExpressionKind::Array(elements) => {
            for element in elements {
                let HirArrayElement::Expr(element) = element else {
                    continue;
                };
                if let HirExpressionKind::Range {
                    start,
                    end,
                    step,
                    kind,
                    ..
                } = &element.kind
                {
                    columns.push_range(emitter, start, end, step.as_deref(), *kind)?;
                } else {
                    columns.push_index(emitter, element)?;
                }
            }
        }
        _ => {}
    }
    emitter.generate_narrowed_use(object)?;
    emitter.writer.write(".index_slice_nd(&");
    write_tensor_range_list(emitter, &columns.starts);
    emitter.writer.write(", &");
    write_tensor_range_list(emitter, &columns.ends);
    emitter.writer.write(", &");
    write_tensor_range_list(emitter, &columns.steps);
    emitter.writer.write(", &");
    write_tensor_range_list(emitter, &columns.keeps);
    emitter.writer.write(", &");
    write_tensor_range_list(emitter, &columns.inclusives);
    emitter.writer.write(")");
    Ok(())
}

/// The five parallel slot lists of a tensor bracket range.
#[derive(Default)]
struct TensorRangeColumns {
    starts: Vec<String>,
    ends: Vec<String>,
    steps: Vec<String>,
    keeps: Vec<String>,
    inclusives: Vec<String>,
}

impl TensorRangeColumns {
    fn push_range(
        &mut self,
        emitter: &mut ExprEmitter<'_, '_>,
        start: &HirExpression,
        end: &HirExpression,
        step: Option<&HirExpression>,
        kind: HirRangeKind,
    ) -> Result<(), CodegenError> {
        self.starts.push(write_tensor_range_scalar(emitter, start)?);
        self.ends.push(write_tensor_range_scalar(emitter, end)?);
        self.steps.push(match step {
            Some(step) => write_tensor_range_scalar(emitter, step)?,
            None => "1".to_string(),
        });
        self.keeps.push("true".to_string());
        self.inclusives.push(match kind {
            HirRangeKind::Inclusive => "true".to_string(),
            HirRangeKind::Exclusive => "false".to_string(),
        });
        Ok(())
    }

    fn push_index(
        &mut self,
        emitter: &mut ExprEmitter<'_, '_>,
        index: &HirExpression,
    ) -> Result<(), CodegenError> {
        let slot = write_tensor_range_scalar(emitter, index)?;
        self.starts.push(slot.clone());
        self.ends.push(slot);
        self.steps.push("1".to_string());
        self.keeps.push("false".to_string());
        self.inclusives.push("true".to_string());
        Ok(())
    }
}

/// Render one range bound or slot index as an `i64` literal: a bare decimal
/// literal stays bare (the `&[i64]` parameter infers the type), any computed
/// operand widens through `(expr) as i64`.
fn write_tensor_range_scalar(
    emitter: &mut ExprEmitter<'_, '_>,
    operand: &HirExpression,
) -> Result<String, CodegenError> {
    let mut scratch = CodeWriter::new();
    ExprEmitter {
        codegen: emitter.codegen,
        types: emitter.types,
        writer: &mut scratch,
        expected_ty: emitter.expected_ty,
        policy: emitter.policy,
        counted_list_reservation: None,
        counted_list_fill: None,
        expr_overrides: Vec::new(),
        peeled_witness_args: Vec::new(),
        in_wrapping_store_value: false,
    }
    .expr(operand)?;
    let text = scratch.finish();
    if !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Ok(text);
    }
    Ok(format!("({text}) as i64"))
}

fn write_tensor_range_list(emitter: &mut ExprEmitter<'_, '_>, values: &[String]) {
    emitter.writer.write("[");
    for (position, value) in values.iter().enumerate() {
        if position > 0 {
            emitter.writer.write(", ");
        }
        emitter.writer.write(value);
    }
    emitter.writer.write("]");
}

/// Emit a tensor bracket index as an `i64` slice runtime-boundary value
/// (the caller writes the `&`).
///
/// A scalar integer index (rank-1) is wrapped into a one-element
/// `[(index) as i64]`; a list-shaped index reuses the shared
/// `write_lista_i64_arg` helper that widens each element to `i64`.
pub(super) fn write_tensor_bracket_index_list(
    emitter: &mut ExprEmitter<'_, '_>,
    index: &HirExpression,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Array(elements) = &index.kind
        && elements
            .iter()
            .all(|element| matches!(element, HirArrayElement::Expr(_)))
    {
        // A literal `[r, c]` index is one stack array of `i64`, not a `vec!`
        // that is then collected into a second `Vec`.
        emitter.writer.write("[");
        for (position, element) in elements.iter().enumerate() {
            let HirArrayElement::Expr(element) = element else {
                continue;
            };
            if position > 0 {
                emitter.writer.write(", ");
            }
            emitter.writer.write("(");
            emitter.expr(element)?;
            emitter.writer.write(") as i64");
        }
        emitter.writer.write("]");
        return Ok(());
    }
    if crate::tensor_bracket::is_bracket_index_list_expr(index, emitter.types) {
        return super::call::write_list_i64_arg(emitter, index);
    }
    emitter.writer.write("[(");
    emitter.expr(index)?;
    emitter.writer.write(") as i64]");
    Ok(())
}

fn generate_text_index_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        ..
    } = &index.kind
    {
        let t = emitter.codegen.temp_name('t', 0);
        let s = emitter.codegen.temp_name('s', 0);
        let e = emitter.codegen.temp_name('e', 0);
        let d = emitter.codegen.temp_name('d', 0);
        // WHY: borrow the source: `let t = s;` would move an owned `String`
        // out of its binding and break any later use of `s` (E0382).
        emitter.writer.write(&format!("({{ let {t} = &("));
        emitter.generate_narrowed_use(object)?;
        emitter.writer.write(")");
        emitter.writer.write(&format!("; let {s} = "));
        write_checked_window_bounds(emitter, start, end, *kind, &s, &e, step.as_deref(), &d)?;
        emitter.writer.write(&format!("let {d} = "));
        write_window_step(emitter, step.as_deref(), &d)?;
        emitter.writer.write(&format!(
            "; faber::textus::char_window({t}, {s}, {e}, {d}) }})"
        ));
    } else {
        write_checked_text_scalar_index(emitter, object, index, TrapKind::TextIndex, |index| {
            format!(".chars().nth({index})")
        })?;
    }
    Ok(())
}

/// Emit an index on `textus<N>`. The carrier stores Unicode scalars directly,
/// so scalar access is one slot lookup returning `char` (`littera`). Ranges
/// keep the unbounded `textus` substring shape.
fn generate_bounded_text_index_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        ..
    } = &index.kind
    {
        let t = emitter.codegen.temp_name('t', 5);
        let s = emitter.codegen.temp_name('s', 5);
        let e = emitter.codegen.temp_name('e', 5);
        let d = emitter.codegen.temp_name('d', 5);
        emitter.writer.write(&format!("({{ let {t} = "));
        emitter.generate_narrowed_use(object)?;
        emitter.writer.write(".to_textus()");
        emitter.writer.write(&format!("; let {s} = "));
        write_checked_window_bounds(emitter, start, end, *kind, &s, &e, step.as_deref(), &d)?;
        emitter.writer.write("let ");
        emitter.writer.write(&d);
        emitter.writer.write(" = ");
        write_window_step(emitter, step.as_deref(), &d)?;
        emitter.writer.write(&format!(
            "; faber::textus::char_window(&{t}, {s}, {e}, {d}) }})"
        ));
    } else {
        write_checked_text_scalar_index(emitter, object, index, TrapKind::TextIndex, |index| {
            format!(".as_scalars().get({index}).copied()")
        })?;
    }
    Ok(())
}

/// Emit an index on `ascii<N>`: one `char` (`littera`, D10.3) read from the
/// initialized byte prefix. Ranges keep the existing text substring shape.
fn generate_bounded_ascii_index_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        ..
    } = &index.kind
    {
        let t = emitter.codegen.temp_name('t', 3);
        let s = emitter.codegen.temp_name('s', 3);
        let e = emitter.codegen.temp_name('e', 3);
        let d = emitter.codegen.temp_name('d', 3);
        // WHY: borrow the source: `let t = s;` would move the owned `AsciiN`
        // carrier out of its binding and break any later use of `s` (E0382).
        emitter.writer.write(&format!("({{ let {t} = &("));
        emitter.generate_narrowed_use(object)?;
        emitter.writer.write(")");
        emitter.writer.write(&format!("; let {s} = "));
        write_checked_window_bounds(emitter, start, end, *kind, &s, &e, step.as_deref(), &d)?;
        emitter.writer.write("let ");
        emitter.writer.write(&d);
        emitter.writer.write(" = ");
        write_window_step(emitter, step.as_deref(), &d)?;
        emitter.writer.write(&format!(
            "; faber::textus::char_window({t}.as_str(), {s}, {e}, {d}) }})"
        ));
    } else {
        write_checked_text_scalar_index(emitter, object, index, TrapKind::AsciiIndex, |index| {
            format!(".as_bytes().get({index}).copied().map(char::from)")
        })?;
    }
    Ok(())
}

/// Emit a scalar index on an `ascii` value.
///
/// WHY: `ascii` is guaranteed single-byte-per-character, so direct byte
/// indexing (`as_bytes()[i]`) is O(1) and zero-allocation. The byte value is
/// also the Unicode scalar value for all ASCII characters (0x00–0x7F).
/// OOB traps; use optional chain `?[i]` for fallible access.
fn generate_ascii_index_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        ..
    } = &index.kind
    {
        let t = emitter.codegen.temp_name('t', 1);
        let s = emitter.codegen.temp_name('s', 1);
        let e = emitter.codegen.temp_name('e', 1);
        let d = emitter.codegen.temp_name('d', 1);
        emitter.writer.write(&format!("({{ let {t} = "));
        emitter.generate_narrowed_use(object)?;
        emitter.writer.write(".to_textus()");
        emitter.writer.write(&format!("; let {s} = "));
        write_checked_window_bounds(emitter, start, end, *kind, &s, &e, step.as_deref(), &d)?;
        emitter.writer.write(&format!("let {d} = "));
        write_window_step(emitter, step.as_deref(), &d)?;
        emitter.writer.write(&format!(
            "; faber::textus::char_window(&{t}, {s}, {e}, {d}) }})"
        ));
    } else {
        write_checked_text_scalar_index(emitter, object, index, TrapKind::AsciiIndex, |index| {
            format!(".as_bytes().get({index}).copied().map(char::from)")
        })?;
    }
    Ok(())
}

/// `<start> as i128; let {e} = <end> as i128; ` then a computed step bound to
/// `{d}` ([`write_window_step_value`]), then the checks. Both bounds stay
/// signed until the negative-index check, including the original inclusive end
/// (otherwise `-1` can look like an empty window). Then the inclusive end is
/// advanced and both bounds left widened (`u128`, the exact image of the
/// non-negative `i128` values) for the range check and its trap text: an
/// inclusive `u64` maximum reports its exact exclusive end `2^64`, never a
/// saturated `usize::MAX`. Only the window helper narrows, after its check;
/// see [`write_range_value_window_bounds`]. The step is evaluated between the
/// bound values and the checks so that a negative bound never suppresses its
/// effects; its positivity is decided later by `range_step`.
fn write_checked_window_bounds(
    emitter: &mut ExprEmitter<'_, '_>,
    start: &HirExpression,
    end: &HirExpression,
    kind: HirRangeKind,
    s: &str,
    e: &str,
    step: Option<&HirExpression>,
    d: &str,
) -> Result<(), CodegenError> {
    write_as_cast(emitter, start, "i128")?;
    emitter.writer.write(&format!("; let {e} = "));
    write_as_cast(emitter, end, "i128")?;
    write_window_step_value(emitter, step, d)?;
    let check = trap_form::require(&format!("{s} >= 0 && {e} >= 0"), TrapKind::NegativeIndex);
    emitter.writer.write(&format!(
        "; {check}; let {s} = {s} as u128; let {e} = {e} as u128"
    ));
    emitter.writer.write(match kind {
        HirRangeKind::Exclusive => "; ",
        HirRangeKind::Inclusive => " + 1; ",
    });
    Ok(())
}

/// `; let s = r.initium; let e = r.finis; <negative check>; <widened bounds>`
/// for a range value `r`: the raw bounds keep their own type until the
/// negative-index check, then widen like [`write_checked_window_bounds`] and
/// advance an inclusive end in `u128`, so the range trap formats the exact
/// exclusive end. The range check and the narrowing that follows it are the
/// caller's.
fn write_range_value_window_bounds(
    emitter: &mut ExprEmitter<'_, '_>,
    r: &str,
    s: &str,
    e: &str,
) -> Result<(), CodegenError> {
    let signed_check = trap_form::require(
        &format!("({s} as i128) >= 0 && ({e} as i128) >= 0"),
        TrapKind::NegativeIndex,
    );
    emitter.writer.write(&format!(
        "; let {s} = {r}.initium; let {e} = {r}.finis; {signed_check}; \
         let {s} = ({s} as i128) as u128; let {e} = ({e} as i128) as u128; \
         let {e} = match {r}.kind {{ \
             faber::IntervallumKind::Inclusive => {e} + 1, \
             faber::IntervallumKind::Exclusive => {e} \
         }}; "
    ));
    Ok(())
}

/// Borrow the receiver before evaluating the index. A negative scalar index
/// has its own trap; an index too large for `usize` is out of bounds.
fn write_checked_text_scalar_index(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
    bounds_trap: TrapKind,
    lookup: impl FnOnce(&str) -> String,
) -> Result<(), CodegenError> {
    let receiver = emitter.codegen.temp_name('t', object.id.0);
    let position = emitter.codegen.temp_name('n', index.id.0);
    emitter.writer.write(&format!("({{ let {receiver} = &("));
    emitter.generate_narrowed_use(object)?;
    emitter.writer.write(&format!("); let {position} = "));
    write_as_cast(emitter, index, "i128")?;
    let non_negative = trap_form::require(&format!("{position} >= 0"), TrapKind::NegativeIndex);
    let in_bounds = trap_form::some_close(bounds_trap);
    let some = trap_form::some_open();
    let access = lookup(&position);
    emitter.writer.write(&format!(
        "; {non_negative}; let {position} = {some}usize::try_from({position}).ok(){in_bounds}; \
         {some}{receiver}{access}{in_bounds} }})"
    ));
    Ok(())
}

/// `octeti[i]` is one byte (`u8`) via `.get(…).copied()`. `octeti[lo‥hi]` is a
/// fully-in-bounds slice copy. Out of range traps — no `saturating_sub`.
fn generate_bytes_index_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
) -> Result<(), CodegenError> {
    generate_window_index_expr(emitter, object, index, TrapKind::BytesIndex)
}

/// `xs[lo‥hi]` on a byte or element list: a fresh list copied from the range,
/// in bounds or a trap of the given kind; a plain index reads one byte.
fn generate_window_index_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
    trap: TrapKind,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        ..
    } = &index.kind
    {
        if matches!(trap, TrapKind::ListIndex) {
            return generate_list_window_from_bounds(
                emitter,
                object,
                start,
                end,
                step.as_deref(),
                *kind,
            );
        }
        return generate_bytes_range_from_bounds(
            emitter,
            object,
            start,
            end,
            step.as_deref(),
            *kind,
            trap,
        );
    }
    if matches!(
        index.ty.map(|ty| type_from_id(ty, emitter.types)),
        Some(Type::Range(..))
    ) {
        if matches!(trap, TrapKind::ListIndex) {
            return generate_list_window_from_range_value(emitter, object, index);
        }
        return generate_bytes_range_from_range_value(emitter, object, index, trap);
    }
    emitter.writer.write(&trap_form::some_open());
    emitter.generate_narrowed_use(object)?;
    emitter.writer.write(".get(");
    write_usize_cast(emitter, index)?;
    emitter.writer.write(&format!(
        ").copied(){}",
        trap_form::some_close(TrapKind::BytesIndex)
    ));
    Ok(())
}

/// `xs[lo‥hi]` on an element list: a fresh list copied from the range through
/// the runtime window helper, which dies with the runner's outside-window
/// words (`list range lo‥hi outside 0‥len`) instead of clamping or using the
/// single-index trap text.
fn generate_list_window_from_bounds(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    kind: HirRangeKind,
) -> Result<(), CodegenError> {
    let t = emitter.codegen.temp_name('t', 2);
    let s = emitter.codegen.temp_name('s', 2);
    let e = emitter.codegen.temp_name('e', 2);
    let d = emitter.codegen.temp_name('d', 2);
    emitter.writer.write(&format!("({{ let {t} = "));
    write_bytes_slice_receiver_bind(emitter, object)?;
    emitter.writer.write(&format!("; let {s} = "));
    write_checked_window_bounds(emitter, start, end, kind, &s, &e, step, &d)?;
    emitter.writer.write(&format!("let {d} = "));
    write_window_step(emitter, step, &d)?;
    emitter.writer.write(&format!(
        "; faber::lista_window::window(&{t}, {s}, {e}, {d}) }})"
    ));
    Ok(())
}

/// `xs[r]` with `r` an interval value: the bounds-and-step window of
/// [`generate_list_window_from_bounds`], reading the bounds from the value.
fn generate_list_window_from_range_value(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
) -> Result<(), CodegenError> {
    let t = emitter.codegen.temp_name('t', 3);
    let r = emitter.codegen.temp_name('t', 4);
    let s = emitter.codegen.temp_name('s', 3);
    let e = emitter.codegen.temp_name('e', 3);
    let d = emitter.codegen.temp_name('d', 3);
    emitter.writer.write(&format!("({{ let {t} = "));
    write_bytes_slice_receiver_bind(emitter, object)?;
    emitter.writer.write(&format!("; let {r} = "));
    emitter.expr(index)?;
    write_range_value_window_bounds(emitter, &r, &s, &e)?;
    emitter.writer.write(&format!(
        "let {d} = faber::textus::range_step({r}.gradus as i128); \
        faber::lista_window::window(&{t}, {s}, {e}, {d}) }})"
    ));
    Ok(())
}

/// `octeti<N>[i]` is the live byte via the carrier's prefix-only `get`.
/// Spare `len..N` is not readable. Ranges copy an in-bounds prefix window
/// into unbounded `octeti` (`Vec<u8>`).
fn generate_bounded_bytes_index_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        ..
    } = &index.kind
    {
        return generate_bytes_range_from_bounds(
            emitter,
            object,
            start,
            end,
            step.as_deref(),
            *kind,
            TrapKind::BytesIndex,
        );
    }
    if matches!(
        index.ty.map(|ty| type_from_id(ty, emitter.types)),
        Some(Type::Range(..))
    ) {
        return generate_bytes_range_from_range_value(emitter, object, index, TrapKind::BytesIndex);
    }
    emitter.writer.write(&trap_form::some_open());
    emitter.generate_narrowed_use(object)?;
    emitter.writer.write(".get(");
    write_usize_cast(emitter, index)?;
    emitter.writer.write(")");
    if object.ty.is_some_and(|ty| {
        emitter.types.peel_access_marker(ty).0 == Some(radix_types::AccessMarker::Ref)
    }) {
        emitter.writer.write(".copied()");
    }
    emitter
        .writer
        .write(&trap_form::some_close(TrapKind::BytesIndex));
    Ok(())
}

fn generate_bytes_range_from_bounds(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    kind: HirRangeKind,
    trap: TrapKind,
) -> Result<(), CodegenError> {
    let t = emitter.codegen.temp_name('t', 2);
    let s = emitter.codegen.temp_name('s', 2);
    let e = emitter.codegen.temp_name('e', 2);
    let d = emitter.codegen.temp_name('d', 2);
    emitter.writer.write(&format!("({{ let {t} = "));
    if safe_local_byte_receiver(emitter, object)
        && harmless_window_expr(start)
        && harmless_window_expr(end)
        && step.is_none_or(harmless_window_expr)
    {
        emitter.writer.write("&(");
        emitter.generate_narrowed_use(object)?;
        emitter.writer.write(")");
    } else {
        write_bytes_slice_receiver_bind(emitter, object)?;
    }
    emitter.writer.write(&format!("; let {s} = "));
    write_checked_window_bounds(emitter, start, end, kind, &s, &e, step, &d)?;
    emitter.writer.write(&format!(
        "{}; ",
        trap_form::require(&format!("{s} <= {e} && {e} <= {t}.len() as u128"), trap)
    ));
    if step.is_some() {
        // `xs[a‥b step n]` keeps every n-th element of the window.
        emitter
            .writer
            .write(&format!("{t}[{s} as usize..{e} as usize].iter().step_by("));
        write_window_step(emitter, step, &d)?;
        emitter.writer.write(").cloned().collect::<Vec<_>>() })");
    } else {
        emitter
            .writer
            .write(&format!("{t}[{s} as usize..{e} as usize].to_vec() }})"));
    }
    Ok(())
}

fn generate_bytes_range_from_range_value(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
    trap: TrapKind,
) -> Result<(), CodegenError> {
    let t = emitter.codegen.temp_name('t', 3);
    let r = emitter.codegen.temp_name('t', 4);
    let s = emitter.codegen.temp_name('s', 3);
    let e = emitter.codegen.temp_name('e', 3);
    emitter.writer.write(&format!("({{ let {t} = "));
    if safe_local_byte_receiver(emitter, object) && harmless_window_expr(index) {
        emitter.writer.write("&(");
        emitter.generate_narrowed_use(object)?;
        emitter.writer.write(")");
    } else {
        write_bytes_slice_receiver_bind(emitter, object)?;
    }
    emitter.writer.write(&format!("; let {r} = "));
    emitter.expr(index)?;
    write_range_value_window_bounds(emitter, &r, &s, &e)?;
    emitter.writer.write(&format!(
        "{check}; {t}[{s} as usize..{e} as usize].iter().step_by({r}.gradus as usize).cloned().collect::<Vec<_>>() }})",
        check = trap_form::require(&format!("{s} <= {e} && {e} <= {t}.len() as u128"), trap)
    ));
    Ok(())
}

// Only simple, side-effect-free bounds can run while the receiver is borrowed.
// Calls and projections deliberately fall back to the snapshot copy.
fn harmless_window_expr(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(_) | HirExpressionKind::Path(_) => true,
        HirExpressionKind::Unary(_, inner) => harmless_window_expr(inner),
        HirExpressionKind::Binary(_, left, right) => {
            harmless_window_expr(left) && harmless_window_expr(right)
        }
        _ => false,
    }
}

fn safe_local_byte_receiver(emitter: &ExprEmitter<'_, '_>, object: &HirExpression) -> bool {
    let HirExpressionKind::Path(def) = object.kind else {
        return false;
    };
    if emitter.codegen.binding_is_parameter(def)
        || emitter.codegen.local_requires_mutable_binding(def)
        || emitter.codegen.local_alias_bind_source(def).is_some()
        || emitter.codegen.alias_emits_as_root(def).is_some()
        || emitter.codegen.shared_capture(def).is_some()
        || emitter.codegen.indexed_list_alias(def).is_some()
        || emitter.codegen.unsupported_indexed_list_alias(def)
    {
        return false;
    }
    emitter.codegen.binding_type(def).is_some_and(|ty| {
        matches!(type_from_id(ty, emitter.types), Type::Primitive(Primitive::Bytes))
            || matches!(type_from_id(ty, emitter.types), Type::Array(element)
                if matches!(type_from_id(element, emitter.types), Type::Bits(radix_types::BitsWidth::B8)))
    })
}

/// Both slice desugars bind the receiver to a hygiene temp (`let t = buf;`),
/// which consumes the place and kills later reads (U11 cause K, E0382).
/// Faber value semantics copies on bind: the SCR-07 plan decides
/// duplicate-then-own when attached; the unplanned fallback clones owned
/// bytes carriers (bytes twin of `stmt::local_init_consumes_owned_place`).
fn write_bytes_slice_receiver_bind(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
) -> Result<(), CodegenError> {
    // A field expression is a place (`s.xs`), not an owned receiver. Bind a
    // reference so the range copy below does not move the field out of `s` —
    // especially when this expression is emitted in a loop.
    if matches!(object.kind, HirExpressionKind::Field(_, _)) {
        emitter.writer.write("&(");
        emitter.generate_narrowed_use(object)?;
        emitter.writer.write(")");
        return Ok(());
    }
    // A borrowed slice parameter already lives behind a reference: its
    // narrowed use derefs to the place, so bind the reference itself — an
    // unsized place cannot clone.
    if let HirExpressionKind::Path(def) = &object.kind
        && emitter.codegen.binding_is_borrowed_param(*def)
    {
        emitter.writer.write("&(");
        emitter.generate_narrowed_use(object)?;
        emitter.writer.write(")");
        return Ok(());
    }

    emitter.generate_narrowed_use(object)?;
    let clones = match super::planned_clone_at(emitter.codegen, object.id)? {
        Some(planned) => planned,
        None => slice_receiver_is_owned_bytes(emitter, object),
    };
    if clones {
        emitter.writer.write(".clone()");
    }
    Ok(())
}

fn slice_receiver_is_owned_bytes(emitter: &ExprEmitter<'_, '_>, object: &HirExpression) -> bool {
    let HirExpressionKind::Path(source) = &object.kind else {
        return false;
    };
    emitter
        .codegen
        .binding_type(*source)
        .or(object.ty)
        .is_some_and(|ty| match type_from_id(ty, emitter.types) {
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => true,
            // A `lista<b8>` is the byte list the retired `octeti` word named.
            // Any list window copies from an owned receiver, byte list or not.
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } => true,
            _ => false,
        })
}
