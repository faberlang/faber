//! Checked in-place list insertion and exchange for the Rust emitter.

use super::{
    CodegenError, ExprEmitter, HirCallArg, HirExpression, HirExpressionKind, MethodIntrinsic, Type,
    TypeId, type_from_id,
};
use radix_hir::{HirId, HirLiteral, HirNonNullKind};

// Match the runtime's recursive `From` implementations, not merely the
// outer map shape. Optional map values only have an implementation for Valor.
fn map_element_into_value(ty: TypeId, types: &radix_types::TypeTable) -> bool {
    use radix_types::{NumericWidth as W, Primitive as P};
    if let Some(inner) = types.nullable_inner(ty) {
        return matches!(type_from_id(inner, types), Type::Primitive(P::Value));
    }
    // Policy cells use their declared Rust carrier, unlike bare f16/bf16
    // and FloatBits, which the type emitter explicitly represents as f32/f64.
    match types.get(ty) {
        Type::Alias(_, inner) => return map_element_into_value(*inner, types),
        Type::PolicyFloat(_, width) | Type::RangedFloat { width, .. }
            if !matches!(width, W::F32 | W::F64) =>
        {
            return false;
        }
        _ => {}
    }
    match type_from_id(ty, types) {
        Type::Primitive(
            P::Int
            | P::Signed
            | P::Unsigned
            | P::Decimal
            | P::Float
            | P::Bool
            | P::String
            | P::Ascii
            | P::Value
            | P::Instant
            | P::Json
            | P::None
            | P::Void
            | P::Bytes,
        ) => true,
        Type::SizedNumeric(
            P::Int,
            W::I8
            | W::I16
            | W::I32
            | W::I64
            | W::U8
            | W::U16
            | W::U32
            | W::U64
            | W::Inf
            | W::SignedBits(1..=128)
            | W::UnsignedBits(1..=128),
        )
        | Type::SizedNumeric(P::Float, W::F16 | W::BF16 | W::F32 | W::F64 | W::FloatBits(_)) => {
            true
        }
        Type::Array(element) | Type::RangedArray { element, .. } => {
            map_element_into_value(element, types)
        }
        Type::Map(key, element) => {
            matches!(type_from_id(key, types), Type::Primitive(P::String))
                && map_element_into_value(element, types)
        }
        _ => false,
    }
}

// Vec-to-Valor conversion is recursive. Bounded lists do not use Vec's carrier.
fn list_element_into_value(ty: TypeId, types: &radix_types::TypeTable) -> bool {
    match type_from_id(ty, types) {
        Type::Array(element) => list_element_into_value(element, types),
        Type::RangedArray { .. } | Type::BoundedArray { .. } => false,
        _ => map_element_into_value(ty, types),
    }
}

fn refusal() -> CodegenError {
    CodegenError {
        message: "list insert/swap receiver is not supported on the Rust target yet".to_owned(),
        args: vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "list_insert_swap_rust_not_yet",
        )],
    }
}

fn element_conversion_refusal() -> CodegenError {
    CodegenError {
        message: "list insert element conversion is not supported on the Rust target yet"
            .to_owned(),
        args: vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "list_insert_element_conversion_rust_not_yet",
        )],
    }
}

// A decimal has no `valor` carrier on the Rust runtime: boxing its scaled
// integer storage would store the raw carrier as a plain number. Refuse the
// same fail-closed boundary the MIR lowering keeps for this conversion.
fn decimal_into_value_source(ty: TypeId, types: &radix_types::TypeTable) -> bool {
    use radix_types::{NumericWidth as W, Primitive as P};
    match type_from_id(ty, types) {
        Type::Primitive(P::Decimal) => true,
        Type::SizedNumeric(P::Int, W::D64 | W::DecimalBits(_)) => true,
        Type::Array(element) | Type::RangedArray { element, .. } => {
            decimal_into_value_source(element, types)
        }
        Type::Map(_, element) => decimal_into_value_source(element, types),
        Type::Option(inner) => decimal_into_value_source(inner, types),
        _ => false,
    }
}

/// Save each index and validate that projection before the next index or any
/// argument runs. Each validation borrow ends immediately; no exclusive
/// borrow remains while arguments read the same stored list.
fn stabilize(
    emitter: &mut ExprEmitter<'_, '_>,
    place: &HirExpression,
    temps: &mut Vec<(HirId, String)>,
    top_level: bool,
) -> Result<(), CodegenError> {
    match &place.kind {
        HirExpressionKind::Path(_) => Ok(()),
        HirExpressionKind::NonNull(object, HirNonNullKind::Value) => {
            if !matches!(object.kind, HirExpressionKind::Path(_)) {
                stabilize(emitter, object, temps, false)?;
                if !super::super::super::option::expr_type_is_option(object, emitter.types) {
                    return Err(refusal());
                }
            }
            // Assert before evaluating any method arguments, but do not retain
            // the mutable borrow while those arguments run.
            emitter.writer.write("{ let _ = ");
            write_receiver(emitter, place, temps)?;
            emitter.writer.write("; } ");
            if !top_level {
                remember_receiver(emitter, place, temps)?;
            }
            Ok(())
        }
        HirExpressionKind::NonNull(object, HirNonNullKind::Member(field)) => {
            let Some(inner) = object.ty.and_then(|ty| emitter.types.nullable_inner(ty)) else {
                return Err(refusal());
            };
            match type_from_id(inner, emitter.types) {
                Type::Struct(owner) => {
                    if emitter.codegen.struct_field_info(owner, *field).is_none() {
                        return Err(refusal());
                    }
                }
                Type::Record(_) => {}
                _ => return Err(refusal()),
            }
            stabilize(emitter, object, temps, false)?;
            emitter.writer.write("{ let _ = &mut (");
            write_receiver(emitter, place, temps)?;
            emitter.writer.write("); } ");
            if !top_level {
                remember_receiver(emitter, place, temps)?;
            }
            Ok(())
        }
        HirExpressionKind::NonNull(object, HirNonNullKind::Index(index)) => {
            let Some(inner) = object.ty.and_then(|ty| emitter.types.nullable_inner(ty)) else {
                return Err(refusal());
            };
            let inner_ty = type_from_id(inner, emitter.types);
            if !matches!(
                inner_ty,
                Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::RangedArray { .. }
                    | Type::Map(..)
            ) {
                return Err(refusal());
            }
            stabilize(emitter, object, temps, false)?;
            emitter.writer.write("{ let _ = ");
            write_asserted_base(emitter, object, temps)?;
            emitter.writer.write("; } ");
            let name = emitter.codegen.temp_name('i', index.id.0);
            emitter.writer.write(&format!("let {name} = "));
            if matches!(inner_ty, Type::Map(..)) {
                let stored_key = matches!(
                    index.kind,
                    HirExpressionKind::Path(_)
                        | HirExpressionKind::Field(..)
                        | HirExpressionKind::Index(..)
                );
                if stored_key {
                    emitter.writer.write("(");
                }
                emitter.expr(index)?;
                if stored_key {
                    emitter.writer.write(").clone()");
                }
            } else {
                emitter.expr_unwrapped(index)?;
            }
            emitter.writer.write("; ");
            temps.push((index.id, name));
            emitter.writer.write("{ let _ = ");
            write_receiver(emitter, place, temps)?;
            emitter.writer.write("; } ");
            if !top_level {
                remember_receiver(emitter, place, temps)?;
            }
            Ok(())
        }
        HirExpressionKind::Field(base, _) => {
            stabilize(emitter, base, temps, false)?;
            Ok(())
        }
        HirExpressionKind::Index(base, index) => {
            let Some(base_ty) = base.ty else {
                return Err(refusal());
            };
            let base_ty = type_from_id(emitter.types.peel_access_marker(base_ty).1, emitter.types);
            if !matches!(
                base_ty,
                Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::RangedArray { .. }
                    | Type::Map(..)
            ) {
                return Err(refusal());
            }
            stabilize(emitter, base, temps, false)?;
            let name = emitter.codegen.temp_name('i', index.id.0);
            emitter.writer.write(&format!("let {name} = "));
            if matches!(base_ty, Type::Map(..)) {
                let stored_key = matches!(
                    index.kind,
                    HirExpressionKind::Path(_)
                        | HirExpressionKind::Field(..)
                        | HirExpressionKind::Index(..)
                );
                if stored_key {
                    emitter.writer.write("(");
                }
                emitter.expr(index)?;
                if stored_key {
                    emitter.writer.write(").clone()");
                }
            } else {
                emitter.expr_unwrapped(index)?;
            }
            emitter.writer.write("; ");
            temps.push((index.id, name));
            emitter.writer.write("{ let _ = &mut (");
            super::super::super::ops::write_assignment_place_object_with_temps(
                emitter, place, temps,
            )?;
            emitter.writer.write("); } ");
            Ok(())
        }
        _ => Err(refusal()),
    }
}

/// Record the stabilized projection as syntax, never as a live borrow. Outer
/// projections can reuse it after argument evaluation with the saved indices.
fn remember_receiver(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    temps: &mut Vec<(HirId, String)>,
) -> Result<(), CodegenError> {
    let mark = emitter.writer.mark();
    let start = emitter.writer.as_str().len();
    write_receiver(emitter, receiver, temps)?;
    let place = emitter.writer.as_str()[start..].to_owned();
    emitter.writer.rewind(mark);
    temps.push((receiver.id, place));
    Ok(())
}

fn write_asserted_base(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    temps: &[(HirId, String)],
) -> Result<(), CodegenError> {
    let is_option = super::super::super::option::expr_type_is_option(object, emitter.types);
    if matches!(object.kind, HirExpressionKind::Path(_)) {
        super::super::super::option::write_non_null_value(emitter, object, is_option, true)
    } else if is_option {
        emitter.writer.write(&super::super::trap_form::some_open());
        emitter.writer.write("(");
        super::super::super::ops::write_assignment_place_object_with_temps(emitter, object, temps)?;
        emitter.writer.write(").as_mut()");
        emitter.writer.write(&super::super::trap_form::some_close(
            super::super::TrapKind::Nonnull,
        ));
        Ok(())
    } else {
        Err(refusal())
    }
}

fn write_receiver(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    temps: &[(HirId, String)],
) -> Result<(), CodegenError> {
    match &receiver.kind {
        HirExpressionKind::NonNull(object, HirNonNullKind::Value) => {
            write_asserted_base(emitter, object, temps)
        }
        HirExpressionKind::NonNull(object, HirNonNullKind::Member(field)) => {
            let shared =
                super::super::super::option::non_null_member_is_shared(emitter, object, *field);
            let direct_box = matches!(
                super::super::super::access::boxed_field_of_object(emitter, object, *field),
                Some(crate::recursive_fields::BoxedField::Direct)
            );
            if direct_box {
                emitter.writer.write("(*");
            }
            if shared {
                emitter.writer.write("(*");
            }
            write_asserted_base(emitter, object, temps)?;
            emitter.writer.write(".");
            emitter
                .writer
                .write(&emitter.codegen.rust_field_ident(*field));
            if shared {
                emitter.writer.write(".borrow_mut())");
            }
            if direct_box {
                emitter.writer.write(")");
            }
            Ok(())
        }
        HirExpressionKind::NonNull(object, HirNonNullKind::Index(index)) => {
            let Some((_, name)) = temps.iter().find(|(id, _)| *id == index.id) else {
                return Err(refusal());
            };
            let inner = object
                .ty
                .and_then(|ty| emitter.types.nullable_inner(ty))
                .ok_or_else(refusal)?;
            let inner_ty = type_from_id(inner, emitter.types);
            emitter.writer.write(&super::super::trap_form::some_open());
            write_asserted_base(emitter, object, temps)?;
            if let Type::Map(key_ty, _) = inner_ty {
                if emitter.codegen.uses_shared_collection_handles() {
                    emitter.writer.write(".borrow_mut()");
                }
                let text_literal = matches!(
                    type_from_id(key_ty, emitter.types),
                    Type::Primitive(radix_types::Primitive::String)
                ) && matches!(
                    index.kind,
                    HirExpressionKind::Literal(HirLiteral::String(_))
                );
                emitter.writer.write(if text_literal {
                    ".get_mut("
                } else {
                    ".get_mut(&"
                });
                emitter.writer.write(name);
                emitter.writer.write(")");
                emitter.writer.write(&super::super::trap_form::some_close(
                    super::super::TrapKind::LedgerKey,
                ));
            } else {
                emitter
                    .writer
                    .write(&format!(".get_mut(({name}) as usize)"));
                emitter.writer.write(&super::super::trap_form::some_close(
                    super::super::TrapKind::ListIndex,
                ));
            }
            Ok(())
        }
        _ => super::super::super::ops::write_assignment_place_object_with_temps(
            emitter, receiver, temps,
        ),
    }
}

/// An indexed optional element is itself optional; its outer bounds check must
/// still trap rather than becoming a second `Option` around the stored value.
fn write_insert_operand(
    emitter: &mut ExprEmitter<'_, '_>,
    value: &HirExpression,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Index(object, index) = &value.kind
        && let Some(object_ty) = object.ty
        && let Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. } =
            type_from_id(emitter.types.peel_access_marker(object_ty).1, emitter.types)
        && emitter.types.nullable_inner(element).is_some()
    {
        return super::super::super::access::generate_index_expr_with_emitter(
            emitter, object, index, None,
        );
    }
    emitter.expr_unwrapped(value)
}

pub(super) fn generate(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    elem_ty: TypeId,
    args: &[HirCallArg],
) -> Result<bool, CodegenError> {
    let Some(ty) = receiver.ty else {
        return Err(refusal());
    };
    if !matches!(
        type_from_id(emitter.types.peel_access_marker(ty).1, emitter.types),
        Type::Array(_) | Type::RangedArray { max: None, .. }
    ) {
        return Err(refusal());
    }
    let insert = radix_intrinsics::IntrinsicId::from_canonical_key(entry.faber_name)
        == Some(radix_intrinsics::IntrinsicId::Insere);
    let error = if insert {
        "insert: index out of range"
    } else {
        "swap: index out of range"
    };
    let mark =
        super::super::super::conversion_outcome::begin_handled_conversion_match(emitter, None);
    let mut temps = Vec::new();
    let first = emitter.codegen.temp_name('a', args[0].expr.id.0);
    let second = emitter.codegen.temp_name('b', args[1].expr.id.0);
    let list = emitter.codegen.temp_name('t', receiver.id.0);
    emitter.writer.write("{ ");
    stabilize(emitter, receiver, &mut temps, true)?;
    emitter.writer.write(&format!("let {first} = "));
    emitter.expr_unwrapped(&args[0].expr)?;
    emitter.writer.write(&format!("; let {second} = "));
    if insert {
        let value = &args[1].expr;
        let source_ty = super::super::super::source_expr_ty(emitter, value);
        let target_payload = emitter.types.nullable_inner(elem_ty).unwrap_or(elem_ty);
        let source_payload = source_ty.and_then(|ty| emitter.types.nullable_inner(ty).or(Some(ty)));
        if matches!(
            type_from_id(target_payload, emitter.types),
            Type::Primitive(radix_types::Primitive::Value)
        ) && source_payload.is_some_and(|ty| decimal_into_value_source(ty, emitter.types))
        {
            return Err(element_conversion_refusal());
        }
        let wide_value = matches!(
            type_from_id(target_payload, emitter.types),
            Type::Primitive(radix_types::Primitive::Value)
        ) && source_payload.is_some_and(|ty| {
            matches!(
                type_from_id(ty, emitter.types),
                Type::SizedNumeric(
                    radix_types::Primitive::Int,
                    radix_types::NumericWidth::SignedBits(65..=128)
                        | radix_types::NumericWidth::UnsignedBits(65..=128)
                )
            )
        }) && !matches!(value.kind, HirExpressionKind::Unary(..));
        let target = emitter.types.nullable_inner(elem_ty);
        let source = super::super::super::source_expr_ty(emitter, value)
            .and_then(|ty| emitter.types.nullable_inner(ty));
        let optional_value_target = target.is_some_and(|ty| {
            matches!(
                type_from_id(ty, emitter.types),
                Type::Primitive(radix_types::Primitive::Value)
            )
        });
        let cast = source.and_then(|ty| match type_from_id(ty, emitter.types) {
            Type::SizedNumeric(radix_types::Primitive::Int, radix_types::NumericWidth::U64) => {
                Some("u64")
            }
            Type::Primitive(radix_types::Primitive::Float)
            | Type::SizedNumeric(
                radix_types::Primitive::Float,
                radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64,
            ) => Some("f64"),
            Type::Primitive(radix_types::Primitive::Int | radix_types::Primitive::Signed)
            | Type::SizedNumeric(
                radix_types::Primitive::Int,
                radix_types::NumericWidth::I8
                | radix_types::NumericWidth::I16
                | radix_types::NumericWidth::I32
                | radix_types::NumericWidth::I64
                | radix_types::NumericWidth::U8
                | radix_types::NumericWidth::U16
                | radix_types::NumericWidth::U32,
            ) => Some("i64"),
            _ => None,
        });
        let map_value = if matches!(
            type_from_id(target_payload, emitter.types),
            Type::Primitive(radix_types::Primitive::Value)
        ) {
            if let Some(Type::Map(key, element)) =
                source_payload.map(|ty| type_from_id(ty, emitter.types))
            {
                if !matches!(
                    type_from_id(key, emitter.types),
                    Type::Primitive(radix_types::Primitive::String)
                ) || !map_element_into_value(element, emitter.types)
                {
                    return Err(element_conversion_refusal());
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        let optional_list_value = source.is_some()
            && matches!(
                type_from_id(target_payload, emitter.types),
                Type::Primitive(radix_types::Primitive::Value)
            )
            && source_payload.is_some_and(|ty| {
                matches!(type_from_id(ty, emitter.types), Type::Array(_))
                    && list_element_into_value(ty, emitter.types)
            });
        let inf_value = matches!(
            type_from_id(target_payload, emitter.types),
            Type::Primitive(radix_types::Primitive::Value)
        ) && source_payload.is_some_and(|ty| {
            matches!(
                type_from_id(ty, emitter.types),
                Type::SizedNumeric(radix_types::Primitive::Int, radix_types::NumericWidth::Inf)
            )
        });
        let optional_direct_value = optional_value_target
            && source.is_some_and(|ty| {
                matches!(
                    type_from_id(ty, emitter.types),
                    Type::Primitive(
                        radix_types::Primitive::Bool
                            | radix_types::Primitive::String
                            | radix_types::Primitive::Ascii
                    )
                )
            });
        if (inf_value || map_value || optional_list_value || optional_direct_value)
            && source.is_some()
        {
            emitter.writer.write("(");
            write_insert_operand(emitter, value)?;
            emitter
                .writer
                .write(").as_ref().map(|value| value.clone().into())");
            if target.is_none() {
                emitter.writer.write(".unwrap_or_default()");
            }
        } else if inf_value || map_value {
            if target.is_some() {
                emitter.writer.write("Some(");
            }
            emitter.writer.write("(");
            write_insert_operand(emitter, value)?;
            emitter.writer.write(").clone().into()");
            if target.is_some() {
                emitter.writer.write(")");
            }
        } else if wide_value {
            if source.is_some() {
                emitter.writer.write("(");
                write_insert_operand(emitter, value)?;
                emitter
                    .writer
                    .write(").as_ref().map(|value| (*value).into())");
                if target.is_none() {
                    emitter.writer.write(".unwrap_or_default()");
                }
            } else {
                if target.is_some() {
                    emitter.writer.write("Some(");
                }
                emitter.writer.write("(");
                write_insert_operand(emitter, value)?;
                emitter.writer.write(").into()");
                if target.is_some() {
                    emitter.writer.write(")");
                }
            }
        } else if let (true, Some(cast)) = (optional_value_target, cast) {
            // Borrow the optional operand only for the conversion; preserve none and
            // evaluate its producer before checking the insertion index.
            emitter.writer.write("(");
            write_insert_operand(emitter, value)?;
            emitter.writer.write(&format!(
                ").as_ref().map(|value| (*value as {cast}).into())"
            ));
        } else {
            super::write_list_append_element(emitter, value, elem_ty)?;
        }
    } else {
        emitter.expr_unwrapped(&args[1].expr)?;
    }
    emitter.writer.write("; match &mut (");
    write_receiver(emitter, receiver, &temps)?;
    emitter.writer.write(&format!(") {{ {list} => "));
    if insert {
        emitter.writer.write(&format!("if {first} >= 0 && ({first} as u64) <= {list}.len() as u64 {{ {list}.insert({first} as usize, {second}); Ok(()) }} else {{ Err({error:?}) }} }} }}"));
    } else {
        emitter.writer.write(&format!("if {first} >= 0 && {second} >= 0 && ({first} as u64) < {list}.len() as u64 && ({second} as u64) < {list}.len() as u64 {{ {list}.swap({first} as usize, {second} as usize); Ok(()) }} else {{ Err({error:?}) }} }} }}"));
    }
    super::write_tensor_result_outcome(emitter, mark, error)?;
    Ok(true)
}
