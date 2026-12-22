//! Per-member dispatch through a genus `∪` receiver on the Go target (D9.2).
//!
//! Go carries a union value as `any`, so an overlap method call, field read,
//! or field write type-switches on the dynamic member and acts on that
//! member's own method or field. Semantic admits these accesses only in the
//! overlap (every member declares the name with exactly the same signature /
//! type), so the `default` arm is unreachable and panics.
//!
//! Writes switch into a member copy, store the field, and assign the copy
//! back into the union slot: the `any` holds struct values, not pointers.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_types::TypeId;

const MEMBER_BINDING: &str = "__unionMember";
const VALUE_BINDING: &str = "__unionValue";

/// The default arm that closes all three dispatches byte-identically: the
/// trap call, then `}` closes the switch, `}` the wrapping `func() { ... }`,
/// `()` runs it.
fn default_arm(codegen: &GoCodegen<'_>) -> String {
    format!(
        " default: {} }} }}()",
        crate::trap_form::fail(codegen, "faber: union member outside the overlap")
    )
}

/// Every member of a union-typed expression when all of them are genus types.
fn genus_union_members(codegen: &GoCodegen<'_>, object: &HirExpression) -> Option<Vec<TypeId>> {
    let ty = object.ty?;
    let Type::Union(members) = normalize_receiver_type(codegen.types.get(ty), codegen.types) else {
        return None;
    };
    members
        .iter()
        .all(|member| {
            matches!(
                normalize_receiver_type(codegen.types.get(*member), codegen.types),
                Type::Struct(_)
            )
        })
        .then(|| members.clone())
}

/// `switch __unionMember := (object).(type) {`
fn write_switch_head(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("switch ");
    writer.write(MEMBER_BINDING);
    writer.write(" := (");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write(").(type) {");
    Ok(())
}

/// ` case Member: ` for one arm.
fn write_case(
    codegen: &GoCodegen<'_>,
    member: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(" case ");
    writer.write(&types::type_to_go(codegen, member)?);
    writer.write(": ");
    Ok(())
}

/// Open `func() T {` (or `func() {` for a vacuum result).
fn write_closure_head(
    codegen: &GoCodegen<'_>,
    result_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let returns = result_ty
        .is_some_and(|ty| !matches!(codegen.types.get(ty), Type::Primitive(Primitive::Void)));
    writer.write("func() ");
    if returns && let Some(ty) = result_ty {
        writer.write(&types::type_to_go(codegen, ty)?);
        writer.write(" ");
    }
    writer.write("{ ");
    Ok(returns)
}

/// `receiver.method(args)` on a genus union: one `case` per member calling
/// that member's own method. Returns `false` when the receiver is not a
/// genus union.
pub(super) fn try_generate_union_method_call(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    call: &super::call::MethodCall<'_>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(members) = genus_union_members(codegen, receiver) else {
        return Ok(false);
    };
    let returns = write_closure_head(codegen, call.result_ty, writer)?;
    write_switch_head(codegen, receiver, writer)?;
    let go_method = capitalize(codegen.resolve_symbol(call.method));
    for member in &members {
        write_case(codegen, *member, writer)?;
        if returns {
            writer.write("return ");
        }
        writer.write(MEMBER_BINDING);
        writer.write(".");
        writer.write(&go_method);
        writer.write("(");
        for (idx, arg) in call.args.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            generate_expr(codegen, &arg.expr, writer)?;
        }
        writer.write(");");
    }
    writer.write(&default_arm(codegen));
    Ok(true)
}

/// `object.field` read on a genus union. Returns `false` when the object is
/// not a genus union.
pub(super) fn try_generate_union_field_read(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    object: &HirExpression,
    field: radix_lexer::Symbol,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(members) = genus_union_members(codegen, object) else {
        return Ok(false);
    };
    write_closure_head(codegen, expr.ty, writer)?;
    write_switch_head(codegen, object, writer)?;
    let go_field = capitalize(codegen.resolve_symbol(field));
    for member in &members {
        write_case(codegen, *member, writer)?;
        writer.write("return ");
        writer.write(MEMBER_BINDING);
        writer.write(".");
        writer.write(&go_field);
        writer.write(";");
    }
    writer.write(&default_arm(codegen));
    Ok(true)
}

/// `object.field ← value` on a genus union: evaluate the value once, store it
/// on the live member copy, and write the copy back. Returns `false` when the
/// object is not a genus union.
pub(super) fn try_generate_union_field_assign(
    codegen: &GoCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Field(object, field) = &lhs.kind else {
        return Ok(false);
    };
    let Some(members) = genus_union_members(codegen, object) else {
        return Ok(false);
    };
    writer.write("func() { ");
    writer.write(VALUE_BINDING);
    writer.write(" := ");
    match lhs.ty {
        Some(field_ty) => generate_expr_for_go_type(codegen, rhs, field_ty, writer)?,
        None => generate_expr(codegen, rhs, writer)?,
    }
    writer.write("; ");
    write_switch_head(codegen, object, writer)?;
    let go_field = capitalize(codegen.resolve_symbol(*field));
    for member in &members {
        write_case(codegen, *member, writer)?;
        writer.write(MEMBER_BINDING);
        writer.write(".");
        writer.write(&go_field);
        writer.write(" = ");
        writer.write(VALUE_BINDING);
        writer.write("; ");
        generate_expr(codegen, object, writer)?;
        writer.write(" = ");
        writer.write(MEMBER_BINDING);
        writer.write(";");
    }
    writer.write(&default_arm(codegen));
    Ok(true)
}
