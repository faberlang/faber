//! Per-member dispatch through a genus `∪` receiver on the Rust target (D9.2).
//!
//! A union of genus members is the sealed `__U_…` wrapper enum, so an overlap
//! method call or field write `match`es over the wrapper and acts on each
//! member's own value. Semantic admits these accesses only in the overlap
//! (every member declares the name with exactly the same signature / type);
//! a member that cannot be resolved here fails emission closed.
//!
//! Field reads live beside the other projections in `access.rs`.

use super::call::{
    generate_direct_call_args_with_optional_params, generic_receiver_method_mutates,
};
use super::{CodegenError, ExprEmitter, HirExpression, Symbol, TypeId};
use crate::scratch::Scratch;
use radix_hir::HirCallArg;

fn dispatch_error(message: &str) -> CodegenError {
    CodegenError::not_yet(
        message.to_owned(),
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "rust_union_dispatch_unsupported",
        )],
    )
}

/// A valid feature this crate has not implemented yet.
fn not_yet(message: &str) -> CodegenError {
    CodegenError::not_yet(
        message.to_owned(),
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "rust_union_dispatch_unsupported",
        )],
    )
}

/// Every member of a union receiver when all of them are genus types.
fn genus_union_members(
    emitter: &ExprEmitter<'_, '_>,
    receiver: &HirExpression,
) -> Option<Vec<TypeId>> {
    let members = super::access::field_access_union_members(emitter, receiver)?;
    members
        .iter()
        .all(|member| {
            matches!(
                super::type_from_id(*member, emitter.types),
                radix_types::Type::Struct(_) | radix_types::Type::Applied(..)
            )
        })
        .then_some(members)
}

/// Write `Wrapper::Member(<member binding>) => ` for one arm.
fn write_arm_head(
    emitter: &mut ExprEmitter<'_, '_>,
    wrapper: &str,
    members: &[TypeId],
    member: TypeId,
    member_binding: &str,
) {
    let variant =
        crate::heritage::union_member_variant_name(emitter.codegen, members, member, emitter.types);
    emitter.writer.write(" ");
    emitter.writer.write(wrapper);
    emitter.writer.write("::");
    emitter.writer.write(&variant);
    emitter.writer.write("(");
    emitter.writer.write(member_binding);
    emitter.writer.write(") => ");
}

/// `receiver.method(args)` on a genus union: one arm per member calling that
/// member's own method. Returns `false` when the receiver is not a genus union.
pub(super) fn try_generate_union_method_call(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    method: Symbol,
    type_args: &[TypeId],
    args: &[HirCallArg],
) -> Result<bool, CodegenError> {
    let Some(members) = genus_union_members(emitter, receiver) else {
        return Ok(false);
    };
    let mut targets = Vec::with_capacity(members.len());
    for member in &members {
        let Some(def_id) = emitter.codegen.member_method_def(*member, method) else {
            return Err(dispatch_error(
                "union member method has no local definition",
            ));
        };
        if emitter.codegen.is_failable_def(def_id) || emitter.codegen.is_async_def(def_id) {
            return Err(not_yet(
                "failable or async method dispatch through a union is not emitted on Rust yet",
            ));
        }
        targets.push(def_id);
    }
    let wrapper = emitter
        .codegen
        .union_wrapper_name_for(&members, emitter.types);
    let method_name = emitter.codegen.resolve_symbol(method).to_owned();
    // The wrapper is borrowed mutably when the method is a collection verb or
    // any member's own method takes `&mut self`: a shared borrow would make the
    // member binding `&` and the member's mutation an E0596.
    let member_mutates = members.iter().any(|member| {
        matches!(
            super::type_from_id(*member, emitter.types),
            radix_types::Type::Struct(def)
                if crate::decl::struct_method_takes_mut_self(emitter.codegen, def, method)
        )
    });
    if generic_receiver_method_mutates(&method_name) || member_mutates {
        emitter.writer.write("match &mut ");
        emitter.generate_narrowed_use_mut(receiver)?;
        emitter.writer.write(" {");
    } else {
        emitter.writer.write("match &(");
        emitter.generate_narrowed_use(receiver)?;
        emitter.writer.write(") {");
    }
    let member_binding = emitter.codegen.scratch(Scratch::UnionMember);
    for (member, def_id) in members.iter().zip(targets) {
        write_arm_head(emitter, &wrapper, &members, *member, &member_binding);
        emitter.writer.write(&member_binding);
        emitter.writer.write(".");
        emitter.writer.write(&method_name);
        emitter.writer.write("(");
        if let Some(params) = emitter.codegen.function_params(def_id) {
            generate_direct_call_args_with_optional_params(
                emitter, type_args, None, params, args, None,
            )?;
        } else {
            return Err(dispatch_error("union member method has no parameter facts"));
        }
        emitter.writer.write("),");
    }
    emitter.writer.write(" }");
    Ok(true)
}

/// `object.field ← value` on a genus union: evaluate the value once, then
/// store it into the live member through a mutable match. Returns `false`
/// when the object is not a genus union.
pub(super) fn try_generate_union_field_assign(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    field: Symbol,
    target_ty: Option<TypeId>,
    value: &HirExpression,
) -> Result<bool, CodegenError> {
    let Some(members) = genus_union_members(emitter, object) else {
        return Ok(false);
    };
    let wrapper = emitter
        .codegen
        .union_wrapper_name_for(&members, emitter.types);
    let field_ident = emitter.codegen.rust_field_ident(field);
    let member_binding = emitter.codegen.scratch(Scratch::UnionMember);
    let value_binding = emitter.codegen.scratch(Scratch::UnionValue);
    emitter.writer.write("{ let ");
    emitter.writer.write(&value_binding);
    emitter.writer.write(" = ");
    super::ops::write_assignment_value(emitter, target_ty, value)?;
    emitter.writer.write("; match &mut ");
    super::ops::write_assignment_place(emitter, object)?;
    emitter.writer.write(" {");
    for member in &members {
        write_arm_head(emitter, &wrapper, &members, *member, &member_binding);
        emitter.writer.write(&member_binding);
        emitter.writer.write(".");
        emitter.writer.write(&field_ident);
        emitter.writer.write(" = ");
        emitter.writer.write(&value_binding);
        emitter.writer.write(",");
    }
    emitter.writer.write(" } }");
    Ok(true)
}
