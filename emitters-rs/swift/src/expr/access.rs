//! Field and method access expression lowering for the Swift backend.
//!
//! Maps field access (`.property`) and method calls (`.method(args)`)
//! on struct/class instances to Swift dot-notation with `self` resolution
//! inside method bodies.
//!
//! INVARIANTS
//! ==========
//! - Inside a class method body, `Path(struct_def_id)` resolves to `self`.
//! - Field access on `self` → `self.field`.
//! - Field access on an instance → `instance.field`.
//! - Method call on `self` → `self.method(args)`.
//! - Method call on an instance → `instance.method(args)`.

use crate::SwiftCodegen;
use crate::types::type_to_swift;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirExpression, HirExpressionKind};
use radix_intrinsics::IntrinsicId;
use radix_types::{DefId, Primitive, Type, TypeId};

use super::call_args::{
    collect_unboxed_inout_rebind_args, write_typed_call_arguments, write_with_boxed_inout_temps,
};
use super::generate_expr;
use super::generate_narrowed_use_expr;

fn union_member_access_unsupported() -> CodegenError {
    CodegenError::not_yet(
        "Swift does not yet lower member access through a value-union carrier".to_owned(),
        vec![DiagnosticArg::new("issue", "swift_expr_not_implemented")],
    )
}

fn is_value_union(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    codegen
        .union_members_for_type(ty)
        .is_some_and(|members| codegen.union_carrier_name_for(&members).is_some())
}

/// Whether `receiver.method(args)` is a float `power`.
pub(crate) fn is_float_potentia(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[radix_hir::HirCallArg],
) -> bool {
    let canonical = if method_name == "__faber_glyph_power:direct" {
        "power"
    } else {
        method_name
    };
    IntrinsicId::from_canonical_key(canonical) == Some(IntrinsicId::Power)
        && args.len() == 1
        && is_float_receiver(codegen, receiver)
}

/// Whether the receiver's type is a float carrier (bare or sized).
fn is_float_receiver(codegen: &SwiftCodegen<'_>, receiver: &HirExpression) -> bool {
    receiver.ty.is_some_and(|ty| {
        matches!(
            codegen.ty(ty),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
        )
    })
}

/// Emit a field access on any non-collection expression.
///
/// Maps `object.field` to Swift `object.field`, with `self` resolution
/// when the receiver is the enclosing class's own definition.
pub(super) fn generate_field_expr(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    field: radix_lexer::Symbol,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let field_name = codegen.resolve_ident(field);

    if codegen.resolve_symbol(field) == "nuntius"
        && object.ty.is_some_and(|mut ty| {
            loop {
                match codegen.types.get(codegen.types.peel_access_marker(ty).1) {
                    Type::Alias(_, inner) => ty = *inner,
                    Type::Primitive(Primitive::String | Primitive::Unknown) => break true,
                    _ => break false,
                }
            }
        })
    {
        return generate_narrowed_use_expr(codegen, object, writer);
    }

    if let HirExpressionKind::Path(def_id) = &object.kind
        && let Some(namespace) = codegen.alias_namespace(*def_id)
    {
        writer.write(namespace);
        writer.write(".");
        writer.write(&field_name);
        return Ok(());
    }

    if let HirExpressionKind::Path(def_id) = &object.kind
        && codegen.is_static_field(*def_id, field)
    {
        // A static field is declared once per class as `static let`; the
        // type-qualified read names the class, never `self`.
        writer.write(&codegen.resolve_def(*def_id));
        writer.write(".");
        writer.write(&field_name);
        return Ok(());
    }

    if let HirExpressionKind::Path(def_id) = &object.kind
        && codegen.is_struct_def(*def_id)
    {
        writer.write("self.");
        writer.write(&field_name);
        return Ok(());
    }

    if object.ty.is_some_and(|ty| is_value_union(codegen, ty)) {
        return Err(union_member_access_unsupported());
    }

    if let Some(enum_def) = object
        .ty
        .and_then(|ty| crate::types::enum_def_of_type(codegen, ty))
        && let Some(field_ty) = codegen.commune_field(enum_def, field)
    {
        return generate_commune_field_expr(codegen, object, enum_def, field, field_ty, writer);
    }

    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write(".");
    writer.write(&field_name);
    Ok(())
}

/// Shared union fields are not a single Swift place. Switch every case so
/// `e.message` reads the commune associated value without a mirror property.
fn generate_commune_field_expr(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    enum_def: DefId,
    field: radix_lexer::Symbol,
    field_ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let variants = codegen.enum_variants(enum_def);
    if variants.is_empty() {
        return Err(CodegenError {
            message: "Swift commune field emission is missing enum variant metadata".to_owned(),
            args: Vec::new(),
        });
    }
    writer.write("({ () -> ");
    writer.write(&type_to_swift(codegen, field_ty)?);
    writer.write(" in switch ");
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write(" {");
    for variant in variants {
        writer.write(" case .");
        writer.write(&codegen.resolve_def(*variant));
        let fields = codegen.variant_fields(*variant).unwrap_or(&[]);
        if !fields.is_empty() {
            writer.write("(");
            for (idx, name) in fields.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                if *name == field {
                    writer.write("let __faberCommune");
                } else {
                    writer.write("_");
                }
            }
            writer.write(")");
        }
        writer.write(": return __faberCommune");
    }
    writer.write(" } }())");
    Ok(())
}

/// `⊔` / `⊓` on a number (`x ⊔ lo` is `x.maximus(lo)`): Swift numbers have no
/// such member. An integer is the free `Swift.max` / `Swift.min`. A float is an
/// immediately applied typed closure with the runner's definition — IEEE
/// 754-2019 `maximum` / `minimum`: a NaN operand propagates and `-0` orders
/// below `+0` — because neither `Swift.max` (a NaN second operand is dropped,
/// `+0`/`-0` unordered) nor `Double.maximum` (IEEE `maxNum`, which drops a NaN)
/// matches it.
fn write_number_extremum(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[radix_hir::HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let is_max = match (IntrinsicId::from_canonical_key(method_name), method_name) {
        (Some(IntrinsicId::Maximum), _) => true,
        (Some(IntrinsicId::Minimum), _) => false,
        _ => return Ok(false),
    };
    let (Some(recv_ty), [arg]) = (receiver.ty, args) else {
        return Ok(false);
    };
    let is_float = match codegen.ty(recv_ty) {
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => true,
        Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _) => false,
        _ => return Ok(false),
    };
    if is_float {
        let ty = type_to_swift(codegen, recv_ty)?;
        let body = super::tensor_lift::float_extremum_body(is_max, "a", "b");
        writer.write(&format!("{{ (a: {ty}, b: {ty}) -> {ty} in {body} }}("));
    } else {
        writer.write(if is_max { "Swift.max(" } else { "Swift.min(" });
    }
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write(", ");
    generate_expr(codegen, &arg.expr, writer)?;
    writer.write(")");
    Ok(true)
}

/// Intercept supported tensor `maximus`/`minimus` calls before scalar dispatch.
pub(super) fn try_generate_tensor_extremum(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    receiver: &HirExpression,
    method: radix_lexer::Symbol,
    args: &[radix_hir::HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let method_name = codegen.resolve_symbol(method);
    if !matches!(
        IntrinsicId::from_canonical_key(method_name),
        Some(IntrinsicId::Maximum | IntrinsicId::Minimum)
    ) || !super::tensor_lift::is_tensor(codegen, receiver)
    {
        return Ok(false);
    }
    let plan = super::tensor_lift::classify_lift(codegen, expr)
        .ok_or_else(|| super::tensor_lift::refuse(method_name))?;
    let [arg] = args else {
        return Err(super::tensor_lift::refuse(method_name));
    };
    super::tensor_lift::generate_lift(codegen, expr, plan, receiver, Some(&arg.expr), writer)?;
    Ok(true)
}

/// Emit a method call on any non-collection receiver.
///
/// Maps `receiver.method(args)` to Swift `receiver.method(args)`,
/// resolving `self` for method calls inside class bodies. Argument labels
/// resolve through the shared call-arguments helper: the callee's
/// parameter labels come from the receiver's struct method list.
pub(super) fn generate_method_call_expr(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    method: radix_lexer::Symbol,
    args: &[radix_hir::HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let method_name = codegen.resolve_symbol(method);
    if let HirExpressionKind::Path(def_id) = &receiver.kind
        && let Some(namespace) = codegen.alias_namespace(*def_id)
    {
        let needs_try = codegen.is_failable_namespace_method(namespace, method_name);
        let unhandled =
            needs_try && !codegen.in_call_default.get() && codegen.unhandled_call_aborts();
        if unhandled {
            codegen.uses_try_bang.set(true);
            codegen.uses_trap_helpers.set(true);
            writer.write("faberTryBang { try ");
        } else if needs_try && !codegen.in_call_default.get() {
            writer.write("try ");
        }
        writer.write(namespace);
        writer.write(".");
        writer.write(&crate::ident::swift_ident(method_name));
        super::call_args::write_positional_call_arguments_with_modes(
            codegen, None, args, None, None, writer,
        )?;
        if unhandled {
            writer.write(" }");
        }
        return Ok(());
    }
    if receiver.ty.is_some_and(|ty| is_value_union(codegen, ty)) {
        return Err(union_member_access_unsupported());
    }
    let receiver_def = codegen
        .receiver_struct_def(receiver)
        .or_else(|| codegen.receiver_interface_def(receiver));
    let method_def = receiver_def.and_then(|struct_def| codegen.method_def_id(struct_def, method));
    let labels = receiver_def
        .and_then(|struct_def| codegen.method_labels(struct_def, method))
        .or_else(|| codegen.bound_method_labels(receiver, method));
    let param_tys = receiver_def
        .and_then(|struct_def| codegen.method_param_tys(struct_def, method))
        .or_else(|| codegen.bound_method_param_tys(receiver, method));

    let scalar_arith_name = if method_name == "__faber_glyph_power:direct" {
        "power"
    } else {
        method_name
    };
    if matches!(
        IntrinsicId::from_canonical_key(scalar_arith_name),
        Some(IntrinsicId::Divided | IntrinsicId::Divide | IntrinsicId::Modulo
            | IntrinsicId::ModuloAssign | IntrinsicId::Power | IntrinsicId::ShiftedLeft
            | IntrinsicId::ShiftLeft | IntrinsicId::ShiftedRight | IntrinsicId::ShiftRight)
    ) && receiver.ty.is_some_and(|ty| {
        matches!(
            codegen.ty(ty),
            Type::Primitive(Primitive::Int | Primitive::Float)
                | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
                | Type::RangedInt { .. }
                | Type::WitnessRangedInt { .. }
                | Type::SaturatingWord(_)
                | Type::ModularWord(_)
        )
    })
        // Ruling 28: a float `potentia` is IEEE `pow`, infallible arithmetic
        // with no error channel, so the refusal does not apply to it. An `inf`
        // `potentia` lowers onto the Magnus power helper below, whose error
        // channel is the runner's own trap text.
        && !(matches!(radix_intrinsics::IntrinsicId::from_canonical_key(scalar_arith_name), Some(radix_intrinsics::IntrinsicId::Power | radix_intrinsics::IntrinsicId::Divided | radix_intrinsics::IntrinsicId::Modulo | radix_intrinsics::IntrinsicId::ShiftedLeft | radix_intrinsics::IntrinsicId::ShiftedRight))
            && super::decimal::is_decimal(codegen, receiver))
        && !(matches!(radix_intrinsics::IntrinsicId::from_canonical_key(scalar_arith_name), Some(radix_intrinsics::IntrinsicId::Divide | radix_intrinsics::IntrinsicId::ModuloAssign | radix_intrinsics::IntrinsicId::ShiftLeft | radix_intrinsics::IntrinsicId::ShiftRight))
            && super::decimal::is_decimal(codegen, receiver)
            && super::decimal::is_stable_place(codegen, receiver))
        && !(IntrinsicId::from_canonical_key(scalar_arith_name) == Some(IntrinsicId::Power) && is_float_receiver(codegen, receiver))
        && !super::inf::is_inf_potentia(codegen, receiver, method, args)
    {
        return Err(CodegenError::not_yet(
            format!(
                "Swift failable scalar arithmetic method `{method_name}` has no error-channel lowering"
            ),
            vec![DiagnosticArg::new(
                "issue",
                "swift_failable_scalar_arith_unsupported",
            )],
        ));
    }

    // Modular-word receiver (`modulus<W>`): the arithmetic methods wrap mod
    // `2^W` via Swift's `&`-prefixed operators — `addita` → `&+`,
    // `sinistrata` → `<<`, `adde` → `&+=`, `sinistra` → `<<=` (shift counts are never masked, ruling 10).
    let is_modular = receiver
        .ty
        .is_some_and(|ty| matches!(codegen.ty(ty), Type::ModularWord(_)));
    if is_modular {
        let wrapping_op = match (IntrinsicId::from_canonical_key(method_name), method_name) {
            (Some(IntrinsicId::Added), _) => Some(" &+ "),
            (Some(IntrinsicId::ShiftedLeft), _) => Some(" << "),
            (Some(IntrinsicId::Add), _) => Some(" &+= "),
            (Some(IntrinsicId::ShiftLeft), _) => Some(" <<= "),
            _ => None,
        };
        if let Some(op) = wrapping_op {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(op);
            if let Some(arg) = args.first() {
                generate_expr(codegen, &arg.expr, writer)?;
            }
            return Ok(());
        }
    }

    // DEFER-036 — `x.approximata(aliud, toleratio)` on a fractus receiver:
    // absolute tolerance compare `(ego - aliud).abs ≼ toleratio`, the same
    // carrier the rust/go/ts lanes emit. Swift's `abs` is a free function
    // (no `.abs` member), and both operands ride the receiver's float
    // family so literal inference keeps the subtraction typed.
    if IntrinsicId::from_canonical_key(method_name) == Some(IntrinsicId::Approx)
        && args.len() == 2
        && is_float_receiver(codegen, receiver)
    {
        writer.write("(abs(");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(" - ");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write(") <= ");
        generate_expr(codegen, &args[1].expr, writer)?;
        writer.write(")");
        return Ok(());
    }

    // The bounded ASCII cell is carried as bytes. Its two direct queries can
    // use the initialized byte count and emptiness; text methods are widened
    // by the receiver-intrinsic path below.
    let is_bounded_ascii = receiver.ty.is_some_and(|ty| {
        matches!(
            super::intrinsic::family(codegen, ty),
            Some(super::intrinsic::Family::BoundedAsciiText)
        )
    });
    if is_bounded_ascii {
        let member = match (
            (IntrinsicId::from_canonical_key(method_name), method_name),
            args.len(),
        ) {
            ((Some(IntrinsicId::Length), _), 0) => Some(".count"),
            ((Some(IntrinsicId::IsEmpty), _), 0) => Some(".isEmpty"),
            _ => None,
        };
        if let Some(member) = member {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(member);
            return Ok(());
        }
    }

    if super::inf::is_inf_expr(codegen, receiver)
        && super::inf::inf_method_allowed(codegen, receiver, method, args)
    {
        match (IntrinsicId::from_canonical_key(method_name), method_name) {
            (Some(IntrinsicId::Maximum), _) | (Some(IntrinsicId::Minimum), _) => {
                writer.write(
                    if IntrinsicId::from_canonical_key(method_name) == Some(IntrinsicId::Maximum) {
                        "Swift.max("
                    } else {
                        "Swift.min("
                    },
                );
                super::inf::write_inf_operand(codegen, receiver, writer)?;
                writer.write(", ");
                super::inf::write_inf_operand(codegen, &args[0].expr, writer)?;
                writer.write(")");
            }
            (Some(IntrinsicId::Abs), _) => {
                writer.write("(");
                generate_expr(codegen, receiver, writer)?;
                writer.write(").absoluteValue()");
            }
            (Some(IntrinsicId::Sign), _) => {
                writer.write("Magnus(Int64((");
                generate_expr(codegen, receiver, writer)?;
                writer.write(").signum))");
            }
            _ => return Err(super::inf::unsupported("method call")),
        }
        return Ok(());
    }

    if super::intrinsic::try_generate_receiver_intrinsic(codegen, receiver, method, args, writer)? {
        return Ok(());
    }

    if is_bounded_ascii {
        return Err(CodegenError::not_yet(
            format!(
                "method `{method_name}` on a bounded ascii cell is not supported in the Swift backend"
            ),
            vec![
                DiagnosticArg::new("issue", "swift_bounded_ascii_method_unsupported"),
                DiagnosticArg::new("method", method_name.to_owned()),
            ],
        ));
    }

    if write_number_extremum(codegen, receiver, method_name, args, writer)? {
        return Ok(());
    }

    if super::decimal::try_generate_decimal_method(codegen, receiver, method_name, args, writer)? {
        return Ok(());
    }

    // An `inf` receiver's `potentia` is the exact power, with the runner's
    // negative-exponent fault and size ceiling.
    if super::inf::is_inf_potentia(codegen, receiver, method, args) {
        writer.write("faberMPow(");
        super::inf::write_inf_operand(codegen, receiver, writer)?;
        writer.write(", ");
        super::inf::write_inf_operand(codegen, &args[0].expr, writer)?;
        writer.write(")");
        return Ok(());
    }

    // A float `potentia` is IEEE `pow` (ruling 28). Swift floats have no
    // `potentia` member; Foundation's `pow` covers `Double` and `Float`.
    if is_float_potentia(codegen, receiver, method_name, args) {
        writer.write("pow(");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(", ");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write(")");
        return Ok(());
    }

    let temp_args = collect_unboxed_inout_rebind_args(codegen, method_def, args, labels, false);
    let method_needs_try = method_def.is_some_and(|def| codegen.is_failable_def(def));
    let caller_owns_try = codegen.failable_method_def(receiver, method).is_some();
    let method_is_async = method_def.is_some_and(|def| codegen.async_functions.contains(&def));
    let method_unhandled = method_needs_try
        && !caller_owns_try
        && !codegen.in_call_default.get()
        && codegen.unhandled_call_aborts();
    let method_try_prefix = if !method_needs_try || caller_owns_try || codegen.in_call_default.get()
    {
        ""
    } else {
        "try "
    };
    if let HirExpressionKind::Path(def_id) = &receiver.kind
        && codegen.is_struct_def(*def_id)
    {
        if method_unhandled && !temp_args.is_empty() {
            codegen.uses_try_bang.set(true);
            codegen.uses_trap_helpers.set(true);
            writer.write("faberTryBang { ");
        }
        let res = write_with_boxed_inout_temps(
            codegen,
            &temp_args,
            method_needs_try,
            method_is_async,
            method_try_prefix,
            |writer| {
                writer.write("self.");
                writer.write(&crate::ident::swift_ident(method_name));
                Ok(())
            },
            |writer| {
                write_typed_call_arguments(codegen, method_def, args, labels, param_tys, writer)
            },
            writer,
        );
        if method_unhandled && !temp_args.is_empty() {
            writer.write(" }");
        }
        return res;
    }

    // A catalog intrinsic on a builtin receiver is not a Swift member. User
    // genera keep their own method names, including ones that spell a catalog key.
    if method_def.is_none()
        && receiver_def.is_none()
        && IntrinsicId::from_canonical_key(method_name).is_some()
    {
        return Err(CodegenError::not_yet(
            format!("Swift has no lowering for intrinsic `{method_name}`"),
            vec![DiagnosticArg::new("issue", "swift_intrinsic_unlowered")],
        ));
    }

    if method_unhandled && !temp_args.is_empty() {
        codegen.uses_try_bang.set(true);
        codegen.uses_trap_helpers.set(true);
        writer.write("faberTryBang { ");
    }
    let res = write_with_boxed_inout_temps(
        codegen,
        &temp_args,
        method_needs_try,
        method_is_async,
        method_try_prefix,
        |writer| {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".");
            writer.write(&crate::ident::swift_ident(method_name));
            Ok(())
        },
        |writer| write_typed_call_arguments(codegen, method_def, args, labels, param_tys, writer),
        writer,
    );
    if method_unhandled && !temp_args.is_empty() {
        writer.write(" }");
    }
    res
}

#[cfg(test)]
#[path = "access_test.rs"]
mod tests;
