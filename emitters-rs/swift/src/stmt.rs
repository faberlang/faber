//! Swift statement and block entry-point emission.
//!
//! Owns HIR statement lowering to Swift: block bodies, control-flow
//! statements, and the application incipit. Surrounding brace emission
//! and declaration-level dispatch belong to the caller (module entry or decl).

use crate::SwiftCodegen;
use crate::expr::{generate_expr, generate_slot_expr};
use crate::types::{not_yet, type_to_swift};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{
    HirArgMarker, HirBlock, HirConversionTarget, HirExpression, HirExpressionKind, HirIncDecOp,
    HirLocal, HirLocalSize, HirStatement, HirStatementKind,
};
use radix_types::{NumericWidth, Primitive, SemanticMutability, Type, TypeId};

/// Emit statements from a Faber block body as Swift code (no surrounding braces).
///
/// # Errors
///
/// Returns `CodegenError` when a statement shape is not yet supported.
pub fn generate_block_stmts(
    codegen: &SwiftCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let lane_label = codegen
        .lane_body
        .borrow()
        .as_ref()
        .and_then(|(body, label)| std::ptr::eq(*body, block).then(|| label.clone()));
    if let Some(label) = &lane_label {
        writer.writeln(&format!("{label}: do {{"));
        writer.indent();
    }
    let carried = codegen.enter_carried_body(block.span);
    if let Some(next_label) = &carried.next_label {
        writer.writeln(&format!("{next_label}: do {{"));
        writer.indent();
    }
    let mut result = Ok(());
    for stmt in &block.statements {
        if let Err(err) = generate_stmt(codegen, stmt, writer) {
            result = Err(err);
            break;
        }
    }
    if result.is_ok()
        && let Some(expr) = &block.expr
    {
        result = generate_slot_expr(codegen, expr, writer);
        if result.is_ok() {
            writer.newline();
        }
    }
    if carried.next_label.is_some() {
        writer.ensure_line_start();
        writer.dedent();
        writer.writeln("}");
    }
    codegen.leave_carried_body(carried);
    if lane_label.is_some() {
        writer.ensure_line_start();
        writer.dedent();
        writer.writeln("}");
    }
    result
}

/// Emit a `fac` statement whose body a `perge` passes through (ruling R3):
/// a flag, the statement with its wrapper loop labeled, then the re-issued
/// `perge` in the enclosing context.
fn generate_perge_routed_fac(
    codegen: &SwiftCodegen<'_>,
    stmt: &HirStatement,
    writer: &mut CodeWriter,
    route: u32,
) -> Result<(), CodegenError> {
    let flag = radix_codegen_shared::hygiene::perge_route(route);
    writer.writeln(&format!("var {flag} = false"));
    let result = generate_stmt(codegen, stmt, writer);
    codegen.perge_routes().close(route);
    result?;
    writer.ensure_line_start();
    writer.writeln(&format!("if {flag} {{"));
    writer.indented(|writer| write_perge(writer, codegen.perge_routes().route(stmt.id)));
    writer.writeln("}");
    Ok(())
}

/// Emit the dropped-result tensor fill as an in-place mutation, matching the
/// runtime's in-place fill operation rather than its fresh-copy value form.
fn write_tensor_fill_stmt(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind else {
        return Ok(false);
    };
    if radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method))
        != Some(radix_intrinsics::IntrinsicId::Fill)
        || args.len() != 1
    {
        return Ok(false);
    }
    let Some(element) = crate::expr::collection::tensor_element_type(codegen, receiver.ty) else {
        return Ok(false);
    };
    generate_expr(codegen, receiver, writer)?;
    writer.write(".fillInPlace(");
    crate::expr::generate_expr_for_dest(codegen, &args[0].expr, Some(element), writer)?;
    writer.writeln(")");
    Ok(true)
}

/// `perge`: a plain `continue`, or — when it exits a routed `fac` wrapper —
/// set that route's flag and break the labeled wrapper.
fn write_perge(writer: &mut CodeWriter, route: Option<u32>) {
    match route {
        None => writer.writeln("continue"),
        Some(route) => {
            let name = radix_codegen_shared::hygiene::perge_route(route);
            writer.writeln(&format!("{name} = true"));
            writer.writeln(&format!("break {name}"));
        }
    }
}

/// Whether two expressions denote the exact same side-effect-free variable or
/// field chain, so `x ← x` can be elided rather than triggering Swift's
/// `assigning a variable to itself` error.
fn same_pure_place(lhs: &HirExpression, rhs: &HirExpression) -> bool {
    match (&lhs.kind, &rhs.kind) {
        (HirExpressionKind::Path(a), HirExpressionKind::Path(b)) => a == b,
        (HirExpressionKind::Field(obj_a, field_a), HirExpressionKind::Field(obj_b, field_b)) => {
            field_a == field_b && same_pure_place(obj_a, obj_b)
        }
        _ => false,
    }
}

/// Emit a single HIR statement as Swift.
///
/// # Errors
///
/// Returns `CodegenError` when the statement kind is not yet supported.
pub fn generate_stmt(
    codegen: &SwiftCodegen<'_>,
    stmt: &HirStatement,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(route) = codegen.perge_routes().open(stmt) {
        return generate_perge_routed_fac(codegen, stmt, writer, route);
    }
    match &stmt.kind {
        HirStatementKind::Local(local) => write_local_stmt(codegen, local, writer)?,
        HirStatementKind::Expr(expr) => {
            if let HirExpressionKind::Yield(value) = &expr.kind {
                if !codegen.in_sync_generator() {
                    return Err(CodegenError {
                        message: "Swift yield emission requires a synchronous generator body"
                            .to_owned(),
                        args: vec![DiagnosticArg::new("issue", "swift_yield_outside_generator")],
                    });
                }
                writer.write("guard __faberYield(");
                generate_expr(codegen, value, writer)?;
                writer.writeln(") else { return }");
                return Ok(());
            }
            if write_tensor_fill_stmt(codegen, expr, writer)? {
                return Ok(());
            }
            if codegen.is_discard_expr(expr.id) && !matches!(expr.kind, HirExpressionKind::Await(_))
            {
                writer.write("_ = ");
                generate_slot_expr(codegen, expr, writer)?;
                writer.newline();
                return Ok(());
            }
            if let HirExpressionKind::Assign(lhs, rhs) = &expr.kind
                && same_pure_place(lhs, rhs)
            {
                return Ok(());
            }
            // A closure IIFE `{ ... }()` at statement start would parse as a
            // trailing closure of the previous line; a plain block is a `do`.
            if let HirExpressionKind::Block(block) = &expr.kind
                && block.breakable.is_none()
            {
                writer.writeln("do {");
                let mut result = Ok(());
                writer.indented(|writer| {
                    result = generate_block_stmts(codegen, block, writer);
                });
                result?;
                writer.writeln("}");
                return Ok(());
            }
            generate_slot_expr(codegen, expr, writer)?;
            writer.newline();
        }
        HirStatementKind::ReturnThread(_) => {
            if codegen.lane_launch().is_some() {
                writer.writeln("return");
            } else if let Some((_, label)) = codegen.lane_body.borrow().as_ref() {
                writer.writeln(&format!("break {label}"));
            } else {
                return Err(CodegenError::not_yet(
                    "return thread outside a lane",
                    vec![DiagnosticArg::new("issue", "return_thread_outside_lane")],
                ));
            }
        }
        HirStatementKind::ReduceNext(value) => {
            let Some(context) = codegen.carried_step_snapshot() else {
                return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("swift"));
            };
            let Some(next_label) = context.next_label.as_deref() else {
                return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("swift"));
            };
            let self_assign =
                matches!(value.kind, HirExpressionKind::Path(def) if def == context.carry);
            if !self_assign {
                writer.write(&codegen.resolve_def(context.carry));
                writer.write(" = ");
                crate::expr::generate_expr_for_dest(codegen, value, Some(context.ty), writer)?;
                writer.newline();
            }
            writer.writeln(&format!("break {next_label}"));
        }
        HirStatementKind::ReduceStop => {
            let Some(context) = codegen.carried_step_snapshot().filter(|ctx| ctx.in_body) else {
                return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("swift"));
            };
            writer.writeln(&format!("return {}", codegen.resolve_def(context.carry)));
        }
        HirStatementKind::UnsupportedReduceStop => {
            return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("swift"));
        }
        HirStatementKind::Return(expr) => {
            writer.write("return");
            if let Some(expr) = expr {
                writer.write(" ");
                if codegen
                    .current_callable_def()
                    .is_some_and(|def_id| codegen.boxed_return_fns.contains(&def_id))
                {
                    crate::expr::write_collection_box_expr(
                        codegen,
                        expr,
                        codegen.current_return_type(),
                        writer,
                    )?;
                } else if let Some(destination) = codegen.current_return_type().filter(|ty| {
                    crate::expr::is_value_union_type(codegen, *ty)
                        || crate::expr::bounded_string::is_bounded(codegen, *ty)
                        || crate::expr::bounded_string::is_bounded_expr(codegen, expr)
                }) {
                    crate::expr::generate_expr_for_dest(codegen, expr, Some(destination), writer)?;
                } else if let Some(ret_swift) =
                    return_widening_type(codegen, expr, codegen.current_return_type())?
                {
                    writer.write(&ret_swift);
                    writer.write("(");
                    generate_slot_expr(codegen, expr, writer)?;
                    writer.write(")");
                } else {
                    generate_slot_expr(codegen, expr, writer)?;
                }
            }
            writer.newline();
        }
        HirStatementKind::Break(None) => writer.writeln("break"),
        HirStatementKind::Break(Some(_)) | HirStatementKind::Continue(Some(_)) => {
            return Err(radix_codegen_shared::targeted_control_target_unsupported_named("swift"));
        }
        HirStatementKind::Continue(None) => {
            write_perge(writer, codegen.perge_routes().route(stmt.id))
        }
        HirStatementKind::Pass => {}
        HirStatementKind::IncDec(inc_dec) => {
            // Swift removed ++/-- operators; use compound assignment.
            // Modular words (`modulus<W>`) wrap mod `2^W`: `&+=`/`&-=`
            // instead of `+=`/`-=` (which trap on overflow in debug builds).
            if crate::expr::inc_dec_applies(codegen, &inc_dec.target) {
                crate::expr::generate_inc_dec(
                    codegen,
                    &inc_dec.target,
                    inc_dec.op == HirIncDecOp::Inc,
                    writer,
                )?;
                writer.newline();
                return Ok(());
            }
            // An `inf` place increments in the Magnus carrier, where `+= 1`
            // has no wrapping or trapping width to respect.
            if inc_dec
                .target
                .ty
                .is_some_and(|ty| crate::expr::inf::is_inf_type(codegen, ty))
            {
                crate::expr::inf::generate_inc_dec(
                    codegen,
                    &inc_dec.target,
                    inc_dec.op == HirIncDecOp::Inc,
                    writer,
                )?;
                writer.newline();
                return Ok(());
            }
            generate_expr(codegen, &inc_dec.target, writer)?;
            let is_modular = inc_dec
                .target
                .ty
                .is_some_and(|ty| matches!(codegen.ty(ty), Type::ModularWord(_)));
            let token = match (inc_dec.op, is_modular) {
                (HirIncDecOp::Inc, true) => " &+= 1",
                (HirIncDecOp::Dec, true) => " &-= 1",
                (HirIncDecOp::Inc, false) => " += 1",
                (HirIncDecOp::Dec, false) => " -= 1",
            };
            writer.writeln(token);
        }
        HirStatementKind::Guard(custodi) => {
            for clause in &custodi.clauses {
                if let Some((name, rhs)) = as_optional_custodi_clause(codegen, &clause.cond) {
                    writer.write("guard let ");
                    writer.write(&name);
                    writer.write(" = ");
                    crate::expr::generate_expr_paren_if_closure(codegen, rhs, writer)?;
                    writer.write(" else");
                } else {
                    writer.write("guard !(");
                    generate_expr(codegen, &clause.cond, writer)?;
                    writer.write(") else");
                }
                write_guard_body(codegen, &clause.body, writer)?;
                writer.newline();
            }
        }
    }
    Ok(())
}

/// Emit a local binding: keyword, name, optional type and initializer.
fn write_local_stmt(
    codegen: &SwiftCodegen<'_>,
    local: &HirLocal,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let name = codegen.resolve_def(local.def_id);
    if codegen.is_cli_entry_args_local(local) {
        // A CLI entry binds the parsed record, not the raw argv list.
        writer.writeln(&format!("let {name} = faberCliParseEntry()"));
        return Ok(());
    }
    if codegen.is_entry_args_local(local)
        && let Some(ty) = local.ty
    {
        // The arguments after the program name: `CommandLine.arguments[0]` is
        // the executable path.
        writer.write(&format!("let {name}: "));
        writer.write(&type_to_swift(codegen, ty)?);
        writer.writeln(" = Array(CommandLine.arguments.dropFirst())");
        return Ok(());
    }
    if !local.is_await
        && !local.mutable
        && let Some(init) = &local.init
        && crate::expr::async_call::stored_call(codegen, init)
    {
        let Some(Type::PromiseFailable(payload, _)) = init.ty.map(|ty| codegen.ty(ty)) else {
            return Err(crate::expr::async_call::unsupported());
        };
        let destination = type_to_swift(codegen, *payload)?;
        writer.write(&format!(
            "let {name}: () async throws -> {destination} = {{ "
        ));
        let mut overrides = handroll::FxHashMap::default();
        if crate::expr::async_call::capture_scalar_call(codegen, init)
            && let HirExpressionKind::Call(_, _, args, None) = &init.kind
            && args.iter().any(|arg| {
                !matches!(
                    arg.expr.kind,
                    HirExpressionKind::Literal(radix_hir::HirLiteral::Bool(_))
                )
            })
        {
            writer.write("[");
            for (index, arg) in args.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                let name = format!("faber_async_arg_{index}");
                writer.write(&name);
                writer.write(" = ");
                crate::expr::generate_expr(codegen, &arg.expr, writer)?;
                overrides.insert(arg.expr.id, name);
            }
            writer.write("] in ");
        }
        let prior_overrides =
            std::mem::replace(&mut *codegen.async_arg_overrides.borrow_mut(), overrides);
        // The closure itself owns the alternate exit, irrespective of the enclosing frame.
        let previous = codegen.replace_in_failable_fn(true);
        let previous_err_ty = codegen.replace_current_err_ty(None);
        let main = codegen.replace_in_main_frame(false);
        let result = (|| {
            let mut call = CodeWriter::new();
            crate::expr::generate_expr(codegen, init, &mut call)?;
            let call = call.finish();
            let Some(call) = call.strip_prefix("try ") else {
                return Err(crate::expr::async_call::unsupported());
            };
            writer.write("return try await ");
            writer.write(call);
            Ok(())
        })();
        codegen.replace_in_failable_fn(previous);
        codegen.replace_current_err_ty(previous_err_ty);
        codegen.replace_in_main_frame(main);
        *codegen.async_arg_overrides.borrow_mut() = prior_overrides;
        result?;
        writer.writeln(" }");
        return Ok(());
    }
    if local.is_await {
        let Some(init) = &local.init else {
            return Err(crate::expr::async_call::unsupported());
        };
        let Some(ty) = local.ty else {
            return Err(crate::expr::async_call::unsupported());
        };
        if local.await_store.is_some() || codegen.boxed_collection_locals.contains(&local.def_id) {
            return Err(crate::expr::async_call::unsupported());
        }
        let destination = type_to_swift(codegen, ty)?;
        let Some(Type::Promise(payload) | Type::PromiseFailable(payload, _)) =
            init.ty.map(|ty| codegen.ty(ty))
        else {
            return Err(crate::expr::async_call::unsupported());
        };
        if type_to_swift(codegen, *payload)? != destination {
            return Err(crate::expr::async_call::unsupported());
        }
        writer.write(if local.mutable { "var " } else { "let " });
        writer.write(&format!("{name}: {destination} = "));
        crate::expr::async_call::write_await(codegen, init, writer)?;
        writer.newline();
        return Ok(());
    }
    // A `← copy` / `← own` declaration records the access marker in the
    // binding's HIR type (`Ref(Copy|Own, T)`); the marker selects how the
    // initializer is bound, and the Swift carrier is the wrapped cell type.
    let declared_ty = match local.ty {
        Some(ty) => Some(marked_local_type(codegen, ty)?),
        None => None,
    };
    if codegen.refused_place_rebind_locals.contains(&local.def_id) {
        return Err(CodegenError::not_yet(
            "rebinding a collection alias bound to a field or index place is not supported in Swift"
                .to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "swift_collection_place_alias_rebind_unsupported",
            )],
        ));
    }
    if write_boxed_collection_local(codegen, local, declared_ty, writer)? {
        return Ok(());
    }
    if write_shared_collection_alias(codegen, local, declared_ty, writer)? {
        return Ok(());
    }
    let keyword = if local.mutable { "var" } else { "let" };
    writer.write(keyword);
    writer.write(" ");
    writer.write(&name);
    // The initializer is chosen in the same order as the Go backend: an await
    // store, then a rewritten `copy`/`own` place, then the plain initializer.
    let await_store_init = local.await_store_init(codegen.types);
    let marked_init = copy_marked_local_init(codegen, local);
    if let Some(init) = await_store_init
        .as_ref()
        .or(marked_init.as_ref())
        .or(local.init.as_ref())
    {
        if let Some(ty) = declared_ty {
            writer.write(": ");
            if let Some(promoted) = crate::expr::promoted_wrapping_local_swift(codegen, init) {
                codegen
                    .promoted_wrapping_u64_locals
                    .borrow_mut()
                    .insert(local.def_id);
                writer.write(promoted);
            } else {
                writer.write(&type_to_swift(codegen, ty)?);
            }
            writer.write(" = ");
            write_local_init(codegen, init, Some(ty), writer)?;
        } else {
            writer.write(" = ");
            write_local_init(codegen, init, None, writer)?;
        }
    } else if let Some(ty) = declared_ty {
        writer.write(": ");
        writer.write(&type_to_swift(codegen, ty)?);
    } else {
        // Bare `let`/`var` without type or init is invalid Swift.
        writer.write(": Any? = nil");
    }
    writer.newline();
    if local.size == HirLocalSize::Runtime {
        codegen.uses_trap_helpers.set(true);
        writer.writeln(&format!(
            "guard {name} >= 0 else {{ faberFail(\"tensor shape scalar is negative\", 70) }}"
        ));
    }
    Ok(())
}

/// Emit a local initializer expression.
///
/// A `↤` (`ConversioAssign`) initializer declares the binding that the
/// assignment targets — the destination is the Local itself, so only the
/// converted source is emitted (mirroring ordinary `←` typed-init); never a
/// self-referential `binding = ...` initializer (the binding would be used
/// before its declaration).
pub(crate) fn write_local_init(
    codegen: &SwiftCodegen<'_>,
    init: &HirExpression,
    declared_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(inner) = declared_ty.and_then(|ty| mutable_ref_inner(codegen, ty))
        && !expression_is_mutable_ref(codegen, init)
    {
        writer.write("FaberRef(");
        crate::expr::generate_expr_for_dest(codegen, init, Some(inner), writer)?;
        writer.write(")");
        return Ok(());
    }
    if let HirExpressionKind::ConversionAssign {
        source,
        params,
        recovery,
        ..
    } = &init.kind
    {
        let dest_ty = declared_ty.or(init.ty).ok_or_else(|| CodegenError {
            message: "conversio-assign typed-init destination type unresolved".to_owned(),
            args: vec![],
        })?;
        crate::expr::control::generate_conversio_expr(
            codegen,
            source,
            &HirConversionTarget::Type(dest_ty),
            params,
            recovery.as_deref(),
            writer,
        )
    } else {
        // Widening fixed-width numeric assignment: Swift has no implicit
        // numeric conversion (`let signed: Int64 = narrow` where `narrow` is
        // `Int32` fails to compile). The typechecker annotates the init with
        // the assignment's expected type, so the mismatch is invisible from
        // the annotation — wrap sized-numeric initializers in the declared
        // type's initializer (`Int64(narrow)`), which is an identity when the
        // init already has that type.
        if let Some(declared) = declared_ty.filter(|&ty| {
            // A decimal initializer is already the `Int64` carrier (D11.7).
            matches!(codegen.ty(ty), Type::SizedNumeric(_, width) if !width.is_decimal())
        }) {
            if crate::expr::inf::is_inf_type(codegen, declared) {
                crate::expr::generate_expr_for_dest(codegen, init, Some(declared), writer)
            } else if is_f64_type(codegen, declared) && expr_emits_double(codegen, init) {
                // `Double(expr)` is ambiguous in Swift when `expr` is already
                // `Double` and `CoreFoundation` is in scope.
                crate::expr::generate_expr(codegen, init, writer)
            } else {
                writer.write(&type_to_swift(codegen, declared)?);
                writer.write("(");
                // A value conditional is a call argument here, so it needs
                // the closure form rather than a bare Swift `if` expression.
                crate::expr::generate_expr(codegen, init, writer)?;
                writer.write(")");
                Ok(())
            }
        } else if let Some(carrier) = return_widening_type(codegen, init, declared_ty)? {
            writer.write(&carrier);
            writer.write("(");
            crate::expr::generate_expr(codegen, init, writer)?;
            writer.write(")");
            Ok(())
        } else if declared_ty.is_some_and(|ty| type_carries_valor(codegen, ty))
            && matches!(
                init.kind,
                HirExpressionKind::Literal(_)
                    | HirExpressionKind::Array(..)
                    | HirExpressionKind::Tuple(..)
                    | HirExpressionKind::Struct(..)
            )
        {
            // `sit value v ← <literal>` (a value carrier, bare or inside a
            // list/tabula): the checker types the construction itself as
            // the carrier, so the declaration boxes it.
            crate::expr::control::write_valor_box(codegen, init, declared_ty, writer)
        } else {
            crate::expr::generate_expr_for_dest(codegen, init, declared_ty, writer)
        }
    }
}

fn mutable_ref_inner(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> Option<TypeId> {
    while let Type::Alias(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    match codegen.types.get(ty) {
        Type::Ref(SemanticMutability::Mutable, inner) => Some(*inner),
        _ => None,
    }
}

fn expression_is_mutable_ref(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    let declared = match expr.kind {
        HirExpressionKind::Path(def_id) => codegen.binding_type(def_id),
        _ => expr.ty,
    };
    declared.is_some_and(|ty| mutable_ref_inner(codegen, ty).is_some())
}

/// Whether a type is the dynamic value, or a collection of it: these
/// declarations box their constructed initializers.
fn type_carries_valor(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    match codegen.ty(ty) {
        Type::Primitive(Primitive::Value) => true,
        Type::Array(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::Queue(elem)
        | Type::BoundedQueue { element: elem, .. }
        | Type::Stack(elem)
        | Type::BoundedStack { element: elem, .. }
        | Type::Set(elem) => type_carries_valor(codegen, *elem),
        Type::Map(_, value) => type_carries_valor(codegen, *value),
        _ => false,
    }
}

/// The genus cell behind a binding whose declared type carries the `own`/`copy`
/// access marker (`mut T x ← copy y` records `Ref(Copy, T)` in HIR).
///
/// Only a genus (class) value needs a fresh-instance duplicate on Swift: the
/// list, map and set carriers are Swift value types already, and a marked
/// declaration of one stays refused until receiver dispatch peels access
/// markers itself. Other `Ref` modes (`ref`, `mut`) keep their refusal: Swift
/// has no reference carrier.
fn marked_genus_value(codegen: &SwiftCodegen<'_>, ty: TypeId) -> Option<TypeId> {
    let mut ty = ty;
    while let Type::Alias(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    let Type::Ref(marker, inner) = codegen.types.get(ty) else {
        return None;
    };
    if !matches!(marker, SemanticMutability::Own | SemanticMutability::Copy) {
        return None;
    }
    is_genus_carrier(codegen, *inner).then_some(*inner)
}

/// A bare or applied genus carrier: a Swift class whose mutations are visible
/// through a reference, so a marked declaration spells its inner type.
pub(crate) fn is_genus_carrier(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    match codegen.types.get(ty) {
        Type::Struct(_) => true,
        Type::Alias(_, inner) | Type::Option(inner) => is_genus_carrier(codegen, *inner),
        Type::Union(members) if members.len() == 2 => {
            members
                .iter()
                .any(|ty| matches!(codegen.types.get(*ty), Type::Primitive(Primitive::None)))
                && members.iter().any(|ty| is_genus_carrier(codegen, *ty))
        }
        Type::Applied(base, _) => matches!(codegen.types.get(*base), Type::Struct(_)),
        _ => false,
    }
}

/// The Swift carrier of a local declaration whose HIR type carries an access
/// marker. Mutable references use the runtime box except for native mutable
/// collection aliases, whose computed property forwards writes to source
/// storage. `own`/`copy`/`ref` declarations keep their existing value carriers.
fn marked_local_type(codegen: &SwiftCodegen<'_>, ty: TypeId) -> Result<TypeId, CodegenError> {
    let mut bare = ty;
    while let Type::Alias(_, inner) = codegen.types.get(bare) {
        bare = *inner;
    }
    if let Type::Ref(SemanticMutability::Mutable, inner) = codegen.types.get(bare) {
        // Mutable collection bindings use Swift's native value carrier plus
        // the computed writeback alias below; boxing those would sever the
        // existing copy-on-write alias behavior.
        if is_value_collection(codegen, *inner) {
            return Ok(*inner);
        }
        return Ok(ty);
    }
    let Type::Ref(marker, inner) = codegen.types.get(bare) else {
        return Ok(ty);
    };
    // Immutable bounded text borrows forward the same storage carrier as
    // parameters and results; neither the boxed String nor the Array is rebuilt.
    let bounded_text_view = *marker == SemanticMutability::Immutable
        && matches!(
            codegen.types.get(codegen.types.peel_access_marker(ty).1),
            Type::BoundedAscii { .. } | Type::BoundedString { .. }
        );
    if bounded_text_view
        || is_genus_carrier(codegen, *inner)
        || is_value_collection(codegen, *inner)
        || (*marker == SemanticMutability::Copy
            && (crate::tensor_shape(codegen.types, *inner).is_some()
                || crate::expr::collection::type_holds_class_instance(codegen, *inner, 0)))
    {
        return Ok(*inner);
    }
    Err(not_yet("Ref"))
}

/// Whether the type has a native Swift value carrier for a local binding.
pub(crate) fn is_value_collection(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    let mut ty = ty;
    while let Type::Alias(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    matches!(
        codegen.types.get(ty),
        Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::BoundedBytes { .. }
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
            | Type::Map(_, _)
            | Type::Set(_)
    )
}

/// Preserve Faber's shared-bind behavior for mutable collection locals. Swift
/// arrays, dictionaries, and sets are copy-on-write value types, so mutable
/// aliases need computed local properties to forward writes to source storage.
/// Read-only `ref` locals (`Ref(Immutable, T)`) and `copy`/`own` locals stay
/// ordinary `var` bindings (re-pointable without writing back to the source),
/// immutable bindings stay ordinary `let` locals so they capture the collection
/// selected at initialization instead of following later source rebindings, and
/// mutable range windows remain ordinary shallow-copy locals.
fn write_shared_collection_alias(
    codegen: &SwiftCodegen<'_>,
    local: &HirLocal,
    declared_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if local.await_store.is_some() || !local.mutable {
        return Ok(false);
    }
    let Some(local_ty) = local.ty else {
        return Ok(false);
    };
    let mut outer_ty = local_ty;
    while let Type::Alias(_, inner) = codegen.types.get(outer_ty) {
        outer_ty = *inner;
    }
    if matches!(
        codegen.types.get(outer_ty),
        Type::Ref(
            SemanticMutability::Immutable | SemanticMutability::Copy | SemanticMutability::Own,
            _
        )
    ) {
        return Ok(false);
    }
    let Some(ty) = declared_ty.filter(|ty| is_value_collection(codegen, *ty)) else {
        return Ok(false);
    };
    let Some(init) = local.init.as_ref() else {
        return Ok(false);
    };
    // A list window is an owned shallow copy, not a place alias: forwarding
    // its setter to the source would both violate Faber's slot-independence
    // rule and emit an invalid Swift assignment (`Array(slice) = newValue`).
    if matches!(
        &init.kind,
        HirExpressionKind::Index(_, index)
            if matches!(index.kind, HirExpressionKind::Range { ..})
    ) {
        return Ok(false);
    }
    if !matches!(
        init.kind,
        HirExpressionKind::Path(_)
            | HirExpressionKind::Field(..)
            | HirExpressionKind::Index(..)
            | HirExpressionKind::NonNull(..)
    ) {
        return Ok(false);
    }

    writer.write("var ");
    writer.write(&codegen.resolve_def(local.def_id));
    writer.write(": ");
    writer.write(&type_to_swift(codegen, ty)?);
    writer.write(" { get { ");
    generate_expr(codegen, init, writer)?;
    writer.write(" } set { ");
    generate_expr(codegen, init, writer)?;
    writer.write(" = newValue }");
    writer.write(" }");
    writer.newline();
    Ok(true)
}

/// Backing `FaberRef<T>` box name for a collection local participating in
/// local-to-local or parameter-to-local aliasing.
pub(crate) fn shared_collection_box_name(name: &str) -> String {
    format!("_fabbox_{name}")
}

/// Whether `local` is a value-collection local eligible for a `FaberRef<T>`
/// backing box when it participates in collection sharing (`let` or `mut`).
pub(crate) fn is_boxed_collection_candidate(codegen: &SwiftCodegen<'_>, local: &HirLocal) -> bool {
    if local.await_store.is_some() || local.init.is_none() {
        return false;
    }
    let Some(local_ty) = local.ty else {
        return false;
    };
    let mut outer_ty = local_ty;
    while let Type::Alias(_, inner) = codegen.types.get(outer_ty) {
        outer_ty = *inner;
    }
    if matches!(
        codegen.types.get(outer_ty),
        Type::Ref(
            SemanticMutability::Immutable | SemanticMutability::Copy | SemanticMutability::Own,
            _
        )
    ) {
        return false;
    }
    let Ok(declared_ty) = marked_local_type(codegen, local_ty) else {
        return false;
    };
    is_value_collection(codegen, declared_ty)
}

/// Emit a `FaberRef<T>`-backed collection local and its computed property
/// wrapper so aliases share identity directly and rebinding re-points only the
/// target's box reference.
fn write_boxed_collection_local(
    codegen: &SwiftCodegen<'_>,
    local: &HirLocal,
    declared_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !codegen.boxed_collection_locals.contains(&local.def_id) {
        return Ok(false);
    }
    let Some(ty) = declared_ty else {
        return Ok(false);
    };
    let Some(init) = local.init.as_ref() else {
        return Ok(false);
    };
    let name = codegen.resolve_def(local.def_id);
    let box_name = shared_collection_box_name(&name);
    let swift_ty = type_to_swift(codegen, ty)?;
    codegen.uses_ref_box.set(true);

    let box_kw = if local.mutable && codegen.reassigned_boxed_locals.contains(&local.def_id) {
        "var "
    } else {
        "let "
    };
    writer.write(box_kw);
    writer.write(&box_name);
    writer.write(": FaberRef<");
    writer.write(&swift_ty);
    writer.write("> = ");
    crate::expr::write_collection_box_expr(codegen, init, Some(ty), writer)?;
    writer.newline();
    writer.write("var ");
    writer.write(&name);
    writer.write(": ");
    writer.write(&swift_ty);
    if local.mutable {
        writer.write(" { get { ");
        writer.write(&box_name);
        writer.write(".value } set { ");
        writer.write(&box_name);
        writer.write(".value = newValue } }");
    } else {
        writer.write(" { ");
        writer.write(&box_name);
        writer.write(".value }");
    }
    writer.newline();
    Ok(true)
}

/// The initializer of a `← copy` tensor or class-holding container declaration,
/// or a `← copy` / `← own` genus declaration. Genus places and class-holding
/// containers are rewritten with a value-side `copy` marker since Swift would
/// otherwise alias their class instances. Mirrors the Go backend's
/// `copy_marked_local_init`, so the targets route the declaration shape through
/// one duplicate recipe; `own` on a bare genus earns the same fresh instance
/// because the marker only proves the source dead, whereas `own` on a container
/// moves the outer container without cloning inner class elements.
fn copy_marked_local_init(codegen: &SwiftCodegen<'_>, local: &HirLocal) -> Option<HirExpression> {
    let ty = local.ty?;
    let (marker, inner) = codegen.types.peel_access_marker(ty);
    let tensor_copy = marker == Some(radix_types::AccessMarker::Copy)
        && crate::tensor_shape(codegen.types, inner).is_some();
    let container_class_copy = marker == Some(radix_types::AccessMarker::Copy)
        && !is_genus_carrier(codegen, inner)
        && crate::expr::collection::type_holds_class_instance(codegen, inner, 0);
    if !tensor_copy && !container_class_copy {
        marked_genus_value(codegen, ty)?;
    }
    let init = local.init.as_ref()?;
    if matches!(
        init.kind,
        HirExpressionKind::Marked {
            marker: HirArgMarker::Copy,
            ..
        }
    ) {
        return None;
    }
    if !tensor_copy
        && !container_class_copy
        && !matches!(
            init.kind,
            HirExpressionKind::Path(_)
                | HirExpressionKind::Field(..)
                | HirExpressionKind::Index(..)
                | HirExpressionKind::NonNull(..)
        )
    {
        return None;
    }
    let mut inner_init = init.clone();
    if inner_init.ty.is_none() {
        inner_init.ty = Some(inner);
    }
    Some(HirExpression {
        id: init.id,
        kind: HirExpressionKind::Marked {
            marker: HirArgMarker::Copy,
            expr: Box::new(inner_init),
        },
        ty: init.ty.or(Some(inner)),
        span: init.span,
    })
}

/// Emit a `guard` else body with braces.
fn write_guard_body(
    codegen: &SwiftCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.writeln(" {");
    let mut result = Ok(());
    writer.indented(|writer| {
        result = generate_block_stmts(codegen, block, writer);
    });
    result?;
    writer.write("}");
    Ok(())
}

/// Detect an optional binding pattern in a custodi clause.
///
/// When the condition is `Assign(Path(def_id), rhs)` and `rhs` has
/// optional type, this is a `guard let name = rhs else` pattern.
fn as_optional_custodi_clause<'a>(
    codegen: &SwiftCodegen<'_>,
    cond: &'a HirExpression,
) -> Option<(String, &'a HirExpression)> {
    let HirExpressionKind::Assign(lhs, rhs) = &cond.kind else {
        return None;
    };
    let HirExpressionKind::Path(def_id) = &lhs.kind else {
        return None;
    };
    let is_optional = rhs
        .ty
        .is_some_and(|ty_id| matches!(codegen.ty(ty_id), Type::Option(_) | Type::Promise(_)));
    if !is_optional {
        return None;
    }
    Some((codegen.resolve_def(*def_id).into_owned(), rhs))
}

/// Emit an incipit block as a Swift entry point.
///
/// The incipit block is the Faber program entry point. For Swift, we wrap it
/// as a `Main` struct with `static func main()` and call `Main.main()` at the
/// bottom so the emitted code is a complete runnable program that works with a
/// plain `swiftc file.swift` invocation.
///
/// # Errors
///
/// Returns `CodegenError` when a statement inside the incipit body cannot be
/// lowered to Swift.
pub fn generate_incipit(
    codegen: &SwiftCodegen<'_>,
    block: &HirBlock,
    is_async: bool,
    exit: Option<&radix_codegen_shared::cli_ir::CliExit>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.writeln("struct Main {");
    let mut result = Ok(());
    writer.indented(|writer| {
        writer.writeln(if is_async { "static func main() async {" } else { "static func main() {" });
        writer.indented(|writer| {
            writer.writeln("setvbuf(stdout, nil, _IONBF, 0)");
            if codegen.has_installed_routes.get() {
                writer.writeln("faberInstallRoutes()");
            }
            let was_main = codegen.replace_in_main_frame(true);
            result = match radix_codegen_shared::entry_exit::entry_exit_expr(block, codegen.types) {
                // `main exit <expr>`: the body runs, then the process ends with
                // the tail's value. A declared CLI exit overrides this status.
                Some(code) if exit.is_none() => {
                    let mut body = block.clone();
                    body.expr = None;
                    generate_block_stmts(codegen, &body, writer).and_then(|()| {
                        let status = format!("__faber_exit_status_{}", code.id.0);
                        writer.write(&format!("let {status} = "));
                        generate_slot_expr(codegen, code, writer)?;
                        writer.newline();
                        writer.writeln(&format!("if {status} < 0 || {status} > 255 {{ faberFail(\"main exit code outside 0..255\", 70) }}"));
                        writer.writeln(&format!("exit(Int32({status}))"));
                        Ok(())
                    })
                }
                _ => generate_block_stmts(codegen, block, writer).map(|()| {
                    let resolve_entry_local = |name: &str| {
                        block.statements.iter().find_map(|stmt| {
                            let HirStatementKind::Local(local) = &stmt.kind else {
                                return None;
                            };
                            (codegen.resolve_symbol(local.name) == name)
                                .then(|| codegen.resolve_def(local.def_id).into_owned())
                        })
                    };
                    crate::cli::generate_cli_exit(&resolve_entry_local, exit, writer);
                }),
            };
            codegen.replace_in_main_frame(was_main);
        });
        writer.writeln("}");
    });
    writer.writeln("}");
    writer.newline();
    writer.writeln(if is_async {
        "await Main.main()"
    } else {
        "Main.main()"
    });
    result
}

/// Effective type of a numeric expression for Swift carrier matching.
fn effective_numeric_expr_ty(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> Option<TypeId> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => codegen.binding_type(*def_id).or(expr.ty),
        HirExpressionKind::Field(object, field) => codegen
            .receiver_struct_def(object)
            .and_then(|id| codegen.struct_instance_fields(id))
            .and_then(|fields| fields.iter().find(|(name, _, _)| name == field))
            .map(|(_, ty, _)| *ty)
            .or(expr.ty),
        HirExpressionKind::Call(callee, ..) => callee_return_type(codegen, callee).or(expr.ty),
        HirExpressionKind::Conversion {
            target: HirConversionTarget::Type(target_ty),
            ..
        } => Some(*target_ty),
        _ => expr.ty,
    }
}

fn is_f64_type(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    matches!(
        codegen.ty(ty),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, NumericWidth::F64)
    )
}

fn callee_return_type(codegen: &SwiftCodegen<'_>, callee: &HirExpression) -> Option<TypeId> {
    let fn_ty = match &callee.kind {
        HirExpressionKind::Path(def_id) => codegen.binding_type(*def_id).or(callee.ty)?,
        _ => callee.ty?,
    };
    match codegen.ty(fn_ty) {
        Type::Func(sig) => Some(sig.ret),
        _ => None,
    }
}

/// Whether `expr` is guaranteed by its own emitted form (never contextual
/// `expr.ty`) to produce a Swift `Double`.
fn expr_emits_double(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => codegen
            .binding_type(*def_id)
            .is_some_and(|ty| is_f64_type(codegen, ty)),
        HirExpressionKind::Conversion {
            target: HirConversionTarget::Type(target_ty),
            ..
        } => is_f64_type(codegen, *target_ty),
        HirExpressionKind::Literal(
            radix_hir::HirLiteral::Infinity
            | radix_hir::HirLiteral::NaN
            | radix_hir::HirLiteral::Float(_),
        ) => true,
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, operand) => {
            expr_emits_double(codegen, operand)
        }
        HirExpressionKind::Call(callee, _, _, _) => {
            callee_return_type(codegen, callee).is_some_and(|ty| is_f64_type(codegen, ty))
        }
        _ => false,
    }
}

fn is_lossless_numeric_carrier(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    matches!(
        codegen.ty(ty),
        Type::Primitive(Primitive::Int | Primitive::Float)
    ) || matches!(
        codegen.ty(ty),
        Type::SizedNumeric(_, width) if !width.is_decimal()
    )
}

fn is_numeric_carrier(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    is_lossless_numeric_carrier(codegen, ty)
        || matches!(
            codegen.ty(ty),
            Type::ModularWord(_) | Type::SaturatingWord(_)
        )
}

/// Returns the destination Swift type when an expression has a narrower
/// numeric carrier than its return or local-initializer destination.
fn return_widening_type(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    return_ty: Option<TypeId>,
) -> Result<Option<String>, CodegenError> {
    let Some(ret_ty) = return_ty.filter(|&ty| is_lossless_numeric_carrier(codegen, ty)) else {
        return Ok(None);
    };
    let Some(expr_ty) =
        effective_numeric_expr_ty(codegen, expr).filter(|&ty| is_numeric_carrier(codegen, ty))
    else {
        return Ok(None);
    };
    let ret_swift = type_to_swift(codegen, ret_ty)?;
    let expr_swift = type_to_swift(codegen, expr_ty)?;
    Ok((ret_swift != expr_swift).then_some(ret_swift))
}
