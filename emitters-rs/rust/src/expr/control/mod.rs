//! Control-flow expression lowering for the Rust backend.
//!
//! Faber control expressions are emitted as direct Rust control constructs when
//! their HIR shape already matches what this phase supports: `si` to `if`,
//! `discerne` to `match`, `dum` to `while`, `itera` to `for`, and bare loops to
//! `loop`. Branch bodies reuse block lowering so expression-valued tails remain
//! visible to Rust where the surrounding context allows them.
//!
//! OUTPUT POLICY
//! =============
//! Loops and branches preserve Rust's native value rules. This backend does not
//! synthesize hidden accumulator variables or branch coercions for unsupported
//! HIR shapes.

#[cfg(test)]
#[path = "for_guard_view_emit_test.rs"]
mod for_guard_view_emit_tests;

mod branch;
mod handled;
mod iteration;
mod map_size_guard;
mod match_expr;
pub(super) mod tensor_loop_access;

pub(super) use branch::{generate_if_expr_with_emitter, generate_option_branch_expr_with_emitter};
pub(super) use handled::{
    handled_body_always_throws, handled_body_ends_in_throw, write_handled_catch_block,
};
pub(super) use iteration::{
    enclosing_return_needs_divergent_tail, generate_for_expr_with_emitter,
    generate_lockstep_for_expr_with_emitter, generate_loop_body_view_after_scope_lets,
    generate_range_product_for_expr_with_emitter, generate_range_value_with_emitter,
    range_value_uses_magnus, threaded_lockstep, try_generate_handled_loop_expr_with_emitter,
};
/// Range-walk pieces the lockstep range reduction shares with the `itera` lockstep walker.
pub(in crate::expr) use iteration::{
    integer_carrier_for_type, range_uses_wide_carrier, write_range_extent_lets_with_emitter,
    write_wide_lockstep_length, write_wide_range_extent_lets,
};
pub(super) use match_expr::{
    generate_exact_decimal_match_expr_with_emitter, generate_match_expr_with_emitter,
    try_generate_handled_match_expr_with_emitter,
};
pub(crate) use tensor_loop_access::{
    RowSlices, TensorLoopAccessBindings, TensorLoopAccessRole, TensorLoopIndexProof,
};

use super::{
    CodeWriter, CodegenError, DefId, ExprEmitPolicy, ExprEmitter, HirBlock, HirExpression,
    HirExpressionKind, HirForMode, HirLiteral, HirMatchArm, HirParam, HirPattern, HirRangeKind,
    Primitive, RustCodegen, Type, TypeId, TypeTable, boxed_pattern_bindings,
    generate_block_with_emitter_as_type, generate_literal, generate_pattern_with_scrutinee_type,
    generate_type_test_pattern, type_from_id, type_test_pattern_is_catchall,
};

/// Emit a closure literal as a shared function value:
/// `{ let cap = cap.clone(); std::rc::Rc::new(move |…| body) }`.
///
/// Operator ruling 2026-09-24: an unmarked closure shares its enclosing
/// scope. `move` plus `'static` is what lets the value escape (returns,
/// lists, fields). A shared captured binding is an `Rc` cell, so its clone
/// aliases the enclosing storage. A captured non-Copy binding that is never
/// rebound or mutated in place is cloned into the closure — observably the
/// same value. Copy captures ride `move` directly.
///
/// A mut loop binder rebound inside this closure is a closure-private cell
/// (`Cell`/`RefCell`), initialized from the binder's value at creation: the
/// store persists across the closure's calls and never reaches the enclosing
/// binder (`CaptureFacts::rebound_in_closure`).
pub(super) fn generate_closure_value_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    params: &[HirParam],
    ret_ty: Option<TypeId>,
    err_ty: Option<TypeId>,
    body: &HirExpression,
    pure: bool,
) -> Result<(), CodegenError> {
    emitter.codegen.note_all_narrow_shadows_violated();
    let clones = closure_capture_clones(emitter.codegen, emitter.types, params, body);
    let private = closure_private_rebinds(emitter, params, body);
    let wrap = !clones.is_empty() || !private.is_empty();
    if wrap {
        emitter.writer.write("{ ");
        for def_id in &clones {
            let name = emitter.codegen.resolve_def(*def_id);
            emitter.writer.write("let ");
            emitter.writer.write(name);
            emitter.writer.write(" = ");
            emitter.writer.write(name);
            emitter.writer.write(".clone(); ");
        }
        for (def_id, kind) in &private {
            write_closure_private_cell_binding(emitter, *def_id, *kind)?;
        }
    }
    emitter.writer.write("std::rc::Rc::new(move ");
    emitter
        .codegen
        .stable_closure_captures
        .borrow_mut()
        .push(if pure {
            clones.iter().copied().collect()
        } else {
            Default::default()
        });
    emitter.codegen.push_closure_private_cells(private);
    let result = generate_closure_expr_inner(emitter, params, ret_ty, err_ty, body);
    emitter.codegen.pop_closure_private_cells();
    emitter.codegen.stable_closure_captures.borrow_mut().pop();
    result?;
    emitter.writer.write(")");
    if wrap {
        emitter.writer.write(" }");
    }
    Ok(())
}

/// Mut loop binders this closure body rebinds: each needs a closure-private
/// cell. Ordinary shared captures already have `Rc` cells at their declaration
/// and stay out of this map.
fn closure_private_rebinds(
    emitter: &ExprEmitter<'_, '_>,
    params: &[HirParam],
    body: &HirExpression,
) -> handroll::FxHashMap<DefId, crate::module::SharedCellKind> {
    struct Rebound {
        declared: handroll::FxHashSet<DefId>,
        targets: Vec<DefId>,
    }
    impl radix_hir::visit::HirVisitor for Rebound {
        fn visit_param(&mut self, param: &HirParam) {
            self.declared.insert(param.def_id);
        }
        fn visit_def(&mut self, def_id: DefId, _name: radix_lexer::Symbol) {
            self.declared.insert(def_id);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Assign(target, _)
                | HirExpressionKind::ConversionAssign { target, .. }
                | HirExpressionKind::ShapedConversionAssign(
                    radix_hir::HirShapedConversionAssign { target, .. },
                ) => {
                    if let HirExpressionKind::Path(def_id) = &target.kind {
                        self.targets.push(*def_id);
                    }
                }
                HirExpressionKind::Call(_, _, args, ..) => {
                    for arg in args {
                        if arg.marker == Some(radix_hir::HirArgMarker::Mut)
                            && let HirExpressionKind::Path(def_id) = &arg.expr.kind
                        {
                            self.targets.push(*def_id);
                        }
                    }
                }
                HirExpressionKind::MethodCall(_, _, _, args, _) => {
                    for arg in args {
                        if arg.marker == Some(radix_hir::HirArgMarker::Mut)
                            && let HirExpressionKind::Path(def_id) = &arg.expr.kind
                        {
                            self.targets.push(*def_id);
                        }
                    }
                }
                HirExpressionKind::Closure(..) => {
                    // Nested closures install their own private cells; stores
                    // inside them are not this frame's responsibility.
                    return;
                }
                _ => {}
            }
            radix_hir::visit::walk_expr(self, expr);
        }
        fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
            if let radix_hir::HirStatementKind::IncDec(inc_dec) = &stmt.kind
                && let HirExpressionKind::Path(def_id) = &inc_dec.target.kind
            {
                self.targets.push(*def_id);
            }
            radix_hir::visit::walk_stmt(self, stmt);
        }
    }
    let mut finder = Rebound {
        declared: params.iter().map(|param| param.def_id).collect(),
        targets: Vec::new(),
    };
    radix_hir::visit::HirVisitor::visit_expr(&mut finder, body);
    let mut cells = handroll::FxHashMap::default();
    for def_id in finder.targets {
        if finder.declared.contains(&def_id) {
            continue;
        }
        if emitter.codegen.shared_capture(def_id).is_some() {
            continue;
        }
        if cells.contains_key(&def_id) {
            continue;
        }
        let copy = emitter
            .codegen
            .binding_type(def_id)
            .is_some_and(|ty| crate::stmt::type_is_trivially_copy(ty, emitter.types));
        cells.insert(
            def_id,
            if copy {
                crate::module::SharedCellKind::Cell
            } else {
                crate::module::SharedCellKind::RefCell
            },
        );
    }
    cells
}

/// `let x = Cell::new(<current x>);` (or `RefCell`) for a closure-private
/// snapshot of a rebound loop binder.
fn write_closure_private_cell_binding(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
    kind: crate::module::SharedCellKind,
) -> Result<(), CodegenError> {
    let name = emitter.codegen.resolve_def(def_id).to_owned();
    let cell = match kind {
        crate::module::SharedCellKind::Cell => "std::cell::Cell",
        crate::module::SharedCellKind::RefCell => "std::cell::RefCell",
    };
    emitter.writer.write("let ");
    emitter.writer.write(&name);
    emitter.writer.write(" = ");
    emitter.writer.write(cell);
    emitter.writer.write("::new(");
    write_closure_private_cell_init_value(emitter, def_id)?;
    emitter.writer.write("); ");
    Ok(())
}

/// The binder's value at closure creation: a plain local, or a read through
/// an enclosing private/shared cell when this closure is nested.
fn write_closure_private_cell_init_value(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
) -> Result<(), CodegenError> {
    let name = emitter.codegen.resolve_def(def_id).to_owned();
    if let Some(kind) = emitter
        .codegen
        .closure_private_cell(def_id)
        .or_else(|| emitter.codegen.shared_capture(def_id))
    {
        match kind {
            crate::module::SharedCellKind::Cell => {
                emitter.writer.write(&name);
                emitter.writer.write(".get()");
            }
            crate::module::SharedCellKind::RefCell => {
                emitter.writer.write("(*");
                emitter.writer.write(&name);
                emitter.writer.write(".borrow()).clone()");
            }
        }
        return Ok(());
    }
    emitter.writer.write(&name);
    Ok(())
}

/// Captured bindings a value closure must clone in.
fn closure_capture_clones(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    params: &[HirParam],
    body: &HirExpression,
) -> Vec<DefId> {
    struct Captures {
        declared: handroll::FxHashSet<DefId>,
        used: Vec<DefId>,
    }
    impl radix_hir::visit::HirVisitor for Captures {
        fn visit_param(&mut self, param: &HirParam) {
            self.declared.insert(param.def_id);
        }
        fn visit_def(&mut self, def_id: DefId, _name: radix_lexer::Symbol) {
            self.declared.insert(def_id);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Path(def_id) = &expr.kind
                && !self.used.contains(def_id)
            {
                self.used.push(*def_id);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut captures = Captures {
        declared: params.iter().map(|param| param.def_id).collect(),
        used: Vec::new(),
    };
    radix_hir::visit::HirVisitor::visit_expr(&mut captures, body);
    let mut names = Vec::new();
    for def_id in captures.used {
        if captures.declared.contains(&def_id) {
            continue;
        }
        if codegen.self_alias_matches(def_id) {
            // A sharing method's receiver is a shared carrier; the escaping
            // closure owns a reference-count bump of the same instance.
            if codegen.current_self_carrier() {
                if !names
                    .iter()
                    .any(|id| codegen.resolve_def(*id) == codegen.resolve_def(def_id))
                {
                    names.push(def_id);
                }
            }
            continue;
        }
        let clone = codegen.shared_capture(def_id).is_some()
            || codegen
                .binding_type(def_id)
                .is_some_and(|ty| !crate::stmt::type_is_trivially_copy(ty, types));
        if clone {
            if !names
                .iter()
                .any(|id| codegen.resolve_def(*id) == codegen.resolve_def(def_id))
            {
                names.push(def_id);
            }
        }
    }
    names
}

/// Emit a closure literal as a raw Rust closure (`|…| body`): collection
/// callbacks and immediately invoked closures, which never escape.
pub(super) fn generate_closure_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    params: &[HirParam],
    ret_ty: Option<TypeId>,
    err_ty: Option<TypeId>,
    body: &HirExpression,
) -> Result<(), CodegenError> {
    emitter
        .codegen
        .stable_closure_captures
        .borrow_mut()
        .push(Default::default());
    let result = generate_closure_expr_inner(emitter, params, ret_ty, err_ty, body);
    emitter.codegen.stable_closure_captures.borrow_mut().pop();
    result
}

fn generate_closure_expr_inner(
    emitter: &mut ExprEmitter<'_, '_>,
    params: &[HirParam],
    ret_ty: Option<TypeId>,
    err_ty: Option<TypeId>,
    body: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.codegen.note_all_narrow_shadows_violated();
    emitter.writer.write("|");
    for (i, param) in params.iter().enumerate() {
        if i > 0 {
            emitter.writer.write(", ");
        }
        emitter
            .writer
            .write(&emitter.codegen.rust_binding_ident(param.def_id, param.name));
        // The source closure may carry an explicit param type (`f32 v ∴ …`);
        // emit it so the bound closure stays inferable when the map body is
        // written ahead of the collection's element type (E0282 otherwise).
        emitter.writer.write(": ");
        emitter.writer.write(&crate::types::type_to_rust(
            emitter.codegen,
            param.ty,
            emitter.types,
        ));
    }
    emitter.writer.write("| ");

    let saved_carried = emitter.codegen.replace_carried_step(None);
    let saved_thread_return = emitter.codegen.replace_thread_return(None);
    let result = write_closure_body_with_err_boundary(emitter, ret_ty, err_ty, body);
    emitter.codegen.replace_thread_return(saved_thread_return);
    emitter.codegen.replace_carried_step(saved_carried);
    result
}

fn closure_body_policy(outer: ExprEmitPolicy, err_ty: Option<TypeId>) -> ExprEmitPolicy {
    // WHY: bare `↦` propagates only to the nearest `⇥`-declaring callable.
    if err_ty.is_some() {
        // A `⇥ E` closure is its own Result boundary: entry posture and any
        // enclosing handler suppression belong to the outer callable and
        // must not silence this channel's `?` / `return Err` paths.
        ExprEmitPolicy::new(true, false, false)
    } else {
        ExprEmitPolicy::new(false, outer.inside_entrypoint, outer.propagation_suppressed)
    }
}

fn write_closure_body_with_err_boundary(
    emitter: &mut ExprEmitter<'_, '_>,
    ret_ty: Option<TypeId>,
    err_ty: Option<TypeId>,
    body: &HirExpression,
) -> Result<(), CodegenError> {
    let previous_err_ty = emitter.codegen.replace_current_err_ty(err_ty);
    let result = if ret_ty
        .is_some_and(|ty| emitter.types.is_ref_view(ty) && emitter.types.is_bounded_buffer(ty))
    {
        let previous_return_ty = emitter.codegen.replace_current_return_ty(ret_ty);
        let result = write_bounded_closure_return(emitter, err_ty, body);
        emitter
            .codegen
            .replace_current_return_ty(previous_return_ty);
        result
    } else if err_ty.is_none() {
        let previous_return_ty = emitter.codegen.replace_current_return_ty(ret_ty);
        let body_policy = closure_body_policy(emitter.policy, err_ty);
        let mut inner =
            ExprEmitter::new(emitter.codegen, emitter.types, emitter.writer, body_policy);
        let expr_result = inner.expr(body);
        emitter
            .codegen
            .replace_current_return_ty(previous_return_ty);
        expr_result
    } else if let HirExpressionKind::Block(block) = &body.kind {
        // Failable block bodies ride the named-function body path: trailing
        // `redde` becomes the tail expression, vacuum bodies close with
        // `Ok(())`, and the tail wraps in `Ok(…)`. One mechanism for
        // `functio … ⇥ E` and closure bodies alike.
        let previous_return_ty = emitter.codegen.replace_current_return_ty(ret_ty);
        let block_result = crate::decl::generate_block(
            emitter.codegen,
            block,
            emitter.types,
            emitter.writer,
            true,
            false,
            true,
            false,
            None,
            &[],
        );
        emitter
            .codegen
            .replace_current_return_ty(previous_return_ty);
        block_result
    } else {
        let previous_return_ty = emitter.codegen.replace_current_return_ty(ret_ty);
        let body_policy = closure_body_policy(emitter.policy, err_ty);
        let mut inner =
            ExprEmitter::new(emitter.codegen, emitter.types, emitter.writer, body_policy);
        // `?` inside the body yields the success value `T`; the closure's
        // value is `Result<T, E>`, so close the channel the same way the
        // named-function tail path does.
        inner.writer.write("Ok(");
        let expr_result = inner.expr(body);
        inner.writer.write(")");
        emitter
            .codegen
            .replace_current_return_ty(previous_return_ty);
        expr_result
    };
    emitter.codegen.replace_current_err_ty(previous_err_ty);
    result
}

/// A bounded result borrows the selected place, including in a concise
/// closure body where there is no explicit return statement to do so.
fn write_bounded_closure_return(
    emitter: &mut ExprEmitter<'_, '_>,
    err_ty: Option<TypeId>,
    body: &HirExpression,
) -> Result<(), CodegenError> {
    let policy = closure_body_policy(emitter.policy, err_ty);
    if let HirExpressionKind::Block(block) = &body.kind {
        emitter.writer.writeln("{");
        let mut result = Ok(());
        emitter.writer.indented(|writer| {
            result = crate::decl::generate_block(
                emitter.codegen,
                block,
                emitter.types,
                writer,
                err_ty.is_some(),
                false,
                true,
                false,
                None,
                &[],
            );
        });
        result?;
        emitter.writer.write("}");
        return Ok(());
    }
    if err_ty.is_some() {
        emitter.writer.write("Ok(");
    }
    crate::stmt::generate_return_value_expr(
        emitter.codegen,
        body,
        emitter.types,
        emitter.writer,
        policy,
    )?;
    if err_ty.is_some() {
        emitter.writer.write(")");
    }
    Ok(())
}

pub(super) fn generate_await_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.expr(expr)?;
    let call_already_awaited = !emitter.policy.promise_value
        && match &expr.kind {
            HirExpressionKind::Call(callee, _, _, _) => {
                matches!(callee.kind, HirExpressionKind::Path(def_id) if emitter.codegen.is_async_def(def_id))
            }
            HirExpressionKind::MethodCall(receiver, method, _, _, _) => {
                // Imported instance methods are awaited using receiver-qualified
                // metadata. Namespace calls use the separate async lookup.
                emitter.codegen.is_awaited_method_call(receiver, *method)
                    || emitter.codegen.is_async_method_call(receiver, *method)
            }
            _ => false,
        };
    if !call_already_awaited {
        emitter.writer.write(".await");
    }
    Ok(())
}
