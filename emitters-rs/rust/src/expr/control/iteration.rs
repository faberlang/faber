//! Loop, iterator, and range expression lowering.
//!
//! Owns `loop`, `while`, `for`, and range-intervallum iteration codegen.
//! Handles typed iteration paths (borrowed array, map keys/values) and
//! tuus cursor / live tuus cursor dispatch.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Axis/index locals match source names.
#![allow(clippy::many_single_char_names)]
use super::super::call::{
    try_emit_tuus_cursor_for_loop, write_handled_loop_label, write_scrinium_from_runtime_frame_var,
};
use super::super::trap_form;
use super::map_size_guard::MapSizeGuard;
use super::{
    CodegenError, DefId, ExprEmitter, HirBlock, HirExpression, HirExpressionKind, HirForMode,
    HirRangeKind, Type, TypeId, TypeTable, type_from_id,
};
use crate::stmt::{counted_list_fill_range_bounds, generate_handled_stmt};
use crate::types::type_to_rust;
use radix_codegen_shared::for_guards::ForGuardView;
use radix_hir::{HirCatch, HirLiteral, HirStatementKind};
use radix_intrinsics::IntrinsicId;
use radix_types::{NumericWidth, Primitive, SemanticMutability};

const RANGE: u32 = 0;

/// Wrap a sequential `thread` lane body in its exit label when it contains `return thread`.
fn with_thread_return_scope(
    emitter: &mut ExprEmitter<'_, '_>,
    block: &HirBlock,
    outer_braces: bool,
    emit: impl FnOnce(&mut ExprEmitter<'_, '_>) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let entered = emitter.codegen.enter_thread_return_body(block);
    let has_label = entered.label.is_some();
    let break_flag = entered.break_flag.clone();
    if let Some(label) = &entered.label {
        if outer_braces {
            emitter.writer.writeln("{");
            emitter.writer.indent();
        }
        if let Some(flag) = &break_flag {
            emitter.writer.writeln(&format!("let mut {flag} = false;"));
        }
        emitter.writer.writeln(&format!("'{label}: {{"));
        emitter.writer.indent();
    }
    let result = emit(emitter);
    if has_label {
        emitter.writer.ensure_line_start();
        emitter.writer.dedent();
        emitter.writer.writeln("}");
        if let Some(flag) = &break_flag {
            emitter.writer.writeln(&format!("if {flag} {{ break; }}"));
        }
        if outer_braces {
            emitter.writer.dedent();
            emitter.writer.write("}");
        }
    }
    emitter.codegen.leave_thread_return_body(entered);
    result
}

/// Emit a plain (unlabeled) loop body. It is the innermost break target, so
/// an inherited handled-loop label must not leak into it.
fn generate_plain_loop_body(
    emitter: &mut ExprEmitter<'_, '_>,
    block: &HirBlock,
) -> Result<(), CodegenError> {
    generate_plain_loop_body_view(emitter, ForGuardView::new(block, 0, None, None, None))
}

fn generate_plain_loop_body_view(
    emitter: &mut ExprEmitter<'_, '_>,
    view: ForGuardView<'_>,
) -> Result<(), CodegenError> {
    let saved = emitter.policy.loop_break_label;
    emitter.policy = emitter.policy.with_loop_break_label(None);
    let result = (|| {
        let bases = super::super::range_index_proof::push_view_read_bases(emitter, view)?;
        let result = with_thread_return_scope(emitter, view.body, true, |emitter| {
            super::super::block::generate_for_guard_view_with_emitter(emitter, view)
        });
        if bases {
            super::super::range_index_proof::pop_body_read_bases(emitter);
        }
        result
    })();
    emitter.policy = emitter.policy.with_loop_break_label(saved);
    result
}

pub(in crate::expr) fn enclosing_return_needs_divergent_tail(
    emitter: &ExprEmitter<'_, '_>,
) -> bool {
    emitter.codegen.current_return_ty().is_some_and(|ty| {
        !matches!(
            type_from_id(ty, emitter.types),
            Type::Primitive(Primitive::Void | Primitive::None)
        )
    })
}

pub(in crate::expr) fn generate_for_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    loop_expr: &HirExpression,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    let HirExpressionKind::For {
        mode,
        coordinates,
        binding,
        mutable,
        filum,
        iter,
        guard_prelude_len,
        guard,
        filter,
        body,
        ..
    } = &loop_expr.kind
    else {
        return Err(CodegenError::not_yet(
            "iteration emitter requires an itera expression".to_owned(),
            Vec::new(),
        ));
    };
    let mode = *mode;
    let binding = *binding;
    let mutable_binder = *mutable;
    let thread_lane = filum.is_some();
    let view = ForGuardView::new(
        body,
        *guard_prelude_len,
        guard.as_ref(),
        filter.as_deref(),
        loop_expr.ty,
    );
    let proven_list = list_length_range_proof(emitter, mode, iter, view, catch);
    if let Some(list) = proven_list {
        emitter.codegen.push_range_list_index_binding(list, binding);
    }
    let binder_interval = range_binder_interval(emitter, mode, iter, binding, mutable_binder);
    if let Some(interval) = binder_interval {
        emitter
            .codegen
            .push_range_binder_interval(binding, interval);
    }
    let range_fact =
        super::super::range_index_proof::range_fact(emitter, mode, iter, binding, mutable_binder);
    if let Some(fact) = range_fact {
        emitter.codegen.push_range_index_fact(fact);
    }
    let saved_thread_return =
        thread_lane.then(|| emitter.codegen.prepare_thread_return_body(view, catch));
    let result = generate_for_expr_with_emitter_inner(
        emitter,
        loop_expr,
        mode,
        coordinates,
        binding,
        mutable_binder,
        thread_lane,
        iter,
        view,
        catch,
    );
    if let Some(saved) = saved_thread_return {
        emitter.codegen.replace_thread_return(saved);
    }
    if range_fact.is_some() {
        emitter.codegen.pop_range_index_fact();
    }
    if binder_interval.is_some() {
        emitter.codegen.pop_range_binder_interval();
    }
    if proven_list.is_some() {
        emitter.codegen.pop_range_list_index_binding();
    }
    result
}

fn generate_for_expr_with_emitter_inner(
    emitter: &mut ExprEmitter<'_, '_>,
    loop_expr: &HirExpression,
    mode: HirForMode,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binding: DefId,
    mutable_binder: bool,
    thread_lane: bool,
    iter: &HirExpression,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    if thread_lane && emitter.codegen.current_kernel() {
        if let Some(block) = view.as_unguarded_block() {
            if super::tensor_loop_access::try_emit_kernel_lane_loop(
                emitter,
                mode,
                coordinates,
                binding,
                thread_lane,
                iter,
                block,
                catch,
            )? {
                return Ok(());
            }
            // The pool admits one input and output; scoped dense lane sets also
            // support multiple tensors, with a checked fallback on runtime decline.
            if super::tensor_loop_access::try_emit_kernel_plain_lane_loop(
                emitter,
                mode,
                coordinates,
                binding,
                thread_lane,
                iter,
                block,
                catch,
            )? {
                return Ok(());
            }
            if super::tensor_loop_access::try_emit_loop_access(
                emitter,
                mode,
                coordinates,
                binding,
                thread_lane,
                iter,
                block,
                catch,
            )? {
                return Ok(());
            }
        } else if view.guard.is_none()
            && view.filter.is_some()
            && matches!(mode, HirForMode::From)
            && catch.is_none()
            && matches!(
                iter_source_type(iter, emitter.types),
                Some(Type::Tensor(_, _))
            )
        {
            // Filter-only tensor lane loops can still match the tensor access planners.
            let materialized = view.materialize();
            let block = materialized.as_ref();
            if super::tensor_loop_access::try_emit_kernel_lane_loop(
                emitter,
                mode,
                coordinates,
                binding,
                thread_lane,
                iter,
                block,
                catch,
            )? || super::tensor_loop_access::try_emit_kernel_plain_lane_loop(
                emitter,
                mode,
                coordinates,
                binding,
                thread_lane,
                iter,
                block,
                catch,
            )? || super::tensor_loop_access::try_emit_loop_access(
                emitter,
                mode,
                coordinates,
                binding,
                thread_lane,
                iter,
                block,
                catch,
            )? {
                return Ok(());
            }
        }
        // The sequential coordinate fallback preserves view shifts and edge
        // semantics through checked indices when the dense forms decline.
        if try_emit_coordinate_for_loop_view(
            emitter,
            mode,
            coordinates,
            binding,
            thread_lane,
            iter,
            view,
            catch,
        )? {
            return Ok(());
        }
    }
    // Non-kernel `thread lane` loops consult the host worker pool before the
    // sequential fallback. Only the planner-admitted, positively proved
    // non-trapping scalar list copy launches (`try_emit_host_lane_pool_copy`);
    // every other lane body keeps the ordinary sequential walk, as does a
    // refused alias or bounds proof inside the lowering itself.
    if thread_lane
        && !emitter.codegen.current_kernel()
        && try_emit_host_lane_pool_copy(emitter, loop_expr, catch)?
    {
        return Ok(());
    }
    if let Some(block) = view.as_unguarded_block() {
        // Rank-three and higher proven ranges take the plain-slice linear form;
        // rank two keeps its admitted per-row slice form below.
        if super::tensor_loop_access::try_emit_plain_range_access(
            emitter,
            mode,
            coordinates,
            binding,
            thread_lane,
            iter,
            block,
            catch,
        )? {
            return Ok(());
        }
        if super::tensor_loop_access::try_emit_nested_range_access(
            emitter,
            mode,
            coordinates,
            binding,
            thread_lane,
            iter,
            block,
            catch,
        )? {
            return Ok(());
        }
    }
    generate_for_expr_without_nested_access_view(
        emitter,
        mode,
        coordinates,
        binding,
        mutable_binder,
        thread_lane,
        iter,
        view,
        catch,
    )
}

/// Lower one host `thread` lane list-copy to the persistent worker pool.
///
/// The shared planner (`host_lane_copy_plan`) proves only the narrow,
/// non-trapping copy body; it deliberately does not prove storage
/// disjointness or destination bounds. This lowering adds both proofs and
/// keeps the ordinary sequential walk as the fallback of an `if` guard, so a
/// short destination still takes the original prefix-stores-then-trap walk
/// and every refusal keeps today's behavior. A `cape`-handled loop keeps the
/// sequential path: the copy cannot trap, but the handler's emission shape
/// stays with the loop it guards.
fn try_emit_host_lane_pool_copy(
    emitter: &mut ExprEmitter<'_, '_>,
    loop_expr: &HirExpression,
    catch: Option<&HirCatch>,
) -> Result<bool, CodegenError> {
    if catch.is_some() {
        return Ok(false);
    }
    let Some(plan) = radix_codegen_shared::host_lane::host_lane_copy_plan(
        loop_expr,
        emitter.types,
        emitter.codegen.interner(),
    ) else {
        return Ok(false);
    };
    let source_root = emitter.codegen.alias_bind_root(plan.copy.source);
    let destination_root = emitter.codegen.alias_bind_root(plan.copy.destination);
    if source_root == destination_root
        && !emitter
            .codegen
            .alias_bind_has_projected_source(plan.copy.source)
        && !emitter
            .codegen
            .alias_bind_has_projected_source(plan.copy.destination)
        && emitter.codegen.shared_capture(source_root).is_none()
        && emitter.codegen.shared_capture(plan.copy.source).is_none()
        && emitter
            .codegen
            .shared_capture(plan.copy.destination)
            .is_none()
        && !emitter.codegen.is_rebound_alias_cell(source_root)
        && !emitter.codegen.is_rebound_alias_cell(plan.copy.source)
        && !emitter.codegen.is_rebound_alias_cell(plan.copy.destination)
    {
        // An iterator over the list holds an immutable borrow across the body;
        // a same-root store needs a short-lived read instead. This remains a
        // sequential lane walk and preserves the read-before-write order.
        let root = emitter.codegen.resolve_def(source_root);
        emitter.writer.write("{ let __host_lanes = (");
        emitter.writer.write(root);
        emitter.writer.write(
            ").len(); for __host_lane in 0..__host_lanes { let __host_value = faber::trap::some((",
        );
        emitter.writer.write(root);
        emitter
            .writer
            .write(").get(__host_lane).cloned(), faber::Trap::ListaIndex); *faber::trap::some((");
        emitter.writer.write(root);
        emitter
            .writer
            .write(").get_mut(__host_lane), faber::Trap::ListaIndex) = __host_value; } }");
        return Ok(true);
    }
    if !host_copy_roots_disjoint(emitter, plan.copy.source, plan.copy.destination) {
        return Ok(false);
    }
    let source = emitter.codegen.resolve_def(plan.copy.source);
    let destination = emitter.codegen.resolve_def(plan.copy.destination);
    let workers = emitter.codegen.host_worker_count_expr();
    // WHY the guard runs before dispatch: `run_host` asserts
    // `lanes == output.len()` and a dispatched chunk panic cannot undo stores
    // other lanes already made. The copy body is trap-free (planner), the
    // reads are in bounds by lane construction, and the destination-length
    // guard below makes the writes in bounds too, so no lane can trap once
    // dispatched; a short destination never dispatches and keeps the
    // sequential prefix stores and first bounds trap.
    emitter.writer.write("{ let __host_src = &(");
    emitter.writer.write(source);
    emitter
        .writer
        .write("[..]); let __host_lanes = __host_src.len(); if __host_lanes <= (");
    emitter.writer.write(destination);
    emitter.writer.write(").len() { let __host_workers = ");
    emitter.writer.write(&workers);
    emitter
        .writer
        .write("; faber::lane_launch::run_host(__host_lanes, __host_workers, ");
    emitter.writer.write(&plan.min_parallel_lanes.to_string());
    emitter.writer.write("usize, &mut (");
    emitter.writer.write(destination);
    emitter.writer.write(")[..__host_lanes], |__host_range, __host_chunk| { for (__host_lane, __host_slot) in __host_range.zip(__host_chunk.iter_mut()) { *__host_slot = faber::trap::some(__host_src.get(__host_lane).cloned(), faber::Trap::ListaIndex); } }); } else { ");
    // The sequential walk is the `else` arm: evaluate it through the ordinary
    // emission chain so refusals and short destinations keep today's code.
    let HirExpressionKind::For {
        mode,
        coordinates,
        binding,
        mutable,
        iter,
        body,
        ..
    } = &loop_expr.kind
    else {
        return Err(CodegenError::not_yet(
            "host lane copy lowering requires an itera expression".to_owned(),
            Vec::new(),
        ));
    };
    generate_for_expr_without_nested_access(
        emitter,
        *mode,
        coordinates,
        *binding,
        *mutable,
        true,
        iter,
        body,
        catch,
    )?;
    emitter.writer.write("} }");
    Ok(true)
}

/// Positive storage-disjointness proof for one host lane copy candidate.
///
/// Distinct binding identities are not yet disjoint storage: a bind may alias
/// its source place (MU-1), a projected alias cannot be identified by root,
/// and a shared cell (closure capture or rebound alias class) is not a plain
/// slice-addressable binding. Every unproved case refuses the launch.
fn host_copy_roots_disjoint(
    emitter: &ExprEmitter<'_, '_>,
    source: DefId,
    destination: DefId,
) -> bool {
    if source == destination {
        return false;
    }
    // Separate parameter identities alone do not prove that callers supplied
    // independent storage. Keep those copies on the sequential path.
    if emitter.codegen.binding_param_mode(source).is_some()
        || emitter.codegen.binding_param_mode(destination).is_some()
    {
        return false;
    }
    // Alias carriers can be emitted through their owners or as borrows. Keep
    // them on the ordinary path unless both bindings are plain roots.
    if emitter.codegen.alias_bind_root(source) != source
        || emitter.codegen.alias_bind_root(destination) != destination
    {
        return false;
    }
    if emitter.codegen.alias_bind_has_projected_source(source)
        || emitter.codegen.alias_bind_has_projected_source(destination)
    {
        return false;
    }
    if emitter.codegen.shared_capture(source).is_some()
        || emitter.codegen.shared_capture(destination).is_some()
    {
        return false;
    }
    if emitter.codegen.is_rebound_alias_cell(source)
        || emitter.codegen.is_rebound_alias_cell(destination)
    {
        return false;
    }
    emitter.codegen.resolve_def(source) != emitter.codegen.resolve_def(destination)
}

fn list_length_range_proof(
    emitter: &ExprEmitter<'_, '_>,
    mode: HirForMode,
    iter: &HirExpression,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Option<DefId> {
    if mode != HirForMode::Range {
        return None;
    }
    let HirExpressionKind::Range {
        start,
        end,
        step,
        kind: HirRangeKind::Exclusive,
        ..
    } = &iter.kind
    else {
        return None;
    };
    if !matches!(start.kind, HirExpressionKind::Literal(HirLiteral::Int(0)))
        || step.as_deref().is_some_and(|step| {
            !matches!(step.kind, HirExpressionKind::Literal(HirLiteral::Int(1)))
        })
    {
        return None;
    }
    let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &end.kind else {
        return None;
    };
    let method_name = emitter.codegen.resolve_symbol(*method);
    let is_length = IntrinsicId::from_canonical_key(method_name) == Some(IntrinsicId::Length)
        || method_name == "length";
    if !args.is_empty() || !is_length || !is_list_type(receiver, emitter.types) {
        return None;
    }
    let HirExpressionKind::Path(list) = receiver.kind else {
        return None;
    };
    let mut safety = ListLengthBodySafety {
        codegen: emitter.codegen,
        list_root: emitter.codegen.alias_bind_root(list),
        safe: true,
    };
    view.visit_with(&mut safety);
    if let Some(catch) = catch {
        radix_hir::visit::HirVisitor::visit_block(&mut safety, &catch.body);
    }
    safety.safe.then_some(list)
}

/// The interval a plain `itera ab` range walk may bind, or `None` when the
/// fact does not apply: not a range, a mutable binder, a non-trapping-int slot,
/// or a hull that does not exist. A range product installs one of these per
/// member before its walks.
fn range_binder_interval(
    emitter: &ExprEmitter<'_, '_>,
    mode: HirForMode,
    iter: &HirExpression,
    binding: DefId,
    mutable_binder: bool,
) -> Option<super::super::exact_int_range::Interval> {
    if mode != HirForMode::Range {
        return None;
    }
    let HirExpressionKind::Range {
        start, end, kind, ..
    } = &iter.kind
    else {
        return None;
    };
    range_bounds_interval(emitter, start, end, *kind, binding, mutable_binder)
}

fn range_bounds_interval(
    emitter: &ExprEmitter<'_, '_>,
    start: &HirExpression,
    end: &HirExpression,
    kind: HirRangeKind,
    binding: DefId,
    mutable_binder: bool,
) -> Option<super::super::exact_int_range::Interval> {
    if mutable_binder || emitter.codegen.local_requires_mutable_binding(binding) {
        return None;
    }
    let slot = emitter
        .codegen
        .binding_type(binding)
        .and_then(|ty| super::super::exact_int_range::trapping_slot_interval(ty, emitter.types))?;
    let (carrier_lo, carrier_hi) = NumericWidth::I64.integer_range()?;
    let whole_carrier = super::super::exact_int_range::Interval {
        lo: carrier_lo,
        hi: carrier_hi,
    };
    super::super::exact_int::with_prove_env(emitter.codegen, |env| {
        let start = super::super::exact_int_range::prove_with(Some(env), start, emitter.types)
            .map_or(whole_carrier, |proof| proof.interval);
        let end = super::super::exact_int_range::prove_with(Some(env), end, emitter.types)
            .map_or(whole_carrier, |proof| proof.interval);
        super::super::exact_int_range::range_binder_hull(start, end, kind).map(|hull| {
            // The Path arm intersects with the binder's own slot; keep the
            // nonempty check here so an empty slot fact is never installed.
            super::super::exact_int_range::Interval {
                lo: hull.lo.max(slot.lo),
                hi: hull.hi.min(slot.hi),
            }
        })
    })
    .filter(|interval| interval.lo <= interval.hi)
}

fn is_list_type(expression: &HirExpression, types: &TypeTable) -> bool {
    let Some(type_id) = expression.ty else {
        return false;
    };
    let (_, payload) = types.peel_access_marker(type_id);
    is_list_payload(payload, types)
}

fn is_list_payload(type_id: TypeId, types: &TypeTable) -> bool {
    match type_from_id(type_id, types) {
        Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } => true,
        Type::Alias(_, inner) | Type::Ref(_, inner) => is_list_payload(inner, types),
        _ => false,
    }
}

struct ListLengthBodySafety<'a, 'cg> {
    codegen: &'a crate::module::RustCodegen<'cg>,
    list_root: DefId,
    safe: bool,
}

fn place_root(codegen: &crate::module::RustCodegen<'_>, place: &HirExpression) -> Option<DefId> {
    match &place.kind {
        HirExpressionKind::Path(def_id) => Some(codegen.alias_bind_root(*def_id)),
        HirExpressionKind::Field(object, _)
        | HirExpressionKind::Index(object, _)
        | HirExpressionKind::Deref(object)
        | HirExpressionKind::NonNull(object, _) => place_root(codegen, object),
        _ => None,
    }
}
impl ListLengthBodySafety<'_, '_> {
    fn writes_list(&self, place: &HirExpression) -> bool {
        place_root(self.codegen, place) == Some(self.list_root)
    }
}

impl radix_hir::visit::HirVisitor for ListLengthBodySafety<'_, '_> {
    fn visit_expr(&mut self, expression: &HirExpression) {
        if !self.safe {
            return;
        }
        match &expression.kind {
            // Unknown calls may mutate the list through a shared alias. Reject
            // all calls rather than relying on local receiver spelling.
            HirExpressionKind::Call(..)
            | HirExpressionKind::MethodCall(..)
            | HirExpressionKind::Closure(..) => self.safe = false,
            HirExpressionKind::Assign(place, _) if self.writes_list(place) => self.safe = false,
            HirExpressionKind::ConversionAssign { target, .. }
            | HirExpressionKind::CopyInto { target, .. }
            | HirExpressionKind::SinkInto { sink: target, .. }
                if self.writes_list(target) =>
            {
                self.safe = false;
            }
            _ => {}
        }
        if self.safe {
            radix_hir::visit::walk_expr(self, expression);
        }
    }

    fn visit_stmt(&mut self, statement: &radix_hir::HirStatement) {
        if !self.safe {
            return;
        }
        if let HirStatementKind::IncDec(inc_dec) = &statement.kind
            && self.writes_list(&inc_dec.target)
        {
            self.safe = false;
        }
        if self.safe {
            radix_hir::visit::walk_stmt(self, statement);
        }
    }
}

pub(super) fn generate_for_expr_without_nested_access(
    emitter: &mut ExprEmitter<'_, '_>,
    mode: HirForMode,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binding: DefId,
    mutable_binder: bool,
    thread_lane: bool,
    iter: &HirExpression,
    block: &HirBlock,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    generate_for_expr_without_nested_access_view(
        emitter,
        mode,
        coordinates,
        binding,
        mutable_binder,
        thread_lane,
        iter,
        ForGuardView::new(block, 0, None, None, None),
        catch,
    )
}

fn generate_for_expr_without_nested_access_view(
    emitter: &mut ExprEmitter<'_, '_>,
    mode: HirForMode,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binding: DefId,
    mutable_binder: bool,
    thread_lane: bool,
    iter: &HirExpression,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    if mode == HirForMode::Range
        && let HirExpressionKind::Range {
            start, end, step, ..
        } = &iter.kind
        && let Some(direction) = radix_hir::unbounded_range_direction(end)
    {
        return emit_unbounded_range_for_loop(
            emitter,
            binding,
            mutable_binder,
            iter,
            start,
            step.as_deref(),
            direction,
            view,
            catch,
        );
    }
    if let Some(block) = view.as_unguarded_block() {
        if super::tensor_loop_access::try_emit_loop_access(
            emitter,
            mode,
            coordinates,
            binding,
            thread_lane,
            iter,
            block,
            catch,
        )? {
            return Ok(());
        }
    } else if view.guard.is_none()
        && view.filter.is_some()
        && thread_lane
        && matches!(mode, HirForMode::From)
        && catch.is_none()
        && matches!(
            iter_source_type(iter, emitter.types),
            Some(Type::Tensor(_, _))
        )
    {
        let materialized = view.materialize();
        if super::tensor_loop_access::try_emit_loop_access(
            emitter,
            mode,
            coordinates,
            binding,
            thread_lane,
            iter,
            materialized.as_ref(),
            catch,
        )? {
            return Ok(());
        }
    }
    if try_emit_coordinate_for_loop_view(
        emitter,
        mode,
        coordinates,
        binding,
        thread_lane,
        iter,
        view,
        catch,
    )? {
        return Ok(());
    }
    // Tuus cursor expressions also have Type::Cursor, so consume their
    // provenance before the generic cursor iteration arm materializes them.
    if try_emit_tuus_cursor_for_loop(emitter, mode, binding, iter, view, catch)? {
        return Ok(());
    }
    if try_emit_bound_live_tuus_cursor_for_loop(emitter, mode, binding, iter, view, catch)? {
        return Ok(());
    }
    if try_emit_typed_for_loop(
        emitter,
        mode,
        coordinates,
        binding,
        mutable_binder,
        thread_lane,
        iter,
        view,
        catch,
    )? {
        return Ok(());
    }
    if let Some(block) = view.as_unguarded_block()
        && let (Some(reservation), Some(lists)) = (
            emitter.counted_list_reservation,
            emitter.counted_list_fill.clone(),
        )
        && try_emit_counted_list_fill(
            emitter,
            mode,
            binding,
            iter,
            block,
            catch,
            reservation,
            &lists,
        )?
    {
        return Ok(());
    }

    // Cape-attached loops label the header so a body `rumpe` breaks the loop
    // itself (see HANDLED_LOOP_LABEL).
    let loop_label = write_handled_loop_label(emitter, catch);
    emitter
        .writer
        .write(for_binder_prefix(emitter.codegen, binding));
    emitter.writer.write(emitter.codegen.resolve_def(binding));
    emitter.writer.write(" in ");
    let reservation = emitter.counted_list_reservation;
    let integer_range_source =
        matches!(mode, HirForMode::Range) && matches!(iter.kind, HirExpressionKind::Range { .. });
    generate_for_iter_source_with_emitter(emitter, mode, iter, reservation)?;
    // Convert the selected walk carrier to the binder's declared Rust type.
    if integer_range_source {
        if range_uses_wide_carrier(emitter, iter) {
            write_wide_range_binder_iterator_conversion(emitter, binding, Some(iter));
        } else {
            write_range_binder_iterator_conversion(emitter, binding);
        }
    }
    emitter.writer.write(" ");
    generate_braced_loop_body_view_with_cape(emitter, view, catch, loop_label)
}

pub(in crate::expr) fn threaded_lockstep() -> CodegenError {
    CodegenError::not_yet(
        "Rust lockstep iteration cannot carry a thread lane",
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "rust_lockstep_thread_lane",
        )],
    )
}

/// Lowering wraps `dum`/`itera` `cape` as `Handled` around the loop. Peel that
/// so the handler guards the body, not condition/iterable evaluation.
pub(in crate::expr) fn try_generate_handled_loop_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    body: &HirBlock,
    catch: &HirCatch,
) -> Result<bool, CodegenError> {
    match handled_loop_payload(body) {
        Some(HandledLoop::ThreadedLockstep) => Err(threaded_lockstep()),
        Some(HandledLoop::Itera(loop_expr)) => {
            generate_for_expr_with_emitter(emitter, loop_expr, Some(catch))?;
            Ok(true)
        }
        Some(HandledLoop::Lockstep {
            sources,
            coordinates,
            bindings,
            guard_prelude_len,
            guard,
            filter,
            loop_ty,
            loop_body,
        }) => {
            let guarded = ForGuardView::new(loop_body, guard_prelude_len, guard, filter, loop_ty);
            generate_lockstep_for_expr_with_emitter(
                emitter,
                sources,
                coordinates,
                bindings,
                guarded,
                Some(catch),
            )?;
            Ok(true)
        }
        None => Ok(false),
    }
}

enum HandledLoop<'a> {
    ThreadedLockstep,
    Lockstep {
        sources: &'a [HirExpression],
        coordinates: &'a [(DefId, radix_lexer::Symbol)],
        bindings: &'a [(DefId, radix_lexer::Symbol)],
        guard_prelude_len: usize,
        guard: Option<&'a radix_hir::HirLoopGuard>,
        filter: Option<&'a HirExpression>,
        loop_ty: Option<TypeId>,
        loop_body: &'a HirBlock,
    },
    Itera(&'a HirExpression),
}

fn handled_loop_payload(body: &HirBlock) -> Option<HandledLoop<'_>> {
    let body = super::super::handled_effective_body(body);
    let loop_expr = match body.statements.as_slice() {
        [] => body.expr.as_deref()?,
        [stmt] if body.expr.is_none() => match &stmt.kind {
            HirStatementKind::Expr(expr) => expr,
            _ => return None,
        },
        _ => return None,
    };
    match &loop_expr.kind {
        HirExpressionKind::ForLockstep {
            thread: Some(_), ..
        } => Some(HandledLoop::ThreadedLockstep),
        HirExpressionKind::ForLockstep {
            sources,
            coordinates,
            bindings,
            guard_prelude_len,
            guard,
            filter,
            body,
            ..
        } => Some(HandledLoop::Lockstep {
            sources,
            coordinates,
            bindings,
            guard_prelude_len: *guard_prelude_len,
            guard: guard.as_ref(),
            filter: filter.as_deref(),
            loop_ty: loop_expr.ty,
            loop_body: body,
        }),
        HirExpressionKind::For { .. } => Some(HandledLoop::Itera(loop_expr)),
        _ => None,
    }
}

fn generate_braced_loop_body_with_cape(
    emitter: &mut ExprEmitter<'_, '_>,
    block: &HirBlock,
    catch: Option<&HirCatch>,
    loop_label: Option<&'static str>,
) -> Result<(), CodegenError> {
    generate_braced_loop_body_view_with_cape(
        emitter,
        ForGuardView::new(block, 0, None, None, None),
        catch,
        loop_label,
    )
}

fn generate_braced_loop_body_view_with_cape(
    emitter: &mut ExprEmitter<'_, '_>,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
    loop_label: Option<&'static str>,
) -> Result<(), CodegenError> {
    let Some(catch) = catch else {
        return generate_plain_loop_body_view(emitter, view);
    };
    generate_handled_loop_body_block_view_with_emitter(emitter, view, catch, loop_label)
}

fn generate_handled_loop_body_block_view_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    view: ForGuardView<'_>,
    catch: &HirCatch,
    loop_label: Option<&'static str>,
) -> Result<(), CodegenError> {
    let codegen = emitter.codegen;
    let types = emitter.types;
    let policy = emitter.policy.with_loop_break_label(loop_label);
    let mut result = Ok(());

    emitter.writer.writeln("{");
    emitter.writer.indented(|writer| {
        let mut inner_emitter = ExprEmitter::new(codegen, types, writer, policy);
        result = with_thread_return_scope(&mut inner_emitter, view.body, false, |inner_emitter| {
            let res = super::super::generate_handled_loop_guard_view_with_emitter(
                inner_emitter,
                view,
                catch,
            );
            if res.is_ok() {
                // A loop body expects a unit tail: the handled match result is
                // dropped here, so terminate it as a statement (E0308 otherwise).
                inner_emitter.writer.writeln(";");
            }
            res
        });
    });
    result?;
    emitter.writer.write("}");
    Ok(())
}

fn generate_loop_body_view_with_cape(
    emitter: &mut ExprEmitter<'_, '_>,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
    loop_label: Option<&'static str>,
) -> Result<(), CodegenError> {
    let Some(catch) = catch else {
        return generate_plain_loop_body_view(emitter, view);
    };
    let saved = emitter.policy.loop_break_label;
    emitter.policy = emitter.policy.with_loop_break_label(loop_label);
    let result = with_thread_return_scope(emitter, view.body, false, |emitter| {
        super::super::generate_handled_loop_guard_view_with_emitter(emitter, view, catch)
    });
    emitter.policy = emitter.policy.with_loop_break_label(saved);
    result?;
    emitter.writer.newline();
    Ok(())
}

fn try_emit_bound_live_tuus_cursor_for_loop(
    emitter: &mut ExprEmitter<'_, '_>,
    mode: HirForMode,
    binding: DefId,
    iter: &HirExpression,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Result<bool, CodegenError> {
    if !matches!(mode, HirForMode::From) {
        return Ok(false);
    }
    let HirExpressionKind::Path(cursor_def) = &iter.kind else {
        return Ok(false);
    };
    let Some(payload_ty) = emitter
        .codegen
        .live_tuus_cursor_payload(*cursor_def)
        .or_else(|| {
            emitter
                .codegen
                .live_tuus_cursor_payload_by_generated_name(*cursor_def)
        })
    else {
        return Ok(false);
    };
    let frame_prefix = if emitter.codegen.emitting_nested_module() {
        "super::"
    } else {
        ""
    };
    let binding_name = emitter.codegen.resolve_def(binding);
    let cursor_name = emitter.codegen.resolve_def(*cursor_def);
    let loop_label = write_handled_loop_label(emitter, catch);
    emitter.writer.write("for runtime_frame in ");
    emitter.writer.write(cursor_name);
    emitter.writer.writeln(" {");
    emitter.writer.write("let ");
    emitter.writer.write(binding_name);
    emitter.writer.write(" = ");
    write_scrinium_from_runtime_frame_var(emitter, frame_prefix, "runtime_frame", payload_ty)?;
    emitter.writer.writeln(";");
    generate_loop_body_view_after_scope_lets(emitter, view, catch, loop_label, &[binding_name])?;
    emitter.writer.writeln("}");
    Ok(true)
}

/// Write a loop body that follows `let`s already written in the loop's own
/// braces. A plain body with no tail value, label scope or `perge` routing
/// joins that scope when its top-level declarations shadow none of
/// `scope_names`; every other body keeps its block.
pub(in crate::expr) fn generate_loop_body_view_after_scope_lets(
    emitter: &mut ExprEmitter<'_, '_>,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
    loop_label: Option<&'static str>,
    scope_names: &[&str],
) -> Result<(), CodegenError> {
    if catch.is_none() && view_joins_loop_scope(emitter.codegen, view, scope_names) {
        generate_loop_body_view_statements(emitter, view)
    } else {
        generate_loop_body_view_with_cape(emitter, view, catch, loop_label)
    }
}

fn view_joins_loop_scope(
    codegen: &crate::RustCodegen<'_>,
    view: ForGuardView<'_>,
    scope_names: &[&str],
) -> bool {
    if let Some(block) = view.as_unguarded_block() {
        return block.expr.is_none()
            && block.breakable.is_none()
            && codegen.perge_routes().wrapper(block).is_none()
            && !codegen.is_carried_step_target(block.span)
            && !codegen.is_thread_return_labeled_target(block)
            && block.statements.iter().all(|stmt| match &stmt.kind {
                HirStatementKind::Local(local) => {
                    let name = codegen.resolve_def(local.def_id);
                    !scope_names.contains(&name) && name != "runtime_frame"
                }
                _ => true,
            });
    }
    (view.filter.is_some() || view.tail_expr.is_none())
        && !codegen.is_carried_step_target(view.body.span)
        && !codegen.is_thread_return_labeled_target(view.body)
        && view.prelude.iter().all(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) => {
                let name = codegen.resolve_def(local.def_id);
                !scope_names.contains(&name) && name != "runtime_frame"
            }
            _ => true,
        })
        && (view.filter.is_some()
            || view.tail_statements.iter().all(|stmt| match &stmt.kind {
                HirStatementKind::Local(local) => {
                    let name = codegen.resolve_def(local.def_id);
                    !scope_names.contains(&name) && name != "runtime_frame"
                }
                _ => true,
            }))
}

/// Write a loop body's statements without a block of their own.
fn generate_loop_body_view_statements(
    emitter: &mut ExprEmitter<'_, '_>,
    view: ForGuardView<'_>,
) -> Result<(), CodegenError> {
    let entered = emitter.codegen.enter_ordinary_loop_body();
    let result = if let Some(block) = view.as_unguarded_block() {
        let codegen = emitter.codegen;
        let types = emitter.types;
        let policy = emitter.policy.with_loop_break_label(None);
        let facts = crate::stmt::LocalUseFacts::collect(&block.statements, None, types);
        let mut inner = Ok(());
        for stmt in &block.statements {
            inner = crate::stmt::generate_stmt_with_policy_and_hygiene(
                codegen,
                stmt,
                types,
                emitter.writer,
                policy,
                &facts,
            );
            if inner.is_err() {
                break;
            }
        }
        inner
    } else {
        super::super::block::generate_for_guard_view_statements(emitter, view)
    };
    emitter.codegen.leave_ordinary_loop_body(entered);
    result
}

pub(super) fn try_emit_coordinate_for_loop(
    emitter: &mut ExprEmitter<'_, '_>,
    mode: HirForMode,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binding: DefId,
    thread_lane: bool,
    iter: &HirExpression,
    block: &HirBlock,
    catch: Option<&HirCatch>,
) -> Result<bool, CodegenError> {
    try_emit_coordinate_for_loop_view(
        emitter,
        mode,
        coordinates,
        binding,
        thread_lane,
        iter,
        ForGuardView::new(block, 0, None, None, None),
        catch,
    )
}

fn try_emit_coordinate_for_loop_view(
    emitter: &mut ExprEmitter<'_, '_>,
    mode: HirForMode,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binding: DefId,
    thread_lane: bool,
    iter: &HirExpression,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Result<bool, CodegenError> {
    if !matches!(mode, HirForMode::From) || coordinates.is_empty() {
        return Ok(false);
    }
    let iter_ty = iter_source_type(iter, emitter.types);
    match iter_ty {
        Some(Type::Array(_)) => {
            emit_list_apud_walk(emitter, coordinates, binding, iter, view, catch)?;
            return Ok(true);
        }
        Some(Type::Map(_, _)) => {
            emit_tabula_apud_walk(emitter, coordinates, binding, iter, view, catch)?;
            return Ok(true);
        }
        _ => {}
    }
    if let Some(Type::Tensor(_, shape)) = iter_ty {
        return try_emit_tensor_coordinate_walk(
            emitter,
            coordinates,
            binding,
            iter,
            shape,
            thread_lane,
            view,
            catch,
        );
    }
    let Some(Type::Matrix(_, shape)) = iter_ty else {
        return Ok(false);
    };
    let Some((rows, columns)) = crate::matrix_shape::literal_matrix_shape(shape, emitter.types)
    else {
        return Err(CodegenError {
            message: "Rust matrix coordinate iteration requires a literal shape".to_owned(),
            args: Vec::new(),
        });
    };
    let [row, column] = coordinates else {
        return Err(CodegenError {
            message: "Rust matrix coordinate iteration requires two coordinates".to_owned(),
            args: Vec::new(),
        });
    };
    let matrix = emitter.codegen.temp_name('t', iter.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&matrix);
    emitter.writer.write(" = ");
    write_held_shaped_iter(emitter, iter, thread_lane)?;
    emitter.writer.write("for ");
    emitter.writer.write(emitter.codegen.resolve_def(row.0));
    emitter.writer.write(" in 0");
    emitter.writer.write(coordinate_carrier(emitter, row.0));
    emitter.writer.write("..");
    emitter.writer.write(&rows.to_string());
    emitter.writer.write(" { ");
    let loop_label = write_handled_loop_label(emitter, catch);
    emitter.writer.write("for ");
    emitter.writer.write(emitter.codegen.resolve_def(column.0));
    emitter.writer.write(" in 0");
    emitter.writer.write(coordinate_carrier(emitter, column.0));
    emitter.writer.write("..");
    emitter.writer.write(&columns.to_string());
    emitter.writer.write(" { let ");
    emitter.writer.write(emitter.codegen.resolve_def(binding));
    emitter.writer.write(" = ");
    emitter.writer.write(&matrix);
    emitter.writer.write("[(");
    emitter.writer.write(emitter.codegen.resolve_def(row.0));
    emitter.writer.write(" as usize)][(");
    emitter.writer.write(emitter.codegen.resolve_def(column.0));
    emitter.writer.write(" as usize)].clone(); ");
    generate_loop_body_view_with_cape(emitter, view, catch, loop_label)?;
    emitter.writer.write(" } } }");
    Ok(true)
}

/// Hold the shaped source once, cloning thread lanes and borrowing otherwise.
fn write_held_shaped_iter(
    emitter: &mut ExprEmitter<'_, '_>,
    iter: &HirExpression,
    thread_lane: bool,
) -> Result<(), CodegenError> {
    emitter.writer.write(if thread_lane { "(" } else { "&(" });
    emitter.generate_narrowed_use(iter)?;
    emitter
        .writer
        .write(if thread_lane { ").clone(); " } else { "); " });
    Ok(())
}

/// Rust carrier selected by type checking for a coordinate binding. Missing
/// use-site facts retain the historical host `i64` carrier.
pub(super) fn coordinate_carrier(emitter: &ExprEmitter<'_, '_>, coordinate: DefId) -> &'static str {
    emitter
        .codegen
        .binding_type(coordinate)
        .and_then(|ty| {
            radix_types::numeric_width::numerus_integer_width(
                emitter.types,
                emitter.types.peel_access_marker(ty).1,
            )
        })
        .map_or("i64", radix_types::NumericWidth::rust_type)
}

pub(super) fn coordinate_i64_expression(
    emitter: &ExprEmitter<'_, '_>,
    coordinate: DefId,
) -> String {
    let name = emitter.codegen.resolve_def(coordinate);
    if coordinate_carrier(emitter, coordinate) == "i64" {
        name.to_owned()
    } else {
        format!("({name} as i64)")
    }
}

/// `itera ex xs apud [i] fixum x` (D3.1): enumerate a `Vec` — `i` is the
/// `i64` position that `xs[i]` reads back, `x` a clone of that element.
fn emit_list_apud_walk(
    emitter: &mut ExprEmitter<'_, '_>,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binding: DefId,
    iter: &HirExpression,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    let [(index, _)] = coordinates else {
        return Err(CodegenError {
            message: "Rust lista apud iteration requires one coordinate".to_owned(),
            args: Vec::new(),
        });
    };
    let position = emitter.codegen.temp_name('t', iter.id.0);
    let item = emitter.codegen.temp_name('i', binding.0);
    let loop_label = write_handled_loop_label(emitter, catch);
    emitter.writer.write("for (");
    emitter.writer.write(&position);
    emitter.writer.write(", ");
    emitter.writer.write(&item);
    emitter.writer.write(") in (&(");
    emitter.generate_narrowed_use(iter)?;
    emitter.writer.write(")).iter().enumerate() { let ");
    emitter.writer.write(emitter.codegen.resolve_def(*index));
    emitter.writer.write(" = ");
    emitter.writer.write(&position);
    emitter.writer.write(" as i64; ");
    emitter
        .writer
        .write(binder_let_prefix(emitter.codegen, binding));
    emitter.writer.write(emitter.codegen.resolve_def(binding));
    emitter.writer.write(" = ");
    emitter.writer.write(&item);
    emitter.writer.write(".clone(); ");
    generate_loop_body_view_with_cape(emitter, view, catch, loop_label)?;
    emitter.writer.write(" }");
    Ok(())
}

/// `itera ex m apud [k] fixum v` (D3.1) and the rank-N composite-key form
/// `apud [k1, k2]` (D3.3): walk a cloned entry snapshot, so the body may
/// write the map, and destructure an `iuncta` key into its part names.
/// Order is unspecified (D19.2).
fn emit_tabula_apud_walk(
    emitter: &mut ExprEmitter<'_, '_>,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binding: DefId,
    iter: &HirExpression,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    let key = emitter.codegen.temp_name('t', iter.id.0);
    let item = emitter.codegen.temp_name('i', binding.0);
    let guard = MapSizeGuard::detect_in_view(emitter, iter, view);
    let loop_label = if let Some(guard) = &guard {
        guard.write_open(emitter, iter)?;
        None
    } else {
        let label = write_handled_loop_label(emitter, catch);
        emitter.writer.write("for (");
        emitter.writer.write(&key);
        emitter.writer.write(", ");
        emitter.writer.write(&item);
        emitter.writer.write(") in ");
        label
    };
    emitter.generate_narrowed_use(iter)?;
    emitter
        .writer
        .write(".iter().map(|(k, v)| (k.clone(), v.clone())).collect::<Vec<_>>()");
    let loop_label = if let Some(guard) = &guard {
        MapSizeGuard::write_snapshot_end(emitter);
        let label = write_handled_loop_label(emitter, catch);
        guard.write_step_head(emitter, iter, &format!("({key}, {item})"))?;
        emitter.writer.write("let ");
        label
    } else {
        emitter.writer.write(" { let ");
        loop_label
    };
    let single_tuple_key = matches!(
        iter_source_type(iter, emitter.types),
        Some(Type::Map(key_ty, _))
            if matches!(type_from_id(key_ty, emitter.types), Type::Tuple(parts) if parts.len() == 1)
    );
    if let [(name, _)] = coordinates
        && !single_tuple_key
    {
        emitter.writer.write(emitter.codegen.resolve_def(*name));
    } else {
        emitter.writer.write("(");
        for (position, (part, _)) in coordinates.iter().enumerate() {
            if position > 0 {
                emitter.writer.write(", ");
            }
            emitter.writer.write(emitter.codegen.resolve_def(*part));
        }
        if coordinates.len() == 1 {
            emitter.writer.write(",");
        }
        emitter.writer.write(")");
    }
    emitter.writer.write(" = ");
    emitter.writer.write(&key);
    emitter.writer.write("; ");
    emitter
        .writer
        .write(binder_let_prefix(emitter.codegen, binding));
    emitter.writer.write(emitter.codegen.resolve_def(binding));
    emitter.writer.write(" = ");
    emitter.writer.write(&item);
    emitter.writer.write("; ");
    generate_loop_body_view_with_cape(emitter, view, catch, loop_label)?;
    if guard.is_some() {
        MapSizeGuard::write_close(emitter);
    } else {
        emitter.writer.write(" }");
    }
    Ok(())
}

/// Coordinate `apud [i, j, …]` walk over a tensor of static rank (the MIR
/// shaped arm): one nested index loop per axis, first-bound coordinate
/// outermost, element read through the runtime `index_get` (the loop's own bounds prove
/// the coordinates, so no checked `accipe` and no `expect` ladder) with the
/// live coordinate list. A literal axis folds into the loop bound; any other
/// axis reads its bound from the carrier's `magnitudines()` once, before the
/// loops. A shape without static rank or a coordinate/axis mismatch decline
/// (`Ok(false)`) so the caller keeps its baseline behavior.
fn try_emit_tensor_coordinate_walk(
    emitter: &mut ExprEmitter<'_, '_>,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binding: DefId,
    iter: &HirExpression,
    shape: radix_types::IndexId,
    thread_lane: bool,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Result<bool, CodegenError> {
    let Some(axes) = index_axes(shape, emitter.types) else {
        return Ok(false);
    };
    if axes.is_empty() || axes.len() != coordinates.len() {
        return Ok(false);
    }
    let tensor = emitter.codegen.temp_name('t', iter.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&tensor);
    emitter.writer.write(" = ");
    // A lane body may write the same tensor, so it holds a cloned handle.
    write_held_shaped_iter(emitter, iter, thread_lane)?;
    let extents = emitter.codegen.temp_name('d', iter.id.0);
    if axes.iter().any(Option::is_none) {
        emitter.writer.write("let ");
        emitter.writer.write(&extents);
        emitter.writer.write(" = ");
        emitter.writer.write(&tensor);
        emitter.writer.write(".magnitudines(); ");
    }
    let mut loop_label = None;
    for (axis, ((coordinate, _), dim)) in coordinates.iter().zip(&axes).enumerate() {
        if axis + 1 == coordinates.len() {
            loop_label = write_handled_loop_label(emitter, catch);
        }
        let carrier = coordinate_carrier(emitter, *coordinate);
        emitter.writer.write("for ");
        emitter
            .writer
            .write(emitter.codegen.resolve_def(*coordinate));
        emitter.writer.write(" in 0");
        emitter.writer.write(carrier);
        emitter.writer.write("..");
        match dim {
            Some(literal) => emitter.writer.write(&literal.to_string()),
            None => {
                if carrier == "i64" {
                    emitter.writer.write(&format!("{extents}[{axis}]"));
                } else {
                    emitter
                        .writer
                        .write(&format!("({extents}[{axis}] as {carrier})"));
                }
            }
        }
        emitter.writer.write(" { ");
    }
    emitter.writer.write("let ");
    emitter.writer.write(emitter.codegen.resolve_def(binding));
    emitter.writer.write(" = ");
    emitter.writer.write(&tensor);
    emitter.writer.write(".index_get(&[");
    for (position, (coordinate, _)) in coordinates.iter().enumerate() {
        if position > 0 {
            emitter.writer.write(", ");
        }
        emitter
            .writer
            .write(&coordinate_i64_expression(emitter, *coordinate));
    }
    emitter.writer.write("]); ");
    generate_loop_body_view_with_cape(emitter, view, catch, loop_label)?;
    for _ in coordinates {
        emitter.writer.write(" }");
    }
    emitter.writer.write(" }");
    Ok(true)
}

fn try_emit_typed_for_loop(
    emitter: &mut ExprEmitter<'_, '_>,
    mode: HirForMode,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binding: DefId,
    mutable_binder: bool,
    thread_lane: bool,
    iter: &HirExpression,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Result<bool, CodegenError> {
    let iter_ty = iter_source_type(iter, emitter.types);
    if matches!(mode, HirForMode::From)
        && let HirExpressionKind::Call(callee, ..) = &iter.kind
        && let HirExpressionKind::Path(callee_def) = callee.kind
        && emitter.codegen.is_sync_generator_def(callee_def)
    {
        // The producer call itself constructs a cursor. A failable producer's
        // error is observed only by pulling that cursor, so propagation and
        // abort handling live in the consumer loop below.
        if emitter.codegen.function_err_ty(callee_def).is_some()
            && emitter.codegen.is_failable_def(callee_def)
        {
            generate_failable_sync_generator_for_expr_with_emitter(
                emitter, binding, iter, view, catch,
            )?;
            return Ok(true);
        }
        // Pull the generator lazily: one resume per loop step, so an early
        // `rumpe` abandons the suspended producer.
        let previous = emitter
            .codegen
            .replace_lazy_generator_callee(Some(callee.id));
        let result = generate_borrowed_array_for_expr_with_emitter(
            emitter,
            binding,
            iter,
            view,
            ArrayWalk::Owned,
            false,
            catch,
        );
        emitter.codegen.replace_lazy_generator_callee(previous);
        result?;
        return Ok(true);
    }
    match (mode, iter_ty) {
        (HirForMode::From, Some(Type::Cursor(_))) => {
            generate_borrowed_array_for_expr_with_emitter(
                emitter,
                binding,
                iter,
                view,
                ArrayWalk::Owned,
                false,
                catch,
            )?;
            Ok(true)
        }
        (HirForMode::From, Some(Type::AsyncCursor(_, _))) => {
            generate_async_cursor_for_expr_with_emitter(emitter, binding, iter, view, catch)?;
            Ok(true)
        }
        (HirForMode::From, Some(Type::Array(_) | Type::RangedArray { .. })) => {
            generate_borrowed_array_for_expr_with_emitter(
                emitter,
                binding,
                iter,
                view,
                ArrayWalk::Slice,
                mutable_binder,
                catch,
            )?;
            Ok(true)
        }
        (
            HirForMode::From,
            Some(
                Type::BoundedArray { .. }
                | Type::Queue(_)
                | Type::BoundedQueue { .. }
                | Type::Stack(_)
                | Type::BoundedStack { .. },
            ),
        ) => {
            generate_borrowed_array_for_expr_with_emitter(
                emitter,
                binding,
                iter,
                view,
                ArrayWalk::Lista,
                mutable_binder,
                catch,
            )?;
            Ok(true)
        }
        (
            HirForMode::From,
            Some(
                Type::BoundedBytes { .. } | Type::BoundedAscii { .. } | Type::BoundedString { .. },
            ),
        ) => {
            generate_scalar_buffer_for_expr_with_emitter(emitter, binding, iter, view, catch)?;
            Ok(true)
        }
        (HirForMode::From, Some(Type::Tensor(_, _))) if coordinates.is_empty() => {
            generate_flat_tensor_for_expr_view_with_emitter(
                emitter,
                binding,
                thread_lane,
                iter,
                view,
                catch,
            )?;
            Ok(true)
        }
        (HirForMode::From, Some(Type::Map(_, _))) => {
            generate_map_for_expr_with_emitter(emitter, binding, iter, view, "values", catch)?;
            Ok(true)
        }
        (HirForMode::From, Some(Type::Set(_))) => {
            let loop_label = write_handled_loop_label(emitter, catch);
            emitter
                .writer
                .write(for_binder_prefix(emitter.codegen, binding));
            emitter.writer.write(emitter.codegen.resolve_def(binding));
            emitter.writer.write(" in (");
            emitter.generate_narrowed_use(iter)?;
            emitter.writer.write(").iter().cloned() ");
            generate_braced_loop_body_view_with_cape(emitter, view, catch, loop_label)?;
            Ok(true)
        }
        (HirForMode::Range, Some(Type::Range(..)))
            if !matches!(iter.kind, HirExpressionKind::Range { .. }) =>
        {
            // A stored `intervallum<T>` value walks in materialized order
            // through the runtime's own iterator (`ambula`), the same walk
            // the literal `lo‥hi` / `lo…hi` forms emit.
            let loop_label = write_handled_loop_label(emitter, catch);
            emitter
                .writer
                .write(for_binder_prefix(emitter.codegen, binding));
            emitter.writer.write(emitter.codegen.resolve_def(binding));
            emitter.writer.write(" in ");
            emitter.generate_narrowed_use(iter)?;
            emitter.writer.write(".ambula() ");
            generate_braced_loop_body_view_with_cape(emitter, view, catch, loop_label)?;
            Ok(true)
        }
        (
            HirForMode::Ref,
            Some(Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }),
        ) => {
            generate_array_index_for_expr_with_emitter(emitter, binding, iter, view, catch)?;
            Ok(true)
        }
        (HirForMode::Ref, Some(Type::Map(_, _))) => {
            generate_map_for_expr_with_emitter(emitter, binding, iter, view, "keys", catch)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

// Emit the contents after a loop has bound its item. The statement policy is
// supplied separately: some callers install a handled-loop label only on the
// expression emitter, while statements retain their enclosing policy.
fn emit_iteration_body(
    emitter: &mut ExprEmitter<'_, '_>,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
    statement_policy: crate::expr::ExprEmitPolicy,
    result: &mut Result<(), CodegenError>,
) {
    let inner_result = with_thread_return_scope(emitter, view.body, false, |emitter| {
        if let Some(catch) = catch {
            *result =
                super::super::generate_handled_loop_guard_view_with_emitter(emitter, view, catch);
            if result.is_ok() {
                emitter.writer.newline();
            }
            return Ok(());
        }
        let carried = emitter.codegen.enter_carried_body(view.body.span);
        if let Some(next_label) = &carried.next_label {
            emitter.writer.writeln(&format!("'{next_label}: {{"));
            emitter.writer.indent();
        }
        if let Some(block) = view.as_unguarded_block() {
            for stmt in &block.statements {
                if result.is_err() {
                    break;
                }
                *result = generate_handled_stmt(
                    emitter.codegen,
                    stmt,
                    emitter.types,
                    emitter.writer,
                    statement_policy,
                );
            }
            if result.is_ok()
                && let Some(expr) = &block.expr
            {
                *result = emitter.expr(expr);
            }
        } else {
            let saved = emitter.policy;
            emitter.policy = statement_policy;
            *result = super::super::block::generate_for_guard_view_inner(emitter, view, None);
            emitter.policy = saved;
        }
        if carried.next_label.is_some() {
            emitter.writer.ensure_line_start();
            emitter.writer.dedent();
            emitter.writer.writeln("}");
        }
        emitter.codegen.leave_carried_body(carried);
        Ok(())
    });
    if result.is_ok() {
        *result = inner_result;
    }
}

fn generate_failable_sync_generator_for_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    binding: DefId,
    iter: &HirExpression,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    let cursor = emitter.codegen.temp_name('w', binding.0);
    let step = emitter.codegen.temp_name('y', binding.0);
    let item = emitter.codegen.temp_name('i', binding.0);
    let codegen = emitter.codegen;
    let types = emitter.types;
    let policy = emitter.policy;
    let mut result = Ok(());
    emitter.writer.writeln("{");
    emitter.writer.indented(|writer| {
        let mut inner = ExprEmitter::new(codegen, types, writer, policy);
        inner.writer.write("let mut ");
        inner.writer.write(&cursor);
        inner.writer.write(" = ");
        let previous = codegen.replace_lazy_generator_callee(Some(iter.id));
        result = inner.expr(iter);
        codegen.replace_lazy_generator_callee(previous);
        if result.is_err() {
            return;
        }
        inner.writer.writeln(";");
        let loop_label = write_handled_loop_label(&mut inner, catch);
        inner.writer.writeln("loop {");
        inner.writer.indented(|writer| {
            let mut loop_emitter = ExprEmitter::new(
                codegen,
                types,
                writer,
                policy.with_loop_break_label(loop_label),
            );
            loop_emitter.writer.write("let ");
            loop_emitter.writer.write(&step);
            loop_emitter.writer.write(" = ");
            if let Some(catch) = catch {
                loop_emitter.writer.write("match ");
                loop_emitter.writer.write(&cursor);
                loop_emitter.writer.writeln(".try_next() {");
                loop_emitter.writer.indented(|writer| {
                    writer.writeln("Ok(step) => step,");
                    writer.write("Err(");
                    writer.write(radix_codegen_shared::hygiene::FAC_ERR);
                    writer.write(") => ");
                    if result.is_ok() {
                        result = super::write_handled_catch_block(
                            &mut ExprEmitter::new(codegen, types, writer, policy),
                            catch,
                            true,
                            false,
                            false,
                            None,
                        );
                    }
                    writer.writeln(",");
                });
                loop_emitter.writer.writeln("};");
            } else if policy.permits_question_mark() {
                loop_emitter.writer.write(&cursor);
                loop_emitter.writer.writeln(".try_next()?;");
            } else {
                loop_emitter.writer.write(&trap_form::fail_result_open());
                loop_emitter.writer.write(&cursor);
                loop_emitter.writer.writeln(".try_next());");
            }
            loop_emitter.writer.write("let Some(");
            loop_emitter.writer.write(&item);
            loop_emitter.writer.write(") = ");
            loop_emitter.writer.write(&step);
            loop_emitter.writer.writeln(" else { break; };");
            loop_emitter
                .writer
                .write(binder_let_prefix(codegen, binding));
            loop_emitter.writer.write(codegen.resolve_def(binding));
            loop_emitter.writer.write(" = ");
            loop_emitter.writer.write(&item);
            loop_emitter.writer.writeln(";");
            emit_iteration_body(&mut loop_emitter, view, catch, policy, &mut result);
        });
        inner.writer.writeln("}");
    });
    result?;
    emitter.writer.write("}");
    Ok(())
}

/// The `⇥` payload type of an async generator call (`AsyncCursor<T, E>`),
/// which an untyped `catch e` binding takes when the cursor fails.
fn async_cursor_error_type(iter: &HirExpression, types: &TypeTable) -> Option<TypeId> {
    let ty = iter.ty.map(|ty| types.peel_access_marker(ty).1)?;
    match types.get(ty) {
        Type::AsyncCursor(_, error) => Some(*error),
        _ => None,
    }
}

fn generate_async_cursor_for_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    binding: DefId,
    iter: &HirExpression,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    let cursor = emitter.codegen.temp_name('w', binding.0);
    let step = emitter.codegen.temp_name('y', binding.0);
    let item = emitter.codegen.temp_name('i', binding.0);
    emitter.writer.writeln("{");
    let mut block_result = Ok(());
    let codegen = emitter.codegen;
    let types = emitter.types;
    let policy = emitter.policy.with_loop_break_label(None);
    emitter.writer.indented(|writer| {
        let mut inner_emitter = ExprEmitter::new(codegen, types, writer, policy);
        inner_emitter.writer.write("let mut ");
        inner_emitter.writer.write(&cursor);
        inner_emitter.writer.write(" = ");
        if let Err(err) = inner_emitter.expr(iter) {
            block_result = Err(err);
            return;
        }
        inner_emitter.writer.writeln(";");
        let loop_label = write_handled_loop_label(&mut inner_emitter, catch);
        inner_emitter.writer.writeln("loop {");
        inner_emitter.writer.indented(|writer| {
            let mut loop_emitter = ExprEmitter::new(
                codegen,
                types,
                writer,
                policy.with_loop_break_label(loop_label),
            );
            loop_emitter.writer.write("let ");
            loop_emitter.writer.write(&step);
            loop_emitter.writer.write(" = ");
            if catch.is_none() && policy.permits_question_mark() {
                loop_emitter.writer.write(&cursor);
                loop_emitter.writer.write(".next().await?");
            } else {
                loop_emitter.writer.write("match ");
                loop_emitter.writer.write(&cursor);
                loop_emitter.writer.writeln(".next().await {");
                loop_emitter.writer.indented(|writer| {
                    writer.writeln("Ok(step) => step,");
                    // The cursor's terminal error leaves through the loop's
                    // handler with its payload bound, exactly as the
                    // synchronous `try_next` loop does; a bare `fail` would
                    // drop the thrown value and abort the run.
                    if let Some(catch) = catch {
                        writer.write("Err(");
                        writer.write(radix_codegen_shared::hygiene::FAC_ERR);
                        writer.write(") => ");
                        if block_result.is_ok() {
                            block_result = super::write_handled_catch_block(
                                &mut ExprEmitter::new(codegen, types, writer, policy),
                                catch,
                                true,
                                false,
                                false,
                                async_cursor_error_type(iter, types),
                            );
                        }
                        writer.writeln(",");
                    } else {
                        writer.writeln(&format!(
                            "Err(_) => {}\"async cursor failed\"),",
                            trap_form::fail_open()
                        ));
                    }
                });
                loop_emitter.writer.write("}");
            }
            if block_result.is_err() {
                return;
            }
            loop_emitter.writer.writeln(";");
            loop_emitter.writer.write("let Some(");
            loop_emitter.writer.write(&item);
            loop_emitter.writer.write(") = ");
            loop_emitter.writer.write(&step);
            loop_emitter.writer.writeln(" else { break; };");
            loop_emitter
                .writer
                .write(binder_let_prefix(codegen, binding));
            loop_emitter.writer.write(codegen.resolve_def(binding));
            loop_emitter.writer.write(" = ");
            loop_emitter.writer.write(&item);
            loop_emitter.writer.writeln(";");
            emit_iteration_body(&mut loop_emitter, view, catch, policy, &mut block_result);
        });
        inner_emitter.writer.writeln("}");
    });
    block_result?;
    emitter.writer.write("}");
    Ok(())
}

fn try_emit_counted_list_fill(
    emitter: &mut ExprEmitter<'_, '_>,
    mode: HirForMode,
    binding: DefId,
    iter: &HirExpression,
    block: &HirBlock,
    catch: Option<&HirCatch>,
    reservation: (DefId, radix_lexer::Symbol, u32),
    lists: &[(DefId, radix_lexer::Symbol)],
) -> Result<bool, CodegenError> {
    if mode != HirForMode::Range {
        return Ok(false);
    }
    let Some((start, end)) = counted_list_fill_range_bounds(iter) else {
        return Ok(false);
    };
    // The bulk-fill path uses an i64 walker. Wide bounds must use the exact
    // iterator and its reservation rather than narrowing before the walk.
    if range_bounds_use_wide_carrier(emitter, start, end, None) {
        return Ok(false);
    }
    if block.expr.is_some() || lists.len() != block.statements.len() || block.statements.is_empty()
    {
        return Ok(false);
    }
    let mut fill_values: Vec<(DefId, radix_lexer::Symbol, &HirExpression)> =
        Vec::with_capacity(lists.len());
    for append_stmt in &block.statements {
        let HirStatementKind::Expr(append) = &append_stmt.kind else {
            return Ok(false);
        };
        let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &append.kind else {
            return Ok(false);
        };
        let HirExpressionKind::Path(def) = receiver.kind else {
            return Ok(false);
        };
        let Some((_, name)) = lists.iter().find(|(list_def, _)| *list_def == def) else {
            return Ok(false);
        };
        if IntrinsicId::from_canonical_key(emitter.codegen.resolve_symbol(*method))
            != Some(IntrinsicId::Append)
            || args.len() != 1
            || !matches!(
                args[0].expr.kind,
                HirExpressionKind::Literal(_) | HirExpressionKind::Path(_)
            )
            || fill_values.iter().any(|(prior, _, _)| *prior == def)
        {
            return Ok(false);
        }
        fill_values.push((def, *name, &args[0].expr));
    }
    let (_, _, key) = reservation;
    let count = emitter.codegen.temp_name('r', key);
    let end_name = emitter.codegen.temp_name('e', RANGE);
    emitter.writer.write("{ ");
    write_range_extent_lets_with_emitter(
        emitter,
        RANGE,
        start,
        end,
        None,
        false,
        HirRangeKind::Exclusive,
    )?;
    emitter.writer.write("; if let Ok(");
    emitter.writer.write(&count);
    emitter.writer.write(") = usize::try_from(");
    emitter.writer.write(&format!("{end_name}.max(0)"));
    emitter.writer.write(") { if ");
    emitter.writer.write(&count);
    emitter.writer.write(" == 0 { ");

    for (def, name) in lists {
        emitter
            .writer
            .write(&emitter.codegen.rust_binding_ident(*def, *name));
        emitter.writer.write(" = Vec::new(); ");
    }
    emitter.writer.write("} else { ");
    for (def, name, value) in fill_values {
        emitter
            .writer
            .write(&emitter.codegen.rust_binding_ident(def, name));
        emitter.writer.write(" = vec![");
        emitter.expr_unwrapped(value)?;
        emitter.writer.write("; ");
        emitter.writer.write(&count);
        emitter.writer.write("]; ");
    }
    emitter.writer.write("} } else { ");

    // On a target whose usize is narrower than i64, keep the original lazy
    // walk if its absolute count cannot be represented.
    let loop_label = write_handled_loop_label(emitter, catch);
    if let Some(label) = loop_label {
        emitter.writer.write(label);
    }
    emitter
        .writer
        .write(for_binder_prefix(emitter.codegen, binding));
    emitter.writer.write(emitter.codegen.resolve_def(binding));
    emitter.writer.write(" in { ");
    write_range_walker_tail_with_emitter(emitter, RANGE, HirRangeKind::Exclusive);
    emitter.writer.write(" } ");
    generate_braced_loop_body_with_cape(emitter, block, catch, loop_label)?;
    emitter.writer.write(" } }");
    Ok(true)
}

fn generate_for_iter_source_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    mode: HirForMode,
    iter: &HirExpression,
    reservation: Option<(DefId, radix_lexer::Symbol, u32)>,
) -> Result<(), CodegenError> {
    if matches!(mode, HirForMode::Range)
        && let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            descending,
            ..
        } = &iter.kind
    {
        return generate_range_iter_expr_with_emitter(
            emitter,
            start,
            end,
            step.as_deref(),
            *kind,
            *descending,
            reservation,
        );
    }

    // Rust `String` / `faber::Ascii` are not iterators. Plain `ex` text
    // iteration binds `littera` (D10.1): one Rust `char` per Unicode scalar,
    // the same snapshot walk as `s.cursor()`, with no non-ASCII trap.
    if matches!(mode, HirForMode::From) {
        let iter_ty = iter.ty.map(|ty| type_from_id(ty, emitter.types));
        let iter_ty = match iter_ty {
            Some(Type::Ref(_, inner))
                if matches!(
                    type_from_id(inner, emitter.types),
                    Type::Primitive(Primitive::String | Primitive::Ascii)
                ) =>
            {
                Some(type_from_id(inner, emitter.types))
            }
            other => other,
        };
        match iter_ty {
            Some(Type::Primitive(kind @ (Primitive::String | Primitive::Ascii))) => {
                let ascii = matches!(kind, Primitive::Ascii);
                emitter.writer.write("(");
                emitter.generate_narrowed_use(iter)?;
                emitter.writer.write(if ascii {
                    ").as_bytes().iter().map(|b| char::from(*b)).collect::<Vec<char>>()"
                } else {
                    ").chars().collect::<Vec<char>>()"
                });
                return Ok(());
            }
            // A bare Rust enum type is not a value; walk its declared members.
            Some(Type::Enum(def)) if matches!(iter.kind, HirExpressionKind::Path(path_def) if path_def == def) =>
            {
                return generate_order_member_iter_expr_with_emitter(emitter, def);
            }
            _ => {}
        }
    }

    emitter.generate_narrowed_use(iter)
}

/// The `ex` walk over an ordo's members: one by-value array of the unit
/// variant paths in declaration order, so discriminants never reorder the
/// walk (corpus/reference/concept/ordo-iteration-order/ordo-iteration-order.fab). A variant that carries
/// fields is not a member worth iterating, and a Rust enum without a local
/// declaration cannot be enumerated here — both refuse by name rather than
/// silently emitting the bare type.
fn generate_order_member_iter_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    def: DefId,
) -> Result<(), CodegenError> {
    let refusal = || {
        CodegenError::not_yet(
            "ordo iteration over this enum is not supported on the rust target".to_owned(),
            Vec::new(),
        )
    };
    let Some(enum_item) = emitter.codegen.enum_item(def) else {
        return Err(refusal());
    };
    if !enum_item.commune_fields.is_empty()
        || enum_item.variants.is_empty()
        || enum_item
            .variants
            .iter()
            .any(|variant| !variant.fields.is_empty())
    {
        return Err(refusal());
    }
    let path = emitter.codegen.rust_type_path_for_def(def);
    // `HirEnum.variants` keeps declaration order; `enum_variant_infos` sorts
    // by name and must not be used here.
    emitter.writer.write("[");
    for (index, variant) in enum_item.variants.iter().enumerate() {
        if index > 0 {
            emitter.writer.write(", ");
        }
        emitter.writer.write(&path);
        emitter.writer.write("::");
        emitter
            .writer
            .write(emitter.codegen.resolve_def(variant.def_id));
    }
    emitter.writer.write("]");
    Ok(())
}

fn generate_array_index_for_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    binding: DefId,
    iter: &HirExpression,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    let loop_label = write_handled_loop_label(emitter, catch);
    emitter.writer.write("for ");
    emitter.writer.write(emitter.codegen.resolve_def(binding));
    emitter.writer.write(" in 0..((");
    emitter.generate_narrowed_use(iter)?;
    emitter.writer.write(").len() as i64) ");
    generate_braced_loop_body_view_with_cape(emitter, view, catch, loop_label)
}

/// Walk ranges and collections only after their lengths agree.
pub(in crate::expr) fn generate_lockstep_for_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    sources: &[HirExpression],
    coordinates: &[(DefId, radix_lexer::Symbol)],
    bindings: &[(DefId, radix_lexer::Symbol)],
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    if sources.len() != bindings.len() || sources.len() < 2 || coordinates.len() > 1 {
        return Err(CodegenError::not_yet(
            "malformed lockstep walk".to_owned(),
            Vec::new(),
        ));
    }
    let ranges = sources
        .iter()
        .filter(|source| matches!(source.kind, HirExpressionKind::Range { .. }))
        .count();
    if ranges > 0 && ranges < sources.len() {
        return generate_mixed_lockstep(emitter, sources, coordinates, bindings, view, catch);
    }
    if ranges == sources.len() {
        return generate_range_lockstep(emitter, sources, coordinates, bindings, view, catch);
    }
    if sources.iter().any(|source| {
        matches!(source.kind, HirExpressionKind::Range { .. })
            || source.ty.is_some_and(|mut ty| {
                loop {
                    match emitter.types.get(ty) {
                        Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                        Type::Range(..) => break true,
                        _ => break false,
                    }
                }
            })
    }) {
        return Err(CodegenError::not_yet(
            "range source in lockstep walk".to_owned(),
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "rust_lockstep_range_source",
            )],
        ));
    }
    let seed = bindings.first().map_or(0, |(def_id, _)| def_id.0);
    let length_var = emitter.codegen.temp_name('w', seed);
    let index_var = coordinates.first().map_or_else(
        || emitter.codegen.temp_name('i', seed),
        |(def_id, _)| emitter.codegen.resolve_def(*def_id).to_owned(),
    );
    emitter.writer.writeln("{");
    let mut block_result = Ok(());
    let codegen = emitter.codegen;
    let types = emitter.types;
    let policy = emitter.policy.with_loop_break_label(None);
    let tensor_rank = |source: &HirExpression| -> Option<(TypeId, Option<usize>)> {
        match iter_source_type(source, types) {
            Some(Type::Tensor(element, shape)) => {
                Some((element, index_axes(shape, types).map(|axes| axes.len())))
            }
            _ => None,
        }
    };
    emitter.writer.indented(|writer| {
        let mut inner_emitter = ExprEmitter::new(codegen, types, writer, policy);
        // Hold each source once before checking lengths or entering the walk.
        let held: Vec<_> = sources
            .iter()
            .enumerate()
            .map(|(index, source)| (format!("{length_var}_source{index}"), tensor_rank(source)))
            .collect();
        for (source, (name, _)) in sources.iter().zip(&held) {
            inner_emitter.writer.write(&format!("let {name} = ("));
            if let Err(err) = inner_emitter.generate_narrowed_use(source) {
                block_result = Err(err);
                return;
            }
            inner_emitter.writer.writeln(").clone();");
        }
        inner_emitter
            .writer
            .write(&format!("let {length_var} = {}", held[0].0));
        if held[0].1.is_some() {
            inner_emitter.writer.writeln(".longitudo() as usize;");
        } else {
            inner_emitter.writer.writeln(".len();");
        }
        for (name, rank) in held.iter().skip(1) {
            inner_emitter.writer.write(&trap_form::require_open());
            inner_emitter.writer.write(name);
            if rank.is_some() {
                inner_emitter.writer.write(".longitudo() as usize == ");
            } else {
                inner_emitter.writer.write(".len() == ");
            }
            inner_emitter.writer.write(&length_var);
            inner_emitter.writer.writeln(&format!(
                ", {});",
                trap_form::kind(trap_form::TrapKind::Lockstep)
            ));
        }
        let loop_label = write_handled_loop_label(&mut inner_emitter, catch);
        inner_emitter.writer.write("for ");
        inner_emitter.writer.write(&index_var);
        inner_emitter.writer.write(" in 0..(");
        inner_emitter.writer.write(&length_var);
        inner_emitter.writer.writeln(" as i64) {");
        inner_emitter.writer.indented(|writer| {
            let mut loop_emitter = ExprEmitter::new(
                codegen,
                types,
                writer,
                policy.with_loop_break_label(loop_label),
            );
            for ((binding, _), (name, rank)) in bindings.iter().zip(&held) {
                loop_emitter
                    .writer
                    .write(binder_let_prefix(loop_emitter.codegen, *binding));
                loop_emitter
                    .writer
                    .write(loop_emitter.codegen.resolve_def(*binding));
                loop_emitter.writer.write(" = ");
                match *rank {
                    Some((_, Some(1))) => {
                        loop_emitter.writer.write("(");
                        loop_emitter.writer.write(name);
                        loop_emitter.writer.write(").index_get(&[");
                        loop_emitter.writer.write(&index_var);
                        loop_emitter.writer.writeln("]);");
                    }
                    Some((element, _)) => {
                        loop_emitter.writer.write(&trap_form::ok_open());
                        loop_emitter.writer.write("(");
                        loop_emitter.writer.write(name);
                        let planata = crate::types::packed_planata(element, types);
                        loop_emitter.writer.write(&format!(
                            "){planata}{}[(",
                            trap_form::ok_close(trap_form::TrapKind::Lockstep)
                        ));
                        loop_emitter.writer.write(&index_var);
                        loop_emitter.writer.writeln(") as usize].clone();");
                    }
                    None => {
                        loop_emitter.writer.write(&trap_form::some_open());
                        loop_emitter.writer.write("(");
                        loop_emitter.writer.write(name);
                        loop_emitter.writer.write(").get((");
                        loop_emitter.writer.write(&index_var);
                        loop_emitter.writer.writeln(&format!(
                            ") as usize).cloned(){};",
                            trap_form::some_close(trap_form::TrapKind::ListIndex)
                        ));
                    }
                }
            }
            emit_iteration_body(&mut loop_emitter, view, catch, policy, &mut block_result);
        });
        inner_emitter.writer.writeln("}");
    });
    block_result?;
    emitter.writer.writeln("}");
    Ok(())
}

/// Hold mixed list and written range sources in source order before comparing extents.
fn generate_mixed_lockstep(
    emitter: &mut ExprEmitter<'_, '_>,
    sources: &[HirExpression],
    coordinates: &[(DefId, radix_lexer::Symbol)],
    bindings: &[(DefId, radix_lexer::Symbol)],
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    // Reject unsupported carriers before writing any output.
    let Some(list_index) = sources
        .iter()
        .position(|source| !matches!(source.kind, HirExpressionKind::Range { .. }))
    else {
        return Err(CodegenError::not_yet(
            "mixed lockstep requires a list".to_owned(),
            Vec::new(),
        ));
    };
    for source in sources {
        if !matches!(source.kind, HirExpressionKind::Range { .. })
            && !matches!(
                iter_source_type(source, emitter.types),
                Some(Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. })
            )
        {
            return Err(CodegenError::not_yet(
                "mixed lockstep requires written ranges and lists".to_owned(),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "rust_mixed_lockstep_source",
                )],
            ));
        }
    }
    emitter.writer.writeln("{");
    emitter.writer.indent();
    for (source, (binding, _)) in sources.iter().zip(bindings) {
        let seed = binding.0;
        if let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            descending,
            ..
        } = &source.kind
        {
            write_wide_range_extent_lets(
                emitter,
                seed,
                start,
                end,
                step.as_deref(),
                *descending,
                *kind,
            )?;
            emitter.writer.writeln(";");
            let s = emitter.codegen.temp_name('s', seed);
            let e = emitter.codegen.temp_name('e', seed);
            let d = emitter.codegen.temp_name('d', seed);
            let len = emitter.codegen.temp_name('w', seed);
            let inclusive = *descending || *kind == HirRangeKind::Inclusive;
            write_wide_lockstep_length(emitter, &len, &s, &e, &d, inclusive);
        } else {
            let held = emitter.codegen.temp_name('v', seed);
            let len = emitter.codegen.temp_name('w', seed);
            emitter.writer.write(&format!("let {held} = ("));
            emitter.generate_narrowed_use(source)?;
            emitter.writer.writeln(&format!(
                ").clone(); let {len} = faber::Magnus::from_u128({held}.len() as u128);"
            ));
        }
    }
    let length = emitter.codegen.temp_name('w', bindings[0].0.0);
    for (binding, _) in bindings.iter().skip(1) {
        let member = emitter.codegen.temp_name('w', binding.0);
        emitter.writer.writeln(&format!(
            "{};",
            trap_form::require(
                &format!("{length} == {member}"),
                trap_form::TrapKind::Lockstep
            )
        ));
    }
    let index = emitter.codegen.temp_name('i', bindings[0].0.0);
    let list = emitter.codegen.temp_name('v', bindings[list_index].0.0);
    let loop_label = write_handled_loop_label(emitter, catch);
    emitter
        .writer
        .writeln(&format!("for {index} in 0..{list}.len() {{"));
    emitter.writer.indent();
    if let Some((id, _)) = coordinates.first() {
        emitter.writer.writeln(&format!(
            "let {} = {index} as i64;",
            emitter.codegen.resolve_def(*id)
        ));
    }
    for (source, (binding, _)) in sources.iter().zip(bindings) {
        emitter
            .writer
            .write(binder_let_prefix(emitter.codegen, *binding));
        emitter.writer.write(emitter.codegen.resolve_def(*binding));
        emitter.writer.write(" = ");
        if matches!(source.kind, HirExpressionKind::Range { .. }) {
            let s = emitter.codegen.temp_name('s', binding.0);
            let d = emitter.codegen.temp_name('d', binding.0);
            let ty = range_binder_type(emitter, *binding, Some(source));
            let is_inf =
                ty.is_some_and(|ty| super::super::big_integer_int::is_inf_type(emitter.types, ty));
            emitter.writer.write(&format!(
                "(&{s} + &(&faber::Magnus::from_u128({index} as u128) * &{d}))"
            ));
            if !is_inf {
                if let Some(carrier) = ty.and_then(|ty| integer_carrier_for_type(emitter, ty)) {
                    let conversion = if carrier.starts_with('u') {
                        "to_u128"
                    } else {
                        "to_i128"
                    };
                    emitter
                        .writer
                        .write(&format!(".{conversion}().unwrap() as {carrier}"));
                } else {
                    emitter.writer.write(".to_i128().unwrap() as i64");
                }
            }
        } else {
            let held = emitter.codegen.temp_name('v', binding.0);
            emitter.writer.write(&format!(
                "{}({held}).get(({index}) as usize).cloned(){}",
                trap_form::some_open(),
                trap_form::some_close(trap_form::TrapKind::ListIndex)
            ));
        }
        emitter.writer.writeln(";");
    }
    generate_braced_loop_body_view_with_cape(emitter, view, catch, loop_label)?;
    emitter.writer.newline();
    emitter.writer.dedent();
    emitter.writer.writeln("}");
    emitter.writer.dedent();
    emitter.writer.writeln("}");
    Ok(())
}

// Compare cardinalities in the same exact carrier as the endpoints.
pub(in crate::expr) fn write_wide_lockstep_length(
    emitter: &mut ExprEmitter<'_, '_>,
    len: &str,
    s: &str,
    e: &str,
    d: &str,
    inclusive: bool,
) {
    emitter.writer.writeln(&format!("let {len} = if ({d} > faber::Magnus::zero() && {s} <= {e}) || ({d} < faber::Magnus::zero() && {s} >= {e}) {{ let distance = (&{e} - &{s}).abs(); let stride = {d}.abs(); if {inclusive} {{ &distance.div_floor(&stride).unwrap() + &faber::Magnus::one() }} else {{ (&distance + &(&stride - &faber::Magnus::one())).div_floor(&stride).unwrap() }} }} else {{ faber::Magnus::zero() }};"));
}

// Arbitrary-precision extents preserve both endpoint values and full-width lengths.
pub(in crate::expr) fn write_wide_range_extent_lets(
    emitter: &mut ExprEmitter<'_, '_>,
    scope: u32,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    descending: bool,
    kind: HirRangeKind,
) -> Result<(), CodegenError> {
    let s = emitter.codegen.temp_name('s', scope);
    let e = emitter.codegen.temp_name('e', scope);
    let d = emitter.codegen.temp_name('d', scope);
    emitter.writer.write(&format!("let {s}: faber::Magnus = "));
    write_mixed_endpoint(emitter, start)?;
    emitter
        .writer
        .write(&format!("; let {e}: faber::Magnus = "));
    write_mixed_endpoint(emitter, end)?;
    emitter
        .writer
        .write(&format!("; let {d}: faber::Magnus = "));
    if let Some(step) = step {
        let k = emitter.codegen.temp_name('k', scope);
        emitter
            .writer
            .write(&format!("{{ let {k}: faber::Magnus = "));
        write_mixed_endpoint(emitter, step)?;
        emitter.writer.write(&format!(
            "; {}; {} }}",
            trap_form::require(
                &format!("{k} > faber::Magnus::zero()"),
                trap_form::TrapKind::RangeStep
            ),
            k
        ));
    } else {
        emitter.writer.write("faber::Magnus::one()");
    }
    if descending {
        // Reverse visits the upper endpoint first and includes the lower bound.
        let first = if kind == HirRangeKind::Inclusive {
            e.clone()
        } else {
            format!("&{e} - &faber::Magnus::one()")
        };
        emitter
            .writer
            .write(&format!("; let ({s}, {e}, {d}) = ({first}, {s}, -{d})"));
    }
    Ok(())
}

fn write_mixed_endpoint(
    emitter: &mut ExprEmitter<'_, '_>,
    endpoint: &HirExpression,
) -> Result<(), CodegenError> {
    let rust = endpoint
        .ty
        .map(|ty| type_to_rust(emitter.codegen, ty, emitter.types));
    if rust.as_deref() == Some("faber::Magnus") {
        emitter.writer.write("(");
        emitter.expr_unwrapped(endpoint)?;
        emitter.writer.write(").clone()");
    } else {
        let unsigned = rust.as_deref().is_some_and(|ty| ty.starts_with('u'));
        emitter.writer.write(if unsigned {
            "faber::Magnus::from_u128(("
        } else {
            "faber::Magnus::from_i128(("
        });
        emitter.expr_unwrapped(endpoint)?;
        emitter
            .writer
            .write(if unsigned { ") as u128)" } else { ") as i128)" });
    }
    Ok(())
}

/// Walk written ranges with one shared index after holding every extent.
fn generate_range_lockstep(
    emitter: &mut ExprEmitter<'_, '_>,
    sources: &[HirExpression],
    coordinates: &[(DefId, radix_lexer::Symbol)],
    bindings: &[(DefId, radix_lexer::Symbol)],
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    for source in sources {
        if !matches!(source.kind, HirExpressionKind::Range { .. }) {
            return Err(CodegenError::not_yet(
                "non-range source in range lockstep walk".to_owned(),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "rust_range_lockstep_member_not_intervallum",
                )],
            ));
        }
    }
    // The ordinary walker uses i64 endpoints. Keep full-width range heads in
    // the same exact carrier already used by mixed range/list walks.
    if sources
        .iter()
        .any(|source| range_uses_wide_carrier(emitter, source))
    {
        return generate_wide_range_lockstep(emitter, sources, coordinates, bindings, view, catch);
    }
    emitter.writer.writeln("{");
    emitter.writer.indent();
    for (source, (binding, _)) in sources.iter().zip(bindings) {
        let HirExpressionKind::Range {
            start,
            end,
            step,
            descending,
            kind,
            ..
        } = &source.kind
        else {
            return Err(CodegenError::not_yet(
                "non-range source in range lockstep walk".to_owned(),
                Vec::new(),
            ));
        };
        write_range_extent_lets_with_emitter(
            emitter,
            binding.0,
            start,
            end,
            step.as_deref(),
            *descending,
            *kind,
        )?;
        emitter.writer.writeln(";");
    }
    let seed = bindings[0].0.0;
    let length = emitter.codegen.temp_name('w', seed);
    for (source, (binding, _)) in sources.iter().zip(bindings) {
        let member_seed = binding.0;
        let s = emitter.codegen.temp_name('s', member_seed);
        let e = emitter.codegen.temp_name('e', member_seed);
        let d = emitter.codegen.temp_name('d', member_seed);
        let HirExpressionKind::Range {
            kind, descending, ..
        } = &source.kind
        else {
            return Err(CodegenError::not_yet(
                "non-range source in range lockstep walk".to_owned(),
                Vec::new(),
            ));
        };
        let inclusive = *descending || *kind == HirRangeKind::Inclusive;
        let member_length = emitter.codegen.temp_name('w', member_seed);
        emitter.writer.writeln(&format!("let {member_length}: i128 = if ({d} > 0 && {s} <= {e}) || ({d} < 0 && {s} >= {e}) {{ let distance = (({e} as i128) - ({s} as i128)).abs(); if {inclusive} {{ distance / ({d} as i128).abs() + 1 }} else {{ (distance + ({d} as i128).abs() - 1) / ({d} as i128).abs() }} }} else {{ 0 }};"));
    }
    // Validate every step before checking that all range lengths agree.
    for (binding, _) in bindings.iter().skip(1) {
        let member_length = emitter.codegen.temp_name('w', binding.0);
        emitter.writer.writeln(&format!(
            "{};",
            trap_form::require(
                &format!("{length} == {member_length}"),
                trap_form::TrapKind::Lockstep,
            )
        ));
    }
    let index = emitter.codegen.temp_name('i', seed);
    let loop_label = write_handled_loop_label(emitter, catch);
    emitter
        .writer
        .writeln(&format!("for {index} in 0..{length} {{"));
    emitter.writer.indent();
    if let Some((id, _)) = coordinates.first() {
        emitter.writer.writeln(&format!(
            "let {} = {index} as i64;",
            emitter.codegen.resolve_def(*id)
        ));
    }
    for (binding, _) in bindings {
        let s = emitter.codegen.temp_name('s', binding.0);
        let d = emitter.codegen.temp_name('d', binding.0);
        emitter
            .writer
            .write(binder_let_prefix(emitter.codegen, *binding));
        emitter.writer.write(emitter.codegen.resolve_def(*binding));
        let ty = range_binder_type(emitter, *binding, None);
        let is_inf =
            ty.is_some_and(|ty| super::super::big_integer_int::is_inf_type(emitter.types, ty));
        emitter.writer.write(" = ");
        if is_inf {
            emitter.writer.write("faber::Magnus::from_i64(");
        }
        emitter
            .writer
            .write(&format!("(({s} as i128) + {index} * ({d} as i128)) as i64"));
        if is_inf {
            emitter.writer.write(")");
        } else if let Some(carrier) = ty.and_then(|ty| integer_carrier_for_type(emitter, ty)) {
            emitter.writer.write(&format!(" as {carrier}"));
        }
        emitter.writer.writeln(";");
    }
    generate_braced_loop_body_view_with_cape(emitter, view, catch, loop_label)?;
    emitter.writer.newline();
    emitter.writer.dedent();
    emitter.writer.writeln("}");
    emitter.writer.dedent();
    emitter.writer.writeln("}");
    Ok(())
}

/// Walk written ranges in an exact carrier when any endpoint exceeds i64.
fn generate_wide_range_lockstep(
    emitter: &mut ExprEmitter<'_, '_>,
    sources: &[HirExpression],
    coordinates: &[(DefId, radix_lexer::Symbol)],
    bindings: &[(DefId, radix_lexer::Symbol)],
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    emitter.writer.writeln("{");
    emitter.writer.indent();
    for (source, (binding, _)) in sources.iter().zip(bindings) {
        let HirExpressionKind::Range {
            start,
            end,
            step,
            descending,
            kind,
            ..
        } = &source.kind
        else {
            return Err(CodegenError::not_yet(
                "non-range source in range lockstep walk".to_owned(),
                Vec::new(),
            ));
        };
        write_wide_range_extent_lets(
            emitter,
            binding.0,
            start,
            end,
            step.as_deref(),
            *descending,
            *kind,
        )?;
        emitter.writer.writeln(";");
    }
    for (source, (binding, _)) in sources.iter().zip(bindings) {
        let HirExpressionKind::Range {
            kind, descending, ..
        } = &source.kind
        else {
            return Err(CodegenError::not_yet(
                "non-range source in range lockstep walk".to_owned(),
                Vec::new(),
            ));
        };
        let s = emitter.codegen.temp_name('s', binding.0);
        let e = emitter.codegen.temp_name('e', binding.0);
        let d = emitter.codegen.temp_name('d', binding.0);
        let len = emitter.codegen.temp_name('w', binding.0);
        let inclusive = *descending || *kind == HirRangeKind::Inclusive;
        write_wide_lockstep_length(emitter, &len, &s, &e, &d, inclusive);
    }
    let seed = bindings[0].0.0;
    let length = emitter.codegen.temp_name('w', seed);
    for (binding, _) in bindings.iter().skip(1) {
        let other = emitter.codegen.temp_name('w', binding.0);
        emitter.writer.writeln(&format!(
            "{};",
            trap_form::require(
                &format!("{length} == {other}"),
                trap_form::TrapKind::Lockstep
            )
        ));
    }
    let index = emitter.codegen.temp_name('i', seed);
    let current = emitter.codegen.temp_name('j', seed);
    emitter
        .writer
        .writeln(&format!("let mut {index} = faber::Magnus::zero();"));
    let loop_label = write_handled_loop_label(emitter, catch);
    emitter
        .writer
        .writeln(&format!("while {index} < {length} {{"));
    emitter.writer.indent();
    // Advance before the body so a continue still advances the shared walk.
    emitter.writer.writeln(&format!(
        "let {current} = {index}; {index} = &{current} + &faber::Magnus::one();"
    ));
    if let Some((id, _)) = coordinates.first() {
        emitter.writer.writeln(&format!(
            "let {} = {current}.to_i64().unwrap();",
            emitter.codegen.resolve_def(*id)
        ));
    }
    for (source, (binding, _)) in sources.iter().zip(bindings) {
        let s = emitter.codegen.temp_name('s', binding.0);
        let d = emitter.codegen.temp_name('d', binding.0);
        let ty = range_binder_type(emitter, *binding, Some(source));
        emitter
            .writer
            .write(binder_let_prefix(emitter.codegen, *binding));
        emitter.writer.write(emitter.codegen.resolve_def(*binding));
        emitter
            .writer
            .write(&format!(" = (&{s} + &(&{current} * &{d}))"));
        if !ty.is_some_and(|ty| super::super::big_integer_int::is_inf_type(emitter.types, ty)) {
            let carrier = ty
                .and_then(|ty| integer_carrier_for_type(emitter, ty))
                .unwrap_or("i64");
            let conversion = if carrier.starts_with('u') {
                "to_u128"
            } else {
                "to_i128"
            };
            emitter
                .writer
                .write(&format!(".{conversion}().unwrap() as {carrier}"));
        }
        emitter.writer.writeln(";");
    }
    generate_braced_loop_body_view_with_cape(emitter, view, catch, loop_label)?;
    emitter.writer.newline();
    emitter.writer.dedent();
    emitter.writer.writeln("}");
    emitter.writer.dedent();
    emitter.writer.writeln("}");
    Ok(())
}

fn inferred_slice_parameter_id(
    emitter: &ExprEmitter<'_, '_>,
    iter: &HirExpression,
) -> Option<DefId> {
    if !matches!(iter_source_type(iter, emitter.types), Some(Type::Array(_))) {
        return None;
    }
    match iter.kind {
        HirExpressionKind::Path(def_id)
            if iter
                .ty
                .is_some_and(|ty| emitter.codegen.param_is_inferred_slice_borrow(def_id, ty)) =>
        {
            Some(def_id)
        }
        _ => None,
    }
}

/// A borrowed iterable walks as its referent. Ref lists select the borrowed
/// array loop (`&source`) rather than the generic loop, which would try to move
/// the Vec out of the reference. Tensor and matrix references use this same
/// type-directed walk.
fn peel_ref_to_shaped(ty: Type, types: &radix_types::TypeTable) -> Type {
    let Type::Ref(_, inner) = &ty else {
        return ty;
    };
    type_from_id(*inner, types)
}

/// The iterated source's resolved type, with a borrowed iterable's referent
/// peeled ([`peel_ref_to_shaped`]). `None` when the source carries no type.
fn iter_source_type(iter: &HirExpression, types: &radix_types::TypeTable) -> Option<Type> {
    iter.ty
        .map(|ty| type_from_id(ty, types))
        .map(|ty| peel_ref_to_shaped(ty, types))
}

/// Tensor axes from a shape index: `None` when the shape has no static rank,
/// else one entry per axis. A bare scalar shape (`tensor<f32, 6>`) is rank 1,
/// matching typecheck and MIR lowering; a bare size parameter states no rank.
/// `Some(n)` is a literal extent, folded into the loop bound (the MIR
/// `i64s_from_literal_index` row); `None` is an extent known only at run time,
/// read from the carrier.
pub(super) fn index_axes(
    index_id: radix_types::IndexId,
    types: &radix_types::TypeTable,
) -> Option<Vec<Option<i64>>> {
    let extent = |dim: radix_types::IndexId| match types.get_index(dim) {
        radix_types::IndexExpr::Literal(value) => i64::try_from(*value).ok(),
        _ => None,
    };
    match types.get_index(index_id) {
        radix_types::IndexExpr::Tuple(dims) => Some(dims.iter().map(|dim| extent(*dim)).collect()),
        radix_types::IndexExpr::Literal(_)
        | radix_types::IndexExpr::Runtime(_)
        | radix_types::IndexExpr::Affine { .. }
        | radix_types::IndexExpr::Add { .. }
        | radix_types::IndexExpr::Subtract { .. }
        | radix_types::IndexExpr::Divide { .. } => Some(vec![extent(index_id)]),
        _ => None,
    }
}

fn generate_map_for_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    binding: DefId,
    iter: &HirExpression,
    view: ForGuardView<'_>,
    projection: &str,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    // O1(3): a body that bracket-stores into the walked map walks a snapshot
    // and compares the map size at every step.
    if let Some(guard) = MapSizeGuard::detect_in_view(emitter, iter, view) {
        guard.write_open(emitter, iter)?;
        emitter.generate_narrowed_use(iter)?;
        emitter.writer.write(".");
        emitter.writer.write(projection);
        emitter.writer.write("().cloned().collect::<Vec<_>>()");
        MapSizeGuard::write_snapshot_end(emitter);
        let loop_label = write_handled_loop_label(emitter, catch);
        let pattern = format!(
            "{}{}",
            binder_pattern_prefix(emitter.codegen, binding),
            emitter.codegen.resolve_def(binding)
        );
        guard.write_step_head(emitter, iter, &pattern)?;
        generate_braced_loop_body_view_with_cape(emitter, view, catch, loop_label)?;
        MapSizeGuard::write_close(emitter);
        return Ok(());
    }
    let loop_label = write_handled_loop_label(emitter, catch);
    emitter.writer.write("for ");
    emitter.writer.write(emitter.codegen.resolve_def(binding));
    emitter.writer.write(" in (");
    emitter.generate_narrowed_use(iter)?;
    emitter.writer.write(").");
    emitter.writer.write(projection);
    emitter.writer.write("().cloned() ");
    generate_braced_loop_body_view_with_cape(emitter, view, catch, loop_label)
}

/// Pattern binder mutability prefix for a `let Some(..)` step head.
fn binder_pattern_prefix(codegen: &crate::module::RustCodegen<'_>, binding: DefId) -> &'static str {
    if codegen.local_requires_mutable_binding(binding) {
        "mut "
    } else {
        ""
    }
}

/// Scalar-buffer value iteration (`itera ex` over `octeti<N>` / `ascii<N>` /
/// `textus<N>`): walk the live portion of each carrier. A bounded byte
/// `ref` is already a slice; owned bytes expose their live prefix via
/// `as_bytes()`. ASCII and text bind one `char` per stored scalar.
fn generate_scalar_buffer_for_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    binding: DefId,
    iter: &HirExpression,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    let adapter = match iter.ty.map(|ty| type_from_id(ty, emitter.types)) {
        Some(Type::Ref(SemanticMutability::Immutable, inner))
            if matches!(
                type_from_id(inner, emitter.types),
                Type::BoundedBytes { .. }
            ) =>
        {
            ".iter().copied()"
        }
        Some(Type::Ref(_, inner))
            if matches!(
                type_from_id(inner, emitter.types),
                Type::BoundedAscii { .. }
            ) =>
        {
            ".as_bytes().iter().map(|b| char::from(*b))"
        }
        Some(Type::Ref(_, inner))
            if matches!(
                type_from_id(inner, emitter.types),
                Type::BoundedString { .. }
            ) =>
        {
            ".as_scalars().iter().copied()"
        }
        Some(Type::BoundedBytes { .. }) => ".as_bytes().iter().copied()",
        Some(Type::BoundedAscii { .. }) => ".as_bytes().iter().map(|b| char::from(*b))",
        Some(Type::BoundedString { .. }) => ".as_scalars().iter().copied()",
        _ => {
            return Err(CodegenError {
                message: "scalar buffer iteration requires a bounded scalar buffer source"
                    .to_owned(),
                args: Vec::new(),
            });
        }
    };
    let loop_label = write_handled_loop_label(emitter, catch);
    emitter.writer.write("for ");
    emitter.writer.write(emitter.codegen.resolve_def(binding));
    emitter.writer.write(" in (");
    emitter.generate_narrowed_use(iter)?;
    emitter.writer.write(")");
    emitter.writer.write(adapter);
    emitter.writer.write(" ");
    generate_braced_loop_body_view_with_cape(emitter, view, catch, loop_label)
}

/// Coordinate-free `itera ex` over a rank-1 tensor: the flat lane walk (MIR
/// `TensorGet` per lane) emits as an indexed loop reading the shared runtime
/// `index_get` ABI — the same receiver the bracket read uses. A literal extent
/// folds into the bound; a run-time extent reads `magnitudines()[0]`.
pub(super) fn generate_flat_tensor_for_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    binding: DefId,
    thread_lane: bool,
    iter: &HirExpression,
    block: &HirBlock,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    generate_flat_tensor_for_expr_view_with_emitter(
        emitter,
        binding,
        thread_lane,
        iter,
        ForGuardView::new(block, 0, None, None, None),
        catch,
    )
}

fn generate_flat_tensor_for_expr_view_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    binding: DefId,
    thread_lane: bool,
    iter: &HirExpression,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    let axes = match iter_source_type(iter, emitter.types) {
        Some(Type::Tensor(_, shape)) => index_axes(shape, emitter.types).unwrap_or_default(),
        _ => Vec::new(),
    };
    let [lanes] = axes.as_slice() else {
        return Err(CodegenError {
            message: "flat tensor iteration requires a rank-1 tensor".to_owned(),
            args: Vec::new(),
        });
    };
    let tensor = emitter.codegen.temp_name('t', iter.id.0);
    let lane = emitter.codegen.temp_name('i', binding.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&tensor);
    emitter.writer.write(" = ");
    write_held_shaped_iter(emitter, iter, thread_lane)?;
    let loop_label = write_handled_loop_label(emitter, catch);
    emitter.writer.write("for ");
    emitter.writer.write(&lane);
    emitter.writer.write(" in 0i64..");
    if let Some(literal) = lanes {
        emitter.writer.write(&literal.to_string());
    } else {
        emitter.writer.write(&tensor);
        emitter.writer.write(".magnitudines()[0]");
    }
    emitter.writer.write(" { let ");
    emitter.writer.write(emitter.codegen.resolve_def(binding));
    emitter.writer.write(" = ");
    emitter.writer.write(&tensor);
    emitter.writer.write(".index_get(&[");
    emitter.writer.write(&lane);
    emitter.writer.write("]); ");
    generate_loop_body_view_with_cape(emitter, view, catch, loop_label)?;
    emitter.writer.write(" } }");
    Ok(())
}

/// Loop binder mutability prefix: a binder assigned inside the body (`varia`
/// posture, or any runtime `←` on the slot) must bind `mut` (E0384).
pub(super) fn binder_let_prefix(
    codegen: &crate::module::RustCodegen<'_>,
    binding: DefId,
) -> &'static str {
    if codegen.local_requires_mutable_binding(binding) {
        "let mut "
    } else {
        "let "
    }
}

/// Emit an unbounded host range loop (`for ∞ [step k] [let i]` or `for range start ‥ ±∞`).
#[allow(clippy::too_many_arguments)]
fn emit_unbounded_range_for_loop(
    emitter: &mut ExprEmitter<'_, '_>,
    binding: DefId,
    mutable_binder: bool,
    iter: &HirExpression,
    start: &HirExpression,
    step: Option<&HirExpression>,
    direction: radix_hir::HirUnboundedRangeDirection,
    view: ForGuardView<'_>,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    let binder_name = emitter.codegen.resolve_def(binding).to_owned();
    let binder_used = binder_name != "_";
    let simple_binderless = !binder_used
        && step.is_none()
        && matches!(start.kind, HirExpressionKind::Literal(HirLiteral::Int(0)));
    if simple_binderless {
        let loop_label = write_handled_loop_label(emitter, catch);
        emitter.writer.write("loop { ");
        generate_loop_body_view_with_cape(emitter, view, catch, loop_label)?;
        emitter.writer.write(" }");
        return Ok(());
    }

    let bound_ty = iter
        .ty
        .and_then(|ty| match type_from_id(ty, emitter.types) {
            Type::Range(bound, _) => Some(bound),
            _ => None,
        });
    let rust_ty = bound_ty
        .map(|ty| type_to_rust(emitter.codegen, ty, emitter.types))
        .unwrap_or_else(|| "i64".to_owned());
    let is_magnus = rust_ty == "faber::Magnus";
    let key = iter.id.0;
    let counter = emitter.codegen.temp_name('c', key);
    let step_var = emitter.codegen.temp_name('s', key);
    let first = emitter.codegen.temp_name('f', key);

    let saved = emitter.policy.loop_break_label;
    emitter.writer.writeln("{");
    let mut err = Ok(());
    emitter.writer.indented(|writer| {
        let mut inner = ExprEmitter::new(emitter.codegen, emitter.types, writer, emitter.policy);
        if binder_used {
            if is_magnus {
                inner.writer.write(&format!("let mut {counter}: faber::Magnus = ("));
                if let Err(e) = inner.expr_unwrapped(start) {
                    err = Err(e);
                    return;
                }
                inner.writer.writeln(").clone();");
            } else {
                inner.writer.write(&format!("let mut {counter}: i64 = "));
                if let Err(e) = write_i64_endpoint_with_emitter(&mut inner, start) {
                    err = Err(e);
                    return;
                }
                inner.writer.writeln(";");
            }
        } else {
            inner.writer.write("let _ = ");
            if let Err(e) = inner.expr_unwrapped(start) {
                err = Err(e);
                return;
            }
            inner.writer.writeln(";");
        }

        if let Some(step_expr) = step {
            if is_magnus {
                inner.writer.write(&format!("let {step_var}: faber::Magnus = ("));
                if let Err(e) = inner.expr_unwrapped(step_expr) {
                    err = Err(e);
                    return;
                }
                inner.writer.writeln(").clone();");
            } else {
                inner.writer.write(&format!("let {step_var}: i64 = "));
                if let Err(e) = write_i64_endpoint_with_emitter(&mut inner, step_expr) {
                    err = Err(e);
                    return;
                }
                inner.writer.writeln(";");
            }
            let zero = if is_magnus { "faber::Magnus::zero()" } else { "0" };
            inner.writer.writeln(&format!(
                "{};",
                trap_form::require(&format!("{step_var} > {zero}"), trap_form::TrapKind::RangeStep)
            ));
        }

        if binder_used {
            inner.writer.writeln(&format!("let mut {first}: bool = true;"));
        }
        let loop_label = write_handled_loop_label(&mut inner, catch);
        inner.policy = inner.policy.with_loop_break_label(loop_label);
        inner.writer.writeln("loop {");
        inner.writer.indented(|body_writer| {
            if binder_used {
                body_writer.writeln(&format!("if {first} {{"));
                body_writer.indented(|w| {
                    w.writeln(&format!("{first} = false;"));
                });
                body_writer.writeln("} else {");
                body_writer.indented(|w| {
                    if is_magnus {
                        let op = match direction {
                            radix_hir::HirUnboundedRangeDirection::Ascending => "+",
                            radix_hir::HirUnboundedRangeDirection::Descending => "-",
                        };
                        let rhs = if step.is_some() {
                            format!("&{step_var}")
                        } else {
                            "&faber::Magnus::from_i64(1_i64)".to_owned()
                        };
                        w.writeln(&format!("{counter} = &{counter} {op} {rhs};"));
                    } else {
                        let method = match direction {
                            radix_hir::HirUnboundedRangeDirection::Ascending => "checked_add",
                            radix_hir::HirUnboundedRangeDirection::Descending => "checked_sub",
                        };
                        let rhs = if step.is_some() {
                            step_var.as_str()
                        } else {
                            "1i64"
                        };
                        w.writeln(&format!(
                            "{counter} = {open}{counter}.{method}({rhs}){close};",
                            open = trap_form::some_open(),
                            close = trap_form::some_close(trap_form::TrapKind::Other(
                                "integer overflow"
                            )),
                        ));
                    }
                });
                body_writer.writeln("}");
                let mut_kw = if mutable_binder
                    || emitter.codegen.local_requires_mutable_binding(binding)
                {
                    "mut "
                } else {
                    ""
                };
                if is_magnus {
                    body_writer
                        .writeln(&format!("let {mut_kw}{binder_name} = {counter}.clone();"));
                } else if rust_ty == "i64" {
                    body_writer.writeln(&format!("let {mut_kw}{binder_name} = {counter};"));
                } else {
                    body_writer.writeln(&format!(
                        "let {mut_kw}{binder_name}: {rust_ty} = {open}{rust_ty}::try_from({counter}){close};",
                        open = trap_form::ok_open(),
                        close = trap_form::ok_close(trap_form::TrapKind::Other(
                            "integer overflow"
                        )),
                    ));
                }
            }
            let mut body_emitter =
                ExprEmitter::new(emitter.codegen, emitter.types, body_writer, inner.policy);
            err = generate_loop_body_view_with_cape(&mut body_emitter, view, catch, loop_label);
        });
        inner.writer.writeln("}");
    });
    emitter.writer.write("}");
    emitter.policy = emitter.policy.with_loop_break_label(saved);
    err
}

/// A written `for` binder is a fresh mutable copy of each yielded value;
/// assigning it does not steer the loop.
fn for_binder_prefix(codegen: &crate::module::RustCodegen<'_>, binding: DefId) -> &'static str {
    if codegen.local_requires_mutable_binding(binding) {
        "for mut "
    } else {
        "for "
    }
}

/// How a `for` loop walks its source in [`generate_borrowed_array_for_expr_with_emitter`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum ArrayWalk {
    /// `&(source)`, cloning each element.
    Slice,
    /// `(source).iter()`, cloning each element.
    Lista,
    /// `(source)` by value: a lazy generator handing out owned items.
    Owned,
}

fn generate_borrowed_array_for_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    binding: DefId,
    iter: &HirExpression,
    view: ForGuardView<'_>,
    walk: ArrayWalk,
    mutable_binder: bool,
    catch: Option<&HirCatch>,
) -> Result<(), CodegenError> {
    let item = emitter.codegen.temp_name('i', binding.0);
    let indexed_alias = matches!(iter.kind, HirExpressionKind::Path(id) if emitter.codegen.indexed_list_alias(id).is_some_and(|plan| plan.snapshot_iteration));
    let borrowed_source = match iter.kind {
        HirExpressionKind::Path(source) => {
            emitter.codegen.indexed_list_alias(source).is_none()
                && (emitter.codegen.loop_binder_is_borrowed(source)
                    || (emitter.codegen.local_alias_bind_source(source).is_some()
                        && iter.ty.is_some_and(|ty| {
                            matches!(
                                type_from_id(emitter.types.peel_access_marker(ty).1, emitter.types),
                                Type::Array(_)
                                    | Type::BoundedArray { .. }
                                    | Type::RangedArray { .. }
                                    | Type::Primitive(Primitive::Bytes)
                            )
                        }))
                    || emitter
                        .codegen
                        .binding_type(source)
                        .or(iter.ty)
                        .is_some_and(|ty| {
                            let (marker, payload) = emitter.types.peel_access_marker(ty);
                            marker == Some(radix_types::AccessMarker::Ref)
                                && matches!(
                                    type_from_id(payload, emitter.types),
                                    Type::Array(_)
                                        | Type::BoundedArray { .. }
                                        | Type::RangedArray { .. }
                                        | Type::Primitive(Primitive::Bytes)
                                )
                        }))
        }
        _ => false,
    };
    // Non-path places normally borrow their source. Snapshot them when the
    // body could invalidate that borrow (including through an unknown call).
    let snapshot_place = matches!(
        iter.kind,
        HirExpressionKind::Field(..) | HirExpressionKind::Deref(..)
    ) && {
        let root = place_root(emitter.codegen, iter);
        if let Some(list_root) = root {
            let mut safety = ListLengthBodySafety {
                codegen: emitter.codegen,
                list_root,
                safe: true,
            };
            view.visit_with(&mut safety);
            if let Some(catch) = catch {
                radix_hir::visit::HirVisitor::visit_block(&mut safety, &catch.body);
            }
            !safety.safe
                || !loop_binder_is_read_only_and_non_escaping(
                    emitter.codegen,
                    emitter.types,
                    binding,
                    view,
                )
        } else {
            true
        }
    };
    let borrow_mut_item = mutable_binder
        && emitter
            .codegen
            .binding_type(binding)
            .is_some_and(|ty| matches!(type_from_id(ty, emitter.types), Type::Struct(_)))
        && matches!(
            iter_source_type(iter, emitter.types),
            Some(Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. })
        );
    let borrow_item = !indexed_alias
        && walk != ArrayWalk::Owned
        && loop_binder_is_read_only_and_non_escaping(emitter.codegen, emitter.types, binding, view);
    struct RebindFinder {
        binding: DefId,
        found: bool,
    }
    impl radix_hir::visit::HirVisitor for RebindFinder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Assign(target, _) = &expr.kind
                && matches!(target.kind, HirExpressionKind::Path(id) if id == self.binding)
            {
                self.found = true;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut finder = RebindFinder {
        binding,
        found: false,
    };
    view.visit_with(&mut finder);
    let rebind = borrow_mut_item && finder.found;
    let loop_label = write_handled_loop_label(emitter, catch);
    emitter.writer.write("for ");
    emitter.writer.write(&item);
    emitter.writer.write(" in ");
    if indexed_alias {
        emitter.writer.write("(");
        emitter.generate_narrowed_use(iter)?;
        emitter.writer.write(").clone()");
    } else {
        match walk {
            ArrayWalk::Lista => {
                emitter.writer.write("(");
                if let HirExpressionKind::Array(elements) = &iter.kind
                    && !elements.is_empty()
                    && elements.iter().all(|element| {
                        matches!(
                            element,
                            radix_hir::HirArrayElement::Expr(HirExpression {
                                kind: HirExpressionKind::Literal(HirLiteral::String(_)),
                                ..
                            })
                        )
                    })
                {
                    // A fresh list of literals is iterated as text values, even
                    // when individual literals carry distinct inferred bounds.
                    super::super::collection::generate_array_expr(
                        emitter,
                        iter.id,
                        iter.ty,
                        elements,
                        Some(emitter.types.primitive(Primitive::String)),
                    )?;
                } else if borrow_mut_item {
                    emitter.generate_narrowed_use_mut(iter)?;
                } else {
                    emitter.generate_narrowed_use(iter)?;
                }
                emitter.writer.write(").");
                emitter.writer.write(if borrow_mut_item {
                    "iter_mut()"
                } else {
                    "iter()"
                });
            }
            ArrayWalk::Slice => {
                if borrow_mut_item {
                    emitter.writer.write("(");
                    emitter.generate_narrowed_use_mut(iter)?;
                    emitter.writer.write(").iter_mut()");
                } else if let Some(def_id) = inferred_slice_parameter_id(emitter, iter) {
                    // The parameter binding is already `&[T]`; its dereferenced
                    // place is an unsized `[T]` and cannot be iterated by value.
                    emitter.writer.write(emitter.codegen.resolve_def(def_id));
                } else {
                    if borrowed_source {
                        emitter.writer.write("(");
                    } else {
                        emitter.writer.write("&(");
                    }
                    if snapshot_place && matches!(iter.kind, HirExpressionKind::Deref(..)) {
                        emitter.writer.write("(");
                        emitter.generate_narrowed_use(iter)?;
                        emitter.writer.write(").clone()");
                    } else {
                        emitter.generate_narrowed_use(iter)?;
                        if snapshot_place {
                            emitter.writer.write(".clone()");
                        }
                    }
                    emitter.writer.write(")");
                }
            }
            ArrayWalk::Owned => {
                emitter.writer.write("(");
                emitter.generate_narrowed_use(iter)?;
                emitter.writer.write(")");
            }
        }
    }
    emitter.writer.writeln(" {");
    let mut block_result = Ok(());
    let codegen = emitter.codegen;
    let types = emitter.types;
    let policy = emitter.policy.with_loop_break_label(loop_label);
    let previous_borrowed = emitter
        .codegen
        .replace_loop_binder_borrowed(binding, borrow_item || borrow_mut_item);
    let movable_arg = if catch.is_none()
        && !indexed_alias
        && walk != ArrayWalk::Owned
        && !borrow_item
        && !borrow_mut_item
        && !mutable_binder
    {
        single_loop_binder_call_arg(binding, view)
    } else {
        None
    };
    if let Some(id) = movable_arg {
        codegen.movable_loop_args.borrow_mut().insert(id);
    }
    if rebind {
        codegen.mutable_item_binders.borrow_mut().insert(binding);
    }
    emitter.writer.indented(|writer| {
        let mut inner_emitter = ExprEmitter::new(
            codegen,
            types,
            writer,
            policy.with_loop_break_label(loop_label),
        );
        if rebind {
            inner_emitter
                .writer
                .writeln(&format!("let mut __faber_loop_rebind_{};", binding.0));
        }
        inner_emitter
            .writer
            .write(binder_let_prefix(codegen, binding));
        inner_emitter.writer.write(codegen.resolve_def(binding));
        inner_emitter.writer.write(" = ");
        inner_emitter.writer.write(&item);
        if indexed_alias || walk == ArrayWalk::Owned || borrow_item || borrow_mut_item {
            inner_emitter.writer.writeln(";");
        } else {
            inner_emitter.writer.writeln(".clone();");
        }
        emit_iteration_body(&mut inner_emitter, view, catch, policy, &mut block_result);
    });
    if let Some(id) = movable_arg {
        codegen.movable_loop_args.borrow_mut().remove(&id);
    }
    if rebind {
        emitter
            .codegen
            .mutable_item_binders
            .borrow_mut()
            .remove(&binding);
    }
    emitter
        .codegen
        .replace_loop_binder_borrowed(binding, previous_borrowed);
    block_result?;
    emitter.writer.write("}");
    Ok(())
}

// Restrict the move to a direct, once-per-iteration call statement. A call
// nested in another loop or closure could consume the same local repeatedly.
fn single_loop_binder_call_arg(binding: DefId, view: ForGuardView<'_>) -> Option<radix_hir::HirId> {
    struct Uses {
        binding: DefId,
        count: usize,
    }
    impl radix_hir::visit::HirVisitor for Uses {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Path(id) if id == self.binding) {
                self.count += 1;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut uses = Uses { binding, count: 0 };
    view.visit_with(&mut uses);
    if uses.count != 1 {
        return None;
    }
    let direct_call_arg = |stmt: &radix_hir::HirStatement| {
        let HirStatementKind::Expr(HirExpression {
            kind: HirExpressionKind::Call(_, _, args, _),
            ..
        }) = &stmt.kind
        else {
            return None;
        };
        args.iter().find_map(|arg| {
            (arg.marker.is_none()
                && matches!(arg.expr.kind, HirExpressionKind::Path(id) if id == binding))
            .then_some(arg.expr.id)
        })
    };
    view.prelude.iter().find_map(direct_call_arg).or_else(|| {
        if view.filter.is_some() {
            None
        } else {
            view.tail_statements.iter().find_map(direct_call_arg)
        }
    })
}

/// Borrow a list element only when the loop body uses its binder through
/// read-only projections and never lets the binder itself escape. The Rust
/// binding then aliases the iterator's `&T` instead of cloning a potentially
/// deep nested value. Mutation, closure capture, value-position use, and
/// unknown binding types retain the owned per-iteration copy.
fn loop_binder_is_read_only_and_non_escaping(
    codegen: &crate::module::RustCodegen<'_>,
    types: &TypeTable,
    binding: DefId,
    view: ForGuardView<'_>,
) -> bool {
    struct BinderUses<'b, 'c> {
        codegen: &'b crate::module::RustCodegen<'c>,
        types: &'b TypeTable,
        binding: DefId,
        allowed_paths: handroll::FxHashSet<radix_hir::HirId>,
        escapes: bool,
        closure_depth: u32,
    }
    impl BinderUses<'_, '_> {
        fn allow_path(&mut self, expression: &HirExpression) {
            if matches!(expression.kind, HirExpressionKind::Path(def) if def == self.binding) {
                self.allowed_paths.insert(expression.id);
            }
        }
    }
    impl radix_hir::visit::HirVisitor for BinderUses<'_, '_> {
        fn visit_local(&mut self, local: &radix_hir::HirLocal) {
            if self.escapes {
                return;
            }
            if local.ty.is_some_and(|ty| {
                self.types.peel_access_marker(ty).0 == Some(radix_types::AccessMarker::Copy)
            }) && let Some(init) = &local.init
            {
                self.allow_path(init);
            }
            radix_hir::visit::walk_local(self, local);
        }

        fn visit_expr(&mut self, expression: &HirExpression) {
            if self.escapes {
                return;
            }
            match &expression.kind {
                HirExpressionKind::Field(object, _) | HirExpressionKind::Index(object, _) => {
                    self.allow_path(object);
                }
                HirExpressionKind::For { iter, .. } => self.allow_path(iter),
                HirExpressionKind::MethodCall(receiver, method, ..)
                    if receiver.ty.is_some_and(|ty| {
                        let (_, payload) = self.types.peel_access_marker(ty);
                        matches!(type_from_id(payload, self.types), Type::Array(_))
                    }) && (IntrinsicId::from_canonical_key(
                        self.codegen.resolve_symbol(*method),
                    ) == Some(IntrinsicId::Length)
                        || self.codegen.resolve_symbol(*method) == "length") =>
                {
                    self.allow_path(receiver);
                }
                HirExpressionKind::Marked {
                    marker: radix_hir::HirArgMarker::Copy,
                    expr,
                } => self.allow_path(expr),
                HirExpressionKind::Path(def)
                    if *def == self.binding
                        && (self.closure_depth > 0
                            || !self.allowed_paths.contains(&expression.id)) =>
                {
                    self.escapes = true;
                }
                _ => {}
            }
            if matches!(expression.kind, HirExpressionKind::Closure(..)) {
                self.closure_depth += 1;
                radix_hir::visit::walk_expr(self, expression);
                self.closure_depth -= 1;
            } else {
                radix_hir::visit::walk_expr(self, expression);
            }
        }
    }

    if codegen.local_requires_mutable_binding(binding) {
        return false;
    }
    let Some(binding_ty) = codegen.binding_type(binding) else {
        return false;
    };
    let (_, payload) = types.peel_access_marker(binding_ty);
    if !matches!(
        type_from_id(payload, types),
        Type::Array(_) | Type::Struct(_)
    ) {
        return false;
    }

    let mut uses = BinderUses {
        codegen,
        types,
        binding,
        allowed_paths: handroll::FxHashSet::default(),
        escapes: false,
        closure_depth: 0,
    };
    view.visit_with(&mut uses);
    !uses.escapes
}

fn generate_range_iter_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    kind: HirRangeKind,
    descending: bool,
    reservation: Option<(DefId, radix_lexer::Symbol, u32)>,
) -> Result<(), CodegenError> {
    if range_bounds_use_wide_carrier(emitter, start, end, step) {
        emitter.writer.write("{ ");
        write_wide_range_extent_lets(emitter, RANGE, start, end, step, descending, kind)?;
        if let Some((list_def, list_name, _)) = reservation {
            let end_name = emitter.codegen.temp_name('e', RANGE);
            emitter.writer.write(&format!("; if let Some(__count) = {end_name}.to_u128().and_then(|n| usize::try_from(n).ok()) {{ let _ = "));
            emitter
                .writer
                .write(&emitter.codegen.rust_binding_ident(list_def, list_name));
            emitter.writer.write(".try_reserve(__count); }");
        }
        emitter.writer.write("; ");
        write_wide_range_walker_tail(
            emitter,
            RANGE,
            if descending {
                HirRangeKind::Inclusive
            } else {
                kind
            },
        );
        emitter.writer.write(" }");
        return Ok(());
    }
    let native_range = !descending
        && step.is_none()
        && kind == HirRangeKind::Exclusive
        && matches!(
            (&start.kind, &end.kind),
            (
                HirExpressionKind::Literal(HirLiteral::Int(start)),
                HirExpressionKind::Literal(HirLiteral::Int(end))
            ) if start <= end
        );
    emitter.writer.write("{ ");
    if native_range {
        let s = emitter.codegen.temp_name('s', RANGE);
        let e = emitter.codegen.temp_name('e', RANGE);
        emitter.writer.write(&format!("let {s}: i64 = "));
        write_i64_endpoint_with_emitter(emitter, start)?;
        emitter.writer.write(&format!("; let {e}: i64 = "));
        write_i64_endpoint_with_emitter(emitter, end)?;
    } else {
        write_range_extent_lets_with_emitter(emitter, RANGE, start, end, step, descending, kind)?;
    }
    if let Some((list_def, list_name, key)) = reservation {
        let count = emitter.codegen.temp_name('r', key);
        let s = emitter.codegen.temp_name('s', RANGE);
        let e = emitter.codegen.temp_name('e', RANGE);
        emitter.writer.write("; if let Ok(");
        emitter.writer.write(&count);
        emitter.writer.write(") = usize::try_from(");
        emitter.writer.write(&format!(
            "if {s} < {e} {{ {e}.abs_diff({s}) }} else {{ 0u64 }}"
        ));
        emitter.writer.write(") { let _ = ");
        emitter
            .writer
            .write(&emitter.codegen.rust_binding_ident(list_def, list_name));
        emitter.writer.write(".try_reserve(");
        emitter.writer.write(&count);
        emitter.writer.write("); }");
    }
    emitter.writer.write("; ");
    if native_range {
        // PERF: literal ascending unit ranges already have Rust `Range` semantics;
        // avoid the general walker's closure, direction branch and checked successor.
        let s = emitter.codegen.temp_name('s', RANGE);
        let e = emitter.codegen.temp_name('e', RANGE);
        emitter.writer.write(&format!("{s}..{e}"));
    } else {
        write_range_walker_tail_with_emitter(
            emitter,
            RANGE,
            if descending {
                HirRangeKind::Inclusive
            } else {
                kind
            },
        );
    }
    emitter.writer.write(" }");
    Ok(())
}

/// `let {s}: i64 = …; let {e}: i64 = …; let {d}: i64 = …; let {l}: i64 = …`
/// for one range axis, without a trailing separator. Shared by the one-range
/// `itera ab` emitter and the Cartesian product so both keep identical
/// endpoint/step semantics (NR-4).
pub(in crate::expr) fn write_range_extent_lets_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    scope: u32,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    descending: bool,
    kind: HirRangeKind,
) -> Result<(), CodegenError> {
    let s = emitter.codegen.temp_name('s', scope);
    let e = emitter.codegen.temp_name('e', scope);
    let d = emitter.codegen.temp_name('d', scope);
    let l = emitter.codegen.temp_name('l', scope);
    emitter.writer.write(&format!("let {s}: i64 = "));
    write_i64_endpoint_with_emitter(emitter, start)?;
    emitter.writer.write(&format!("; let {e}: i64 = "));
    write_i64_endpoint_with_emitter(emitter, end)?;
    emitter.writer.write(&format!("; let {d}: i64 = "));
    if let Some(step) = step {
        // Validate the magnitude before applying the traversal direction.
        let k = emitter.codegen.temp_name('k', scope);
        emitter.writer.write(&format!("{{ let {k}: i64 = "));
        write_i64_endpoint_with_emitter(emitter, step)?;
        emitter.writer.write(&format!(
            "; {} {} }}",
            trap_form::require(&format!("{k} > 0"), trap_form::TrapKind::RangeStep) + ";",
            k
        ));
    } else {
        emitter.writer.write("1");
    }
    if descending {
        // Reverse visits the upper endpoint first and includes the lower bound.
        if kind == HirRangeKind::Exclusive {
            // Normalize to an inclusive descending span. The empty branch
            // avoids subtracting from i64::MIN even for equal bounds.
            emitter.writer.write(&format!("; let ({s}, {e}, {d}) = if {s} < {e} {{ ({e} - 1, {s}, -{d}) }} else {{ (0i64, 1i64, -{d}) }}"));
        } else {
            emitter
                .writer
                .write(&format!("; let ({s}, {e}, {d}) = ({e}, {s}, -{d})"));
        }
    }
    emitter.writer.write(&format!("; let {l}: i64 = {e}"));
    // The guard's direction is loop-invariant: compute it once, here, so the
    // walker's per-element test only reads it.
    let a = emitter.codegen.temp_name('u', scope);
    emitter.writer.write(&format!("; let {a}: bool = {d} > 0"));
    Ok(())
}

/// One range endpoint spelled into the walk's `i64` carrier. The walk runs
/// in `i64`; the endpoint's own carrier narrows at this store: an `inf`
/// endpoint through the bignum's exact `i64` read (trapping when the value
/// exceeds the carrier), a wider integer by checked conversion, and a narrower
/// integer by widening value read.
pub(super) fn write_i64_endpoint_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    endpoint: &HirExpression,
) -> Result<(), CodegenError> {
    let rust = endpoint
        .ty
        .map(|ty| type_to_rust(emitter.codegen, ty, emitter.types));
    match rust.as_deref() {
        Some("faber::Magnus") => {
            // The read borrows: a bignum is not `Copy`, and one endpoint
            // value may feed several walks.
            emitter.writer.write("{ let __m = &(");
            emitter.expr_unwrapped(endpoint)?;
            emitter.writer.write(
                "); faber::trap::ok_static(__m.to_i64().ok_or(\
                 \"range endpoint exceeds the i64 walk carrier\")) }",
            );
        }
        Some("i128" | "u64" | "u128") => {
            emitter.writer.write("{ let __endpoint = ");
            emitter.expr_unwrapped(endpoint)?;
            emitter.writer.write(
                "; faber::trap::ok_static(i64::try_from(__endpoint).map_err(|_| \
                 \"range endpoint exceeds the i64 walk carrier\")) }",
            );
        }
        Some("i8" | "i16" | "i32" | "isize" | "u8" | "u16" | "u32" | "usize") => {
            emitter.writer.write("(");
            emitter.expr_unwrapped(endpoint)?;
            emitter.writer.write(") as i64");
        }
        _ => emitter.expr_unwrapped(endpoint)?,
    }
    Ok(())
}

/// The lazy integer walk tail `let mut {n} = {s}; std::iter::from_fn(…)`
/// for one range axis, without surrounding braces or spaces. Shared by the
/// one-range `itera ab` and Cartesian product so both keep identical walk
/// semantics. The direction `{u}` was computed once in the axis's extent
/// lets; the closure's per-element admission only reads it.
fn write_range_walker_tail_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    scope: u32,
    kind: HirRangeKind,
) {
    let s = emitter.codegen.temp_name('s', scope);
    let d = emitter.codegen.temp_name('d', scope);
    let l = emitter.codegen.temp_name('l', scope);
    let n = emitter.codegen.temp_name('n', scope);
    let v = emitter.codegen.temp_name('v', scope);
    let a = emitter.codegen.temp_name('u', scope);
    // Lazy integer walk: do not materialize the index list. Elementwise
    // `for range 0‥n` must stay O(n), not O(n) heap plus O(n) walk.
    match kind {
        HirRangeKind::Exclusive => emitter.writer.write(&format!(
            "let mut {n} = {s}; std::iter::from_fn(move || {{ if if {a} {{ {n} < {l} }} else {{ {n} > {l} }} {{ let {v} = {n}; {n} = {n}.checked_add({d}).unwrap_or({l}); Some({v}) }} else {{ None }} }})"
        )),
        HirRangeKind::Inclusive => {
            let done = emitter.codegen.temp_name('b', scope);
            emitter.writer.write(&format!(
                "let mut {n} = {s}; let mut {done} = false; std::iter::from_fn(move || {{ if !{done} && (if {a} {{ {n} <= {l} }} else {{ {n} >= {l} }}) {{ let {v} = {n}; if {v} == {l} {{ {done} = true; }} else if let Some(next) = {n}.checked_add({d}) {{ {n} = next; }} else {{ {done} = true; }} Some({v}) }} else {{ None }} }})"
            ));
        }
    }
}

/// Wide bounds must remain exact for single and product walks as well as locksteps.
fn range_bounds_use_wide_carrier(
    emitter: &ExprEmitter<'_, '_>,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
) -> bool {
    [Some(start), Some(end), step]
        .into_iter()
        .flatten()
        .filter_map(|bound| bound.ty)
        .map(|ty| type_to_rust(emitter.codegen, ty, emitter.types))
        .any(|ty| matches!(ty.as_str(), "u64" | "i128" | "u128" | "faber::Magnus"))
}

pub(in crate::expr) fn range_uses_wide_carrier(
    emitter: &ExprEmitter<'_, '_>,
    range: &HirExpression,
) -> bool {
    match &range.kind {
        HirExpressionKind::Range {
            start, end, step, ..
        } => range_bounds_use_wide_carrier(emitter, start, end, step.as_deref()),
        _ => false,
    }
}

fn write_wide_range_walker_tail(emitter: &mut ExprEmitter<'_, '_>, scope: u32, kind: HirRangeKind) {
    let s = emitter.codegen.temp_name('s', scope);
    let e = emitter.codegen.temp_name('e', scope);
    let d = emitter.codegen.temp_name('d', scope);
    let n = emitter.codegen.temp_name('n', scope);
    let cmp_up = if kind == HirRangeKind::Inclusive {
        "<="
    } else {
        "<"
    };
    let cmp_down = if kind == HirRangeKind::Inclusive {
        ">="
    } else {
        ">"
    };
    emitter.writer.write(&format!(
        "let mut {n} = {s}.clone(); let {e} = {e}.clone(); let {d} = {d}.clone(); std::iter::from_fn(move || {{ if if {d} > faber::Magnus::zero() {{ {n} {cmp_up} {e} }} else {{ {n} {cmp_down} {e} }} {{ let __v = {n}.clone(); {n} = &{n} + &{d}; Some(__v) }} else {{ None }} }})"
    ));
}

fn write_wide_range_binder_iterator_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    binding: DefId,
    source: Option<&HirExpression>,
) {
    let Some(ty) = range_binder_type(emitter, binding, source) else {
        return;
    };
    if super::super::big_integer_int::is_inf_type(emitter.types, ty) {
        return;
    }
    let carrier = integer_carrier_for_type(emitter, ty).unwrap_or("i64");
    let conversion = if carrier.starts_with('u') {
        "to_u128"
    } else {
        "to_i128"
    };
    emitter.writer.write(&format!(
        ".map(|__v| __v.{conversion}().unwrap() as {carrier})"
    ));
}

/// Cartesian `itera ab` range-product walk (NR-4, nary-range-walk).
///
/// The faithful equivalent of the NR-3 MIR product: every axis's extents
/// evaluate exactly once, in source order, before the walk starts (extents
/// live outside the binder scope), then one lazy range walk per axis nests
/// first-range-outermost and later ranges inward. Each axis keeps the
/// single-range endpoint/step semantics through the shared extent/walker
/// helpers; `perge`/`rumpe` lower to the innermost `for` naturally. No
/// equal-length guard, shared index, or truncation is installed.
pub(in crate::expr) fn generate_range_product_for_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    ranges: &[HirExpression],
    bindings: &[(DefId, radix_lexer::Symbol)],
    block: &HirBlock,
) -> Result<(), CodegenError> {
    // Only `Intervallum` members reach Rust codegen (the mixed-source law
    // declines earlier at check); anything else fails closed, never a
    // guessed walk — mirroring the MIR decline.
    let mut members = Vec::with_capacity(ranges.len());
    for range in ranges {
        let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            descending,
            ..
        } = &range.kind
        else {
            return Err(CodegenError {
                message: "itera range product members must be intervallum ranges".to_owned(),
                args: vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "rust_range_product_member_not_intervallum",
                )],
            });
        };
        members.push((
            start.as_ref(),
            end.as_ref(),
            step.as_deref(),
            *kind,
            *descending,
        ));
    }
    if members.len() != bindings.len() || members.is_empty() {
        return Err(CodegenError {
            message: "itera range product needs one binder per range".to_owned(),
            args: Vec::new(),
        });
    }

    emitter.writer.writeln("{");
    emitter.writer.indent();
    // Temp hygiene seeds from the binder DefIds (the lockstep emitter's
    // precedent), so nested products can never collide on extent names.
    for ((start, end, step, kind, descending), (binding, _)) in members.iter().zip(bindings) {
        if range_bounds_use_wide_carrier(emitter, start, end, *step) {
            write_wide_range_extent_lets(
                emitter,
                binding.0,
                start,
                end,
                *step,
                *descending,
                *kind,
            )?;
        } else {
            write_range_extent_lets_with_emitter(
                emitter,
                binding.0,
                start,
                end,
                *step,
                *descending,
                *kind,
            )?;
        }
        emitter.writer.writeln(";");
    }
    let mut interval_count = 0;
    for ((start, end, _, kind, _), (binding, _)) in members.iter().zip(bindings) {
        if let Some(interval) = range_bounds_interval(emitter, start, end, *kind, *binding, false) {
            emitter
                .codegen
                .push_range_binder_interval(*binding, interval);
            interval_count += 1;
        }
    }
    let result = write_range_product_walk(emitter, &members, bindings, block);
    for _ in 0..interval_count {
        emitter.codegen.pop_range_binder_interval();
    }
    result?;
    emitter.writer.dedent();
    emitter.writer.writeln("}");
    Ok(())
}

fn write_range_product_walk(
    emitter: &mut ExprEmitter<'_, '_>,
    members: &[(
        &HirExpression,
        &HirExpression,
        Option<&HirExpression>,
        HirRangeKind,
        bool,
    )],
    bindings: &[(DefId, radix_lexer::Symbol)],
    block: &HirBlock,
) -> Result<(), CodegenError> {
    let innermost = bindings.len() - 1;
    for (position, ((start, end, step, kind, descending), (binding, _))) in
        members.iter().zip(bindings).enumerate()
    {
        emitter
            .writer
            .write(for_binder_prefix(emitter.codegen, *binding));
        emitter.writer.write(emitter.codegen.resolve_def(*binding));
        emitter.writer.write(" in { ");
        let kind = if *descending {
            HirRangeKind::Inclusive
        } else {
            *kind
        };
        let wide = range_bounds_use_wide_carrier(emitter, start, end, *step);
        if wide {
            write_wide_range_walker_tail(emitter, binding.0, kind);
        } else {
            write_range_walker_tail_with_emitter(emitter, binding.0, kind);
        }
        emitter.writer.write(" }");
        if wide {
            write_wide_range_binder_iterator_conversion(emitter, *binding, None);
        } else {
            write_range_binder_iterator_conversion(emitter, *binding);
        }
        if position == innermost {
            emitter.writer.write(" ");
            generate_plain_loop_body(emitter, block)?;
        } else {
            emitter.writer.writeln(" {");
            emitter.writer.indent();
        }
    }
    for _ in 0..innermost {
        emitter.writer.newline();
        emitter.writer.dedent();
        emitter.writer.writeln("}");
    }
    Ok(())
}

fn range_binder_type(
    emitter: &ExprEmitter<'_, '_>,
    binding: DefId,
    source: Option<&HirExpression>,
) -> Option<TypeId> {
    if let Some(ty) = emitter.codegen.binding_type(binding) {
        return Some(ty);
    }
    let source_ty = source?.ty?;
    match type_from_id(source_ty, emitter.types) {
        Type::Range(bound, _) => Some(bound),
        _ => None,
    }
}

/// The Rust carrier type of a range binder when it differs from the `i64`
/// range iterator's yielded item (`None` when the binder is already `i64` or
/// `inf`, which uses `Magnus::from_i64`).
pub(in crate::expr) fn integer_carrier_for_type(
    emitter: &ExprEmitter<'_, '_>,
    ty: TypeId,
) -> Option<&'static str> {
    if super::super::big_integer_int::is_inf_type(emitter.types, ty) {
        return None;
    }
    let width = match type_from_id(ty, emitter.types) {
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => width,
        _ => return None,
    };
    let carrier = crate::types::numeric_carrier_rust_type(width);
    (carrier != "i64").then_some(carrier)
}

/// Convert each `i64` item yielded by a range iterator to the binder's
/// declared Rust carrier when the binder is `inf` or a non-`i64` integer.
fn write_range_binder_iterator_conversion(emitter: &mut ExprEmitter<'_, '_>, binding: DefId) {
    let Some(ty) = range_binder_type(emitter, binding, None) else {
        return;
    };
    if super::super::big_integer_int::is_inf_type(emitter.types, ty) {
        emitter.writer.write(".map(faber::Magnus::from_i64)");
    } else if let Some(carrier) = integer_carrier_for_type(emitter, ty) {
        emitter
            .writer
            .write(&format!(".map(|__v| __v as {carrier})"));
    }
}

/// Convert a fast range loop's i64 local to the ordinary binder carrier.
pub(super) fn write_range_binder_value_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    binding: DefId,
) {
    let Some(ty) = range_binder_type(emitter, binding, None) else {
        return;
    };
    let name = emitter.codegen.resolve_def(binding).to_owned();
    if let Some(carrier) = integer_carrier_for_type(emitter, ty) {
        emitter
            .writer
            .write(&format!("let {name} = {name} as {carrier}; "));
    }
}

pub(in crate::expr) fn range_value_uses_magnus(
    emitter: &ExprEmitter<'_, '_>,
    range_ty: Option<TypeId>,
    parts: Option<(&HirExpression, &HirExpression, Option<&HirExpression>)>,
) -> bool {
    range_ty.is_some_and(|ty| match type_from_id(ty, emitter.types) {
        Type::Range(bound, _) => super::super::big_integer_int::is_inf_type(emitter.types, bound),
        _ => false,
    }) || parts.is_some_and(|(start, end, step)| {
        super::super::big_integer_int::is_inf_expr(emitter, start)
            || super::super::big_integer_int::is_inf_expr(emitter, end)
            || step.is_some_and(|s| super::super::big_integer_int::is_inf_expr(emitter, s))
    })
}

/// The value-level range construction. A stored stepped range carries its
/// stride into the carrier (`exclusive_per`/`inclusive_per`) so every
/// consumer — walk, `intra`, length — strides exactly like the same step
/// written inline; an unstepped range keeps the step-1 constructors.
pub(in crate::expr) fn generate_range_value_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    kind: HirRangeKind,
    range_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if range_value_uses_magnus(emitter, range_ty, Some((start, end, step))) {
        if let Some(step) = step {
            emitter.writer.write("{ let __range_start = ");
            super::super::big_integer_int::write_owned(emitter, start)?;
            emitter.writer.write("; let __range_end = ");
            super::super::big_integer_int::write_owned(emitter, end)?;
            emitter.writer.write("; let __range_step = ");
            super::super::big_integer_int::write_owned(emitter, step)?;
            emitter.writer.write("; faber::trap::require(__range_step > faber::Magnus::zero(), faber::Trap::RangeStep); ");
            write_range_constructor(emitter, kind, true);
            emitter
                .writer
                .write("(__range_start, __range_end, __range_step) }");
        } else {
            write_range_constructor(emitter, kind, false);
            emitter.writer.write("(");
            super::super::big_integer_int::write_owned(emitter, start)?;
            emitter.writer.write(", ");
            super::super::big_integer_int::write_owned(emitter, end)?;
            emitter.writer.write(")");
        }
        return Ok(());
    }
    // A signed stride may accompany an unsigned range. Validate it before
    // converting, and preserve the source evaluation order even for empty ranges.
    let mixed_step = step.and_then(|step| {
        let end_ty = end.ty?;
        let step_ty = step.ty?;
        let end_carrier = crate::types::type_to_rust(emitter.codegen, end_ty, emitter.types);
        let step_carrier = crate::types::type_to_rust(emitter.codegen, step_ty, emitter.types);
        (end_carrier != step_carrier).then_some(end_carrier)
    });
    if let (Some(_), Some(step)) = (&mixed_step, step) {
        emitter.writer.write("{ let __range_start = ");
        emitter.expr_unwrapped(start)?;
        emitter.writer.write("; let __range_end = ");
        emitter.expr_unwrapped(end)?;
        emitter.writer.write("; let __range_step = ");
        emitter.expr_unwrapped(step)?;
        emitter
            .writer
            .write("; faber::trap::require(__range_step > 0, faber::Trap::RangeStep); ");
    }
    write_range_constructor(emitter, kind, step.is_some());
    emitter.writer.write("(");
    if let Some(carrier) = mixed_step {
        emitter
            .writer
            .write("__range_start, __range_end, faber::trap::ok(");
        emitter.writer.write(&carrier);
        emitter
            .writer
            .write("::try_from(__range_step), faber::Trap::RangeStep)) }");
    } else {
        emitter.expr_unwrapped(start)?;
        emitter.writer.write(", ");
        emitter.expr_unwrapped(end)?;
        if let Some(step) = step {
            emitter.writer.write(", ");
            emitter.expr_unwrapped(step)?;
        }
        emitter.writer.write(")");
    }
    Ok(())
}

pub(in crate::expr) fn write_range_constructor(
    emitter: &mut ExprEmitter<'_, '_>,
    kind: HirRangeKind,
    stepped: bool,
) {
    emitter.writer.write("faber::Intervallum::");
    match (kind, stepped) {
        (HirRangeKind::Exclusive, false) => emitter.writer.write("exclusive"),
        (HirRangeKind::Inclusive, false) => emitter.writer.write("inclusive"),
        (HirRangeKind::Exclusive, true) => emitter.writer.write("exclusive_per"),
        (HirRangeKind::Inclusive, true) => emitter.writer.write("inclusive_per"),
    }
}
