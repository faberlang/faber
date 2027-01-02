//! Rust statement emission inside generated function bodies.
//!
//! This module owns the statement-level boundary between HIR control flow and
//! Rust syntax. Declarations decide whether a function returns plain `T` or a
//! failable `Result`; expression lowering decides how calls, throws, and
//! target constructs render. Statement emission threads that context through
//! local bindings, expression statements, explicit `redde`, and loop control.
//!
//! INVARIANTS
//! ==========
//! - `redde` wraps values in `Ok(...)` only when the surrounding declaration is
//!   failable and is not the generated entry context.
//! - Expression statements and local initializers preserve the current error
//!   propagation mode so failable calls can append `?` where expression
//!   lowering permits it.
//! - `ad` lowers through a temporary unresolved-capability dispatcher. The
//!   Rust path compiles permissively, then fails explicitly at runtime unless
//!   a later host/provider path supplies a real route.
//! - Entry contexts suppress Result propagation because entry throws are
//!   rendered as panic paths by expression lowering.
//! - Local annotations come from the semantic type table. Optional-storage
//!   initializer emission only bridges Rust `Option<T>` constructor syntax for
//!   source forms already known to target optional storage; it does not repair
//!   missing type information.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Long emitters stay single-scan by design.
// ABI-flagged emitter params.
#![allow(clippy::too_many_lines, clippy::fn_params_excessive_bools)]
use crate::expr::call::{generate_tuus_cursor_local_init, live_tuus_cursor_rust_type};
use crate::expr::{ExprEmitPolicy, ExprEmitter, expr_requires_narrowed_option_unwrap};
use crate::intrinsics::IntrinsicReturnKind;
use crate::module::RustCodegen;
use crate::runtime_spelling::runtime_helper;
use crate::scratch::Scratch;
use crate::type_shape::{
    option_inner_or_self, optional_ref_value_type, optional_value_type, type_from_id,
    type_id_is_dynamic_value, type_id_is_option, type_id_is_promise, type_id_is_value,
};
use crate::types::{boxed_dyn_interface_target, owned_type_to_rust, type_to_rust};
use handroll::FxHashSet;
use radix_codegen_shared::CodeWriter;
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::runtime_api::GEN_SEND_OR_DROP;
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::HirVisitor;
use radix_hir::{
    DefId, HirConversionTarget, HirExpression, HirExpressionKind, HirForMode, HirGuard, HirId,
    HirIncDecOp, HirLiteral, HirLocal, HirParam, HirRangeKind, HirStatement, HirStatementKind,
};
use radix_intrinsics::IntrinsicId;
use radix_types::{IndexExpr, Primitive, RuntimeExtentId, Type, TypeId, TypeTable};

/// Emit one Rust statement from HIR.
///
/// The three context flags are declaration-owned policy threaded through
/// statement and expression emission: whether this function has a `Result`
/// signature, whether the statement lives under the entry wrapper, and whether
/// expression-level error propagation is temporarily disabled by a handled form.
///
/// # Errors
///
/// Returns [`CodegenError`] when a target gap, unsupported lowering
/// combination, or internal pipeline violation is discovered during emission.
pub fn generate_stmt(
    codegen: &RustCodegen<'_>,
    stmt: &HirStatement,
    types: &TypeTable,
    writer: &mut CodeWriter,
    in_failable_fn: bool,
    in_entry: bool,
    suppress_error_propagation: bool,
) -> Result<(), CodegenError> {
    let policy = ExprEmitPolicy::new(in_failable_fn, in_entry, suppress_error_propagation);
    generate_stmt_hygienic(codegen, stmt, types, writer, policy, None)
}

pub(crate) fn generate_stmt_with_async_materialization(
    codegen: &RustCodegen<'_>,
    stmt: &HirStatement,
    types: &TypeTable,
    writer: &mut CodeWriter,
    in_failable_fn: bool,
    in_entry: bool,
    suppress_error_propagation: bool,
    async_materialization: bool,
) -> Result<(), CodegenError> {
    let policy = ExprEmitPolicy::new(in_failable_fn, in_entry, suppress_error_propagation)
        .with_async_materialization(async_materialization);
    generate_stmt_hygienic(codegen, stmt, types, writer, policy, None)
}

pub(super) fn generate_handled_stmt(
    codegen: &RustCodegen<'_>,
    stmt: &HirStatement,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
) -> Result<(), CodegenError> {
    generate_stmt_hygienic(codegen, stmt, types, writer, policy, None)
}

/// The closing `redde` of a handled result block with no `Ok(..)` tail: its
/// `break 'fac_result Ok::<T, E>(..)` carries the block's `Result` type, so the
/// block needs no `let ok: Result<T, E>` binding to pin inference.
pub(super) fn generate_handled_ascribed_redde(
    codegen: &RustCodegen<'_>,
    value: Option<&HirExpression>,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
    ascription: (&str, &str),
) -> Result<(), CodegenError> {
    generate_redde(codegen, value, types, writer, policy, Some(ascription))
}

/// Entry-body statement emission with local-binding hygiene facts
/// (SCR-09P-04): same signature shape as
/// [`generate_stmt_with_async_materialization`], but the caller has already
/// collected whole-body facts so binding sites can prove mutability and
/// elision for script-style entry bodies.
pub(crate) fn generate_stmt_with_hygiene(
    codegen: &RustCodegen<'_>,
    stmt: &HirStatement,
    types: &TypeTable,
    writer: &mut CodeWriter,
    in_failable_fn: bool,
    in_entry: bool,
    suppress_error_propagation: bool,
    async_materialization: bool,
    hygiene: &LocalUseFacts,
) -> Result<(), CodegenError> {
    let policy = ExprEmitPolicy::new(in_failable_fn, in_entry, suppress_error_propagation)
        .with_async_materialization(async_materialization);
    generate_stmt_hygienic(codegen, stmt, types, writer, policy, Some(hygiene))
}

/// Statement emission under a caller-built policy with hygiene facts
/// (SCR-09P-04): preserves every policy flag (handled-result label, entry
/// posture) while feeding whole-scope binding facts to binding sites.
pub(crate) fn generate_stmt_with_policy_and_hygiene(
    codegen: &RustCodegen<'_>,
    stmt: &HirStatement,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
    hygiene: &LocalUseFacts,
) -> Result<(), CodegenError> {
    generate_stmt_hygienic(codegen, stmt, types, writer, policy, Some(hygiene))
}

/// Whether a statement-position expression renders as a Rust block-like
/// statement (`if`/`match`/loop/block), which needs no trailing semicolon.
fn stmt_expr_is_block_like(kind: &HirExpressionKind) -> bool {
    matches!(
        kind,
        HirExpressionKind::If { .. }
            | HirExpressionKind::Match { .. }
            | HirExpressionKind::For{ .. }
            | HirExpressionKind::ForLockstep { .. }
            | HirExpressionKind::ForRange { .. }
            | HirExpressionKind::Block(_)
            // `fac`/`cape` (Handled) and `capta` (Trap) render as trailing
            // `match { ... }` / block forms — block-like in statement position.
            | HirExpressionKind::Handled { .. }
            | HirExpressionKind::Trap(_)
    )
}

/// Emit a function-body statement sequence, converting a trailing `redde`
/// (and a collapsible `let`-then-`redde` pair) into the block's tail
/// expression (SCR-09P-02).
///
/// `allow_tail_expression` is the caller's statement that this block is a
/// value-position function body: not a generator body, not breakable-wrapped,
/// and carrying no separate tail expression of its own. Early-exit semantics
/// are preserved because only the final statement converts — every `redde`
/// that is not the last statement keeps its `return`, and diverging contexts
/// (entry wrappers, handled-result labels, labeled break scopes) never
/// convert.
///
/// Sets `tail_consumed` to `true` when the trailing `redde` was consumed as
/// the tail expression, so the caller must not append its own unit tail.
pub(crate) fn generate_statements_with_fn_tail(
    codegen: &RustCodegen<'_>,
    stmts: &[HirStatement],
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
    allow_tail_expression: bool,
    tail_consumed: &mut bool,
    hygiene: &LocalUseFacts,
) -> Result<(), CodegenError> {
    let hygiene = Some(hygiene);
    if allow_tail_expression && redde_tail_eligible(&policy) {
        if let Some((head, _local, init)) = collapsible_let_return(stmts) {
            for (index, stmt) in head.iter().enumerate() {
                generate_stmt_sequence_item(
                    codegen,
                    stmt,
                    &head[..index],
                    head.get(index + 1),
                    types,
                    writer,
                    policy,
                    true,
                    hygiene,
                )?;
            }
            write_fn_tail_redde_value(codegen, Some(init), types, writer, policy)?;
            *tail_consumed = true;
            return Ok(());
        }
        if let Some((head, redde_value)) = split_trailing_redde(stmts) {
            for (index, stmt) in head.iter().enumerate() {
                generate_stmt_sequence_item(
                    codegen,
                    stmt,
                    &head[..index],
                    head.get(index + 1),
                    types,
                    writer,
                    policy,
                    true,
                    hygiene,
                )?;
            }
            write_fn_tail_redde_value(codegen, redde_value, types, writer, policy)?;
            *tail_consumed = true;
            return Ok(());
        }
    }
    // A trailing `discerne` or `fac`/`cape` statement of a non-failable body is
    // the function's value: its arms may write their `redde` as the arm value.
    let tail_expr_id = match stmts.last().map(|stmt| &stmt.kind) {
        Some(HirStatementKind::Expr(expr))
            if allow_tail_expression
                && redde_tail_eligible(&policy)
                && matches!(
                    expr.kind,
                    HirExpressionKind::Match { .. } | HirExpressionKind::Handled { .. }
                ) =>
        {
            Some(expr.id)
        }
        _ => None,
    };
    for (index, stmt) in stmts.iter().enumerate() {
        let stmt_policy = match tail_expr_id {
            Some(id) if index + 1 == stmts.len() => policy.with_fn_tail_expr(id),
            _ => policy,
        };
        generate_stmt_sequence_item(
            codegen,
            stmt,
            &stmts[..index],
            stmts.get(index + 1),
            types,
            writer,
            stmt_policy,
            true,
            hygiene,
        )?;
    }
    Ok(())
}

/// Emit one statement in a lexical sequence. Bulk fills are limited to
/// consecutive fresh lists and invariant scalar values; capacity reservation
/// remains an independent optional fallback for the existing append case.
pub(crate) fn generate_stmt_sequence_item(
    codegen: &RustCodegen<'_>,
    stmt: &HirStatement,
    preceding: &[HirStatement],
    following: Option<&HirStatement>,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
    reserve_capacity: bool,
    hygiene: Option<&LocalUseFacts>,
) -> Result<(), CodegenError> {
    if preceding
        .last()
        .is_some_and(|previous| evacuated_list_field(previous, stmt, types).is_some())
    {
        return Ok(());
    }
    if let Some((local, place)) = following.and_then(|next| evacuated_list_field(stmt, next, types))
    {
        writer.write("let ");
        writer.write(&codegen.rust_binding_ident(local.def_id, local.name));
        writer.write(": ");
        if let Some(ty) = local.ty {
            writer.write(&local_type_to_rust(codegen, local, ty, types));
        }
        writer.write(" = std::mem::take(");
        let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
        crate::expr::write_alias_place_borrow(&mut emitter, place, true)?;
        emitter.writer.writeln(");");
        return Ok(());
    }
    if let Some(fills) = counted_list_fill_candidates(codegen, preceding, stmt, types)
        && let HirStatementKind::Expr(loop_expr) = &stmt.kind
    {
        let mut emitter = ExprEmitter::new(codegen, types, writer, policy)
            .with_counted_list_reservation((fills[0].0.def_id, fills[0].0.name, stmt.id.0))
            .with_counted_list_fill(
                fills
                    .iter()
                    .map(|(local, _)| (local.def_id, local.name))
                    .collect(),
            );
        emitter.expr(loop_expr)?;
        emitter.writer.ensure_line_start();
        return Ok(());
    }
    if reserve_capacity
        && let Some(local) = counted_list_append_candidate(codegen, preceding.last(), stmt, types)
        && let HirStatementKind::Expr(loop_expr) = &stmt.kind
    {
        let mut emitter = ExprEmitter::new(codegen, types, writer, policy)
            .with_counted_list_reservation((local.def_id, local.name, stmt.id.0));
        emitter.expr(loop_expr)?;
        emitter.writer.ensure_line_start();
        return Ok(());
    }
    generate_stmt_hygienic(codegen, stmt, types, writer, policy, hygiene)
}

/// An immediate empty-list replacement can transfer the old field storage to
/// the immutable alias without borrowing the field across its replacement.
/// Restrict the place to a single field of a named root: evaluating either
/// occurrence then has no indexing, calls, or other observable effects.
pub(crate) fn evacuated_list_field<'a>(
    bind: &'a HirStatement,
    reset: &HirStatement,
    types: &TypeTable,
) -> Option<(&'a HirLocal, &'a HirExpression)> {
    let HirStatementKind::Local(local) = &bind.kind else {
        return None;
    };
    if local.mutable || local.runtime_provided {
        return None;
    }
    let ty = local.ty?;
    if types.peel_access_marker(ty).0.is_some()
        || !matches!(type_from_id(ty, types), Type::Array(_))
    {
        return None;
    }
    let place = local.init.as_ref()?;
    let HirExpressionKind::Field(base, field) = &place.kind else {
        return None;
    };
    let HirExpressionKind::Path(root) = base.kind else {
        return None;
    };
    if place.ty != Some(ty) {
        return None;
    }
    let HirStatementKind::Expr(expr) = &reset.kind else {
        return None;
    };
    let HirExpressionKind::Assign(target, value) = &expr.kind else {
        return None;
    };
    let HirExpressionKind::Field(target_base, target_field) = &target.kind else {
        return None;
    };
    if *target_field != *field
        || !matches!(target_base.kind, HirExpressionKind::Path(id) if id == root)
        || target.ty != Some(ty)
        || !matches!(&value.kind, HirExpressionKind::Array(elements) if elements.is_empty())
    {
        return None;
    }
    Some((local, place))
}

fn counted_list_fill_candidates<'a>(
    codegen: &RustCodegen<'_>,
    preceding: &'a [HirStatement],
    stmt: &'a HirStatement,
    types: &TypeTable,
) -> Option<Vec<(&'a HirLocal, &'a HirExpression)>> {
    let HirStatementKind::Expr(loop_expr) = &stmt.kind else {
        return None;
    };
    let HirExpressionKind::For {
        mode: HirForMode::Range,
        iter,
        guard: None,
        filter: None,
        body,
        filum: None,
        ..
    } = &loop_expr.kind
    else {
        return None;
    };
    counted_list_fill_range_bounds(iter)?;
    if body.expr.is_some() || body.statements.is_empty() {
        return None;
    }

    let mut fresh = Vec::new();
    for previous in preceding.iter().rev() {
        let HirStatementKind::Local(local) = &previous.kind else {
            break;
        };
        if !fresh_empty_mutable_list(local, types) {
            break;
        }
        fresh.push(local);
    }
    if fresh.len() != body.statements.len() {
        return None;
    }
    fresh.reverse();

    let mut fills: Vec<(&'a HirLocal, &'a HirExpression)> = Vec::with_capacity(fresh.len());
    for append_stmt in &body.statements {
        let HirStatementKind::Expr(append) = &append_stmt.kind else {
            return None;
        };
        let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &append.kind else {
            return None;
        };
        if IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method))
            != Some(IntrinsicId::Append)
            || args.len() != 1
        {
            return None;
        }
        let HirExpressionKind::Path(def_id) = receiver.kind else {
            return None;
        };
        let local = fresh.iter().copied().find(|local| local.def_id == def_id)?;
        let Some(Type::Array(element_ty)) = local.ty.map(|ty| type_from_id(ty, types)) else {
            return None;
        };
        if codegen.shared_capture(def_id).is_some()
            || fills.iter().any(|(already, _)| already.def_id == def_id)
            || !counted_list_fill_value(&args[0].expr, element_ty, types, preceding, Some(codegen))
        {
            return None;
        }
        fills.push((local, &args[0].expr));
    }
    (fills.len() == fresh.len()).then_some(fills)
}

/// Whole-list replacement requires a zero-based, default-step exclusive
/// range whose endpoint cannot mutate the fresh lists before the fill. Keep
/// calls and other unproved expressions on the ordinary append path.
pub(crate) fn counted_list_fill_range_bounds(
    iter: &HirExpression,
) -> Option<(&HirExpression, &HirExpression)> {
    let HirExpressionKind::Range {
        start,
        end,
        step: None,
        kind: HirRangeKind::Exclusive,
        descending: false,
        ..
    } = &iter.kind
    else {
        return None;
    };
    if !matches!(start.kind, HirExpressionKind::Literal(HirLiteral::Int(0)))
        || !matches!(
            end.kind,
            HirExpressionKind::Literal(HirLiteral::Int(_)) | HirExpressionKind::Path(_)
        )
    {
        return None;
    }
    Some((start, end))
}

fn fresh_empty_mutable_list(local: &HirLocal, types: &TypeTable) -> bool {
    local.mutable
        && !local.runtime_provided
        && local.init.as_ref().is_some_and(|init| {
            matches!(init.kind, HirExpressionKind::Empty)
                || matches!(&init.kind, HirExpressionKind::Array(elements) if elements.is_empty())
        })
        && matches!(
            local.ty.map(|ty| type_from_id(ty, types)),
            Some(Type::Array(_))
        )
}

/// A zero-based, exclusive, default-step implied walk appends one numeral per
/// iteration. It can reserve the nonnegative endpoint directly; explicit
/// ranges retain the general bidirectional sizing path.
fn counted_list_append_candidate<'a>(
    codegen: &RustCodegen<'_>,
    previous: Option<&'a HirStatement>,
    stmt: &'a HirStatement,
    types: &TypeTable,
) -> Option<&'a HirLocal> {
    let HirStatementKind::Local(local) = &previous?.kind else {
        return None;
    };
    if !fresh_empty_mutable_list(local, types) {
        return None;
    }
    let Some(Type::Array(element_ty)) = local.ty.map(|ty| type_from_id(ty, types)) else {
        return None;
    };
    let HirStatementKind::Expr(loop_expr) = &stmt.kind else {
        return None;
    };
    let HirExpressionKind::For {
        mode: HirForMode::Range,
        binding,
        iter,
        guard: None,
        filter: None,
        body,
        filum: None,
        ..
    } = &loop_expr.kind
    else {
        return None;
    };
    let HirExpressionKind::Range {
        start,
        end: _,
        step: None,
        kind: HirRangeKind::Exclusive,
        implied_start: true,
        ..
    } = &iter.kind
    else {
        return None;
    };
    if !matches!(start.kind, HirExpressionKind::Literal(HirLiteral::Int(0)))
        || body.expr.is_some()
        || body.statements.len() != 1
    {
        return None;
    }
    let HirStatementKind::Expr(append) = &body.statements[0].kind else {
        return None;
    };
    let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &append.kind else {
        return None;
    };
    // HIR stores the catalog spelling; the reader locale maps authored `append`
    // to this method identity before code generation.
    if IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method)) != Some(IntrinsicId::Append)
        || args.len() != 1
        || !matches!(receiver.kind, HirExpressionKind::Path(def_id) if def_id == local.def_id)
    {
        return None;
    }
    if counted_list_fill_value(&args[0].expr, element_ty, types, &[], None) {
        return Some(local);
    }
    if !matches!(args[0].expr.kind, HirExpressionKind::Path(value_def) if value_def == *binding)
        || !matches!(
            type_from_id(element_ty, types),
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
        )
    {
        return None;
    }
    Some(local)
}

/// Repeat literals or stored immutable scalar locals, not their initializers.
fn counted_list_fill_value(
    value: &HirExpression,
    element_ty: TypeId,
    types: &TypeTable,
    preceding: &[HirStatement],
    codegen: Option<&RustCodegen<'_>>,
) -> bool {
    let invariant = match value.kind {
        HirExpressionKind::Literal(_) => true,
        HirExpressionKind::Path(id) => {
            invariant_fill_scalar(element_ty, types)
                && codegen.is_some_and(|cg| {
                    !cg.captured_values.contains(&id) && cg.shared_capture(id).is_none()
                })
                && preceding.iter().any(|stmt| {
                    matches!(&stmt.kind, HirStatementKind::Local(local)
                        if local.def_id == id && !local.mutable && !local.runtime_provided
                            && local.init.is_some() && !local.is_await
                            && local.ty.is_some_and(|ty| types.equals(ty, element_ty)))
                })
        }
        _ => false,
    };
    if !invariant
        || !value
            .ty
            .is_some_and(|value_ty| types.equals(value_ty, element_ty))
    {
        return false;
    }
    matches!(
        value.ty.map(|ty| type_from_id(ty, types)),
        Some(
            Type::Primitive(
                Primitive::Int
                    | Primitive::Signed
                    | Primitive::Unsigned
                    | Primitive::Float
                    | Primitive::Bool,
            ) | Type::SizedNumeric(..)
                | Type::Bits(_)
                | Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::RangedInt { .. }
                | Type::PolicyFloat(..)
                | Type::RangedFloat { .. }
        )
    )
}

// Match the C fill's scalar carriers for the newly admitted local reads.
fn invariant_fill_scalar(ty: TypeId, types: &TypeTable) -> bool {
    use radix_types::NumericWidth::{F32, F64, I8, I16, I32, I64, U8, U16, U32, U64};
    match types.get(ty) {
        Type::Alias(_, inner) => invariant_fill_scalar(*inner, types),
        Type::Primitive(
            Primitive::Int
            | Primitive::Signed
            | Primitive::Unsigned
            | Primitive::Float
            | Primitive::Bool,
        ) => true,
        Type::SizedNumeric(Primitive::Int, I8 | I16 | I32 | I64 | U8 | U16 | U32 | U64)
        | Type::SizedNumeric(Primitive::Float, F32 | F64)
        | Type::ModularWord(I8 | I16 | I32 | I64 | U8 | U16 | U32 | U64)
        | Type::SaturatingWord(I8 | I16 | I32 | I64 | U8 | U16 | U32 | U64) => true,
        Type::Bits(width) => !width.is_non_byte(),
        _ => false,
    }
}

/// SCR-09P-04/C4 local binding facts for one function body: how often each
/// local is read and assigned, plus which direct stores are provably dead.
/// `LocalUseFacts::collect` walks the whole body (statements plus tail
/// expression, nested blocks included); emission consults it at binding sites
/// to emit `mut` only on proven mutable use, elide genuinely unused bindings,
/// and discard stores whose values have no later read.
pub struct LocalUseFacts {
    reads: handroll::FxHashMap<DefId, u32>,
    assigns: handroll::FxHashMap<DefId, u32>,
    receivers: handroll::FxHashSet<DefId>,
    dead_stores: handroll::FxHashSet<HirId>,
    dead_assigns: handroll::FxHashMap<DefId, u32>,
    /// Nil-guard statements (`si x est nihil { …exit… }`) keyed by the guard
    /// expression: every occurrence of the guarded binding in the rest of the
    /// block, with the occurrence's type.
    guard_uses: handroll::FxHashMap<HirId, Vec<(HirId, Option<TypeId>)>>,
}

impl LocalUseFacts {
    #[must_use]
    pub fn collect(
        statements: &[HirStatement],
        tail: Option<&HirExpression>,
        types: &TypeTable,
    ) -> Self {
        let guard_uses = collect_guard_uses(statements, tail);
        Self::collect_inner(types, None, Some((statements, tail)), guard_uses)
    }

    /// Collect hygiene facts over a borrowed [`ForGuardView`] without
    /// materializing or cloning the loop tail.
    pub(crate) fn collect_for_guard_view(
        view: radix_codegen_shared::for_guards::ForGuardView<'_>,
        types: &TypeTable,
    ) -> Self {
        let guard_uses = collect_guard_uses_for_view(view);
        Self::collect_inner(types, Some(view), None, guard_uses)
    }

    fn collect_inner(
        types: &TypeTable,
        view: Option<radix_codegen_shared::for_guards::ForGuardView<'_>>,
        block: Option<(&[HirStatement], Option<&HirExpression>)>,
        guard_uses: handroll::FxHashMap<HirId, Vec<(HirId, Option<TypeId>)>>,
    ) -> Self {
        #[derive(Clone, Copy)]
        enum UseEvent {
            Read(DefId),
            Write {
                def_id: DefId,
                expr_id: HirId,
                elidable: bool,
                repeatable: bool,
                /// A field, element or deref write (`x.f ← v`, `x[i] ← v`):
                /// it overwrites part of the value, so the binding's earlier
                /// whole-value store still supplies every other part.
                partial: bool,
            },
        }

        struct Collector<'a> {
            reads: handroll::FxHashMap<DefId, u32>,
            assigns: handroll::FxHashMap<DefId, u32>,
            receivers: handroll::FxHashSet<DefId>,
            events: Vec<UseEvent>,
            /// Direct assignment statements are the only stores this unit can
            /// replace with evaluation of the RHS. Assignments nested in a
            /// value expression or block tail stay conservative.
            elidable_stores: handroll::FxHashSet<HirId>,
            /// Locals declared by the currently visited block. A nested block
            /// may assign an outer local, but its facts are not enough to
            /// prove that the outer binding can be collapsed.
            scope_defs: Vec<handroll::FxHashSet<DefId>>,
            /// Writes in a repeating construct are conservative barriers:
            /// the next iteration can read a value lexically before the
            /// store, even when the read appears before it in the HIR walk.
            loop_depth: u32,
            /// Closure nesting depth of the walk, and every def a closure
            /// body reads. A closure may run after any later store, so a
            /// store to a captured binding is never provably dead.
            closure_depth: u32,
            closure_reads: handroll::FxHashSet<DefId>,
            /// `DefId` of the local whose initializer is being walked. A
            /// `ConversioAssign`/`Assign` targeting the declared binding
            /// inside its own initializer (`sit T x ← expr`) is the
            /// binding itself, not a mutation: counting it would force `mut`
            /// on immutable bindings and block `let _` elision.
            init_target: Option<DefId>,
            /// Type table for figura reads: a runtime extent naming a scalar
            /// binding (`tf32[2, size n]`) reads that binding's value when
            /// the backend renders the shape.
            types: &'a TypeTable,
            /// Types whose figura reads were already recorded, so one type
            /// shared by many expressions records each binding read once.
            scanned_types: handroll::FxHashSet<TypeId>,
        }
        impl Collector<'_> {
            fn record_read(&mut self, def_id: DefId) {
                if self.closure_depth > 0 {
                    self.closure_reads.insert(def_id);
                }
                *self.reads.entry(def_id).or_default() += 1;
                self.events.push(UseEvent::Read(def_id));
            }

            /// Record a value read of every scalar binding named by a runtime
            /// extent in `ty`'s figura. Emission renders those extents as
            /// in-scope reads (`(n as i64)`), so the binding must keep its
            /// name and its live initializer instead of eliding to `let _`.
            fn record_figura_reads(&mut self, ty: Option<TypeId>) {
                let Some(ty) = ty else {
                    return;
                };
                if !self.scanned_types.insert(ty) {
                    return;
                }
                let (_, payload) = self.types.peel_access_marker(ty);
                match self.types.get(payload) {
                    Type::Tensor(_, shape) => self.record_extent_reads(*shape, 0),
                    Type::Vector(_, width) => self.record_extent_reads(*width, 0),
                    _ => {}
                }
            }

            fn record_extent_reads(&mut self, index: radix_types::IndexId, depth: usize) {
                if depth > self.types.index_count() {
                    return;
                }
                match self.types.get_index(index) {
                    IndexExpr::Runtime(
                        RuntimeExtentId::ScalarBinding(binding)
                        | RuntimeExtentId::TensorBindingAxis { binding, .. }
                        | RuntimeExtentId::TensorFieldAxis { binding, .. },
                    ) => self.record_read(*binding),
                    IndexExpr::Affine { base, .. } => {
                        self.record_extent_reads(*base, depth + 1);
                    }
                    IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                        self.record_extent_reads(*lhs, depth + 1);
                        self.record_extent_reads(*rhs, depth + 1);
                    }
                    IndexExpr::Divide { numerator, .. } => {
                        self.record_extent_reads(*numerator, depth + 1);
                    }
                    IndexExpr::Tuple(dims) => {
                        for dim in dims {
                            self.record_extent_reads(*dim, depth + 1);
                        }
                    }
                    _ => {}
                }
            }

            // Assignment targets count as a write, not an elision-safe read.
            // Visit only the expressions needed to compute a compound place:
            // an index is read, while the root of `x.f`/`x[i]` is the write
            // target. This distinction is the backbone for later liveness
            // decisions and prevents an initializer's own target from making
            // an otherwise unused binding appear live.
            fn visit_assignment_target(&mut self, target: &HirExpression) {
                match &target.kind {
                    HirExpressionKind::Path(_) => {}
                    HirExpressionKind::Field(base, _) => {
                        self.visit_assignment_target(base);
                    }
                    HirExpressionKind::Index(base, index) => {
                        self.visit_assignment_target(base);
                        self.visit_expr(index);
                    }
                    // Reading a pointer is required to assign through it;
                    // unlike a field/index root, `*x` uses the binding value.
                    HirExpressionKind::Deref(base) => self.visit_expr(base),
                    _ => self.visit_expr(target),
                }
            }

            // An increment/decrement both reads and writes its target. Keep
            // the place walk separate from assignment-only targets so an
            // indexed or field target is counted exactly once.
            fn visit_read_place(&mut self, target: &HirExpression) {
                match &target.kind {
                    HirExpressionKind::Path(def_id) => self.record_read(*def_id),
                    HirExpressionKind::Field(base, _) | HirExpressionKind::Deref(base) => {
                        self.visit_read_place(base);
                    }
                    HirExpressionKind::Index(base, index) => {
                        self.visit_read_place(base);
                        self.visit_expr(index);
                    }
                    _ => self.visit_expr(target),
                }
            }

            fn record_write(&mut self, target: &HirExpression, expr_id: HirId, elidable: bool) {
                let Some(def_id) = assign_target_root(target) else {
                    return;
                };
                if self.init_target == Some(def_id) {
                    return;
                }
                *self.assigns.entry(def_id).or_default() += 1;
                self.events.push(UseEvent::Write {
                    def_id,
                    expr_id,
                    elidable: elidable
                        && self
                            .scope_defs
                            .last()
                            .is_some_and(|defs| defs.contains(&def_id)),
                    // A nested block may not execute. Its write cannot kill
                    // liveness of an outer binding before the block.
                    repeatable: self.loop_depth > 0
                        || !self
                            .scope_defs
                            .last()
                            .is_some_and(|defs| defs.contains(&def_id)),
                    partial: !matches!(target.kind, HirExpressionKind::Path(_)),
                });
            }
        }
        impl radix_hir::visit::HirVisitor for Collector<'_> {
            fn visit_expr(&mut self, expr: &HirExpression) {
                self.record_figura_reads(expr.ty);
                let repeating = matches!(
                    &expr.kind,
                    HirExpressionKind::For { .. }
                        | HirExpressionKind::ForLockstep { .. }
                        | HirExpressionKind::ForRange { .. }
                        | HirExpressionKind::Reduction { .. }
                        | HirExpressionKind::Scan { .. }
                );
                if repeating {
                    self.loop_depth += 1;
                }
                match &expr.kind {
                    HirExpressionKind::Assign(target, value) => {
                        self.visit_assignment_target(target);
                        self.visit_expr(value);
                        self.record_write(target, expr.id, self.elidable_stores.contains(&expr.id));
                    }
                    HirExpressionKind::ConversionAssign {
                        target,
                        source,
                        recovery,
                        ..
                    } => {
                        self.visit_assignment_target(target);
                        self.visit_expr(source);
                        if let Some(recovery) = recovery {
                            self.visit_expr(recovery);
                        }
                        self.record_write(target, expr.id, self.elidable_stores.contains(&expr.id));
                    }
                    // A `varia` local that has any method called on it may be
                    // mutated through the receiver (`sort`, `ponde`, `auge`):
                    // keep `mut` for it even without an assignment fact.
                    HirExpressionKind::MethodCall(receiver, _, _, _, _) => {
                        if let Some(def_id) = assign_target_root(receiver) {
                            self.receivers.insert(def_id);
                        }
                        radix_hir::visit::walk_expr(self, expr);
                    }
                    // `sink ⇇ item` writes through the sink like a method call on
                    // it: a `varia` list sink keeps its `mut` (need 2fc3aac7).
                    HirExpressionKind::SinkInto { sink, .. } => {
                        if let Some(def_id) = assign_target_root(sink) {
                            self.receivers.insert(def_id);
                        }
                        radix_hir::visit::walk_expr(self, expr);
                    }
                    HirExpressionKind::Path(def_id) => self.record_read(*def_id),
                    HirExpressionKind::Closure(..) => {
                        self.closure_depth += 1;
                        radix_hir::visit::walk_expr(self, expr);
                        self.closure_depth -= 1;
                    }
                    _ => radix_hir::visit::walk_expr(self, expr),
                }
                if repeating {
                    self.loop_depth -= 1;
                }
            }

            fn visit_block(&mut self, block: &radix_hir::HirBlock) {
                self.scope_defs.push(handroll::FxHashSet::default());
                radix_hir::visit::walk_block(self, block);
                self.scope_defs.pop();
            }

            fn visit_stmt(&mut self, stmt: &HirStatement) {
                if let HirStatementKind::Local(local) = &stmt.kind {
                    if let Some(defs) = self.scope_defs.last_mut() {
                        defs.insert(local.def_id);
                    }
                    // The declared annotation's figura reads its runtime
                    // extents' bindings even when no initializer path does.
                    self.record_figura_reads(local.ty);
                    // Walk the initializer with the declared binding's own
                    // def-id suppressed as an assignment target (the init
                    // assigns the binding into existence).
                    if let Some(init) = &local.init {
                        let previous = self.init_target;
                        self.init_target = Some(local.def_id);
                        self.visit_expr(init);
                        self.init_target = previous;
                    }
                    return;
                }
                if let HirStatementKind::IncDec(inc_dec) = &stmt.kind {
                    self.visit_assignment_target(&inc_dec.target);
                    self.visit_read_place(&inc_dec.target);
                    self.record_write(&inc_dec.target, inc_dec.target.id, false);
                    return;
                }
                if let HirStatementKind::Expr(expr) = &stmt.kind
                    && is_direct_assignment_expr(expr)
                {
                    self.elidable_stores.insert(expr.id);
                }
                radix_hir::visit::walk_stmt(self, stmt);
            }
        }
        let mut collector = Collector {
            reads: handroll::FxHashMap::default(),
            assigns: handroll::FxHashMap::default(),
            receivers: handroll::FxHashSet::default(),
            events: Vec::new(),
            elidable_stores: handroll::FxHashSet::default(),
            scope_defs: vec![handroll::FxHashSet::default()],
            loop_depth: 0,
            closure_depth: 0,
            closure_reads: handroll::FxHashSet::default(),
            init_target: None,
            types,
            scanned_types: handroll::FxHashSet::default(),
        };
        if let Some(view) = view {
            for stmt in view.prelude {
                radix_hir::visit::HirVisitor::visit_stmt(&mut collector, stmt);
            }
            if let Some(guard) = view.guard {
                radix_hir::visit::HirVisitor::visit_expr(&mut collector, &guard.cond);
            }
            if let Some(filter) = view.filter {
                radix_hir::visit::HirVisitor::visit_expr(&mut collector, filter);
                collector.scope_defs.push(handroll::FxHashSet::default());
                for stmt in view.tail_statements {
                    radix_hir::visit::HirVisitor::visit_stmt(&mut collector, stmt);
                }
                if let Some(expr) = view.tail_expr {
                    radix_hir::visit::HirVisitor::visit_expr(&mut collector, expr);
                }
                collector.scope_defs.pop();
            } else {
                for stmt in view.tail_statements {
                    radix_hir::visit::HirVisitor::visit_stmt(&mut collector, stmt);
                }
                if let Some(expr) = view.tail_expr {
                    radix_hir::visit::HirVisitor::visit_expr(&mut collector, expr);
                }
            }
        } else if let Some((statements, tail)) = block {
            for stmt in statements {
                radix_hir::visit::HirVisitor::visit_stmt(&mut collector, stmt);
            }
            if let Some(expr) = tail {
                radix_hir::visit::HirVisitor::visit_expr(&mut collector, expr);
            }
        }

        // Backward liveness: a write is live only when a read is reachable in
        // the lexical suffix before another write. Repeating constructs are
        // treated as barriers so a later iteration cannot make a store look
        // dead merely because its read is earlier in source order.
        let mut live = handroll::FxHashSet::default();
        let mut dead_stores = handroll::FxHashSet::default();
        let mut dead_assigns = handroll::FxHashMap::default();
        for event in collector.events.iter().rev() {
            match *event {
                UseEvent::Read(def_id) => {
                    live.insert(def_id);
                }
                UseEvent::Write {
                    def_id,
                    expr_id,
                    elidable,
                    repeatable,
                    partial,
                } => {
                    if repeatable || collector.closure_reads.contains(&def_id) {
                        live.insert(def_id);
                        continue;
                    }
                    // A partial write is not a whole-binding kill: whatever
                    // liveness the suffix established still reaches the
                    // earlier whole-value store that supplies the other parts.
                    if partial {
                        continue;
                    }
                    let live_store = live.remove(&def_id);
                    if !live_store && elidable {
                        dead_stores.insert(expr_id);
                        *dead_assigns.entry(def_id).or_default() += 1;
                    }
                }
            }
        }
        Self {
            reads: collector.reads,
            assigns: collector.assigns,
            receivers: collector.receivers,
            dead_stores,
            dead_assigns,
            guard_uses,
        }
    }

    /// Occurrences of the binding a nil-guard statement guards, in the rest
    /// of its block.
    pub(crate) fn guard_uses(&self, guard: HirId) -> Option<&[(HirId, Option<TypeId>)]> {
        self.guard_uses.get(&guard).map(Vec::as_slice)
    }

    fn reads(&self, def_id: DefId) -> u32 {
        self.reads.get(&def_id).copied().unwrap_or(0)
    }

    fn assigns(&self, def_id: DefId) -> u32 {
        self.assigns.get(&def_id).copied().unwrap_or(0)
    }

    fn has_live_assignment(&self, def_id: DefId) -> bool {
        self.assigns(def_id) > self.dead_assigns(def_id)
    }

    /// A direct assignment whose store has no later read.
    fn is_dead_store(&self, expr_id: HirId) -> bool {
        self.dead_stores.contains(&expr_id)
    }

    /// The local is the root place of a method-call receiver.
    fn is_receiver(&self, def_id: DefId) -> bool {
        self.receivers.contains(&def_id)
    }

    /// A binding is unused when it is never read and every write can be
    /// elided. Non-direct/looping writes keep the old binding authoritative.
    fn unused(&self, def_id: DefId) -> bool {
        self.reads(def_id) == 0 && self.assigns(def_id) == self.dead_assigns(def_id)
    }

    fn dead_assigns(&self, def_id: DefId) -> u32 {
        self.dead_assigns.get(&def_id).copied().unwrap_or(0)
    }
}

/// Occurrences of the binding each nil-guard statement guards, in the
/// statements after it and the block tail.
fn collect_guard_uses_for_view(
    view: radix_codegen_shared::for_guards::ForGuardView<'_>,
) -> handroll::FxHashMap<HirId, Vec<(HirId, Option<TypeId>)>> {
    struct Occurrences {
        def_id: DefId,
        found: Vec<(HirId, Option<TypeId>)>,
    }
    impl radix_hir::visit::HirVisitor for Occurrences {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(&expr.kind, HirExpressionKind::Path(def_id) if *def_id == self.def_id) {
                self.found.push((expr.id, expr.ty));
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut guards = handroll::FxHashMap::default();
    for (index, stmt) in view.prelude.iter().enumerate() {
        let HirStatementKind::Expr(expr) = &stmt.kind else {
            continue;
        };
        let Some(def_id) = crate::expr::nil_guard_candidate(expr) else {
            continue;
        };
        let mut occurrences = Occurrences {
            def_id,
            found: Vec::new(),
        };
        for later in &view.prelude[index + 1..] {
            radix_hir::visit::HirVisitor::visit_stmt(&mut occurrences, later);
        }
        if let Some(guard) = view.guard {
            radix_hir::visit::HirVisitor::visit_expr(&mut occurrences, &guard.cond);
        }
        if let Some(filter) = view.filter {
            radix_hir::visit::HirVisitor::visit_expr(&mut occurrences, filter);
        }
        for later in view.tail_statements {
            radix_hir::visit::HirVisitor::visit_stmt(&mut occurrences, later);
        }
        if let Some(tail) = view.tail_expr {
            radix_hir::visit::HirVisitor::visit_expr(&mut occurrences, tail);
        }
        if !occurrences.found.is_empty() {
            guards.insert(expr.id, occurrences.found);
        }
    }
    if let Some(guard) = view.guard
        && guard.polarity == radix_hir::HirLoopGuardPolarity::Until
        && let Some(def_id) = crate::expr::nil_guard_cond_candidate(&guard.cond)
    {
        let mut occurrences = Occurrences {
            def_id,
            found: Vec::new(),
        };
        if let Some(filter) = view.filter {
            radix_hir::visit::HirVisitor::visit_expr(&mut occurrences, filter);
        }
        for later in view.tail_statements {
            radix_hir::visit::HirVisitor::visit_stmt(&mut occurrences, later);
        }
        if let Some(tail) = view.tail_expr {
            radix_hir::visit::HirVisitor::visit_expr(&mut occurrences, tail);
        }
        if !occurrences.found.is_empty() {
            guards.insert(
                radix_codegen_shared::for_guards::SYNTHETIC_GUARD_IF_ID,
                occurrences.found,
            );
        }
    }
    if view.filter.is_none() {
        for (index, stmt) in view.tail_statements.iter().enumerate() {
            let HirStatementKind::Expr(expr) = &stmt.kind else {
                continue;
            };
            let Some(def_id) = crate::expr::nil_guard_candidate(expr) else {
                continue;
            };
            let mut occurrences = Occurrences {
                def_id,
                found: Vec::new(),
            };
            for later in &view.tail_statements[index + 1..] {
                radix_hir::visit::HirVisitor::visit_stmt(&mut occurrences, later);
            }
            if let Some(tail) = view.tail_expr {
                radix_hir::visit::HirVisitor::visit_expr(&mut occurrences, tail);
            }
            if !occurrences.found.is_empty() {
                guards.insert(expr.id, occurrences.found);
            }
        }
    }
    guards
}

fn collect_guard_uses(
    statements: &[HirStatement],
    tail: Option<&HirExpression>,
) -> handroll::FxHashMap<HirId, Vec<(HirId, Option<TypeId>)>> {
    struct Occurrences {
        def_id: DefId,
        found: Vec<(HirId, Option<TypeId>)>,
    }
    impl radix_hir::visit::HirVisitor for Occurrences {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(&expr.kind, HirExpressionKind::Path(def_id) if *def_id == self.def_id) {
                self.found.push((expr.id, expr.ty));
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut guards = handroll::FxHashMap::default();
    for (index, stmt) in statements.iter().enumerate() {
        let HirStatementKind::Expr(expr) = &stmt.kind else {
            continue;
        };
        let Some(def_id) = crate::expr::nil_guard_candidate(expr) else {
            continue;
        };
        let mut occurrences = Occurrences {
            def_id,
            found: Vec::new(),
        };
        for later in &statements[index + 1..] {
            radix_hir::visit::HirVisitor::visit_stmt(&mut occurrences, later);
        }
        if let Some(tail) = tail {
            radix_hir::visit::HirVisitor::visit_expr(&mut occurrences, tail);
        }
        if !occurrences.found.is_empty() {
            guards.insert(expr.id, occurrences.found);
        }
    }
    guards
}

/// A direct assignment statement has no target-side computation that needs to
/// be preserved when its store is removed. Nested assignment expressions and
/// compound places remain conservative.
fn is_direct_assignment_expr(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Assign(target, _)
        | HirExpressionKind::ConversionAssign { target, .. } => {
            matches!(target.kind, HirExpressionKind::Path(_))
        }
        _ => false,
    }
}

/// Root local of an assignment target place (`x`, `x.f`, `x[i]`, `*x`).
fn assign_target_root(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        HirExpressionKind::Field(base, _)
        | HirExpressionKind::Index(base, _)
        | HirExpressionKind::Deref(base)
        | HirExpressionKind::NonNull(base, _) => assign_target_root(base),
        _ => None,
    }
}

/// Tail conversion is legal only where `return` and the tail expression are
/// interchangeable: no handled-result `break` label, no entry wrapper (entry
/// throws render as panic paths), and the block is a value-position body.
fn redde_tail_eligible(policy: &ExprEmitPolicy) -> bool {
    policy.handled_result_label.is_none() && !policy.inside_entrypoint
}

/// Split `[..., Redde(value)]` into the preceding statements and the redde
/// payload.
fn split_trailing_redde(
    stmts: &[HirStatement],
) -> Option<(&[HirStatement], Option<&HirExpression>)> {
    let last = stmts.last()?;
    let HirStatementKind::Return(value) = &last.kind else {
        return None;
    };
    Some((&stmts[..stmts.len() - 1], value.as_ref()))
}

/// Split `[..., Local(x ← init), Redde(x)]` when the binding carries no
/// annotation-driven coercion: an untyped local lowers to the initializer
/// verbatim, so the tail expression is the initializer itself and the binding
/// disappears (`let_and_return` collapse). Typed locals keep their binding —
/// their initializer goes through target-typed or clone coercions that the
/// return seam must not re-apply.
fn collapsible_let_return(
    stmts: &[HirStatement],
) -> Option<(&[HirStatement], &HirLocal, &HirExpression)> {
    if stmts.len() < 2 {
        return None;
    }
    let HirStatementKind::Return(Some(value)) = &stmts[stmts.len() - 1].kind else {
        return None;
    };
    let HirExpressionKind::Path(def_id) = &value.kind else {
        return None;
    };
    let HirStatementKind::Local(local) = &stmts[stmts.len() - 2].kind else {
        return None;
    };
    if local.def_id != *def_id
        || local.runtime_provided
        || local.ty.is_some()
        || local.init.is_none()
    {
        return None;
    }
    let init = local.init.as_ref()?;
    Some((&stmts[..stmts.len() - 2], local, init))
}

/// Emit a converted trailing `redde` as the block tail expression: no `return`
/// keyword, no semicolon, `Ok(...)` wrapping exactly where the statement form
/// would wrap it.
fn write_fn_tail_redde_value(
    codegen: &RustCodegen<'_>,
    value: Option<&HirExpression>,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
) -> Result<(), CodegenError> {
    let Some(expr) = value else {
        // Bare `redde` from a failable function is the unit success path; as
        // a tail expression the unit block value already is the success path.
        if policy.can_propagate_failure && !policy.inside_entrypoint {
            writer.writeln("Ok(())");
        }
        return Ok(());
    };
    if policy.can_propagate_failure && !policy.inside_entrypoint {
        writer.write("Ok(");
        generate_return_value_expr(codegen, expr, types, writer, policy)?;
        writer.writeln(")");
    } else {
        generate_return_value_expr(codegen, expr, types, writer, policy)?;
        writer.newline();
    }
    Ok(())
}

/// Statement emission with optional local-binding hygiene facts
/// (SCR-09P-04). `None` keeps the pre-hygiene conservative behavior at
/// binding sites reached without a whole-body view (handled arms,
/// control-flow bodies emitted from `expr/`).
#[allow(clippy::too_many_arguments)]
fn generate_stmt_hygienic(
    codegen: &RustCodegen<'_>,
    stmt: &HirStatement,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
    hygiene: Option<&LocalUseFacts>,
) -> Result<(), CodegenError> {
    if let Some(route) = codegen.perge_routes().open(stmt) {
        return generate_perge_routed_fac(codegen, stmt, types, writer, policy, hygiene, route);
    }
    match &stmt.kind {
        HirStatementKind::Local(local) => {
            generate_local(codegen, local, types, writer, policy, hygiene)?;
        }
        HirStatementKind::Expr(expr) => {
            if let Some(hygiene) = hygiene
                && generate_dead_store_if_proven(codegen, expr, types, writer, policy, hygiene)?
            {
                return Ok(());
            }
            if let Some(hygiene) = hygiene
                && let Some(uses) = hygiene.guard_uses(expr.id)
                && crate::expr::try_generate_guard_rebinding(
                    codegen, types, writer, policy, expr, uses,
                )?
            {
                return Ok(());
            }
            // U11 (cause L): rebinding a borrow-mode (MU-1 alias) local from
            // an owned payload cannot re-point the `&mut` carrier — the
            // payload has no owner place a fresh borrow could attach to.
            // Store through the carrier into the aliased owner instead; the
            // carrier binding stays pointed at it (Faber alias semantics).
            // `local_alias_bind_source` records place-initialized binds. Raw
            // borrow carriers need the through-carrier assignment path; maps
            // and sets instead rebind their shared storage below. A member of
            // a rebound alias class has a shared cell, so the guard below
            // leaves it to `write_shared_capture_store`, which re-points the
            // carrier to a fresh cell instead of storing through it.
            if let HirExpressionKind::Assign(target, value) = &expr.kind
                && let HirExpressionKind::Path(def_id) = &target.kind
                && codegen.local_alias_bind_source(*def_id).is_some()
                && codegen.shared_capture(*def_id).is_none()
            {
                let mutable_reference_alias = codegen.binding_type(*def_id).is_some_and(|ty| {
                    types.peel_access_marker(ty).0 == Some(radix_types::AccessMarker::Mut)
                });
                let shared_collection = !mutable_reference_alias
                    && codegen
                        .binding_type(*def_id)
                        .or(target.ty)
                        .is_some_and(|ty| {
                            matches!(
                                type_from_id(types.peel_access_marker(ty).1, types),
                                Type::Map(_, _) | Type::Set(_)
                            )
                        });
                let assign_ty = codegen
                    .binding_type(*def_id)
                    .or(target.ty)
                    .or(value.ty)
                    .map(|ty| types.peel_access_marker(ty).1);
                if shared_collection {
                    writer.write("*");
                    writer.write(codegen.resolve_def(*def_id));
                    writer.write(".borrow_mut() = (*(");
                    match assign_ty {
                        Some(target_ty) => generate_target_typed_expr(
                            codegen, value, target_ty, types, writer, policy,
                        )?,
                        None => crate::expr::generate_expr_with_policy(
                            codegen, value, types, writer, policy,
                        )?,
                    }
                    writer.write(").borrow()).clone();");
                    writer.newline();
                    return Ok(());
                }
                let clones = match crate::expr::planned_clone_at(codegen, value.id)? {
                    Some(planned) => planned,
                    None => assign_value_clones_owned_list(codegen, value, types),
                };
                writer.write("*");
                writer.write(codegen.resolve_def(*def_id));
                writer.write(" = ");
                write_target_typed_value_with_clone(
                    codegen, value, assign_ty, types, writer, policy, clones,
                )?;
                writer.writeln(";");
                return Ok(());
            }
            if let HirExpressionKind::Yield(value) = &expr.kind
                && codegen.current_generator_yield_ty().is_some()
            {
                let yield_handle = codegen.scratch(Scratch::Yield);
                if codegen.current_async_stream_generator() {
                    let request = codegen.scratch(Scratch::Request);
                    writer.write(&format!(
                        "let Some({request}) = {yield_handle}.next_request() else {{ return Ok(()); }};"
                    ));
                    writer.newline();
                    writer.write(&format!(
                        "{}(&{request}, Ok(Some(",
                        runtime_helper(&GEN_SEND_OR_DROP)
                    ));
                    crate::expr::generate_expr_unwrapped_with_policy(
                        codegen, value, types, writer, policy,
                    )?;
                    writer.writeln(")));");
                    writer.writeln(&format!(
                        "if !{yield_handle}.wait_for_request() {{ return Ok(()); }}"
                    ));
                } else {
                    // Lazy sync generator: park the item, suspend the state
                    // machine until the consumer pulls again.
                    writer.write(&format!("{yield_handle}.put("));
                    let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
                    crate::expr::generate_sync_yield_value(&mut emitter, value)?;
                    writer.writeln(").await;");
                }
                return Ok(());
            }
            if let Some(rust_ty) = discarded_expr_rust_type(codegen, expr, None, types) {
                writer.write("let _: ");
                writer.write(&rust_ty);
                writer.write(" = ");
                if let Some(target_ty) = expr.ty {
                    generate_target_typed_expr(codegen, expr, target_ty, types, writer, policy)?;
                } else {
                    crate::expr::generate_expr_with_policy(codegen, expr, types, writer, policy)?;
                }
                writer.writeln(";");
                return Ok(());
            }
            // A statement-expression's value is dropped. A direct tensor
            // fill (`reple`/`fill`) statement must mutate its receiver in
            // place, so pass the dropped-result flag to the intrinsic
            // emitter; every other expression emits normally.
            if let HirExpressionKind::MethodCall(receiver, method, type_args, args, conversion) =
                &expr.kind
            {
                let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
                crate::expr::generate_method_call_expr(
                    &mut emitter,
                    expr.id,
                    receiver,
                    *method,
                    type_args,
                    args,
                    *conversion,
                    true,
                    expr.ty,
                )?;
            } else {
                // A handled `fac`/`cape` in statement position renders as a
                // `match` whose arms carry the handled result (`Ok(ok)` /
                // `Ok(())`) in a failable function. Dropped bare (block-like,
                // no semicolon) that match is E0308 — a match-as-statement
                // requires unit arms — so drop the value explicitly with
                // `std::mem::drop(match ...);`. No fn-tail shape is lost: decl.rs
                // appends the vacuum `Ok(())` tail separately when a handled
                // statement does not consume it, and a consumed trailing
                // `redde` makes the handled statement a head statement.
                let dropped_result = matches!(&expr.kind, HirExpressionKind::Handled { .. })
                    && policy.enclosing_fn_failable
                    && !policy.inside_entrypoint;
                if dropped_result {
                    writer.write("std::mem::drop(");
                }
                crate::expr::generate_expr_with_policy(codegen, expr, types, writer, policy)?;
                if dropped_result {
                    writer.writeln(");");
                    return Ok(());
                }
            }
            // SCR-09P-02: block-like statement expressions (`si`, `discerne`,
            // loops, blocks) need no trailing semicolon in Rust; emitting one
            // is an `unnecessary_semicolon` finding.
            if stmt_expr_is_block_like(&expr.kind) {
                // need 6685bd0f: the closing `}` ends the statement; the next
                // statement starts on its own line, not `}let z ...`.
                writer.ensure_line_start();
            } else {
                writer.writeln(";");
            }
        }
        HirStatementKind::ReturnThread(None) => {
            let Some(label) = codegen.active_thread_return_label() else {
                return Err(CodegenError::not_yet(
                    "return thread lowering requires an active sequential thread lane".to_owned(),
                    vec![DiagnosticArg::new(
                        "issue",
                        "return_thread_lowering_pending",
                    )],
                ));
            };
            writer.writeln(&format!("break '{label};"));
        }
        HirStatementKind::ReturnThread(Some(_)) => {
            return Err(CodegenError::not_yet(
                "return thread cannot carry a value".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "return_thread_lowering_pending",
                )],
            ));
        }
        HirStatementKind::ReduceNext(value) => {
            let Some(context) = codegen.carried_step_snapshot() else {
                return Err(
                    radix_codegen_shared::carried_reduce_target_unsupported_named("HirRust"),
                );
            };
            let Some(next_label) = context.next_label.as_deref() else {
                return Err(
                    radix_codegen_shared::carried_reduce_target_unsupported_named("HirRust"),
                );
            };
            let self_assign =
                matches!(value.kind, HirExpressionKind::Path(def) if def == context.carry);
            if !self_assign {
                writer.write(codegen.resolve_def(context.carry));
                writer.write(" = ");
                let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
                crate::expr::emit_carried_state_value(&mut emitter, value, context.ty)?;
                writer.writeln(";");
            }
            writer.writeln(&format!("break '{next_label};"));
        }
        HirStatementKind::ReduceStop => {
            let Some(context) = codegen.carried_step_snapshot().filter(|ctx| ctx.in_body) else {
                return Err(
                    radix_codegen_shared::carried_reduce_target_unsupported_named("HirRust"),
                );
            };
            let Some(stop_label) = context.stop_label.as_deref() else {
                return Err(
                    radix_codegen_shared::carried_reduce_target_unsupported_named("HirRust"),
                );
            };
            writer.writeln(&format!("break '{stop_label};"));
        }
        HirStatementKind::UnsupportedReduceStop => {
            return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("HirRust"));
        }
        HirStatementKind::Return(value) => {
            generate_redde(codegen, value.as_ref(), types, writer, policy, None)?;
        }
        HirStatementKind::Break(None) => {
            // Inside a handled loop body the bare `break` would hit the
            // handled result block's label (E0695); the policy carries the
            // enclosing loop's label instead. Inside a labeled sequential
            // thread-lane block at direct depth, record the break flag and
            // exit the lane block so the loop break happens outside it.
            if let Some(label) = policy.loop_break_label {
                writer.write("break '");
                writer.write(label);
                writer.writeln(";");
            } else if let Some((exit_label, break_flag)) = codegen.direct_thread_return_break() {
                writer.writeln(&format!("{break_flag} = true;"));
                writer.writeln(&format!("break '{exit_label};"));
            } else {
                writer.writeln("break;");
            }
        }
        HirStatementKind::Break(Some(_)) | HirStatementKind::Continue(Some(_)) => {
            return Err(radix_codegen_shared::targeted_control_target_unsupported_named("HirRust"));
        }
        HirStatementKind::Continue(None) => {
            write_perge(codegen, writer, codegen.perge_routes().route(stmt.id));
        }
        HirStatementKind::Pass => {
            writer.writeln("{ /* tacet: explicit noop */ }");
        }
        HirStatementKind::IncDec(inc_dec) => {
            let modular_word = crate::expr::inc_dec_needs_element_store(&inc_dec.target, types);
            let cell_name = match &inc_dec.target.kind {
                HirExpressionKind::Path(def_id) => {
                    let private = codegen
                        .closure_private_cell(*def_id)
                        .filter(|kind| *kind == crate::module::SharedCellKind::Cell);
                    let shared = codegen
                        .shared_capture(*def_id)
                        .filter(|kind| *kind == crate::module::SharedCellKind::Cell);
                    (private.or(shared)).map(|_| codegen.resolve_def(*def_id))
                }
                _ => None,
            };
            if let (Some(name), false) = (cell_name, modular_word) {
                // A `Cell<T>` capture (shared `Rc` or closure-private) is not a
                // place: read, step, and store through the cell.
                writer.write(name);
                writer.write(".set(");
                writer.write(name);
                writer.write(match inc_dec.op {
                    HirIncDecOp::Inc => ".get() + 1)",
                    HirIncDecOp::Dec => ".get() - 1)",
                });
            } else if modular_word {
                crate::expr::generate_modular_inc_dec_with_policy(
                    codegen,
                    &inc_dec.target,
                    inc_dec.op,
                    types,
                    writer,
                    policy,
                )?;
            } else {
                crate::expr::generate_inc_dec_place(
                    codegen,
                    &inc_dec.target,
                    types,
                    writer,
                    policy,
                )?;
                writer.write(match inc_dec.op {
                    HirIncDecOp::Inc => " += 1",
                    HirIncDecOp::Dec => " -= 1",
                });
            }
            writer.writeln(";");
        }
        HirStatementKind::Guard(custodi) => {
            generate_custodi(codegen, custodi, types, writer, policy, hygiene)?;
        }
    }
    Ok(())
}

/// Emit a `fac` statement whose body a `perge` passes through (ruling R3):
/// a flag, the statement with its wrapper loop labeled, then the re-issued
/// `perge` in the enclosing context.
fn generate_perge_routed_fac(
    codegen: &RustCodegen<'_>,
    stmt: &HirStatement,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
    hygiene: Option<&LocalUseFacts>,
    route: u32,
) -> Result<(), CodegenError> {
    let flag = codegen.temp_name('k', route);
    writer.writeln(&format!("let mut {flag} = false;"));
    let result = generate_stmt_hygienic(codegen, stmt, types, writer, policy, hygiene);
    codegen.perge_routes().close(route);
    result?;
    writer.ensure_line_start();
    writer.writeln(&format!("if {flag} {{"));
    writer.indented(|writer| write_perge(codegen, writer, codegen.perge_routes().route(stmt.id)));
    writer.writeln("}");
    Ok(())
}

/// `perge`: a plain `continue`, or — when it exits a routed `fac` wrapper —
/// set that route's flag and break the labeled wrapper. Inside a sequential
/// `thread` lane body at direct depth, an unrouted `perge` breaks the lane's
/// exit label instead so it never crosses the labeled block (E0695).
fn write_perge(codegen: &RustCodegen<'_>, writer: &mut CodeWriter, route: Option<u32>) {
    match route {
        None => {
            if let Some(label) = codegen.direct_thread_return_label() {
                writer.writeln(&format!("break '{label};"));
            } else {
                writer.writeln("continue;");
            }
        }
        Some(route) => {
            let name = codegen.temp_name('k', route);
            writer.writeln(&format!("{name} = true;"));
            writer.writeln(&format!("break '{name};"));
        }
    }
}

/// Rust type annotation required when discarding an expression whose emitted
/// syntax (`None`, `vec![]`) cannot be inferred from `let _ = ...;` or a bare
/// expression statement.
fn discarded_expr_rust_type(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    target_ty: Option<TypeId>,
    types: &TypeTable,
) -> Option<String> {
    let ty = target_ty.or(expr.ty);
    if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Nil)) {
        let Some(ty) = ty else {
            return Some("Option<()>".to_owned());
        };
        if type_id_is_dynamic_value(ty, types) || type_id_is_value(ty, types) {
            return None;
        }
        if let Some(payload) = optional_ref_value_type(ty, types) {
            return Some(format!(
                "Option<&{}>",
                type_to_rust(codegen, payload, types)
            ));
        }
        if type_id_is_option(ty, types)
            && !type_id_is_promise(ty, types)
            && types.peel_access_marker(ty).0.is_none()
        {
            let previous = codegen.replace_cursor_lifetime("'_");
            let rendered = owned_type_to_rust(codegen, ty, types);
            codegen.replace_cursor_lifetime(previous);
            return Some(rendered);
        }
        if matches!(type_from_id(ty, types), Type::Primitive(Primitive::None)) {
            return Some("Option<()>".to_owned());
        }
        return None;
    }
    if let HirExpressionKind::Array(elements) = &expr.kind
        && elements.is_empty()
        && let Some(ty) = ty
        && matches!(type_from_id(ty, types), Type::Array(_))
    {
        let previous = codegen.replace_cursor_lifetime("'_");
        let rendered = owned_type_to_rust(codegen, ty, types);
        codegen.replace_cursor_lifetime(previous);
        return Some(rendered);
    }
    None
}

/// Replace a facts-proven direct dead store with evaluation of its RHS. The
/// target must be a plain local path: compound places can have observable
/// index/receiver evaluation and therefore stay on the ordinary store path.
fn generate_dead_store_if_proven(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
    hygiene: &LocalUseFacts,
) -> Result<bool, CodegenError> {
    if !hygiene.is_dead_store(expr.id) {
        return Ok(false);
    }
    // A wide store must still check its destination even if the resulting
    // local is never read. Emit it through the fixed-limb assignment path.
    if let HirExpressionKind::Assign(target, _) = &expr.kind
        && target.ty.is_some_and(|ty| {
            matches!(type_from_id(ty, types),
            Type::SizedNumeric(Primitive::Int, width)
                if matches!(width.int_bit_width(), Some(256 | 512)))
        })
    {
        return Ok(false);
    }
    match &expr.kind {
        HirExpressionKind::Assign(target, value)
            if matches!(target.kind, HirExpressionKind::Path(_)) =>
        {
            let clone_value = match crate::expr::planned_clone_at(codegen, value.id)? {
                Some(planned) => planned,
                None => crate::expr::path_value_clones_on_transfer(codegen, value, types),
            };
            writer.write("let _");
            if let Some(rust_ty) = discarded_expr_rust_type(codegen, value, target.ty, types) {
                writer.write(": ");
                writer.write(&rust_ty);
            }
            writer.write(" = ");
            write_target_typed_value_with_clone(
                codegen,
                value,
                target.ty,
                types,
                writer,
                policy,
                clone_value,
            )?;
            writer.writeln(";");
            Ok(true)
        }
        HirExpressionKind::ConversionAssign {
            target,
            source,
            recovery,
            params,
            ..
        } if matches!(target.kind, HirExpressionKind::Path(_)) => {
            let Some(target_ty) = expr.ty.or(target.ty) else {
                return Err(CodegenError {
                    message: "dead conversio-assign destination type unresolved".to_owned(),
                    args: Vec::new(),
                });
            };
            writer.write("let _");
            if let Some(rust_ty) = discarded_expr_rust_type(codegen, source, Some(target_ty), types)
                .or_else(|| {
                    recovery.as_deref().and_then(|rec| {
                        discarded_expr_rust_type(codegen, rec, Some(target_ty), types)
                    })
                })
            {
                writer.write(": ");
                writer.write(&rust_ty);
            }
            writer.write(" = ");
            let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
            let conversion_target = HirConversionTarget::Type(target_ty);
            crate::expr::generate_conversion_expr_with_emitter(
                &mut emitter,
                source,
                &conversion_target,
                params,
                recovery.as_deref(),
                Some(target_ty),
            )?;
            writer.writeln(";");
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn generate_redde(
    codegen: &RustCodegen<'_>,
    value: Option<&HirExpression>,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
    ascription: Option<(&str, &str)>,
) -> Result<(), CodegenError> {
    if let Some(expr) = value {
        return generate_redde_value(codegen, expr, types, writer, policy, ascription);
    }

    if let Some(label) = policy.handled_result_label {
        writer.write("break '");
        writer.write(label);
        writer.write(" ");
        write_handled_ok_head(writer, ascription);
        writer.writeln("());");
    } else if policy.can_propagate_failure && !policy.inside_entrypoint {
        // Bare `redde` from a failable function is the unit success path,
        // matching `Result<(), String>`.
        writer.writeln("return Ok(());");
    } else {
        writer.writeln("return;");
    }
    Ok(())
}

/// `Ok(` or, when the block's type rides this break, `Ok::<T, E>(`.
fn write_handled_ok_head(writer: &mut CodeWriter, ascription: Option<(&str, &str)>) {
    match ascription {
        Some((ok_rust, err_rust)) => writer.write(&format!("Ok::<{ok_rust}, {err_rust}>(")),
        None => writer.write("Ok("),
    }
}

fn generate_redde_value(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
    ascription: Option<(&str, &str)>,
) -> Result<(), CodegenError> {
    if let Some(label) = policy.handled_result_label {
        writer.write("break '");
        writer.write(label);
        writer.write(" ");
        write_handled_ok_head(writer, ascription);
        generate_return_value_expr(codegen, expr, types, writer, policy)?;
        writer.writeln(");");
        return Ok(());
    }

    writer.write("return ");
    if policy.can_propagate_failure && !policy.inside_entrypoint {
        // `redde` returns the success value of the generated `Result`;
        // expression lowering still decides whether nested failable calls need `?`.
        writer.write("Ok(");
        generate_return_value_expr(codegen, expr, types, writer, policy)?;
        writer.write(")");
    } else {
        generate_return_value_expr(codegen, expr, types, writer, policy)?;
    }
    writer.writeln(";");
    Ok(())
}

fn generate_custodi(
    codegen: &RustCodegen<'_>,
    custodi: &HirGuard,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
    hygiene: Option<&LocalUseFacts>,
) -> Result<(), CodegenError> {
    for clause in &custodi.clauses {
        writer.write("if ");
        crate::expr::generate_expr_unwrapped_with_policy(
            codegen,
            &clause.cond,
            types,
            writer,
            policy,
        )?;
        writer.writeln(" {");
        let mut result = Ok(());
        writer.indented(|writer| {
            for stmt in &clause.body.statements {
                if result.is_err() {
                    return;
                }
                result = generate_stmt_hygienic(codegen, stmt, types, writer, policy, hygiene);
            }
            if result.is_ok()
                && let Some(expr) = clause.body.expr.as_deref()
            {
                // Guard-clause tails are dropped too; keep direct tensor
                // fill statements mutating in place (see the Expr arm).
                if let HirExpressionKind::MethodCall(
                    receiver,
                    method,
                    type_args,
                    args,
                    conversion,
                ) = &expr.kind
                {
                    let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
                    result = crate::expr::generate_method_call_expr(
                        &mut emitter,
                        expr.id,
                        receiver,
                        *method,
                        type_args,
                        args,
                        *conversion,
                        true,
                        expr.ty,
                    );
                } else {
                    result = crate::expr::generate_expr_with_policy(
                        codegen, expr, types, writer, policy,
                    );
                }
                writer.writeln(";");
            }
        });
        result?;
        writer.writeln("}");
    }
    Ok(())
}

/// Referential types whose unmarked bind aliases its source place. The access
/// marker decides, never the type. Containers use the shared
/// `TypeTable::binds_by_sharing` classification; map/set carriers clone their
/// shared handle, while the remaining place aliases borrow instead of moving.
/// Sized genus carriers borrow too. Scalars and immutable text are
/// value-identical under aliasing; dispatch genera (`dyn Trait` carriers) keep
/// their boxed ownership path.
pub(crate) fn local_alias_bind_type(
    codegen: &RustCodegen<'_>,
    ty: TypeId,
    types: &TypeTable,
) -> bool {
    if types.binds_by_sharing(ty) {
        return true;
    }
    match type_from_id(ty, types) {
        genus @ Type::Struct(_) => !crate::heritage::type_renders_as_dyn_trait(codegen, &genus),
        _ => false,
    }
}

/// Unmarked map, set, and tensor aliases clone an owned handle
/// (`Rc<RefCell<…>>` or tensor handle) instead of borrowing their source place.
pub(crate) fn local_alias_uses_owned_handle(types: &TypeTable, ty: TypeId) -> bool {
    let (marker, payload) = types.peel_access_marker(ty);
    marker != Some(radix_types::AccessMarker::Mut)
        && matches!(
            type_from_id(payload, types),
            Type::Map(_, _) | Type::Set(_) | Type::Tensor(_, _)
        )
}

/// An optional container (`lista<T> ∪ nihil` and the other aliasing
/// containers): an unmarked bind aliases the container place through the
/// option (al2, advisor ruling 2026-09-30 Q2).
///
/// Register-class `vector`/`matrix` values are not aliasing binds: `[T; N]` is
/// `Copy`, so `let b = a` is the value copy operator ruling 7b25889f R1
/// requires, and neither the plain nor the optional form borrows.
pub(crate) fn local_optional_container_type(types: &TypeTable, ty: TypeId) -> bool {
    optional_value_type(ty, types).is_some() && types.binds_by_sharing_through_option(ty)
}

/// A contract-typed local bound from a concrete genus place aliases that
/// place as `&mut dyn Contract` (operator ruling 2026-09-24: unmarked binds
/// alias for every type). A source that is already contract-typed keeps its
/// boxed ownership path. The initializer's own type is already the coerced
/// contract type, so the source local's declared type decides.
pub(crate) fn local_contract_alias_bind(
    codegen: &RustCodegen<'_>,
    local: &HirLocal,
    source_local_ty: impl Fn(DefId) -> Option<TypeId>,
    types: &TypeTable,
) -> bool {
    let (Some(ty), Some(init)) = (local.ty, local.init.as_ref()) else {
        return false;
    };
    let dyn_local = matches!(type_from_id(ty, types), iface @ Type::Interface(_)
        if crate::heritage::type_renders_as_dyn_trait(codegen, &iface));
    dyn_local
        && matches!(&init.kind, HirExpressionKind::Path(def_id)
        if source_local_ty(*def_id)
            .is_some_and(|src| {
                matches!(type_from_id(types.peel_access_marker(src).1, types), Type::Struct(_))
            }))
}

/// Root binding of an alias-bind source place: a local path, a field of a
/// place, or a list element of a place. Other initializers are values, not
/// places, and never alias.
pub(crate) fn alias_bind_place_root(expr: &HirExpression, types: &TypeTable) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        HirExpressionKind::Field(base, _) => alias_bind_place_root(base, types),
        // A range index is a window: a new list, never a place of its source.
        HirExpressionKind::Index(base, index)
            if base
                .ty
                .is_some_and(|ty| matches!(type_from_id(ty, types), Type::Array(_)))
                && !matches!(index.kind, HirExpressionKind::Range { .. })
                && !index
                    .ty
                    .is_some_and(|ty| matches!(type_from_id(ty, types), Type::Range(..))) =>
        {
            alias_bind_place_root(base, types)
        }
        _ => None,
    }
}

/// A place whose bounded payload can be borrowed without materializing a value.
/// Range indexing constructs a window, and a computed base may be temporary.
pub(crate) fn bounded_borrow_place(expr: &HirExpression, types: &TypeTable) -> bool {
    match &expr.kind {
        HirExpressionKind::Path(_) => true,
        HirExpressionKind::Field(base, _) => bounded_borrow_place(base, types),
        HirExpressionKind::Index(base, index) => {
            !matches!(index.kind, HirExpressionKind::Range { .. })
                && !index
                    .ty
                    .is_some_and(|ty| matches!(type_from_id(ty, types), Type::Range(..)))
                && base.ty.is_some_and(|ty| {
                    matches!(
                        type_from_id(types.peel_access_marker(ty).1, types),
                        Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
                    )
                })
                && bounded_borrow_place(base, types)
        }
        _ => false,
    }
}

/// True for place and already-borrowed call alternatives, never for owned temporaries.
pub(crate) fn bounded_conditional_sources(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
) -> bool {
    match &expr.kind {
        HirExpressionKind::Path(_)
        | HirExpressionKind::Field(_, _)
        | HirExpressionKind::Index(_, _) => bounded_borrow_place(expr, types),
        HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..) => {
            expr_returns_ref(codegen, expr, types)
        }
        HirExpressionKind::If {
            then_block,
            then_catch: None,
            else_block: Some(other),
            ..
        } if then_block.statements.is_empty() && other.statements.is_empty() => {
            then_block
                .expr
                .as_deref()
                .is_some_and(|expr| bounded_conditional_sources(codegen, expr, types))
                && other
                    .expr
                    .as_deref()
                    .is_some_and(|expr| bounded_conditional_sources(codegen, expr, types))
        }
        _ => false,
    }
}

pub(crate) fn write_bounded_conditional_borrow(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
) -> Result<(), CodegenError> {
    let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
    write_bounded_borrow(&mut emitter, expr)
}

pub(crate) fn write_bounded_borrow(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::If {
        cond,
        then_block,
        else_block: Some(other),
        ..
    } = &expr.kind
    {
        let (Some(then_expr), Some(else_expr)) =
            (then_block.expr.as_deref(), other.expr.as_deref())
        else {
            return Err(CodegenError::not_yet(
                "conditional bounded borrow has no value",
                vec![],
            ));
        };
        emitter.writer.write("if ");
        emitter.expr(cond)?;
        emitter.writer.write(" { ");
        write_bounded_borrow(emitter, then_expr)?;
        emitter.writer.write(" } else { ");
        write_bounded_borrow(emitter, else_expr)?;
        emitter.writer.write(" }");
        Ok(())
    } else if matches!(
        expr.kind,
        HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..)
    ) {
        // The call already returns a reference; borrowing the call expression
        // again could borrow a result temporary instead of its backing place.
        emitter.expr(expr)
    } else {
        crate::expr::write_alias_place_borrow(emitter, expr, false)
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_local(
    codegen: &RustCodegen<'_>,
    local: &HirLocal,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
    hygiene: Option<&LocalUseFacts>,
) -> Result<(), CodegenError> {
    if local.runtime_provided {
        // CLI/incipit argument locals keep their separate entry-prologue
        // binding and stay skipped here.
        return Ok(());
    }
    if let Some(projection) = codegen.indexed_list_alias(local.def_id) {
        let index = codegen.temp_name('w', local.def_id.0);
        let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
        emitter.writer.write(&format!("let {index} = "));
        emitter.expr(&projection.index)?;
        emitter.writer.writeln(";");
        emitter.writer.write("let _ = &(");
        crate::expr::write_indexed_list_alias(&mut emitter, local.def_id)?;
        emitter.writer.writeln(");");
        return Ok(());
    }
    if codegen.unsupported_indexed_list_alias(local.def_id) {
        return Err(CodegenError::not_yet(
            "Rust target cannot preserve this indexed list alias across overlapping owner access",
            vec![DiagnosticArg::new(
                "issue",
                "rust_indexed_list_alias_unsupported",
            )],
        ));
    }
    if codegen.unsupported_alias_conflict(local.def_id) {
        let contract = local
            .ty
            .is_some_and(|ty| matches!(type_from_id(ty, types), Type::Interface(_)));
        let issue = if contract {
            "rust_contract_alias_conflict_unsupported"
        } else {
            "rust_projected_alias_conflict_unsupported"
        };
        return Err(CodegenError::not_yet(
            format!(
                "Rust target cannot borrow `{}` as an alias while its source is accessed before the alias's last use",
                codegen.resolve_symbol(local.name)
            ),
            vec![
                DiagnosticArg::new("issue", issue),
                DiagnosticArg::new("local", codegen.resolve_symbol(local.name)),
            ],
        ));
    }
    if let Some(refusal) = codegen.unsupported_rebound_alias(local.def_id) {
        // A rebound alias class that the shared `Rc<RefCell<…>>` carrier
        // cannot represent would otherwise copy or write through and differ
        // from the runner, which re-points the alias. Fail closed by name.
        let local_name = codegen.resolve_symbol(local.name);
        let (issue, detail, other) = match refusal {
            crate::module::ReboundAliasRefusal::ParamSource => (
                "rust_rebound_alias_param_source_unsupported",
                format!(
                    "Rust target cannot re-point the rebound alias class rooted at a non-owned parameter while declaring `{local_name}`"
                ),
                None,
            ),
            crate::module::ReboundAliasRefusal::Capture { member } => (
                "rust_rebound_alias_capture_unsupported",
                format!(
                    "Rust target cannot re-point rebound alias `{local_name}` because closure captures `{}` are not representable",
                    codegen.resolve_symbol(*member)
                ),
                None,
            ),
            crate::module::ReboundAliasRefusal::SharedBorrow { other } => (
                "rust_rebound_alias_shared_borrow_unsupported",
                format!(
                    "Rust target cannot re-point rebound alias `{local_name}` because one statement mutably borrows it while also naming `{}`",
                    codegen.resolve_symbol(*other)
                ),
                Some(codegen.resolve_symbol(*other)),
            ),
        };
        let mut args = vec![
            DiagnosticArg::new("issue", issue),
            DiagnosticArg::new("local", local_name),
        ];
        if let Some(other) = other {
            args.push(DiagnosticArg::new("other", other));
        }
        return Err(CodegenError::not_yet(detail, args));
    }
    if codegen.unsupported_optional_alias_bind(local.def_id) {
        // An unmarked bind aliases its source place; an alias lifted through
        // the option (`Option<&mut Vec<T>>` from a bare container) has no
        // carrier yet, and the copy/move fallback would silently break the
        // aliasing or fail rustc. Fail closed (al2, advisor ruling
        // 2026-09-30 Q2).
        return Err(CodegenError::not_yet(
            format!(
                "Rust target cannot alias a container through `∪ nihil`: `{}` binds an optional container to a non-optional container place that is used again or borrowed from the caller",
                codegen.resolve_symbol(local.name)
            ),
            vec![
                DiagnosticArg::new("issue", "rust_optional_container_alias_bind_unsupported"),
                DiagnosticArg::new("local", codegen.resolve_symbol(local.name)),
            ],
        ));
    }
    if let (Some(kind), Some(ty)) = (codegen.shared_capture(local.def_id), local.ty) {
        return generate_shared_capture_local(codegen, local, kind, ty, types, writer, policy);
    }
    if codegen.alias_emits_as_root(local.def_id).is_some() {
        // The eligible alias is only a second name for its root. Its accepted
        // initializer is a side-effect-free place, and every use emits root.
        return Ok(());
    }
    // `let ref T x ← <owned expr>`: the annotation borrows, so the owned
    // initializer needs a backing binding for the borrow to outlive the
    // statement (E0716 otherwise).
    if let (Some(ty), Some(init)) = (local.ty, local.init.as_ref()) {
        let (marker, payload) = types.peel_access_marker(ty);
        if marker == Some(radix_types::AccessMarker::Ref)
            && types.is_bounded_buffer(ty)
            && matches!(init.kind, HirExpressionKind::If { .. })
            && bounded_conditional_sources(codegen, init, types)
        {
            writer.write("let ");
            if codegen.local_requires_mutable_binding(local.def_id)
                || hygiene.is_some_and(|facts| facts.has_live_assignment(local.def_id))
                || (hygiene.is_none() && local.mutable)
            {
                writer.write("mut ");
            }
            writer.write(&codegen.rust_binding_ident(local.def_id, local.name));
            writer.write(": ");
            writer.write(&local_type_to_rust(codegen, local, ty, types));
            writer.write(" = ");
            write_bounded_conditional_borrow(codegen, init, types, writer, policy)?;
            writer.writeln(";");
            return Ok(());
        }
        if marker == Some(radix_types::AccessMarker::Ref)
            && types.is_bounded_buffer(ty)
            && matches!(
                init.kind,
                HirExpressionKind::If { .. } | HirExpressionKind::Match { .. }
            )
        {
            return Err(CodegenError::not_yet(
                "Rust target cannot borrow mixed or unsupported bounded view alternatives",
                vec![],
            ));
        }
        if marker == Some(radix_types::AccessMarker::Ref)
            && (crate::types::is_byte_slice_view_payload(payload, types)
                && !matches!(init.kind, HirExpressionKind::Path(_))
                || types.is_bounded_buffer(ty)
                    && matches!(
                        init.kind,
                        HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..)
                    ))
            && expr_returns_ref(codegen, init, types)
        {
            writer.write("let ");
            if codegen.local_requires_mutable_binding(local.def_id)
                || hygiene.is_some_and(|facts| facts.has_live_assignment(local.def_id))
                || (hygiene.is_none() && local.mutable)
            {
                writer.write("mut ");
            }
            writer.write(&codegen.rust_binding_ident(local.def_id, local.name));
            writer.write(": ");
            writer.write(&local_type_to_rust(codegen, local, ty, types));
            writer.write(" = ");
            generate_target_typed_expr(codegen, init, ty, types, writer, policy)?;
            writer.writeln(";");
            return Ok(());
        }
        if marker == Some(radix_types::AccessMarker::Ref)
            && types.is_explicit_value(ty)
            && !matches!(init.kind, HirExpressionKind::Path(_))
            && bounded_borrow_place(init, types)
        {
            writer.write("let ");
            if codegen.local_requires_mutable_binding(local.def_id)
                || hygiene.is_some_and(|facts| facts.has_live_assignment(local.def_id))
                || (hygiene.is_none() && local.mutable)
            {
                writer.write("mut ");
            }
            writer.write(&codegen.rust_binding_ident(local.def_id, local.name));
            writer.write(": ");
            writer.write(&local_type_to_rust(codegen, local, ty, types));
            writer.write(" = ");
            let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
            crate::expr::write_alias_place_borrow(&mut emitter, init, false)?;
            writer.writeln(";");
            return Ok(());
        }
        if matches!(
            marker,
            Some(radix_types::AccessMarker::Ref | radix_types::AccessMarker::Mut)
        ) && !matches!(init.kind, HirExpressionKind::Path(_))
            && !(optional_ref_value_type(ty, types).is_some()
                && (alias_bind_place_root(init, types).is_some()
                    || matches!(init.kind, HirExpressionKind::Literal(HirLiteral::Nil))))
        {
            let backing = codegen.temp_name('w', local.def_id.0);
            writer.write("let ");
            writer.write(&backing);
            writer.write(": ");
            writer.write(&crate::types::type_to_rust(codegen, payload, types));
            writer.write(" = ");
            if expr_returns_ref(codegen, init, types) {
                writer.write("(*(");
                generate_target_typed_expr(codegen, init, payload, types, writer, policy)?;
                writer.write("))");
                writer.write(crate::expr::owned_clone_suffix(codegen, init, types));
                writer.writeln(";");
            } else {
                generate_target_typed_expr(codegen, init, payload, types, writer, policy)?;
                writer.writeln(";");
            }
            writer.write("let ");
            let optional_ref = optional_ref_value_type(ty, types).is_some();
            if optional_ref
                && (codegen.local_requires_mutable_binding(local.def_id)
                    || hygiene.is_some_and(|facts| facts.has_live_assignment(local.def_id))
                    || (hygiene.is_none() && local.mutable))
            {
                writer.write("mut ");
            }
            writer.write(&codegen.rust_binding_ident(local.def_id, local.name));
            writer.write(": ");
            writer.write(&local_type_to_rust(codegen, local, ty, types));
            if optional_ref {
                writer.write(" = ");
                writer.write(&backing);
                writer.writeln(".as_ref();");
            } else {
                writer.write(" = &");
                writer.write(&backing);
                writer.writeln(";");
            }
            return Ok(());
        }
    }
    // Mutability is the only local-binding policy owned here. Borrow modes,
    // option shape, and collection details come from the type table through
    // `type_to_rust`.
    // SCR-09P-04: with whole-body hygiene facts, `mut` is emitted only on
    // proven mutable use — the SCR-09M-b mutable-locals prepass
    // (E0384/E0596) plus direct assignment facts. A `varia` spelling with no
    // emitted mutation drops `mut`; without facts (handled arms, `expr/`
    // control bodies) the conservative pre-hygiene posture is kept.
    // MU-1 alias-on-bind: a place-initialized binding aliases its source
    // instead of moving or cloning it. Same-payload, unprojected aliases that
    // are never rebound emit no carrier; every use names their root. Aliases
    // outside that set keep the existing borrow/handle representation.
    let alias_source = codegen.local_alias_bind_source(local.def_id);
    let explicit_mut_alias = alias_source.is_some()
        && local.ty.is_some_and(|ty| {
            types.peel_access_marker(ty).0 == Some(radix_types::AccessMarker::Mut)
        });
    // The root-renamed representation is admitted only for matching payloads
    // and never-rebound places; aliases outside that set retain a carrier.
    let owned_alias_handle = alias_source.is_some()
        && !explicit_mut_alias
        && local
            .ty
            .is_some_and(|ty| local_alias_uses_owned_handle(types, ty));
    // Genuinely unused binding (SCR-09P-04): never read, never assigned. The
    // alias bind itself has no effect for such a local, so it is not emitted;
    // every other elided binding keeps its initializer evaluation (and its
    // annotation, so inference still has the type) as `let _: T = ...`.
    // Live tuus cursor payloads are referenced by generated cursor
    // machinery rather than source paths — never elide those.
    let cursor_payload = codegen.live_tuus_cursor_payload(local.def_id).is_some();
    // A run-time `let size` binding is read by any store node that renders it as
    // a witness end, so it keeps its name and initializer even when no source
    // expression mentions it.
    let size_witness = local.size == radix_hir::HirLocalSize::Runtime;
    let unused =
        !cursor_payload && !size_witness && hygiene.is_some_and(|facts| facts.unused(local.def_id));
    if unused && (alias_source.is_some() || local.init.is_none()) {
        return Ok(());
    }
    let proven_mut = codegen.local_requires_mutable_binding(local.def_id)
        || hygiene.is_some_and(|facts| facts.has_live_assignment(local.def_id));
    let declared_mut = match hygiene {
        // Without a whole-body view, keep the pre-hygiene posture.
        None => local.mutable,
        // A `varia` spelling alone is not proof: keep `mut` only when the
        // local is a method receiver (mutation through the receiver is not
        // always visible as an assignment). Cursor payloads keep the old
        // posture — the cursor protocol borrows them mutably.
        Some(facts) => local.mutable && (cursor_payload || facts.is_receiver(local.def_id)),
    };
    let alias_mut = alias_source.is_some_and(|_| explicit_mut_alias || proven_mut || declared_mut);
    // A stored promise's Rust type is the anonymous future an async call
    // produces. `impl Future` is not a legal local annotation (E0562), and a
    // `dyn`/`Pin<Box<..>>` carrier would need boxing at every store, so the
    // binding leaves its type to the initializer instead.
    let promise_local = local.ty.is_some_and(|ty| type_id_is_promise(ty, types));
    writer.write("let ");
    if unused {
        writer.write("_");
        if let Some(ty) = local.ty
            && !promise_local
        {
            writer.write(": ");
            writer.write(&local_type_to_rust(codegen, local, ty, types));
        }
    } else {
        if proven_mut
            || declared_mut
            || (hygiene.is_none() && local.init.is_none() && local.ty.is_some())
            || alias_mut
        {
            writer.write("mut ");
        }
        writer.write(&codegen.rust_binding_ident(local.def_id, local.name));

        if let Some(ty) = local.ty
            && !promise_local
        {
            writer.write(": ");
            let mut rust_ty = if explicit_mut_alias {
                crate::types::type_to_rust(codegen, types.peel_access_marker(ty).1, types)
            } else {
                local_type_to_rust(codegen, local, ty, types)
            };
            if alias_source.is_some() && !owned_alias_handle {
                if let Some(inner) = rust_ty
                    .strip_prefix("Box<")
                    .and_then(|t| t.strip_suffix('>'))
                    .filter(|t| t.starts_with("dyn "))
                {
                    rust_ty = inner.to_owned();
                }
                rust_ty = if alias_mut {
                    format!("&mut {rust_ty}")
                } else {
                    format!("&{rust_ty}")
                };
            }
            writer.write(&rust_ty);
        }
    }

    let await_store_init = awaited_local_initializer(local, types);
    if let Some(init) = await_store_init.as_ref().or(local.init.as_ref()) {
        if let Some(ty) = local.ty.filter(|ty| types.is_copy_view(*ty))
            && !matches!(init.kind, HirExpressionKind::Literal(HirLiteral::Nil))
        {
            let (_, payload) = types.peel_access_marker(ty);
            let optional = crate::expr::expr_may_already_produce_option(codegen, init, types);
            let lift = type_id_is_option(payload, types) && !optional;
            let source_ty = if lift {
                option_inner_or_self(payload, types)
            } else {
                payload
            };
            if let Some(suffix) =
                crate::class_state::copy_suffix(codegen, source_ty, optional, types)
            {
                writer.write(if lift { " = Some((" } else { " = (" });
                let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
                emitter.expr_as_type(init, source_ty)?;
                emitter.writer.write(")");
                emitter.writer.write(&suffix);
                emitter.writer.writeln(if lift { ");" } else { ";" });
                return Ok(());
            }
        }
        if local
            .ty
            .is_some_and(|ty| optional_ref_value_type(ty, types).is_some())
        {
            writer.write(" = ");
            let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
            crate::expr::write_optional_ref_value(&mut emitter, init)?;
            writer.writeln(";");
            return Ok(());
        }
        if owned_alias_handle && let Some(ty) = local.ty {
            writer.write(" = ");
            let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
            emitter.expr_as_type(init, ty)?;
            emitter.writer.writeln(".clone();");
            return Ok(());
        }
        if alias_source.is_some() {
            writer.write(" = ");
            let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
            crate::expr::write_alias_place_borrow(&mut emitter, init, alias_mut)?;
            writer.writeln(";");
            return Ok(());
        }
        // A `ref` local that is re-pointed later is not an alias-bind row; its
        // initializer place is still borrowed, never cloned.
        if let Some(ty) = local.ty
            && matches!(init.kind, HirExpressionKind::Path(_))
            && matches!(
                types.peel_access_marker(ty).0,
                Some(radix_types::AccessMarker::Ref)
            )
        {
            writer.write(" = ");
            let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
            crate::expr::write_alias_place_borrow(&mut emitter, init, false)?;
            writer.writeln(";");
            return Ok(());
        }
        // A non-alias local initialized from a call returning `ref T` (whose
        // local type is owned `T`) clones the borrowed value.
        if local
            .ty
            .is_some_and(|ty| types.peel_access_marker(ty).0.is_none())
            && expr_returns_ref(codegen, init, types)
        {
            writer.write(" = ");
            let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
            if !crate::expr::write_fixed_list_view_copy(&mut emitter, init)? {
                emitter.writer.write("(*(");
                emitter.expr(init)?;
                emitter.writer.write("))");
                emitter
                    .writer
                    .write(crate::expr::owned_clone_suffix(codegen, init, types));
            }
            emitter.writer.writeln(";");
            return Ok(());
        }
        // SCR-07: a decided plan row is authoritative for duplicate-then-own
        // at the initializer use site; the copy-view/indexed-shape queries
        // remain only as the unplanned fallback.
        let clone_init = local_init_clones_value(codegen, local, init, local.ty, types)?;
        let clone_suffix = local_init_clone_suffix(codegen, init, local.ty, types);
        writer.write(" = ");
        if let Some(ty) = local.ty
            && matches!(type_from_id(ty, types), Type::SizedNumeric(Primitive::Int, width)
                if width.int_bit_width().is_some_and(|bits| bits == 256 || bits == 512))
        {
            let site = radix_hir::HirStoreSite {
                kind: radix_hir::HirStoreKind::Declaration,
                slot: Some(local.name),
                inferred_from: None,
                inferred_text: None,
            };
            let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
            crate::expr::generate_integer_store(&mut emitter, init, ty, &site)?;
            emitter.writer.writeln(";");
            return Ok(());
        }
        if codegen.live_tuus_cursor_payload(local.def_id).is_some() {
            if let HirExpressionKind::MethodCall(receiver, method, type_args, args, _) = &init.kind
                && type_args.is_empty()
                && args.is_empty()
                && IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method))
                    == Some(IntrinsicId::Iterator)
            {
                let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
                generate_tuus_cursor_local_init(&mut emitter, receiver)?;
                writer.writeln(";");
                return Ok(());
            }
            return Err(CodegenError {
                message: "live tuus cursor local initializer must be a direct tuus.cursor() call"
                    .to_owned(),
                args: Vec::new(),
            });
        } else if let Some(value_ty) = local_optional_value_type(codegen, local, types) {
            if clone_init
                && alias_bind_place_root(init, types).is_some()
                && !crate::expr::expr_may_already_produce_option(codegen, init, types)
            {
                // Lifting a place into an optional slot: clone the value, then
                // wrap. `Some(place).clone()` moves the place (the clone only
                // duplicates the wrapper).
                let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
                emitter.writer.write("Some(");
                emitter.expr_as_type(init, value_ty)?;
                emitter
                    .writer
                    .write(crate::expr::owned_clone_suffix(codegen, init, types));
                emitter.writer.write(")");
            } else {
                generate_optional_target_expr(codegen, init, value_ty, types, writer, policy)?;
                if clone_init {
                    writer.write(clone_suffix);
                }
            }
        } else if let HirExpressionKind::ConversionAssign {
            target,
            source,
            recovery,
            params,
            ..
        } = &init.kind
            && matches!(&target.kind, HirExpressionKind::Path(def) if *def == local.def_id)
            && let Some(target_ty) = local.ty
        {
            // `T x ↤ value`: the declaration itself is the store, so the
            // initializer is only the `source ↦ T ⊥ recovery` conversion.
            // Must precede the value coercions: their `expr_as_type` route
            // fuses an `x = …` place store into x's own initializer (U7).
            // A ConversioAssign targeting a different place falls through to
            // ordinary typed-expression emission below.
            let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
            let conversion_target = HirConversionTarget::Type(target_ty);
            crate::expr::generate_conversion_expr_with_emitter(
                &mut emitter,
                source,
                &conversion_target,
                params,
                recovery.as_deref(),
                Some(target_ty),
            )?;
            if clone_init {
                writer.write(clone_suffix);
            }
        } else if let Some(target_ty) = local_dynamic_value_type(local, types) {
            generate_target_typed_expr(codegen, init, target_ty, types, writer, policy)?;
            if clone_init {
                writer.write(clone_suffix);
            }
        } else if let Some(target_ty) = local_nominal_union_type(local, types) {
            // U2: a nominal-union binding stores the sealed wrapper; member
            // initializers wrap at the boundary. Clone the member before
            // wrapping so `Wrapper::from(x.clone())` never moves `x`.
            let wrapped = if clone_init && clone_suffix != ".deep_copy()" {
                let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
                crate::expr::try_write_nominal_union_value_clone(&mut emitter, init, target_ty)?
            } else {
                false
            };
            if !wrapped {
                generate_target_typed_expr(codegen, init, target_ty, types, writer, policy)?;
                if clone_init {
                    writer.write(clone_suffix);
                }
            }
        } else if let Some(target_ty) = local.ty
            && clone_init
            && codegen.uses_shared_collection_handles()
            && crate::expr::type_contains_shared_collection(target_ty, types)
        {
            // `copy` duplicates collection contents, not merely the Rc
            // handles: every shared `map`/`set` layer at any depth is rebuilt.
            let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
            let (prefix, suffix) =
                crate::expr::shared_collection_duplicate_parts(codegen, target_ty, types)?;
            emitter.writer.write(&prefix);
            emitter.expr_as_type(init, target_ty)?;
            emitter.writer.write(&suffix);
        } else if let Some(target_ty) = local.ty {
            let mut emitter = ExprEmitter::new(
                codegen,
                types,
                writer,
                policy.with_promise_value(type_id_is_promise(target_ty, types)),
            );
            if !clone_init || !crate::expr::write_fixed_list_view_copy(&mut emitter, init)? {
                emitter.expr_as_type(init, target_ty)?;
                // An owned field read may already deploy this clone at the
                // use site; do not duplicate it again at the local store.
                let field_clone_deployed = clone_suffix == ".clone()"
                    && local.ty.is_some_and(|ty| types.is_copy_view(ty))
                    && crate::expr::owned_field_read_clones(&emitter, init)?;
                if clone_init && !field_clone_deployed {
                    emitter.writer.write(clone_suffix);
                }
            }
        } else {
            crate::expr::generate_expr_with_policy(codegen, init, types, writer, policy)?;
            if clone_init {
                writer.write(clone_suffix);
            }
        }
    } else if let Some(ty) = local.ty {
        writer.write(" = ");
        writer.write(&uninitialized_local_zero_expr(ty, types));
    }

    writer.writeln(";");
    Ok(())
}

/// Declare a captured binding whose sharing is observable as a shared cell:
/// `let n: Rc<Cell<T>> = Rc::new(Cell::new(init));` (or `RefCell` for a
/// non-Copy payload). Each execution of the declaration builds a fresh cell,
/// so a loop body gets one per iteration; closures clone the `Rc` and alias
/// the enclosing storage (operator ruling 2026-09-24).
///
/// A member of a rebound alias class (`rebound_alias_cells`) instead shares
/// its source's carrier (`let mut l_b = Rc::clone(&l_a);`) and is `mut`,
/// because a rebind re-wraps that carrier (see `write_shared_capture_store`).
/// A class with a non-owned parameter member, a closure-referenced member, or
/// two members named by one statement is refused by name instead.
fn generate_shared_capture_local(
    codegen: &RustCodegen<'_>,
    local: &HirLocal,
    kind: crate::module::SharedCellKind,
    ty: TypeId,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
) -> Result<(), CodegenError> {
    // An alias class member whose initializer names another member shares that
    // member's carrier: a fresh cell would make the two names independent
    // before the rebind the runner re-points. No `Rc::new` and no payload copy.
    if let Some(init) = &local.init
        && let HirExpressionKind::Path(source) = &init.kind
        && codegen.is_rebound_alias_cell(*source)
        && codegen.is_rebound_alias_cell(local.def_id)
    {
        writer.write("let mut ");
        writer.write(&codegen.rust_binding_ident(local.def_id, local.name));
        writer.write(" = std::rc::Rc::clone(&");
        writer.write(codegen.resolve_def(*source));
        writer.writeln(");");
        return Ok(());
    }
    let cell = match kind {
        crate::module::SharedCellKind::Cell => "std::cell::Cell",
        crate::module::SharedCellKind::RefCell => "std::cell::RefCell",
    };
    writer.write("let ");
    if codegen.is_rebound_alias_cell(local.def_id) {
        // A rebind (`b ← value`) re-points the carrier, which assigns the
        // binding (E0384 otherwise).
        writer.write("mut ");
    }
    writer.write(&codegen.rust_binding_ident(local.def_id, local.name));
    writer.write(": std::rc::Rc<");
    writer.write(cell);
    writer.write("<");
    writer.write(&local_type_to_rust(codegen, local, ty, types));
    writer.write(">> = std::rc::Rc::new(");
    writer.write(cell);
    writer.write("::new(");
    if let Some(init) = &local.init {
        // WHY: an optional slot stores `Some(..)` for a present initializer, the
        // same as the uncaptured declaration path.
        if let Some(value_ty) = local_optional_value_type(codegen, local, types) {
            generate_optional_target_expr(codegen, init, value_ty, types, writer, policy)?;
        } else {
            generate_target_typed_expr(codegen, init, ty, types, writer, policy)?;
        }
        let clone_init = local_init_clones_value(codegen, local, init, Some(ty), types)?;
        if clone_init {
            writer.write(".clone()");
        }
    } else {
        writer.write(&uninitialized_local_zero_expr(ty, types));
    }
    writer.writeln("));");
    Ok(())
}

/// Choose the zero-initializer expression for an uninitialized local binding.
///
/// Generated nominal types (`Struct`, `Enum`, `Record`, `Union`) and several
/// `faber::` runtime carriers implement `faber::FaberZero` without implementing
/// `Default`. Plain std scalars and containers stay on `Default::default()` so
/// runtime-free crates do not acquire a `faber::` dependency and continue to
/// compile with standalone `rustc`. Tuples are initialized element-by-element
/// whenever any member requires `FaberZero`, which avoids the arity-8 limit on
/// `impl_tuple_zero!` and handles mixed tuples such as `(T, V)`.
fn uninitialized_local_zero_expr(ty: TypeId, types: &TypeTable) -> String {
    fn visit(ty: TypeId, types: &TypeTable, seen: &mut FxHashSet<TypeId>) -> String {
        if !seen.insert(ty) {
            return "Default::default()".to_owned();
        }
        if type_id_is_option(ty, types) {
            return "Default::default()".to_owned();
        }
        let expr = match types.get(ty) {
            Type::Alias(_, inner) => visit(*inner, types, seen),
            Type::Tuple(members)
                if members
                    .iter()
                    .any(|member| type_needs_faber_zero(*member, types)) =>
            {
                let parts = members
                    .iter()
                    .map(|member| {
                        let mut branch_seen = seen.clone();
                        visit(*member, types, &mut branch_seen)
                    })
                    .collect::<Vec<_>>();
                if parts.len() == 1 {
                    format!("({},)", parts[0])
                } else {
                    format!("({})", parts.join(", "))
                }
            }
            _ if type_needs_faber_zero(ty, types) => "faber::FaberZero::faber_zero()".to_owned(),
            _ => "Default::default()".to_owned(),
        };
        seen.remove(&ty);
        expr
    }

    visit(ty, types, &mut FxHashSet::default())
}

/// Whether `ty` implements `faber::FaberZero` rather than Rust's `Default`.
///
/// Types containing an unconstrained generic `Type::Param` fall back to
/// `Default::default()` because plain generic functions emit a `Default` bound
/// rather than `faber::FaberZero`.
pub(crate) fn type_needs_faber_zero(ty: TypeId, types: &TypeTable) -> bool {
    fn space_ref_contains_type_param(
        space: &radix_types::SpaceRef,
        types: &TypeTable,
        seen: &mut FxHashSet<TypeId>,
    ) -> bool {
        match space {
            radix_types::SpaceRef::Named(_) => false,
            radix_types::SpaceRef::Specialize { base, args } => {
                space_ref_contains_type_param(base, types, seen)
                    || args.iter().any(|arg| match arg {
                        radix_types::AppliedArg::Type(child) => {
                            contains_type_param(*child, types, seen)
                        }
                        radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => {
                            false
                        }
                    })
            }
            radix_types::SpaceRef::Refine { base, .. }
            | radix_types::SpaceRef::Apply { base, .. } => {
                space_ref_contains_type_param(base, types, seen)
            }
            radix_types::SpaceRef::Mapping { domain, codomain }
            | radix_types::SpaceRef::Binder {
                domain,
                body: codomain,
                ..
            } => {
                space_ref_contains_type_param(domain, types, seen)
                    || space_ref_contains_type_param(codomain, types, seen)
            }
            radix_types::SpaceRef::Binary { left, right, .. }
            | radix_types::SpaceRef::Relation { left, right } => {
                space_ref_contains_type_param(left, types, seen)
                    || space_ref_contains_type_param(right, types, seen)
            }
        }
    }

    fn contains_type_param(ty: TypeId, types: &TypeTable, seen: &mut FxHashSet<TypeId>) -> bool {
        if !seen.insert(ty) {
            return false;
        }
        match types.get(ty) {
            Type::Param(_) => true,
            Type::Alias(_, inner)
            | Type::Ref(_, inner)
            | Type::Option(inner)
            | Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::Queue(inner)
            | Type::BoundedQueue { element: inner, .. }
            | Type::Stack(inner)
            | Type::BoundedStack { element: inner, .. }
            | Type::Heap { element: inner, .. }
            | Type::Set(inner)
            | Type::Range(inner, _)
            | Type::Tensor(inner, _)
            | Type::Vector(inner, _)
            | Type::Matrix(inner, _)
            | Type::Sparse(inner, _) => contains_type_param(*inner, types, seen),
            Type::Map(key, value) | Type::Ledger(key, value) => {
                contains_type_param(*key, types, seen) || contains_type_param(*value, types, seen)
            }
            Type::Record(fields) => fields
                .values()
                .any(|field| contains_type_param(*field, types, seen)),
            Type::Tuple(members) | Type::Union(members) | Type::Intersection(members) => members
                .iter()
                .any(|member| contains_type_param(*member, types, seen)),
            Type::Applied(base, args) => {
                contains_type_param(*base, types, seen)
                    || args.iter().any(|arg| match arg {
                        radix_types::AppliedArg::Type(child) => {
                            contains_type_param(*child, types, seen)
                        }
                        radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => {
                            false
                        }
                    })
            }
            // Spaces and points are refused before Rust emission; inspect
            // specialized space arguments so nested type parameters are still seen.
            Type::Space(_) => false,
            Type::Point(space) => space_ref_contains_type_param(space, types, seen),
            _ => false,
        }
    }

    fn visit(ty: TypeId, types: &TypeTable, seen: &mut FxHashSet<TypeId>) -> bool {
        if !seen.insert(ty) || type_id_is_option(ty, types) {
            return false;
        }
        match types.get(ty) {
            Type::Struct(_) | Type::Enum(_) | Type::Record(_) | Type::Union(_) => true,
            Type::Primitive(
                Primitive::Ascii
                | Primitive::Json
                | Primitive::Unknown
                | Primitive::Value
                | Primitive::Regex
                | Primitive::Match
                | Primitive::Instant,
            )
            | Type::SizedInstant(_)
            | Type::BoundedAscii { .. }
            | Type::BoundedString { .. }
            | Type::BoundedBytes { .. }
            | Type::Tensor(_, _)
            | Type::Vector(_, _)
            | Type::Matrix(_, _)
            | Type::Sparse(_, _)
            | Type::Range(_, _) => true,
            Type::SizedNumeric(Primitive::Int, width) => width.is_unbounded(),
            Type::Alias(_, inner) => visit(*inner, types, seen),
            Type::Applied(base, _) => visit(*base, types, seen),
            Type::Tuple(members) => members.iter().any(|member| {
                let mut branch_seen = seen.clone();
                visit(*member, types, &mut branch_seen)
            }),
            // Spaces and points are refused before Rust emission and do not implement FaberZero.
            Type::Space(_) | Type::Point(_) => false,
            _ => false,
        }
    }

    if contains_type_param(ty, types, &mut FxHashSet::default()) {
        return false;
    }
    visit(ty, types, &mut FxHashSet::default())
}

/// The initializer of an await-binding, with its promise resolved.
///
/// `HirLocal::await_store_init` covers the narrowing store (the awaited value
/// is checked into a slot) and nothing else, because the ordinary case relied
/// on an async call awaiting itself. A promise stored in a local is not a call:
/// `let int x ↢ stored` must await `stored` at this binding, so an await local
/// without a narrowing store gets the same resolved-value wrapper here.
fn awaited_local_initializer(local: &HirLocal, types: &TypeTable) -> Option<HirExpression> {
    if let Some(narrowed) = local.await_store_init(types) {
        return Some(narrowed);
    }
    if !local.is_await {
        return None;
    }
    let init = local.init.as_ref()?;
    let awaited = match init.ty.map(|ty| type_from_id(ty, types)) {
        Some(Type::Promise(inner) | Type::PromiseFailable(inner, _)) => inner,
        _ => return None,
    };
    Some(HirExpression {
        id: HirId(u32::MAX - 2),
        kind: HirExpressionKind::ReturnAwait(Box::new(init.clone())),
        ty: Some(awaited),
        span: init.span,
    })
}

fn local_type_to_rust(
    codegen: &RustCodegen<'_>,
    local: &HirLocal,
    ty: TypeId,
    types: &TypeTable,
) -> String {
    if let Some(payload_ty) = codegen.live_tuus_cursor_payload(local.def_id) {
        return live_tuus_cursor_rust_type(codegen, payload_ty, types);
    }

    if let Some(payload) = optional_ref_value_type(ty, types) {
        return format!("Option<&{}>", type_to_rust(codegen, payload, types));
    }

    if local
        .init
        .as_ref()
        .is_some_and(|init| matches!(init.kind, HirExpressionKind::Literal(HirLiteral::Nil)))
        && matches!(type_from_id(ty, types), Type::Primitive(Primitive::None))
    {
        return "Option<()>".to_owned();
    }

    if let Type::SizedNumeric(Primitive::Int, width) = type_from_id(ty, types)
        && let Some(bits @ (256 | 512)) = width.int_bit_width()
    {
        return format!("faber::exact::WideProduct<{}>", bits / 64);
    }
    let previous = codegen.replace_cursor_lifetime("'_");
    let rendered = owned_type_to_rust(codegen, ty, types);
    codegen.replace_cursor_lifetime(previous);
    rendered
}

fn generate_optional_target_expr(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    value_ty: TypeId,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
) -> Result<(), CodegenError> {
    let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
    emitter.expr_as_optional_target(expr, value_ty)
}

fn generate_target_typed_expr(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    target_ty: TypeId,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
) -> Result<(), CodegenError> {
    let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
    emitter.expr_as_type(expr, target_ty)
}

pub(crate) fn generate_return_value_expr(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
) -> Result<(), CodegenError> {
    if let Some((function, params)) = codegen.current_shape_function()
        && let Some(relations) = return_shape_relations(codegen, function, expr, types)
    {
        let temp = format!(
            "{}_return_shape",
            radix_codegen_shared::hygiene::temp(expr.id.0)
        );
        writer.write("{ ");
        let witnesses = return_shape_witnesses(types, &relations, expr.id.0);
        let snapshots = crate::shape_boundary::write_return_shape_witness_snapshots(
            codegen, types, function, &params, &witnesses, &temp, writer,
        )?;
        writer.write("let ");
        writer.write(&temp);
        writer.write(" = ");
        generate_return_value_expr_unchecked(codegen, expr, types, writer, policy)?;
        writer.write("; ");
        write_function_return_shape_guards(
            codegen, function, &params, expr, &temp, &relations, &snapshots, types, writer, policy,
        )?;
        writer.write(&temp);
        writer.write(" }");
        return Ok(());
    }

    generate_return_value_expr_unchecked(codegen, expr, types, writer, policy)
}

fn generate_return_value_expr_unchecked(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
) -> Result<(), CodegenError> {
    if let Some(value_ty) = return_optional_value_type(codegen, types) {
        generate_optional_target_expr(codegen, expr, value_ty, types, writer, policy)?;
        return Ok(());
    }

    // WHY: value widening belongs at coercion boundaries (locals, args, returns),
    // not inside runtime method-call emission.
    if let Some(return_ty) = codegen.current_return_ty() {
        if types.is_ref_view(return_ty)
            && types.is_bounded_buffer(return_ty)
            && matches!(
                expr.kind,
                HirExpressionKind::If { .. } | HirExpressionKind::Match { .. }
            )
        {
            if bounded_conditional_sources(codegen, expr, types) {
                return write_bounded_conditional_borrow(codegen, expr, types, writer, policy);
            }
            return Err(CodegenError::not_yet(
                "Rust target cannot borrow mixed or unsupported bounded view alternatives",
                vec![],
            ));
        }
        if types.is_ref_view(return_ty)
            && types.is_bounded_buffer(return_ty)
            && bounded_borrow_place(expr, types)
        {
            let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
            crate::expr::write_alias_place_borrow(&mut emitter, expr, false)?;
            return Ok(());
        }
        if matches!(
            types.get(return_ty),
            Type::Ref(radix_types::SemanticMutability::Immutable, _)
        ) && matches!(expr.kind, HirExpressionKind::Path(_))
        {
            let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
            crate::expr::write_alias_place_borrow(&mut emitter, expr, false)?;
            return Ok(());
        }
        if type_id_is_value(return_ty, types) || type_id_is_dynamic_value(return_ty, types) {
            return generate_target_typed_expr(codegen, expr, return_ty, types, writer, policy);
        }
        // A bounded-list return materializes the `ListaN` carrier at the
        // boundary: `return [3]` is an array literal whose element count
        // equals the capacity by construction, the same coercion a local
        // binding applies (7562d0cf1).
        if matches!(type_from_id(return_ty, types), Type::BoundedArray { .. })
            && matches!(expr.kind, HirExpressionKind::Array(_))
        {
            return generate_target_typed_expr(codegen, expr, return_ty, types, writer, policy);
        }
        // U2: a nominal-union return wraps member values into the sealed
        // wrapper at the boundary.
        if let Type::Union(members) = type_from_id(return_ty, types)
            && crate::heritage::union_is_nominal(&members, types)
        {
            return generate_target_typed_expr(codegen, expr, return_ty, types, writer, policy);
        }
        // A JSON value literal returned as `tabula<K,V>` lowers to a real map,
        // the same coercion locals and arguments apply.
        if matches!(types.get(return_ty), Type::Map(_, _))
            && matches!(
                expr.kind,
                HirExpressionKind::Literal(HirLiteral::JsonValue(_))
            )
        {
            return generate_target_typed_expr(codegen, expr, return_ty, types, writer, policy);
        }
    }

    if return_value_requires_optional_unwrap(codegen, expr, types) {
        writer.write("(");
        crate::expr::generate_expr_with_policy(codegen, expr, types, writer, policy)?;
        writer.write(").");
        writer.write("expect");
        writer.write("(\"nonnull value required\")");
        return Ok(());
    }

    if return_value_requires_option_unwrap(codegen, expr, types) {
        let borrowed_option = matches!(expr.kind, HirExpressionKind::Path(def_id)
            if codegen.binding_is_borrowed_param(def_id));
        if borrowed_option {
            writer.write("*");
        }
        if crate::expr::write_shadowed_read(codegen, types, expr, writer) {
            return Ok(());
        }
        crate::expr::generate_expr_with_policy(codegen, expr, types, writer, policy)?;
        // `in` storage (`Option<&mut T>`) has no `Clone` bound; the narrowed
        // value stays a `&mut T` reborrow instead of an owned clone.
        if let HirExpressionKind::Path(def_id) = &expr.kind {
            crate::expr::write_narrowed_option_unwrap_suffix(codegen, types, *def_id, writer);
        } else {
            writer.write(".clone().unwrap()");
        }
        return Ok(());
    }

    // SCR-07: a decided plan row is authoritative for duplicate-then-own at
    // this return use site; the borrowed-param shape query remains only as
    // the unplanned fallback.
    let return_clones = match crate::expr::planned_clone_at(codegen, expr.id)? {
        Some(planned) => planned,
        None => return_value_requires_borrowed_clone(codegen, expr, types),
    };
    if return_clones {
        let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
        if !crate::expr::write_fixed_list_view_copy(&mut emitter, expr)? {
            emitter.expr(expr)?;
            emitter
                .writer
                .write(crate::expr::owned_clone_suffix(codegen, expr, types));
        }
        return Ok(());
    }

    if let Some(return_ty) = codegen.current_return_ty() {
        let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
        if crate::expr::write_integer_reduction_return(&mut emitter, expr, return_ty)? {
            return Ok(());
        }
        if matches!(types.get(return_ty), Type::Primitive(Primitive::String)) {
            return generate_target_typed_expr(codegen, expr, return_ty, types, writer, policy);
        }
        // Interface returns render as `Box<dyn Trait>`; route through the
        // target-typed seam so concrete bodies get boxed.
        if boxed_dyn_interface_target(codegen, return_ty, types).is_some() {
            return generate_target_typed_expr(codegen, expr, return_ty, types, writer, policy);
        }
        if return_value_requires_numeric_widening(codegen, expr, return_ty, types) {
            return generate_target_typed_expr(codegen, expr, return_ty, types, writer, policy);
        }
    }

    crate::expr::generate_expr_with_policy(codegen, expr, types, writer, policy)
}

pub(crate) fn has_shape_return_guard(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
) -> bool {
    codegen
        .current_shape_function()
        .is_some_and(|(function, _)| {
            return_shape_relations(codegen, function, expr, types).is_some()
        })
}

fn return_shape_relations(
    codegen: &RustCodegen<'_>,
    function: DefId,
    expr: &HirExpression,
    types: &TypeTable,
) -> Option<Vec<crate::shape_boundary::ShapeRelation>> {
    // Conversion target obligations describe the successful conversion, not a
    // recovered value. Keep independently declared return-axis obligations.
    let recovered_shapes = match (&expr.kind, codegen.current_return_ty()) {
        (
            HirExpressionKind::Conversion {
                target: radix_hir::HirConversionTarget::Type(target),
                recovery: Some(_),
                ..
            },
            Some(ret),
        ) => match (type_from_id(*target, types), type_from_id(ret, types)) {
            (Type::Tensor(_, target), Type::Tensor(_, ret)) => {
                match (types.get_index(target), types.get_index(ret)) {
                    (radix_types::IndexExpr::Tuple(target), radix_types::IndexExpr::Tuple(ret)) => {
                        Some((target, ret))
                    }
                    _ => None,
                }
            }
            _ => None,
        },
        _ => None,
    };
    let relations: Vec<_> = codegen
        .shape_function_relations(function)
        .iter()
        .copied()
        .filter(|relation| {
            if relation.boundary != crate::shape_boundary::ShapeRelationBoundary::FunctionReturn {
                return false;
            }
            let (axis, witness) =
                match (
                    types.get_index(relation.left),
                    types.get_index(relation.right),
                ) {
                    (
                        radix_types::IndexExpr::Runtime(
                            radix_types::RuntimeExtentId::ExpressionAxis { expression, axis },
                        ),
                        _,
                    ) if *expression == expr.id.0 => (Some(*axis as usize), relation.right),
                    (
                        _,
                        radix_types::IndexExpr::Runtime(
                            radix_types::RuntimeExtentId::ExpressionAxis { expression, axis },
                        ),
                    ) if *expression == expr.id.0 => (Some(*axis as usize), relation.left),
                    _ => (None, relation.right),
                };
            if let (Some(axis), Some((target, declared))) = (axis, recovered_shapes)
                && target.get(axis) == Some(&witness)
                && declared
                    .get(axis)
                    .is_some_and(|contract| *contract != witness)
            {
                return false;
            }
            index_mentions_expression(types, relation.left, expr.id.0)
                || index_mentions_expression(types, relation.right, expr.id.0)
        })
        .collect();
    (!relations.is_empty()).then_some(relations)
}

fn return_shape_witnesses(
    types: &TypeTable,
    relations: &[crate::shape_boundary::ShapeRelation],
    expression: u32,
) -> Vec<radix_types::IndexId> {
    let mut witnesses = Vec::new();
    for relation in relations {
        let left_mentions = index_mentions_expression(types, relation.left, expression);
        let right_mentions = index_mentions_expression(types, relation.right, expression);
        let witness = match (left_mentions, right_mentions) {
            (true, false) => Some(relation.right),
            (false, true) => Some(relation.left),
            _ => None,
        };
        if let Some(witness) = witness
            && !witnesses.contains(&witness)
        {
            witnesses.push(witness);
        }
    }
    witnesses
}

fn index_mentions_expression(
    types: &TypeTable,
    index: radix_types::IndexId,
    expression: u32,
) -> bool {
    match types.get_index(index) {
        radix_types::IndexExpr::Runtime(
            radix_types::RuntimeExtentId::ScalarExpression { expression: source }
            | radix_types::RuntimeExtentId::ExpressionAxis {
                expression: source, ..
            }
            | radix_types::RuntimeExtentId::ExpressionFieldAxis {
                expression: source, ..
            },
        ) => *source == expression,
        radix_types::IndexExpr::Affine { base, .. } => {
            index_mentions_expression(types, *base, expression)
        }
        radix_types::IndexExpr::Add { lhs, rhs }
        | radix_types::IndexExpr::Subtract { lhs, rhs } => {
            index_mentions_expression(types, *lhs, expression)
                || index_mentions_expression(types, *rhs, expression)
        }
        radix_types::IndexExpr::Divide { numerator, .. } => {
            index_mentions_expression(types, *numerator, expression)
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn write_function_return_shape_guards(
    codegen: &RustCodegen<'_>,
    function: DefId,
    params: &[HirParam],
    expr: &HirExpression,
    temp: &str,
    relations: &[crate::shape_boundary::ShapeRelation],
    witness_snapshots: &[(radix_types::IndexId, String, Option<String>)],
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
) -> Result<(), CodegenError> {
    let scope = crate::shape_boundary::ShapeValueScope::FunctionReturn {
        function,
        params,
        result: temp,
        expression: expr.id.0,
        witness_snapshots,
    };
    for relation in relations {
        let matches =
            crate::shape_boundary::relation_matches_expression(codegen, types, *relation, scope)?;
        crate::expr::write_tensor_shape_boundary_failure_if(
            codegen,
            types,
            writer,
            &format!("!({matches})"),
            policy,
        )?;
        writer.newline();
    }
    Ok(())
}

fn return_optional_value_type(codegen: &RustCodegen<'_>, types: &TypeTable) -> Option<TypeId> {
    let return_ty = codegen.current_return_ty()?;
    if !type_id_is_option(return_ty, types) {
        return None;
    }
    Some(option_inner_or_self(return_ty, types))
}

fn return_value_requires_optional_unwrap(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
) -> bool {
    let Some(return_ty) = codegen.current_return_ty() else {
        return false;
    };
    if type_id_is_option(return_ty, types) {
        return false;
    }
    expr.ty.is_some_and(|ty| type_id_is_option(ty, types))
        || expr_emits_optional_intrinsic(codegen, expr, types)
}

fn expr_emits_optional_intrinsic(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
) -> bool {
    let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind else {
        return false;
    };
    let Some(receiver_type_id) = receiver.ty else {
        return false;
    };
    let method_name = codegen.resolve_symbol(*method);
    let never_empty = crate::expr::ranged_never_empty(receiver_type_id, types);
    crate::intrinsics::lookup_method_for_type_id(receiver_type_id, types, method_name, args.len())
        .is_some_and(|entry| {
            !(never_empty && entry.reads_list_end())
                && matches!(
                    entry.return_kind,
                    IntrinsicReturnKind::OptionInner | IntrinsicReturnKind::OptionValue
                )
        })
}

fn return_value_requires_option_unwrap(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
) -> bool {
    // Sponte params keep a non-option declared type; the Option-storage flag
    // alone is the existing return unwrap. ER-6 extends the same seam to
    // `T ∪ nihil` / `Option<T>` bindings whose use-site HIR type is the
    // narrowed `T` after a positive `is_some()` guard (`return Ok(found)`
    // must become `Ok(found.clone().unwrap())`).
    match &expr.kind {
        HirExpressionKind::Path(def_id) if codegen.binding_stores_option(*def_id) => true,
        _ => expr_requires_narrowed_option_unwrap(codegen, types, expr),
    }
}

fn return_value_requires_borrowed_clone(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
) -> bool {
    let HirExpressionKind::Path(def_id) = expr.kind else {
        return false;
    };
    if codegen.self_alias_matches(def_id)
        && matches!(
            codegen.current_self_receiver(),
            crate::module::SelfReceiverForm::Shared | crate::module::SelfReceiverForm::Mutable
        )
    {
        if codegen.current_self_return_borrowed() {
            return false;
        }
        let Some(ret_ty) = codegen.current_return_ty().or(expr.ty) else {
            return false;
        };
        let (_, payload) = types.peel_access_marker(ret_ty);
        return !matches!(
            types.get(payload),
            Type::Ref(..) | Type::Option(_) | Type::Primitive(Primitive::Void)
        ) && !type_is_trivially_copy(payload, types);
    }
    let borrowed_local_alias = codegen.local_alias_bind_source(def_id).is_some()
        && !codegen.binding_type(def_id).is_some_and(|ty| {
            let (marker, _) = types.peel_access_marker(ty);
            marker != Some(radix_types::AccessMarker::Mut)
                && local_alias_uses_owned_handle(types, ty)
        });
    if (!codegen.binding_is_borrowed_param(def_id) && !borrowed_local_alias)
        || codegen.binding_stores_option(def_id)
    {
        return false;
    }
    if borrowed_local_alias
        && codegen.current_return_ty().is_some_and(|ret_ty| {
            let (_, payload) = types.peel_access_marker(ret_ty);
            matches!(types.get(payload), Type::Ref(..))
        })
    {
        return false;
    }
    let Some(type_id) = codegen.binding_type(def_id).or(expr.ty) else {
        return false;
    };
    !type_is_trivially_copy(type_id, types)
}

pub(super) fn type_is_trivially_copy(type_id: TypeId, types: &TypeTable) -> bool {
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

fn return_value_requires_numeric_widening(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    return_ty: TypeId,
    types: &TypeTable,
) -> bool {
    let Some(source_ty) = source_expr_ty(codegen, expr) else {
        return false;
    };
    !types.equals(source_ty, return_ty)
        && types.is_assignable(source_ty, return_ty)
        && is_numeric_rust_carrier(source_ty, types)
        && is_numeric_rust_carrier(return_ty, types)
        && type_to_rust(codegen, source_ty, types) != type_to_rust(codegen, return_ty, types)
}

fn source_expr_ty(codegen: &RustCodegen<'_>, expr: &HirExpression) -> Option<TypeId> {
    if let HirExpressionKind::Path(def_id) = &expr.kind {
        return codegen
            .binding_type(*def_id)
            .or_else(|| codegen.binding_type_by_generated_name(*def_id))
            .or(expr.ty);
    }
    // decimal-widths D5: a call flow node is retyped to the destination width
    // by the semantic layer; recover the callee's declared return type so bare
    // widening still resolves at the return seam.
    if let HirExpressionKind::Call(callee, _, _, _) = &expr.kind
        && let HirExpressionKind::Path(def_id) = &callee.kind
        && let Some(ret_ty) = codegen.function_return_ty(*def_id)
    {
        return Some(ret_ty);
    }
    expr.ty
}

fn is_numeric_rust_carrier(ty: TypeId, types: &TypeTable) -> bool {
    matches!(
        type_from_id(ty, types),
        Type::Primitive(
            Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float,
        ) | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
    )
}

/// Whether a local initializer appends `.clone()` at its store: a decided
/// clone plan is authoritative, otherwise copy-view payloads and owned place
/// values clone. `declared_ty` is the binding's own annotation, absent on an
/// untyped local.
/// The duplicate spelling for a binding initializer. A declared `copy` of a
/// tensor must own new storage: `Tensor::clone` shares the Arc (need e9cd196a).
fn expr_returns_ref(codegen: &RustCodegen<'_>, expr: &HirExpression, types: &TypeTable) -> bool {
    if expr.ty.is_some_and(|ty| {
        matches!(
            types.get(ty),
            Type::Ref(radix_types::SemanticMutability::Immutable, _)
        )
    }) {
        return true;
    }
    if let HirExpressionKind::Call(callee, _, _, _) = &expr.kind {
        if let Some(callee_ty) = callee.ty
            && let Type::Func(sig) = types.get(callee_ty)
        {
            return matches!(
                types.get(sig.ret),
                Type::Ref(radix_types::SemanticMutability::Immutable, _)
            );
        }
        if let HirExpressionKind::Path(def_id) = callee.kind {
            return codegen.hir().items.iter().any(|item| {
                item.def_id == def_id
                    && matches!(
                        &item.kind,
                        radix_hir::HirItemKind::Function(func)
                            if func.ret_ty.is_some_and(|ret| matches!(
                                types.get(ret),
                                Type::Ref(radix_types::SemanticMutability::Immutable, _)
                            ))
                    )
            });
        }
    }
    false
}

fn local_init_clone_suffix(
    codegen: &RustCodegen<'_>,
    init: &HirExpression,
    declared_ty: Option<TypeId>,
    types: &TypeTable,
) -> &'static str {
    if let Some(ty) = declared_ty
        && types.is_copy_view(ty)
    {
        let mut ty = types.peel_access_marker(ty).1;
        loop {
            match type_from_id(ty, types) {
                Type::Alias(_, inner) => ty = inner,
                Type::Tensor(_, _) => return ".deep_copy()",
                _ => break,
            }
        }
    }
    crate::expr::owned_clone_suffix(codegen, init, types)
}

fn local_init_clones_value(
    codegen: &RustCodegen<'_>,
    local: &HirLocal,
    init: &HirExpression,
    declared_ty: Option<TypeId>,
    types: &TypeTable,
) -> Result<bool, CodegenError> {
    if let Some(planned) = crate::expr::planned_clone_at(codegen, init.id)? {
        return Ok(planned);
    }
    // An `own` acquisition of a bounded buffer moves its source place: the
    // borrow pass proves the source dead after the bind, so the
    // clone-at-init posture for place paths (U11) must not duplicate it.
    // Unbounded containers are outside the explicit-value ruling and keep
    // cloning on an own bind.
    if declared_ty.is_some_and(|ty| {
        types.is_own_view(ty) && types.is_explicit_value(types.peel_access_marker(ty).1)
    }) {
        return Ok(false);
    }
    Ok(declared_ty.is_some_and(|ty| types.is_copy_view(ty))
        || local_init_clones_indexed_owned_value(local, init, types)
        || local_init_consumes_owned_place(codegen, init, types))
}

fn local_init_clones_indexed_owned_value(
    local: &HirLocal,
    init: &HirExpression,
    types: &TypeTable,
) -> bool {
    let HirExpressionKind::Index(object, index) = &init.kind else {
        return false;
    };
    if !local.ty.is_some_and(|ty| {
        matches!(
            type_from_id(ty, types),
            Type::Array(_) | Type::Primitive(Primitive::String)
        )
    }) {
        return false;
    }

    // List and map reads use checked `get(..).cloned()` and text range reads
    // construct a fresh string. Those are already owned; tuple/native index
    // projections remain places and still need a clone when stored.
    let Some(object_ty) = object.ty else {
        return true;
    };
    let mut object_ty = types.peel_access_marker(object_ty).1;
    loop {
        match type_from_id(object_ty, types) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => object_ty = inner,
            Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Map(_, _) => return false,
            Type::Primitive(Primitive::String) | Type::BoundedString { .. }
                if matches!(index.kind, HirExpressionKind::Range { .. })
                    || matches!(
                        index.ty.map(|ty| type_from_id(ty, types)),
                        Some(Type::Range(..))
                    ) =>
            {
                return false;
            }
            _ => return true,
        }
    }
}

fn write_target_typed_value_with_clone(
    codegen: &RustCodegen<'_>,
    value: &HirExpression,
    target_ty: Option<TypeId>,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
    clones: bool,
) -> Result<(), CodegenError> {
    if let Some(target_ty) = target_ty {
        if clones {
            let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
            if crate::expr::try_write_nominal_union_value_clone(&mut emitter, value, target_ty)? {
                return Ok(());
            }
        }
        generate_target_typed_expr(codegen, value, target_ty, types, writer, policy)?;
    } else {
        crate::expr::generate_expr_with_policy(codegen, value, types, writer, policy)?;
    }
    if clones {
        writer.write(".clone()");
    }
    Ok(())
}

/// Same owned-place clone-at-store posture as the ordinary assign path
/// (`expr::ops::write_assignment_value`), mirrored for the U11
/// through-carrier rebind store which bypasses that emitter.
fn assign_value_clones_owned_list(
    codegen: &RustCodegen<'_>,
    value: &HirExpression,
    types: &TypeTable,
) -> bool {
    crate::expr::path_value_clones_on_transfer(codegen, value, types)
}

/// U11 (cause K): a binding initializer that consumes a place path moves the
/// source in Rust, killing any later read of it (E0382). Faber value
/// semantics copies on bind, so owned text/bytes, container, and nominal
/// sources clone at the init — the binding-init twin of ER-19's clone-at-store
/// for assignments. Place-initialized containers whose source is read again
/// take the MU-1 alias-bind path instead and never reach this decision.
fn local_init_consumes_owned_place(
    codegen: &RustCodegen<'_>,
    init: &HirExpression,
    types: &TypeTable,
) -> bool {
    crate::expr::path_value_clones_on_transfer(codegen, init, types)
}

fn local_optional_value_type(
    codegen: &RustCodegen<'_>,
    local: &HirLocal,
    types: &TypeTable,
) -> Option<TypeId> {
    let local_ty = local.ty?;

    if !type_to_rust(codegen, local_ty, types).starts_with("Option<") {
        return None;
    }

    Some(option_inner_or_self(local_ty, types))
}

fn local_dynamic_value_type(local: &HirLocal, types: &TypeTable) -> Option<TypeId> {
    let local_ty = local.ty?;
    (type_id_is_dynamic_value(local_ty, types) || type_id_is_value(local_ty, types))
        .then_some(local_ty)
}

/// A local whose declared type is a nominal (sealed-wrapper) union (U2).
fn local_nominal_union_type(local: &HirLocal, types: &TypeTable) -> Option<TypeId> {
    let local_ty = local.ty?;
    match type_from_id(local_ty, types) {
        Type::Union(members)
            if !members.is_empty() && crate::heritage::union_is_nominal(&members, types) =>
        {
            Some(local_ty)
        }
        _ => None,
    }
}
