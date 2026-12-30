//! Function, method, and intrinsic-call lowering for Rust expressions.
//!
//! This module owns the backend's call-shape decisions. Ordinary calls and
//! methods preserve their HIR names, compiler-owned receiver intrinsics are
//! translated to native Rust collection APIs, and a small built-in `norma`
//! module bridge rewrites module-like Faber receivers to runtime crate paths.
//!
//! PROPAGATION POLICY
//! ==================
//! A call receives `?` only when all of these are true:
//! - the Rust backend failable prepass marked the callee or method name as
//!   failable, or the Path callee's `Type::Func` carries `sig.err`;
//! - the current Rust function can legally use `?`;
//! - codegen is not emitting the entrypoint; and
//! - the surrounding construct has not suppressed propagation; and
//! - direct path callees share the caller's alternate-exit type (or both
//!   default to `String`), unless semantic analysis selected a declaration-
//!   owned conversion row for the propagation edge.
//!
//! The intrinsic translation boundary is intentionally narrow. If a method is not
//! one of the collection/runtime forms recognized here, this module falls back
//! to direct Rust-style method emission instead of inventing target behavior.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Long emitters stay single-scan by design.
#![allow(clippy::too_many_lines)]
mod args;
pub(in crate::expr) mod intrinsics;
mod join_emit;
mod return_shape_arg;
mod saturating_word;
mod scalar_activation;
mod scalar_float_ops;
mod shape_receiver;
mod sort_policy;
mod sparsa;
mod tensor_policy;
mod tensor_type_directed;
mod text_find;

// WHY: tensor bracket access (DEFER-063) reuses the shared `accipe` / `ponde`
// index-list boundary helper instead of duplicating the i64 widening logic.
pub(super) use args::call_arg_clones_owned_path;
pub(super) use args::generate_call_args_with_target_types_and_modes;
pub(super) use args::generate_direct_call_args_with_optional_params;
pub(crate) use args::path_value_clones_on_transfer;
pub(in crate::expr) use intrinsics::ieee_extremum_body;
pub(super) use intrinsics::tabula_insert_clones_owned_path;
pub(super) use intrinsics::write_collection_insert_arg;
pub(crate) use intrinsics::write_list_i64_arg;
pub(crate) use intrinsics::write_shape_dimension_i64;
pub(crate) use intrinsics::write_shape_dimension_i64_with;
pub(in crate::expr) use intrinsics::write_tensor_result_outcome;
// TENSOR-GLYPHS-1B: the glyph binop arms in `expr::ops` dispatch to the shared
// vector/matrix/tensor emitters so the typecheck contract and host codegen
// share one `HirBinOp` surface.
pub(crate) use intrinsics::generate_binop_outer_product;
pub(crate) use intrinsics::generate_matrix_applica;
pub(crate) use intrinsics::generate_matrix_elementwise;
pub(crate) use intrinsics::generate_matrix_matmul;
pub(crate) use intrinsics::generate_vector_elementwise;
pub(crate) use intrinsics::generate_vector_productum;
pub(crate) use intrinsics::generate_vector_transversum;
pub(crate) use tensor_policy::{word_policy_param_ident, word_policy_rust_type};

use super::super::types::{
    ensure_matching_failable_error_types, type_arg_to_rust, type_is_function_value, type_to_rust,
};
// WHY: this import block is load-bearing beyond this file — the sibling
// submodules (`args`, `intrinsics`) fetch names like `HirArrayElement` and
// `type_id_is_dynamic_valor` through `super::`, so removal breaks them.
use super::control::generate_loop_body_after_scope_lets;
use super::instant_precision::runtime_instant_precision;
use super::trap_form::{self, TrapKind};
use super::trap_wrap::{ReceiverMark, wrap_fail_result, wrap_ok, wrap_some};
use super::{
    CodegenError, DefId, ExprEmitter, HirArrayElement, HirBlock, HirCallArg, HirExpression,
    HirExpressionKind, HirForMode, HirLiteral, HirOptionalChainKind, Primitive, RustCodegen,
    Symbol, Type, TypeId, TypeTable, expr_may_already_produce_option,
    generate_value_extract_option_from_binding, type_from_id, type_id_is_dynamic_value,
};
use crate::GpuBuiltin;
use crate::scratch::Scratch;
use crate::shape_boundary::{
    ShapeRelationBoundary, ShapeValueScope, index_is_valid_expression, relation_matches_expression,
};
use args::{
    call_arg_param_modes, call_arg_target_types, direct_spread_call_arity, generate_call_arg_expr,
    generate_spread_call_args, generate_untyped_call_args_with_inferred_borrows,
};
use intrinsics::try_generate_intrinsic_method_call;
use radix_hir::visit::HirVisitor;
use radix_intrinsics::IntrinsicId;
use tensor_type_directed::try_generate_tensor_type_directed_method_call;

pub(in crate::expr) fn write_explicit_type_args(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    type_args: &[TypeId],
    callee: Option<DefId>,
) {
    write_explicit_type_args_with_layout(emitter, call_id, type_args, callee, None);
}

fn write_explicit_type_args_with_layout(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    type_args: &[TypeId],
    callee: Option<DefId>,
    layout: Option<(usize, usize)>,
) {
    let (codegen, types) = (emitter.codegen, emitter.types);
    let (resolved, inferred_type_count, explicit) = if let Some((args, type_count)) =
        callee.and_then(|def| codegen.rust_fixed_list_view_call_type_args(def, call_id, types))
    {
        (args, Some(type_count), Vec::new())
    } else {
        (
            Vec::new(),
            None,
            codegen.rust_call_type_args(callee, type_args, types),
        )
    };
    if resolved.is_empty() && explicit.is_empty() {
        return;
    }
    let (typus_count, hasher_count) =
        layout.unwrap_or_else(|| codegen.rust_call_generic_map_layout(callee, types));
    // Imported signatures also contain policy parameters, which specialize
    // the function name and do not occupy Rust type-argument slots.
    let typus_count = inferred_type_count.unwrap_or_else(|| {
        if layout.is_some() {
            explicit
                .iter()
                .take_while(|ty| {
                    !matches!(types.get(**ty), Type::Param(name)
                        if radix_types::parse_explicit_size(codegen.resolve_symbol(*name)).is_some())
                })
                .count()
        } else {
            typus_count
        }
    });
    let args = resolved.into_iter().chain(
        explicit
            .into_iter()
            .map(|ty| call_type_arg_to_rust(codegen, ty, types)),
    );
    emitter.writer.write("::<");
    for (idx, arg) in args.enumerate() {
        if idx > 0 {
            emitter.writer.write(", ");
        }
        emitter.writer.write(&arg);
        if idx + 1 == typus_count && hasher_count > 0 {
            emitter.writer.write(", ");
            for hidden_idx in 0..hasher_count {
                if hidden_idx > 0 {
                    emitter.writer.write(", ");
                }
                emitter.writer.write("_");
            }
        }
    }
    if typus_count == 0 && hasher_count > 0 {
        for hidden_idx in 0..hasher_count {
            if hidden_idx > 0 {
                emitter.writer.write(", ");
            }
            emitter.writer.write("_");
        }
    }
    emitter.writer.write(">");
}

fn call_type_arg_to_rust(codegen: &RustCodegen<'_>, type_id: TypeId, types: &TypeTable) -> String {
    if let Type::Param(name) = types.get(type_id)
        && let Some(size) = radix_types::parse_explicit_size(codegen.resolve_symbol(*name))
    {
        return match size {
            radix_types::ExplicitSize::Natural(value) => value.to_string(),
            radix_types::ExplicitSize::Name(name) => name.to_owned(),
            radix_types::ExplicitSize::Shape(shape) => {
                format!(
                    "[{}]",
                    shape
                        .iter()
                        .map(u64::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }
        };
    }
    type_arg_to_rust(codegen, type_id, types)
}

fn refuse_mut_window_args(
    emitter: &ExprEmitter<'_, '_>,
    args: &[HirCallArg],
) -> Result<(), CodegenError> {
    for arg in args {
        if arg.marker == Some(radix_hir::HirArgMarker::Mut) {
            super::access::refuse_tensor_window_destination(emitter, &arg.expr)?;
        }
    }
    Ok(())
}

pub(super) fn generate_call_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    callee: &HirExpression,
    type_args: &[TypeId],
    args: &[HirCallArg],
    conversion: Option<DefId>,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    refuse_mut_window_args(emitter, args)?;
    if let Some(rewritten) = super::read_region_access::rewrite_call(emitter, callee, args)? {
        return Ok(rewritten);
    }
    let shape_obligated = !emitter.codegen.shape_call_relations(call_id).is_empty()
        || !emitter.codegen.shape_call_size_bindings(call_id).is_empty()
        || call_has_witness_argument_store(emitter, callee, args);

    // `a?.method(args)` parses as a `Call` whose callee is the optional-chain
    // member `method`. When the member resolves to a genus method on the
    // option's payload, the call is guarded by the receiver's presence and
    // emits as an option combinator over the method call; the generic callee
    // path below would read the member as a field, which cannot name a
    // method (E0615).
    if !shape_obligated
        && let HirExpressionKind::OptionalChain(object, HirOptionalChainKind::Member(method)) =
            &callee.kind
        && let Some(target) = super::option::optional_method_call_target(emitter, object, *method)
    {
        return super::option::generate_optional_method_call_expr(
            emitter, call_id, object, *method, &target, type_args, args,
        );
    }

    if shape_obligated {
        if let HirExpressionKind::Path(def_id) = callee.kind
            && (emitter.codegen.gpu_builtin(def_id).is_some()
                || !emitter.codegen.can_resolve_def(def_id)
                || emitter.codegen.variant_info(def_id).is_some())
        {
            return Err(not_yet(
                "runtime shape obligations on a builtin or variant-constructor call",
            ));
        }
        let (is_failable_call, callee_err) = failable_path_call(emitter, callee);
        let outcome = begin_failable_call(emitter, is_failable_call, callee_err, result_ty);
        write_shape_checked_call(emitter, call_id, callee, type_args, args, result_ty)?;
        if is_failable_call {
            finish_failable_call(emitter, outcome, callee_err, conversion)?;
        }
        return Ok(());
    }

    if let HirExpressionKind::Path(def_id) = callee.kind {
        if let Some(builtin) = emitter.codegen.gpu_builtin(def_id) {
            return generate_gpu_builtin_placeholder_call(emitter, builtin, type_args, args);
        }
        if !emitter.codegen.can_resolve_def(def_id) {
            return Err(CodegenError::not_yet(
                "Rust target does not support unresolved compiler builtin calls".to_owned(),
                Vec::new(),
            ));
        }
        if let Some(variant) = emitter.codegen.variant_info(def_id) {
            return generate_variant_constructor_expr(emitter, def_id, variant, args);
        }
    }

    let (is_failable_call, callee_err) = failable_path_call(emitter, callee);
    let outcome = begin_failable_call(emitter, is_failable_call, callee_err, result_ty);
    write_call_without_outcome(emitter, call_id, callee, type_args, args, result_ty)?;
    if is_failable_call {
        finish_failable_call(emitter, outcome, callee_err, conversion)?;
    }
    Ok(())
}

/// Emit `callee(args)` (plus `.await` for async defs) with no failable
/// outcome suffix: a failable callee yields its raw `Result`. Shared by the
/// ordinary call path and callers that apply their own outcome (the D9.3
/// `↦` through a failable `@ conversio` function with a `⊥` default).
pub(in crate::expr) fn write_call_without_outcome(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    callee: &HirExpression,
    type_args: &[TypeId],
    args: &[HirCallArg],
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    refuse_mut_window_args(emitter, args)?;
    if let Some(index) = hoisted_mut_borrow_arg(emitter, callee, args) {
        // E0502: a later argument mutably borrows a place an earlier argument
        // already lent to this call (`view(x, bump(mut x))`). Rust cannot hold
        // both borrows across one call, so the conflicting argument is
        // evaluated into a block-local first — the mutation still precedes the
        // callee body, which is what the shared borrow observes — and the call
        // reads the staged value.
        let temp = format!(
            "{}_hoisted_mut",
            radix_codegen_shared::hygiene::temp(call_id.0)
        );
        emitter.writer.write("{ let ");
        emitter.writer.write(&temp);
        emitter.writer.write(" = ");
        emitter.expr(&args[index].expr)?;
        emitter.writer.write("; ");
        let previous_overrides = emitter.expr_overrides.len();
        emitter.expr_overrides.push((args[index].expr.id, temp));
        let emitted = write_call_operands(emitter, call_id, callee, type_args, args, result_ty);
        emitter.expr_overrides.truncate(previous_overrides);
        emitted?;
        emitter.writer.write(" }");
        return Ok(());
    }
    write_call_operands(emitter, call_id, callee, type_args, args, result_ty)
}

/// One argument whose mutable borrow of a place conflicts with a shared
/// borrow of the same place taken by an earlier argument of the same call.
/// Only a by-value slot is hoistable: a borrowed slot would re-prefix the
/// staged value. Every argument the hoist jumps over must be a shared place
/// borrow, not a by-value snapshot that the mutation could change.
fn hoisted_mut_borrow_arg(
    emitter: &ExprEmitter<'_, '_>,
    callee: &HirExpression,
    args: &[HirCallArg],
) -> Option<usize> {
    let HirExpressionKind::Path(def_id) = callee.kind else {
        return None;
    };
    if path_callee_is_function_typed_parameter(emitter, def_id, callee) {
        return None;
    }
    if failable_path_call(emitter, callee).0 {
        return None;
    }
    let params = emitter.codegen.function_params(def_id)?;
    // Shared-borrow place arguments in order, with their positions: only a
    // mutable borrow of a place lent EARLIER in the same argument list
    // conflicts (the reverse order ends the mutable borrow first).
    let mut shared_defs: Vec<(usize, DefId)> = Vec::new();
    for (index, arg) in args.iter().enumerate() {
        let Some(param) = params.get(index) else {
            break;
        };
        if let HirExpressionKind::Path(place) = arg.expr.kind {
            let declared_marker = emitter.types.peel_access_marker(param.ty).0;
            let inferred_borrow = declared_marker.is_none()
                && param.inferred_borrow.unwrap_or_else(|| {
                    emitter
                        .codegen
                        .param_is_inferred_borrow(param.def_id, param.ty)
                });
            if declared_marker == Some(radix_types::AccessMarker::Ref) || inferred_borrow {
                shared_defs.push((index, place));
            }
        }
    }
    if shared_defs.is_empty() {
        return None;
    }
    // Only jump over shared place borrows. An effect-free by-value read may
    // still be a snapshot of a place mutated by the staged argument.
    args.iter().enumerate().find_map(|(index, arg)| {
        // A borrowed slot would re-prefix the staged value, so only a plain
        // by-value argument is hoistable.
        let hoistable_slot = params.get(index).is_some_and(|param| {
            let declared_marker = emitter.types.peel_access_marker(param.ty).0;
            declared_marker.is_none()
                && !param.inferred_borrow.unwrap_or_else(|| {
                    emitter
                        .codegen
                        .param_is_inferred_borrow(param.def_id, param.ty)
                })
        });
        let jumps_only_place_reads =
            (0..index).all(|earlier| shared_defs.iter().any(|(at, _)| *at == earlier));
        let mut walker = MutablePlaceUses { places: Vec::new() };
        walker.visit_expr(&arg.expr);
        let conflicts = walker.places.iter().any(|place| {
            shared_defs
                .iter()
                .any(|(shared_at, def)| *shared_at < index && def == place)
        });
        (hoistable_slot && jumps_only_place_reads && conflicts && index > 0).then_some(index)
    })
}

/// Path uses inside one argument that a nested call will mutably borrow: a
/// direct-call argument whose `HirCallArg` carries the source `mut` marker
/// (the `mut original` of `bump(mut original)`).
struct MutablePlaceUses {
    places: Vec<DefId>,
}

fn receiver_place_root(codegen: &RustCodegen<'_>, expr: &HirExpression) -> Option<DefId> {
    let mut current = expr;
    loop {
        match &current.kind {
            HirExpressionKind::Path(def_id) => return Some(codegen.alias_bind_root(*def_id)),
            HirExpressionKind::Field(base, _) | HirExpressionKind::Index(base, _) => {
                current = base;
            }
            _ => return None,
        }
    }
}

fn method_call_may_mutate_root(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    receiver: &HirExpression,
    method: Symbol,
) -> bool {
    if crate::decl::param_call_verb_mutates(codegen.resolve_symbol(method)) {
        return true;
    }
    if codegen.imported_method_takes_mut_self(receiver, method) {
        return true;
    }
    crate::decl::genus_method_takes_mut_self(codegen, types, receiver, method)
        || crate::decl::contract_call_takes_mut_self(codegen, types, receiver, method)
}

struct RootMutBorrowFinder<'a, 'b> {
    codegen: &'a RustCodegen<'b>,
    types: &'a TypeTable,
    root: DefId,
    found: bool,
}

impl radix_hir::visit::HirVisitor for RootMutBorrowFinder<'_, '_> {
    fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
        if self.found {
            return;
        }
        match &expr.kind {
            radix_hir::HirExpressionKind::MethodCall(sub_recv, sub_method, _, sub_args, _) => {
                if receiver_place_root(self.codegen, sub_recv) == Some(self.root)
                    && method_call_may_mutate_root(self.codegen, self.types, sub_recv, *sub_method)
                {
                    self.found = true;
                    return;
                }
                if sub_args.iter().any(|nested| {
                    matches!(nested.marker, Some(radix_hir::HirArgMarker::Mut))
                        && receiver_place_root(self.codegen, &nested.expr) == Some(self.root)
                }) {
                    self.found = true;
                    return;
                }
            }
            radix_hir::HirExpressionKind::Call(_, _, sub_args, _) => {
                if sub_args.iter().any(|nested| {
                    matches!(nested.marker, Some(radix_hir::HirArgMarker::Mut))
                        && receiver_place_root(self.codegen, &nested.expr) == Some(self.root)
                }) {
                    self.found = true;
                    return;
                }
            }
            radix_hir::HirExpressionKind::Assign(target, _) => {
                if receiver_place_root(self.codegen, target) == Some(self.root) {
                    self.found = true;
                    return;
                }
            }
            _ => {}
        }
        radix_hir::visit::walk_expr(self, expr);
    }
}

/// Whether indexing `object` by `index` mutably borrows the same root place
/// inside `index` (e.g. `self.r#mod.structs[self.mut_idx()]`), causing E0502.
pub(crate) fn index_conflicts_with_receiver_root(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    object: &HirExpression,
    index: &HirExpression,
) -> bool {
    let Some(root) = receiver_place_root(codegen, object) else {
        return false;
    };
    if codegen.imported_namespace_module(root).is_some() {
        return false;
    }
    let mut finder = RootMutBorrowFinder {
        codegen,
        types,
        root,
        found: false,
    };
    radix_hir::visit::HirVisitor::visit_expr(&mut finder, index);
    finder.found
}

/// Indices of by-value method-call arguments that mutably borrow the same
/// root place as the receiver (e.g. `self.foo(self.mut_bar())` or
/// `self.r#mod.structs.get(self.mut_idx())`), causing Rust E0499/E0502.
fn hoisted_method_receiver_conflict_args(
    emitter: &ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    _method: Symbol,
    args: &[HirCallArg],
) -> Option<Vec<usize>> {
    if args.is_empty() {
        return None;
    }
    let root = receiver_place_root(emitter.codegen, receiver)?;
    if emitter.codegen.imported_namespace_module(root).is_some() {
        return None;
    }
    let mut indices = Vec::new();
    for (index, arg) in args.iter().enumerate() {
        if matches!(
            arg.marker,
            Some(radix_hir::HirArgMarker::Mut | radix_hir::HirArgMarker::Ref)
        ) {
            continue;
        }
        if matches!(arg.expr.kind, HirExpressionKind::Path(_)) {
            continue;
        }
        if emitter
            .expr_overrides
            .iter()
            .any(|(id, _)| *id == arg.expr.id)
        {
            continue;
        }
        let mut finder = RootMutBorrowFinder {
            codegen: emitter.codegen,
            types: emitter.types,
            root,
            found: false,
        };
        radix_hir::visit::HirVisitor::visit_expr(&mut finder, &arg.expr);
        if finder.found {
            indices.push(index);
        }
    }
    (!indices.is_empty()).then_some(indices)
}

impl radix_hir::visit::HirVisitor for MutablePlaceUses {
    fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
        if let radix_hir::HirExpressionKind::Call(_, _, call_args, _) = &expr.kind {
            for nested in call_args {
                if matches!(nested.marker, Some(radix_hir::HirArgMarker::Mut))
                    && let radix_hir::HirExpressionKind::Path(place) = nested.expr.kind
                {
                    self.places.push(place);
                }
            }
        }
        radix_hir::visit::walk_expr(self, expr);
    }
}

fn write_call_operands(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    callee: &HirExpression,
    type_args: &[TypeId],
    args: &[HirCallArg],
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Closure(params, _, err_ty, body) = &callee.kind
        && let Some((type_id, sig)) = bounded_ref_callable(callee, emitter.types)
        && emitter.types.is_ref_view(sig.ret)
        && emitter.types.is_bounded_buffer(sig.ret)
        && !sig.is_async
    {
        // Rust needs an expected higher-ranked type at closure construction
        // to tie its result to its inputs. A typed local borrow supplies it
        // without allocating the closure or copying the underlying buffer.
        let ty = crate::types::borrowed_callable_type_to_rust(
            emitter.codegen,
            type_id,
            sig,
            emitter.types,
        )?;
        let local = radix_codegen_shared::hygiene::temp(call_id.0);
        emitter.writer.write(&format!("{{ let {local}: {ty} = &"));
        crate::expr::generate_raw_closure_expr(emitter, params, Some(sig.ret), *err_ty, body)?;
        emitter.writer.write(&format!("; {local}("));
        write_call_arg_values(emitter, callee, type_args, args, result_ty)?;
        emitter.writer.write(") }");
        return Ok(());
    }
    write_call_target(emitter, call_id, callee, type_args)?;
    let wrote_policy = if let HirExpressionKind::Path(def_id) = callee.kind
        && !path_callee_is_function_typed_parameter(emitter, def_id, callee)
    {
        let params = emitter.codegen.word_policy_params(def_id).to_vec();
        tensor_policy::write_word_policy_call_args(
            emitter,
            call_id,
            Some(def_id),
            type_args,
            &params,
        )?
    } else {
        false
    };
    if wrote_policy && call_writes_value_args(emitter, callee, args) {
        emitter.writer.write(", ");
    }
    write_call_arg_values(emitter, callee, type_args, args, result_ty)?;
    emitter.writer.write(")");
    if let HirExpressionKind::Path(def_id) = callee.kind
        && emitter.codegen.is_async_def(def_id)
    {
        emitter.write_async_await();
    }
    Ok(())
}

fn call_writes_value_args(
    emitter: &ExprEmitter<'_, '_>,
    callee: &HirExpression,
    args: &[HirCallArg],
) -> bool {
    if let Some(spread) = direct_spread_call_arity(emitter.codegen, callee, args) {
        return spread > 0;
    }
    if let HirExpressionKind::Path(def_id) = callee.kind
        && !path_callee_is_function_typed_parameter(emitter, def_id, callee)
        && let Some(params) = emitter.codegen.function_params(def_id)
    {
        return !params.is_empty()
            || crate::return_shape::callee_takes_return_shape(params, emitter.types);
    }
    !args.is_empty()
}

/// Whether a call through an imported namespace awaits its callee. The
/// provider's row is the imported-member truth; `item_def` is a provider-unit
/// def id, and consulting the caller's async set with it aliases a same-numbered
/// module-local `@ future` wrapper (the facade `get` over the sync client
/// `get`), so it only decides when no row exists.
fn imported_call_is_async(
    emitter: &ExprEmitter<'_, '_>,
    imported_effects: Option<crate::ImportedNamespaceFunctionEffects>,
    item_def: Option<DefId>,
) -> bool {
    match imported_effects {
        Some(effects) => effects.is_async,
        None => item_def.is_some_and(|def_id| emitter.codegen.is_async_def(def_id)),
    }
}

fn write_call_target(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    callee: &HirExpression,
    type_args: &[TypeId],
) -> Result<(), CodegenError> {
    let callee_def = match callee.kind {
        HirExpressionKind::Path(def_id) => Some(def_id),
        _ => None,
    };
    // An imported-namespace function callee is invoked in place too; its field
    // emit otherwise wraps a value use in `Rc::new`.
    let namespace_function_callee = match &callee.kind {
        HirExpressionKind::Field(object, field) => match object.kind {
            HirExpressionKind::Path(receiver_def) => {
                let member = emitter.codegen.resolve_symbol(*field);
                emitter
                    .codegen
                    .imported_namespace_identity(receiver_def, member)
                    .is_some_and(|ns_def| {
                        emitter
                            .codegen
                            .imported_namespace_member_is_function(ns_def, member)
                    })
            }
            _ => false,
        },
        _ => false,
    };
    // A path callee is invoked in place (no `Rc` clone / wrap); a closure
    // literal callee (IIFE) stays a raw Rust closure.
    if let HirExpressionKind::Closure(params, ret, err_ty, body) = &callee.kind {
        emitter.writer.write("(");
        crate::expr::generate_raw_closure_expr(emitter, params, *ret, *err_ty, body)?;
        emitter.writer.write(")");
    } else {
        emitter
            .codegen
            .set_callee_position(callee_def.is_some() || namespace_function_callee);
        let parenthesize_function_value = callee_def.is_none()
            && callee
                .ty
                .is_some_and(|ty| crate::types::type_is_function_value(ty, emitter.types));
        if parenthesize_function_value {
            emitter.writer.write("(");
        }
        let callee_emit = if super::narrowed_use_requires_option_unwrap(emitter, callee) {
            emitter.generate_narrowed_use(callee)
        } else {
            emitter.expr(callee)
        };
        emitter.codegen.set_callee_position(false);
        callee_emit?;
        let specialized = if let Some(def) = callee_def {
            emitter
                .codegen
                .hir_function(def)
                .is_some_and(crate::module::is_policy_specialized)
        } else {
            false
        };
        if specialized {
            let suffix = emitter.codegen.call_policy_suffix(
                call_id,
                emitter.types,
                callee_def.map_or("<unknown>", |def| emitter.codegen.resolve_def(def)),
            )?;
            emitter.writer.write(&suffix);
        }
        if parenthesize_function_value {
            emitter.writer.write(")");
        }
        if emitter.codegen.lazy_generator_callee() == Some(callee.id)
            || callee_def.is_some_and(|def_id| emitter.codegen.is_sync_generator_def(def_id))
        {
            emitter.writer.write("__faber_lazy");
        }
    }
    write_explicit_type_args(emitter, call_id, type_args, callee_def);
    emitter.writer.write("(");
    Ok(())
}

// An expression callee (e.g. an inline closure or callable field) is not
// untyped: its bounded ref slots still need place-borrow argument lowering.
fn bounded_ref_callable<'a>(
    callee: &HirExpression,
    types: &'a TypeTable,
) -> Option<(TypeId, &'a radix_types::FuncSig)> {
    let type_id = types.peel_access_marker(callee.ty?).1;
    let Type::Func(sig) = types.get(type_id) else {
        return None;
    };
    let bounded_ref = |ty| types.is_ref_view(ty) && types.is_bounded_buffer(ty);
    (bounded_ref(sig.ret) || sig.params.iter().any(|p| bounded_ref(p.ty))).then_some((type_id, sig))
}

fn write_call_arg_values(
    emitter: &mut ExprEmitter<'_, '_>,
    callee: &HirExpression,
    type_args: &[TypeId],
    args: &[HirCallArg],
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if let Some(spread) = direct_spread_call_arity(emitter.codegen, callee, args) {
        generate_spread_call_args(emitter, &args[0].expr, spread)?;
    } else if let HirExpressionKind::Path(def_id) = callee.kind {
        // ER-18: an impl-Fn parameter Path must walk HIR args. function_params
        // is the named-function signature and drops extra arguments (E0057).
        // ER-12 locks callee.ty == Type::Func; this fork is the other receiver.
        let named_function_params =
            if path_callee_is_function_typed_parameter(emitter, def_id, callee) {
                None
            } else {
                emitter.codegen.function_params(def_id)
            };
        if let Some(params) = named_function_params {
            generate_direct_call_args_with_optional_params(
                emitter, type_args, None, params, args, result_ty,
            )?;
        } else if let Some(target_tys) = call_arg_target_types(callee, emitter.types) {
            let modes = call_arg_param_modes(callee, emitter.types).unwrap_or_default();
            generate_call_args_with_target_types_and_modes(emitter, &target_tys, &modes, args)?;
        } else {
            generate_untyped_call_args(emitter, args)?;
        }
    } else if let Some((_, sig)) = bounded_ref_callable(callee, emitter.types) {
        let target_tys: Vec<_> = sig.params.iter().map(|p| p.ty).collect();
        let modes: Vec<_> = sig.params.iter().map(|p| p.mode).collect();
        generate_call_args_with_target_types_and_modes(emitter, &target_tys, &modes, args)?;
    } else {
        generate_untyped_call_args(emitter, args)?;
    }
    Ok(())
}

/// One witness-ended call argument whose checked store is staged after the
/// call's own size checks, because its ends may name the callee's size
/// parameters or values read from the other arguments.
struct StagedWitnessArg {
    ordinal: usize,
    expr_id: radix_hir::HirId,
    policy: radix_types::IntPolicy,
    width: radix_types::numeric_width::NumericWidth,
    lo: radix_types::IndexId,
    hi: radix_types::IndexId,
    at: String,
    call_id: radix_hir::HirId,
}

/// Whether the call's arguments include a witness-ended store the call site
/// must stage. A call with no recorded shape binding still needs the
/// shape-checked path when one of its arguments lands in a witness range.
fn call_has_witness_argument_store(
    emitter: &ExprEmitter<'_, '_>,
    callee: &HirExpression,
    args: &[HirCallArg],
) -> bool {
    let HirExpressionKind::Path(callee_def) = callee.kind else {
        return false;
    };
    emitter
        .codegen
        .function_params(callee_def)
        .is_some_and(|params| {
            args.iter().enumerate().any(|(ordinal, arg)| {
                params.get(ordinal).is_some()
                    && super::exact_int::witness_argument_store(emitter, &arg.expr).is_some()
            })
        })
}

/// The staged witness stores of one call, in argument order. `at` names the
/// callee parameter for the trap text, as a positional site is unnamed.
fn staged_witness_args(
    emitter: &ExprEmitter<'_, '_>,
    callee_def: DefId,
    args: &[HirCallArg],
    call_id: radix_hir::HirId,
) -> Vec<StagedWitnessArg> {
    let callee_params = emitter
        .codegen
        .hir_function(callee_def)
        .map(|function| function.params.as_slice());
    let mut staged = Vec::new();
    for (ordinal, arg) in args.iter().enumerate() {
        let Some(store) = super::exact_int::witness_argument_store(emitter, &arg.expr) else {
            continue;
        };
        let name = callee_params
            .and_then(|params| params.get(ordinal))
            .map(|param| emitter.codegen.resolve_symbol(param.name).to_owned());
        let at = format!(
            "{:?}",
            name.map_or_else(
                || "argument".to_owned(),
                |name| format!("argument `{name}`")
            )
        );
        staged.push(StagedWitnessArg {
            ordinal,
            expr_id: arg.expr.id,
            policy: store.policy,
            width: store.width,
            lo: store.lo,
            hi: store.hi,
            at,
            call_id,
        });
    }
    staged
}

fn write_staged_witness_argument(
    emitter: &mut ExprEmitter<'_, '_>,
    staged: &StagedWitnessArg,
    call_id: radix_hir::HirId,
    callee_def: DefId,
    args: &[HirCallArg],
    tuple: &str,
    receiver: Option<(&HirExpression, &str)>,
) -> Result<(), CodegenError> {
    let scope = ShapeValueScope::Call {
        call: call_id,
        args,
        tuple,
        callee: Some(callee_def),
        receiver,
    };
    let lo = witness_argument_end(emitter, &scope, callee_def, staged, staged.lo)?;
    let hi = witness_argument_end(emitter, &scope, callee_def, staged, staged.hi)?;
    let value = format!("{tuple}.{} as i128", staged.ordinal);
    let text = super::exact_int::witness_ranged_store_text(
        staged.policy,
        staged.width,
        &lo,
        &hi,
        &value,
        &staged.at,
        "\"\"",
    );
    emitter.writer.write(&text);
    Ok(())
}

/// One inclusive end of a staged witness store as a Rust `i128` value.
/// A callee size parameter is substituted from the call's resolved generic
/// row before its result is resolved in caller scope; otherwise it reads the
/// call's recorded shape binding.
fn witness_argument_end(
    emitter: &ExprEmitter<'_, '_>,
    scope: &ShapeValueScope<'_>,
    callee_def: DefId,
    staged: &StagedWitnessArg,
    index: radix_types::IndexId,
) -> Result<String, CodegenError> {
    witness_argument_end_scoped(emitter, scope, callee_def, staged, index, true)
}

fn witness_argument_end_scoped(
    emitter: &ExprEmitter<'_, '_>,
    scope: &ShapeValueScope<'_>,
    callee_def: DefId,
    staged: &StagedWitnessArg,
    index: radix_types::IndexId,
    substitute: bool,
) -> Result<String, CodegenError> {
    match emitter.types.get_index(index) {
        radix_types::IndexExpr::Param(name) => {
            if substitute
                && let Some(witness) = call_size_witness(emitter, callee_def, staged.call_id, *name)
            {
                return witness_argument_end_scoped(
                    emitter, scope, callee_def, staged, witness, false,
                );
            }
            // A type-generic argument can already contain a caller-owned size.
            // Only a size witness in the callee row is substituted above; a
            // same-named type parameter must not shadow that caller witness.
            if substitute
                && (emitter
                    .codegen
                    .function_has_size_parameter(callee_def, *name)
                    != Some(false)
                    || !witness_end_is_caller_resolvable(emitter, index))
            {
                return shape_scope_end(emitter, scope, index);
            }
            if let Some((function, params)) = emitter.codegen.current_shape_function()
                && let Some(parameter) = emitter
                    .codegen
                    .function_size_parameter_ordinal(function, *name)
                && emitter
                    .codegen
                    .shape_function_size_binding(function, parameter)
                    .is_some()
            {
                return shape_scope_end(
                    emitter,
                    &ShapeValueScope::Function {
                        function,
                        params: &params,
                    },
                    index,
                );
            }
            if witness_end_is_caller_resolvable(emitter, index)
                && let Some(text) = super::exact_int::witness_bound_text(emitter, index)
            {
                return Ok(text);
            }
            Err(not_yet("caller size witness has no value at this call"))
        }
        radix_types::IndexExpr::Affine { base, offset } => {
            let base =
                witness_argument_end_scoped(emitter, scope, callee_def, staged, *base, substitute)?;
            Ok(format!("(({base}) + ({offset}_i128))"))
        }
        radix_types::IndexExpr::Add { lhs, rhs } => {
            let lhs =
                witness_argument_end_scoped(emitter, scope, callee_def, staged, *lhs, substitute)?;
            let rhs =
                witness_argument_end_scoped(emitter, scope, callee_def, staged, *rhs, substitute)?;
            Ok(format!("(({lhs}) + ({rhs}))"))
        }
        radix_types::IndexExpr::Subtract { lhs, rhs } => {
            let lhs =
                witness_argument_end_scoped(emitter, scope, callee_def, staged, *lhs, substitute)?;
            let rhs =
                witness_argument_end_scoped(emitter, scope, callee_def, staged, *rhs, substitute)?;
            Ok(format!("(({lhs}) - ({rhs}))"))
        }
        radix_types::IndexExpr::Divide { numerator, divisor } if *divisor > 0 => {
            let numerator = witness_argument_end_scoped(
                emitter, scope, callee_def, staged, *numerator, substitute,
            )?;
            Ok(format!("(({numerator}) / ({divisor}_i128))"))
        }
        _ => {
            if let Some(text) = super::exact_int::witness_bound_text(emitter, index) {
                Ok(text)
            } else {
                shape_scope_end(emitter, scope, index)
            }
        }
    }
}

/// The call's own size binding for one callee parameter.
fn call_size_witness(
    emitter: &ExprEmitter<'_, '_>,
    callee_def: DefId,
    call_id: radix_hir::HirId,
    name: Symbol,
) -> Option<radix_types::IndexId> {
    let row = emitter
        .types
        .resolved_generic_calls
        .iter()
        .rev()
        .find(|row| row.call_id == Some(call_id) && row.callee == Some(callee_def))?;
    row.bindings
        .iter()
        .find(|binding| binding.name == name)
        .and_then(|binding| match binding.witness {
            radix_types::GenericWitness::Size(index) => Some(index),
            _ => None,
        })
}

fn shape_scope_end(
    emitter: &ExprEmitter<'_, '_>,
    scope: &ShapeValueScope<'_>,
    index: radix_types::IndexId,
) -> Result<String, CodegenError> {
    let (value, guard) = crate::shape_boundary::index_value_option_with_guard(
        emitter.codegen,
        emitter.types,
        index,
        scope,
        0,
    )
    .map_err(|_| not_yet("witness range end has no value at this call"))?;
    if guard.is_some() {
        return Err(not_yet(
            "witness range end needs a guarded value at this call",
        ));
    }
    Ok(format!(
        "({value}).expect(\"size witness is valid at this call\")"
    ))
}

fn witness_end_is_caller_resolvable(
    emitter: &ExprEmitter<'_, '_>,
    index: radix_types::IndexId,
) -> bool {
    match emitter.types.get_index(index) {
        radix_types::IndexExpr::Literal(_) => true,
        radix_types::IndexExpr::Param(name) => emitter
            .codegen
            .current_shape_function()
            .is_some_and(|(function, _)| {
                emitter.codegen.function_has_size_parameter(function, *name) == Some(true)
            }),
        radix_types::IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(_)) => true,
        radix_types::IndexExpr::Affine { base, .. } => {
            witness_end_is_caller_resolvable(emitter, *base)
        }
        radix_types::IndexExpr::Add { lhs, rhs }
        | radix_types::IndexExpr::Subtract { lhs, rhs } => {
            witness_end_is_caller_resolvable(emitter, *lhs)
                && witness_end_is_caller_resolvable(emitter, *rhs)
        }
        radix_types::IndexExpr::Divide { numerator, .. } => {
            witness_end_is_caller_resolvable(emitter, *numerator)
        }
        _ => false,
    }
}

fn write_shape_checked_call(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    callee: &HirExpression,
    type_args: &[TypeId],
    args: &[HirCallArg],
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Path(callee_def) = callee.kind else {
        return Err(not_yet("runtime shape obligations on an indirect call"));
    };
    if direct_spread_call_arity(emitter.codegen, callee, args).is_some() {
        return Err(not_yet("runtime shape obligations on a spread call"));
    }

    // A callee that takes a result shape gets it as one more tuple slot.
    let arg_count = emitter
        .codegen
        .function_params(callee_def)
        .map_or(args.len(), |params| {
            params.len()
                + usize::from(crate::return_shape::callee_takes_return_shape(
                    params,
                    emitter.types,
                ))
        });
    let tuple = format!(
        "{}_shape_args",
        radix_codegen_shared::hygiene::temp(call_id.0)
    );
    let staged = staged_witness_args(emitter, callee_def, args, call_id);
    let previous_peeled = emitter.peeled_witness_args.len();
    emitter
        .peeled_witness_args
        .extend(staged.iter().map(|staged| staged.expr_id));
    emitter.writer.write("{ let ");
    emitter.writer.write(&tuple);
    emitter.writer.write(" = (");
    let tuple_args = write_call_arg_values(emitter, callee, type_args, args, result_ty);
    emitter.peeled_witness_args.truncate(previous_peeled);
    tuple_args?;
    if arg_count == 1 {
        emitter.writer.write(",");
    }
    emitter.writer.write(");");

    for binding in emitter.codegen.shape_call_size_bindings(call_id) {
        let valid = index_is_valid_expression(
            emitter.codegen,
            emitter.types,
            binding.witness,
            ShapeValueScope::Call {
                call: call_id,
                args,
                tuple: &tuple,
                callee: Some(callee_def),
                receiver: None,
            },
        )?;
        write_shape_failure_if(emitter, &format!("!{valid}"))?;
    }
    for relation in emitter.codegen.shape_call_relations(call_id) {
        if relation.boundary != ShapeRelationBoundary::Call {
            return Err(shape_boundary_unsupported(
                "non-call relation appeared in the call sidecar",
            ));
        }
        let matches = relation_matches_expression(
            emitter.codegen,
            emitter.types,
            *relation,
            ShapeValueScope::Call {
                call: call_id,
                args,
                tuple: &tuple,
                callee: Some(callee_def),
                receiver: None,
            },
        )?;
        write_shape_failure_if(emitter, &format!("!({matches})"))?;
    }

    write_call_target(emitter, call_id, callee, type_args)?;
    let policy_params = emitter.codegen.word_policy_params(callee_def).to_vec();
    let wrote_policy = tensor_policy::write_word_policy_call_args(
        emitter,
        call_id,
        Some(callee_def),
        type_args,
        &policy_params,
    )?;
    if wrote_policy && arg_count > 0 {
        emitter.writer.write(", ");
    }
    for argument in 0..arg_count {
        if argument > 0 {
            emitter.writer.write(", ");
        }
        if let Some(staged) = staged.iter().find(|staged| staged.ordinal == argument) {
            write_staged_witness_argument(
                emitter, staged, call_id, callee_def, args, &tuple, None,
            )?;
        } else {
            emitter.writer.write(&format!("{tuple}.{argument}"));
        }
    }
    emitter.writer.write(")");
    if emitter.codegen.is_async_def(callee_def) {
        emitter.write_async_await();
    }
    emitter.writer.write(" }");
    Ok(())
}

fn write_shape_failure_if(
    emitter: &mut ExprEmitter<'_, '_>,
    invalid_condition: &str,
) -> Result<(), CodegenError> {
    emitter.writer.write(" if ");
    emitter.writer.write(invalid_condition);
    emitter.writer.write(" { ");
    let mark = super::conversion_outcome::begin_handled_conversion_match(emitter, None);
    emitter.writer.write(&format!(
        "Err::<(), &'static str>({:?})",
        crate::runtime_contract_tensor::ERR_TENSOR_SHAPE_BOUNDARY_MISMATCH
    ));
    write_tensor_result_outcome(
        emitter,
        mark,
        crate::runtime_contract_tensor::ERR_TENSOR_SHAPE_BOUNDARY_MISMATCH,
    )?;
    emitter.writer.write("; }");
    Ok(())
}

fn shape_boundary_unsupported(reason: &str) -> CodegenError {
    CodegenError {
        message: format!("Rust target cannot lower runtime tensor shape boundary: {reason}"),
        args: Vec::new(),
    }
}

/// A valid feature this crate has not implemented yet.
fn not_yet(reason: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("Rust target cannot lower runtime tensor shape boundary: {reason}"),
        Vec::new(),
    )
}

fn func_sig_err(ty: TypeId, types: &TypeTable) -> Option<TypeId> {
    let mut ty = types.peel_access_marker(ty).1;
    loop {
        match type_from_id(ty, types) {
            Type::Ref(_, inner) => ty = types.peel_access_marker(inner).1,
            Type::Func(sig) => return sig.err,
            _ => return None,
        }
    }
}

/// Named failable defs, callable paths, or typed expression calls.
///
/// Function-value / parameter / narrowed-`Option` callable callees are not in
/// `is_failable_def`; they take the same `write_failable_method_outcome` path
/// as a named `⇥ E` call.
pub(super) fn failable_path_call(
    emitter: &ExprEmitter<'_, '_>,
    callee: &HirExpression,
) -> (bool, Option<TypeId>) {
    let HirExpressionKind::Path(def_id) = callee.kind else {
        let err = bounded_ref_callable(callee, emitter.types)
            .and_then(|(_, sig)| sig.err)
            .or_else(|| callee.ty.and_then(|ty| func_sig_err(ty, emitter.types)));
        return (err.is_some(), err);
    };
    // A lazy sync generator's failable channel belongs to each cursor pull,
    // not to the call that constructs the cursor.
    if emitter.codegen.is_sync_generator_def(def_id) {
        return (false, None);
    }
    // Selective imports have caller-owned binding identities; their provider
    // effect row, not a provider DefId in this module's arena, owns the ABI.
    if emitter.codegen.can_resolve_def(def_id)
        && let Some(effects) = emitter
            .codegen
            .imported_namespace_function_effects(def_id, emitter.codegen.resolve_def(def_id))
    {
        return (effects.is_failable, effects.err_ty);
    }
    if emitter.codegen.is_failable_def(def_id) {
        return (true, emitter.codegen.function_err_ty(def_id));
    }
    // Prefer the use-site type: a narrowed `Option<fn>` binding carries its
    // `Option` wrapper in `binding_type` while `callee.ty` holds the callable.
    if let Some(err) = callee.ty.and_then(|ty| func_sig_err(ty, emitter.types)) {
        return (true, Some(err));
    }
    let Some(ty) = emitter.codegen.binding_type(def_id) else {
        return (false, None);
    };
    if let Some(err) = func_sig_err(ty, emitter.types) {
        return (true, Some(err));
    }
    if let Some(inner) =
        super::optional_value_type(emitter.types.peel_access_marker(ty).1, emitter.types)
        && let Some(err) = func_sig_err(inner, emitter.types)
    {
        return (true, Some(err));
    }
    (false, None)
}

fn path_callee_is_function_typed_parameter(
    emitter: &ExprEmitter<'_, '_>,
    def_id: DefId,
    callee: &HirExpression,
) -> bool {
    if !emitter.codegen.binding_is_parameter(def_id) {
        return false;
    }
    emitter
        .codegen
        .binding_type(def_id)
        .or(callee.ty)
        .is_some_and(|ty| type_is_function_value(ty, emitter.types))
}

fn generate_gpu_builtin_placeholder_call(
    emitter: &mut ExprEmitter<'_, '_>,
    builtin: GpuBuiltin,
    type_args: &[TypeId],
    args: &[HirCallArg],
) -> Result<(), CodegenError> {
    if !type_args.is_empty() || !args.is_empty() {
        return Err(CodegenError {
            message: "Rust GPU builtin placeholder lowering expects a zero-argument call"
                .to_owned(),
            args: Vec::new(),
        });
    }

    // Rust e2e compiles GPU-shaped declaration fixtures, but actual device
    // builtin values remain owned by the MIR-backed WGSL/Metal lanes.
    emitter.writer.write("panic!(\"");
    emitter
        .writer
        .write("Rust target cannot execute GPU builtin ");
    emitter.writer.write(builtin.spelling());
    emitter.writer.write("\")");
    Ok(())
}

fn generate_untyped_call_args(
    emitter: &mut ExprEmitter<'_, '_>,
    args: &[HirCallArg],
) -> Result<(), CodegenError> {
    for (idx, arg) in args.iter().enumerate() {
        if idx > 0 {
            emitter.writer.write(", ");
        }
        // Imported namespace calls may not carry source-body parameter records,
        // but typecheck has already recorded the contextual argument type on
        // HIR. Use that fact so owned carriers such as `textus` are emitted
        // with their Rust ownership conversion instead of falling back to a
        // borrowed literal shape.
        generate_call_arg_expr(emitter, &arg.expr, arg.expr.ty, true)?;
    }
    Ok(())
}

fn generate_variant_constructor_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
    variant: &super::super::VariantInfo,
    args: &[HirCallArg],
) -> Result<(), CodegenError> {
    emitter
        .writer
        .write(&emitter.codegen.rust_type_path_for_def(variant.enum_def));
    emitter.writer.write("::");
    emitter.writer.write(emitter.codegen.resolve_def(def_id));

    if variant.fields.is_empty() {
        return Ok(());
    }

    emitter.writer.write(" { ");
    for (idx, field) in variant.fields.iter().enumerate() {
        if idx > 0 {
            emitter.writer.write(", ");
        }
        emitter
            .writer
            .write(&emitter.codegen.rust_field_ident(*field));
        emitter.writer.write(": ");
        let arg = args
            .iter()
            .find(|arg| arg.name == Some(*field))
            .or_else(|| args.get(idx));
        if let Some(arg) = arg {
            let field_ty = variant.field_types.get(idx).copied();
            // Nullable variant fields store `Option<T>` in Rust (T ∪ null).
            // `generate_call_arg_expr` applies the single `Some(…)` wrap
            // against the `Option<T>` field target — the same storage-driven
            // policy `write_struct_field_value` applies to plain struct fields
            // (tela-d3) — and keeps `null` assignments and already-nullable
            // values unwrapped via `expr_may_already_produce_option`. (Variant
            // fields carry no `sponte` metadata, so Option storage and a
            // `Type::Option` field type are the same predicate here.)
            // (tela-d3 residual R-D3: this site used to write its own `Some(`
            // in addition to the args.rs Option-target wrap, emitting
            // `Some(Some(…))` for a direct non-null constructor — E0308.)
            if let Some(boxed) = emitter.codegen.boxed_field(def_id, *field) {
                super::collection::write_boxed_field_value(
                    emitter,
                    boxed,
                    &arg.expr,
                    |emitter, option_carrier| {
                        let target = if option_carrier {
                            field_ty
                        } else {
                            field_ty.map(|ty| {
                                crate::type_shape::option_inner_or_self(ty, emitter.types)
                            })
                        };
                        generate_call_arg_expr(emitter, &arg.expr, target, true)
                    },
                )?;
            } else {
                generate_call_arg_expr(emitter, &arg.expr, field_ty, true)?;
            }
        } else {
            emitter.writer.write("Default::default()");
        }
    }
    emitter.writer.write(" }");
    Ok(())
}

pub(super) fn write_failable_method_outcome(
    emitter: &mut ExprEmitter<'_, '_>,
    mark: ReceiverMark,
    failable_label: Option<&str>,
    callee_err: Option<TypeId>,
    conversion: Option<DefId>,
    delivery: &crate::error_delivery::ErrorDelivery,
) {
    // A declaration-owned conversion row is the typed seam for a callee error
    // that differs from the enclosing function's channel. Apply it before the
    // ordinary `?`/handled-result suffix; the generated conversion function is
    // local to the emitted module and has the exact `SourceError -> DestError`
    // signature recorded by semantic analysis.
    if let Some(conversion) = conversion {
        emitter.writer.write(".map_err(");
        // A failable row composes its own `⇥ E` into the enclosing sink: the
        // row's Rust type is `fn(SrcErr) -> Result<DstErr, DstErr>`, so a
        // bare `.map_err(<row>)` would nest the error and break the `?` /
        // handled suffix. Both of the row's outcomes are a fault for that
        // sink, exactly as `write_frame_fault_row_outcome` maps it.
        let failable = emitter.codegen.conversion_row_is_failable(conversion);
        if failable {
            emitter.writer.write("|e| match ");
        }
        emitter
            .writer
            .write(emitter.codegen.resolve_def(conversion));
        if failable {
            emitter
                .writer
                .write("(e) { Ok(fault) => fault, Err(fault) => fault }");
        }
        emitter.writer.write(")");
    }

    // Mixed caught unions: the shared delivery adapter owns a callee error
    // that is a member or a subunion of the active channel — the explicit
    // destination constructor, or a consuming `match` over the source
    // subunion — before the `?` / handled-result suffix.
    if let Some(map_err) = delivery.map_err() {
        emitter.writer.write(".map_err(");
        emitter.writer.write(&map_err);
        emitter.writer.write(")");
    }

    // Host-call / undeclared-⇥ callees carry `String`. Do not place that
    // payload inside a declared enum channel (`⇥ GgufError`) via `?` or
    // `break 'fac Err(String)` — rustc E0277.
    if conversion.is_none() && string_err_mismatches_enclosing(emitter, callee_err) {
        wrap_fail_result(emitter.writer, mark);
        return;
    }
    if let Some(label) = failable_label {
        write_handled_result_match_suffix(emitter, label);
    } else if emitter.policy.permits_question_mark() {
        emitter.writer.write("?");
    } else {
        // An uncaught failable result uses the failure payload, not a Rust
        // `Result::expect` diagnostic. String payloads remain unquoted; the generic runtime path
        // uses `Debug` for nominal errors without a `Display` implementation.
        wrap_fail_result(emitter.writer, mark);
    }
}

struct CallOutcome {
    mark: ReceiverMark,
    label: Option<&'static str>,
    bottom_success: bool,
}

/// Start the handler match, and eliminate the uninhabited success payload
/// outside the propagation expression. `?` alone produces `Infallible`, not `!`.
fn begin_failable_call(
    emitter: &mut ExprEmitter<'_, '_>,
    is_failable_call: bool,
    callee_err: Option<TypeId>,
    result_ty: Option<TypeId>,
) -> CallOutcome {
    let label = is_failable_call
        .then_some(())
        .and(handled_match_label(emitter, callee_err));
    let bottom_success = is_failable_call
        && result_ty.is_some_and(|ty| {
            emitter
                .types
                .equals(ty, emitter.types.primitive(Primitive::Never))
        });
    if bottom_success {
        emitter.writer.write("match (");
    }
    let mark = if label.is_some() {
        let prefix = emitter.writer.mark();
        emitter.writer.write("match ");
        ReceiverMark::after_match_prefix(emitter.writer, prefix)
    } else {
        ReceiverMark::here(emitter.writer)
    };
    CallOutcome {
        mark,
        label,
        bottom_success,
    }
}

/// Epilogue shared by every failable call site: check the callee error
/// channel against the enclosing function unless a declaration-owned
/// conversion row owns the mismatch, then write the outcome suffix. Callers
/// gate this on their own `is_failable_call` fact.
fn finish_failable_call(
    emitter: &mut ExprEmitter<'_, '_>,
    outcome: CallOutcome,
    callee_err: Option<TypeId>,
    conversion: Option<DefId>,
) -> Result<(), CodegenError> {
    // Semantic analysis either proved the channels equal or selected a
    // declaration-owned conversion row. The latter is applied by the
    // outcome helper before `?`; handler paths stay on the original error.
    let delivery = if conversion.is_none() {
        let delivery = crate::error_delivery::error_delivery(
            emitter.codegen,
            callee_err,
            emitter.codegen.current_err_ty(),
            emitter.types,
        )?;
        if delivery.is_pass_through() {
            ensure_matching_failable_error_types(
                emitter.codegen,
                emitter.codegen.current_err_ty(),
                callee_err,
                emitter.types,
            )?;
        }
        delivery
    } else {
        crate::error_delivery::ErrorDelivery::PassThrough
    };
    write_failable_method_outcome(
        emitter,
        outcome.mark,
        outcome.label,
        callee_err,
        conversion,
        &delivery,
    );
    if outcome.bottom_success {
        emitter.writer.write(") {}");
    }
    Ok(())
}

fn string_err_mismatches_enclosing(
    emitter: &ExprEmitter<'_, '_>,
    callee_err: Option<TypeId>,
) -> bool {
    let enclosing = emitter.codegen.current_err_ty();
    if crate::types::throw_payload_stringifies(enclosing, emitter.types) {
        return false;
    }
    if !crate::types::throw_payload_stringifies(callee_err, emitter.types) {
        return false;
    }
    // A `textus` member of the active sealed union receives the String
    // payload through the shared delivery adapter, so it is not a mismatch.
    !crate::error_delivery::error_delivery(
        emitter.codegen,
        callee_err.or_else(|| Some(emitter.types.primitive(Primitive::String))),
        enclosing,
        emitter.types,
    )
    .is_ok_and(|delivery| !delivery.is_pass_through())
}

pub(super) fn handled_match_label(
    emitter: &ExprEmitter<'_, '_>,
    callee_err: Option<TypeId>,
) -> Option<&'static str> {
    if string_err_mismatches_enclosing(emitter, callee_err) {
        return None;
    }
    emitter.policy.handled_result_label
}

struct LocalNamespaceCall {
    namespace_def_id: DefId,
    module_path: Vec<String>,
    surface_path: String,
    member_path: String,
    item_def: Option<DefId>,
    imported_effects: Option<crate::ImportedNamespaceFunctionEffects>,
}

fn local_namespace_call(
    emitter: &ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    method: Symbol,
) -> Option<LocalNamespaceCall> {
    let HirExpressionKind::Path(receiver_def) = receiver.kind else {
        return None;
    };
    let surface_path = emitter.codegen.resolve_symbol(method);
    let namespace_def_id = emitter
        .codegen
        .imported_namespace_identity(receiver_def, surface_path)?;
    let module_path = emitter
        .codegen
        .imported_namespace_module(namespace_def_id)?
        .to_vec();
    let member_path = emitter
        .codegen
        .imported_member_canonical(namespace_def_id, surface_path)
        .to_owned();
    let item_def = emitter
        .codegen
        .library_item_def_id(namespace_def_id, &member_path)
        .or_else(|| {
            emitter
                .codegen
                .library_item_def_by_module_path(&module_path, &member_path)
        });
    let imported_effects = emitter
        .codegen
        .imported_namespace_function_effects(namespace_def_id, &member_path)
        .or_else(|| {
            emitter
                .codegen
                .imported_namespace_function_effects(namespace_def_id, surface_path)
        });
    Some(LocalNamespaceCall {
        namespace_def_id,
        module_path,
        surface_path: surface_path.to_owned(),
        member_path,
        item_def,
        imported_effects,
    })
}

fn write_local_namespace_target(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    target: &LocalNamespaceCall,
    type_args: &[TypeId],
) -> Result<(), CodegenError> {
    if !emitter
        .codegen
        .imported_namespace_exports_member(target.namespace_def_id, &target.surface_path)
        && !emitter
            .codegen
            .imported_namespace_exports_member(target.namespace_def_id, &target.member_path)
    {
        return Err(CodegenError {
            message: format!("namespace does not export `{}`", target.surface_path),
            args: Vec::new(),
        });
    }
    emitter.writer.write("crate");
    for segment in &target.module_path {
        emitter.writer.write("::");
        emitter.writer.write(segment);
    }
    for segment in target.member_path.split('.') {
        emitter.writer.write("::");
        emitter.writer.write(segment);
    }
    if target
        .imported_effects
        .is_some_and(|effects| effects.policy_specialized)
    {
        let suffix =
            emitter
                .codegen
                .call_policy_suffix(call_id, emitter.types, &target.member_path)?;
        emitter.writer.write(&suffix);
    }
    // Imported namespace signatures belong to the provider's unit. Its DefId
    // cannot safely be used to look up the signature in this unit's HIR.
    let layout = emitter
        .codegen
        .imported_namespace_function_params(target.namespace_def_id, &target.member_path)
        .or_else(|| {
            emitter
                .codegen
                .imported_namespace_function_params(target.namespace_def_id, &target.surface_path)
        })
        .map(|params| RustCodegen::imported_call_generic_map_layout(params, emitter.types));
    write_explicit_type_args_with_layout(emitter, call_id, type_args, target.item_def, layout);
    Ok(())
}

fn try_generate_local_namespace_call(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    receiver: &HirExpression,
    method: Symbol,
    type_args: &[TypeId],
    args: &[HirCallArg],
    conversion: Option<DefId>,
    result_ty: Option<TypeId>,
) -> Result<bool, CodegenError> {
    let Some(target) = local_namespace_call(emitter, receiver, method) else {
        return Ok(false);
    };
    let namespace_def_id = target.namespace_def_id;
    let surface_path = target.surface_path.as_str();
    let member_path = target.member_path.as_str();
    let item_def = target.item_def;
    let imported_effects = target.imported_effects;
    // Row facts are seeded from the provider unit's own analysis and are the
    // authoritative imported-member truth. `item_def` is a provider-unit def
    // id: consulting the caller's failable set with it aliases same-name
    // module-local wrappers (cause E), so it only fills in when no row exists.
    let is_failable_call = match imported_effects {
        Some(effects) => effects.is_failable,
        None => item_def.is_some_and(|def_id| emitter.codegen.is_failable_def(def_id)),
    };
    let callee_err = imported_effects
        .and_then(|effects| effects.err_ty)
        .or_else(|| item_def.and_then(|def_id| emitter.codegen.function_err_ty(def_id)));
    let outcome = begin_failable_call(emitter, is_failable_call, callee_err, result_ty);

    write_local_namespace_target(emitter, call_id, &target, type_args)?;
    emitter.writer.write("(");
    let policy_params = {
        let primary = emitter
            .codegen
            .imported_word_policy_params(namespace_def_id, member_path);
        if !primary.is_empty() {
            primary.to_vec()
        } else {
            emitter
                .codegen
                .imported_word_policy_params(namespace_def_id, surface_path)
                .to_vec()
        }
    };
    let wrote_policy = tensor_policy::write_word_policy_call_args(
        emitter,
        call_id,
        None,
        type_args,
        &policy_params,
    )?;
    if let Some(params) = emitter
        .codegen
        .imported_namespace_function_params(namespace_def_id, member_path)
        .or_else(|| {
            emitter
                .codegen
                .imported_namespace_function_params(namespace_def_id, surface_path)
        })
    {
        if wrote_policy
            && (!params.is_empty()
                || crate::return_shape::callee_takes_return_shape(params, emitter.types))
        {
            emitter.writer.write(", ");
        }
        generate_direct_call_args_with_optional_params(
            emitter, type_args, None, params, args, result_ty,
        )?;
    } else if let Some(params) = item_def.and_then(|def_id| emitter.codegen.function_params(def_id))
    {
        if wrote_policy
            && (!params.is_empty()
                || crate::return_shape::callee_takes_return_shape(params, emitter.types))
        {
            emitter.writer.write(", ");
        }
        generate_direct_call_args_with_optional_params(
            emitter, type_args, None, params, args, result_ty,
        )?;
    } else {
        if wrote_policy && !args.is_empty() {
            emitter.writer.write(", ");
        }
        generate_untyped_call_args(emitter, args)?;
    }
    emitter.writer.write(")");
    if imported_call_is_async(emitter, imported_effects, item_def) {
        emitter.write_async_await();
    }
    if is_failable_call {
        finish_failable_call(emitter, outcome, callee_err, conversion)?;
    }
    Ok(true)
}

fn try_generate_library_reexport_namespace_call(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    receiver: &HirExpression,
    method: Symbol,
    type_args: &[TypeId],
    args: &[HirCallArg],
    result_ty: Option<TypeId>,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Path(parent_def_id) = receiver.kind else {
        return Ok(false);
    };
    let member_path = emitter.codegen.resolve_symbol(method);
    let Some((child_name, child_method)) = member_path.split_once('.') else {
        return Ok(false);
    };
    let Some(child_path) = emitter
        .codegen
        .library_reexport_namespace(parent_def_id, child_name)
    else {
        // Not a re-export: let later routes handle the call. Reached when a
        // library binding is also registered as a local namespace module.
        return Ok(false);
    };
    emitter.writer.write(child_path);
    for segment in child_method.split('.') {
        emitter.writer.write("::");
        emitter.writer.write(segment);
    }
    if emitter
        .codegen
        .imported_namespace_function_effects(parent_def_id, member_path)
        .is_some_and(|effects| effects.policy_specialized)
    {
        let suffix = emitter
            .codegen
            .call_policy_suffix(call_id, emitter.types, child_method)?;
        emitter.writer.write(&suffix);
    }
    let item_def = emitter
        .codegen
        .library_item_def_id(parent_def_id, member_path);
    write_explicit_type_args(emitter, call_id, type_args, item_def);
    emitter.writer.write("(");
    if let Some(params) = item_def.and_then(|item_def| emitter.codegen.function_params(item_def)) {
        generate_direct_call_args_with_optional_params(
            emitter, type_args, None, params, args, result_ty,
        )?;
    } else {
        generate_untyped_call_args(emitter, args)?;
    }
    emitter.writer.write(")");
    Ok(true)
}

// Faber lowers a call through a callable field to the method-call HIR shape.
// Rust needs the field place parenthesized so it invokes the stored `Fn` value.
fn callable_struct_field_signature(
    emitter: &ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    field: Symbol,
) -> Option<radix_types::FuncSig> {
    let (_, mut receiver_type) = emitter.types.peel_access_marker(receiver.ty?);
    let struct_def = loop {
        match emitter.types.get(receiver_type) {
            Type::Struct(def_id) => break *def_id,
            Type::Ref(_, inner) | Type::Alias(_, inner) | Type::Applied(inner, _) => {
                receiver_type = *inner;
            }
            _ => return None,
        }
    };
    let mut field_type = emitter.codegen.struct_field_info(struct_def, field)?.ty;
    loop {
        match emitter.types.get(field_type) {
            Type::Func(signature) => return Some(signature.clone()),
            Type::Ref(_, inner) | Type::Alias(_, inner) => field_type = *inner,
            _ => return None,
        }
    }
}

pub(crate) fn generate_method_call_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    receiver: &HirExpression,
    method: Symbol,
    type_args: &[TypeId],
    args: &[HirCallArg],
    conversion: Option<DefId>,
    result_dropped: bool,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    refuse_mut_window_args(emitter, args)?;
    if let Some(kind) = emitter.codegen.console_sink(receiver) {
        let name = emitter.codegen.resolve_symbol(method);
        if !matches!((name, args), ("sink", [_]) | ("flush", [])) {
            return Err(CodegenError {
                message: format!("unsupported console sink method `{name}`"),
                args: Vec::new(),
            });
        }
        let module = match &receiver.kind {
            HirExpressionKind::Field(object, _) => match object.kind {
                HirExpressionKind::Path(module) => module,
                _ => {
                    return Err(CodegenError {
                        message: "console sink is not a namespace field".to_owned(),
                        args: Vec::new(),
                    });
                }
            },
            _ => {
                return Err(CodegenError {
                    message: "console sink is not a namespace field".to_owned(),
                    args: Vec::new(),
                });
            }
        };
        let module_path = emitter
            .codegen
            .imported_namespace_module(module)
            .ok_or_else(|| CodegenError {
                message: "console sink has no emitted provider module".to_owned(),
                args: Vec::new(),
            })?
            .join("::");
        let callee_err = emitter.codegen.method_call_err_ty(receiver, method);
        let outcome = begin_failable_call(emitter, true, callee_err, result_ty);
        // Use the concrete provider type so the call retains Norma's IoFault
        // channel. SinkInto still uses the native raw-write fast path.
        emitter.writer.write("(crate::");
        emitter.writer.write(&module_path);
        emitter.writer.write(match kind {
            crate::ConsoleSink::Out => "::ConsoleOut {}).",
            crate::ConsoleSink::Err => "::ConsoleErr {}).",
        });
        emitter.writer.write(name);
        emitter.writer.write("(");
        if let [item] = args {
            if let Some(ty) = item.expr.ty {
                emitter.expr_as_type(&item.expr, ty)?;
            } else {
                emitter.expr(&item.expr)?;
            }
        }
        emitter.writer.write(")");
        finish_failable_call(emitter, outcome, callee_err, conversion)?;
        return Ok(());
    }
    if let Some(hoist_indices) =
        hoisted_method_receiver_conflict_args(emitter, receiver, method, args)
    {
        emitter.writer.write("{ ");
        let previous_overrides = emitter.expr_overrides.len();
        for (slot, index) in hoist_indices.iter().enumerate() {
            let arg_expr = &args[*index].expr;
            let temp = format!(
                "{}_hoisted_recv_{slot}",
                radix_codegen_shared::hygiene::temp(call_id.0)
            );
            emitter.writer.write("let ");
            emitter.writer.write(&temp);
            emitter.writer.write(" = ");
            let emit_res = emitter.expr(arg_expr);
            if emit_res.is_err() {
                emitter.expr_overrides.truncate(previous_overrides);
                return emit_res;
            }
            emitter.writer.write("; ");
            emitter.expr_overrides.push((arg_expr.id, temp));
        }
        let emitted = generate_method_call_expr(
            emitter,
            call_id,
            receiver,
            method,
            type_args,
            args,
            conversion,
            result_dropped,
            result_ty,
        );
        emitter.expr_overrides.truncate(previous_overrides);
        emitted?;
        emitter.writer.write(" }");
        return Ok(());
    }
    if !emitter.codegen.shape_call_relations(call_id).is_empty()
        || !emitter.codegen.shape_call_size_bindings(call_id).is_empty()
        || method_has_witness_argument_store(emitter, receiver, method, args)
    {
        return write_shape_checked_method_call(
            emitter,
            call_id,
            receiver,
            method,
            type_args,
            args,
            conversion,
            result_dropped,
            result_ty,
        );
    }

    if try_generate_directional_view_method_call(emitter, receiver, method, type_args, args)? {
        return Ok(());
    }

    if try_generate_stream_stream_view_method_call(emitter, receiver, method, type_args, args)? {
        return Ok(());
    }

    if try_generate_stream_close_call(emitter, receiver, method, args)? {
        return Ok(());
    }

    if try_generate_tensor_type_directed_method_call(emitter, receiver, method, type_args, args)? {
        return Ok(());
    }

    if super::register_lift::try_generate_mask_method(emitter, receiver, method, args, result_ty)? {
        return Ok(());
    }

    if join_emit::try_generate_list_join(emitter, receiver, method, args)? {
        return Ok(());
    }

    if try_generate_intrinsic_method_call(
        emitter,
        call_id,
        receiver,
        method,
        type_args,
        args,
        result_dropped,
        result_ty,
    )? {
        return Ok(());
    }

    if try_generate_library_reexport_namespace_call(
        emitter, call_id, receiver, method, type_args, args, result_ty,
    )? {
        return Ok(());
    }
    if try_generate_local_namespace_call(
        emitter, call_id, receiver, method, type_args, args, conversion, result_ty,
    )? {
        return Ok(());
    }

    if let HirExpressionKind::Path(def_id) = &receiver.kind {
        let method_name = emitter.codegen.resolve_symbol(method);
        if emitter.codegen.is_library_binding(*def_id) {
            let method_name = emitter
                .codegen
                .imported_member_canonical(*def_id, method_name);
            if !emitter.codegen.library_exports_member(*def_id, method_name) {
                return Err(CodegenError {
                    message: format!("namespace does not export `{method_name}`"),
                    args: Vec::new(),
                });
            }
            if method_name.contains('.') {
                return Err(CodegenError {
                    message: format!(
                        "library namespace member `{method_name}` was not rewritten as a re-export"
                    ),
                    args: Vec::new(),
                });
            }
            let library_item_def = emitter.codegen.library_item_def_id(*def_id, method_name);
            let imported_effects = emitter
                .codegen
                .imported_namespace_function_effects(*def_id, method_name);
            // Same contract as the qualified-call path above: the row is the
            // imported-member truth; the item def id is foreign-unit space.
            let is_failable_call = match imported_effects {
                Some(effects) => effects.is_failable,
                None => library_item_def
                    .is_some_and(|item_def| emitter.codegen.is_failable_def(item_def)),
            };
            let callee_err = imported_effects
                .and_then(|effects| effects.err_ty)
                .or_else(|| {
                    library_item_def.and_then(|item_def| emitter.codegen.function_err_ty(item_def))
                });
            let outcome = begin_failable_call(emitter, is_failable_call, callee_err, result_ty);
            if let Some(runtime_path) = emitter
                .codegen
                .library_runtime_call_path(*def_id, method_name)
            {
                emitter.writer.write(runtime_path);
            } else {
                emitter.writer.write(method_name);
            }
            if imported_effects.is_some_and(|effects| effects.policy_specialized) {
                let suffix =
                    emitter
                        .codegen
                        .call_policy_suffix(call_id, emitter.types, method_name)?;
                emitter.writer.write(&suffix);
            }
            write_explicit_type_args(emitter, call_id, type_args, library_item_def);
            emitter.writer.write("(");
            if let Some(params) = emitter
                .codegen
                .imported_namespace_function_params(*def_id, method_name)
                .or_else(|| {
                    emitter
                        .codegen
                        .imported_namespace_function_params_by_generated_name(*def_id, method_name)
                })
                .or_else(|| {
                    emitter
                        .codegen
                        .unique_imported_namespace_function_params(method_name)
                })
            {
                generate_direct_call_args_with_optional_params(
                    emitter, type_args, None, params, args, result_ty,
                )?;
            } else if let Some(item_def) = library_item_def {
                if let Some(params) = emitter.codegen.function_params(item_def) {
                    generate_direct_call_args_with_optional_params(
                        emitter, type_args, None, params, args, result_ty,
                    )?;
                } else {
                    generate_untyped_call_args_with_inferred_borrows(emitter, args)?;
                }
            } else {
                generate_untyped_call_args(emitter, args)?;
            }
            emitter.writer.write(")");
            if imported_call_is_async(emitter, imported_effects, library_item_def) {
                emitter.write_async_await();
            }
            if is_failable_call {
                finish_failable_call(emitter, outcome, callee_err, conversion)?;
            }
            return Ok(());
        }
    }

    if super::union_dispatch::try_generate_union_method_call(
        emitter, receiver, method, type_args, args,
    )? {
        return Ok(());
    }

    if let Some(signature) = callable_struct_field_signature(emitter, receiver, method) {
        let outcome =
            begin_failable_call(emitter, signature.err.is_some(), signature.err, result_ty);
        emitter.writer.write("(");
        emitter.generate_narrowed_use(receiver)?;
        emitter.writer.write(".");
        emitter
            .writer
            .write(&emitter.codegen.rust_field_ident(method));
        emitter.writer.write(")");
        write_explicit_type_args(emitter, call_id, type_args, None);
        emitter.writer.write("(");
        let target_types = signature
            .params
            .iter()
            .map(|param| param.ty)
            .collect::<Vec<_>>();
        let param_modes = signature
            .params
            .iter()
            .map(|param| param.mode)
            .collect::<Vec<_>>();
        generate_call_args_with_target_types_and_modes(emitter, &target_types, &param_modes, args)?;
        emitter.writer.write(")");
        if signature.err.is_some() {
            finish_failable_call(emitter, outcome, signature.err, conversion)?;
        }
        return Ok(());
    }

    let sharing_callee = emitter
        .codegen
        .resolve_method_call_def(receiver, method)
        .and_then(|def_id| {
            emitter
                .codegen
                .instance_sharing_method_owner(def_id)
                .map(|owner| (def_id, owner))
        });
    let is_failable_call = emitter.codegen.is_failable_method_call(receiver, method);
    let callee_err = emitter.codegen.method_call_err_ty(receiver, method);
    let outcome = begin_failable_call(emitter, is_failable_call, callee_err, result_ty);
    if let Some((method_def, owner)) = sharing_callee {
        write_instance_sharing_method_call(
            emitter, call_id, receiver, owner, method_def, method, type_args, args, result_ty,
        )?;
        if emitter.codegen.is_awaited_method_call(receiver, method) {
            emitter.write_async_await();
        }
        if is_failable_call {
            finish_failable_call(emitter, outcome, callee_err, conversion)?;
        }
        return Ok(());
    }
    let method_name = emitter.codegen.resolve_symbol(method);
    // Null-check narrowing (nn-u3b): the method-call receiver may be a
    // narrowed binding (Option storage, non-option use-site type) and must be
    // unwrapped before the method dispatch. Read receivers unwrap via
    // `.clone().unwrap()`; in-place mutating receivers use `.as_mut().unwrap()`
    // so the mutation lands on the stored value, not a temporary clone.
    // Mutating receivers reach the generic path for user-defined genus methods
    // and for collection verbs outside the intrinsic registry (which keys on
    // Latin stems) — those are recognized by name here.
    let method_mutates_receiver = generic_receiver_method_mutates(method_name)
        || crate::decl::genus_method_takes_mut_self(
            emitter.codegen,
            emitter.types,
            receiver,
            method,
        )
        || emitter
            .codegen
            .imported_method_takes_mut_self(receiver, method)
        || crate::decl::contract_call_takes_mut_self(
            emitter.codegen,
            emitter.types,
            receiver,
            method,
        );
    if method_mutates_receiver {
        emitter.generate_narrowed_use_mut(receiver)?;
    } else {
        emitter.generate_narrowed_use(receiver)?;
    }
    emitter.writer.write(".");
    // A sync generator method on a locally declared genus splits into a lazy
    // `name__faber_lazy` item; the call must name that item so iteration
    // pulls one value per step. Only the local resolution answers: imported
    // genus methods resolve in a sibling unit's id space, where this module's
    // lazy-method set cannot vouch for a DefId, so they keep the eager
    // wrapper. Union dispatch and optional-chain calls have their own
    // emitters and also keep the eager wrapper.
    let lazy_method = emitter.codegen.is_lazy_method_call(receiver, method);
    emitter.writer.write(&emitter.codegen.rust_ident(method));
    if lazy_method {
        emitter.writer.write("__faber_lazy");
    }
    let method_def = emitter
        .codegen
        .method_call_params(receiver, method)
        .map(|(def_id, _)| def_id);
    write_explicit_type_args(emitter, call_id, type_args, method_def);
    emitter.writer.write("(");
    if let Some((_, params)) = emitter.codegen.method_call_params(receiver, method) {
        generate_direct_call_args_with_optional_params(
            emitter,
            type_args,
            receiver.ty,
            params,
            args,
            None,
        )?;
    } else {
        // Parameter facts unavailable: inferred borrows match the default
        // `de` receiver-method convention.
        generate_untyped_call_args_with_inferred_borrows(emitter, args)?;
    }
    emitter.writer.write(")");
    if emitter.codegen.is_awaited_method_call(receiver, method) {
        emitter.write_async_await();
    }
    if is_failable_call {
        finish_failable_call(emitter, outcome, callee_err, conversion)?;
    }
    Ok(())
}

/// A method whose escaping closure captures `ego` takes its instance through
/// the shared `Rc<RefCell<…>>` carrier. A caller binding that already holds
/// the carrier clones it; any other receiver is moved into a fresh carrier
/// for the call (its mutations then reach only the returned closure).
fn write_instance_sharing_method_call(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    receiver: &HirExpression,
    owner: DefId,
    method_def: DefId,
    method: Symbol,
    type_args: &[TypeId],
    args: &[HirCallArg],
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Path(def_id) = &receiver.kind
        && emitter.codegen.shared_capture(*def_id) == Some(crate::module::SharedCellKind::RefCell)
    {
        let carrier = emitter.codegen.resolve_def(*def_id).to_owned();
        write_instance_sharing_call(
            emitter, call_id, owner, method_def, method, type_args, args, result_ty, &carrier,
        )?;
        return Ok(());
    }
    let temp = emitter.codegen.scratch(Scratch::SharedStore);
    emitter.writer.write("{ let ");
    emitter.writer.write(&temp);
    emitter
        .writer
        .write(" = std::rc::Rc::new(std::cell::RefCell::new((");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write(").clone())); ");
    write_instance_sharing_call(
        emitter, call_id, owner, method_def, method, type_args, args, result_ty, &temp,
    )?;
    emitter.writer.write(" }");
    Ok(())
}

fn write_instance_sharing_call(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    owner: DefId,
    method_def: DefId,
    method: Symbol,
    type_args: &[TypeId],
    args: &[HirCallArg],
    result_ty: Option<TypeId>,
    carrier: &str,
) -> Result<(), CodegenError> {
    emitter
        .writer
        .write(&emitter.codegen.rust_type_path_for_def(owner));
    emitter.writer.write("::");
    emitter.writer.write(&emitter.codegen.rust_ident(method));
    write_explicit_type_args(emitter, call_id, type_args, Some(method_def));
    emitter.writer.write("(std::rc::Rc::clone(&");
    emitter.writer.write(carrier);
    emitter.writer.write(")");
    if let Some(params) = emitter.codegen.function_params(method_def) {
        if !params.is_empty() {
            emitter.writer.write(", ");
        }
        generate_direct_call_args_with_optional_params(
            emitter, type_args, None, params, args, result_ty,
        )?;
    } else {
        if !args.is_empty() {
            emitter.writer.write(", ");
        }
        generate_untyped_call_args_with_inferred_borrows(emitter, args)?;
    }
    emitter.writer.write(")");
    Ok(())
}

/// `sink ⇇ item` (U+21DD): the operator form of one sink write.
///
/// The runtime frame's send view (`meus`) has no method surface, so it routes
/// through the frame function; a list or set receiver sinks through the
/// collection's own append (a list keeps duplicates, a set adds only an absent
/// item), and any other receiver is an ordinary `sink` method call. The
/// operator form has no reporting channel, so a failed write dies here either
/// way: every shape closes through the trap seam.
pub(in crate::expr) fn generate_sink_into(
    emitter: &mut ExprEmitter<'_, '_>,
    sink: &HirExpression,
    item: &HirExpression,
) -> Result<(), CodegenError> {
    // An imported `norma:console` sink constant (`console.out`/`console.err`)
    // names no emitted value: the two-segment module member path
    // (`crate::console::out`) resolves only for the module's types and
    // functions, so rustc fails it with E0425. The write lowers to the raw
    // stdout/stderr write the console body itself makes (`consolum:dic` /
    // `consolum:mone`, no appended newline), routed through the shared
    // buffered writer, and a failed write dies through the trap seam exactly
    // like every other operator-form sink shape.
    if let Some(kind) = emitter.codegen.console_sink(sink) {
        let write = match kind {
            crate::ConsoleSink::Out => "faber::stdout::write_raw(&(",
            crate::ConsoleSink::Err => "faber::stdout::ewrite_raw(&(",
        };
        emitter.writer.write("{ ");
        emitter.writer.write(&trap_form::ok_open());
        emitter.writer.write(write);
        // The item is typed to the sink's `string` slot by typecheck rule 4,
        // so the ascription coerces it into the text the write takes.
        match item.ty {
            Some(item_ty) => emitter.expr_as_type(item, item_ty)?,
            None => emitter.expr(item)?,
        }
        emitter.writer.write("))");
        emitter
            .writer
            .write(&trap_form::ok_close(TrapKind::Other("sink failed")));
        emitter.writer.write(" }");
        return Ok(());
    }

    let send_view = directional_view_payload(emitter, sink).is_some_and(|(kind, _)| kind == "meus");
    if send_view {
        emitter.writer.write(&trap_form::require_open());
        emitter.writer.write("faber::frame::meus_sink(");
        write_borrowed_receiver_expr(emitter, sink)?;
        emitter.writer.write(", faber::Valor::from(");
        emitter.expr_unwrapped(item)?;
        emitter.writer.write(")).is_ok(), ");
        emitter.writer.write(&trap_form::kind(TrapKind::Other(
            radix_runtime_contract::trap::text::SERMO_SEND_HALF_CLOSED,
        )));
        emitter.writer.write(")");
        return Ok(());
    }

    // A list, bounded list or set receiver has no `sink` method in the emitted
    // Rust: the write lowers to the collection's one append, exactly as the
    // method twin does. Only the bounded append can fail, and the operator form
    // has no reporting channel, so its overflow dies through the trap seam
    // instead of routing into an enclosing handler.
    // Typecheck peels access markers before it resolves a receiver, so the
    // payload under a `mut`/`ref` view decides the shape here too.
    match sink
        .ty
        .map(|ty| type_from_id(emitter.types.peel_access_marker(ty).1, emitter.types))
    {
        Some(Type::Heap {
            element, capacity, ..
        }) => intrinsics::generate_heap_push(emitter, sink, item, element, capacity.is_some()),
        Some(Type::Array(elem_ty)) => {
            // The ruled direct encode writes the conversion's bytes with one
            // `extend_from_slice`; every other item is the single push below.
            if super::convert::generate_scalar_bytes_sink(emitter, sink, item)? {
                return Ok(());
            }
            emitter.generate_narrowed_use_mut(sink)?;
            emitter.writer.write(".push(");
            intrinsics::write_list_append_element(emitter, item, elem_ty)?;
            emitter.writer.write(")");
            Ok(())
        }
        Some(Type::Set(elem_ty)) => {
            emitter.generate_narrowed_use_mut(sink)?;
            emitter.writer.write(".insert(");
            intrinsics::write_collection_insert_arg(emitter, item, elem_ty)?;
            emitter.writer.write(")");
            Ok(())
        }
        // need 2fc3aac7: a list length range is a plain `Vec<T>`; `⇇` past the
        // maximum dies with the helper's own failure text.
        Some(Type::RangedArray {
            element,
            max: Some(max),
            ..
        }) => {
            emitter
                .writer
                .write("faber::trap::ok_static(faber::lista_range::push(&mut ");
            emitter.generate_narrowed_use_mut(sink)?;
            emitter.writer.write(", ");
            intrinsics::write_list_append_element(emitter, item, element)?;
            emitter.writer.write(&format!(", {max}))"));
            Ok(())
        }
        Some(Type::RangedArray { element, .. }) => {
            emitter.generate_narrowed_use_mut(sink)?;
            emitter.writer.write(".push(");
            intrinsics::write_list_append_element(emitter, item, element)?;
            emitter.writer.write(")");
            Ok(())
        }
        Some(Type::BoundedArray { element, .. }) => {
            // A bounded list is a distinct carrier with a typed overflow;
            // `ListaN::push` reports the runner's own wording as a
            // `&'static str`, so the trap names the failure without a Debug
            // dump of the carrier error.
            emitter.writer.write("{ ");
            emitter.writer.write("faber::trap::ok_static(");
            emitter.generate_narrowed_use_mut(sink)?;
            emitter.writer.write(".push(");
            intrinsics::write_list_append_element(emitter, item, element)?;
            emitter.writer.write("))");
            emitter.writer.write(" }");
            Ok(())
        }
        _ => {
            emitter.writer.write("{ ");
            emitter.writer.write(&trap_form::ok_open());
            emitter.generate_narrowed_use_mut(sink)?;
            emitter.writer.write(".sink(");
            // The operator is the method form with the outcome trapped: the
            // item still coerces into the sink's typed item slot (`"x"`
            // becomes owned `textus`), exactly as the method call path would
            // type its argument. Typecheck rule 4 fixes the item to the sink's
            // `T`, so the item's own resolved type is that slot.
            match item.ty {
                Some(item_ty) => emitter.expr_as_type(item, item_ty)?,
                None => emitter.expr(item)?,
            }
            emitter.writer.write(")");
            emitter
                .writer
                .write(&trap_form::ok_close(TrapKind::Other("sink failed")));
            emitter.writer.write(" }");
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
/// Whether a method call's arguments include a witness-ended store the call
/// site must stage after its own size checks.
fn method_has_witness_argument_store(
    emitter: &ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    method: Symbol,
    args: &[HirCallArg],
) -> bool {
    emitter
        .codegen
        .method_call_params(receiver, method)
        .is_some_and(|(_, params)| {
            args.iter().enumerate().any(|(ordinal, arg)| {
                params.get(ordinal).is_some()
                    && super::exact_int::witness_argument_store(emitter, &arg.expr).is_some()
            })
        })
}

fn write_shape_checked_method_call(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    receiver: &HirExpression,
    method: Symbol,
    type_args: &[TypeId],
    args: &[HirCallArg],
    conversion: Option<DefId>,
    result_dropped: bool,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if write_shape_checked_namespace_call(
        emitter, call_id, receiver, method, type_args, args, conversion, result_ty,
    )? {
        return Ok(());
    }
    if args.iter().any(|argument| argument.spread) {
        return Err(not_yet("runtime shape obligations on a spread method call"));
    }
    let Some(method_def) = emitter.codegen.resolve_method_call_def(receiver, method) else {
        if write_shape_checked_intrinsic_method_call(
            emitter,
            call_id,
            receiver,
            method,
            type_args,
            args,
            result_dropped,
            result_ty,
        )? {
            return Ok(());
        }
        return Err(not_yet(
            "runtime shape obligations require a directly resolved instance method",
        ));
    };
    let receiver_mode = emitter
        .codegen
        .method_receiver_mode(method_def)
        .ok_or_else(|| {
            shape_boundary_unsupported(
                "runtime shape obligations require local receiver-mode metadata",
            )
        })?;
    let (_, params) = emitter
        .codegen
        .method_call_params(receiver, method)
        .ok_or_else(|| {
            shape_boundary_unsupported(
                "runtime shape obligations require method parameter metadata",
            )
        })?;
    let receiver_temp = format!(
        "{}_shape_receiver",
        radix_codegen_shared::hygiene::temp(call_id.0)
    );
    let args_temp = format!(
        "{}_shape_args",
        radix_codegen_shared::hygiene::temp(call_id.0)
    );
    emitter.writer.write("{ ");
    match receiver_mode {
        radix_hir::HirReceiver::Ref | radix_hir::HirReceiver::MutRef => {
            shape_receiver::write_capture(
                emitter,
                receiver,
                receiver_mode == radix_hir::HirReceiver::MutRef,
                &receiver_temp,
            )?;
        }
        radix_hir::HirReceiver::Owned => {
            emitter.writer.write("let ");
            emitter.writer.write(&receiver_temp);
            emitter.writer.write(" = ");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write("; ");
        }
        radix_hir::HirReceiver::None => {
            return Err(not_yet("runtime shape obligations on a static method call"));
        }
    }
    let staged = staged_witness_args(emitter, method_def, args, call_id);
    let previous_peeled = emitter.peeled_witness_args.len();
    emitter
        .peeled_witness_args
        .extend(staged.iter().map(|staged| staged.expr_id));
    emitter.writer.write("let ");
    emitter.writer.write(&args_temp);
    emitter.writer.write(" = (");
    let tuple_args = generate_direct_call_args_with_optional_params(
        emitter,
        type_args,
        receiver.ty,
        params,
        args,
        None,
    );
    emitter.peeled_witness_args.truncate(previous_peeled);
    tuple_args?;
    if params.len() == 1 {
        emitter.writer.write(",");
    }
    emitter.writer.write(");");

    for binding in emitter.codegen.shape_call_size_bindings(call_id) {
        let valid = index_is_valid_expression(
            emitter.codegen,
            emitter.types,
            binding.witness,
            ShapeValueScope::Call {
                call: call_id,
                args,
                tuple: &args_temp,
                callee: Some(method_def),
                receiver: Some((receiver, &receiver_temp)),
            },
        )?;
        write_shape_failure_if(emitter, &format!("!{valid}"))?;
    }
    for relation in emitter.codegen.shape_call_relations(call_id) {
        if relation.boundary != ShapeRelationBoundary::Call {
            return Err(shape_boundary_unsupported(
                "non-call relation appeared in the method-call sidecar",
            ));
        }
        let matches = relation_matches_expression(
            emitter.codegen,
            emitter.types,
            *relation,
            ShapeValueScope::Call {
                call: call_id,
                args,
                tuple: &args_temp,
                callee: Some(method_def),
                receiver: Some((receiver, &receiver_temp)),
            },
        )?;
        write_shape_failure_if(emitter, &format!("!({matches})"))?;
    }
    let is_failable_call = emitter.codegen.is_failable_method_call(receiver, method);
    let callee_err = emitter.codegen.method_call_err_ty(receiver, method);
    let outcome = begin_failable_call(emitter, is_failable_call, callee_err, result_ty);
    emitter.writer.write(&receiver_temp);
    emitter.writer.write(".");
    emitter.writer.write(&emitter.codegen.rust_ident(method));
    write_explicit_type_args(emitter, call_id, type_args, Some(method_def));
    emitter.writer.write("(");
    for argument in 0..params.len() {
        if argument > 0 {
            emitter.writer.write(", ");
        }
        if let Some(staged) = staged.iter().find(|staged| staged.ordinal == argument) {
            write_staged_witness_argument(
                emitter,
                staged,
                call_id,
                method_def,
                args,
                &args_temp,
                Some((receiver, &receiver_temp)),
            )?;
        } else {
            emitter.writer.write(&format!("{args_temp}.{argument}"));
        }
    }
    emitter.writer.write(")");
    if emitter.codegen.is_async_def(method_def) {
        emitter.write_async_await();
    }
    if is_failable_call {
        finish_failable_call(emitter, outcome, callee_err, conversion)?;
    }
    emitter.writer.write(" }");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_shape_checked_intrinsic_method_call(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    receiver: &HirExpression,
    method: Symbol,
    type_args: &[TypeId],
    args: &[HirCallArg],
    result_dropped: bool,
    result_ty: Option<TypeId>,
) -> Result<bool, CodegenError> {
    let Some(receiver_type_id) = receiver.ty else {
        return Ok(false);
    };
    let method_name = emitter.codegen.resolve_symbol(method);
    let lookup_name = method_name
        .strip_prefix("__faber_glyph_round:")
        .unwrap_or(method_name);
    let Some(entry) = crate::intrinsics::lookup_method_for_type_id(
        receiver_type_id,
        emitter.types,
        lookup_name,
        args.len(),
    ) else {
        return Ok(false);
    };
    let mutates_receiver = radix_intrinsics::is_mutating_receiver(entry);
    let receiver_temp = format!(
        "{}_shape_receiver",
        radix_codegen_shared::hygiene::temp(call_id.0)
    );
    let args_temp = format!(
        "{}_shape_args",
        radix_codegen_shared::hygiene::temp(call_id.0)
    );
    emitter.writer.write("{ ");
    let prev_overrides_len = emitter.expr_overrides.len();
    let mut pending_overrides = Vec::new();
    let captured_receiver = !matches!(
        receiver.kind,
        HirExpressionKind::Path(_) | HirExpressionKind::Literal(_)
    );
    if captured_receiver {
        shape_receiver::write_capture(emitter, receiver, mutates_receiver, &receiver_temp)?;
        pending_overrides.push((receiver.id, format!("(*{receiver_temp})")));
    }
    if !args.is_empty() {
        emitter.writer.write("let ");
        emitter.writer.write(&args_temp);
        emitter.writer.write(" = (");
        for (index, argument) in args.iter().enumerate() {
            if index > 0 {
                emitter.writer.write(", ");
            }
            let borrow_for_check = matches!(
                argument.expr.kind,
                HirExpressionKind::Path(_) | HirExpressionKind::Literal(_)
            );
            if borrow_for_check {
                emitter.writer.write("&");
            } else {
                pending_overrides.push((argument.expr.id, format!("{args_temp}.{index}")));
            }
            emitter.expr(&argument.expr)?;
        }
        if args.len() == 1 {
            emitter.writer.write(",");
        }
        emitter.writer.write("); ");
    }
    emitter.expr_overrides.extend(pending_overrides);
    for binding in emitter.codegen.shape_call_size_bindings(call_id) {
        let valid = index_is_valid_expression(
            emitter.codegen,
            emitter.types,
            binding.witness,
            ShapeValueScope::Call {
                call: call_id,
                args,
                tuple: &args_temp,
                callee: None,
                receiver: captured_receiver.then_some((receiver, receiver_temp.as_str())),
            },
        )?;
        write_shape_failure_if(emitter, &format!("!{valid}"))?;
    }
    for relation in emitter.codegen.shape_call_relations(call_id) {
        if relation.boundary != ShapeRelationBoundary::Call {
            return Err(shape_boundary_unsupported(
                "non-call relation appeared in the method-call sidecar",
            ));
        }
        let matches = relation_matches_expression(
            emitter.codegen,
            emitter.types,
            *relation,
            ShapeValueScope::Call {
                call: call_id,
                args,
                tuple: &args_temp,
                callee: None,
                receiver: captured_receiver.then_some((receiver, receiver_temp.as_str())),
            },
        )?;
        write_shape_failure_if(emitter, &format!("!({matches})"))?;
    }
    let emitted = try_generate_intrinsic_method_call(
        emitter,
        call_id,
        receiver,
        method,
        type_args,
        args,
        result_dropped,
        result_ty,
    );
    emitter.expr_overrides.truncate(prev_overrides_len);
    let emitted = emitted?;
    emitter.writer.write(" }");
    Ok(emitted)
}

fn write_shape_checked_namespace_call(
    emitter: &mut ExprEmitter<'_, '_>,
    call_id: radix_hir::HirId,
    receiver: &HirExpression,
    method: Symbol,
    type_args: &[TypeId],
    args: &[HirCallArg],
    conversion: Option<DefId>,
    result_ty: Option<TypeId>,
) -> Result<bool, CodegenError> {
    let Some(target) = local_namespace_call(emitter, receiver, method) else {
        return Ok(false);
    };
    if args.iter().any(|argument| argument.spread) {
        return Err(not_yet(
            "runtime shape obligations on a spread namespace call",
        ));
    }

    let imported_params = emitter
        .codegen
        .imported_namespace_function_params(target.namespace_def_id, &target.member_path)
        .or_else(|| {
            emitter
                .codegen
                .imported_namespace_function_params(target.namespace_def_id, &target.surface_path)
        })
        .map(<[_]>::to_vec);
    let item_params = target
        .item_def
        .and_then(|item_def| emitter.codegen.function_params(item_def))
        .map(<[_]>::to_vec);
    let arg_count = imported_params
        .as_deref()
        .or(item_params.as_deref())
        .map_or(args.len(), |params| {
            params.len()
                + usize::from(crate::return_shape::callee_takes_return_shape(
                    params,
                    emitter.types,
                ))
        });
    let args_temp = format!(
        "{}_shape_args",
        radix_codegen_shared::hygiene::temp(call_id.0)
    );
    emitter.writer.write("{ let ");
    emitter.writer.write(&args_temp);
    emitter.writer.write(" = (");
    if let Some(params) = imported_params.as_deref() {
        generate_direct_call_args_with_optional_params(
            emitter, type_args, None, params, args, result_ty,
        )?;
    } else if let Some(params) = item_params.as_deref() {
        generate_direct_call_args_with_optional_params(
            emitter, type_args, None, params, args, result_ty,
        )?;
    } else {
        generate_untyped_call_args(emitter, args)?;
    }
    if arg_count == 1 {
        emitter.writer.write(",");
    }
    emitter.writer.write(");");

    let scope = ShapeValueScope::Call {
        call: call_id,
        args,
        tuple: &args_temp,
        callee: None,
        receiver: None,
    };
    for binding in emitter.codegen.shape_call_size_bindings(call_id) {
        let valid =
            index_is_valid_expression(emitter.codegen, emitter.types, binding.witness, scope)?;
        write_shape_failure_if(emitter, &format!("!{valid}"))?;
    }
    for relation in emitter.codegen.shape_call_relations(call_id) {
        if relation.boundary != ShapeRelationBoundary::Call {
            return Err(shape_boundary_unsupported(
                "non-call relation appeared in the namespace-call sidecar",
            ));
        }
        let matches =
            relation_matches_expression(emitter.codegen, emitter.types, *relation, scope)?;
        write_shape_failure_if(emitter, &format!("!({matches})"))?;
    }

    let imported_effects = target.imported_effects;
    let is_failable_call = match imported_effects {
        Some(effects) => effects.is_failable,
        None => target
            .item_def
            .is_some_and(|item_def| emitter.codegen.is_failable_def(item_def)),
    };
    let callee_err = imported_effects
        .and_then(|effects| effects.err_ty)
        .or_else(|| {
            target
                .item_def
                .and_then(|item_def| emitter.codegen.function_err_ty(item_def))
        });
    let outcome = begin_failable_call(emitter, is_failable_call, callee_err, result_ty);
    write_local_namespace_target(emitter, call_id, &target, type_args)?;
    emitter.writer.write("(");
    let policy_params = {
        let primary = emitter
            .codegen
            .imported_word_policy_params(target.namespace_def_id, &target.member_path);
        if !primary.is_empty() {
            primary.to_vec()
        } else {
            emitter
                .codegen
                .imported_word_policy_params(target.namespace_def_id, &target.surface_path)
                .to_vec()
        }
    };
    let wrote_policy = tensor_policy::write_word_policy_call_args(
        emitter,
        call_id,
        None,
        type_args,
        &policy_params,
    )?;
    if wrote_policy && arg_count > 0 {
        emitter.writer.write(", ");
    }
    for argument in 0..arg_count {
        if argument > 0 {
            emitter.writer.write(", ");
        }
        emitter.writer.write(&format!("{args_temp}.{argument}"));
    }
    emitter.writer.write(")");
    if imported_call_is_async(emitter, imported_effects, target.item_def) {
        emitter.write_async_await();
    }
    if is_failable_call {
        finish_failable_call(emitter, outcome, callee_err, conversion)?;
    }
    emitter.writer.write(" }");
    Ok(true)
}

fn write_handled_result_match_suffix(emitter: &mut ExprEmitter<'_, '_>, label: &str) {
    emitter
        .writer
        .write(" { Ok(fac_value) => fac_value, Err(fac_err) => break '");
    emitter.writer.write(label);
    emitter.writer.write(" Err(fac_err) }");
}

/// True when a method call on a narrowed receiver must unwrap via a mutable
/// borrow — i.e. the method mutates its receiver in place. Used by the generic
/// method-call path (nn-u3b): the intrinsic registry handles Latin collection
/// stems with per-op mutation handling, so the verbs that reach this path are
/// (a) user-defined genus methods (their receiver mode is not yet surfaced as
/// a codegen fact — recorded residual) and (b) builtin collection verbs
/// outside the registry, recognized here by name. The set is conservative:
/// a false positive emits `.as_mut()` (compile error on an immutable binding,
/// harmless on a mutable one); a false negative would silently mutate a
/// temporary `.clone()` — hence the imperative verb list is kept broad.
pub(crate) fn generic_receiver_method_mutates(method_name: &str) -> bool {
    matches!(
        IntrinsicId::from_canonical_key(method_name),
        Some(
            IntrinsicId::Add
                | IntrinsicId::Append
                | IntrinsicId::Put
                | IntrinsicId::Delete
                | IntrinsicId::RemoveFirst
                | IntrinsicId::RemoveLast
                | IntrinsicId::Reverse
                | IntrinsicId::Truncate
        )
    ) || matches!(
        method_name,
        // en-pack imperative verbs (fall through the Latin-keyed registry), and
        // the two non-catalog Latin verbs.
        "push"
            | "pop"
            | "insert"
            | "remove"
            | "sort"
            | "reverse"
            | "shift"
            | "unshift"
            | "clear"
            | "extend"
            | "retain"
            | "splice"
            | "append"
            | "prepend"
            | "delete"
            | "fill"
            | "funda"
            | "tene"
    )
}

fn try_generate_stream_stream_view_method_call(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    method: Symbol,
    type_args: &[TypeId],
    args: &[HirCallArg],
) -> Result<bool, CodegenError> {
    let method_name = emitter.codegen.resolve_symbol(method);
    if !is_stream_receiver(emitter, receiver) {
        return Ok(false);
    }
    if method_name != "meus" && method_name != "tuus" {
        return Ok(false);
    }
    if !args.is_empty() {
        return Err(CodegenError {
            message: format!("sermo.{method_name} accepts no arguments"),
            args: Vec::new(),
        });
    }
    if type_args.len() > 1 {
        return Err(CodegenError {
            message: format!("sermo.{method_name} accepts at most one type argument"),
            args: Vec::new(),
        });
    }

    let payload_rust = type_to_rust(
        emitter.codegen,
        type_args
            .first()
            .copied()
            .unwrap_or_else(|| emitter.types.primitive(Primitive::Value)),
        emitter.types,
    );
    let runtime_fn = if method_name == "meus" {
        "sermo_meus"
    } else {
        "sermo_tuus"
    };
    emitter.writer.write(&format!(
        "{{ faber::frame::{runtime_fn}::<{payload_rust}>(&"
    ));
    emitter.expr_unwrapped(receiver)?;
    emitter.writer.write(") }");
    Ok(true)
}

/// `s.close()` (D8.3): `faber::frame::sermo_close` is `Result<bool, String>`,
/// failing with the conversation's `error` terminal (`⇥ textus`).
fn try_generate_stream_close_call(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    method: Symbol,
    args: &[HirCallArg],
) -> Result<bool, CodegenError> {
    let name = emitter.codegen.resolve_symbol(method);
    let resource_id = name == "resource_id" && args.len() == 1;
    if !(name == "close" && args.is_empty() || resource_id)
        || !is_stream_receiver(emitter, receiver)
    {
        return Ok(false);
    }
    let callee_err = Some(emitter.types.primitive(Primitive::String));
    let outcome = begin_failable_call(emitter, true, callee_err, None);
    if resource_id {
        emitter.writer.write("faber::frame::sermo_resource_id(&");
    } else {
        emitter.writer.write("faber::frame::sermo_close(&");
    }
    emitter.expr_unwrapped(receiver)?;
    if resource_id {
        emitter.writer.write(", &(");
        emitter.expr_unwrapped(&args[0].expr)?;
        emitter.writer.write("))");
    } else {
        emitter.writer.write(")");
    }
    finish_failable_call(emitter, outcome, callee_err, None)?;
    Ok(true)
}

fn try_generate_directional_view_method_call(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    method: Symbol,
    type_args: &[TypeId],
    args: &[HirCallArg],
) -> Result<bool, CodegenError> {
    if !type_args.is_empty() {
        return Ok(false);
    }
    let method_name = emitter.codegen.resolve_symbol(method);
    let Some((view_kind, payload_ty)) = directional_view_payload(emitter, receiver) else {
        return Ok(false);
    };
    let frame_prefix = if emitter.codegen.emitting_nested_module() {
        "super::"
    } else {
        ""
    };

    // Catalog-backed view methods key on their intrinsic identity; `flush` and
    // `sink` are view-only spellings with no catalog row.
    match (
        view_kind,
        IntrinsicId::from_canonical_key(method_name),
        method_name,
    ) {
        ("meus", _, "flush") => {
            if !args.is_empty() {
                return Err(CodegenError {
                    message: "meus.flush accepts no arguments".to_owned(),
                    args: Vec::new(),
                });
            }
            emitter.writer.write(&trap_form::require_open());
            emitter.writer.write("faber::frame::meus_flush(");
            write_borrowed_receiver_expr(emitter, receiver)?;
            emitter.writer.write(").is_ok(), ");
            emitter.writer.write(&trap_form::kind(TrapKind::Other(
                radix_runtime_contract::trap::text::SERMO_FLUSH_AFTER_CLOSED_SEND_HALF,
            )));
            emitter.writer.write(")");
            Ok(true)
        }
        ("meus", _, "sink") => {
            if args.len() != 1 {
                return Err(CodegenError {
                    message: "meus.sink accepts exactly one argument".to_owned(),
                    args: Vec::new(),
                });
            }
            emitter.writer.write(&trap_form::require_open());
            emitter.writer.write("faber::frame::meus_sink(");
            write_borrowed_receiver_expr(emitter, receiver)?;
            emitter.writer.write(", faber::Valor::from(");
            emitter.expr_unwrapped(&args[0].expr)?;
            emitter.writer.write(")).is_ok(), ");
            emitter.writer.write(&trap_form::kind(TrapKind::Other(
                radix_runtime_contract::trap::text::SERMO_SEND_HALF_CLOSED,
            )));
            emitter.writer.write(")");
            Ok(true)
        }
        ("meus" | "tuus", Some(IntrinsicId::Finish), _) => {
            if !args.is_empty() {
                return Err(CodegenError {
                    message: format!("{view_kind}.fini accepts no arguments"),
                    args: Vec::new(),
                });
            }
            let runtime_fn = if view_kind == "meus" {
                "meus_fini"
            } else {
                "tuus_fini"
            };
            emitter.writer.write("{ match faber::frame::");
            emitter.writer.write(runtime_fn);
            emitter.writer.write("(");
            write_borrowed_receiver_expr(emitter, receiver)?;
            emitter.writer.write(") { ");
            write_frame_status_match_arms(emitter, frame_prefix);
            emitter.writer.write("} }");
            Ok(true)
        }
        ("tuus", Some(IntrinsicId::Get), _) => {
            if !args.is_empty() {
                return Err(CodegenError {
                    message: "tuus.accipe accepts no arguments".to_owned(),
                    args: Vec::new(),
                });
            }
            emitter.writer.write("{ match faber::frame::tuus_accipe(");
            write_borrowed_receiver_expr(emitter, receiver)?;
            emitter.writer.write(") { Some(runtime_frame) => ");
            write_optional_scrinium_from_runtime_frame(emitter, frame_prefix, payload_ty)?;
            emitter.writer.write(", None => None } }");
            Ok(true)
        }
        ("tuus", Some(IntrinsicId::Iterator), _) => {
            if !args.is_empty() {
                return Err(CodegenError {
                    message: "tuus.cursor accepts no arguments".to_owned(),
                    args: Vec::new(),
                });
            }
            Err(CodegenError::not_yet(
                "tuus.cursor() is only supported as a direct local initializer".to_owned(),
                Vec::new(),
            ))
        }
        ("tuus", Some(IntrinsicId::Drain), _) => {
            if !args.is_empty() {
                return Err(CodegenError {
                    message: "tuus.exhauri accepts no arguments".to_owned(),
                    args: Vec::new(),
                });
            }
            let target_resolved = type_from_id(payload_ty, emitter.types);
            let helper = stream_materialize_helper_for_type(emitter, payload_ty, &target_resolved)?;
            emitter
                .writer
                .write("{ let mut sermo_frame = faber::frame::tuus_as_sermo(");
            write_borrowed_receiver_expr(emitter, receiver)?;
            emitter.writer.write("); ");
            let mark = ReceiverMark::here(emitter.writer);
            emitter.writer.write(&helper);
            wrap_ok(emitter.writer, mark, "tuus.exhauri materialization failed");
            emitter.writer.write(" }");
            Ok(true)
        }
        _ => Ok(false),
    }
}

pub(crate) fn live_tuus_cursor_rust_type(
    codegen: &RustCodegen<'_>,
    payload_ty: TypeId,
    types: &TypeTable,
) -> String {
    format!(
        "faber::frame::TuusCursor<{}>",
        type_to_rust(codegen, payload_ty, types)
    )
}

pub(crate) fn generate_tuus_cursor_local_init(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.writer.write("faber::frame::tuus_cursor(");
    write_borrowed_receiver_expr(emitter, receiver)?;
    emitter.writer.write(")");
    Ok(())
}

fn write_borrowed_receiver_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.writer.write("&");
    emitter.expr_unwrapped(receiver)?;
    Ok(())
}

/// The single `sermo` materialization dispatch table (S07-3).
///
/// Both emission paths route through this helper: the conversion
/// `sermo ↦ T` path (`expr/convert/scalar.rs`) and the provider `lege<T>`
/// drain path above. An instans-shaped target whose precision has no runtime
/// token fails closed — precision is never silently substituted.
pub(in crate::expr) fn stream_materialize_helper_for_type(
    emitter: &ExprEmitter<'_, '_>,
    target: TypeId,
    target_resolved: &Type,
) -> Result<String, CodegenError> {
    let target_text = type_to_rust(emitter.codegen, target, emitter.types);
    let suffix = if emitter.policy.async_materialization {
        "_async"
    } else {
        ""
    };
    let await_suffix = if emitter.policy.async_materialization {
        ".await"
    } else {
        ""
    };
    Ok(match target_resolved {
        Type::Primitive(Primitive::Void) => {
            format!(
                "faber::frame::try_sermo_materialize_vacuum{suffix}(&mut sermo_frame){await_suffix}"
            )
        }
        Type::Primitive(Primitive::Value) => {
            format!(
                "faber::frame::try_sermo_materialize_valor{suffix}(&mut sermo_frame){await_suffix}"
            )
        }
        Type::Primitive(Primitive::String) => {
            format!(
                "faber::frame::try_sermo_materialize_textus{suffix}(&mut sermo_frame){await_suffix}"
            )
        }
        Type::Primitive(Primitive::Bytes) => {
            format!(
                "faber::frame::try_sermo_materialize_octeti{suffix}(&mut sermo_frame){await_suffix}"
            )
        }
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
            let Some(precision) = runtime_instant_precision(target_resolved) else {
                return Err(CodegenError {
                    message: "instans target missing runtime precision".to_owned(),
                    args: Vec::new(),
                });
            };
            format!(
                "faber::frame::try_sermo_materialize_instans{suffix}(&mut sermo_frame, {precision}){await_suffix}"
            )
        }
        Type::Array(elem) => {
            let elem_text = type_to_rust(emitter.codegen, *elem, emitter.types);
            format!(
                "faber::frame::try_sermo_materialize_lista{suffix}::<{elem_text}>(&mut sermo_frame){await_suffix}"
            )
        }
        // Generic `↦ T` (provider lege, etc.): monomorph TypeId dispatch.
        Type::Param(_) => {
            format!(
                "faber::frame::try_sermo_materialize_auto{suffix}::<{target_text}>(&mut sermo_frame){await_suffix}"
            )
        }
        _ => format!(
            "faber::frame::try_sermo_materialize_scalar{suffix}::<{target_text}>(&mut sermo_frame){await_suffix}"
        ),
    })
}

fn directional_view_payload(
    emitter: &ExprEmitter<'_, '_>,
    receiver: &HirExpression,
) -> Option<(&'static str, TypeId)> {
    let receiver_ty = receiver.ty?;
    let Type::Applied(base, args) = type_from_id(receiver_ty, emitter.types) else {
        return None;
    };
    if args.len() != 1 {
        return None;
    }
    let Type::Struct(def_id) = type_from_id(base, emitter.types) else {
        return None;
    };
    let kind = emitter.codegen.frame_directional_view_kind(def_id)?;
    let radix_types::AppliedArg::Type(payload) = args[0] else {
        return None;
    };
    Some((kind, payload))
}

fn write_frame_status_match_arms(emitter: &mut ExprEmitter<'_, '_>, frame_prefix: &str) {
    for (runtime, faber) in [
        ("Request", "request"),
        ("Item", "item"),
        ("Byte", "byte"),
        ("Bulk", "bulk"),
        ("Done", "done"),
        ("Error", "error"),
        ("Cancel", "cancel"),
    ] {
        emitter.writer.write(&format!(
            "faber::FrameStatus::{runtime} => {frame_prefix}status::{faber}, "
        ));
    }
}

fn write_frame_status_match_from_runtime(
    emitter: &mut ExprEmitter<'_, '_>,
    frame_prefix: &str,
    runtime_expr: &str,
) {
    emitter.writer.write("match ");
    emitter.writer.write(runtime_expr);
    emitter.writer.write(" { ");
    write_frame_status_match_arms(emitter, frame_prefix);
    emitter.writer.write("} ");
}

pub(in crate::expr) fn write_scrinium_from_runtime_frame_var(
    emitter: &mut ExprEmitter<'_, '_>,
    frame_prefix: &str,
    frame_var: &str,
    payload_ty: TypeId,
) -> Result<(), CodegenError> {
    emitter.writer.write(&format!("{frame_prefix}scrinium {{ "));
    emitter
        .writer
        .write(&format!("id: Some({frame_var}.id.clone()), "));
    emitter.writer.write(&format!(
        "parent_id: {frame_var}.parent_id.clone().map(faber::Valor::Textus).unwrap_or(faber::Valor::Nihil), "
    ));
    emitter.writer.write(&format!(
        "call: faber::Ascii::try_from_textus(&{frame_var}.call), "
    ));
    emitter.writer.write("status: ");
    write_frame_status_match_from_runtime(emitter, frame_prefix, &format!("{frame_var}.status"));
    emitter.writer.write(", data: ");
    if matches!(
        type_from_id(payload_ty, emitter.types),
        Type::Primitive(Primitive::Value)
    ) {
        emitter.writer.write(&format!("{frame_var}.data.clone(), "));
    } else {
        let mark = ReceiverMark::here(emitter.writer);
        generate_value_extract_option_from_binding(
            emitter.codegen,
            payload_ty,
            &format!("&{frame_var}.data"),
            emitter.types,
            emitter.writer,
            emitter.policy,
        )?;
        wrap_some(emitter.writer, mark, "tuus payload conversion failed");
        emitter.writer.write(", ");
    }
    emitter
        .writer
        .write(&format!("created_ms: Some({frame_var}.created_ms), "));
    emitter.writer.write(&format!(
        "from: {frame_var}.from.clone().map(faber::Valor::Textus).unwrap_or(faber::Valor::Nihil), "
    ));
    emitter.writer.write(&format!(
        "trace: {frame_var}.trace.clone().unwrap_or(faber::Valor::Nihil), "
    ));
    emitter.writer.write("} ");
    Ok(())
}

fn write_optional_scrinium_from_runtime_frame(
    emitter: &mut ExprEmitter<'_, '_>,
    frame_prefix: &str,
    payload_ty: TypeId,
) -> Result<(), CodegenError> {
    emitter.writer.write("Some(");
    write_scrinium_from_runtime_frame_var(emitter, frame_prefix, "runtime_frame", payload_ty)?;
    emitter.writer.write(")");
    Ok(())
}

/// Loop label for cape-attached loops whose handled body may `rumpe`: the
/// `rumpe` must break the loop header, and the handled result block's label
/// (`'fac_result`) would otherwise reject the bare `break` (E0695). One fixed
/// name is safe: every loop-body entry resets the policy label, and Rust
/// label shadowing binds a nested handled loop's `rumpe` to its own header.
const HANDLED_LOOP_LABEL: &str = "fac_loop";

pub(in crate::expr) fn write_handled_loop_label(
    emitter: &mut ExprEmitter<'_, '_>,
    catch: Option<&radix_hir::HirCatch>,
) -> Option<&'static str> {
    let label = catch.map(|_| HANDLED_LOOP_LABEL)?;
    emitter.writer.write("'");
    emitter.writer.write(HANDLED_LOOP_LABEL);
    emitter.writer.write(": ");
    Some(label)
}

/// `itera ex tuus.cursor()` — lazy per-frame iteration over the shared inbound queue.
pub(in crate::expr) fn try_emit_tuus_cursor_for_loop(
    emitter: &mut ExprEmitter<'_, '_>,
    mode: HirForMode,
    binding: DefId,
    iter: &HirExpression,
    block: &HirBlock,
    catch: Option<&radix_hir::HirCatch>,
) -> Result<bool, CodegenError> {
    if !matches!(mode, HirForMode::From) {
        return Ok(false);
    }
    let HirExpressionKind::MethodCall(receiver, method, type_args, args, _) = &iter.kind else {
        return Ok(false);
    };
    if !type_args.is_empty() || !args.is_empty() {
        return Ok(false);
    }
    if IntrinsicId::from_canonical_key(emitter.codegen.resolve_symbol(*method))
        != Some(IntrinsicId::Iterator)
    {
        return Ok(false);
    }
    let Some(("tuus", payload_ty)) = directional_view_payload(emitter, receiver) else {
        return Ok(false);
    };
    let frame_prefix = if emitter.codegen.emitting_nested_module() {
        "super::"
    } else {
        ""
    };
    let binding_name = emitter.codegen.resolve_def(binding);
    let loop_label = write_handled_loop_label(emitter, catch);
    emitter
        .writer
        .write("for runtime_frame in faber::frame::tuus_cursor(");
    write_borrowed_receiver_expr(emitter, receiver)?;
    emitter.writer.writeln(") {");
    emitter.writer.write("let ");
    emitter.writer.write(binding_name);
    emitter.writer.write(" = ");
    write_scrinium_from_runtime_frame_var(emitter, frame_prefix, "runtime_frame", payload_ty)?;
    emitter.writer.writeln(";");
    generate_loop_body_after_scope_lets(emitter, block, catch, loop_label, &[binding_name])?;
    emitter.writer.writeln("}");
    Ok(true)
}

fn is_stream_receiver(emitter: &ExprEmitter<'_, '_>, receiver: &HirExpression) -> bool {
    let Some(receiver_ty) = receiver.ty else {
        return false;
    };
    let Type::Struct(def_id) = type_from_id(receiver_ty, emitter.types) else {
        return false;
    };
    emitter.codegen.is_frame_stream_def(def_id)
}

#[cfg(test)]
#[path = "mod_test.rs"]
mod tests;

#[cfg(test)]
#[path = "directional_view_test.rs"]
mod directional_view_tests;

#[cfg(test)]
#[path = "direct_byte_sink_test.rs"]
mod direct_byte_sink_test;

#[cfg(test)]
#[path = "text_find_test.rs"]
mod text_find_test;
