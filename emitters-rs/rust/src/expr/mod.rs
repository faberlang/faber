//! Rust expression lowering for the Faber backend.
//!
//! This module is the expression boundary between typed HIR and emitted Rust
//! source. It dispatches expression forms to focused submodules, but owns the
//! cross-cutting context that makes Rust expression output valid: whether the
//! current function can propagate failures, whether output is inside the entry
//! point, and whether a local construct has suppressed propagation.
//!
//! PROPAGATION CONTEXT
//! ===================
//! - `can_propagate_failure` means Rust `?` is syntactically legal for calls
//!   known to return a fallible value.
//! - `inside_entrypoint` prevents entrypoint code from growing an implicit fallible
//!   return contract; throws and failable calls must stay entry-compatible.
//! - `propagation_suppressed` is a local override used by catch-like
//!   constructs so a handled body does not leak `?` into the surrounding Rust.
//!
//! FAILURE POLICY
//! ==============
//! Unsupported or poisoned HIR fails closed at this boundary. Codegen should
//! report an explicit [`CodegenError`] rather than guessing Rust for a surface
//! that earlier phases have not made precise.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Same-arm mapping arms mirror distinct HIR shapes.
// Long emitters stay single-scan by design.
// ABI-flagged emitter params.
// ABI-flagged emitter state.
#![allow(
    clippy::match_same_arms,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    clippy::struct_excessive_bools
)]
use super::type_shape::{
    option_inner_or_self, optional_value_type, type_from_id, type_id_is_dynamic_value,
    type_id_is_option, type_id_is_value, type_is_option_or_none, value_tag_variants,
};
use super::types::{
    boxed_dyn_interface_target, boxed_dyn_target, empty_map_to_rust, map_collection_to_rust,
    type_to_rust,
};
use crate::intrinsics::{self, IntrinsicId, IntrinsicReturnKind};
use crate::module::RustCodegen;
use crate::representation_plan::ValueForm;
use crate::runtime_spelling::runtime_helper;
use crate::scratch::Scratch;
use radix_codegen_shared::CodeWriter;
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::runtime_api::GEN_SEND_OR_DROP;
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirBlock, HirCallArg, HirCatch, HirConversionTarget,
    HirExpression, HirExpressionKind, HirForMode, HirId, HirIncDecOp, HirLiteral, HirMatchArm,
    HirNonNullKind, HirObjectField, HirObjectKey, HirOptionalChainKind, HirParam, HirParamMode,
    HirPattern, HirRangeKind, HirRefKind, HirStatement, HirStatementKind, HirUnOp,
};
use radix_lexer::Symbol;
use radix_types::{CapabilityReason, Primitive, Type, TypeId, TypeTable};
use trap_form::TrapKind;

mod access;
#[cfg(test)]
#[path = "access_test.rs"]
mod access_tests;
mod block;
pub(crate) mod call;
mod carried_default;
mod collection;
mod control;
mod conversion_outcome;
mod convert;
mod copy_into;
mod decimal;
mod exact_int;
pub(crate) use exact_int::generate_implicit_store as generate_integer_store;
mod exact_int_wide_range;
pub(crate) use exact_int::is_exact_inc_dec;
mod range_index_proof;
mod read_region;
mod read_region_access;
pub(crate) use range_index_proof::RangeIndexFact;
pub(crate) use read_region::{
    ReadRegionPlan, RegionAccess, RegionDim, literal_scalar_tensor, plan_region, region_flat_name,
    render_dim, render_dim_usize, variant_callees,
};

// The range proof behind the exact emitter's native rewrite (need 609bd925).
// Its immutable-local initializer map is owned by `RustCodegen` (fusion
// receipts perf-2026-11-04, increment 1c).
pub(crate) mod exact_int_range;
pub(crate) use exact_int_range::LocalInits;
mod ascription;
mod big_integer_int;
mod format;
mod format_value;
mod instant_precision;
mod list_place;
mod literal;
mod narrow_shadow;
mod ops;
mod option;
mod pattern;
mod queue_stack;
mod reduction;
pub(crate) use reduction::emit_carried_state_value;
mod reduction_lockstep;
mod reduction_range;
mod ref_cursor;
mod register_lift;
mod scan;
mod sort;
pub(crate) mod trap_form;
mod trap_wrap;
mod union_dispatch;
mod value_conversion;

use access::{generate_field_expr_with_emitter, generate_index_expr_with_emitter};
use block::{generate_block_with_emitter, generate_block_with_emitter_as_type};
use call::generate_call_expr;
pub(crate) use call::generate_method_call_expr;
pub(crate) use call::path_value_clones_on_transfer;
use collection::{
    generate_array_expr, generate_object_map_key, generate_struct_expr, generate_tuple_expr,
    generate_vector_literal_expr, write_omitted_struct_fields, write_struct_field_value,
};
pub(crate) use control::{
    RowSlices, TensorLoopAccessBindings, TensorLoopAccessRole, TensorLoopIndexProof,
};
use control::{
    enclosing_return_needs_divergent_tail, generate_await_expr, generate_closure_expr,
    generate_closure_value_expr, generate_for_expr_with_emitter, generate_if_expr_with_emitter,
    generate_lockstep_for_expr_with_emitter, generate_match_expr_with_emitter,
    generate_range_product_for_expr_with_emitter, generate_range_value_with_emitter,
    handled_body_always_throws, handled_body_ends_in_throw,
    try_generate_handled_loop_expr_with_emitter, try_generate_handled_match_expr_with_emitter,
    write_handled_catch_block,
};
pub(crate) use convert::generate_conversion_expr_with_emitter;
pub(crate) use narrow_shadow::{
    nil_guard_candidate, nil_guard_cond_candidate, try_generate_guard_rebinding,
    write_guard_shadowed_read, write_shadowed_read,
};
pub(crate) use ops::write_alias_place_borrow;
pub(crate) use ref_cursor::write_optional_ref_value;

#[cfg(test)]
#[path = "control_test.rs"]
mod control_tests;

#[cfg(test)]
#[path = "implied_range_reduction_emit_test.rs"]
mod implied_range_reduction_emit_tests;

use ascription::generate_ascription_expr;
use convert::{generate_deref_expr_with_emitter, generate_ref_expr_with_emitter};
use format::generate_scriptum_expr_with_emitter;
use format_value::generate_format_expr_with_emitter;
use literal::{
    generate_assert_expr_with_emitter, generate_literal, generate_literal_with_type,
    generate_panic_expr_with_emitter, generate_throw_expr_with_emitter, write_owned_text_suffix,
};
use ops::{
    generate_assign_expr_with_emitter, generate_binary_expr_with_emitter,
    generate_conversion_assign_expr_with_emitter, generate_expr_as_dynamic_value_with_emitter,
    generate_expr_as_value_with_emitter, generate_nil_shape_equality_with_emitter,
    generate_parenthesized_as_cast, generate_unary_expr_with_emitter, null_operand_shape,
    rust_as_method_name, write_modular_inc_dec,
};
use option::{generate_non_null_expr_with_emitter, generate_optional_chain_expr_with_emitter};
pub(super) use pattern::{
    boxed_pattern_bindings, generate_pattern_with_scrutinee_type, generate_type_test_pattern,
    type_test_pattern_is_catchall,
};

#[derive(Clone, Copy)]
pub(super) struct ExprEmitPolicy {
    pub(super) can_propagate_failure: bool,
    pub(super) inside_entrypoint: bool,
    pub(super) propagation_suppressed: bool,
    pub(super) async_materialization: bool,
    /// True while emitting an expression that supplies a promise value rather
    /// than its resolved payload (a stored promise or a promise-typed call
    /// argument). An async call there keeps its `.await` off: the promise is
    /// the value, and the consuming site awaits it.
    pub(super) promise_value: bool,
    pub(super) handled_result_label: Option<&'static str>,
    /// Error channel of the nearest handled result, independent of the function.
    pub(super) handled_err_ty: Option<TypeId>,
    /// Label of the nearest enclosing emitted loop when the current position is
    /// a handled loop body: `rumpe` there must break the loop itself, and the
    /// handled result block (`'fac_result: { … }`) would otherwise intercept
    /// the bare `break` (E0695). Every other position keeps `None`.
    pub(super) loop_break_label: Option<&'static str>,
    /// Whether the enclosing function's Rust signature is `Result`. Handled
    /// bodies force `can_propagate_failure` so local `?` / `break Err` works;
    /// that must not wrap a non-failable function return in `Ok`.
    pub(super) enclosing_fn_failable: bool,
    /// True while emitting a `const` item initializer. Heap forms (`vec![]`,
    /// `.to_string()`) are illegal there; lists emit `&[…]` borrows instead.
    pub(super) in_const_item: bool,
    /// The expression that is the whole value of a non-failable, non-entry
    /// function body. A `redde` that ends an arm of that expression is the
    /// arm's value (`=> x`), not a `return`. Matched by identity, so no
    /// nested expression inherits it.
    pub(super) fn_tail_expr: Option<HirId>,
}

impl ExprEmitPolicy {
    pub(super) fn new(
        can_propagate_failure: bool,
        inside_entrypoint: bool,
        propagation_suppressed: bool,
    ) -> Self {
        Self {
            can_propagate_failure,
            inside_entrypoint,
            propagation_suppressed,
            async_materialization: false,
            promise_value: false,
            handled_result_label: None,
            handled_err_ty: None,
            loop_break_label: None,
            enclosing_fn_failable: can_propagate_failure,
            in_const_item: false,
            fn_tail_expr: None,
        }
    }

    pub(super) fn with_fn_tail_expr(mut self, fn_tail_expr: HirId) -> Self {
        self.fn_tail_expr = Some(fn_tail_expr);
        self
    }

    /// Whether `expr` is the function tail and a `redde` in its arms may be
    /// written as the arm value: the function is not failable (a failable
    /// tail wraps in `Ok(..)`), not an entry, and no handled-result label
    /// reroutes `redde` into a `break`.
    pub(super) fn is_fn_tail_value(self, expr: &HirExpression) -> bool {
        self.fn_tail_expr == Some(expr.id)
            && !self.can_propagate_failure
            && !self.enclosing_fn_failable
            && !self.inside_entrypoint
            && self.handled_result_label.is_none()
    }

    pub(super) fn with_const_item(mut self, in_const_item: bool) -> Self {
        self.in_const_item = in_const_item;
        self
    }

    pub(super) fn with_async_materialization(mut self, async_materialization: bool) -> Self {
        self.async_materialization = async_materialization;
        self
    }

    pub(super) fn with_promise_value(mut self, promise_value: bool) -> Self {
        self.promise_value = promise_value;
        self
    }

    pub(super) fn with_handled_result_label(
        mut self,
        label: &'static str,
        err_ty: Option<TypeId>,
    ) -> Self {
        self.handled_result_label = Some(label);
        self.handled_err_ty = err_ty;
        self
    }

    pub(super) fn conversion_err_ty(self, enclosing_err_ty: Option<TypeId>) -> Option<TypeId> {
        if self.handled_result_label.is_some() {
            self.handled_err_ty
        } else {
            enclosing_err_ty
        }
    }

    pub(super) fn with_loop_break_label(mut self, loop_break_label: Option<&'static str>) -> Self {
        self.loop_break_label = loop_break_label;
        self
    }

    pub(super) fn with_enclosing_fn_failable(mut self, enclosing_fn_failable: bool) -> Self {
        self.enclosing_fn_failable = enclosing_fn_failable;
        self
    }

    pub(super) fn permits_question_mark(self) -> bool {
        self.can_propagate_failure && !self.inside_entrypoint && !self.propagation_suppressed
    }
}

pub(crate) fn write_tensor_shape_boundary_failure_if(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    writer: &mut CodeWriter,
    invalid_condition: &str,
    policy: ExprEmitPolicy,
) -> Result<(), CodegenError> {
    let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
    emitter.writer.write("if ");
    emitter.writer.write(invalid_condition);
    emitter.writer.write(" { ");
    let mark = conversion_outcome::begin_handled_conversion_match(&mut emitter, None);
    emitter.writer.write(&format!(
        "Err::<(), &'static str>({:?})",
        crate::runtime_contract_tensor::ERR_TENSOR_SHAPE_BOUNDARY_MISMATCH
    ));
    call::write_tensor_result_outcome(
        &mut emitter,
        mark,
        crate::runtime_contract_tensor::ERR_TENSOR_SHAPE_BOUNDARY_MISMATCH,
    )?;
    emitter.writer.write("; }");
    Ok(())
}

pub(super) struct ExprEmitter<'a, 'cg> {
    pub(super) expected_ty: Option<(radix_hir::HirId, TypeId)>,
    pub(super) codegen: &'a RustCodegen<'cg>,
    pub(super) types: &'a TypeTable,
    pub(super) writer: &'a mut CodeWriter,
    pub(super) policy: ExprEmitPolicy,
    pub(super) counted_list_reservation: Option<(DefId, Symbol, u32)>,
    pub(super) counted_list_fill: Option<Vec<(DefId, Symbol)>>,
    pub(super) expr_overrides: Vec<(radix_hir::HirId, String)>,
    /// Argument-store expressions whose checked store the enclosing call stages
    /// after its own size checks; the tuple keeps only their raw value.
    pub(super) peeled_witness_args: Vec<radix_hir::HirId>,
    /// Whether the current value is the source of a `wrapping<W>` store. The
    /// store reduces an admitted commutative tree itself, so a plain
    /// `wrapping<u64>` sum keeps its unchecked wide route only outside this
    /// context; inside it the sum is exact input to the store's width policy
    /// and keeps the 64-bit cap trap.
    pub(super) in_wrapping_store_value: bool,
}

impl<'a, 'cg> ExprEmitter<'a, 'cg> {
    pub(super) fn new(
        codegen: &'a RustCodegen<'cg>,
        types: &'a TypeTable,
        writer: &'a mut CodeWriter,
        policy: ExprEmitPolicy,
    ) -> Self {
        Self {
            expected_ty: None,
            codegen,
            types,
            writer,
            policy,
            counted_list_reservation: None,
            counted_list_fill: None,
            expr_overrides: Vec::new(),
            peeled_witness_args: Vec::new(),
            in_wrapping_store_value: false,
        }
    }

    pub(super) fn with_counted_list_reservation(
        mut self,
        reservation: (DefId, Symbol, u32),
    ) -> Self {
        self.counted_list_reservation = Some(reservation);
        self
    }

    pub(super) fn with_counted_list_fill(mut self, lists: Vec<(DefId, Symbol)>) -> Self {
        self.counted_list_fill = Some(lists);
        self
    }

    pub(super) fn expr(&mut self, expr: &HirExpression) -> Result<(), CodegenError> {
        generate_expr_with_emitter(self, expr)
    }

    fn is_wide_local_path(&self, expr: &HirExpression) -> bool {
        let HirExpressionKind::Path(def) = expr.kind else {
            return false;
        };
        !self.codegen.binding_is_parameter(def)
            && self.codegen.binding_type(def).is_some_and(|ty| {
                matches!(type_from_id(ty, self.types), Type::SizedNumeric(Primitive::Int, w) if w.int_bit_width().is_some_and(|bits| bits == 256 || bits == 512))
            })
    }

    fn wide_local_path(&mut self, expr: &HirExpression) -> Result<(), CodegenError> {
        if !self.is_wide_local_path(expr) {
            return Err(exact_int::wide_precision_error(
                exact_int::integer_width(expr, self.types)
                    .unwrap_or(radix_types::NumericWidth::SignedBits(256)),
            ));
        }
        generate_expr_with_emitter_inner(self, expr)
    }

    pub(super) fn expr_unwrapped(&mut self, expr: &HirExpression) -> Result<(), CodegenError> {
        generate_expr_unwrapped(self, expr)
    }

    pub(super) fn expr_as_type(
        &mut self,
        expr: &HirExpression,
        target_ty: TypeId,
    ) -> Result<(), CodegenError> {
        let previous = self.expected_ty.replace((expr.id, target_ty));
        let result = generate_expr_as_type(self, expr, target_ty);
        self.expected_ty = previous;
        result
    }

    /// Write the `.await` suffix of an async call.
    ///
    /// In a promise-consuming position the promise itself is the value, so the
    /// suffix is withheld here and applied by whoever resolves the promise.
    pub(super) fn write_async_await(&mut self) {
        if !self.policy.promise_value {
            self.writer.write(".await");
        }
    }

    pub(super) fn expr_as_optional_target(
        &mut self,
        expr: &HirExpression,
        value_ty: TypeId,
    ) -> Result<(), CodegenError> {
        generate_expr_as_optional_target(self, expr, value_ty)
    }

    /// Emit an expression used as a method-call receiver, field object, or
    /// index object (nn-u3b, ER-6). Null-check / positive `is_some()`
    /// narrowing refines a binding's HIR type to its non-null core `T`
    /// without changing the Rust storage (`Option<T>`), so a narrowed
    /// binding used as a receiver/object must be unwrapped before the
    /// member/index access. Fires only for a `Path` binding whose storage
    /// is Option-shaped and whose use-site type is non-option — the
    /// narrowed-use mismatch is the only reachable case (typecheck rejects
    /// nullable receivers outside a narrowed block).
    ///
    /// Read uses unwrap via `.clone().unwrap()` (owned `T`); the `*_mut`
    /// variant below uses `.as_mut().unwrap()` so in-place mutation methods
    /// (`push`, `pone`, …) mutate the stored value instead of a temporary
    /// clone; `*_borrowed` borrows narrowed `Option` storage in place for
    /// view-returning methods.
    pub(super) fn generate_narrowed_use(
        &mut self,
        expr: &HirExpression,
    ) -> Result<(), CodegenError> {
        self.generate_narrowed_use_with_mode(expr, false)
    }

    /// Emit a borrowed read receiver without cloning narrowed `Option<T>`
    /// storage (for view-returning methods such as `TextBytesView` where
    /// `.clone().unwrap()` would borrow from a dropped temporary).
    pub(super) fn generate_narrowed_use_borrowed(
        &mut self,
        expr: &HirExpression,
    ) -> Result<(), CodegenError> {
        self.generate_narrowed_use_with_mode(expr, true)
    }

    fn generate_narrowed_use_with_mode(
        &mut self,
        expr: &HirExpression,
        borrow_narrowed: bool,
    ) -> Result<(), CodegenError> {
        if let Some((_, replacement)) = self.expr_overrides.iter().find(|(id, _)| *id == expr.id) {
            self.writer.write(replacement);
            return Ok(());
        }
        if expr_requires_narrowed_option_unwrap(self.codegen, self.types, expr) {
            let shadowed = if borrow_narrowed {
                narrow_shadow::write_shadowed_ref(self.codegen, self.types, expr, self.writer)
            } else {
                write_shadowed_read(self.codegen, self.types, expr, self.writer)
            };
            if shadowed {
                return Ok(());
            }
            generate_expr_unwrapped(self, expr)?;
            if let HirExpressionKind::Path(def_id) = &expr.kind {
                if borrow_narrowed {
                    write_narrowed_option_borrowed_unwrap_suffix(
                        self.codegen,
                        self.types,
                        *def_id,
                        self.writer,
                    );
                } else {
                    write_narrowed_option_unwrap_suffix(
                        self.codegen,
                        self.types,
                        *def_id,
                        self.writer,
                    );
                }
            }
            return Ok(());
        }
        if let Some(def_id) = lazy_const_set_def(self.codegen, self.types, expr) {
            write_borrowed_lazy_const_set(self, def_id);
            return Ok(());
        }
        if self.codegen.uses_shared_collection_handles()
            && expression_is_shared_map_or_set(expr, self.types)
        {
            self.writer.write("(*");
            generate_postfix_receiver(self, expr)?;
            self.writer.write(".borrow())");
            return Ok(());
        }
        generate_postfix_receiver(self, expr)
    }

    /// Emit a mutating-receiver expression (see [`Self::generate_narrowed_use`]).
    /// The unwrap borrows mutably so the mutation lands on the stored value.
    pub(super) fn generate_narrowed_use_mut(
        &mut self,
        expr: &HirExpression,
    ) -> Result<(), CodegenError> {
        if let Some((_, replacement)) = self.expr_overrides.iter().find(|(id, _)| *id == expr.id) {
            self.writer.write(replacement);
            return Ok(());
        }
        if expr_requires_narrowed_option_unwrap(self.codegen, self.types, expr) {
            generate_expr_unwrapped(self, expr)?;
            self.writer.write(".as_mut().unwrap()");
            return Ok(());
        }
        // `object!.verb(..)`: the receiver is the bare assertion; borrow the
        // stored payload mutably so the verb mutates `object` in place.
        if let HirExpressionKind::NonNull(object, HirNonNullKind::Value) = &expr.kind {
            let object_is_option = option::expr_type_is_option(object, self.types);
            return option::write_non_null_value(self, object, object_is_option, true);
        }
        // WHY: an indexed element read clones (`.get(i).cloned()`), so a
        // mutating verb on `m[0]` / `qs[0].xs` would mutate a temporary.
        // Route those receivers through the assignment place writer, which
        // borrows the element mutably with the same trap messages.
        let shared_field = matches!(&expr.kind, HirExpressionKind::Field(base, field)
            if access::field_is_shared(self, base, *field));
        if shared_field || ops::place_projects_indexed_element(self, expr) {
            if self.codegen.uses_shared_collection_handles()
                && expression_is_shared_map_or_set(expr, self.types)
            {
                self.writer.write("(*");
                ops::write_assignment_place_object(self, expr)?;
                self.writer.write(".borrow_mut())");
                return Ok(());
            }
            return ops::write_assignment_place_object(self, expr);
        }
        if let HirExpressionKind::Path(def_id) = &expr.kind
            && write_rebound_alias_mutable_path(self, *def_id)
        {
            return Ok(());
        }
        if let Some(root) = place_root(expr)
            && !matches!(expr.kind, HirExpressionKind::Path(_))
            && self.codegen.is_rebound_alias_cell(root)
            && self.codegen.shared_capture(root) == Some(crate::module::SharedCellKind::RefCell)
        {
            // A projected mutating receiver is a place too: start its field
            // chain from the alias's exclusive borrow, not its value read.
            return ops::write_assignment_place(self, expr);
        }
        if self.codegen.uses_shared_collection_handles()
            && expression_is_shared_map_or_set(expr, self.types)
        {
            self.writer.write("(*");
            generate_postfix_receiver(self, expr)?;
            self.writer.write(".borrow_mut())");
            return Ok(());
        }
        generate_postfix_receiver(self, expr)
    }

    /// Emit an expression where the caller needs an owned non-option value:
    /// binary `+` operands and match scrutinees (nn-uvf-codegen-fix).
    /// A null-check / `is_some()`-narrowed `Path` binding is unwrapped from
    /// its `Option<T>` storage via `.clone().unwrap()`, exactly like
    /// [`Self::generate_narrowed_use`].
    /// Non-narrowed values use [`Self::expr`]; receiver emission goes through
    /// [`generate_postfix_receiver`] instead to preserve precedence before
    /// method, field, or index access.
    pub(super) fn generate_narrowed_owned(
        &mut self,
        expr: &HirExpression,
    ) -> Result<(), CodegenError> {
        if expr_requires_narrowed_option_unwrap(self.codegen, self.types, expr) {
            if write_shadowed_read(self.codegen, self.types, expr, self.writer) {
                return Ok(());
            }
            generate_expr_unwrapped(self, expr)?;
            if let HirExpressionKind::Path(def_id) = &expr.kind {
                write_narrowed_option_unwrap_suffix(self.codegen, self.types, *def_id, self.writer);
            }
            return Ok(());
        }
        self.expr(expr)
    }

    /// Emit a borrowed (`&T`) expression for a value extraction site without
    /// cloning narrowed `Option<T>` storage. Guard/narrow-shadowed bindings
    /// are already `&T` and emit directly; non-shadowed narrowed options
    /// borrow their payload in place (`.as_deref().unwrap()` for
    /// `Option<&T>` / `Option<&mut T>` storage, `.as_ref().unwrap()` for
    /// `Option<T>` / `&Option<T>` / `&mut Option<T>`). Non-narrowed
    /// expressions emit `&<expr>` unchanged.
    pub(super) fn generate_narrowed_ref(
        &mut self,
        expr: &HirExpression,
    ) -> Result<(), CodegenError> {
        if let Some((_, replacement)) = self.expr_overrides.iter().find(|(id, _)| *id == expr.id) {
            self.writer.write("&");
            self.writer.write(replacement);
            return Ok(());
        }
        if expr_requires_narrowed_option_unwrap(self.codegen, self.types, expr) {
            if narrow_shadow::write_shadowed_ref(self.codegen, self.types, expr, self.writer) {
                return Ok(());
            }
            generate_expr_unwrapped(self, expr)?;
            if let HirExpressionKind::Path(def_id) = &expr.kind
                && stores_optional_reference(self.codegen, self.types, *def_id)
            {
                self.writer.write(".as_deref().unwrap()");
            } else {
                self.writer.write(".as_ref().unwrap()");
            }
            return Ok(());
        }
        self.writer.write("&");
        self.expr(expr)
    }
}

fn expression_is_shared_map_or_set(expr: &HirExpression, types: &TypeTable) -> bool {
    expr.ty.is_some_and(|ty| {
        let (_, payload) = types.peel_access_marker(ty);
        super::type_shape::type_id_is_shared_collection(payload, types)
    })
}

fn place_root(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        HirExpressionKind::Field(object, _)
        | HirExpressionKind::Index(object, _)
        | HirExpressionKind::NonNull(object, _) => place_root(object),
        _ => None,
    }
}

/// If `expr` is a `Path` referencing a `LazyLock`-backed module constant whose
/// payload is a `Type::Set(_)`, returns its emitted `DefId` so read-only
/// positions can borrow `*__faber_const_<name>` directly without cloning the
/// `HashSet` (or allocating an `Rc<RefCell<...>>` under shared handles).
pub(super) fn lazy_const_set_def(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    expr: &HirExpression,
) -> Option<DefId> {
    let HirExpressionKind::Path(def_id) = &expr.kind else {
        return None;
    };
    let emitted_def = codegen.emitted_binding_def(*def_id);
    let read_def_id = if emitted_def == *def_id {
        codegen.local_alias_read_root(*def_id).unwrap_or(*def_id)
    } else {
        emitted_def
    };
    if !codegen.const_item_is_lazy(read_def_id) {
        return None;
    }
    let ty = expr.ty?;
    let (_, payload) = types.peel_access_marker(ty);
    matches!(type_from_id(payload, types), Type::Set(_)).then_some(read_def_id)
}

/// Emit a borrowed place expression `(*__faber_const_<name>)` for a `LazyLock`
/// module-constant set. Valid in both standard and shared-handle modes because
/// set statics always store plain `Sync` `HashSet<T>`.
pub(super) fn write_borrowed_lazy_const_set(emitter: &mut ExprEmitter<'_, '_>, def_id: DefId) {
    emitter.writer.write("(*__faber_const_");
    emitter.writer.write(emitter.codegen.resolve_def(def_id));
    emitter.writer.write(")");
}

/// Wrap a postfix receiver when its emit can end in `as T` or is a binary
/// whose parens `generate_expr_unwrapped` would drop. Rust method/field/index
/// bind tighter than `as` and `/`. Suffix adapters (`.to_string()`,
/// method/field/index) must go through this helper so the wrap lives in
/// one place.
pub(super) fn generate_postfix_receiver(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    // Field receivers are places: `a.data.get(i)` must borrow `data`, not
    // clone the whole carrier before the element load.
    if let HirExpressionKind::Field(obj, field) = &expr.kind {
        if try_generate_static_field_read(emitter, expr, obj, *field, false) {
            return Ok(());
        }
        if postfix_receiver_needs_as_parens(emitter, expr) {
            emitter.writer.write("(");
            generate_field_expr_with_emitter(emitter, obj, *field, false, expr.id, expr.ty)?;
            emitter.writer.write(")");
            return Ok(());
        }
        return generate_field_expr_with_emitter(emitter, obj, *field, false, expr.id, expr.ty);
    }
    if postfix_receiver_needs_as_parens(emitter, expr) {
        emitter.writer.write("(");
        generate_expr_unwrapped(emitter, expr)?;
        emitter.writer.write(")");
        return Ok(());
    }
    generate_expr_unwrapped(emitter, expr)
}

/// A static (`generis`) field read through its type name (`Tab.Z`) is the
/// associated const the declaration emits (`Tab::Z`), not a field load on a
/// value. The object is a `Path` to the genus itself: its type is
/// `Struct(that same def)`, which a local binding of the type never is (its
/// def is the binding's), and the active receiver (`self`) is excluded.
/// Typecheck admits only `generis` fields through the type name, so every
/// such read is a static read.
///
/// The const's Rust storage is borrowed for `textus`, `octeti` and list types
/// (`&'static str`, `&'static [T]`); an owned value use adapts it like any
/// other const, a receiver use keeps the place.
fn try_generate_static_field_read(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    object: &HirExpression,
    field: Symbol,
    owned: bool,
) -> bool {
    let HirExpressionKind::Path(type_def) = &object.kind else {
        return false;
    };
    let names_type = object.ty.is_some_and(
        |ty| matches!(type_from_id(ty, emitter.types), Type::Struct(def) if def == *type_def),
    );
    if !names_type {
        return false;
    }
    if emitter.codegen.self_alias_matches(*type_def) {
        // `ego` names the receiver: an instance member through it is a field
        // load (`self.field`), but a `const` member is the type-level
        // associated const the declaration emits (`Tab::FIELD`). A miss in the
        // heritage graph keeps the receiver load.
        let is_const_member = emitter
            .codegen
            .heritage()
            .struct_item(*type_def)
            .is_some_and(|strukt| {
                strukt
                    .fields
                    .iter()
                    .any(|member| member.name == field && member.is_static())
            });
        if !is_const_member {
            return false;
        }
    }
    emitter
        .writer
        .write(&emitter.codegen.rust_type_path_for_def(*type_def));
    emitter.writer.write("::");
    // Mirrors the declaration's associated const name (`decl.rs`).
    emitter
        .writer
        .write(&emitter.codegen.resolve_symbol(field).to_ascii_uppercase());
    if owned && !emitter.policy.in_const_item {
        match expr.ty.map(|ty| type_from_id(ty, emitter.types)) {
            Some(Type::Primitive(Primitive::String)) => emitter.writer.write(".to_string()"),
            Some(Type::Primitive(Primitive::Bytes) | Type::Array(_)) => {
                write_const_list_owned_suffix(emitter, expr.ty);
            }
            _ => {}
        }
    }
    true
}

fn postfix_receiver_needs_as_parens(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    match &expr.kind {
        // SCR-09P-03: only operator- or block-shaped emissions need the
        // wrap; call-shaped binaries (`checked_add(..).expect(..)`) are
        // postfix-safe bare. Verte primitive `as` already self-wraps;
        // wrapping every Verte here also parens typed-literal temps.
        HirExpressionKind::Binary(..) | HirExpressionKind::Unary(..) => matches!(
            self::ops::expr_emission_shape(expr, emitter.types, emitter.codegen),
            self::ops::ExprEmissionShape::Operator(_) | self::ops::ExprEmissionShape::Block
        ),
        HirExpressionKind::Conversion { .. } | HirExpressionKind::If { .. } => true,
        HirExpressionKind::MethodCall(_, method, ..) => {
            rust_as_method_name(emitter.codegen.resolve_symbol(*method))
        }
        HirExpressionKind::Field(_, field) => {
            rust_as_method_name(emitter.codegen.resolve_symbol(*field))
        }
        _ => false,
    }
}

/// True when `expr` is a `Path` binding whose Rust storage is Option-shaped
/// but whose use-site HIR type is its non-null core — the codegen signature
/// of a null-check / positive `is_some()`-narrowed use (ER-6). Storage is
/// read from the codegen binding facts (declared type / optional-param set),
/// not from `expr.ty`, which carries the narrowed type at the use site.
pub(crate) fn expr_requires_narrowed_option_unwrap(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    expr: &HirExpression,
) -> bool {
    let HirExpressionKind::Path(def_id) = &expr.kind else {
        return false;
    };
    let use_site_is_non_option = expr
        .ty
        .is_some_and(|ty| !type_id_is_option(types.peel_access_marker(ty).1, types));
    if !use_site_is_non_option {
        return false;
    }
    narrowed_option_storage_for(codegen, types, *def_id)
}

/// Emitter-facing wrapper for [`expr_requires_narrowed_option_unwrap`].
pub(super) fn narrowed_use_requires_option_unwrap(
    emitter: &ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> bool {
    expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, expr)
}

/// True when the binding's own declared type is an `Option` (`T ∪ nihil`), as
/// opposed to a payload-typed binding that only stores an Option (a bare
/// `optional` parameter).
pub(super) fn binding_declared_option(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    def_id: DefId,
) -> bool {
    codegen.binding_type(def_id).is_some_and(|ty| {
        let (_, payload) = types.peel_access_marker(ty);
        type_id_is_option(payload, types)
    })
}

pub(super) fn narrowed_option_storage_for(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    def_id: DefId,
) -> bool {
    // The optional-param registry can carry DefIds from a sibling analysis
    // (imported namespace params use the provider's id space); a non-param
    // binding hitting that set is a cross-analysis collision, not Option
    // storage (SCR-09M-d member 188: loop binders unwrapped as `String.unwrap`).
    (codegen.binding_is_parameter(def_id) && codegen.binding_stores_option(def_id))
        || binding_declared_option(codegen, types, def_id)
}

/// True when `def_id` stores `Option<&T>` / `Option<&mut T>` rather than
/// `Option<T>` / `&Option<T>` / `&mut Option<T>`.
pub(super) fn stores_optional_reference(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    def_id: DefId,
) -> bool {
    if ref_cursor::is_optional_ref_local(codegen, types, def_id) {
        return true;
    }
    let Some(ty) = codegen.binding_type(def_id) else {
        return false;
    };
    let (marker, payload) = types.peel_access_marker(ty);
    if codegen.binding_stores_option(def_id)
        && !binding_declared_option(codegen, types, def_id)
        && matches!(
            marker,
            Some(radix_types::AccessMarker::Ref | radix_types::AccessMarker::Mut)
        )
    {
        return true;
    }
    codegen.param_is_inferred_borrow(def_id, ty) && optional_value_type(payload, types).is_some()
}

/// True when a narrowed `Path` reads a member from a primitive-union binding
/// whose Rust storage is the dynamic `Valor` carrier. `use_site_ty` must be a
/// member of the declared union; nominal unions and non-union storage remain
/// on their existing emission paths.
pub(super) fn narrowed_union_storage_for(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    def_id: DefId,
    use_site_ty: TypeId,
) -> bool {
    let Some(storage_ty) = codegen.binding_type(def_id) else {
        return false;
    };
    let (_, payload) = types.peel_access_marker(storage_ty);
    if !type_id_is_dynamic_value(payload, types) {
        return false;
    }
    let Type::Union(members) = type_from_id(payload, types) else {
        return false;
    };
    members
        .iter()
        .any(|member| types.equals(*member, use_site_ty))
}

/// Extract a narrowed primitive-union member from its `Valor` storage using
/// the same checked outcome as an ordinary `valor ↦ T` conversion.
pub(super) fn generate_narrowed_union_member_extract(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    member_ty: TypeId,
) -> Result<(), CodegenError> {
    let rust_ty = type_to_rust(emitter.codegen, member_ty, emitter.types);
    value_conversion::generate_from_value_extract(
        emitter,
        expr,
        &rust_ty,
        "narrowed union member extraction failed",
        None,
        None,
    )
}

/// Write the unwrap suffix for a null-check-narrowed Option-storing binding.
/// Owned (`Option<T>`) and shared-borrow (`de`, `Option<&T>` / `&Option<T>`)
/// storage unwrap via `.clone().unwrap()` (`&T` is `Copy`); mutable-borrow
/// (`in`, `Option<&mut T>` / `&mut Option<T>`) storage has no `Clone` bound,
/// so the narrowed value must stay a `&mut T` reborrow via
/// `.as_deref_mut().unwrap()` instead of an owned clone (CG2-R06, Rust
/// E0599). The reborrow mirrors the crate's existing mutating-receiver idiom
/// (`generate_narrowed_use_mut`: `.as_mut().unwrap()`).
pub(super) fn write_narrowed_option_unwrap_suffix(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    def_id: DefId,
    writer: &mut CodeWriter,
) {
    if binding_stores_option_in_mut_position(codegen, types, def_id) {
        writer.write(".as_deref_mut().unwrap()");
    } else {
        writer.write(".clone().unwrap()");
    }
}

/// Write the borrowed unwrap suffix for a null-check-narrowed Option-storing
/// binding used as a view receiver without cloning a temporary.
/// - `Option<&T>` copies the reference via `.unwrap()`, preserving the
///   referent's lifetime across returns (unlike `.as_deref()`, which borrows
///   the local `Option` slot and fails E0515 in return position).
/// - `Option<&mut T>` borrows via `.as_deref().unwrap()` without moving the
///   mutable parameter.
/// - `Option<T>`, `&Option<T>`, and `&mut Option<T>` borrow in place via
///   `.as_ref().unwrap()`.
pub(super) fn write_narrowed_option_borrowed_unwrap_suffix(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    def_id: DefId,
    writer: &mut CodeWriter,
) {
    if stores_optional_reference(codegen, types, def_id) {
        if binding_stores_option_in_mut_position(codegen, types, def_id) {
            writer.write(".as_deref().unwrap()");
        } else {
            writer.write(".unwrap()");
        }
    } else {
        writer.write(".as_ref().unwrap()");
    }
}

/// True when a null-check-narrowed binding's Rust storage is an `Option` in
/// `&mut` position: optional `in` params (`Option<&mut T>`, `sponte`) and
/// nullable-type `in` params (`&mut Option<T>`, non-`sponte`, declared
/// `Option<T>`). Both have no `Clone` bound on the reborrowed inner value, so
/// the narrowed value must stay a `&mut T` reborrow via `.as_deref_mut()`
/// instead of an owned clone (CG2-R06, Rust E0599).
pub(super) fn binding_stores_option_in_mut_position(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    def_id: DefId,
) -> bool {
    if codegen.binding_param_mode(def_id) != Some(HirParamMode::Mut) {
        return false;
    }
    codegen.binding_stores_option(def_id)
        || codegen
            .binding_type(def_id)
            .is_some_and(|ty| matches!(type_from_id(ty, types), Type::Option(_)))
}

/// True when a narrowed Option-storing binding emits through the deref-parens
/// branch (`(*x<suffix>)`): the unwrap suffix yields a reference that must be
/// deref'd to a `T` place. Fires for optional `de`/`in` params
/// (`Option<&T>` / `Option<&mut T>`) and for nullable-type `in` params
/// (`&mut Option<T>`); optional read-only locals also carry `Option<&T>`.
/// The nullable-type `de` shape (`&Option<T>`) keeps the
/// owned `(*x).clone().unwrap()` fall-through.
pub(super) fn deref_parens_narrowed_borrow(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    def_id: DefId,
) -> bool {
    if ref_cursor::is_optional_ref_local(codegen, types, def_id) {
        return true;
    }
    if !codegen.binding_is_borrowed_param(def_id) {
        return false;
    }
    if binding_stores_option_in_mut_position(codegen, types, def_id) {
        return true;
    }
    if let Some(ty) = codegen.binding_type(def_id) {
        let (marker, payload) = types.peel_access_marker(ty);
        if marker == Some(radix_types::AccessMarker::Ref)
            && matches!(type_from_id(payload, types), Type::Option(_))
        {
            // A nullable shared parameter is `&Option<T>`; its narrowed value
            // is owned after `clone().unwrap()` and must not receive another
            // dereference. Sponte `de` storage is `Option<&T>` and still needs
            // the outer dereference, handled by the fallback below.
            return false;
        }
    }
    codegen.binding_stores_option(def_id)
}

/// Generate one Rust expression from typed HIR.
///
/// The three context booleans are part of the backend contract, not formatting
/// preferences. They are threaded through every nested expression so callees can
/// decide whether `?`, entrypoint-compatible failure behavior, or catch-local
/// suppression applies at the exact point where Rust syntax is emitted.
///
/// TARGET: Rust-specific `?` operator for error propagation.
/// EDGE: unsupported structured handler HIR and HIR error sentinels return
/// diagnostics instead of best-effort Rust.
/// # Errors
pub fn generate_expr(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
    writer: &mut CodeWriter,
    in_failable_fn: bool,
    in_entry: bool,
    suppress_error_propagation: bool,
) -> Result<(), CodegenError> {
    let mut emitter = ExprEmitter::new(
        codegen,
        types,
        writer,
        ExprEmitPolicy::new(in_failable_fn, in_entry, suppress_error_propagation),
    );
    generate_expr_with_emitter(&mut emitter, expr)
}

/// Emit an expression inside a Rust `const` item.
///
/// Lists become `&[…]` borrows and string literals stay `&str`. Heap
/// construction (`vec![]`, `.to_string()`) is rejected by rustc in this
/// position.
///
/// # Errors
///
/// Returns [`CodegenError`] when a target gap, unsupported lowering
/// combination, or internal pipeline violation is discovered during emission.
pub fn generate_const_item_expr(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut emitter = ExprEmitter::new(
        codegen,
        types,
        writer,
        ExprEmitPolicy::new(false, false, false).with_const_item(true),
    );
    generate_expr_with_emitter(&mut emitter, expr)
}

/// Emit the whole value of a non-failable, non-entry function body.
pub(crate) fn generate_fn_tail_expr(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
    writer: &mut CodeWriter,
    async_materialization: bool,
) -> Result<(), CodegenError> {
    let mut emitter = ExprEmitter::new(
        codegen,
        types,
        writer,
        ExprEmitPolicy::new(false, false, false)
            .with_async_materialization(async_materialization)
            .with_fn_tail_expr(expr.id),
    );
    generate_expr_with_emitter(&mut emitter, expr)
}

pub(crate) fn generate_expr_with_async_materialization(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
    writer: &mut CodeWriter,
    in_failable_fn: bool,
    in_entry: bool,
    suppress_error_propagation: bool,
    async_materialization: bool,
) -> Result<(), CodegenError> {
    let mut emitter = ExprEmitter::new(
        codegen,
        types,
        writer,
        ExprEmitPolicy::new(in_failable_fn, in_entry, suppress_error_propagation)
            .with_async_materialization(async_materialization),
    );
    generate_expr_with_emitter(&mut emitter, expr)
}

pub(super) fn generate_value_extract_option_from_binding(
    codegen: &RustCodegen<'_>,
    target: TypeId,
    binding: &str,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
) -> Result<(), CodegenError> {
    let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
    match type_from_id(target, types) {
        Type::Struct(def_id) => value_conversion::write_value_struct_extract_from_binding(
            &mut emitter,
            def_id,
            target,
            binding,
        ),
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
            let Some(precision) =
                instant_precision::runtime_instant_precision(&type_from_id(target, types))
            else {
                return Err(CodegenError {
                    message: "instans receive payload missing runtime precision".to_owned(),
                    args: Vec::new(),
                });
            };
            emitter.writer.write("faber::Instans::try_from_valor(");
            emitter.writer.write(binding);
            emitter.writer.write(", ");
            emitter.writer.write(precision);
            emitter.writer.write(")");
            Ok(())
        }
        _ => {
            let payload_ty = type_to_rust(codegen, target, types);
            emitter.writer.write("<");
            emitter.writer.write(&payload_ty);
            emitter.writer.write(" as faber::FromValor>::from_valor(");
            emitter.writer.write(binding);
            emitter.writer.write(")");
            Ok(())
        }
    }
}

fn generate_optional_type_check_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    payload_ty: TypeId,
    target_ty: TypeId,
    positive: bool,
) -> Result<bool, CodegenError> {
    let payload = type_from_id(payload_ty, emitter.types);
    let (target_includes_none, payload_target_ty) =
        match optional_value_type(target_ty, emitter.types) {
            Some(inner) => (true, inner),
            None => (false, target_ty),
        };

    if let Some(matches_payload) =
        optional_payload_matches_target(payload_ty, payload_target_ty, emitter.types)
    {
        if matches_payload {
            if target_includes_none {
                write_evaluated_type_test_constant(emitter, expr, positive)?;
            } else {
                if !positive {
                    emitter.writer.write("!");
                }
                emitter.writer.write("matches!(&(");
                emitter.expr(expr)?;
                emitter.writer.write("), Some(_))");
            }
        } else if target_includes_none {
            if !positive {
                emitter.writer.write("!");
            }
            emitter.writer.write("matches!(&(");
            emitter.expr(expr)?;
            emitter.writer.write("), None)");
        } else {
            write_evaluated_type_test_constant(emitter, expr, !positive)?;
        }
        return Ok(true);
    }

    // Optional dynamic value and nominal-union payloads still need their live
    // tag checked, but the Option layer must be tested first. Nullable unions
    // and explicit Option types share this Rust storage shape.
    if type_id_is_dynamic_value(payload_ty, emitter.types)
        || type_id_is_value(payload_ty, emitter.types)
    {
        let tags = match union_type_check_members(payload_target_ty, emitter.types) {
            Some(members) => {
                let mut tags: Vec<(&'static str, bool)> = Vec::new();
                for member in members {
                    let has_payload = !matches!(
                        type_from_id(member, emitter.types),
                        Type::Primitive(Primitive::None)
                    );
                    let Some(member_tags) = value_tag_variants(member, emitter.types) else {
                        return Err(CodegenError::not_yet(
                            "`est` union target contains an unsupported Valor variant".to_owned(),
                            Vec::new(),
                        ));
                    };
                    for tag in member_tags {
                        if !tags.iter().any(|(existing, _)| *existing == tag) {
                            tags.push((tag, has_payload));
                        }
                    }
                }
                tags
            }
            None => {
                let has_payload = !matches!(
                    type_from_id(payload_target_ty, emitter.types),
                    Type::Primitive(Primitive::None)
                );
                value_tag_variants(payload_target_ty, emitter.types)
                    .unwrap_or_default()
                    .into_iter()
                    .map(|tag| (tag, has_payload))
                    .collect()
            }
        };
        if tags.is_empty() && !target_includes_none {
            write_evaluated_type_test_constant(emitter, expr, !positive)?;
            return Ok(true);
        }
        if !positive {
            emitter.writer.write("!");
        }
        emitter.writer.write("matches!(&(");
        emitter.expr(expr)?;
        emitter.writer.write("), ");
        let mut wrote_any = false;
        if target_includes_none {
            emitter.writer.write("None");
            wrote_any = true;
        }
        for (tag, has_payload) in &tags {
            if wrote_any {
                emitter.writer.write(" | ");
            }
            emitter.writer.write("Some(faber::Valor::");
            emitter.writer.write(tag);
            if *has_payload {
                emitter.writer.write("(_)");
            }
            emitter.writer.write(")");
            wrote_any = true;
        }
        emitter.writer.write(")");
        return Ok(true);
    }

    if let Type::Union(source_members) = &payload
        && crate::heritage::union_is_nominal(source_members, emitter.types)
    {
        let targets = union_type_check_members(payload_target_ty, emitter.types)
            .unwrap_or_else(|| vec![payload_target_ty]);
        let matching_members = source_members
            .iter()
            .filter(|member| {
                targets
                    .iter()
                    .any(|target| emitter.types.equals(**member, *target))
            })
            .copied()
            .collect::<Vec<_>>();
        if matching_members.is_empty() && !target_includes_none {
            write_evaluated_type_test_constant(emitter, expr, !positive)?;
            return Ok(true);
        }
        let wrapper = emitter
            .codegen
            .union_wrapper_name_for(source_members, emitter.types);
        if !positive {
            emitter.writer.write("!");
        }
        emitter.writer.write("matches!(&(");
        emitter.expr(expr)?;
        emitter.writer.write("), ");
        let mut wrote_any = false;
        if target_includes_none {
            emitter.writer.write("None");
            wrote_any = true;
        }
        for member in &matching_members {
            if wrote_any {
                emitter.writer.write(" | ");
            }
            emitter.writer.write("Some(");
            emitter.writer.write(&wrapper);
            emitter.writer.write("::");
            emitter
                .writer
                .write(&crate::heritage::union_member_variant_name(
                    emitter.codegen,
                    source_members,
                    *member,
                    emitter.types,
                ));
            emitter.writer.write("(_))");
            wrote_any = true;
        }
        emitter.writer.write(")");
        return Ok(true);
    }

    // Leave uncommon, non-native carriers to the established type-test
    // lowering rather than guessing a representation here.
    Ok(false)
}

fn optional_payload_matches_target(
    payload_ty: TypeId,
    target_ty: TypeId,
    types: &TypeTable,
) -> Option<bool> {
    if let Type::Union(members) = type_from_id(target_ty, types) {
        let mut has_unknown = false;
        for member in members {
            match optional_payload_matches_target(payload_ty, member, types) {
                Some(true) => return Some(true),
                Some(false) => {}
                None => has_unknown = true,
            }
        }
        return (!has_unknown).then_some(false);
    }

    let payload = type_from_id(payload_ty, types);
    let target = type_from_id(target_ty, types);
    if matches!(
        &target,
        Type::Primitive(Primitive::Value | Primitive::Unknown)
    ) {
        return Some(true);
    }
    if payload == target {
        return Some(true);
    }
    if matches!(
        payload,
        Type::Primitive(Primitive::Value | Primitive::Unknown) | Type::Union(_)
    ) {
        return None;
    }
    if is_number_test_type(&payload) && is_number_test_type(&target) {
        return Some(true);
    }
    if is_float_test_type(&payload) && is_float_test_type(&target) {
        return Some(true);
    }
    if matches!(payload, Type::Primitive(_)) && matches!(target, Type::Primitive(_)) {
        return Some(false);
    }
    None
}

fn is_number_test_type(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _)
    )
}

fn is_float_test_type(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
    )
}

fn write_evaluated_type_test_constant(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    value: bool,
) -> Result<(), CodegenError> {
    emitter.writer.write("{ let _evaluated = &");
    emitter.expr(expr)?;
    emitter.writer.write("; ");
    emitter.writer.write(if value { "true" } else { "false" });
    emitter.writer.write(" }");
    Ok(())
}

fn generate_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Assign(target, value) = &expr.kind
        && matches!(target.kind, HirExpressionKind::Path(_))
        && let Some(ty) = target.ty
        && exact_int::integer_width(target, emitter.types).is_some_and(|width| {
            width
                .int_bit_width()
                .is_some_and(|bits| bits == 256 || bits == 512)
        })
    {
        emitter.wide_local_path(target)?;
        emitter.writer.write(" = ");
        if let HirExpressionKind::Conversion {
            source,
            target: HirConversionTarget::Type(store_ty),
            implicit: Some(site),
            route: None,
            ..
        } = &value.kind
            && *store_ty == ty
        {
            return exact_int::generate_implicit_store(emitter, source, ty, site);
        }
        let site = radix_hir::HirStoreSite {
            kind: radix_hir::HirStoreKind::Assignment,
            slot: None,
            inferred_from: None,
            inferred_text: None,
        };
        return exact_int::generate_implicit_store(emitter, value, ty, &site);
    }
    if let Some(width) =
        exact_int::integer_width(expr, emitter.types).filter(|width| width.is_over_128_int())
        && !(matches!(expr.kind, HirExpressionKind::Binary(op, ..) if exact_int::binary_is_exact(emitter, op, expr.ty)))
    {
        return Err(exact_int::wide_precision_error(width));
    }
    generate_expr_with_emitter_inner(emitter, expr)
}

pub(crate) fn write_indexed_list_alias(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
) -> Result<(), CodegenError> {
    let Some(projection) = emitter.codegen.indexed_list_alias(def_id) else {
        return Err(CodegenError::not_yet(
            "missing planned indexed list alias",
            vec![],
        ));
    };
    let name = emitter.codegen.temp_name('w', def_id.0);
    emitter.expr_overrides.push((projection.index.id, name));
    emitter.writer.write("(*(");
    let result = write_alias_place_borrow(emitter, &projection.init, false);
    emitter.writer.write("))");
    emitter.expr_overrides.pop();
    result
}

fn generate_expr_with_emitter_inner(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    if let Some((_, replacement)) = emitter.expr_overrides.iter().find(|(id, _)| *id == expr.id) {
        emitter.writer.write(replacement);
        return Ok(());
    }
    if register_lift::try_generate_register_lift(emitter, expr)? {
        return Ok(());
    }
    if let HirExpressionKind::MethodCall(receiver, method, type_args, args, conversion) = &expr.kind
        && (!emitter.codegen.shape_call_relations(expr.id).is_empty()
            || !emitter.codegen.shape_call_size_bindings(expr.id).is_empty())
    {
        return generate_method_call_expr(
            emitter,
            expr.id,
            receiver,
            *method,
            type_args,
            args,
            *conversion,
            false,
            expr.ty,
        );
    }

    match &expr.kind {
        HirExpressionKind::PointConstruct { .. } | HirExpressionKind::SpaceSpecialize { .. } => {
            return Err(radix_codegen_shared::space_loop_unsupported(
                radix_target::Target::HirRust,
            ));
        }
        // inf-wn: the bounded operand keeps its own type; widen it exactly.
        HirExpressionKind::Widen { operand, .. } => big_integer_int::write_owned(emitter, operand)?,
        HirExpressionKind::Path(def_id) => {
            if emitter.codegen.indexed_list_alias(*def_id).is_some() {
                return write_indexed_list_alias(emitter, *def_id);
            }
            // A path emitted here needs the original binding; an active
            // null-check rebinding of it cannot serve this use.
            narrow_shadow::note_violation(emitter.codegen, *def_id, expr);
            let callee = emitter.codegen.take_callee_position();
            // A refined member still lives inside its callable union wrapper.
            // Borrow the wrapper and clone the member so repeated reads work.
            if let Some(use_ty) = expr.ty
                && let Some(storage) = emitter.codegen.binding_type(*def_id)
                && let Type::Union(members) = type_from_id(storage, emitter.types)
                && members
                    .iter()
                    .any(|member| crate::types::type_is_function_value(*member, emitter.types))
                && let Some(member) = members
                    .iter()
                    .find(|member| emitter.types.equals(**member, use_ty))
            {
                let wrapper = emitter
                    .codegen
                    .union_wrapper_name_for(&members, emitter.types);
                let variant = crate::heritage::union_member_variant_name(
                    emitter.codegen,
                    &members,
                    *member,
                    emitter.types,
                );
                emitter.writer.write("(match &");
                emitter.writer.write(emitter.codegen.resolve_def(*def_id));
                emitter.writer.write(" { ");
                emitter.writer.write(&wrapper);
                emitter.writer.write("::");
                emitter.writer.write(&variant);
                emitter.writer.write(
                    "(value) => value.clone(), _ => panic!(\"narrowed union member mismatch\") })",
                );
                return Ok(());
            }
            if write_shared_or_function_value_path(emitter, *def_id, expr, callee) {
                return Ok(());
            }
            if let Some(size_value) = emitter
                .codegen
                .const_generic_size_value_name(*def_id, emitter.types)
            {
                emitter.writer.write(&format!(
                    "i64::try_from({size_value}).expect(\"size fits the int carrier\")"
                ));
                return Ok(());
            }
            if emitter
                .codegen
                .live_tuus_cursor_payload(*def_id)
                .or_else(|| {
                    emitter
                        .codegen
                        .live_tuus_cursor_payload_by_generated_name(*def_id)
                })
                .is_some()
            {
                return Err(CodegenError::not_yet("live tuus cursor values cannot be used as expressions yet; use `itera ex` for lazy iteration"
                            .to_owned(), Vec::new()));
            }
            if emitter.codegen.self_alias_matches(*def_id) {
                emitter.writer.write("self");
            } else if let Some(variant) = emitter.codegen.variant_info(*def_id) {
                emitter
                    .writer
                    .write(&emitter.codegen.rust_type_path_for_def(variant.enum_def));
                emitter.writer.write("::");
                emitter.writer.write(emitter.codegen.resolve_def(*def_id));
            } else {
                // An ordinary place alias is semantically the same storage as
                // its root. Read through the root rather than keeping a Rust
                // `&mut` alias carrier live beyond a nested mut-mut reborrow.
                let emitted_def = emitter.codegen.emitted_binding_def(*def_id);
                let read_def_id = if emitted_def == *def_id {
                    emitter
                        .codegen
                        .local_alias_read_root(*def_id)
                        .unwrap_or(*def_id)
                } else {
                    emitted_def
                };
                // de/in params are Rust borrows; Faber paths still read/write the
                // payload, so emit an explicit deref at use and assign sites.
                // SCR-07: the plan decides the carrier form when attached; the
                // binding-fact query remains only as the unplanned fallback.
                let borrowed = match planned_borrowed_use_at(emitter.codegen, expr.id)? {
                    Some(planned) => planned,
                    None => {
                        emitter.codegen.binding_is_borrowed_param(read_def_id)
                            && !emitter.codegen.binding_stores_option(read_def_id)
                    }
                };
                if emitter.codegen.const_item_is_lazy(read_def_id) {
                    // `LazyLock` statics deref to the value; clone materializes
                    // it for value positions without changing read positions.
                    // The hygiene prefix keeps parameter shadowing legal
                    // (E0530). When shared collection handles are active, set
                    // statics store a plain `Sync` `HashSet` and wrap on read.
                    let wrap_shared_set = emitter.codegen.uses_shared_collection_handles()
                        && !emitter.policy.in_const_item
                        && expr.ty.is_some_and(|ty| {
                            let (_, payload) = emitter.types.peel_access_marker(ty);
                            matches!(type_from_id(payload, emitter.types), Type::Set(_))
                        });
                    if wrap_shared_set {
                        emitter
                            .writer
                            .write("std::rc::Rc::new(std::cell::RefCell::new(");
                    } else {
                        emitter.writer.write("(");
                    }
                    emitter.writer.write("__faber_const_");
                    emitter
                        .writer
                        .write(emitter.codegen.resolve_def(read_def_id));
                    emitter.writer.write(".clone()");
                    if wrap_shared_set {
                        emitter.writer.write("))");
                    } else {
                        emitter.writer.write(")");
                    }
                } else {
                    if borrowed {
                        emitter.writer.write("(*");
                    }
                    emitter
                        .writer
                        .write(emitter.codegen.resolve_def(read_def_id));
                    if borrowed {
                        emitter.writer.write(")");
                    }
                    if use_site_ownership(emitter, expr) == UseSiteOwnership::BorrowedConstList {
                        write_const_list_owned_suffix(emitter, expr.ty);
                    }
                }
            }
        }
        HirExpressionKind::Literal(HirLiteral::Bytes(sym)) if emitter.policy.in_const_item => {
            literal::generate_bytes_const_slice(emitter.codegen, *sym, emitter.writer)?;
        }
        HirExpressionKind::Literal(lit) => {
            generate_literal_with_type(
                emitter.codegen,
                lit,
                expr.ty,
                Some(emitter.types),
                emitter.writer,
            )?;
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            // SCR-09P-03: value position never needs the outer parens —
            // operator contexts parenthesize through `emit_operator_operand`.
            generate_binary_expr_with_emitter(
                emitter,
                *op,
                lhs,
                rhs,
                expr.ty,
                false,
                emitter.codegen.word_route(expr.id),
            )?;
        }
        HirExpressionKind::Unary(op, operand) => {
            generate_unary_expr_with_emitter(emitter, *op, operand, expr.ty, false)?;
        }
        HirExpressionKind::Call(callee, type_args, args, conversion) => {
            generate_call_expr(
                emitter,
                expr.id,
                callee,
                type_args,
                args,
                *conversion,
                expr.ty,
            )?;
        }
        HirExpressionKind::MethodCall(receiver, _, _, args, _)
            if args.len() == 1
                && matches!(&expr.kind, HirExpressionKind::MethodCall(_, method, ..)
                    if crate::ordering::is_ordering_bound_call(emitter.codegen, emitter.types, receiver, *method)) =>
        {
            // D1.4: a call through the ordering bound goes through the
            // generated `FaberOrd` carrier, which built-ins also implement.
            write_contract_compare(emitter, receiver, &args[0].expr)?;
        }
        HirExpressionKind::MethodCall(receiver, method, _, args, _)
            if big_integer_int::method_kind(
                emitter,
                receiver,
                emitter.codegen.resolve_symbol(*method),
                args,
                expr.ty,
            )
            .is_some() =>
        {
            let name = emitter.codegen.resolve_symbol(*method);
            if let Some(kind) = big_integer_int::method_kind(emitter, receiver, name, args, expr.ty)
            {
                big_integer_int::generate_method(emitter, kind, receiver, args)?;
            }
        }
        HirExpressionKind::MethodCall(receiver, method, _, args, _)
            if exact_int::exact_method(
                emitter,
                receiver,
                emitter.codegen.resolve_symbol(*method),
                args,
                expr.ty,
            )
            .is_some() =>
        {
            let name = emitter.codegen.resolve_symbol(*method);
            if let Some(kind) = exact_int::exact_method(emitter, receiver, name, args, expr.ty) {
                exact_int::generate_exact_method(
                    emitter,
                    kind,
                    receiver,
                    args,
                    expr.ty,
                    name == "__faber_glyph_power:direct",
                )?;
            }
        }
        HirExpressionKind::MethodCall(receiver, method, type_args, args, conversion) => {
            generate_method_call_expr(
                emitter,
                expr.id,
                receiver,
                *method,
                type_args,
                args,
                *conversion,
                false,
                expr.ty,
            )?;
        }
        HirExpressionKind::Field(obj, field) => {
            if !try_generate_static_field_read(emitter, expr, obj, *field, true) {
                generate_field_expr_with_emitter(emitter, obj, *field, true, expr.id, expr.ty)?;
            }
        }
        HirExpressionKind::Index(obj, idx) => {
            generate_index_expr_with_emitter(emitter, obj, idx, expr.ty)?;
        }
        HirExpressionKind::OptionalChain(object, chain) => {
            generate_optional_chain_expr_with_emitter(emitter, object, chain)?;
        }
        HirExpressionKind::NonNull(object, chain) => {
            generate_non_null_expr_with_emitter(emitter, object, chain)?;
        }
        HirExpressionKind::Block(block) => {
            generate_block_with_emitter(emitter, block)?;
        }
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch,
            else_block,
        } => {
            generate_if_expr_with_emitter(
                emitter,
                cond,
                then_block,
                then_catch.as_deref(),
                else_block.as_ref(),
                expr.ty,
            )?;
        }
        HirExpressionKind::Handled { body, catch } => {
            if !try_generate_handled_loop_expr_with_emitter(emitter, body, catch)?
                && !try_generate_handled_match_expr_with_emitter(emitter, body, catch, expr.ty)?
            {
                let fn_tail = emitter.policy.is_fn_tail_value(expr);
                generate_handled_expr_core(emitter, expr.ty, body, catch, false, fn_tail)?;
            }
        }
        HirExpressionKind::Trap(body) => {
            generate_trap_expr_with_emitter(emitter, expr.ty, body)?;
        }
        HirExpressionKind::CallDefault {
            body,
            default,
            err_ty,
        } => generate_call_default_expr_with_emitter(emitter, body, default, *err_ty, expr.ty)?,
        HirExpressionKind::Match {
            scrutinees, arms, ..
        } => {
            let fn_tail = emitter.policy.is_fn_tail_value(expr);
            generate_match_expr_with_emitter(emitter, scrutinees, arms, expr.ty, None, fn_tail)?;
        }
        HirExpressionKind::For { .. } => {
            let prev_carried = emitter.codegen.enter_carried_loop(expr.id);
            let result = generate_for_expr_with_emitter(emitter, expr, None);
            emitter.codegen.leave_carried_loop(prev_carried);
            result?;
        }
        HirExpressionKind::ForLockstep {
            sources,
            coordinates,
            bindings,
            guard_prelude_len,
            guard,
            filter,
            body,
            thread,
            ..
        } => {
            if thread.is_some() {
                return Err(control::threaded_lockstep());
            }
            let prev_carried = emitter.codegen.enter_carried_loop(expr.id);
            let guarded = radix_codegen_shared::for_guards::ForGuardView::new(
                body,
                *guard_prelude_len,
                guard.as_ref(),
                filter.as_deref(),
                expr.ty,
            );
            let result = generate_lockstep_for_expr_with_emitter(
                emitter,
                sources,
                coordinates,
                bindings,
                guarded,
                None,
            );
            emitter.codegen.leave_carried_loop(prev_carried);
            result?;
        }
        HirExpressionKind::ForFields { .. } => {
            // A concrete field walk is unrolled at typecheck; no emitter may
            // see one before that unrolling exists.
            return Err(CodegenError::not_yet(
                "concrete field walk (`itera` over a record or class subject) is not emitted"
                    .to_owned(),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "rust_concrete_field_walk_unsupported",
                )],
            ));
        }
        HirExpressionKind::MapFields {
            space_map: true, ..
        } => {
            return Err(CodegenError::not_yet(
                "space maps are not emitted".to_owned(),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "rust_space_map_unsupported_not_yet",
                )],
            ));
        }
        HirExpressionKind::MapFields { .. } => {
            // A concrete field map stays refused until its MIR lowering lands.
            return Err(CodegenError::not_yet(
                "field map over a record or class is not emitted".to_owned(),
                Vec::new(),
            ));
        }
        // NR-4 (nary-range-walk): the Cartesian range product emits as one
        // ordered construct — extents once in source order, then nested
        // lazy range walks, first range outermost (faithful to the NR-3 MIR
        // product; never the lockstep zip).
        HirExpressionKind::ForRange {
            ranges,
            bindings,
            body,
            ..
        } => {
            let prev_carried = emitter.codegen.enter_carried_loop(expr.id);
            let result =
                generate_range_product_for_expr_with_emitter(emitter, ranges, bindings, body);
            emitter.codegen.leave_carried_loop(prev_carried);
            result?;
        }
        HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } => {
            generate_range_value_with_emitter(emitter, start, end, step.as_deref(), *kind, expr.ty)?
        }
        HirExpressionKind::Assign(target, value) => {
            generate_assign_expr_with_emitter(emitter, target, value)?;
        }
        HirExpressionKind::ConversionAssign {
            target,
            source,
            recovery,
            params,
            ..
        } => {
            // `target ↤ source` — the destination type is the place's resolved
            // type recorded by typecheck; the value rides the `↦` conversion
            // emission (see `generate_conversio_assign_expr_with_emitter`).
            generate_conversion_assign_expr_with_emitter(
                emitter,
                expr.ty,
                target,
                source,
                recovery.as_deref(),
                params,
            )?;
        }

        HirExpressionKind::Array(elements) => {
            generate_array_expr(emitter, expr.id, expr.ty, elements, None)?;
        }
        HirExpressionKind::Empty => generate_vacua_expr(expr, emitter)?,
        HirExpressionKind::Struct(def_id, fields) => {
            generate_struct_expr(emitter, expr.id, expr.ty, *def_id, fields)?;
        }
        HirExpressionKind::Tuple(elements, type_args) => {
            // Explicit lowering type args (labeled iuncta construction) take
            // precedence; unprefixed tuples derive elements from their own
            // painted type.
            let elem_tys = match type_args {
                Some(args) => Some(args.clone()),
                None => tuple_element_types(expr, emitter.types),
            };
            generate_tuple_expr(emitter, elements, elem_tys.as_deref())?;
        }
        HirExpressionKind::FormatCall(template, args) => {
            generate_scriptum_expr_with_emitter(emitter, *template, args)?;
        }
        HirExpressionKind::Marked {
            marker: radix_hir::HirArgMarker::Copy,
            expr: inner,
        } => {
            let shared_duplicate = emitter
                .codegen
                .uses_shared_collection_handles()
                .then_some(())
                .and_then(|()| {
                    inner
                        .ty
                        .filter(|ty| type_contains_shared_collection(*ty, emitter.types))
                });
            if !matches!(inner.kind, HirExpressionKind::Literal(HirLiteral::Nil))
                && let Some(suffix) = inner.ty.and_then(|ty| {
                    let optional =
                        expr_may_already_produce_option(emitter.codegen, inner, emitter.types);
                    crate::class_state::copy_suffix(emitter.codegen, ty, optional, emitter.types)
                })
            {
                emitter.writer.write("(");
                emitter.expr_unwrapped(inner)?;
                emitter.writer.write(")");
                emitter.writer.write(&suffix);
            } else if let Some(ty) = shared_duplicate {
                // `copy` rebuilds every shared `map`/`set` layer in fresh
                // storage; a plain `.clone()` would share the inner handles.
                let (prefix, suffix) =
                    shared_collection_duplicate_parts(emitter.codegen, ty, emitter.types)?;
                emitter.writer.write(&prefix);
                emitter.expr_unwrapped(inner)?;
                emitter.writer.write(&suffix);
            } else if write_fixed_list_view_copy(emitter, inner)? {
                // A copy is an explicit owned boundary; it must not clone the slice handle.
            } else if expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, inner) {
                emitter.generate_narrowed_owned(inner)?;
            } else {
                emitter.expr_unwrapped(inner)?;
                if source_expr_is_tensor(emitter, inner) {
                    emitter.writer.write(".deep_copy()");
                } else {
                    emitter
                        .writer
                        .write(owned_clone_suffix(emitter.codegen, inner, emitter.types));
                }
            }
        }
        HirExpressionKind::Marked { marker, .. } => {
            return Err(CodegenError::not_yet(
                format!(
                    "value-side `{marker:?}` marker is only supported as `copy` on an assignment"
                ),
                Vec::new(),
            ));
        }
        HirExpressionKind::ReadLine => generate_read_all_expr_with_emitter(emitter),
        HirExpressionKind::Assert(cond, message) => {
            generate_assert_expr_with_emitter(emitter, cond, message.as_deref())?;
        }
        HirExpressionKind::Panic(value) => {
            generate_panic_expr_with_emitter(emitter, value)?;
        }
        HirExpressionKind::Throw(value) => {
            generate_throw_expr_with_emitter(emitter, value)?;
        }
        HirExpressionKind::Closure(params, ret, err_ty, body) => {
            let ret = ret.or_else(|| {
                let Type::Func(sig) = type_from_id(expr.ty?, emitter.types) else {
                    return None;
                };
                (emitter.types.is_ref_view(sig.ret) && emitter.types.is_bounded_buffer(sig.ret))
                    .then_some(sig.ret)
            });
            let pure = expr.ty.is_some_and(
                |ty| matches!(type_from_id(ty, emitter.types), Type::Func(sig) if sig.is_pure),
            );
            generate_closure_value_expr(emitter, params, ret, *err_ty, body, pure)?;
        }
        HirExpressionKind::LegacySuspend(_) => {
            // Error, not a refusal: retired legacy cede HIR must never reach codegen.
            return Err(CodegenError {
                message: "legacy context-dependent cede HIR is unsupported; source cede must lower to Yield and await forms must lower to distinct await operations".to_owned(),
                args: Vec::new(),
            });
        }
        HirExpressionKind::ReturnAwait(expr) => {
            generate_await_expr(emitter, expr)?;
        }
        HirExpressionKind::Await(expr) => {
            // An awaited value the program silences: dropped by name, not `let _ =`.
            emitter.writer.write("std::mem::drop(");
            generate_await_expr(emitter, expr)?;
            emitter.writer.write(")");
        }
        HirExpressionKind::Yield(expr) => {
            // In Rust codegen, sync generators are lazy state machines
            // (`faber::Gen`); `cede value` parks the item and suspends.
            if emitter.codegen.current_generator_yield_ty().is_some() {
                let yield_handle = emitter.codegen.scratch(Scratch::Yield);
                if emitter.codegen.current_async_stream_generator() {
                    let request = emitter.codegen.scratch(Scratch::Request);
                    emitter.writer.write(&format!(
                        "{{ let Some({request}) = {yield_handle}.next_request() else {{ return Ok(()); }}; {}(&{request}, Ok(Some(",
                        runtime_helper(&GEN_SEND_OR_DROP)
                    ));
                    emitter.expr(expr)?;
                    emitter.writer.write(&format!(
                        "))); if !{yield_handle}.wait_for_request() {{ return Ok(()); }} }}"
                    ));
                } else {
                    emitter.writer.write(&format!("{yield_handle}.put("));
                    generate_sync_yield_value(emitter, expr)?;
                    emitter.writer.write(").await");
                }
            } else {
                emitter.expr(expr)?;
            }
        }
        HirExpressionKind::Ascribe {
            source,
            target,
            entries,
        } => generate_ascription_expr(
            emitter,
            expr.id,
            source,
            ascription_emit_target(expr, *target, emitter.types),
            entries.as_deref(),
        )?,
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: HirConversionTarget::Type(target),
            implicit: Some(site),
            ..
        } if exact_int::decimal_store_applies(emitter, source, *target) => {
            exact_int::generate_decimal_store(emitter, source, *target, site)?;
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: HirConversionTarget::Type(target),
            implicit: Some(site),
            ..
        } if exact_int::store_applies(emitter, source, *target) => {
            exact_int::generate_implicit_store(emitter, source, *target, site)?;
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: HirConversionTarget::Type(target),
            implicit: Some(site),
            ..
        } if exact_int::float_store_applies(emitter, source, *target) => {
            exact_int::generate_float_store(emitter, source, *target, site)?;
        }
        HirExpressionKind::Conversion {
            route: Some(route),
            source,
            recovery,
            ..
        } => convert::generate_conversion_route_expr(
            emitter,
            source,
            route,
            recovery.as_deref(),
            expr,
        )?,
        HirExpressionKind::Conversion {
            route: None,
            source,
            target,
            params,
            recovery,
            ..
        } => generate_conversion_expr_with_emitter(
            emitter,
            source,
            target,
            params,
            recovery.as_deref(),
            expr.ty,
        )?,
        HirExpressionKind::Ref(kind, expr) => {
            generate_ref_expr_with_emitter(emitter, *kind, expr)?;
        }
        HirExpressionKind::Deref(expr) => {
            generate_deref_expr_with_emitter(emitter, expr)?;
        }
        HirExpressionKind::Route { route, opener } => {
            let route_lit = format!("{:?}", emitter.codegen.resolve_symbol(*route));
            let ad_opener_done = if let Some(opener) = opener {
                emitter.writer.write("{\n");
                emitter
                    .writer
                    .write("let mut sermo_opener: faber::Valor = ");
                if ad_opener_binding_needs_copy(emitter, opener) {
                    // D6.14: the opener crosses the conversation as a copy, so
                    // the caller keeps its collection binding.
                    emitter.writer.write("faber::Valor::from(");
                    emitter.expr_unwrapped(opener)?;
                    emitter.writer.write(".clone())");
                } else {
                    emitter.expr_as_type(opener, emitter.types.primitive(Primitive::Value))?;
                }
                emitter.writer.writeln(";");
                emitter
                    .writer
                    .writeln(&crate::frame_shim::rust_stream_open(&route_lit));
                emitter
                    .writer
                    .write(crate::frame_shim::rust_stream_set_opener_prefix());
                emitter.writer.writeln("sermo_opener);");
                emitter.writer.writeln(crate::frame_shim::RUST_STREAM_VAR);
                emitter.writer.write("}");
                true
            } else {
                false
            };
            if !ad_opener_done {
                emitter.writer.write("{\n");
                emitter
                    .writer
                    .writeln(&crate::frame_shim::rust_stream_open(&route_lit));
                emitter.writer.writeln(crate::frame_shim::RUST_STREAM_VAR);
                emitter.writer.write("}");
            }
        }
        HirExpressionKind::TypeCheck {
            positive, expr, ty, ..
        } => {
            // A type test against the null type is the null-presence probe
            // (DECISIONS D23.1): keep the nil-equality lowering — a constant
            // for a plain value, `is_none`/`is_some` for an option, a
            // `Valor::Nihil` comparison for a boxed value.
            if matches!(
                type_from_id(*ty, emitter.types),
                Type::Primitive(Primitive::None)
            ) {
                let shape = null_operand_shape(expr, emitter.types, emitter.codegen);
                generate_nil_shape_equality_with_emitter(emitter, shape, Some(expr), *positive)?;
                return Ok(());
            }
            if let Some(source_ty) = expr.ty
                && let Some(payload_ty) = optional_value_type(source_ty, emitter.types)
                && generate_optional_type_check_with_emitter(
                    emitter, expr, payload_ty, *ty, *positive,
                )?
            {
                return Ok(());
            }
            // `expr est <type>` on a nominal-union receiver narrows through
            // the sealed wrapper's variant tag (U2); every other receiver
            // lowers to a value variant tag check via matches!. The target
            // type must map to a value variant.
            if let Some(union_ty) = expr.ty
                && let Type::Union(source_members) = type_from_id(union_ty, emitter.types)
                && crate::heritage::union_is_nominal(&source_members, emitter.types)
            {
                let targets =
                    union_type_check_members(*ty, emitter.types).unwrap_or_else(|| vec![*ty]);
                if targets.iter().any(|target| {
                    matches!(
                        type_from_id(*target, emitter.types),
                        Type::Primitive(Primitive::Value | Primitive::Unknown)
                    )
                }) {
                    write_evaluated_type_test_constant(emitter, expr, *positive)?;
                    return Ok(());
                }
                let matching_members = source_members
                    .iter()
                    .filter(|member| {
                        targets
                            .iter()
                            .any(|target| emitter.types.equals(**member, *target))
                    })
                    .copied()
                    .collect::<Vec<_>>();
                if matching_members.is_empty() {
                    write_evaluated_type_test_constant(emitter, expr, !*positive)?;
                    return Ok(());
                }
                let wrapper = emitter
                    .codegen
                    .union_wrapper_name_for(&source_members, emitter.types);
                if !*positive {
                    emitter.writer.write("!");
                }
                emitter.writer.write("matches!(");
                emitter.expr(expr)?;
                emitter.writer.write(", ");
                for (index, member) in matching_members.iter().enumerate() {
                    if index > 0 {
                        emitter.writer.write(" | ");
                    }
                    emitter.writer.write(&wrapper);
                    emitter.writer.write("::");
                    emitter
                        .writer
                        .write(&crate::heritage::union_member_variant_name(
                            emitter.codegen,
                            &source_members,
                            *member,
                            emitter.types,
                        ));
                    emitter.writer.write("(_)");
                }
                emitter.writer.write(")");
                return Ok(());
            }
            // A statically typed primitive receiver is not a `Valor`: there is
            // no runtime tag to read, so `a est int` (or `a ⊨ int ∪ string`)
            // with `a: int` is decided by the declared types (the operand still
            // evaluates once).
            if let Some(receiver_ty) = expr.ty
                && !type_id_is_dynamic_value(receiver_ty, emitter.types)
                && !type_id_is_value(receiver_ty, emitter.types)
                && matches!(
                    type_from_id(receiver_ty, emitter.types),
                    Type::Primitive(_) | Type::SizedNumeric(_, _)
                )
            {
                let receiver = type_from_id(receiver_ty, emitter.types);
                let primitive_matches = |target_id: TypeId| {
                    let target = type_from_id(target_id, emitter.types);
                    matches!(
                        &target,
                        Type::Primitive(Primitive::Value | Primitive::Unknown)
                    ) || receiver == target
                        || (is_number_test_type(&receiver) && is_number_test_type(&target))
                        || (is_float_test_type(&receiver) && is_float_test_type(&target))
                };
                if let Some(target_members) = union_type_check_members(*ty, emitter.types) {
                    let holds = target_members.iter().copied().any(primitive_matches) == *positive;
                    return write_evaluated_type_test_constant(emitter, expr, holds);
                }
                if matches!(
                    type_from_id(*ty, emitter.types),
                    Type::Primitive(_) | Type::SizedNumeric(_, _)
                ) {
                    let holds = primitive_matches(*ty) == *positive;
                    return write_evaluated_type_test_constant(emitter, expr, holds);
                }
            }
            // `e is Variant` (or `e ⊨ V1 ∪ V2`) on an enum (discretio or
            // `union` of variants) receiver reads the live variant.
            if let Some(receiver_ty) = expr.ty
                && let Type::Enum(enum_def) = type_from_id(
                    emitter.types.peel_access_marker(receiver_ty).1,
                    emitter.types,
                )
            {
                let target_members =
                    union_type_check_members(*ty, emitter.types).unwrap_or_else(|| vec![*ty]);
                let matching_variants: Vec<DefId> = target_members
                    .iter()
                    .filter_map(|member| {
                        let (Type::Struct(target_def) | Type::Enum(target_def)) =
                            type_from_id(*member, emitter.types)
                        else {
                            return None;
                        };
                        let info = emitter.codegen.variant_info(target_def)?;
                        (info.enum_def == enum_def).then_some(info.variant_def)
                    })
                    .collect();
                if !matching_variants.is_empty() {
                    if !*positive {
                        emitter.writer.write("!");
                    }
                    emitter.writer.write("matches!(");
                    emitter.expr(expr)?;
                    emitter.writer.write(", ");
                    for (index, variant) in matching_variants.iter().enumerate() {
                        if index > 0 {
                            emitter.writer.write(" | ");
                        }
                        convert::write_variant_path(emitter, *variant);
                        emitter.writer.write(" { .. }");
                    }
                    emitter.writer.write(")");
                    return Ok(());
                }
            }
            // A statically typed genus receiver is not a `Valor` either: when
            // both the receiver and the target are nominal (struct, enum, or
            // interface) there is no runtime tag to read, so `p est Punctum`
            // (or `p ⊨ Punctum ∪ string`) with `p: Punctum` is decided by the
            // declared types (the operand still evaluates once).
            if let Some(receiver_ty) = expr.ty
                && !type_id_is_dynamic_value(receiver_ty, emitter.types)
                && !type_id_is_value(receiver_ty, emitter.types)
                && let receiver @ (Type::Struct(_) | Type::Enum(_) | Type::Interface(_)) =
                    type_from_id(receiver_ty, emitter.types)
            {
                if let Some(target_members) = union_type_check_members(*ty, emitter.types) {
                    let holds = target_members.iter().any(|member| {
                        let target = type_from_id(*member, emitter.types);
                        matches!(
                            &target,
                            Type::Primitive(Primitive::Value | Primitive::Unknown)
                        ) || receiver == target
                    }) == *positive;
                    return write_evaluated_type_test_constant(emitter, expr, holds);
                }
                if let target @ (Type::Struct(_) | Type::Enum(_) | Type::Interface(_)) =
                    type_from_id(*ty, emitter.types)
                {
                    let holds = (receiver == target) == *positive;
                    return write_evaluated_type_test_constant(emitter, expr, holds);
                }
            }
            // A generic receiver is its monomorphized Rust type, not a boxed
            // `Valor`. Compare type names so this dispatch needs no `'static`
            // bound on the generic parameter.
            if let Some(receiver_ty) = expr.ty
                && let receiver_ty = emitter.types.peel_access_marker(receiver_ty).1
                && matches!(type_from_id(receiver_ty, emitter.types), Type::Param(_))
                && !matches!(
                    type_from_id(*ty, emitter.types),
                    Type::Param(_)
                        | Type::Infer(_)
                        | Type::InferUnion(_)
                        | Type::MarkerHole { .. }
                        | Type::TensorEdgePolicy(_)
                        | Type::Error
                )
            {
                let receiver_rust_ty =
                    crate::types::type_to_rust(emitter.codegen, receiver_ty, emitter.types);
                let target_rust_ty =
                    crate::types::type_to_rust(emitter.codegen, *ty, emitter.types);
                if !*positive {
                    emitter.writer.write("!");
                }
                emitter.writer.write("{ let _evaluated = &");
                emitter.expr(expr)?;
                emitter.writer.write("; ::core::any::type_name::<");
                emitter.writer.write(&receiver_rust_ty);
                emitter.writer.write(">() == ::core::any::type_name::<");
                emitter.writer.write(&target_rust_ty);
                emitter.writer.write(">() }");
                return Ok(());
            }
            if let Type::Tensor(_, _) = type_from_id(*ty, emitter.types) {
                let is_tensor_receiver = expr.ty.is_some_and(|receiver_ty| {
                    matches!(type_from_id(receiver_ty, emitter.types), Type::Tensor(_, _))
                });
                return write_evaluated_type_test_constant(
                    emitter,
                    expr,
                    is_tensor_receiver == *positive,
                );
            }
            if let Type::Struct(def_id) = type_from_id(*ty, emitter.types) {
                let is_dynamic = expr.ty.is_none_or(|receiver_ty| {
                    type_id_is_dynamic_value(receiver_ty, emitter.types)
                        || type_id_is_value(receiver_ty, emitter.types)
                });
                if !is_dynamic {
                    return write_evaluated_type_test_constant(emitter, expr, !*positive);
                }
                if !*positive {
                    emitter.writer.write("!");
                }
                emitter.writer.write("matches!(");
                emitter.expr(expr)?;
                emitter.writer.write(
                    ", faber::Valor::Tabula(ref __t) if __t.genus_name() == Some(::core::any::type_name::<",
                );
                let rust_path = emitter.codegen.rust_type_path_for_def(def_id);
                emitter.writer.write(&rust_path);
                emitter.writer.write(">()))");
                return Ok(());
            }
            if let Type::Map(_, _) = type_from_id(*ty, emitter.types) {
                let is_dynamic = expr.ty.is_none_or(|receiver_ty| {
                    type_id_is_dynamic_value(receiver_ty, emitter.types)
                        || type_id_is_value(receiver_ty, emitter.types)
                });
                if !is_dynamic {
                    let is_map_receiver = expr.ty.is_some_and(|receiver_ty| {
                        matches!(type_from_id(receiver_ty, emitter.types), Type::Map(_, _))
                    });
                    return write_evaluated_type_test_constant(
                        emitter,
                        expr,
                        is_map_receiver == *positive,
                    );
                }
                if !*positive {
                    emitter.writer.write("!");
                }
                emitter.writer.write("matches!(");
                emitter.expr(expr)?;
                emitter
                    .writer
                    .write(", faber::Valor::Tabula(ref __t) if __t.genus_name().is_none())");
                return Ok(());
            }
            if let Some(target_members) = union_type_check_members(*ty, emitter.types) {
                let variants = target_members
                    .iter()
                    .map(|member| {
                        let has_payload = !matches!(
                            type_from_id(*member, emitter.types),
                            Type::Primitive(Primitive::None)
                        );
                        value_tag_variants(*member, emitter.types).map(|tags| (tags, has_payload))
                    })
                    .collect::<Option<Vec<_>>>()
                    .map(|entries| {
                        // `int ∪ inf` names `Numerus` twice; keep each tag once.
                        let mut unique: Vec<(&'static str, bool)> = Vec::new();
                        for (tags, has_payload) in entries {
                            for tag in tags {
                                if !unique.iter().any(|(existing, _)| *existing == tag) {
                                    unique.push((tag, has_payload));
                                }
                            }
                        }
                        unique
                    })
                    .ok_or_else(|| {
                        CodegenError::not_yet(
                            "`est` union target contains an unsupported Valor variant".to_owned(),
                            Vec::new(),
                        )
                    })?;
                if !*positive {
                    emitter.writer.write("!");
                }
                emitter.writer.write("matches!(");
                emitter.expr(expr)?;
                emitter.writer.write(", ");
                for (index, (variant, has_payload)) in variants.iter().enumerate() {
                    if index > 0 {
                        emitter.writer.write(" | ");
                    }
                    emitter.writer.write("faber::Valor::");
                    emitter.writer.write(variant);
                    if *has_payload {
                        emitter.writer.write("(_)");
                    }
                }
                emitter.writer.write(")");
                return Ok(());
            }
            let variants = value_tag_variants(*ty, emitter.types).ok_or_else(|| CodegenError {
                message: format!(
                    "`est` target type does not correspond to a Valor variant at span {}..{}",
                    expr.span.start, expr.span.end
                ),
                args: Vec::new(),
            })?;

            if !*positive {
                emitter.writer.write("!");
            }
            emitter.writer.write("matches!(");
            emitter.expr(expr)?;
            emitter.writer.write(", ");
            for (index, variant) in variants.iter().enumerate() {
                if index > 0 {
                    emitter.writer.write(" | ");
                }
                emitter.writer.write("faber::Valor::");
                emitter.writer.write(variant);
                emitter.writer.write("(_)");
            }
            emitter.writer.write(")");
        }
        // `insere` folds to the file's literal right after typecheck; one
        // here means the embed pass was bypassed.
        HirExpressionKind::Embed(_) => {
            return Err(CodegenError {
                message: "insere embed reached codegen unfolded".to_owned(),
                args: vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "insere_unfolded",
                )],
            });
        }
        HirExpressionKind::PolicyDispatch { param, arms, .. } => {
            let member = emitter.codegen.policy_binding(*param).ok_or_else(|| {
                CodegenError::not_yet(
                    "compile-time policy dispatch has no Rust binding",
                    vec![radix_diagnostics::DiagnosticArg::new(
                        "issue",
                        "policy_dispatch_unspecialized",
                    )],
                )
            })?;
            let arm = arms
                .iter()
                .find(|arm| arm.pattern.matches_member(member))
                .ok_or_else(|| {
                    CodegenError::not_yet(
                        "compile-time policy dispatch has no matching arm",
                        vec![],
                    )
                })?;
            emitter.expr(&arm.body)?;
        }
        HirExpressionKind::PolicyTest {
            param,
            member,
            negated,
            ..
        } => {
            let actual = emitter.codegen.policy_binding(*param).ok_or_else(|| {
                CodegenError::not_yet(
                    "compile-time policy test has no Rust binding",
                    vec![radix_diagnostics::DiagnosticArg::new(
                        "issue",
                        "policy_dispatch_unspecialized",
                    )],
                )
            })?;
            emitter.writer.write(if (actual == *member) != *negated {
                "true"
            } else {
                "false"
            });
        }
        HirExpressionKind::Comptime(_) => {
            return Err(CodegenError {
                message: "praefixum initializer reached codegen unevaluated".to_owned(),
                args: vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "praefixum_unevaluated",
                )],
            });
        }
        HirExpressionKind::Gradient { .. } => {
            // Postfix gradient selection (`∇`) fails closed on host Rust in
            // Phase 2A; autograd lowering through the companion route lands in
            // tensor-glyphs 2B.
            return Err(CodegenError::not_yet(
                "gradient expressions (∇) are not emitted on the host Rust target in Phase 2A"
                    .to_owned(),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "rust_gradient_expression_reached_codegen",
                )],
            ));
        }
        HirExpressionKind::Reduction { .. } => {
            // A scalar integer sum stays in the mathematical carrier until
            // an actual destination cell applies its policy. Printing a sum
            // is not a store into its source element width.
            let wide = exact_int::integer_sum_reduction_is_wide(emitter, expr);
            return reduction::generate_reduction_expr(emitter, expr, wide);
        }
        HirExpressionKind::CarriedReduction { .. } => {
            return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("HirRust"));
        }
        HirExpressionKind::CarriedReduce { .. } => {
            return reduction::generate_carried_reduce_expr(emitter, expr);
        }
        HirExpressionKind::Scan { .. } => {
            return scan::generate_scan_expr(emitter, expr);
        }
        HirExpressionKind::Sort { .. } => {
            return sort::generate_sort_expr(emitter, expr);
        }
        HirExpressionKind::SortKeys { .. } => {
            return Err(CodegenError {
                message: "triangle sort keys and trailing observation ranges are not yet supported on Rust".into(),
                args: vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "triangle_sort_keys_not_lowered",
                )],
            });
        }
        HirExpressionKind::ShapedConversion(cast) => {
            return convert::generate_shaped_conversion(emitter, expr, cast);
        }
        HirExpressionKind::ShapedConversionAssign(assignment) => {
            return convert::generate_shaped_conversion_assign(emitter, expr, assignment);
        }
        HirExpressionKind::ShapedCompare(_) => {
            return Err(radix_codegen_shared::shaped_compare_target_unsupported_named("HirRust"));
        }
        HirExpressionKind::CopyInto { target, value } => {
            copy_into::generate_copy_into(emitter, target, value)?;
        }
        HirExpressionKind::SinkInto { sink, item } => {
            call::generate_sink_into(emitter, sink, item)?;
        }
        HirExpressionKind::Format { value, spec } => {
            generate_format_expr_with_emitter(emitter, value, *spec)?;
        }
        HirExpressionKind::Error => {
            // Error sentinels mean an earlier phase could not produce sound HIR.
            // Emitting placeholder Rust here would hide the real diagnostic.
            return Err(CodegenError {
                message: format!(
                    "cannot generate Rust for HIR error expression at span {}..{}",
                    expr.span.start, expr.span.end
                ),
                args: vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "rust_hir_error_expression_reached_codegen",
                )],
            });
        }
    }
    Ok(())
}

fn generate_read_all_expr_with_emitter(emitter: &mut ExprEmitter<'_, '_>) {
    emitter.writer.write("{ let _ = faber::stdout::flush(); ");
    emitter.writer.write(&format!(
        "let mut {} = String::new(); ",
        radix_codegen_shared::hygiene::INPUT
    ));
    // WHY: use the shared stdin handle so an earlier line read's buffered bytes
    // remain available, and keep every newline in a whole-input read.
    emitter.writer.write(&format!(
        "let read = {}std::io::Read::read_to_string(&mut std::io::stdin(), &mut {}){}; ",
        trap_form::ok_open(),
        radix_codegen_shared::hygiene::INPUT,
        trap_form::ok_close(TrapKind::Other("failed to read from stdin"))
    ));
    emitter.writer.write(&format!(
        "if read == 0 {{ None }} else {{ Some({}) }} }}",
        radix_codegen_shared::hygiene::INPUT
    ));
}

pub(super) fn generate_handled_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    expr_ty: Option<TypeId>,
    body: &HirBlock,
    catch: &HirCatch,
) -> Result<(), CodegenError> {
    generate_handled_expr_core(emitter, expr_ty, body, catch, false, false)
}

/// A loop body wrapped by a whole-loop `cape`: the handler is per-loop, so a
/// caught throw runs the handler once and leaves the loop.
pub(super) fn generate_handled_loop_body_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    body: &HirBlock,
    catch: &HirCatch,
) -> Result<(), CodegenError> {
    generate_handled_expr_core(emitter, None, body, catch, true, false)
}

/// A guarded loop body wrapped by a whole-loop `cape`, borrowing the loop tail
/// through [`radix_codegen_shared::for_guards::ForGuardView`] without cloning.
pub(super) fn generate_handled_loop_guard_view_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    view: radix_codegen_shared::for_guards::ForGuardView<'_>,
    catch: &HirCatch,
) -> Result<(), CodegenError> {
    if let Some(body) = view.as_unguarded_block() {
        return generate_handled_loop_body_with_emitter(emitter, body, catch);
    }
    let body_return_ty = handled_guard_view_return_ty(view, emitter.types);
    let success_ty = body_return_ty.unwrap_or_else(|| emitter.types.primitive(Primitive::Void));
    let success_rust = handled_success_rust(emitter, success_ty);
    let success_is_unit = matches!(
        type_from_id(success_ty, emitter.types),
        Type::Primitive(Primitive::Void)
    );
    let return_on_success = body_return_ty.is_some() && !emitter.policy.inside_entrypoint;

    let catch_err_ty = catch.binding_ty.filter(|ty| {
        !matches!(
            type_from_id(*ty, emitter.types),
            Type::Primitive(Primitive::Unknown)
        )
    });
    let callee_err_ty = handled_guard_view_callee_err_ty(emitter.codegen, view, emitter.types)
        .filter(|ty| {
            super::types::error_type_resolves_for_emission(emitter.codegen, *ty, emitter.types)
        });
    let catch_owns_callee = match (catch_err_ty, callee_err_ty) {
        (Some(catch), Some(callee)) => {
            matches!(type_from_id(catch, emitter.types), Type::Union(_))
                && crate::error_delivery::error_delivery(
                    emitter.codegen,
                    Some(callee),
                    Some(catch),
                    emitter.types,
                )
                .is_ok_and(|delivery| match delivery {
                    crate::error_delivery::ErrorDelivery::PassThrough => {
                        emitter.types.equals(callee, catch)
                    }
                    _ => true,
                })
        }
        _ => false,
    };
    let handled_err_ty = if catch_owns_callee {
        catch_err_ty
    } else {
        callee_err_ty
            .or(catch_err_ty)
            .or_else(|| emitter.codegen.current_err_ty())
    };
    let err_rust =
        super::types::failable_error_type_to_rust(emitter.codegen, handled_err_ty, emitter.types)?;
    emitter.writer.write("match ");
    let previous_err_ty = emitter.codegen.replace_current_err_ty(handled_err_ty);
    let body_result = write_handled_guard_view_result(
        emitter,
        view,
        &success_rust,
        &err_rust,
        handled_err_ty,
        success_is_unit,
    );
    emitter.codegen.replace_current_err_ty(previous_err_ty);
    body_result?;
    let wrap_success_ok = emitter.policy.enclosing_fn_failable && !emitter.policy.inside_entrypoint;
    let always_throws = view.filter.is_none()
        && view.tail_expr.is_none()
        && view.tail_statements.iter().any(|stmt| match &stmt.kind {
            HirStatementKind::Expr(expr) => {
                matches!(expr.kind, HirExpressionKind::Throw(_))
            }
            _ => false,
        });
    if success_is_unit
        && !return_on_success
        && enclosing_return_needs_divergent_tail(emitter)
        && always_throws
    {
        emitter.writer.write(" { Ok(_) => unreachable!()");
    } else if success_is_unit && !return_on_success {
        emitter.writer.write(" { Ok(()) => {}");
    } else {
        emitter.writer.write(&format!(
            " {{ Ok({}) => ",
            radix_codegen_shared::hygiene::FAC_OK
        ));
        if return_on_success {
            emitter.writer.write("return ");
        }
        write_handled_success_arm(emitter, wrap_success_ok, previous_err_ty)?;
    }
    emitter.writer.write(&format!(
        ", Err({}) => ",
        radix_codegen_shared::hygiene::FAC_ERR
    ));
    write_handled_catch_block(
        emitter,
        catch,
        true,
        return_on_success,
        false,
        previous_err_ty,
    )?;
    emitter.writer.write(" }");
    Ok(())
}

fn handled_guard_view_return_ty(
    view: radix_codegen_shared::for_guards::ForGuardView<'_>,
    types: &TypeTable,
) -> Option<TypeId> {
    view.prelude
        .iter()
        .find_map(|stmt| handled_stmt_return_ty(stmt, types))
        .or_else(|| {
            view.guard
                .and_then(|guard| handled_expr_return_ty(&guard.cond, types))
        })
        .or_else(|| {
            view.filter
                .and_then(|filter| handled_expr_return_ty(filter, types))
        })
        .or_else(|| {
            view.tail_statements
                .iter()
                .find_map(|stmt| handled_stmt_return_ty(stmt, types))
        })
        .or_else(|| {
            view.tail_expr
                .and_then(|expr| handled_expr_return_ty(expr, types))
        })
}

fn handled_guard_view_callee_err_ty(
    codegen: &RustCodegen<'_>,
    view: radix_codegen_shared::for_guards::ForGuardView<'_>,
    types: &TypeTable,
) -> Option<TypeId> {
    view.prelude
        .iter()
        .find_map(|stmt| handled_stmt_callee_err_ty(codegen, stmt, types))
        .or_else(|| {
            view.guard
                .and_then(|guard| handled_expr_callee_err_ty(codegen, &guard.cond, types))
        })
        .or_else(|| {
            view.filter
                .and_then(|filter| handled_expr_callee_err_ty(codegen, filter, types))
        })
        .or_else(|| {
            view.tail_statements
                .iter()
                .find_map(|stmt| handled_stmt_callee_err_ty(codegen, stmt, types))
        })
        .or_else(|| {
            view.tail_expr
                .and_then(|expr| handled_expr_callee_err_ty(codegen, expr, types))
        })
}

fn handled_guard_view_contains_fallible_conversion(
    view: radix_codegen_shared::for_guards::ForGuardView<'_>,
) -> bool {
    view.prelude
        .iter()
        .any(handled_stmt_contains_fallible_conversion)
        || view
            .guard
            .is_some_and(|guard| handled_expr_contains_fallible_conversion(&guard.cond))
        || view
            .filter
            .is_some_and(handled_expr_contains_fallible_conversion)
        || view
            .tail_statements
            .iter()
            .any(handled_stmt_contains_fallible_conversion)
        || view
            .tail_expr
            .is_some_and(handled_expr_contains_fallible_conversion)
}

fn write_handled_guard_view_result(
    emitter: &mut ExprEmitter<'_, '_>,
    view: radix_codegen_shared::for_guards::ForGuardView<'_>,
    success_rust: &str,
    err_rust: &str,
    handled_err_ty: Option<TypeId>,
    success_is_unit: bool,
) -> Result<(), CodegenError> {
    let codegen = emitter.codegen;
    let types = emitter.types;
    let closing_redde = if view.filter.is_some() {
        None
    } else {
        match view.tail_statements.last().map(|stmt| &stmt.kind) {
            Some(HirStatementKind::Return(value)) => Some(value.as_ref()),
            _ => None,
        }
    };
    let has_direct_err = handled_guard_view_callee_err_ty(codegen, view, types).is_some()
        || handled_guard_view_contains_fallible_conversion(view);
    let err_ascription = if has_direct_err
        && !handled_err_ty.is_some_and(|ty| matches!(type_from_id(ty, types), Type::Union(_)))
    {
        "_"
    } else {
        err_rust
    };
    let ascription = Some((success_rust, err_ascription));
    let policy = ExprEmitPolicy::new(true, false, false)
        .with_async_materialization(emitter.policy.async_materialization)
        .with_handled_result_label(HANDLED_RESULT_LABEL, handled_err_ty)
        .with_enclosing_fn_failable(emitter.policy.enclosing_fn_failable)
        .with_loop_break_label(emitter.policy.loop_break_label);
    let mut result = Ok(());
    emitter.writer.write(&format!("'{HANDLED_RESULT_LABEL}: "));
    emitter.writer.writeln("{");
    emitter.writer.indented(|writer| {
        for stmt in view.prelude {
            if result.is_err() {
                return;
            }
            result = super::stmt::generate_handled_stmt(codegen, stmt, types, writer, policy);
        }
        if result.is_ok()
            && let Some(guard) = view.guard
            && let Some(break_block) = view.guard_break_block()
        {
            let mut inner = ExprEmitter::new(codegen, types, writer, policy);
            result =
                block::generate_guard_if_stmt(&mut inner, guard, &break_block, view.loop_ty, None);
            inner.writer.ensure_line_start();
        }
        if result.is_ok() {
            if let Some(filter) = view.filter {
                let mut inner = ExprEmitter::new(codegen, types, writer, policy);
                result = block::generate_filter_if_stmt(&mut inner, filter, view);
                inner.writer.ensure_line_start();
            } else {
                let last = view.tail_statements.len().saturating_sub(1);
                for (index, stmt) in view.tail_statements.iter().enumerate() {
                    if result.is_err() {
                        return;
                    }
                    result = match (closing_redde, ascription) {
                        (Some(value), Some(ascription)) if index == last => {
                            super::stmt::generate_handled_ascribed_redde(
                                codegen, value, types, writer, policy, ascription,
                            )
                        }
                        _ => {
                            super::stmt::generate_handled_stmt(codegen, stmt, types, writer, policy)
                        }
                    };
                }
            }
        }
        if result.is_ok() {
            let tail_expr = if view.filter.is_some() {
                None
            } else {
                view.tail_expr
            };
            if let Some(expr) = tail_expr {
                writer.write(&format!("Ok::<{success_rust}, {err_ascription}>("));
                let mut inner = ExprEmitter::new(codegen, types, writer, policy);
                result = inner.expr(expr);
                if result.is_ok() {
                    inner.writer.writeln(")");
                }
            } else if success_is_unit {
                writer.writeln(&format!("Ok::<{success_rust}, {err_ascription}>(())"));
            } else {
                writer.write(&format!("Ok::<{success_rust}, {err_ascription}>("));
                writer.write(&trap_form::fail_open());
                writer.writeln("\"handled block did not produce a value\"))");
            }
        }
    });
    result?;
    emitter.writer.write("}");
    Ok(())
}

fn generate_handled_expr_core(
    emitter: &mut ExprEmitter<'_, '_>,
    expr_ty: Option<TypeId>,
    body: &HirBlock,
    catch: &HirCatch,
    exits_loop: bool,
    fn_tail: bool,
) -> Result<(), CodegenError> {
    let body = handled_effective_body(body);
    // BO-C-7: skip the body walk when typecheck already recorded a value type.
    // Vacuum still walks so explicit `redde` vs implicit unit keeps return_on_success right.
    // Never also walks: a statement whose body and handler both `redde` is typed Never,
    // but the success arm carries the body's returned value, not Never. Only a body
    // with no `redde` (it ends in a throw) keeps Never as its success type.
    let body_return_ty = match expr_ty.map(|ty| (ty, type_from_id(ty, emitter.types))) {
        Some((ty, Type::Primitive(Primitive::Never))) => {
            handled_body_return_ty(body, emitter.types).or(Some(ty))
        }
        Some((_, Type::Primitive(Primitive::Void))) | None => {
            handled_body_return_ty(body, emitter.types)
        }
        Some((ty, _)) => Some(ty),
    };
    let success_ty = body_return_ty.unwrap_or_else(|| emitter.types.primitive(Primitive::Void));
    let success_rust = handled_success_rust(emitter, success_ty);
    let success_is_unit = matches!(
        type_from_id(success_ty, emitter.types),
        Type::Primitive(Primitive::Void)
    );
    let return_on_success = body_return_ty.is_some() && !emitter.policy.inside_entrypoint;

    // A handled block owns its alternate-exit channel: throws and failable
    // calls inside the body resolve to the catch's local error type, not the
    // enclosing function's `⇥` channel (typecheck models this with a local
    // error sink). Typecheck records the resolved local error type on the
    // catch binding; `ignotum` means the body threw nothing, so the block
    // annotation falls back to the enclosing channel.
    //
    // ER-19 / F14: when the body calls a failable whose payload is not the
    // catch binding (ad/`call` callees default to String; the cape may be
    // typed as the enclosing enum because it throws a new variant), the
    // inner `break 'fac_result Err(fac_err)` must use the callee error.
    // The cape still maps.
    let catch_err_ty = catch.binding_ty.filter(|ty| {
        !matches!(
            type_from_id(*ty, emitter.types),
            Type::Primitive(Primitive::Unknown)
        )
    });
    // An imported callee's remapped `⇥` can keep the sibling's raw nominal
    // def (unexported import), which aliases an arbitrary entry def — often a
    // function item. A def with no type surface in this unit must not name
    // the error slot; the catch binding's union does.
    let callee_err_ty =
        handled_body_callee_err_ty(emitter.codegen, body, emitter.types).filter(|ty| {
            super::types::error_type_resolves_for_emission(emitter.codegen, *ty, emitter.types)
        });
    // A catch binding that is a sealed union keeps its channel when the first
    // callee's error is deliverable into it (identical, a direct member or a
    // source subunion): every producer in the body then injects into that
    // union instead of narrowing the channel to the first callee.
    let catch_owns_callee = match (catch_err_ty, callee_err_ty) {
        (Some(catch), Some(callee)) => {
            matches!(type_from_id(catch, emitter.types), Type::Union(_))
                && crate::error_delivery::error_delivery(
                    emitter.codegen,
                    Some(callee),
                    Some(catch),
                    emitter.types,
                )
                .is_ok_and(|delivery| match delivery {
                    crate::error_delivery::ErrorDelivery::PassThrough => {
                        emitter.types.equals(callee, catch)
                    }
                    _ => true,
                })
        }
        _ => false,
    };
    let handled_err_ty = if catch_owns_callee {
        catch_err_ty
    } else {
        callee_err_ty
            .or(catch_err_ty)
            .or_else(|| emitter.codegen.current_err_ty())
    };
    let err_rust =
        super::types::failable_error_type_to_rust(emitter.codegen, handled_err_ty, emitter.types)?;
    // A body that returns conditionally and can also complete normally must
    // fall through to the code after the handled statement: `Ok(ok) => return ok`
    // would otherwise run for the fall-through value too. The fall-through
    // leaves the whole `match` through its own labeled block, so neither arm runs.
    let falls_through = return_on_success
        && !fn_tail
        && !exits_loop
        && body.expr.is_none()
        && !handled_body_always_returns(body)
        && !handled_body_ends_in_throw(body);
    if falls_through {
        emitter
            .writer
            .write(&format!("'{HANDLED_FALL_THROUGH_LABEL}: {{ "));
    }
    emitter.writer.write("match ");
    let previous_err_ty = emitter.codegen.replace_current_err_ty(handled_err_ty);
    // A unit-success body whose last statement is its throw never completes:
    // its `Ok` type is uninhabited, so the dead `Ok` arm is an empty match
    // instead of a panic. Only where the dead arm must be `!` (a unit arm would
    // be E0308 in a value-returning function).
    let ok_dead = success_is_unit
        && !return_on_success
        && enclosing_return_needs_divergent_tail(emitter)
        && handled_body_ends_in_throw(body);
    let body_result = write_handled_body_result(
        emitter,
        body,
        success_ty,
        if ok_dead {
            "std::convert::Infallible"
        } else {
            &success_rust
        },
        &err_rust,
        handled_err_ty,
        success_is_unit,
        true,
        ok_dead,
        falls_through,
    );
    emitter.codegen.replace_current_err_ty(previous_err_ty);
    body_result?;
    let wrap_success_ok = emitter.policy.enclosing_fn_failable && !emitter.policy.inside_entrypoint;
    // A guarded body that always throws never completes normally, so its `Ok`
    // arm is dead. In a value-returning function the unit `ok` makes a per-arm
    // handled block in tail position evaluate to `()` (E0308); spell the dead
    // arm `!` there. A unit function keeps the ordinary ascribed arm (pinned
    // by `rust_throw_only_unit_body_keeps_legal_ok_arm`). Only a throw-only
    // body qualifies; a `redde` body can still reach its Ok arm in loop-exit
    // shapes (serve cancellation checkpoints).
    if ok_dead {
        emitter.writer.write(" { Ok(never) => match never {}");
    } else if success_is_unit
        && !return_on_success
        && enclosing_return_needs_divergent_tail(emitter)
        && handled_body_always_throws(body)
    {
        emitter.writer.write(" { Ok(_) => unreachable!()");
    } else {
        // A unit success that falls through carries nothing: the bare result
        // block is matched as `Ok(()) => {}`. A handled loop body (`exits_loop`)
        // always carries unit — the match is the loop body, not a value — so it
        // takes this arm even in a failable function, where the ascribed
        // `Ok::<_, E>(ok)` would be `Result<(), E>` in unit position (E0308).
        if success_is_unit
            && !return_on_success
            && (exits_loop
                || (!wrap_success_ok && handled_block_writes_success_tail(body, success_is_unit)))
        {
            emitter.writer.write(" { Ok(()) => {}");
        } else {
            emitter.writer.write(&format!(
                " {{ Ok({}) => ",
                radix_codegen_shared::hygiene::FAC_OK
            ));
            if return_on_success {
                emitter.writer.write("return ");
            }
            write_handled_success_arm(emitter, wrap_success_ok, previous_err_ty)?;
        }
    }
    emitter.writer.write(&format!(
        ", Err({}) => ",
        radix_codegen_shared::hygiene::FAC_ERR
    ));
    // The catch arm's closing `redde` is the arm value only when the
    // success arm already returns: both arms then carry the function value.
    write_handled_catch_block(
        emitter,
        catch,
        exits_loop,
        return_on_success,
        fn_tail && return_on_success,
        Some(handled_err_ty.unwrap_or_else(|| emitter.types.primitive(Primitive::String))),
    )?;
    emitter.writer.write(" }");
    if falls_through {
        emitter.writer.write(" }");
    }
    Ok(())
}

/// Generate a `capta { ... }` capture boundary (UT).
///
/// The trap result is the tagged genus application `trapped<R, T>` (ruling
/// f9d8a611): the body rides the handled-`Result` machinery and both match
/// arms wrap into the builtin enum's variant constructors — the success value
/// into `returned { value }`, the captured error into `thrown { error }`. No
/// `return` and no `Ok`-wrapping: the tagged value IS the expression result.
pub(super) fn generate_trap_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    expr_ty: Option<TypeId>,
    body: &HirBlock,
) -> Result<(), CodegenError> {
    let body = handled_effective_body(body);
    let types = emitter.types;

    let Some(ty) = expr_ty else {
        return generate_block_with_emitter(emitter, body);
    };
    let Type::Applied(base, args) = type_from_id(ty, types).clone() else {
        return Err(CodegenError {
            message: "capta trap result is not the tagged trapped<R, T> application".to_owned(),
            args: vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "rust_trap_tagged_result_unsupported",
            )],
        });
    };
    let Type::Enum(trapped_def) = type_from_id(base, types) else {
        return Err(CodegenError {
            message: "capta trap result base is not the builtin trapped genus".to_owned(),
            args: vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "rust_trap_tagged_result_unsupported",
            )],
        });
    };
    let [
        radix_types::AppliedArg::Type(success_ty),
        radix_types::AppliedArg::Type(error_ty),
    ] = args[..]
    else {
        return Err(CodegenError {
            message: "capta trap result is not the tagged trapped<R, T> application".to_owned(),
            args: vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "rust_trap_tagged_result_unsupported",
            )],
        });
    };
    let (returned_variant, thrown_variant) = trapped_variant_defs(emitter, trapped_def)
        .ok_or_else(|| CodegenError {
            message: "capta trap result is missing the builtin trapped variant metadata".to_owned(),
            args: vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "rust_trap_tagged_result_unsupported",
            )],
        })?;

    let success_rust = handled_success_rust(emitter, success_ty);
    let err_rust =
        super::types::failable_error_type_to_rust(emitter.codegen, Some(error_ty), types)?;
    let success_is_unit = matches!(
        type_from_id(success_ty, types),
        Type::Primitive(Primitive::Void)
    );
    let enum_path = emitter.codegen.rust_type_path_for_def(trapped_def);
    let ok = radix_codegen_shared::hygiene::FAC_OK;
    let err = radix_codegen_shared::hygiene::FAC_ERR;
    let returned_path = format!(
        "{enum_path}::{}",
        emitter.codegen.resolve_def(returned_variant)
    );
    let thrown_path = format!(
        "{enum_path}::{}",
        emitter.codegen.resolve_def(thrown_variant)
    );

    emitter.writer.write("match ");
    let previous_err_ty = emitter.codegen.replace_current_err_ty(Some(error_ty));
    let body_result = write_handled_body_result(
        emitter,
        body,
        success_ty,
        &success_rust,
        &err_rust,
        Some(error_ty),
        success_is_unit,
        false,
        false,
        false,
    );
    emitter.codegen.replace_current_err_ty(previous_err_ty);
    body_result?;

    emitter.writer.write(&format!(
        " {{ Ok({ok}) => {returned_path} {{ value: {ok} }}, Err({err}) => {thrown_path} {{ error: {err} }} }}"
    ));
    Ok(())
}

/// The builtin `trapped` genus's `returned` / `thrown` variant definitions.
fn trapped_variant_defs(
    emitter: &ExprEmitter<'_, '_>,
    trapped_def: radix_hir::DefId,
) -> Option<(radix_hir::DefId, radix_hir::DefId)> {
    let enum_item = emitter.codegen.enum_item(trapped_def)?;
    let mut returned = None;
    let mut thrown = None;
    for variant in &enum_item.variants {
        match emitter.codegen.resolve_symbol(variant.name) {
            "returned" => returned = Some(variant.def_id),
            "thrown" => thrown = Some(variant.def_id),
            _ => {}
        }
    }
    Some((returned?, thrown?))
}

/// Generate `call ⊥ default` (D17.7) through the trap machinery.
///
/// The body rides the same handled-`Result` block as `capta`; the match
/// keeps the success value and evaluates the default only in the `Err` arm,
/// discarding the error. Panics (`mori`, runtime traps) are not `Err` and
/// are never caught.
fn generate_call_default_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    body: &HirBlock,
    default: &HirExpression,
    err_ty: Option<TypeId>,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let types = emitter.types;
    let success_ty = body
        .expr
        .as_deref()
        .and_then(|expr| expr.ty)
        .unwrap_or_else(|| types.primitive(Primitive::Void));
    let success_ty = if matches!(type_from_id(success_ty, types), Type::BoundedString { .. })
        && body.expr.as_deref().is_some_and(|expr| {
            matches!(
                &expr.kind,
                HirExpressionKind::MethodCall(recv, method, _, args, _)
                    if recv.ty.is_some_and(|rty| {
                        let (_, rty) = types.peel_access_marker(rty);
                        matches!(type_from_id(rty, types), Type::Primitive(Primitive::String))
                            && crate::intrinsics::lookup_method_for_type_id(
                                rty,
                                types,
                                emitter.codegen.resolve_symbol(*method),
                                args.len(),
                            )
                            .and_then(radix_intrinsics::mir_collection_op)
                            .is_some_and(|op| matches!(op, radix_types::MirCollectionOp::Slice))
                    })
            )
        }) {
        types.primitive(Primitive::String)
    } else {
        success_ty
    };
    let success_rust = handled_success_rust(emitter, success_ty);
    let err_rust = super::types::failable_error_type_to_rust(emitter.codegen, err_ty, types)?;
    let success_is_unit = matches!(
        type_from_id(success_ty, types),
        Type::Primitive(Primitive::Void)
    );
    // A null default requires an optional result. The call may have been
    // painted with that destination type even though its Rust return is bare.
    let null_default = matches!(default.kind, HirExpressionKind::Literal(HirLiteral::Nil))
        && !types.equals(success_ty, types.primitive(Primitive::Never));
    let success_is_optional = type_id_is_option(success_ty, types);

    emitter.writer.write("match ");
    let previous_err_ty = emitter.codegen.replace_current_err_ty(err_ty);
    let body_result = write_handled_body_result(
        emitter,
        body,
        success_ty,
        if null_default && success_is_optional {
            "_"
        } else {
            &success_rust
        },
        &err_rust,
        err_ty,
        success_is_unit,
        false,
        false,
        false,
    );
    emitter.codegen.replace_current_err_ty(previous_err_ty);
    body_result?;

    let ok = radix_codegen_shared::hygiene::FAC_OK;
    let bottom = types.equals(success_ty, types.primitive(Primitive::Never));
    if null_default {
        if success_is_optional {
            // `From` accepts both a bare payload and an already optional value.
            emitter.writer.write(&format!(
                " {{ Ok({ok}) => <{success_rust}>::from({ok}), Err(_) => None }}"
            ));
        } else {
            emitter
                .writer
                .write(&format!(" {{ Ok({ok}) => Some({ok}), Err(_) => None }}"));
        }
        return Ok(());
    }
    let result_ty = if bottom {
        emitter
            .writer
            .write(&format!(" {{ Ok({ok}) => match {ok} {{}}, Err(_) => "));
        result_ty.or(default.ty).unwrap_or(success_ty)
    } else {
        emitter
            .writer
            .write(&format!(" {{ Ok({ok}) => {ok}, Err(_) => "));
        success_ty
    };
    generate_expr_as_type(emitter, default, result_ty)?;
    emitter.writer.write(" }");
    Ok(())
}

#[cfg(test)]
#[path = "call_default_test.rs"]
mod call_default_tests;

fn handled_success_rust(emitter: &ExprEmitter<'_, '_>, success_ty: TypeId) -> String {
    if emitter
        .types
        .equals(success_ty, emitter.types.primitive(Primitive::Never))
    {
        "std::convert::Infallible".to_owned()
    } else {
        type_to_rust(emitter.codegen, success_ty, emitter.types)
    }
}

fn write_handled_success_arm(
    emitter: &mut ExprEmitter<'_, '_>,
    wrap_success_ok: bool,
    previous_err_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if wrap_success_ok {
        // Ascribe E so a never-typed catch arm (terminal throw) does not
        // leave `Ok(ok)` unconstrained (E0282) after the unit tail is dropped.
        // The return is the enclosing function's ⇥ channel (`previous_err_ty`),
        // not the catch-local foreign error — those differ on cross-module wrappers.
        let ascription_err = super::types::failable_error_type_to_rust(
            emitter.codegen,
            previous_err_ty,
            emitter.types,
        )?;
        emitter.writer.write(&format!(
            "Ok::<_, {}>({})",
            ascription_err,
            radix_codegen_shared::hygiene::FAC_OK
        ));
    } else {
        emitter.writer.write(radix_codegen_shared::hygiene::FAC_OK);
    }
    Ok(())
}

/// First failable call in a handled body: its declared `⇥`, or `textus` when
/// the callee is failable without a declared channel (ad/`call` → `String`).
/// Imported callees read `function_effects.err_ty`; imported struct methods
/// read `method_err_types` via `function_err_ty`.
fn handled_body_callee_err_ty(
    codegen: &RustCodegen<'_>,
    body: &HirBlock,
    types: &TypeTable,
) -> Option<TypeId> {
    body.statements
        .iter()
        .find_map(|stmt| handled_stmt_callee_err_ty(codegen, stmt, types))
        .or_else(|| {
            body.expr
                .as_deref()
                .and_then(|expr| handled_expr_callee_err_ty(codegen, expr, types))
        })
}

fn handled_stmt_callee_err_ty(
    codegen: &RustCodegen<'_>,
    stmt: &HirStatement,
    types: &TypeTable,
) -> Option<TypeId> {
    match &stmt.kind {
        HirStatementKind::Expr(expr) | HirStatementKind::Return(Some(expr)) => {
            handled_expr_callee_err_ty(codegen, expr, types)
        }
        HirStatementKind::Local(local) => local
            .init
            .as_ref()
            .and_then(|expr| handled_expr_callee_err_ty(codegen, expr, types)),
        HirStatementKind::Guard(custodi) => custodi
            .clauses
            .iter()
            .find_map(|clause| handled_body_callee_err_ty(codegen, &clause.body, types)),
        _ => None,
    }
}

fn handled_expr_callee_err_ty(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
) -> Option<TypeId> {
    match &expr.kind {
        HirExpressionKind::Call(callee, _, args, _) => failable_path_err_ty(codegen, callee, types)
            .or_else(|| {
                args.iter()
                    .find_map(|arg| handled_expr_callee_err_ty(codegen, &arg.expr, types))
            }),
        HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
            failable_method_err_ty(codegen, receiver, *method, types).or_else(|| {
                handled_expr_callee_err_ty(codegen, receiver, types).or_else(|| {
                    args.iter()
                        .find_map(|arg| handled_expr_callee_err_ty(codegen, &arg.expr, types))
                })
            })
        }
        HirExpressionKind::Assign(_, value)
        | HirExpressionKind::Conversion {
            source: value,
            recovery: None,
            ..
        }
        | HirExpressionKind::ConversionAssign { source: value, .. } => {
            handled_expr_callee_err_ty(codegen, value, types)
        }
        HirExpressionKind::FormatCall(_, elements) => elements
            .iter()
            .find_map(|element| handled_expr_callee_err_ty(codegen, element, types)),
        HirExpressionKind::Handled { .. } => None,
        HirExpressionKind::Block(block) => handled_body_callee_err_ty(codegen, block, types),
        HirExpressionKind::If {
            then_block,
            else_block,
            cond,
            ..
        } => handled_expr_callee_err_ty(codegen, cond, types)
            .or_else(|| handled_body_callee_err_ty(codegen, then_block, types))
            .or_else(|| {
                else_block
                    .as_ref()
                    .and_then(|block| handled_body_callee_err_ty(codegen, block, types))
            }),
        _ => None,
    }
}

fn imported_or_declared_err_ty(
    codegen: &RustCodegen<'_>,
    imported_effects: Option<crate::import_params::ImportedNamespaceFunctionEffects>,
    item_def: Option<DefId>,
    types: &TypeTable,
) -> TypeId {
    imported_effects
        .and_then(|effects| effects.err_ty)
        .or_else(|| item_def.and_then(|def_id| codegen.function_err_ty(def_id)))
        .unwrap_or_else(|| types.primitive(Primitive::String))
}

fn failable_path_err_ty(
    codegen: &RustCodegen<'_>,
    callee: &HirExpression,
    types: &TypeTable,
) -> Option<TypeId> {
    let HirExpressionKind::Path(def_id) = callee.kind else {
        return None;
    };
    let imported_effects = codegen
        .can_resolve_def(def_id)
        .then(|| codegen.imported_namespace_function_effects(def_id, codegen.resolve_def(def_id)))
        .flatten();
    let is_failable = imported_effects.is_some_and(|effects| effects.is_failable)
        || codegen.is_failable_def(def_id);
    is_failable.then(|| imported_or_declared_err_ty(codegen, imported_effects, Some(def_id), types))
}

fn failable_method_err_ty(
    codegen: &RustCodegen<'_>,
    receiver: &HirExpression,
    method: Symbol,
    types: &TypeTable,
) -> Option<TypeId> {
    let method_name = codegen.resolve_symbol(method);
    if let HirExpressionKind::Path(receiver_def) = receiver.kind
        && let Some(namespace_def) = codegen.imported_namespace_identity(receiver_def, method_name)
    {
        let member_path = codegen.imported_member_canonical(namespace_def, method_name);
        let imported_effects = codegen
            .imported_namespace_function_effects(namespace_def, member_path)
            .or_else(|| codegen.imported_namespace_function_effects(namespace_def, method_name));
        let item_def = codegen
            .library_item_def_id(namespace_def, member_path)
            .or_else(|| codegen.library_item_def_id(namespace_def, method_name));
        let is_failable = imported_effects.is_some_and(|effects| effects.is_failable)
            || item_def.is_some_and(|def_id| codegen.is_failable_def(def_id));
        if is_failable {
            return Some(imported_or_declared_err_ty(
                codegen,
                imported_effects,
                item_def,
                types,
            ));
        }
    }
    if !codegen.is_failable_method_call(receiver, method) {
        return None;
    }
    // Local methods live in function_err_types; imported genus methods
    // (tensor.get ⇥ TensorError) live in receiver-qualified method_err_types.
    // method_call_err_ty resolves both. Missing payload falls back to text.
    Some(
        codegen
            .method_call_err_ty(receiver, method)
            .unwrap_or_else(|| types.primitive(Primitive::String)),
    )
}

fn handled_body_return_ty(body: &HirBlock, types: &TypeTable) -> Option<TypeId> {
    body.statements
        .iter()
        .find_map(|stmt| handled_stmt_return_ty(stmt, types))
        .or_else(|| {
            body.expr
                .as_deref()
                .and_then(|expr| handled_expr_return_ty(expr, types))
        })
}

fn handled_stmt_return_ty(stmt: &HirStatement, types: &TypeTable) -> Option<TypeId> {
    match &stmt.kind {
        HirStatementKind::Return(Some(expr)) => expr.ty,
        HirStatementKind::Return(None) => Some(types.primitive(Primitive::Void)),
        HirStatementKind::Expr(expr) => handled_expr_return_ty(expr, types),
        HirStatementKind::Guard(custodi) => custodi
            .clauses
            .iter()
            .find_map(|clause| handled_body_return_ty(&clause.body, types)),
        _ => None,
    }
}

fn handled_expr_return_ty(expr: &HirExpression, types: &TypeTable) -> Option<TypeId> {
    match &expr.kind {
        HirExpressionKind::Block(block) => handled_body_return_ty(block, types),
        HirExpressionKind::If {
            then_block,
            else_block,
            then_catch,
            ..
        } => handled_body_return_ty(then_block, types)
            .or_else(|| {
                then_catch
                    .as_deref()
                    .and_then(|catch| handled_body_return_ty(&catch.body, types))
            })
            .or_else(|| {
                else_block
                    .as_ref()
                    .and_then(|block| handled_body_return_ty(block, types))
            }),
        HirExpressionKind::Match { arms, .. } => arms
            .iter()
            .find_map(|arm| handled_expr_return_ty(&arm.body, types)),
        HirExpressionKind::For { body: block, .. } => handled_body_return_ty(block, types),
        HirExpressionKind::Handled { body, catch } => handled_body_return_ty(body, types)
            .or_else(|| handled_body_return_ty(&catch.body, types)),
        _ => None,
    }
}

fn handled_body_always_returns(body: &HirBlock) -> bool {
    body.statements.iter().any(handled_stmt_always_returns)
        || body
            .expr
            .as_deref()
            .is_some_and(handled_expr_always_returns)
}

fn handled_stmt_always_returns(stmt: &HirStatement) -> bool {
    match &stmt.kind {
        HirStatementKind::Return(_) => true,
        HirStatementKind::Expr(expr) => handled_expr_always_returns(expr),
        HirStatementKind::Guard(_) => false,
        _ => false,
    }
}

fn handled_expr_always_returns(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Block(block) => handled_body_always_returns(block),
        HirExpressionKind::If {
            then_block,
            else_block: Some(else_block),
            ..
        } => handled_body_always_returns(then_block) && handled_body_always_returns(else_block),
        HirExpressionKind::Match { arms, .. } if !arms.is_empty() => arms
            .iter()
            .all(|arm| handled_expr_always_returns(&arm.body)),
        HirExpressionKind::Handled { body, catch } => {
            handled_body_always_returns(body) && handled_body_always_returns(&catch.body)
        }
        _ => false,
    }
}

/// Whether a loop-wrapped handled closure still needs `Ok(…)` after the loop.
///
/// `redde` in statements lowers to `return Ok(…)` inside the loop, but a `rumpe`
/// path breaks out without returning. Expression tails and any body that may
/// `rumpe` still need a post-loop success value.
fn handled_closure_needs_post_loop_success(body: &HirBlock, success_is_unit: bool) -> bool {
    if body.expr.is_some() {
        return true;
    }
    if radix_codegen_shared::breakable::block_may_exit_early(body) {
        return true;
    }
    // A top-level `redde` already `break 'fac_result Ok(...)`s inside the loop
    // and suppresses the fallthrough `break;`. Nested handled `redde` does not,
    // so the labeled block still needs a Result tail after that bare `break;`.
    if radix_codegen_shared::breakable::block_needs_fallthrough_break(body) {
        return true;
    }
    if handled_body_always_returns(body) {
        return false;
    }
    success_is_unit
}

pub(super) fn handled_effective_body(body: &HirBlock) -> &HirBlock {
    if body.statements.is_empty()
        && let Some(expr) = &body.expr
        && let HirExpressionKind::Block(inner) = &expr.kind
    {
        return inner;
    }
    body
}

const HANDLED_RESULT_LABEL: &str = "fac_result";

/// Labeled block around a handled `match` whose body can complete normally
/// after a conditional `redde`; the body's fall-through `break`s out of it.
const HANDLED_FALL_THROUGH_LABEL: &str = "fac_fell";

/// Whether the handled result block writes its own `Ok(..)` tail, so the
/// block type is pinned by that tail and needs no `let ok: Result<..>`
/// ascription. A breakable body that always returns or throws writes none.
fn handled_block_writes_success_tail(body: &HirBlock, success_is_unit: bool) -> bool {
    !radix_codegen_shared::breakable::is_breakable(body)
        || handled_closure_needs_post_loop_success(body, success_is_unit)
}

fn write_handled_body_result(
    emitter: &mut ExprEmitter<'_, '_>,
    body: &HirBlock,
    success_ty: TypeId,
    success_rust: &str,
    err_rust: &str,
    handled_err_ty: Option<TypeId>,
    success_is_unit: bool,
    bare: bool,
    ok_dead: bool,
    falls_through: bool,
) -> Result<(), CodegenError> {
    let codegen = emitter.codegen;
    let types = emitter.types;
    let breakable = radix_codegen_shared::breakable::is_breakable(body);
    // The one-shot loop exists only for a body that can leave it early: a
    // `rumpe` targets it, a pass-through `perge` routes out of it. A breakable
    // body with neither rides the plain labeled block like any other.
    let one_shot_loop = breakable && radix_codegen_shared::breakable::block_may_exit_early(body);
    // A dead success type (`ok_dead`) has no value to write: the body ends in
    // its throw and the block type is the `break` value alone.
    let tail =
        !ok_dead && !falls_through && handled_block_writes_success_tail(body, success_is_unit);
    // A body with no tail that ends in `redde` carries the block type on that
    // closing `break 'fac_result Ok::<T, E>(..)` instead.
    let closing_redde = if tail {
        None
    } else {
        match body.statements.last().map(|stmt| &stmt.kind) {
            Some(HirStatementKind::Return(value)) => Some(value.as_ref()),
            _ => None,
        }
    };
    // The bare scrutinee has no `{ let ok: Result<..> = ..; ok }` rebinding to
    // pin the block type, so a tail or the closing `redde` must carry it.
    let bare = bare && (tail || closing_redde.is_some());
    let mut result = Ok(());
    // A breakable body rides a `'fac_result: loop { … }`, which becomes the
    // innermost break target on its own. A non-breakable body (a handled loop
    // body) rides a plain labeled block, so a body `rumpe` keeps targeting the
    // enclosing labeled loop via the inherited label.
    let loop_break_label = if breakable {
        None
    } else {
        emitter.policy.loop_break_label
    };
    let policy = ExprEmitPolicy::new(true, false, false)
        .with_async_materialization(emitter.policy.async_materialization)
        .with_handled_result_label(HANDLED_RESULT_LABEL, handled_err_ty)
        .with_enclosing_fn_failable(emitter.policy.enclosing_fn_failable)
        .with_loop_break_label(loop_break_label);
    let err_ascription = if handled_body_has_direct_err_producer(codegen, body, types)
        && !handled_err_ty.is_some_and(|ty| matches!(type_from_id(ty, types), Type::Union(_)))
    {
        "_"
    } else {
        err_rust
    };
    let ascription = bare.then_some((success_rust, err_ascription));

    if bare {
        emitter.writer.write(&format!("'{HANDLED_RESULT_LABEL}: "));
    } else {
        emitter.writer.write(&format!(
            "{{ let {}: Result<{}, {}> = '{}: ",
            radix_codegen_shared::hygiene::FAC_OK,
            success_rust,
            err_rust,
            HANDLED_RESULT_LABEL
        ));
    }
    if one_shot_loop {
        emitter.writer.writeln("{");
        let label = codegen
            .perge_routes()
            .wrapper(body)
            .map(|route| codegen.temp_name('k', route));
        radix_codegen_shared::breakable::write_labeled_breakable_scope(
            body,
            emitter.writer,
            radix_codegen_shared::breakable::BreakableLoopStyle::Rust,
            label.as_deref(),
            |writer| {
                let entered_breakable = codegen.enter_breakable_scope();
                for stmt in &body.statements {
                    if result.is_err() {
                        break;
                    }
                    result =
                        super::stmt::generate_handled_stmt(codegen, stmt, types, writer, policy);
                }
                codegen.leave_breakable_scope(entered_breakable);
            },
        );
        result?;
        // Reaching here means no earlier error; rebind a fresh accumulator for
        // the post-loop tail so the closure-captured slot is not reused after
        // `?`.
        let mut result = Ok(());
        if tail {
            write_handled_success(
                emitter.writer,
                body,
                success_ty,
                success_is_unit,
                codegen,
                types,
                policy,
                ascription,
                &mut result,
            );
        } else if falls_through {
            write_handled_fall_through(emitter.writer);
        }
        emitter.writer.write("}");
        result?;
    } else {
        emitter.writer.writeln("{");
        emitter.writer.indented(|writer| {
            let last = body.statements.len().saturating_sub(1);
            for (index, stmt) in body.statements.iter().enumerate() {
                if result.is_err() {
                    return;
                }
                result = match (closing_redde, ascription) {
                    (Some(value), Some(ascription)) if index == last => {
                        super::stmt::generate_handled_ascribed_redde(
                            codegen, value, types, writer, policy, ascription,
                        )
                    }
                    _ => super::stmt::generate_handled_stmt(codegen, stmt, types, writer, policy),
                };
            }
            if result.is_ok() && tail {
                write_handled_success(
                    writer,
                    body,
                    success_ty,
                    success_is_unit,
                    codegen,
                    types,
                    policy,
                    ascription,
                    &mut result,
                );
            } else if result.is_ok() && falls_through {
                write_handled_fall_through(writer);
            }
        });
        result?;
        emitter.writer.write("}");
    }
    if !bare {
        emitter.writer.write("; ");
        emitter.writer.write(radix_codegen_shared::hygiene::FAC_OK);
        emitter.writer.write(" }");
    }
    Ok(())
}

/// The body completed without a `redde`: leave the handled `match` entirely.
fn handled_body_has_direct_err_producer(
    codegen: &RustCodegen<'_>,
    body: &HirBlock,
    types: &TypeTable,
) -> bool {
    handled_body_callee_err_ty(codegen, body, types).is_some()
        || handled_block_contains_fallible_conversion(body)
}

fn handled_block_contains_fallible_conversion(block: &HirBlock) -> bool {
    block
        .statements
        .iter()
        .any(handled_stmt_contains_fallible_conversion)
        || block
            .expr
            .as_deref()
            .is_some_and(handled_expr_contains_fallible_conversion)
}

fn handled_stmt_contains_fallible_conversion(stmt: &HirStatement) -> bool {
    match &stmt.kind {
        HirStatementKind::Expr(expr) | HirStatementKind::Return(Some(expr)) => {
            handled_expr_contains_fallible_conversion(expr)
        }
        HirStatementKind::Local(local) => local
            .init
            .as_ref()
            .is_some_and(handled_expr_contains_fallible_conversion),
        HirStatementKind::Guard(custodi) => custodi
            .clauses
            .iter()
            .any(|clause| handled_block_contains_fallible_conversion(&clause.body)),
        _ => false,
    }
}

fn handled_expr_contains_fallible_conversion(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Conversion {
            source,
            implicit: Some(_),
            route: None,
            ..
        } => handled_expr_contains_fallible_conversion(source),
        HirExpressionKind::Conversion { recovery: None, .. }
        | HirExpressionKind::ConversionAssign { recovery: None, .. } => true,
        HirExpressionKind::Assign(_, value) => handled_expr_contains_fallible_conversion(value),
        HirExpressionKind::Block(block) => handled_block_contains_fallible_conversion(block),
        HirExpressionKind::If {
            cond,
            then_block,
            else_block,
            ..
        } => {
            handled_expr_contains_fallible_conversion(cond)
                || handled_block_contains_fallible_conversion(then_block)
                || else_block
                    .as_ref()
                    .is_some_and(handled_block_contains_fallible_conversion)
        }
        HirExpressionKind::Call(callee, _, args, _) => {
            handled_expr_contains_fallible_conversion(callee)
                || args
                    .iter()
                    .any(|arg| handled_expr_contains_fallible_conversion(&arg.expr))
        }
        HirExpressionKind::MethodCall(recv, _, _, args, _) => {
            handled_expr_contains_fallible_conversion(recv)
                || args
                    .iter()
                    .any(|arg| handled_expr_contains_fallible_conversion(&arg.expr))
        }
        HirExpressionKind::Handled { .. } => false,
        _ => false,
    }
}

fn write_handled_fall_through(writer: &mut CodeWriter) {
    writer.writeln(&format!("break '{HANDLED_FALL_THROUGH_LABEL};"));
}

fn write_handled_success(
    writer: &mut CodeWriter,
    body: &HirBlock,
    success_ty: TypeId,
    success_is_unit: bool,
    codegen: &crate::RustCodegen<'_>,
    types: &TypeTable,
    policy: ExprEmitPolicy,
    ascription: Option<(&str, &str)>,
    result: &mut Result<(), CodegenError>,
) {
    match ascription {
        Some((ok_rust, err_rust)) => writer.write(&format!("Ok::<{ok_rust}, {err_rust}>(")),
        None => writer.write("Ok("),
    }
    if let Some(expr) = &body.expr {
        let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
        if let Some(cast_ty) = numeric_widening_cast_ty(&emitter, expr, success_ty) {
            *result = generate_parenthesized_as_cast(&mut emitter, expr, &cast_ty);
        } else {
            *result = generate_expr_with_emitter(&mut emitter, expr);
        }
    } else if success_is_unit {
        writer.write("()");
    } else {
        writer.write(&trap_form::fail_open());
        writer.write("\"handled block did not produce a value\")");
    }
    if result.is_ok() {
        writer.writeln(")");
    }
}

/// `FaberOrd::faber_cmp(&lhs, &rhs)` (D1.4).
pub(super) fn write_contract_compare(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.writer.write(crate::ordering::FABER_ORD_TRAIT);
    emitter.writer.write("::");
    emitter.writer.write(crate::ordering::FABER_ORD_METHOD);
    emitter.writer.write("(&(");
    generate_expr_with_emitter(emitter, lhs)?;
    emitter.writer.write("), &(");
    generate_expr_with_emitter(emitter, rhs)?;
    emitter.writer.write("))");
    Ok(())
}

pub(super) fn generate_expr_with_policy(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
) -> Result<(), CodegenError> {
    let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
    generate_expr_with_emitter(&mut emitter, expr)
}

pub(super) fn generate_inc_dec_place(
    codegen: &RustCodegen<'_>,
    target: &HirExpression,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
) -> Result<(), CodegenError> {
    let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
    if matches!(&target.kind, HirExpressionKind::Field(object, field)
        if access::field_is_shared(&emitter, object, *field))
    {
        ops::write_assignment_place(&mut emitter, target)
    } else {
        emitter.expr(target)
    }
}

pub(super) fn generate_modular_inc_dec_with_policy(
    codegen: &RustCodegen<'_>,
    target: &HirExpression,
    op: HirIncDecOp,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
) -> Result<(), CodegenError> {
    let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
    if exact_int::is_exact_inc_dec(target, types) {
        return exact_int::generate_exact_inc_dec(
            &mut emitter,
            target,
            matches!(op, HirIncDecOp::Inc),
        );
    }
    write_modular_inc_dec(&mut emitter, target, op)
}

/// Whether `place ↑`/`↓` needs a single-evaluation element store instead of
/// `place += 1` (a `wrapping<W>` word, or a checked integer list element).
pub(super) fn inc_dec_needs_element_store(target: &HirExpression, types: &TypeTable) -> bool {
    target
        .ty
        .is_some_and(|ty| matches!(types.get(ty), Type::ModularWord(_)))
        || exact_int::is_exact_inc_dec(target, types)
}

pub(super) fn generate_vacua_expr(
    expr: &HirExpression,
    emitter: &mut ExprEmitter<'_, '_>,
) -> Result<(), CodegenError> {
    if let Some(ty) = expr.ty
        && let carrier = emitter.types.peel_access_marker(ty).1
        && matches!(emitter.types.get(carrier), Type::Heap { .. })
    {
        let rust_ty = type_to_rust(emitter.codegen, carrier, emitter.types);
        emitter.writer.write(&format!("<{rust_ty}>::empty()"));
        return Ok(());
    }
    match expr.ty.map(|ty| emitter.types.get(ty)) {
        Some(Type::Map(key, value)) if emitter.codegen.uses_shared_collection_handles() => {
            let empty = empty_map_to_rust(emitter.codegen, *key, *value, emitter.types);
            emitter.writer.write(&format!(
                "std::rc::Rc::new(std::cell::RefCell::new({empty}))"
            ));
        }
        Some(Type::Map(key, value)) => {
            let empty = empty_map_to_rust(emitter.codegen, *key, *value, emitter.types);
            emitter.writer.write(&empty);
        }
        Some(Type::Set(_)) if emitter.codegen.uses_shared_collection_handles() => emitter
            .writer
            .write("std::rc::Rc::new(std::cell::RefCell::new(std::collections::HashSet::new()))"),
        Some(Type::Set(_)) => emitter.writer.write("std::collections::HashSet::new()"),
        Some(Type::Array(_)) => emitter.writer.write("Vec::new()"),
        Some(Type::Queue(_)) => emitter.writer.write("faber::Queue::empty()"),
        Some(Type::Stack(_)) => emitter.writer.write("faber::Stack::empty()"),
        Some(Type::BoundedArray { element, capacity }) => {
            let element = type_to_rust(emitter.codegen, *element, emitter.types);
            let capacity =
                crate::figura::format_figura(*capacity, emitter.types, emitter.codegen.interner());
            emitter
                .writer
                .write(&format!("faber::ListaN::<{element}, {capacity}>::empty()"));
        }
        Some(Type::BoundedQueue { element, capacity }) => {
            let element = type_to_rust(emitter.codegen, *element, emitter.types);
            let capacity =
                crate::figura::format_figura(*capacity, emitter.types, emitter.codegen.interner());
            emitter
                .writer
                .write(&format!("faber::QueueN::<{element}, {capacity}>::empty()"));
        }
        Some(Type::BoundedStack { element, capacity }) => {
            let element = type_to_rust(emitter.codegen, *element, emitter.types);
            let capacity =
                crate::figura::format_figura(*capacity, emitter.types, emitter.codegen.interner());
            emitter
                .writer
                .write(&format!("faber::StackN::<{element}, {capacity}>::empty()"));
        }
        Some(Type::Tensor(_, _)) => emitter.writer.write("faber::Tensor::vacua()"),
        Some(Type::Sparse(elem, shape)) => {
            let elem_rust = type_to_rust(emitter.codegen, *elem, emitter.types);
            let mark = conversion_outcome::begin_handled_conversion_match(emitter, None);
            emitter.writer.write("faber::Sparsa::<");
            emitter.writer.write(&elem_rust);
            emitter.writer.write(">::vacua(&");
            match crate::figura::i64s_from_literal_index(*shape, emitter.types) {
                Some(dims) => {
                    emitter.writer.write("[");
                    for (i, d) in dims.iter().enumerate() {
                        if i > 0 {
                            emitter.writer.write(", ");
                        }
                        emitter.writer.write(&d.to_string());
                    }
                    emitter.writer.write("]");
                }
                None => {
                    // Non-literal shape (shape variable or infer hole).
                    // In v1, require a complete literal shape for vacua construction.
                    return Err(CodegenError {
                        message: "sparsa vacua requires a literal Figura for Rust codegen"
                            .to_owned(),
                        args: Vec::new(),
                    });
                }
            }
            emitter.writer.write(")");
            call::write_tensor_result_outcome(
                emitter,
                mark,
                crate::runtime_contract_sparsa::ERR_NEGATIVE_DIM,
            )?;
        }
        Some(_) => {
            return Err(CodegenError {
                message: "cannot generate Rust for vacua without a collection type".to_owned(),
                args: Vec::new(),
            });
        }
        None => {
            return Err(CodegenError {
                message: "cannot generate Rust for vacua without resolved type information"
                    .to_owned(),
                args: vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "rust_vacua_missing_type_information",
                )],
            });
        }
    }
    Ok(())
}

pub(super) fn generate_expr_unwrapped_with_policy(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
    writer: &mut CodeWriter,
    policy: ExprEmitPolicy,
) -> Result<(), CodegenError> {
    let mut emitter = ExprEmitter::new(codegen, types, writer, policy);
    generate_expr_unwrapped(&mut emitter, expr)
}

fn generate_expr_unwrapped(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    if let Some((_, replacement)) = emitter.expr_overrides.iter().find(|(id, _)| *id == expr.id) {
        emitter.writer.write(replacement);
        return Ok(());
    }
    if register_lift::try_generate_register_lift(emitter, expr)? {
        return Ok(());
    }
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs) => generate_binary_expr_with_emitter(
            emitter,
            *op,
            lhs,
            rhs,
            expr.ty,
            false,
            emitter.codegen.word_route(expr.id),
        ),
        HirExpressionKind::Unary(op, operand) => {
            generate_unary_expr_with_emitter(emitter, *op, operand, expr.ty, false)
        }
        _ => generate_expr_with_emitter(emitter, expr),
    }
}

/// Element types for a tuple expression's own (alias-peeled) type, when the
/// resolver painted one. Labeled iuncta elements are identity-erased, so the
/// positional list is the emission contract.
fn tuple_element_types(expr: &HirExpression, types: &TypeTable) -> Option<Vec<TypeId>> {
    match type_from_id(expr.ty?, types) {
        Type::Tuple(elems) => Some(elems),
        _ => None,
    }
}

/// Whether an `ad` opener is a collection binding that boxing into
/// `faber::Valor` would move out of the caller (D6.14 copy semantics).
fn ad_opener_binding_needs_copy(emitter: &ExprEmitter<'_, '_>, opener: &HirExpression) -> bool {
    matches!(opener.kind, HirExpressionKind::Path(_))
        && ops::expr_resolved_type(emitter, opener).is_some_and(|ty| {
            matches!(
                type_from_id(ty, emitter.types),
                Type::Array(_) | Type::Map(..)
            )
        })
}

/// A direct integer reduction return has no implicit store node. Its
/// exact accumulator must be narrowed at the declared return boundary.
pub(crate) fn write_integer_reduction_return(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    target: TypeId,
) -> Result<bool, CodegenError> {
    if !exact_int::integer_sum_reduction_is_wide(emitter, expr) {
        return Ok(false);
    }
    let Some(width) = radix_types::numeric_width::numerus_integer_width(emitter.types, target)
    else {
        return Ok(false);
    };
    if width.is_unbounded() {
        return Ok(false);
    }
    exact_int::write_fit(emitter, width, |emitter| {
        reduction::generate_reduction_expr(emitter, expr, true)
    })?;
    Ok(true)
}

fn generate_expr_as_type(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    target_ty: TypeId,
) -> Result<(), CodegenError> {
    if let Some((_, replacement)) = emitter.expr_overrides.iter().find(|(id, _)| *id == expr.id) {
        emitter.writer.write(replacement);
        return Ok(());
    }
    // A literal's inferred bound describes the literal, not its destination.
    // Emit directly as unbounded text when that is the requested carrier.
    if matches!(
        type_from_id(target_ty, emitter.types),
        Type::Primitive(Primitive::String)
    ) && let HirExpressionKind::Literal(lit @ HirLiteral::String(_)) = &expr.kind
    {
        generate_literal_with_type(
            emitter.codegen,
            lit,
            Some(target_ty),
            Some(emitter.types),
            emitter.writer,
        )?;
        if !emitter.policy.in_const_item {
            write_owned_text_suffix(emitter.writer);
        }
        return Ok(());
    }
    if type_id_is_dynamic_value(target_ty, emitter.types) {
        return generate_expr_as_dynamic_value_with_emitter(emitter, expr);
    }

    if type_id_is_value(target_ty, emitter.types) {
        return generate_expr_as_value_with_emitter(emitter, expr);
    }

    // U2: a nominal-union target is a sealed wrapper enum — wrap member values
    // through the synthesized `From<Member>` impl and pass wrapper-typed
    // sources through unchanged.
    if let Type::Union(members) = type_from_id(target_ty, emitter.types)
        && crate::heritage::union_is_nominal(&members, emitter.types)
    {
        if !matches!(expr.kind, HirExpressionKind::Literal(_))
            && source_expr_is_union(emitter, expr, target_ty)
        {
            return generate_expr_unwrapped(emitter, expr);
        }
        let wrapper = emitter
            .codegen
            .union_wrapper_name_for(&members, emitter.types);
        if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::String(_)))
            && let Some(member) = members.iter().find(|member| {
                matches!(
                    type_from_id(**member, emitter.types),
                    Type::Primitive(Primitive::String)
                )
            })
        {
            emitter.writer.write(&wrapper);
            emitter.writer.write("::");
            emitter
                .writer
                .write(&crate::heritage::union_member_variant_name(
                    emitter.codegen,
                    &members,
                    *member,
                    emitter.types,
                ));
            emitter.writer.write("(String::from(");
            generate_expr_unwrapped(emitter, expr)?;
            emitter.writer.write("))");
        } else if let Some(member) = members.iter().find(|member| {
            crate::types::type_is_function_value(**member, emitter.types)
                && source_expr_ty(emitter, expr)
                    .is_some_and(|ty| emitter.types.is_assignable(ty, **member))
        }) {
            let variant = crate::heritage::union_member_variant_name(
                emitter.codegen,
                &members,
                *member,
                emitter.types,
            );
            emitter.writer.write(&wrapper);
            emitter.writer.write("::");
            emitter.writer.write(&variant);
            emitter.writer.write("(");
            generate_expr_unwrapped(emitter, expr)?;
            emitter.writer.write(")");
        } else {
            emitter.writer.write(&wrapper);
            emitter.writer.write("::from(");
            generate_expr_unwrapped(emitter, expr)?;
            emitter.writer.write(")");
        }
        return Ok(());
    }

    // WHY: a JSON value literal ascribed to tabula<K,V> must lower to a real
    // HashMap constant, not a faber::value::Tabula wrapper (contract §9). The
    // typecheck pass already validated each value against V.
    if let Type::Map(key_ty, value_ty) = type_from_id(target_ty, emitter.types)
        && let HirExpressionKind::Literal(HirLiteral::JsonValue(value)) = &expr.kind
    {
        return generate_json_map_literal(emitter, value, key_ty, value_ty);
    }

    // Prefer the Verte node's typechecked construction target over the call-site
    // expected type. Library import remapping can carry foreign Struct DefIds that
    // do not resolve to the consumer-side library binding names; using those as the
    // Verte emit target mis-spelled sibling genera (e.g. Color call-args as Euler).
    // The HIR Verte target is already validated by typecheck against the call site.
    if let HirExpressionKind::Ascribe {
        source,
        target,
        entries,
    } = &expr.kind
    {
        // A genus literal flowing into a by-value contract slot constructs the
        // concrete genus named by its own target; the slot (`Box<dyn Trait>`)
        // boxes it. A contract-targeted Verte boxes inside its own emitter.
        let constructs_concrete =
            !matches!(type_from_id(*target, emitter.types), Type::Interface(_));
        if constructs_concrete
            && boxed_dyn_target(emitter.codegen, target_ty, emitter.types).is_some()
        {
            emitter.writer.write("Box::new(");
            generate_ascription_expr(emitter, expr.id, source, *target, entries.as_deref())?;
            emitter.writer.write(")");
            return Ok(());
        }
        return generate_ascription_expr(emitter, expr.id, source, *target, entries.as_deref());
    }

    if let Type::Array(elem_ty) = type_from_id(target_ty, emitter.types)
        && let HirExpressionKind::Array(elements) = &expr.kind
    {
        return generate_array_expr(emitter, expr.id, expr.ty, elements, Some(elem_ty));
    }

    // 7562d0cf1: an unannotated array literal carries its exact bound, so a
    // bounded target sees the literal itself (no semantic conversion node).
    // Materialize the bounded carrier at this coercion boundary; the literal's
    // element count equals the capacity by construction, so the fail-closed
    // host check rides the standard conversion outcome contract.
    if let Type::BoundedArray { element, capacity } = type_from_id(target_ty, emitter.types)
        && let HirExpressionKind::Array(elements) = &expr.kind
    {
        let elem_text = type_to_rust(emitter.codegen, element, emitter.types);
        let capacity_text =
            crate::figura::format_figura(capacity, emitter.types, emitter.codegen.interner());
        let mark = conversion_outcome::begin_handled_conversion_match(emitter, None);
        emitter.writer.write(&format!(
            "faber::ListaN::<{elem_text}, {capacity_text}>::try_from_vec("
        ));
        generate_array_expr(emitter, expr.id, expr.ty, elements, Some(element))?;
        conversion_outcome::write_closed_result_conversion_outcome(
            emitter,
            mark,
            None,
            "bounded list literal exceeds capacity",
            conversion_outcome::ResultAbort::Ok,
        )?;
        return Ok(());
    }

    if let Type::Vector(elem_ty, width) = type_from_id(target_ty, emitter.types)
        && let HirExpressionKind::Array(elements) = &expr.kind
    {
        return generate_vector_literal_expr(emitter, elements, elem_ty, width);
    }

    if let Type::Tuple(elem_tys) = type_from_id(target_ty, emitter.types)
        && let HirExpressionKind::Tuple(elements, _) = &expr.kind
        && elements.len() == elem_tys.len()
    {
        return generate_tuple_expr(emitter, elements, Some(&elem_tys));
    }

    // WHY: by-value interface targets render as `Box<dyn Trait>` (DEFER-117), so a
    // concrete value flowing into one must be boxed exactly once. A source already
    // typed as the same interface (e.g. an interface-returning call) moves through
    // unchanged. U2 extends the same boxing to ∩ intersections — every
    // unsized dispatch shape boxes in by-value position.
    if let Some(boxed) = boxed_dyn_target(emitter.codegen, target_ty, emitter.types) {
        let already_dispatch_shaped = match boxed {
            super::types::BoxedDynTarget::Interface(def_id) => {
                source_expr_is_interface(source_expr_ty(emitter, expr), def_id, emitter.types)
            }
            super::types::BoxedDynTarget::Intersection(_) => source_expr_ty(emitter, expr)
                .is_some_and(|source| emitter.types.equals(source, target_ty)),
        };
        if !already_dispatch_shaped {
            emitter.writer.write("Box::new(");
            generate_expr_unwrapped(emitter, expr)?;
            emitter.writer.write(")");
            return Ok(());
        }
    }

    if let HirExpressionKind::Path(def_id) = &expr.kind
        && narrowed_union_storage_for(emitter.codegen, emitter.types, *def_id, target_ty)
    {
        generate_narrowed_union_member_extract(emitter, expr, target_ty)?;
        return Ok(());
    }

    // Null-check narrowing (nn-u3): a binding whose storage is Option-shaped but
    // whose HIR type is its non-null core must be unwrapped when it flows into a
    // non-option target — the refinement narrowed the HIR type, not the Rust
    // `Option<T>` representation. Mirrors the return-statement unwrap in stmt.rs
    // (`return_value_requires_option_unwrap`). Only fires when the binding
    // genuinely stores an option and the target is non-option — the narrowed-use
    // mismatch is the only reachable case.
    //
    // `sponte` parameters keep their non-null core as the declared type, so the
    // optional-param fact (`binding_stores_option`) is part of the predicate, not
    // the HIR type. Optional `de`/`in` storage is `Option<&T>` / `Option<&mut T>`:
    // the narrowed value must stay a reference reborrow (a `&mut T` has no
    // `Clone` bound), and it is deref'd here so callers adding `&`/`&mut` mode
    // prefixes, or using the value directly, all see a `T` place. Nullable-type
    // `in` params (`&mut Option<T>`, non-`sponte`) share the `&mut T` reborrow
    // via `.as_deref_mut()`; nullable-type `de` params (`&Option<T>`) keep the
    // owned `(*x).clone().unwrap()` fall-through.
    if let HirExpressionKind::Path(def_id) = &expr.kind
        && !type_id_is_option(target_ty, emitter.types)
        && narrowed_option_storage_for(emitter.codegen, emitter.types, *def_id)
    {
        if deref_parens_narrowed_borrow(emitter.codegen, emitter.types, *def_id) {
            emitter.writer.write("(*");
            if write_shadowed_read(emitter.codegen, emitter.types, expr, emitter.writer) {
                emitter.writer.write(")");
                return Ok(());
            }
            // `.as_deref_mut()` reborrows from the binding directly; emit
            // the bare path so both `Option<&mut T>` and `&mut Option<T>`
            // storage keep the `(*x.as_deref_mut().unwrap())` shape.
            if binding_stores_option_in_mut_position(emitter.codegen, emitter.types, *def_id) {
                emitter.writer.write(emitter.codegen.resolve_def(*def_id));
            } else {
                generate_expr_unwrapped(emitter, expr)?;
            }
            write_narrowed_option_unwrap_suffix(
                emitter.codegen,
                emitter.types,
                *def_id,
                emitter.writer,
            );
            emitter.writer.write(")");
        } else if !write_shadowed_read(emitter.codegen, emitter.types, expr, emitter.writer) {
            generate_expr_unwrapped(emitter, expr)?;
            emitter.writer.write(".clone().unwrap()");
        }
        return Ok(());
    }

    // Size witnesses are i64 (or const generics), independent of the painted
    // use-site type. Check a narrowing integer store rather than truncating it.
    if let HirExpressionKind::Path(def_id) = &expr.kind
        && emitter.codegen.def_is_size_param(*def_id)
    {
        let target_rust = type_to_rust(emitter.codegen, target_ty, emitter.types);
        if matches!(
            type_from_id(target_ty, emitter.types),
            Type::Primitive(Primitive::Int)
                | Type::SizedNumeric(
                    Primitive::Int,
                    radix_types::NumericWidth::I8
                        | radix_types::NumericWidth::I16
                        | radix_types::NumericWidth::I32
                        | radix_types::NumericWidth::I64
                        | radix_types::NumericWidth::U8
                        | radix_types::NumericWidth::U16
                        | radix_types::NumericWidth::U32
                        | radix_types::NumericWidth::U64
                )
        ) {
            emitter
                .writer
                .write(&format!("faber::exact::store::<{target_rust}>(("));
            generate_expr_unwrapped(emitter, expr)?;
            emitter.writer.write(") as i128, \"size parameter\")");
            return Ok(());
        }
    }

    // A negated integer literal flowing into a narrower integer slot keeps the
    // width the semantic layer painted on it, and the exact-unary spelling
    // names that width (`-7_i64`). Inside a narrower carrier that spelled
    // literal is a Rust element-type mismatch (`vec![-7_i64]` at `i32`), so
    // re-spell the literal at the target width: the semantic phase already
    // range-checked the value against it.
    if let HirExpressionKind::Unary(HirUnOp::Neg, operand) = &expr.kind
        && let HirExpressionKind::Literal(HirLiteral::Int(n)) = &operand.kind
        && let Some(width) =
            radix_types::numeric_width::numerus_integer_width(emitter.types, target_ty)
        && let Some((lo, _)) = width.integer_range()
        && lo < 0
        && u128::from(*n) <= lo.unsigned_abs()
    {
        emitter.writer.write(&format!(
            "-{n}_{}",
            crate::types::numeric_carrier_rust_type(width)
        ));
        return Ok(());
    }

    // An implicit integer store node already lands the exact value at the
    // destination's own width. Casting its result again would re-resolve the
    // slot through the binding table, which keeps one type per source local, so
    // a generic body emitted at two widths would read a sibling instance's
    // width (`store::<u8>` followed by `as u32`).
    if exact_int::is_implicit_store_node(emitter, expr) {
        return generate_expr_unwrapped(emitter, expr);
    }

    if let Some(cast_ty) = numeric_widening_cast_ty(emitter, expr, target_ty) {
        if big_integer_int::is_inf_type(emitter.types, target_ty) {
            return big_integer_int::write_owned(emitter, expr);
        }
        return generate_parenthesized_as_cast(emitter, expr, &cast_ty);
    }

    // Text iteration and indexing yield a Rust char. Stored string[1]
    // values already have the wrapper and must pass through unchanged.
    if let Type::BoundedString { capacity } = type_from_id(target_ty, emitter.types)
        && matches!(
            emitter.types.get_index(capacity),
            radix_types::IndexExpr::Literal(1)
        )
        && is_scalar_char_carrier(emitter, expr)
    {
        emitter.writer.write("faber::TextusN::<1>::from(");
        generate_expr_unwrapped(emitter, expr)?;
        emitter.writer.write(")");
        return Ok(());
    }

    generate_expr_unwrapped(emitter, expr)?;
    if matches!(
        type_from_id(target_ty, emitter.types),
        Type::Primitive(Primitive::String)
    ) {
        // String literals and `&'static str` const-name references both emit
        // as `&str`; owned `textus` uses adapt at this seam. Comparisons and
        // `format!` stay on the untyped path where `&str` is correct.
        if use_site_ownership(emitter, expr) == UseSiteOwnership::BorrowedText {
            write_owned_text_suffix(emitter.writer);
        } else if is_scalar_char_carrier(emitter, expr) {
            emitter.writer.write(".to_string()");
        } else if ascii_source_ty(emitter, expr).is_some_and(|ty| {
            let (_, payload) = emitter.types.peel_access_marker(ty);
            matches!(
                type_from_id(payload, emitter.types),
                Type::BoundedString { .. }
            ) || emitter.types.ascii_payload_widens_to_textus(ty)
        }) {
            emitter.writer.write(".to_textus()");
        }
    }
    Ok(())
}

/// Scalar text indexes and plain text-loop binders emit Rust `char`, even
/// though their HIR type is also used by stored bounded text wrappers.
fn is_scalar_char_carrier(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Index(object, index) => {
            !matches!(index.kind, HirExpressionKind::Range { .. })
                && !index
                    .ty
                    .is_some_and(|ty| matches!(type_from_id(ty, emitter.types), Type::Range(..)))
                && object.ty.is_some_and(|ty| {
                    let (_, payload) = emitter.types.peel_access_marker(ty);
                    matches!(
                        type_from_id(payload, emitter.types),
                        Type::Primitive(Primitive::String | Primitive::Ascii)
                            | Type::BoundedString { .. }
                            | Type::BoundedAscii { .. }
                    )
                })
        }
        HirExpressionKind::Path(def_id) => emitter
            .codegen
            .is_scalar_char_binder(*def_id, emitter.types),
        _ => false,
    }
}

/// A JSON object literal ascribed to `tabula<K, V>`: a real map constant, in a
/// shared handle where the target keeps collections shared.
fn generate_json_map_literal(
    emitter: &mut ExprEmitter<'_, '_>,
    value: &radix_syntax::JsonValue,
    key_ty: TypeId,
    value_ty: TypeId,
) -> Result<(), CodegenError> {
    if emitter.codegen.uses_shared_collection_handles() {
        emitter
            .writer
            .write("std::rc::Rc::new(std::cell::RefCell::new(");
    }
    crate::expr::literal::write_json_value_as_map(
        emitter.codegen,
        emitter.types,
        emitter.writer,
        value,
        key_ty,
        value_ty,
    )?;
    if emitter.codegen.uses_shared_collection_handles() {
        emitter.writer.write("))");
    }
    Ok(())
}

fn numeric_widening_cast_ty(
    emitter: &ExprEmitter<'_, '_>,
    expr: &HirExpression,
    target_ty: TypeId,
) -> Option<String> {
    let source_ty = source_expr_ty(emitter, expr)?;
    // A field read is retyped to its destination by the semantic layer, like
    // a call flow; its declared carrier is what the load produces.
    let source_ty = match &expr.kind {
        HirExpressionKind::Field(object, field) => {
            access::declared_field_ty(emitter, object, *field).unwrap_or(source_ty)
        }
        _ => source_ty,
    };
    if emitter.types.equals(source_ty, target_ty)
        || !emitter.types.is_assignable(source_ty, target_ty)
    {
        return None;
    }
    if !is_numeric_rust_carrier(source_ty, emitter.types)
        || !is_numeric_rust_carrier(target_ty, emitter.types)
    {
        return None;
    }

    let source_rust = type_to_rust(emitter.codegen, source_ty, emitter.types);
    let target_rust = type_to_rust(emitter.codegen, target_ty, emitter.types);
    (source_rust != target_rust).then_some(target_rust)
}

/// Construction type of a `Verte` node.
///
/// Semantic paints an expression checked against an expected union with the
/// union itself; a typed constructor (`Circulus { … }`) in a union slot still
/// builds its own member, so the node's target wins over a union use-site
/// type (D9.2). Other use-site types (applied generics) keep precedence.
fn ascription_emit_target(expr: &HirExpression, target: TypeId, types: &TypeTable) -> TypeId {
    match expr.ty {
        // A genus literal flowing into a contract-typed slot is retyped to the
        // contract by the semantic layer, but it still constructs the concrete
        // genus named by its own target; boxing happens at the slot.
        Some(ty)
            if matches!(type_from_id(ty, types), Type::Interface(_))
                && matches!(type_from_id(target, types), Type::Struct(_)) =>
        {
            target
        }
        // A value constructor (Verte) flowing into an `Option<T>` slot (e.g.
        // an `if`/`when` branch or struct field) has `expr.ty` painted as
        // `Option<T>`, while its own `target` is the non-option construction
        // type. Passing `Option<T>` to `generate_ascription_expr` drops
        // `entries` and falls through to `()`.
        Some(ty) if type_id_is_option(ty, types) && !type_id_is_option(target, types) => target,
        Some(ty) if !matches!(type_from_id(ty, types), Type::Union(_)) => ty,
        _ => target,
    }
}

/// Type of a `Path` use: the binding's recorded storage type, its generated
/// name alias, then the expression's painted type.
fn binding_or_expr_ty(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
    fallback: Option<TypeId>,
) -> Option<TypeId> {
    codegen
        .binding_type(def_id)
        .or_else(|| codegen.binding_type_by_generated_name(def_id))
        .or(fallback)
}

fn source_expr_ty(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> Option<TypeId> {
    if let HirExpressionKind::Ascribe { target, .. } = &expr.kind {
        return Some(ascription_emit_target(expr, *target, emitter.types));
    }
    if let HirExpressionKind::Path(def_id) = &expr.kind {
        return binding_or_expr_ty(emitter.codegen, *def_id, expr.ty);
    }
    // decimal-widths D5: a call flow node is retyped to the destination width
    // by the semantic layer; recover the callee's declared return type so bare
    // widening still resolves at the call site.
    if let HirExpressionKind::Call(callee, _, _, _) = &expr.kind
        && let HirExpressionKind::Path(def_id) = &callee.kind
        && let Some(ret_ty) = emitter.codegen.function_return_ty(*def_id)
    {
        return Some(ret_ty);
    }
    expr.ty
}

/// Whether `expr` denotes an immutable unbounded byte-slice view (`&[u8]`)
/// whose owned `Vec<u8>` materialization must use `.to_vec()` rather than
/// `.clone()`. Bounded byte lists (`list<b8, N>`) stay outside this helper
/// because their owned carrier is `OctetiN<N>`, not `Vec<u8>`.
pub(crate) fn is_unbounded_byte_slice_view(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
) -> bool {
    if let HirExpressionKind::Path(def_id) = &expr.kind {
        let Some(ty) = codegen.binding_type(*def_id).or(expr.ty) else {
            return false;
        };
        let (marker, payload) = types.peel_access_marker(ty);
        if !crate::types::is_unbounded_byte_slice_payload(payload, types) {
            return false;
        }
        return marker == Some(radix_types::AccessMarker::Ref)
            || (marker.is_none()
                && (codegen.param_is_inferred_borrow(*def_id, ty)
                    || codegen.param_is_inferred_slice_borrow(*def_id, ty)));
    }
    if let Some(ty) = expr.ty {
        let (marker, payload) = types.peel_access_marker(ty);
        if marker == Some(radix_types::AccessMarker::Ref)
            && crate::types::is_unbounded_byte_slice_payload(payload, types)
        {
            return true;
        }
    }
    if let HirExpressionKind::Call(callee, _, _, _) = &expr.kind
        && let Some(callee_ty) = callee.ty
        && let Type::Func(sig) = types.get(callee_ty)
    {
        let (marker, payload) = types.peel_access_marker(sig.ret);
        return marker == Some(radix_types::AccessMarker::Ref)
            && crate::types::is_unbounded_byte_slice_payload(payload, types);
    }
    false
}

/// The Rust suffix that materializes an owned value from `expr` at a
/// clone/copy boundary: `.to_vec()` for unbounded byte-slice views (`&[u8]`),
/// otherwise `.clone()`.
pub(crate) fn owned_clone_suffix(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
) -> &'static str {
    if is_unbounded_byte_slice_view(codegen, expr, types) {
        ".to_vec()"
    } else {
        ".clone()"
    }
}

/// Rebuild an owned fixed-capacity list from an immutable slice at a copy boundary.
pub(crate) fn write_fixed_list_view_copy(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<bool, CodegenError> {
    let Some(ty) = expr
        .ty
        .filter(|ty| emitter.types.is_ref_view(*ty))
        .or_else(|| source_expr_ty(emitter, expr))
    else {
        return Ok(false);
    };
    let (marker, payload) = emitter.types.peel_access_marker(ty);
    let Type::BoundedArray { element, .. } = type_from_id(payload, emitter.types) else {
        return Ok(false);
    };
    let inferred = marker.is_none()
        && matches!(expr.kind, HirExpressionKind::Path(def_id)
            if emitter.codegen.param_is_inferred_borrow(def_id, ty));
    if marker != Some(radix_types::AccessMarker::Ref) && !inferred {
        return Ok(false);
    }
    let carrier = type_to_rust(emitter.codegen, payload, emitter.types);
    let mark = trap_wrap::ReceiverMark::here(emitter.writer);
    emitter.writer.write(&format!("<{carrier}>::"));
    let generic = matches!(type_from_id(element, emitter.types), Type::Param(_));
    emitter.writer.write(if generic {
        "try_from_vec_with(("
    } else {
        "try_from(&("
    });
    emitter.expr_unwrapped(expr)?;
    emitter.writer.write(if generic {
        ").to_vec(), Default::default)"
    } else {
        ")[..])"
    });
    trap_wrap::wrap_ok(
        emitter.writer,
        mark,
        radix_runtime_contract::trap::text::LIST_TO_BOUNDED_FAILED,
    );
    Ok(true)
}

/// Whether a marked copy's value is a tensor whose runtime `Clone` is a view.
fn source_expr_is_tensor(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    let Some(mut ty) = source_expr_ty(emitter, expr) else {
        return false;
    };
    loop {
        ty = emitter.types.peel_access_marker(ty).1;
        match type_from_id(ty, emitter.types) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = inner,
            Type::Tensor(_, _) => return true,
            _ => return false,
        }
    }
}

/// Whether a source type resolves (through aliases) to the given interface.
/// Only a positive match means the value is already `Box<dyn Trait>` and must
/// not be boxed again; unknown source types (`None`) stay wrapped.
fn source_expr_is_interface(
    source_ty: Option<TypeId>,
    interface_def: DefId,
    types: &TypeTable,
) -> bool {
    let mut current = source_ty;
    while let Some(type_id) = current {
        match types.get(type_id) {
            Type::Alias(_, resolved) => current = Some(*resolved),
            Type::Interface(def_id) => return *def_id == interface_def,
            _ => return false,
        }
    }
    false
}

/// Whether a source already carries the union's wrapper shape (U2): a value
/// of the union itself passes through; a member value still needs the
/// `From<Member>` wrap.
fn source_expr_is_union(
    emitter: &ExprEmitter<'_, '_>,
    expr: &HirExpression,
    union_ty: TypeId,
) -> bool {
    source_expr_ty(emitter, expr).is_some_and(|source| emitter.types.equals(source, union_ty))
}

/// How a Path that is not a local/param/`self`/variant binding is spelled
/// in Rust. Module-level `const` text is `&'static str`; module-level
/// `const` list is `&'static [T]`. Locals and parameters stay owned
/// (`String` / `Vec<T>`) and live in the binding-type table, so a Path
/// whose type matches and is not a binding is a const-name use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConstUseShape {
    ConstText,
    ConstList,
    NotConst,
}

fn const_use_shape(
    emitter: &ExprEmitter<'_, '_>,
    def_id: DefId,
    expr: &HirExpression,
) -> ConstUseShape {
    if emitter.policy.in_const_item {
        return ConstUseShape::NotConst;
    }
    if emitter.codegen.binding_type(def_id).is_some()
        || emitter.codegen.binding_is_parameter(def_id)
        || emitter.codegen.current_self_def() == Some(def_id)
        || emitter.codegen.variant_info(def_id).is_some()
    {
        return ConstUseShape::NotConst;
    }
    match expr.ty.map(|ty| type_from_id(ty, emitter.types)) {
        Some(Type::Primitive(Primitive::String)) => ConstUseShape::ConstText,
        Some(Type::Option(inner))
            if matches!(
                type_from_id(inner, emitter.types),
                Type::Primitive(Primitive::String)
            ) =>
        {
            ConstUseShape::ConstText
        }
        Some(Type::Array(_) | Type::Primitive(Primitive::Bytes)) => ConstUseShape::ConstList,
        _ => ConstUseShape::NotConst,
    }
}

// ── SCR-07: planned ownership consumption ───────────────────────────────────

/// Plan-gated ownership answer for one HIR use site.
///
/// `Unplanned` means no plan with authoritative place coverage is attached
/// (absent plan, or a declaration-only hand-assembled plan); the legacy
/// emission then applies until that fallback is removed. When a structured
/// plan exists, every decided form is authoritative and a missing row fails
/// closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlannedUseForm {
    /// No representation plan attached; legacy emission applies.
    Unplanned,
    /// The plan decided this use site's Rust value form.
    Decided(ValueForm),
    /// The plan exists but this use site has no provable form.
    Undecided(CapabilityReason),
}

pub(crate) fn planned_use_form(codegen: &RustCodegen<'_>, hir_id: HirId) -> PlannedUseForm {
    match codegen.representation_plan() {
        // Declaration-only plan: body use sites stay unplanned (legacy
        // emission) until the structured builder supplies place coverage.
        Some(plan) if !plan.place_coverage_authoritative => PlannedUseForm::Unplanned,
        None => PlannedUseForm::Unplanned,
        Some(plan) => match plan.places.get(&hir_id) {
            Some(row) => match row.form {
                Ok(form) => PlannedUseForm::Decided(form),
                Err(reason) => PlannedUseForm::Undecided(reason),
            },
            None => PlannedUseForm::Undecided(CapabilityReason::MissingFact),
        },
    }
}

/// Emit `<Wrapper>::from(<expr>.clone())` when `target_ty` is a nominal union
/// wrapping a non-union member expression, preventing `Wrapper::from(x).clone()`
/// from moving `x` before `.clone()` runs (E0382). Returns `Ok(false)` when
/// the target is not a nominal union wrapper around a non-union value.
pub(crate) fn try_write_nominal_union_value_clone(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    target_ty: TypeId,
) -> Result<bool, CodegenError> {
    let Type::Union(members) = type_from_id(target_ty, emitter.types) else {
        return Ok(false);
    };
    if !crate::heritage::union_is_nominal(&members, emitter.types)
        || matches!(expr.kind, HirExpressionKind::Literal(_))
        || source_expr_is_union(emitter, expr, target_ty)
    {
        return Ok(false);
    }
    if members.iter().any(|member| {
        crate::types::type_is_function_value(*member, emitter.types)
            && source_expr_ty(emitter, expr)
                .is_some_and(|ty| emitter.types.is_assignable(ty, *member))
    }) {
        return Ok(false);
    }
    let wrapper = emitter
        .codegen
        .union_wrapper_name_for(&members, emitter.types);
    emitter.writer.write(&wrapper);
    emitter.writer.write("::from(");
    generate_expr_unwrapped(emitter, expr)?;
    emitter
        .writer
        .write(owned_clone_suffix(emitter.codegen, expr, emitter.types));
    emitter.writer.write(")");
    Ok(true)
}

/// Whether an owned field initializer emits its own duplicate at the use site.
pub(crate) fn owned_field_read_clones(
    emitter: &ExprEmitter<'_, '_>,
    init: &HirExpression,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Field(object, field) = &init.kind else {
        return Ok(false);
    };
    if access::field_is_shared(emitter, object, *field) {
        return Ok(access::field_load_needs_clone(emitter, object, *field));
    }
    Ok(planned_clone_at(emitter.codegen, init.id)?
        .unwrap_or_else(|| access::field_load_needs_clone(emitter, object, *field)))
}

/// Whether this use site appends `.clone()` (proven duplicate-then-own with
/// non-trivial duplication). `Ok(None)` = unplanned (caller decides).
pub(crate) fn planned_clone_at(
    codegen: &RustCodegen<'_>,
    hir_id: HirId,
) -> Result<Option<bool>, CodegenError> {
    match planned_use_form(codegen, hir_id) {
        PlannedUseForm::Unplanned => Ok(None),
        PlannedUseForm::Decided(ValueForm::Cloned) => Ok(Some(true)),
        PlannedUseForm::Decided(
            ValueForm::Owned
            | ValueForm::Moved
            | ValueForm::Copied
            | ValueForm::SharedBorrow
            | ValueForm::MutableBorrow
            | ValueForm::Reborrowed,
        ) => Ok(Some(false)),
        PlannedUseForm::Undecided(reason) => Err(planned_form_error(hir_id, reason)),
    }
}

/// A yielded named value must follow the same duplication decision as an
/// owned call argument. In particular, a generic loop-carried binding cannot
/// be moved into the yield slot on its first iteration.
pub(crate) fn generate_sync_yield_value(
    emitter: &mut ExprEmitter<'_, '_>,
    value: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.expr_unwrapped(value)?;
    if matches!(value.kind, HirExpressionKind::Path(_)) {
        let clones = match planned_clone_at(emitter.codegen, value.id)? {
            Some(planned) => planned,
            None => call::call_arg_clones_owned_path(emitter.codegen, value, emitter.types),
        };
        if clones {
            emitter
                .writer
                .write(owned_clone_suffix(emitter.codegen, value, emitter.types));
        }
    }
    Ok(())
}

/// Ownership-plan state for a call argument borrow prefix.
pub(crate) enum PlannedBorrowPrefix {
    Unplanned,
    Owned,
    Borrow(&'static str),
}

/// Borrow-prefix decision for one use site.
pub(crate) fn planned_borrow_prefix_at(
    codegen: &RustCodegen<'_>,
    hir_id: HirId,
) -> Result<PlannedBorrowPrefix, CodegenError> {
    match planned_use_form(codegen, hir_id) {
        PlannedUseForm::Unplanned => Ok(PlannedBorrowPrefix::Unplanned),
        PlannedUseForm::Decided(ValueForm::SharedBorrow) => Ok(PlannedBorrowPrefix::Borrow("&")),
        PlannedUseForm::Decided(ValueForm::MutableBorrow | ValueForm::Reborrowed) => {
            Ok(PlannedBorrowPrefix::Borrow("&mut "))
        }
        PlannedUseForm::Decided(
            ValueForm::Owned | ValueForm::Moved | ValueForm::Cloned | ValueForm::Copied,
        ) => Ok(PlannedBorrowPrefix::Owned),
        PlannedUseForm::Undecided(reason) => Err(planned_form_error(hir_id, reason)),
    }
}

/// Whether the plan proves this use site reads through a borrow carrier
/// (`(*place)` deref splice in path emission). `Ok(None)` = unplanned.
pub(crate) fn planned_borrowed_use_at(
    codegen: &RustCodegen<'_>,
    hir_id: HirId,
) -> Result<Option<bool>, CodegenError> {
    match planned_use_form(codegen, hir_id) {
        PlannedUseForm::Unplanned => Ok(None),
        PlannedUseForm::Decided(
            ValueForm::SharedBorrow | ValueForm::MutableBorrow | ValueForm::Reborrowed,
        ) => Ok(Some(true)),
        PlannedUseForm::Decided(
            ValueForm::Owned | ValueForm::Moved | ValueForm::Cloned | ValueForm::Copied,
        ) => Ok(Some(false)),
        PlannedUseForm::Undecided(reason) => Err(planned_form_error(hir_id, reason)),
    }
}

fn planned_form_error(hir_id: HirId, reason: CapabilityReason) -> CodegenError {
    CodegenError {
        message: format!("planned ownership form undecided at use site {hir_id:?}: {reason:?}"),
        args: vec![
            radix_diagnostics::DiagnosticArg::new("issue", "rust_planned_ownership_form_undecided"),
            radix_diagnostics::DiagnosticArg::new("reason", format!("{reason:?}")),
        ],
    }
}

/// Rust storage vs the owned Faber carrier at a use site.
///
/// Faber `textus` / `lista` are owned (`String`, `Vec<T>`). Some Rust
/// spellings are borrows (`&str`, `&'static [T]`). The three former
/// adapters — owned-text suffix, const-list suffix, list-append clone —
/// share this decision table instead of re-detecting the storage shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum UseSiteOwnership {
    /// Local/param already stored as the owned carrier.
    AlreadyOwned,
    /// `&str` / `&'static str` — adapt with `.to_string()` outside const items.
    BorrowedText,
    /// `&'static [T]` const list — adapt with the owned-list suffix.
    BorrowedConstList,
}

pub(super) fn use_site_ownership(
    emitter: &ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> UseSiteOwnership {
    if emitter.policy.in_const_item {
        return UseSiteOwnership::AlreadyOwned;
    }
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::String(_)) => {
            let bounded = expr.ty.is_some_and(|ty| {
                let inner = crate::type_shape::option_inner_or_self(ty, emitter.types);
                let (_, inner) = emitter.types.peel_access_marker(inner);
                matches!(
                    type_from_id(inner, emitter.types),
                    Type::BoundedString { .. }
                )
            });
            if bounded {
                UseSiteOwnership::AlreadyOwned
            } else {
                UseSiteOwnership::BorrowedText
            }
        }
        HirExpressionKind::Path(def_id) => match const_use_shape(emitter, *def_id, expr) {
            ConstUseShape::ConstText => UseSiteOwnership::BorrowedText,
            ConstUseShape::ConstList => UseSiteOwnership::BorrowedConstList,
            ConstUseShape::NotConst => UseSiteOwnership::AlreadyOwned,
        },
        HirExpressionKind::Field(object, _)
            if access::imported_namespace_const_is_static_str(emitter, object, expr.ty) =>
        {
            UseSiteOwnership::BorrowedText
        }
        _ => UseSiteOwnership::AlreadyOwned,
    }
}

/// Adapt a `&'static [T]` const list to the owned `Vec` the Faber `lista`
/// type uses outside const items.
fn write_const_list_owned_suffix(emitter: &mut ExprEmitter<'_, '_>, ty: Option<TypeId>) {
    let Some(ty) = ty else {
        return;
    };
    write_const_list_owned_suffix_for_type(emitter, ty);
}

fn write_const_list_owned_suffix_for_type(emitter: &mut ExprEmitter<'_, '_>, ty: TypeId) {
    let elem = match type_from_id(ty, emitter.types) {
        Type::Array(elem) => elem,
        // A const `octeti` is a `&'static [u8]` (D8.10); own it as `Vec<u8>`.
        Type::Primitive(Primitive::Bytes) => {
            emitter.writer.write(".to_vec()");
            return;
        }
        _ => return,
    };
    match type_from_id(elem, emitter.types) {
        Type::Primitive(Primitive::String) => {
            emitter
                .writer
                .write(".iter().map(|s| s.to_string()).collect::<Vec<_>>()");
        }
        Type::Array(_) => {
            emitter.writer.write(".iter().map(|r| r");
            write_const_list_owned_suffix_for_type(emitter, elem);
            emitter.writer.write(").collect::<Vec<_>>()");
        }
        _ => {
            emitter.writer.write(".to_vec()");
        }
    }
}

/// Placeholder marking where the copied expression goes inside a duplicate
/// template built by [`shared_collection_duplicate_parts`].
const COPY_SRC: &str = "@COPY_SRC@";

/// Whether `ty` contains a shared collection (`map`/`set` live behind
/// `Rc<RefCell<..>>`) at any collection depth.
pub(crate) fn type_contains_shared_collection(ty: TypeId, types: &TypeTable) -> bool {
    let mut ty = types.peel_access_marker(ty).1;
    loop {
        match type_from_id(ty, types) {
            Type::Alias(_, inner) => ty = inner,
            Type::Map(..) | Type::Set(_) => return true,
            Type::Array(element)
            | Type::RangedArray { element, .. }
            | Type::BoundedArray { element, .. }
            | Type::Queue(element)
            | Type::Stack(element)
            | Type::BoundedQueue { element, .. }
            | Type::BoundedStack { element, .. } => ty = types.peel_access_marker(element).1,
            _ => return false,
        }
    }
}

/// Build the prefix and suffix wrapped around a copied value so each shared
/// collection layer receives fresh `Rc<RefCell<..>>` storage.
pub(crate) fn shared_collection_duplicate_parts(
    codegen: &RustCodegen<'_>,
    ty: TypeId,
    types: &TypeTable,
) -> Result<(String, String), CodegenError> {
    let template = shared_collection_duplicate(codegen, ty, COPY_SRC, 0, types);
    let Some((prefix, suffix)) = template.split_once(COPY_SRC) else {
        return Err(CodegenError {
            message: "shared collection duplication template omitted its copy source".to_owned(),
            args: Vec::new(),
        });
    };
    Ok((prefix.to_owned(), suffix.to_owned()))
}

/// Duplicate a value known to contain a shared collection. Shared layers are
/// rebuilt recursively; ordinary collection elements use their normal clone.
pub(super) fn shared_collection_duplicate(
    codegen: &RustCodegen<'_>,
    ty: TypeId,
    x: &str,
    depth: usize,
    types: &TypeTable,
) -> String {
    let mut resolved = types.peel_access_marker(ty).1;
    let resolved = loop {
        match type_from_id(resolved, types) {
            Type::Alias(_, inner) => resolved = inner,
            _ => break resolved,
        }
    };
    let item = format!("__c{depth}");
    let duplicate_element = |element: TypeId| {
        if type_contains_shared_collection(element, types) {
            shared_collection_duplicate(codegen, element, &item, depth + 1, types)
        } else {
            format!("({item}).clone()")
        }
    };
    match type_from_id(resolved, types) {
        Type::Map(key, value) if type_contains_shared_collection(value, types) => {
            let collection = map_collection_to_rust(codegen, key, value, types);
            format!(
                "std::rc::Rc::new(std::cell::RefCell::new((*({x}).borrow()).iter().map(|(__k{depth}, {item})| (__k{depth}.clone(), {elem})).collect::<{collection}>()))",
                elem = duplicate_element(value)
            )
        }
        Type::Set(element) if type_contains_shared_collection(element, types) => format!(
            "std::rc::Rc::new(std::cell::RefCell::new((*({x}).borrow()).iter().map(|{item}| {elem}).collect::<std::collections::HashSet<_>>()))",
            elem = duplicate_element(element)
        ),
        Type::Map(..) | Type::Set(_) => {
            format!("std::rc::Rc::new(std::cell::RefCell::new((*({x}).borrow()).clone()))")
        }
        Type::Array(element) | Type::RangedArray { element, .. } => format!(
            "({x}).iter().map(|{item}| {elem}).collect::<Vec<_>>()",
            elem = duplicate_element(element)
        ),
        Type::BoundedArray { element, capacity } => {
            let element_rust = crate::types::type_to_rust(codegen, element, types);
            let capacity = crate::figura::format_figura(capacity, types, codegen.interner());
            format!(
                "faber::ListaN::<{element_rust}, {capacity}>::try_from(({x}).iter().map(|{item}| {elem}).collect::<Vec<_>>()).expect(\"a copy preserves the bounded list length\")",
                elem = duplicate_element(element)
            )
        }
        Type::Queue(element) => format!(
            "faber::Queue::from(({x}).iter().map(|{item}| {elem}).collect::<Vec<_>>())",
            elem = duplicate_element(element)
        ),
        Type::Stack(element) => format!(
            "faber::Stack::from(({x}).iter().map(|{item}| {elem}).collect::<Vec<_>>())",
            elem = duplicate_element(element)
        ),
        Type::BoundedQueue { element, capacity } => {
            let element_rust = crate::types::type_to_rust(codegen, element, types);
            let capacity = crate::figura::format_figura(capacity, types, codegen.interner());
            format!(
                "{{ let mut __d{depth} = faber::QueueN::<{element_rust}, {capacity}>::empty(); for {item} in ({x}).iter() {{ let _ = __d{depth}.appende({elem}); }} __d{depth} }}",
                elem = duplicate_element(element)
            )
        }
        Type::BoundedStack { element, capacity } => {
            let element_rust = crate::types::type_to_rust(codegen, element, types);
            let capacity = crate::figura::format_figura(capacity, types, codegen.interner());
            format!(
                "{{ let mut __d{depth} = faber::StackN::<{element_rust}, {capacity}>::empty(); for {item} in ({x}).iter() {{ let _ = __d{depth}.appende({elem}); }} __d{depth} }}",
                elem = duplicate_element(element)
            )
        }
        _ => format!("({x}).clone()"),
    }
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

fn ascii_source_ty(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> Option<TypeId> {
    if let HirExpressionKind::Path(def_id) = &expr.kind {
        return binding_or_expr_ty(emitter.codegen, *def_id, expr.ty);
    }
    if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Ascii(_))) {
        return Some(emitter.types.primitive(Primitive::Ascii));
    }
    expr.ty
}

fn generate_expr_as_optional_target(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    value_ty: TypeId,
) -> Result<(), CodegenError> {
    if expr_may_already_produce_option(emitter.codegen, expr, emitter.types) {
        // An optional source retains its own carrier even when type checking
        // paints the destination type on the expression. Mapping evaluates the
        // source once and preserves None during payload widening.
        if let Some(source) =
            source_expr_ty(emitter, expr).and_then(|ty| emitter.types.nullable_inner(ty))
            && matches!(
                type_from_id(value_ty, emitter.types),
                Type::Primitive(Primitive::String)
            )
            && emitter.types.ascii_payload_widens_to_textus(source)
        {
            emitter.writer.write("(");
            generate_expr_unwrapped(emitter, expr)?;
            emitter
                .writer
                .write(").as_ref().map(|value| value.to_string())");
            return Ok(());
        }
        if let Some(source) =
            source_expr_ty(emitter, expr).and_then(|ty| emitter.types.nullable_inner(ty))
            && radix_types::is_numeric_assignable(emitter.types, source, value_ty)
            && !emitter.types.equals(source, value_ty)
        {
            let source_rust = type_to_rust(emitter.codegen, source, emitter.types);
            let target_rust = type_to_rust(emitter.codegen, value_ty, emitter.types);
            let primitive = |ty: &str| {
                matches!(
                    ty,
                    "i8" | "i16"
                        | "i32"
                        | "i64"
                        | "i128"
                        | "u8"
                        | "u16"
                        | "u32"
                        | "u64"
                        | "u128"
                        | "f32"
                        | "f64"
                )
            };
            if source_rust != target_rust && primitive(&source_rust) && primitive(&target_rust) {
                emitter.writer.write("(");
                generate_expr_unwrapped(emitter, expr)?;
                emitter
                    .writer
                    .write(&format!(").map(|value| value as {target_rust})"));
                return Ok(());
            }
        }
        generate_expr_unwrapped(emitter, expr)?;
        return Ok(());
    }

    emitter.writer.write("Some(");
    generate_expr_as_type(emitter, expr, value_ty)?;
    emitter.writer.write(")");
    Ok(())
}

pub fn expr_may_already_produce_option(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Nil)
        | HirExpressionKind::OptionalChain(_, _)
        | HirExpressionKind::ReadLine => true,
        // An optional-typed extremum or first reduction yields `None` over an
        // empty source and builds its own `Some` (see `reduction.rs`).
        HirExpressionKind::Scan { .. } => false,
        HirExpressionKind::CarriedReduce { state_ty, .. } => state_ty
            .or(expr.ty)
            .is_some_and(|ty| type_is_option_or_none(ty, types)),
        HirExpressionKind::Reduction { op, .. } => match op {
            radix_hir::HirReductionOp::First
            | radix_hir::HirReductionOp::Max
            | radix_hir::HirReductionOp::Min
            | radix_hir::HirReductionOp::ArgMax
            | radix_hir::HirReductionOp::ArgMin => {
                expr.ty.is_some_and(|ty| type_is_option_or_none(ty, types))
            }
            _ => false,
        },
        HirExpressionKind::Path(def_id) => codegen.binding_type(*def_id).is_some_and(|ty| {
            type_is_option_or_none(ty, types) || {
                let (_, payload) = types.peel_access_marker(ty);
                type_is_option_or_none(payload, types)
            }
        }),
        HirExpressionKind::Conversion {
            source,
            target: HirConversionTarget::Type(target),
            implicit: Some(_),
            ..
        } if type_is_option_or_none(*target, types) => {
            expr_may_already_produce_option(codegen, source, types)
        }
        HirExpressionKind::CallDefault { default, .. } => {
            expr.ty.is_some_and(|ty| type_is_option_or_none(ty, types))
                || expr_may_already_produce_option(codegen, default, types)
        }
        HirExpressionKind::Ascribe { target, .. } => type_is_option_or_none(*target, types),
        HirExpressionKind::Call(callee, ..) => match callee.kind {
            HirExpressionKind::Path(def_id) if codegen.variant_info(def_id).is_some() => false,
            HirExpressionKind::Path(def_id) => codegen
                .function_return_ty(def_id)
                .or_else(|| {
                    codegen
                        .can_resolve_def(def_id)
                        .then(|| {
                            codegen.imported_namespace_function_effects(
                                def_id,
                                codegen.resolve_def(def_id),
                            )
                        })
                        .flatten()
                        .and_then(|effects| effects.ret_ty)
                })
                .or(expr.ty)
                .is_some_and(|ty| type_is_option_or_none(ty, types)),
            _ => expr.ty.is_some_and(|ty| type_is_option_or_none(ty, types)),
        },
        HirExpressionKind::Field(object, field) => {
            // Rust storage for sponte / T∪nihil fields is already `Option<_>`.
            // Plain non-optional fields are bare values even when returned into
            // a nullable function (must wrap with `Some(...)` at that boundary).
            field_access_already_option(codegen, object, *field, types)
        }
        // `maybe!.parent` is NonNull(object, Member(field)), not Field(NonNull(...)).
        HirExpressionKind::NonNull(object, HirNonNullKind::Member(field)) => {
            field_access_already_option(codegen, object, *field, types)
        }
        // MethodCall: prefer the method or namespace function's declared return type. Expected-type paint can mark a bare
        // `T` call as `Option<T>` when the enclosing function is optional.
        //
        // When lookup fails:
        // - namespace / library free-function style (`math.face_code_color`)
        //   → trust expr.ty so Option callees are not double-wrapped
        // - value receiver (`projection.multiplicata`) cross-unit
        //   → force wrap; paint makes expr.ty look optional for bare-T methods
        HirExpressionKind::MethodCall(receiver, method, ..) => {
            let namespace_return = if let HirExpressionKind::Path(receiver_def) = receiver.kind {
                codegen
                    .imported_namespace_identity(receiver_def, codegen.resolve_symbol(*method))
                    .and_then(|namespace| {
                        let name = codegen.resolve_symbol(*method);
                        let canonical = codegen.imported_member_canonical(namespace, name);
                        codegen
                            .imported_namespace_function_effects(namespace, canonical)
                            .or_else(|| {
                                codegen.imported_namespace_function_effects(namespace, name)
                            })
                            .and_then(|effects| effects.ret_ty)
                    })
            } else {
                None
            };
            if let Some(return_ty) = codegen
                .method_call_return_ty(receiver, *method)
                .or(namespace_return)
            {
                type_is_option_or_none(return_ty, types)
            } else if intrinsic_method_returns_option(codegen, receiver, *method, expr, types)
                || directional_view_method_returns_option(codegen, receiver, *method, types)
            {
                true
            } else if let HirExpressionKind::Path(receiver_def) = &receiver.kind {
                // Namespace free-function call (`math.face_code_color`) — receiver
                // is a library or local import binding, not a value genus.
                if codegen.is_library_binding(*receiver_def)
                    || codegen.imported_namespace_module(*receiver_def).is_some()
                {
                    expr.ty.is_some_and(|ty| type_is_option_or_none(ty, types))
                } else {
                    false
                }
            } else {
                false
            }
        }
        HirExpressionKind::Index(object, index) => {
            indexed_element_is_optional(codegen, object, index, types)
                .unwrap_or_else(|| expr.ty.is_some_and(|ty| type_is_option_or_none(ty, types)))
        }
        HirExpressionKind::NonNull(_, _) | HirExpressionKind::If { .. } => {
            expr.ty.is_some_and(|ty| type_is_option_or_none(ty, types))
        }
        // `a vel b` stays an `Option` exactly when the fallback already is one
        // (`.or(..)` / `match { __vel @ Some(_) => .., None => b }`).
        HirExpressionKind::Binary(HirBinOp::Coalesce, _, rhs) => {
            expr_may_already_produce_option(codegen, rhs, types)
        }
        // An awaited optional call resolves to its own `Option` payload; the
        // inner call arm already knows the callee's declared return type.
        HirExpressionKind::ReturnAwait(inner)
        | HirExpressionKind::Await(inner)
        | HirExpressionKind::Marked {
            marker: radix_hir::HirArgMarker::Copy,
            expr: inner,
        } => expr_may_already_produce_option(codegen, inner, types),
        _ => false,
    }
}

/// An ordinary index returns the element, not the `Option` used by Rust's
/// checked lookup. The expression type may be painted by its destination.
fn indexed_element_is_optional(
    codegen: &RustCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    types: &TypeTable,
) -> Option<bool> {
    if matches!(index.kind, HirExpressionKind::Range { .. })
        || index
            .ty
            .is_some_and(|ty| matches!(type_from_id(ty, types), Type::Range(..)))
    {
        return Some(false);
    }
    let mut ty = match object.kind {
        HirExpressionKind::Path(_)
            if expr_requires_narrowed_option_unwrap(codegen, types, object) =>
        {
            object.ty
        }
        HirExpressionKind::Path(def) => binding_or_expr_ty(codegen, def, object.ty),
        _ => object.ty,
    }?;
    loop {
        ty = types.peel_access_marker(ty).1;
        match type_from_id(ty, types) {
            Type::Ref(_, inner) | Type::Alias(_, inner) => ty = inner,
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::Vector(element, _)
            | Type::Map(_, element) => return Some(type_is_option_or_none(element, types)),
            _ => return None,
        }
    }
}

fn directional_view_method_returns_option(
    codegen: &RustCodegen<'_>,
    receiver: &HirExpression,
    method: Symbol,
    types: &TypeTable,
) -> bool {
    if IntrinsicId::from_canonical_key(codegen.resolve_symbol(method)) != Some(IntrinsicId::Get) {
        return false;
    }
    let Some(receiver_ty) = receiver.ty else {
        return false;
    };
    let Type::Applied(base, _) = type_from_id(receiver_ty, types) else {
        return false;
    };
    let Type::Struct(def_id) = type_from_id(base, types) else {
        return false;
    };
    codegen.frame_directional_view_kind(def_id) == Some("tuus")
}

fn intrinsic_method_returns_option(
    codegen: &RustCodegen<'_>,
    receiver: &HirExpression,
    method: Symbol,
    expr: &HirExpression,
    types: &TypeTable,
) -> bool {
    let HirExpressionKind::MethodCall(_, _, _, args, _) = &expr.kind else {
        return false;
    };
    let Some(receiver_type_id) = receiver.ty else {
        return false;
    };
    let method_name = codegen.resolve_symbol(method);
    // A length range whose minimum is one or more never returns none from an
    // end read (need 2fc3aac7).
    let never_empty = ranged_never_empty(receiver_type_id, types);
    intrinsics::lookup_method_for_type_id(receiver_type_id, types, method_name, args.len())
        .is_some_and(|entry| {
            !(never_empty && entry.reads_list_end())
                && matches!(
                    entry.return_kind,
                    IntrinsicReturnKind::OptionInner
                        | IntrinsicReturnKind::OptionValue
                        | IntrinsicReturnKind::OptionReceiver
                        | IntrinsicReturnKind::OptionInt
                        | IntrinsicReturnKind::OptionTextIndex
                        | IntrinsicReturnKind::OptionMatch
                        | IntrinsicReturnKind::OptionString
                )
        })
}

/// Whether `ty` is a list length range, which holds at least one element.
pub(crate) fn ranged_never_empty(ty: TypeId, types: &TypeTable) -> bool {
    let (_, payload) = types.peel_access_marker(ty);
    matches!(type_from_id(payload, types), Type::RangedArray { .. })
}

fn field_access_already_option(
    codegen: &RustCodegen<'_>,
    object: &HirExpression,
    field: radix_lexer::Symbol,
    types: &TypeTable,
) -> bool {
    let Some(object_ty) = field_access_object_ty(codegen, object, types) else {
        return false;
    };
    let Some(struct_def) = struct_def_id_for_option_check(object_ty, types) else {
        return false;
    };
    collection::struct_field_stores_option(codegen, struct_def, field, Some(object_ty), types)
}

/// Effective type of the object receiving a field load, peeling non-null /
/// optional wrappers so sponte storage is recognized after `!`.
fn field_access_object_ty(
    codegen: &RustCodegen<'_>,
    object: &HirExpression,
    types: &TypeTable,
) -> Option<TypeId> {
    match &object.kind {
        HirExpressionKind::NonNull(inner, _) => {
            let inner_ty = field_access_object_ty(codegen, inner, types).or(inner.ty)?;
            Some(option_inner_or_self(inner_ty, types))
        }
        HirExpressionKind::Path(def_id) => binding_or_expr_ty(codegen, *def_id, object.ty)
            .map(|ty| option_inner_or_self(ty, types)),
        _ => object.ty.map(|ty| option_inner_or_self(ty, types)),
    }
}

fn struct_def_id_for_option_check(type_id: TypeId, types: &TypeTable) -> Option<DefId> {
    match type_from_id(type_id, types) {
        Type::Struct(def_id) => Some(def_id),
        // Generic applications retain the wrapper, while field metadata is keyed by definition.
        Type::Applied(base, _) => struct_def_id_for_option_check(base, types),
        Type::Alias(_, resolved) => struct_def_id_for_option_check(resolved, types),
        Type::Ref(_, inner) => struct_def_id_for_option_check(inner, types),
        Type::Option(inner) => struct_def_id_for_option_check(inner, types),
        _ => None,
    }
}

#[cfg(test)]
#[path = "copy_into_test.rs"]
mod copy_into_test;

#[cfg(test)]
#[path = "const_use_shape_test.rs"]
mod const_use_shape_tests;

#[cfg(test)]
#[path = "use_site_ownership_test.rs"]
mod use_site_ownership_tests;

/// Path uses whose carrier is shared (operator ruling 2026-09-24: an unmarked
/// closure shares its enclosing scope). Returns `true` when the path was
/// written.
///
/// - A shared captured binding reads its cell: `name.get()` for `Rc<Cell>`.
///   Other `Rc<RefCell>` captures retain their mutable borrow; rebound alias
///   members use `borrow()` for value reads and `borrow_mut()` for places.
/// - A function-typed binding (`Rc<dyn Fn>`) used as a value is a reference
///   count bump (`name.clone()`), never a move; in callee position it is
///   invoked in place.
/// - A named function used as a value becomes `Rc::new(name)`.
fn write_shared_or_function_value_path(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
    expr: &HirExpression,
    callee: bool,
) -> bool {
    // A closure-private loop-binder cell is a bare `Cell`/`RefCell` moved into
    // the closure; read it the same way as a shared `Rc` cell.
    if let Some(kind) = emitter.codegen.closure_private_cell(def_id) {
        let name = emitter.codegen.resolve_def(def_id);
        match kind {
            crate::module::SharedCellKind::Cell => {
                emitter.writer.write(name);
                emitter.writer.write(".get()");
            }
            crate::module::SharedCellKind::RefCell => {
                emitter.writer.write("(*");
                emitter.writer.write(name);
                emitter.writer.write(".borrow())");
            }
        }
        return true;
    }
    if let Some(kind) = emitter.codegen.shared_capture(def_id) {
        let name = emitter.codegen.resolve_def(def_id);
        match kind {
            crate::module::SharedCellKind::Cell => {
                emitter.writer.write(name);
                emitter.writer.write(".get()");
            }
            crate::module::SharedCellKind::RefCell => {
                emitter.writer.write("(*");
                emitter.writer.write(name);
                emitter
                    .writer
                    .write(if emitter.codegen.is_rebound_alias_cell(def_id) {
                        ".borrow())"
                    } else {
                        ".borrow_mut())"
                    });
            }
        }
        return true;
    }
    if callee {
        return false;
    }
    let is_function_value = |ty: TypeId| crate::types::type_is_function_value(ty, emitter.types);
    if let Some(ty) = emitter.codegen.binding_type(def_id) {
        if !is_function_value(ty) || emitter.codegen.binding_is_borrowed_param(def_id) {
            return false;
        }
        emitter.writer.write(emitter.codegen.resolve_def(def_id));
        emitter.writer.write(".clone()");
        return true;
    }
    // WHY: a named function stored into an optional function type
    // (`let Op ∪ none f ← shout`) is typed at the option; the `Some` wrapper
    // comes from the store, so the path itself is still the `Rc` of the function.
    let is_optional_function_value = |ty: TypeId| {
        is_function_value(ty)
            || is_function_value(super::type_shape::option_inner_or_self(ty, emitter.types))
    };
    if emitter.codegen.function_params(def_id).is_some()
        && expr.ty.is_some_and(is_optional_function_value)
    {
        emitter.writer.write("std::rc::Rc::new(");
        emitter.writer.write(emitter.codegen.resolve_def(def_id));
        emitter.writer.write(")");
        return true;
    }
    false
}

/// Emit a rebound-alias member as a mutable place, where its shared cell must
/// remain exclusively borrowed for stores, `mut` arguments and mutating calls.
pub(super) fn write_rebound_alias_mutable_path(
    emitter: &mut ExprEmitter<'_, '_>,
    def_id: DefId,
) -> bool {
    if !emitter.codegen.is_rebound_alias_cell(def_id)
        || emitter.codegen.shared_capture(def_id) != Some(crate::module::SharedCellKind::RefCell)
    {
        return false;
    }
    emitter.writer.write("(*");
    emitter.writer.write(emitter.codegen.resolve_def(def_id));
    emitter.writer.write(".borrow_mut())");
    true
}

/// Emit a closure literal as a raw, non-escaping Rust closure (collection
/// callbacks and IIFE callees).
pub(crate) fn generate_raw_closure_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    params: &[HirParam],
    ret: Option<TypeId>,
    err_ty: Option<TypeId>,
    body: &HirExpression,
) -> Result<(), CodegenError> {
    generate_closure_expr(emitter, params, ret, err_ty, body)
}

impl ExprEmitter<'_, '_> {
    /// Emit a collection-callback argument: a closure literal stays a raw
    /// Rust closure (it never escapes the intrinsic); any other expression
    /// emits normally (a function-value path clones its `Rc`).
    pub(super) fn callback_expr(&mut self, expr: &HirExpression) -> Result<(), CodegenError> {
        if let HirExpressionKind::Closure(params, ret, err_ty, body) = &expr.kind {
            return generate_raw_closure_expr(self, params, *ret, *err_ty, body);
        }
        self.expr(expr)
    }
}

/// Expand a union or optional `TypeCheck` target into its tested constituents
/// (peeling aliases). Returns `None` for single non-union targets.
fn union_type_check_members(ty: TypeId, types: &TypeTable) -> Option<Vec<TypeId>> {
    match type_from_id(ty, types) {
        Type::Union(_) | Type::Option(_) => {
            let mut out = Vec::new();
            collect_rust_type_check_members(ty, types, 0, &mut out);
            Some(out)
        }
        _ => None,
    }
}

fn collect_rust_type_check_members(
    ty: TypeId,
    types: &TypeTable,
    depth: u8,
    out: &mut Vec<TypeId>,
) {
    if depth >= 8 {
        out.push(ty);
        return;
    }
    match type_from_id(ty, types) {
        Type::Union(members) => {
            for member in members {
                collect_rust_type_check_members(member, types, depth + 1, out);
            }
        }
        Type::Option(inner) => {
            collect_rust_type_check_members(inner, types, depth + 1, out);
            out.push(types.primitive(Primitive::None));
        }
        _ => out.push(ty),
    }
}

#[cfg(test)]
#[path = "../scribe_scriptum_parity_test.rs"]
mod scribe_scriptum_parity_test;
