//! Dispatch typed HIR expressions into the function builder's MIR operations.
//!
//! `HirExpressionLoweringVisitor` separates shape dispatch from the implementations in
//! `lower.rs`, `place.rs`, `aggregate.rs`, `control.rs`, `runtime.rs`, and `callable.rs`.
//! This file also handles a few boundary cases: static/imported constant reads, copy-into
//! and marked-copy intrinsics, and routing of pre-scanned device lane reductions.
//!
//! Input expressions must carry the semantic types required by their lowering routines;
//! definition IDs, symbols, conversion routes, and side tables must match the builder's
//! analyzed module and arenas. Function-local places/temps are meaningful only in this
//! builder; block-local value operands cannot be carried across newly emitted edges. Dispatch
//! uses analyzed routes before intrinsic conversion lowering and does not perform name
//! resolution or redo typechecking.
//!
//! Output is an operand plus mutations to function-local storage and CFG state, and possibly
//! synthetic functions/closure metadata. `Some(Unit)` represents an effect-only result;
//! `None` can mean failed lowering or an intentional control transfer such as throw/panic.
//! Even a returned operand does not prove the current block is open. The caller must use
//! the builder's frontier state, not the presence of a value, to decide whether to emit more.
//!
//! Unsupported forms and missing required facts generally append `MirError`s. Delegates
//! can also propagate `None` without another diagnostic, and mutations are not rolled back.
//! `lower.rs` owns final error rejection and MIR validation before interpreter, image, or
//! native consumers. Runtime/host effects are only represented here: lowering does not read
//! stdin, write program output, open resources, or launch the emitted calls.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for lowering
use super::*;
use radix_hir::HirCallArg;

impl FunctionBuilder<'_> {
    /// Emit a template-format intrinsic after evaluating arguments in order.
    ///
    /// `template` must belong to the context interner and have been checked against the argument
    /// list. The intrinsic always writes plain `textus`; a nullable expected result is constructed
    /// around that value only after formatting. Empty arguments are allowed; child/type failures
    /// return `None`.
    pub(super) fn lower_scriptum(
        &mut self,
        template: Symbol,
        args: &[HirExpression],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let mut lowered_args = Vec::with_capacity(args.len());
        for arg in args {
            lowered_args.push(self.lower_expr_value(arg)?);
        }
        let ty = self.expr_ty(expr)?;
        let text_ty = MirType::semantic(self.types.primitive(Primitive::String));
        let formatted =
            self.runtime_call_value(MirIntrinsic::FormatString { template }, lowered_args, text_ty, expr.span);
        if ty != text_ty && self.types.nullable_inner(ty.semantic_id()) == Some(text_ty.semantic_id()) {
            return Some(self.assign_temp(MirValueKind::Option(MirOptionOp::Some(formatted)), ty, expr.span));
        }
        Some(formatted)
    }
}

/// Expression-to-operand dispatch with overridable hooks for individual HIR shapes.
///
/// Callers provide analyzed HIR and coherent semantic context. The default dispatcher
/// borrows child expressions without evaluating them; each hook owns evaluation order,
/// storage, and any required control flow. `expr` normally denotes the entire expression,
/// supplying its result type and diagnostic span, rather than another child to evaluate.
///
/// Hooks return constants, places, or temps usable in the resulting CFG context. `Some`
/// is not a validation token or a guarantee of an open block. `None` means no usable
/// operand: implementations must distinguish diagnostics from intentional divergence in
/// their own state. Effect-only success uses the unit constant, not `None`.
///
/// The `FunctionBuilder` implementation appends MIR and `MirError`s to itself and does
/// not undo partial work on failure. Unsupported forms must be diagnosed rather than
/// replaced with fabricated values; shared type/identity preconditions apply to every
/// hook below. The dispatcher itself neither validates MIR nor executes runtime effects.
///
/// # Failure handling
///
/// All hooks share the operand/absence convention above; they do not return structured errors
/// directly. A `FunctionBuilder` caller must inspect the accumulated errors and control-flow
/// frontier as well as the `Option`. Required types are checked by the selected lowerer, not
/// by a universal pre-dispatch check: some literals and synthetic callees need no HIR type.
/// Child failures may leave storage, blocks, and diagnostics behind, so retrying another hook
/// on the same builder is not a general recovery mechanism.
pub trait HirExpressionLoweringVisitor {
    /// Select the hook for `expr` without eagerly visiting its children.
    ///
    /// Conversion routes take priority over interval clamps and intrinsic conversions;
    /// coalescing has its own hook so recovery evaluation need not be eager. Unhandled
    /// HIR variants reach `visit_unsupported_expr`. Returns the hook's operand/absence
    /// unchanged, including intentional divergence and any change of the CFG frontier.
    /// Empty argument, element, and arm lists are passed through for their hooks to interpret;
    /// the dispatcher neither infers missing facts nor installs a default result.
    fn lower_expr_value(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        self.dispatch_expr_value(expr)
    }

    /// Default expression dispatch; implementations override `lower_expr_value` to observe results.
    fn dispatch_expr_value(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.visit_path_expr(*def_id, expr),
            HirExpressionKind::Literal(literal) => self.visit_literal_expr(literal, expr),
            HirExpressionKind::Unary(op, operand) => self.visit_unary_expr(*op, operand, expr),
            HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs) => self.visit_coalesce_expr(lhs, rhs, expr),
            HirExpressionKind::Binary(op, lhs, rhs) => self.visit_binary_expr(*op, lhs, rhs, expr),
            HirExpressionKind::Call(callee, type_args, args, conversion) => {
                self.visit_call_expr(callee, type_args, args, *conversion, expr)
            }
            HirExpressionKind::CopyInto { target, value } => self.visit_copy_into_expr(target, value, expr),
            HirExpressionKind::SinkInto { sink, item } => self.visit_sink_into_expr(sink, item, expr),
            HirExpressionKind::MethodCall(receiver, method, generic_args, args, conversion) => {
                self.visit_method_call_expr(receiver, *method, generic_args, args, *conversion, expr)
            }
            HirExpressionKind::Field(object, name) => self.visit_field_expr(object, *name, expr),
            HirExpressionKind::Index(object, index) => self.visit_index_expr(object, index, expr),
            HirExpressionKind::OptionalChain(object, chain) => self.visit_optional_chain_expr(object, chain, expr),
            HirExpressionKind::NonNull(object, chain) => self.visit_non_null_expr(object, chain, expr),
            HirExpressionKind::Marked { expr: inner, .. } => self.visit_marked_expr(inner, expr),
            HirExpressionKind::Empty => self.visit_vacua_expr(expr),
            HirExpressionKind::Array(elements) => self.visit_array_expr(elements, expr),
            HirExpressionKind::Struct(def_id, fields) => self.visit_struct_expr(*def_id, fields, expr),
            HirExpressionKind::Tuple(items, _) => self.visit_tuple_expr(items, expr),
            HirExpressionKind::Ascribe { source, target, entries } => {
                self.visit_verte_expr(source, *target, entries.as_ref(), expr)
            }
            HirExpressionKind::FormatCall(template, args) => self.visit_scriptum_expr(*template, args, expr),
            HirExpressionKind::Format { value, spec } => self.visit_format_expr(value, *spec, expr),
            HirExpressionKind::Assert(cond, message) => self.visit_adfirma_expr(cond, message.as_deref(), expr),
            HirExpressionKind::Route { route, opener } => self.visit_ad_expr(*route, opener.as_deref(), expr),
            HirExpressionKind::Range { start, end, step, kind, .. } => {
                self.visit_interval_expr(start, end, step.as_deref(), *kind, expr)
            }
            HirExpressionKind::Conversion { source, target, params, recovery, route, implicit } => {
                if let Some(route) = route {
                    return self.visit_conversio_route_expr(source, route, recovery.as_deref(), expr);
                }
                let HirConversionTarget::Type(target_ty) = target;
                self.visit_conversio_expr(source, *target_ty, params, recovery.as_deref(), implicit.clone(), expr)
            }
            // Implicit widening shares the explicit conversion path; it introduces
            // neither conversion parameters nor a recovery expression.
            HirExpressionKind::Widen { operand, to, .. } => {
                self.visit_conversio_expr(operand, *to, &[], None, None, expr)
            }
            HirExpressionKind::Block(block) => self.visit_block_expr(block, expr),
            HirExpressionKind::If { cond, then_block, then_catch, else_block } => {
                self.visit_si_expr(cond, then_block, then_catch.as_deref(), else_block.as_ref(), expr)
            }
            HirExpressionKind::Match { scrutinees, arms, .. } => self.visit_discerne_expr(scrutinees, arms, expr),
            // The `filum` lane binder is declared metadata only for the host
            // form (runner semantics identical to the plain loop). The device
            // form's pre-scanned top-level lane region lowers in lane form.
            HirExpressionKind::For {
                mode,
                coordinates,
                binding,
                binding_name: name,
                iter,
                body: block,
                mutable,
                ..
            } => self.visit_itera_expr(*mode, coordinates, *binding, *name, *mutable, iter, block, expr),
            HirExpressionKind::ForLockstep { sources, coordinates, bindings, body, .. } => {
                self.visit_itera_lockstep_expr(sources, coordinates, bindings, body, expr)
            }
            HirExpressionKind::ForRange { ranges, bindings, body, mutable } => {
                self.visit_itera_range_expr(ranges, bindings, *mutable, body, expr)
            }
            HirExpressionKind::ForFields { source, name_binding, value_binding, steps, .. } => {
                self.visit_itera_campi_expr(source, *name_binding, *value_binding, steps, expr)
            }
            HirExpressionKind::MapFields { source, binder, additional, name_binding, steps, .. } => {
                self.visit_map_fields_expr(source, *binder, additional, *name_binding, steps, expr)
            }
            HirExpressionKind::Reduction {
                op,
                source,
                lockstep,
                coordinates,
                group,
                filum,
                binding,
                filter,
                body,
                identity,
                ..
            } => self.visit_reduction_expr(
                *op,
                source,
                lockstep,
                coordinates,
                group.as_deref(),
                *filum,
                binding.as_ref(),
                filter.as_deref(),
                body.as_ref(),
                identity.as_deref(),
                expr,
            ),
            HirExpressionKind::CarriedReduce { .. } => self.visit_carried_reduce_expr(expr),
            HirExpressionKind::Scan { .. } => self.visit_scan_expr(expr),
            HirExpressionKind::Sort { direction, source_mode, source, binding, body, .. } => {
                self.visit_sort_expr(*direction, *source_mode, source, binding.as_ref(), body.as_ref(), expr)
            }
            HirExpressionKind::SortKeys { source_mode, source, keys, range } => {
                self.visit_sort_keys_expr(*source_mode, source, keys, range.as_ref(), expr)
            }
            HirExpressionKind::ShapedCompare(compare) => self.visit_shaped_compare_expr(compare, expr),
            // `src ↠ U via … ⊥ d` keeps its container family and shape; the fallback runs the
            // same per-element `↦` the typed whole-shape conversion would, evaluating `src` once.
            HirExpressionKind::ShapedConversion(conversion) => self.visit_shaped_conversion_expr(conversion, expr),
            HirExpressionKind::ShapedConversionAssign(assignment) => {
                self.visit_shaped_conversion_assign_expr(assignment, expr)
            }
            HirExpressionKind::Handled { body, catch } => self.visit_handled_expr(body, catch, expr),
            HirExpressionKind::Trap(body) => self.visit_trap_expr(body, expr),
            HirExpressionKind::CallDefault { body, default, err_ty } => {
                self.visit_call_default_expr(body, default, *err_ty, expr)
            }
            HirExpressionKind::Assign(_, _) => self.visit_assignment_expr(expr),
            HirExpressionKind::ConversionAssign { .. } => self.visit_conversio_assign_expr(expr),
            HirExpressionKind::Ref(_, inner) => self.visit_ref_expr(inner, expr),
            HirExpressionKind::Deref(inner) => self.visit_deref_expr(inner, expr),
            HirExpressionKind::ReadLine => self.visit_read_all_expr(expr),
            HirExpressionKind::Closure(params, ret_ty, err_ty, body) => {
                self.visit_clausura_expr(params, ret_ty.as_ref(), err_ty.as_ref(), body, expr)
            }
            HirExpressionKind::Yield(inner) => self.visit_cede_expr(inner, expr),
            HirExpressionKind::Await(inner) => self.visit_await_expr(inner, expr),
            HirExpressionKind::ReturnAwait(inner) => self.visit_return_await_expr(inner, expr),
            HirExpressionKind::Throw(value) => self.visit_throw_expr(value, expr),
            HirExpressionKind::Panic(value) => self.visit_panic_expr(value, expr),
            HirExpressionKind::TypeCheck { positive, expr: inner, ty, .. } => {
                self.visit_type_check_expr(*positive, *ty, inner, expr)
            }
            HirExpressionKind::PointConstruct { space, target, fields } => {
                self.visit_point_construct_expr(space, *target, fields, expr)
            }
            other => self.visit_unsupported_expr(other, expr),
        }
    }

    /// Resolve a semantic definition to its binding, constant, or callable operand.
    ///
    /// `def_id` is already resolved in this module; this is not a textual-name lookup.
    fn visit_path_expr(&mut self, def_id: DefId, expr: &HirExpression) -> Option<MirOperand>;

    /// Materialize a literal using `expr`'s analyzed type and source span.
    ///
    /// The literal payload and any interned symbols must belong to the input arenas. The
    /// builder can directly represent some literals with no type; width-sensitive forms use
    /// the type to select their exact carrier rather than assuming a universal numeric width.
    fn visit_literal_expr(&mut self, literal: &HirLiteral, expr: &HirExpression) -> Option<MirOperand>;

    /// Lower a unary operation with its operand and the whole expression's result type.
    ///
    /// The hook, not the dispatcher, evaluates `operand` and selects scalar or lifted MIR.
    fn visit_unary_expr(&mut self, op: HirUnOp, operand: &HirExpression, expr: &HirExpression) -> Option<MirOperand>;

    /// Lower a non-coalescing binary expression without losing its evaluation rules.
    ///
    /// The hook handles short-circuit versus eager/lifted forms; dispatch does not evaluate
    /// `lhs` or `rhs` in advance. Coalescing is sent to `visit_coalesce_expr` instead.
    fn visit_binary_expr(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower optional fallback selection, or a pre-scanned coalesced grid reduction.
    ///
    /// Ordinary scalar fallback effects must run only on absence; grid reductions instead
    /// carry `rhs` as their identity. The builder distinguishes these using lane-region metadata.
    fn visit_coalesce_expr(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower a resolved call, preserving argument order, modes, and alternate exits.
    ///
    /// `type_args` is empty when no explicit type arguments are carried. `conversion` names
    /// the conversion arm for propagating a call's error to the enclosing function's error
    /// channel, not a conversion of its success result. `None` supplies no call-site arm;
    /// the builder can still consult registered error conversions. Failable calls may split
    /// the CFG rather than emit an ordinary call statement.
    fn visit_call_expr(
        &mut self,
        callee: &HirExpression,
        type_args: &[TypeId],
        args: &[HirCallArg],
        conversion: Option<DefId>,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Emit a copy into the target's existing tensor storage, not a rebinding.
    ///
    /// The builder evaluates `target` before `value`, once each, then emits `TensorCopyInto`.
    /// With the analyzed vacuum result type, success returns the unit constant.
    fn visit_copy_into_expr(
        &mut self,
        target: &HirExpression,
        value: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower insertion of `item` into the analyzed `sink` through the sink operation.
    ///
    /// The hook owns evaluation and provider/runtime selection; dispatch does not execute I/O.
    fn visit_sink_into_expr(
        &mut self,
        sink: &HirExpression,
        item: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower a method call using the analyzed receiver and interned method name.
    ///
    /// `generic_args` may be empty. `conversion` optionally carries the error-propagation
    /// conversion arm, as for direct calls; it does not convert the method's success result.
    fn visit_method_call_expr(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        generic_args: &[TypeId],
        args: &[HirCallArg],
        conversion: Option<DefId>,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Read a field, including constants that have no instance-storage projection.
    ///
    /// The builder checks local static initializers, imported static initializers, and imported
    /// module constants before ordinary field lowering. Missing local static initialization
    /// is diagnosed; otherwise the resolved initializer/value is lowered at the read site.
    /// These recognized type/module paths are metadata lookup keys, not evaluated receivers.
    /// An imported constant that cannot be materialized falls back to ordinary field lowering.
    fn visit_field_expr(&mut self, object: &HirExpression, name: Symbol, expr: &HirExpression) -> Option<MirOperand>;

    /// Lower an indexed read with the collection's analyzed indexing contract.
    ///
    /// The result may be a projected place or an intrinsic result; callers must not assume
    /// that every collection read becomes an MIR `Index` projection.
    fn visit_index_expr(
        &mut self,
        object: &HirExpression,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower the analyzed optional-chain operation without reading an absent payload.
    ///
    /// `chain` describes the operation to apply when `object` is present.
    fn visit_optional_chain_expr(
        &mut self,
        object: &HirExpression,
        chain: &HirOptionalChainKind,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower the analyzed non-null access or unwrap of `object`.
    ///
    /// `chain` selects the HIR access form; the hook owns the corresponding unwrap behavior.
    fn visit_non_null_expr(
        &mut self,
        object: &HirExpression,
        chain: &HirNonNullKind,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower a value-side copy marker as a deep duplicate of `inner`.
    ///
    /// The builder emits `Duplicate` with the outer expression's type; it does not merely
    /// forward the original place or rerun semantic ownership analysis.
    fn visit_marked_expr(&mut self, inner: &HirExpression, expr: &HirExpression) -> Option<MirOperand>;

    /// Construct the empty collection selected by `expr`'s analyzed type.
    ///
    /// This is not the unit/vacuum value; unsupported or missing collection types fail lowering.
    fn visit_vacua_expr(&mut self, expr: &HirExpression) -> Option<MirOperand>;

    /// Construct an array from source-ordered elements, retaining spread metadata.
    ///
    /// An empty element list is a legitimate typed aggregate, not missing analysis.
    fn visit_array_expr(&mut self, elements: &[HirArrayElement], expr: &HirExpression) -> Option<MirOperand>;

    /// Construct the resolved struct from named source field expressions.
    ///
    /// `def_id` identifies the struct in the collected field maps; omitted-field behavior
    /// belongs to aggregate lowering, not this dispatcher.
    fn visit_struct_expr(
        &mut self,
        def_id: DefId,
        fields: &[(Symbol, HirExpression)],
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Construct a typed tuple from its ordered items, including the empty tuple.
    fn visit_tuple_expr(&mut self, items: &[HirExpression], expr: &HirExpression) -> Option<MirOperand>;

    /// Lower aggregate construction/conversion into the analyzed `target` type.
    ///
    /// `entries == None` means no object-field list was carried, not an empty object list.
    /// The aggregate lowerer checks which source/target combinations need entries.
    fn visit_verte_expr(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        entries: Option<&Vec<HirObjectField>>,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower an interned interpolation template and its ordered substitution expressions.
    ///
    /// `template` must resolve in the matching interner; no substitutions is a valid list.
    fn visit_scriptum_expr(
        &mut self,
        template: Symbol,
        args: &[HirExpression],
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Format `value` using the interned, analyzed format specification `spec`.
    ///
    /// Formatting effects are represented by MIR, not performed by this hook at compile time.
    fn visit_format_expr(&mut self, value: &HirExpression, spec: Symbol, expr: &HirExpression) -> Option<MirOperand>;

    /// Lower an assertion, with an optional authored failure message.
    ///
    /// `message == None` omits the message operand, leaving default reporting to the runtime;
    /// it is not a missing type fact. The builder lowers the condition first, then eagerly
    /// lowers a supplied message even when the condition will succeed.
    fn visit_adfirma_expr(
        &mut self,
        cond: &HirExpression,
        message: Option<&HirExpression>,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Open a stream for an interned route string and optionally attach an opener value.
    ///
    /// `route` belongs to the matching interner, not a definition-ID namespace. The builder
    /// emits `SermoOpen` first; an opener is then lowered, converted to `valor`, and attached.
    /// `opener == None` leaves the stream without that attachment. Failed opener lowering
    /// does not remove the already emitted open call. No stream is opened by the compiler.
    fn visit_ad_expr(
        &mut self,
        route: Symbol,
        opener: Option<&HirExpression>,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Construct an interval with source-ordered endpoints and the supplied inclusion rule.
    ///
    /// `step == None` omits the explicit stride operand. Stride validity is checked where
    /// the window is consumed, not by this dispatch layer.
    fn visit_interval_expr(
        &mut self,
        start: &HirExpression,
        end: &HirExpression,
        step: Option<&HirExpression>,
        kind: HirRangeKind,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower a conversion without a preselected member-table/function route.
    ///
    /// `params` carries interned conversion parameters and may be empty. `recovery == None`
    /// leaves failure to the conversion's ordinary exit. `implicit` identifies a checked
    /// store boundary when present, not a second source expression. Device grid stores
    /// can consume that boundary without materializing a wide intermediate.
    fn visit_conversio_expr(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
        implicit: Option<radix_hir::HirStoreSite>,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower the member-table or registered-function route chosen by typechecking.
    ///
    /// `recovery` is evaluated on failure where the route supports it; absence uses the
    /// active alternate exit. The route is consumed as supplied, not selected again here.
    fn visit_conversio_route_expr(
        &mut self,
        source: &HirExpression,
        route: &radix_hir::HirConversionRoute,
        recovery: Option<&HirExpression>,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower `src ↠ U …` through the whole-shape conversion fallback.
    fn visit_shaped_conversion_expr(
        &mut self,
        conversion: &radix_hir::HirShapedConversion,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower `place ↞ src …` into the destination's element type.
    fn visit_shaped_conversion_assign_expr(
        &mut self,
        assignment: &radix_hir::HirShapedConversionAssign,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower a block's statements and optional tail into its expression result.
    ///
    /// The builder uses unit for vacuum blocks and a shared destination for other results;
    /// a missing tail is not a value for a non-vacuum result.
    fn visit_block_expr(&mut self, block: &HirBlock, expr: &HirExpression) -> Option<MirOperand>;

    /// Lower a conditional and merge normal result paths through storage when needed.
    ///
    /// `then_catch == None` means no handler. `else_block == None` is allowed for a
    /// statement-like result; value-producing conditionals require an else block, and the
    /// current builder rejects a handler on a value-producing then branch.
    fn visit_si_expr(
        &mut self,
        cond: &HirExpression,
        then_block: &HirBlock,
        then_catch: Option<&HirCatch>,
        else_block: Option<&HirBlock>,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower analyzed scrutinees and ordered pattern arms into control flow.
    ///
    /// Bindings and tests belong to pattern lowering; source arm order remains significant.
    /// The builder accepts literal switches and variant chains only for `vacuum` results;
    /// single-subject type-test arms additionally support block values. Unsupported shapes
    /// record errors rather than silently choosing a different pattern interpretation.
    fn visit_discerne_expr(
        &mut self,
        scrutinees: &[HirExpression],
        arms: &[HirMatchArm],
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower collection iteration or the pre-scanned device lane region.
    ///
    /// `coordinates` is the ordered coordinate-binder list; empty means no coordinate
    /// binders. `binding`/`name` identify the element local and `mutable` retains its HIR
    /// posture. Host iteration remains sequential; device dispatch depends on the region
    /// recorded before body lowering, not merely on the presence of a lane annotation.
    fn visit_itera_expr(
        &mut self,
        mode: HirForMode,
        coordinates: &[(DefId, Symbol)],
        binding: DefId,
        name: Symbol,
        mutable: bool,
        iter: &HirExpression,
        block: &HirBlock,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower coordinated iteration over the ordered source and binder lists.
    ///
    /// The lists must retain the arity and identities established by semantic analysis;
    /// the hook owns source evaluation, iteration control, and coordinate binding.
    fn visit_itera_lockstep_expr(
        &mut self,
        sources: &[HirExpression],
        coordinates: &[(DefId, Symbol)],
        bindings: &[(DefId, Symbol)],
        body: &HirBlock,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower a concrete field walk whose bodies typecheck already unrolled.
    ///
    /// `steps` carry one checked body clone per immediate instance field in the
    /// producer's order; the subject is evaluated once.
    fn visit_itera_campi_expr(
        &mut self,
        source: &HirExpression,
        name_binding: DefId,
        value_binding: DefId,
        steps: &[radix_hir::HirFieldStep],
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower the checked field terms of a map.
    fn visit_map_fields_expr(
        &mut self,
        source: &HirExpression,
        binder: DefId,
        additional: &[(HirExpression, DefId, Symbol)],
        name_binding: Option<(DefId, Symbol)>,
        steps: &[radix_hir::HirFieldStep],
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower iteration over analyzed ranges with their ordered binders.
    ///
    /// `mutable` is the HIR binder posture; range/binder correspondence comes from analysis.
    fn visit_itera_range_expr(
        &mut self,
        ranges: &[HirExpression],
        bindings: &[(DefId, Symbol)],
        mutable: bool,
        body: &HirBlock,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower a reduction using its analyzed source, binders, and optional region metadata.
    ///
    /// `group` supplies grouping when present; `filum` records an authored `thread lane`
    /// directive (a permission, not a binder). `binding` and `body` describe an explicit term
    /// computation; absence uses the reduction's implicit form. `identity` carries an explicit
    /// identity when present. `lockstep` carries additional joined sources; a non-empty list is
    /// refused by name because no lowering implements it. Device grid/declared forms and
    /// sequential folds are selected by the builder.
    fn visit_reduction_expr(
        &mut self,
        op: radix_hir::HirReductionOp,
        source: &HirExpression,
        lockstep: &[HirReductionLockstep],
        coordinates: &[(DefId, Symbol)],
        group: Option<&HirExpression>,
        filum: Option<radix_hir::HirFilumDirective>,
        binding: Option<&(DefId, Symbol)>,
        filter: Option<&HirExpression>,
        body: Option<&HirBlock>,
        identity: Option<&HirExpression>,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower a scan by inspecting the complete analyzed scan expression.
    ///
    /// The whole node retains scan-specific grouping and total metadata for `scan.rs`.
    fn visit_scan_expr(&mut self, expr: &HirExpression) -> Option<MirOperand>;

    /// Lower sorting with the analyzed direction and map-key/value source mode.
    ///
    /// `binding` and `body` jointly describe an optional key computation; their absence
    /// means no explicit keyed body. The hook owns evaluation and temporary storage.
    fn visit_sort_expr(
        &mut self,
        direction: radix_hir::HirSortDirection,
        source_mode: radix_hir::HirSortSource,
        source: &HirExpression,
        binding: Option<&(DefId, Symbol)>,
        body: Option<&HirBlock>,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower triangle-keyed sorting (`sort from|ref <source> by [<key> <triangle>, ...]`).
    ///
    /// Trailing observation ranges remain explicitly refused pending #4983.
    fn visit_sort_keys_expr(
        &mut self,
        source_mode: radix_hir::HirSortSource,
        source: &HirExpression,
        keys: &[radix_hir::HirSortKey],
        range: Option<&radix_hir::HirSortRange>,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower an internal fused whole-shape comparison reduction into `MirIntrinsic::ShapedCompare`.
    ///
    /// Evaluates operands once in source order and yields scalar `bool` without a mask buffer.
    fn visit_shaped_compare_expr(
        &mut self,
        compare: &radix_types::shaped_compare::ShapedCompare<Box<HirExpression>>,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Lower a body with a `cape` alternate-exit handler.
    ///
    /// The current builder supports the statement-like/vacuum result only and diagnoses
    /// value-producing handled expressions instead of fabricating a joined value.
    fn visit_handled_expr(&mut self, body: &HirBlock, catch: &HirCatch, expr: &HirExpression) -> Option<MirOperand>;

    /// Lower a capture boundary that packages a body's normal or alternate result.
    ///
    /// The builder's trap stack and capture depth determine which failures are captured;
    /// this is not a catch for runtime panics.
    fn visit_trap_expr(&mut self, body: &HirBlock, expr: &HirExpression) -> Option<MirOperand>;

    /// Lower a failable body with a recovery expression evaluated only on failure.
    ///
    /// `err_ty` carries the analyzed alternate-channel type; its absence is diagnosed on
    /// the ordinary call-default path. Kernel lowering instead admits only checked tensor
    /// reads and emits a bounds-based select without unwinding.
    fn visit_call_default_expr(
        &mut self,
        body: &HirBlock,
        default: &HirExpression,
        err_ty: Option<radix_semantic_core::TypeId>,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Preserve the addressable place of `inner` for a shallow reference.
    ///
    /// Semantic borrow/access checks must already have run; the builder does not repeat them.
    fn visit_ref_expr(&mut self, inner: &HirExpression, expr: &HirExpression) -> Option<MirOperand>;

    /// Read a shallow reference using the outer expression's result type.
    ///
    /// The builder materializes place operands into a temp and forwards other operands.
    fn visit_deref_expr(&mut self, inner: &HirExpression, expr: &HirExpression) -> Option<MirOperand>;

    /// Emit the whole-input stdin-read intrinsic for the HIR read expression.
    ///
    /// No input is read during lowering.
    fn visit_read_all_expr(&mut self, expr: &HirExpression) -> Option<MirOperand>;

    /// Lower a closure to a synthetic function and, when needed, a capture environment.
    ///
    /// `ret_ty == None` requests the lowerer's inferred closure result type. `err_ty == None`
    /// means no declared alternate exit. Parameters and body must share the analyzed IDs;
    /// new functions and environment metadata accumulate in the builder alongside the operand.
    fn visit_clausura_expr(
        &mut self,
        params: &[radix_hir::HirParam],
        ret_ty: Option<&radix_semantic_core::TypeId>,
        err_ty: Option<&radix_semantic_core::TypeId>,
        body: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand>;

    /// Emit a yield intrinsic for `inner`, retaining the analyzed outer result type.
    fn visit_cede_expr(&mut self, inner: &HirExpression, expr: &HirExpression) -> Option<MirOperand>;

    /// Evaluate an awaited payload carrier for effects and return unit, discarding its value.
    fn visit_await_expr(&mut self, inner: &HirExpression, expr: &HirExpression) -> Option<MirOperand>;

    /// Materialize an awaited success payload for an enclosing return.
    ///
    /// The builder returns unit for a vacuum payload; this hook itself does not emit the
    /// enclosing function's return terminator.
    fn visit_return_await_expr(&mut self, inner: &HirExpression, expr: &HirExpression) -> Option<MirOperand>;

    /// Lower the complete assignment with its store/transfer semantics.
    ///
    /// Pass the original HIR node so target evaluation and any tensor writeback are not
    /// split into unrelated reads by the dispatcher.
    fn visit_assignment_expr(&mut self, expr: &HirExpression) -> Option<MirOperand>;

    /// Lower a compound conversion assignment using the complete analyzed store node.
    ///
    /// The hook owns the destination seam and conversion failure behavior together.
    fn visit_conversio_assign_expr(&mut self, expr: &HirExpression) -> Option<MirOperand>;

    /// Transfer `value` through the innermost capture/handler or the function error return.
    ///
    /// The builder returns `None` after a successful control transfer. With no permitted
    /// alternate exit it records an unsupported error instead; `None` alone cannot distinguish
    /// the two outcomes.
    fn visit_throw_expr(&mut self, value: &HirExpression, expr: &HirExpression) -> Option<MirOperand>;

    /// Emit a runtime panic and seal the current path unreachable.
    ///
    /// The builder returns `None`; this represents divergence, not a compiler panic.
    fn visit_panic_expr(&mut self, value: &HirExpression, expr: &HirExpression) -> Option<MirOperand>;

    /// Test an analyzed value against a semantic type with the requested polarity.
    ///
    /// Here `expr` is the tested child and `outer` supplies the result type/span. `positive`
    /// selects membership versus its negation; null tests use the presence-test lowering.
    fn visit_type_check_expr(
        &mut self,
        positive: bool,
        ty: TypeId,
        expr: &HirExpression,
        outer: &HirExpression,
    ) -> Option<MirOperand>;

    /// Reject a HIR form with no supported expression-lowering hook.
    ///
    /// The builder appends an unsupported `MirError` naming `kind` at `expr.span`, returns
    /// `None`, and never substitutes a placeholder operand.
    fn visit_unsupported_expr(&mut self, kind: &HirExpressionKind, expr: &HirExpression) -> Option<MirOperand>;

    /// Lower a carried-state reduction expression (`CarriedReduce`) as an inline CFG fold.
    fn visit_carried_reduce_expr(&mut self, expr: &HirExpression) -> Option<MirOperand>;

    /// Lower a checked `point<S> { ... } [from p]` construction expression.
    fn visit_point_construct_expr(
        &mut self,
        space: &radix_hir::HirSpaceExpr,
        target: TypeId,
        fields: &[radix_hir::HirObjectField],
        expr: &HirExpression,
    ) -> Option<MirOperand>;
}

impl HirExpressionLoweringVisitor for FunctionBuilder<'_> {
    // Shape-only hooks below delegate to the owning lowerer. The few overrides with
    // dispatch logic must run before delegation to avoid emitting the wrong operation.
    fn visit_path_expr(&mut self, def_id: DefId, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_path(def_id, expr)
    }

    fn lower_expr_value(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        let obligation = self
            .context
            .shapes
            .point_membership_checks
            .get(&expr.id)
            .cloned();
        if let Some(obligation) = &obligation
            && self.is_device_lowering()
        {
            self.errors.push(MirError::not_yet(
                obligation.span,
                "device runtime checked point destination membership",
            ));
            return None;
        }
        let operand = self.dispatch_expr_value(expr);
        let operand = match (operand, obligation) {
            (Some(value), Some(obligation)) if self.current_is_open() => {
                self.enforce_point_store_membership(value, expr, &obligation)
            }
            (operand, _) => operand,
        };
        self.record_proven_expr_temp(expr, &operand);
        operand
    }

    fn visit_literal_expr(&mut self, literal: &HirLiteral, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_literal(literal, expr.ty, expr.span)
    }

    fn visit_unary_expr(&mut self, op: HirUnOp, operand: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_unary(op, operand, expr)
    }

    fn visit_binary_expr(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_binary(op, lhs, rhs, expr)
    }

    /// Prefer the pre-scanned grid region, where `rhs` is an identity rather than a fallback;
    /// a device reduction nested in a lane loop takes `rhs` the same way.
    fn visit_coalesce_expr(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        // In a grid node the fallback is the identity contribution for inactive lanes,
        // not an ordinary optional-value operation performed after the reduction.
        if self.is_lane_region(expr) {
            return self.lower_grid_reduce_coalesce(lhs, rhs, expr, MirFilumForm::Grid);
        }
        // A `thread lane` reduction nested in a lane loop takes the fallback the same way: it
        // fills only an empty source, and no optional value exists on the device.
        if self.is_device_lowering()
            && self.device.lane.is_some()
            && matches!(
                &lhs.kind,
                HirExpressionKind::Reduction { filum: Some(_), group: None, op, .. }
                    if !matches!(op, radix_hir::HirReductionOp::First | radix_hir::HirReductionOp::Param(_))
            )
        {
            return self.lower_grid_reduce_coalesce(lhs, rhs, expr, MirFilumForm::Nested);
        }
        self.lower_coalesce(lhs, rhs, expr)
    }

    fn visit_call_expr(
        &mut self,
        callee: &HirExpression,
        type_args: &[TypeId],
        args: &[HirCallArg],
        conversion: Option<DefId>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_call(callee, type_args, args, conversion, expr)
    }

    /// Emit a destination-preserving tensor copy with left-to-right operand evaluation.
    ///
    /// The analyzed result must be `vacuum`; child/type failure retains earlier emission.
    fn visit_copy_into_expr(
        &mut self,
        target: &HirExpression,
        value: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_tensor_window(target) {
            return self.lower_tensor_window_copy_into(target, value, expr);
        }
        // Keep the destination before the source in evaluation order. Reusing its
        // storage is the point of this operation; assigning a new tensor would rebind it.
        // The vacuum runtime-call helper returns unit rather than a value destination.
        let target_operand = self.lower_expr_value(target)?;
        let value_operand = self.lower_expr_value(value)?;
        let vacuum = self.expr_ty(expr)?;
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorCopyInto),
            vec![target_operand, value_operand],
            vacuum,
            expr.span,
        ))
    }

    fn visit_sink_into_expr(
        &mut self,
        sink: &HirExpression,
        item: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_sink_into(sink, item, expr)
    }

    fn visit_method_call_expr(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        generic_args: &[TypeId],
        args: &[HirCallArg],
        conversion: Option<DefId>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_method_call(receiver, method, generic_args, args, conversion, expr)
    }

    /// Resolve compile-time field values before attempting an instance projection.
    ///
    /// A recognized initializer is lowered at each read site; no static storage is created.
    fn visit_field_expr(&mut self, object: &HirExpression, name: Symbol, expr: &HirExpression) -> Option<MirOperand> {
        if let Some(obj_ty) = object.ty
            && let Type::Point(space) = self.normalized_type(obj_ty)
            && self.types.is_binder_ref(space)
        {
            if self.types.is_dependent_sum_ref(space) {
                return self.lower_dependent_sum_field_read(object, name, expr);
            }
            self.errors
                .push(MirError::not_yet(expr.span, "dependent sum projection"));
            return None;
        }
        // A const-member (`fixum`) read through the type name (`Tab.Z`) is the
        // field's folded initializer: statics are not instance storage, so no
        // projection exists to lower.
        if let HirExpressionKind::Path(def_id) = &object.kind
            && let Some(field) = self
                .context
                .frozen
                .consts
                .static_fields
                .get(&(*def_id, name))
                .copied()
        {
            let Some(init) = field.init.as_ref() else {
                self.errors
                    .push(MirError::unsupported(expr.span, "static field read without an initializer"));
                return None;
            };
            if self.aux.static_field_stack.contains(&(*def_id, name)) {
                self.errors
                    // language: a class constant cannot depend on itself
                    .push(MirError::impossible(expr.span, "class constant that depends on itself"));
                return None;
            }
            self.aux.static_field_stack.push((*def_id, name));
            let value = self.lower_expr_value(init);
            self.aux.static_field_stack.pop();
            return value;
        }
        // The same read through an imported genus (`module.Tab.Z`): the field's
        // initializer comes from the file interface.
        if let HirExpressionKind::Path(def_id) = &object.kind
            && let Some(init) = self
                .context
                .frozen
                .consts
                .imported_static_fields
                .get(&(*def_id, name))
                .cloned()
        {
            return self.lower_expr_value(&init);
        }
        // A folded imported module constant (`module.NAME`) read without a
        // package link: the interface's value is the read.
        if let HirExpressionKind::Path(def_id) = &object.kind
            && let Some(value) = self
                .context
                .frozen
                .consts
                .imported_constants
                .get(&(*def_id, name))
                .cloned()
            && let Some(operand) = self.lower_imported_constant(&value, expr)
        {
            return Some(operand);
        }
        self.lower_field(object, name, expr)
    }

    fn visit_index_expr(
        &mut self,
        object: &HirExpression,
        index: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_index(object, index, expr)
    }

    fn visit_optional_chain_expr(
        &mut self,
        object: &HirExpression,
        chain: &HirOptionalChainKind,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_optional_chain(object, chain, expr)
    }

    fn visit_non_null_expr(
        &mut self,
        object: &HirExpression,
        chain: &HirNonNullKind,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_non_null(object, chain, expr)
    }

    /// Duplicate the operand deeply instead of exposing the original storage as the result.
    fn visit_marked_expr(&mut self, inner: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        // Value-side `copy` (`b ← copy c`): deep-duplicate the operand, the
        // same `Duplicate` a `copy` binding or `copy` argument stores.
        let source = self.lower_expr_value(inner)?;
        let ty = self.expr_ty(expr)?;
        let payload = self.types.peel_access_marker(ty.semantic_id()).1;
        Some(self.runtime_call_value(MirIntrinsic::Duplicate, vec![source], MirType::semantic(payload), expr.span))
    }

    fn visit_vacua_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_vacua(expr)
    }

    fn visit_array_expr(&mut self, elements: &[HirArrayElement], expr: &HirExpression) -> Option<MirOperand> {
        self.lower_array(elements, expr, MirAggregateKind::Array)
    }

    fn visit_struct_expr(
        &mut self,
        def_id: DefId,
        fields: &[(Symbol, HirExpression)],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_struct_literal(def_id, fields, expr)
    }

    fn visit_tuple_expr(&mut self, items: &[HirExpression], expr: &HirExpression) -> Option<MirOperand> {
        self.lower_tuple(items, expr)
    }

    fn visit_verte_expr(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        entries: Option<&Vec<HirObjectField>>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_verte(source, target, entries, expr)
    }

    fn visit_scriptum_expr(
        &mut self,
        template: Symbol,
        args: &[HirExpression],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_scriptum(template, args, expr)
    }

    fn visit_format_expr(&mut self, value: &HirExpression, spec: Symbol, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_format(value, spec, expr)
    }

    fn visit_adfirma_expr(
        &mut self,
        cond: &HirExpression,
        message: Option<&HirExpression>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_adfirma(cond, message, expr)
    }

    fn visit_ad_expr(
        &mut self,
        route: Symbol,
        opener: Option<&HirExpression>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_ad_expr(route, opener, expr)
    }

    fn visit_interval_expr(
        &mut self,
        start: &HirExpression,
        end: &HirExpression,
        step: Option<&HirExpression>,
        kind: HirRangeKind,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_interval_expr(start, end, step, kind, expr)
    }

    /// Let admitted device stores supply their cell type before ordinary conversion lowering.
    ///
    /// The outer `Option` from grid lowering distinguishes a non-applicable route from an
    /// attempted route whose inner result can fail; only non-applicability falls through.
    fn visit_conversio_expr(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
        implicit: Option<radix_hir::HirStoreSite>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        // The admitted store boundary supplies the cell type to the grid node itself;
        // lowering the reduction wide and then converting would add a device error path.
        // An explicit annotation to the reduction's own type is the same boundary.
        if (implicit.is_some() || source.ty == Some(target))
            && recovery.is_none()
            && self.is_lane_region(expr)
            && let Some(lowered) = self.lower_grid_reduce_store(source, expr)
        {
            return lowered.ok();
        }
        self.lower_conversio(source, target, params, recovery, implicit, expr)
    }

    fn visit_conversio_route_expr(
        &mut self,
        source: &HirExpression,
        route: &radix_hir::HirConversionRoute,
        recovery: Option<&HirExpression>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_conversio_route(source, route, recovery, expr)
    }

    fn visit_shaped_conversion_expr(
        &mut self,
        conversion: &radix_hir::HirShapedConversion,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let target = self.expr_ty(expr)?.semantic_id();
        self.lower_conversio(
            &conversion.source,
            target,
            &conversion.params,
            conversion.recovery.as_deref(),
            None,
            expr,
        )
    }

    fn visit_shaped_conversion_assign_expr(
        &mut self,
        assignment: &radix_hir::HirShapedConversionAssign,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_shaped_conversion_assign(assignment, expr)
    }

    fn visit_block_expr(&mut self, block: &HirBlock, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_block_expr(block, expr)
    }

    fn visit_si_expr(
        &mut self,
        cond: &HirExpression,
        then_block: &HirBlock,
        then_catch: Option<&HirCatch>,
        else_block: Option<&HirBlock>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_si_expr(cond, then_block, then_catch, else_block, expr)
    }

    fn visit_discerne_expr(
        &mut self,
        scrutinees: &[HirExpression],
        arms: &[HirMatchArm],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_discerne_expr(scrutinees, arms, expr)
    }

    fn visit_itera_expr(
        &mut self,
        mode: HirForMode,
        coordinates: &[(DefId, Symbol)],
        binding: DefId,
        name: Symbol,
        mutable: bool,
        iter: &HirExpression,
        block: &HirBlock,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if self.is_device_lowering() {
            if let Some(result) = self.lower_comma_range_product(expr) {
                return result;
            }
            if let Some(result) = self.lower_coordinate_range_product(expr) {
                return result;
            }
        } else if let Some(result) = self.lower_coordinate_range_product(expr) {
            return result;
        }
        self.lower_itera_expr(mode, coordinates, binding, name, mutable, iter, block, expr)
    }

    fn visit_itera_lockstep_expr(
        &mut self,
        sources: &[HirExpression],
        coordinates: &[(DefId, Symbol)],
        bindings: &[(DefId, Symbol)],
        body: &HirBlock,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if let Some(result) = self.lower_comma_lockstep_product(expr) {
            return result;
        }
        self.lower_itera_lockstep_expr(sources, coordinates, bindings, body, expr)
    }

    fn visit_itera_range_expr(
        &mut self,
        ranges: &[HirExpression],
        bindings: &[(DefId, Symbol)],
        mutable: bool,
        body: &HirBlock,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_itera_range_expr(ranges, bindings, mutable, body, expr)
    }

    fn visit_itera_campi_expr(
        &mut self,
        source: &HirExpression,
        name_binding: DefId,
        value_binding: DefId,
        steps: &[radix_hir::HirFieldStep],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_itera_campi_expr(source, name_binding, value_binding, steps, expr)
    }

    fn visit_map_fields_expr(
        &mut self,
        source: &HirExpression,
        binder: DefId,
        additional: &[(HirExpression, DefId, Symbol)],
        name_binding: Option<(DefId, Symbol)>,
        steps: &[radix_hir::HirFieldStep],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if source
            .ty
            .is_some_and(|ty| matches!(self.normalized_type(ty), Type::Space(_)))
        {
            return self.lower_space_map_expr(source, expr);
        }
        self.lower_map_fields_expr(source, binder, additional, name_binding, steps, expr)
    }

    fn visit_handled_expr(&mut self, body: &HirBlock, catch: &HirCatch, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_handled_expr(body, catch, expr)
    }

    fn visit_trap_expr(&mut self, body: &HirBlock, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_trap_expr(body, expr)
    }

    fn visit_call_default_expr(
        &mut self,
        body: &HirBlock,
        default: &HirExpression,
        err_ty: Option<radix_semantic_core::TypeId>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_call_default_expr(body, default, err_ty, expr)
    }

    fn visit_ref_expr(&mut self, inner: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_ref(inner, expr)
    }

    fn visit_deref_expr(&mut self, inner: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_deref(inner, expr)
    }

    fn visit_read_all_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_read_all(expr)
    }

    fn visit_clausura_expr(
        &mut self,
        params: &[radix_hir::HirParam],
        ret_ty: Option<&radix_semantic_core::TypeId>,
        err_ty: Option<&radix_semantic_core::TypeId>,
        body: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_clausura_expr(params, ret_ty, err_ty, body, expr)
    }

    fn visit_cede_expr(&mut self, inner: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_cede_expr(inner, expr)
    }

    fn visit_await_expr(&mut self, inner: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_await_expr(inner, expr)
    }

    fn visit_return_await_expr(&mut self, inner: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_return_await_expr(inner, expr)
    }

    fn visit_assignment_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_assignment_expr(expr)
    }

    fn visit_conversio_assign_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_conversio_assign_expr(expr)
    }

    fn visit_throw_expr(&mut self, value: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_iace(value, expr.span)
    }

    fn visit_panic_expr(&mut self, value: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_mori(value, expr.span)
    }

    fn visit_type_check_expr(
        &mut self,
        positive: bool,
        ty: TypeId,
        expr: &HirExpression,
        outer: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_type_check(positive, ty, expr, outer)
    }

    fn visit_reduction_expr(
        &mut self,
        op: radix_hir::HirReductionOp,
        source: &HirExpression,
        lockstep: &[HirReductionLockstep],
        coordinates: &[(DefId, Symbol)],
        group: Option<&HirExpression>,
        filum: Option<radix_hir::HirFilumDirective>,
        binding: Option<&(DefId, Symbol)>,
        filter: Option<&HirExpression>,
        body: Option<&HirBlock>,
        identity: Option<&HirExpression>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if matches!(op, radix_hir::HirReductionOp::Param(_)) {
            self.errors
                .push(MirError::not_yet(expr.span, "parameterized reduction operator"));
            return None;
        }
        // A nonempty binder-conversion prelude lowers on the sequential fold and the
        // range walk: the primary raw binder rides on `raw_binding` when the primary
        // binder is converted, and each converted lockstep binder carries its raw
        // member as its own conversion operand. A raw binder with no prelude stays
        // half-shaped and refuses by name before any lowering runs.
        let conversion = match &expr.kind {
            HirExpressionKind::Reduction { prelude, raw_binding, .. } if !prelude.is_empty() => {
                Some((prelude.as_slice(), raw_binding.as_ref()))
            }
            HirExpressionKind::Reduction { raw_binding: Some(_), .. } => {
                self.errors
                    .push(MirError::not_yet(expr.span, "reduction binder conversion prelude"));
                return None;
            }
            _ => None,
        };
        self.lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
            op,
            source,
            lockstep,
            coordinates,
            group,
            filum,
            binding,
            filter,
            body,
            identity,
            conversion,
            expr,
        })
    }
    fn visit_scan_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_scan_expr(expr)
    }

    fn visit_sort_expr(
        &mut self,
        direction: radix_hir::HirSortDirection,
        source_mode: radix_hir::HirSortSource,
        source: &HirExpression,
        binding: Option<&(DefId, Symbol)>,
        body: Option<&HirBlock>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_sort_expr(direction, source_mode, source, binding, body, expr)
    }

    fn visit_sort_keys_expr(
        &mut self,
        source_mode: radix_hir::HirSortSource,
        source: &HirExpression,
        keys: &[radix_hir::HirSortKey],
        range: Option<&radix_hir::HirSortRange>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_sort_keys_expr(source_mode, source, keys, range, expr)
    }

    fn visit_shaped_compare_expr(
        &mut self,
        compare: &radix_types::shaped_compare::ShapedCompare<Box<HirExpression>>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_shaped_compare_expr(compare, expr)
    }

    fn visit_unsupported_expr(&mut self, kind: &HirExpressionKind, expr: &HirExpression) -> Option<MirOperand> {
        self.errors
            .push(MirError::not_yet(expr.span, unsupported_expr_kind_name(kind)));
        None
    }

    fn visit_carried_reduce_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        self.lower_carried_reduce_expr(expr)
    }

    fn visit_point_construct_expr(
        &mut self,
        space: &radix_hir::HirSpaceExpr,
        target: TypeId,
        fields: &[radix_hir::HirObjectField],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        self.lower_point_construct(space, target, fields, expr)
    }
}
