//! Scan declarations and synthetic term/key functions for the device-form lowering route.
//!
//! `scan.rs` delegates here whenever the lowering route is not host-kernel form; this selection is
//! not itself a check that the enclosing function has a device role. Inputs are analyzed scan HIR,
//! matching type/binding arenas, and the builder's collected lowering context. Host reference loops
//! remain in `scan.rs`; collective planning and MIR intrinsic validation live in `radix-mir`.
//!
//! Success emits `MirIntrinsic::Scan` and returns its materialized tensor result. Its operands are
//! the source, term captures, term function, then each group axis's captures and key function.
//! Helpers take owned captures before coordinates, with an additional source element for the term.
//! They are ordinary MIR functions referenced by function constants, not closure values with a
//! hidden environment operand. Capture counts delimit these operand segments; they do not include
//! the coordinates or element supplied by the collective. Group keys are separate helpers in
//! group-axis order, not one tuple-returning helper; each axis retains its own minimum, extent,
//! type, and capture count. The scan's `filum` definition is not supplied as a helper parameter;
//! references to it cannot resolve as scan-local values in the extracted term.
//! Term/key MIR, nested closure environments, and private compute-kernel metadata are added to
//! the parent builder together. Function IDs use offsets from the parent function ID; each
//! helper's block, local, and temporary IDs belong only to that helper.
//!
//! Tensor sources and positive coordinate ranks fitting `u8` are required. Semantic analysis must
//! establish coordinate arity and term/result compatibility; this file does not recheck them fully.
//! Grouped scans need finite, nonempty key domains with bounded summary storage and proven key
//! tensor reads; shared captures are refused. Unsupported cases append `MirError` values. Absent
//! facts, numeric overflow, or child failure may return `None` without a new error. Failure does not
//! undo emitted MIR or helpers. This module builds data only, with no I/O or device execution;
//! `lower.rs` owns final assembly and validation.

use super::expr::HirExpressionLoweringVisitor;
use super::{
    DefId, FunctionBuilder, FxHashSet, HirBlock, HirExpression, HirExpressionKind, HirParamMode, HirStatement,
    HirStatementKind, HirVisitor, MirCaptureMode, MirClosureCapture, MirConstant, MirDeviceFunctionMetadata,
    MirDeviceRole, MirError, MirFunction, MirFunctionId, MirFunctionOrigin, MirFunctionVisibility, MirIntrinsic,
    MirKernelShaderStage, MirOperand, MirReduceOp, MirScanGroupAxis, MirScanGroupOp, MirScanOp, MirScanTotal,
    MirSyntheticFunctionIdentity, MirTerminatorKind, MirType, Primitive, Span, Symbol, Type, TypeId,
};
use radix_hir::{HirReductionOp, HirScanKeyDomain, HirScanTotal};

impl FunctionBuilder<'_> {
    /// Emit a typed scan declaration and register the helper functions its operands reference.
    ///
    /// The caller selects device-form routing, supplies an open frontier, and provides coherent
    /// analyzed source, result, term, coordinate, and optional group-domain facts. The source is
    /// lowered before helper capture operands are assembled. A `group_domain` without `group` is
    /// ignored; a group without its finite-domain facts is rejected. Returned storage has the
    /// analyzed tensor result type; this does not establish backend support for the collective.
    /// Unlike the host route's sparse key map, device-form grouping records a dense Cartesian key
    /// domain for planning; both its cardinality and the capped partial-summary count must fit `u32`.
    /// Helpers retain their own return scope: their `redde` statements return from the helper, not
    /// from the parent function or through the host route's term-result local. An ungrouped scan
    /// has no key-helper operand segments and records `group: None`, not an empty group axis list.
    ///
    /// # Errors
    /// Returns `None` for non-scan input, missing types, overflow in rank/capture/ID conversion,
    /// failed child lowering, or unsupported input. Diagnosed refusals include unsupported
    /// operators, exclusive extrema, non-total terms, matrix/non-tensor sources, invalid result
    /// types, invalid group domains or key reads, and shared captures. State is not rolled back.
    pub(super) fn lower_device_scan_expr(&mut self, expr: &HirExpression) -> Option<MirOperand> {
        let HirExpressionKind::Scan {
            op,
            total,
            source,
            coordinates,
            group,
            group_domain,
            order,
            binding,
            body,
            directive,
            ..
        } = &expr.kind
        else {
            return None;
        };
        if matches!(order, radix_hir::HirSortDirection::Param(_)) {
            self.errors
                .push(MirError::not_yet(expr.span, "scan_order_unsupported"));
            return None;
        }
        let Some(scan_op) = scan_mir_reduce_op(*op) else {
            self.errors
                .push(MirError::not_yet(expr.span, "scan_operator_unsupported"));
            return None;
        };
        if *total == HirScanTotal::Exclusive && matches!(op, HirReductionOp::Max | HirReductionOp::Min) {
            self.errors
                .push(MirError::not_yet(expr.span, "scan_exclusive_extremum_unsupported"));
            return None;
        }
        if !scan_device_term_is_total(body) {
            self.errors
                .push(MirError::unsupported(expr.span, "scan_term_return_not_total"));
            return None;
        }
        let span = expr.span;
        let source_ty = self.types.peel_access_marker(source.ty?).1;
        let element_ty = match self.normalized_type(source_ty) {
            Type::Tensor(element, _) => *element,
            Type::Matrix(_, _) => {
                self.errors
                    .push(MirError::not_yet(span, "scan_matrix_source_device_unsupported"));
                return None;
            }
            _ => {
                self.errors
                    .push(MirError::unsupported(span, "scan_source_not_tensor"));
                return None;
            }
        };
        let rank = coordinates.len();
        if rank == 0 {
            self.errors
                .push(MirError::unsupported(span, "scan_coordinate_rank_mismatch"));
            return None;
        }
        let rank = u8::try_from(rank).ok()?;
        let result_ty = MirType::semantic(expr.ty?);
        let Type::Tensor(result_element, _) = self.normalized_type(expr.ty?) else {
            self.errors
                .push(MirError::unsupported(span, "scan_result_not_tensor"));
            return None;
        };
        let result_element_ty = MirType::semantic(*result_element);
        let term_ty = scan_device_term_type(body)?;

        let source_value = self.lower_expr_value(source)?;
        let source_place = self.materialize_operand_place(source_value, MirType::semantic(source_ty), span);
        // Capture counts describe operand segments, not ordinary runtime arguments to the helper:
        // the collective supplies coordinates and the source element when invoking it.
        let mut args = vec![MirOperand::Place(source_place)];
        let (term_function, term_captures) =
            self.lower_scan_term_function(body, coordinates, *binding, element_ty, term_ty, group.as_deref(), span)?;
        args.extend(
            term_captures
                .iter()
                .map(|capture| MirOperand::Place(capture.source_place.clone())),
        );
        args.push(MirOperand::Constant(MirConstant::Function(term_function)));

        let scan_group = if let (Some(group), Some(group_domain)) = (group.as_deref(), group_domain) {
            // Finite key values do not prove that computing a key is in bounds. This structural
            // check separately requires recognized tensor reads to use matching source axes.
            if !super::control::grouped_key_tensor_reads_are_proven(self.types, source, coordinates, group) {
                self.errors
                    .push(MirError::not_yet(group.span, "scan_group_key_index_unproven"));
                return None;
            }
            let keys = radix_hir::reduction_group_keys(group);
            if keys.len() != group_domain.key_domains.len() {
                self.errors
                    .push(MirError::unsupported(span, "scan_group_domain_rank_mismatch"));
                return None;
            }
            let mut axes = Vec::with_capacity(keys.len());
            for (key, domain) in keys.iter().zip(&group_domain.key_domains) {
                let key_ty = MirType::semantic(key.ty?);
                let Some((min, extent)) = scan_device_key_domain(*domain) else {
                    self.errors
                        .push(MirError::not_yet(key.span, "scan_group_domain_too_large_for_device"));
                    return None;
                };
                if extent == 0 {
                    self.errors
                        .push(MirError::not_yet(key.span, "scan_group_domain_empty_for_device"));
                    return None;
                }
                let excluded = coordinates.iter().map(|(def_id, _)| *def_id).collect();
                let captures = self.collect_expression_captures(excluded, key);
                // A key helper has no shared environment protocol. Owned capture parameters keep
                // the declaration self-contained for collective planning and helper invocation.
                if captures
                    .iter()
                    .any(|capture| capture.mode == MirCaptureMode::Shared)
                {
                    self.errors
                        .push(MirError::not_yet(key.span, "scan_group_key_captures_shared_state"));
                    return None;
                }
                let function = self.lower_scan_group_key_function(key, group, coordinates, &captures, key_ty, span)?;
                args.extend(
                    captures
                        .iter()
                        .map(|capture| MirOperand::Place(capture.source_place.clone())),
                );
                args.push(MirOperand::Constant(MirConstant::Function(function)));
                // The emitted operands and this count must describe exactly the same captures;
                // planners use the count to find the next axis's operand segment.
                axes.push(MirScanGroupAxis { min, extent, key_ty, captures: u32::try_from(captures.len()).ok()? });
            }
            // Bound both the key Cartesian product and its worst-case partial-summary table;
            // fitting the group count alone would not make the planner's summary indices fit.
            let group_count = axes
                .iter()
                .try_fold(1_u64, |count, axis| count.checked_mul(axis.extent));
            let summary_count = group_count.and_then(|count| {
                count.checked_mul(u64::from(radix_mir::abi::kernel_vocabulary::GRID_REDUCE_PARTIALS_CAP))
            });
            if group_count.is_none_or(|count| count > u64::from(u32::MAX))
                || summary_count.is_none_or(|count| count > u64::from(u32::MAX))
            {
                self.errors
                    .push(MirError::not_yet(span, "scan_group_domain_too_large_for_device"));
                return None;
            }
            Some(MirScanGroupOp { axes })
        } else if group.is_some() {
            self.errors
                .push(MirError::not_yet(span, "scan_group_domain_unbounded"));
            return None;
        } else {
            None
        };

        let declaration = MirScanOp {
            op: scan_op,
            ordered: *directive == radix_hir::HirFilumDirective::Ordered,
            total: match total {
                HirScanTotal::Inclusive => MirScanTotal::Inclusive,
                HirScanTotal::Exclusive => MirScanTotal::Exclusive,
            },
            reverse: *order == radix_hir::HirSortDirection::Descending,
            rank,
            term_ty,
            result_element_ty,
            term_captures: u32::try_from(term_captures.len()).ok()?,
            group: scan_group,
        };
        let call = self.runtime_call_value(MirIntrinsic::Scan(declaration), args, result_ty, span);
        let result = self.materialize_operand_place(call, result_ty, span);
        Some(MirOperand::Place(result))
    }

    /// Build the term helper with parameters ordered as captures, coordinates, then element.
    ///
    /// Coordinate and element definitions are excluded from capture discovery; remaining captures
    /// are unique by definition ID and keep first-path-visit order, including uses in nested bodies.
    /// Only parent bindings discoverable by `callable.rs` can become captures; an empty vector
    /// means none were discovered, not that every free path was resolved. Shared captures add an
    /// error and return `None`. Success transfers helpers, environments, and device metadata.
    /// Missing facts, ID exhaustion, or nested errors return `None` without a partial helper result.
    /// `group == None` limits coordinate-type lookup to the body; unused coordinates use `numerus`.
    /// Captured source places stay parent-local operands; only the new parameter locals belong to
    /// the helper. Captures are explicit owned parameters rather than a shared environment local.
    fn lower_scan_term_function(
        &mut self,
        body: &HirBlock,
        coordinates: &[(DefId, Symbol)],
        binding: (DefId, Symbol),
        element_ty: TypeId,
        term_ty: MirType,
        group: Option<&HirExpression>,
        span: Span,
    ) -> Option<(MirFunctionId, Vec<MirClosureCapture>)> {
        let mut excluded: FxHashSet<DefId> = coordinates.iter().map(|(def_id, _)| *def_id).collect();
        excluded.insert(binding.0);
        let captures = self.collect_block_captures(excluded, body);
        if captures
            .iter()
            .any(|capture| capture.mode == MirCaptureMode::Shared)
        {
            self.errors
                .push(MirError::not_yet(span, "scan_term_captures_shared_state"));
            return None;
        }
        let id = scan_synthetic_function_id(self)?;
        let mut nested = FunctionBuilder::for_function(
            self.types,
            None,
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        for capture in &captures {
            nested.add_param(
                capture.source,
                capture.name,
                capture.ty.semantic_id(),
                HirParamMode::Owned,
                span,
            );
        }
        for (def_id, name) in coordinates {
            let ty = super::control::reduction_coordinate_type(Some(body), group, *def_id)
                .unwrap_or_else(|| self.types.primitive(Primitive::Int));
            nested.add_param(*def_id, *name, ty, HirParamMode::Owned, span);
        }
        nested.add_param(binding.0, binding.1, element_ty, HirParamMode::Owned, span);
        // Unlike inline host terms, this helper owns a real function return scope; no capture-local
        // redirection is installed in the nested builder.
        let blocks = nested.lower_body(body);
        let nested_synthetics = nested.take_synthetic_functions();
        let nested_environments = nested.take_closure_environments();
        let nested_metadata = nested.take_device_function_metadata();
        if !nested.errors.is_empty() {
            self.errors.extend(nested.errors);
            return None;
        }
        // Register the helper with all nested metadata: function constants in the scan and in
        // its body would otherwise refer to functions/environments absent from the final program.
        self.synthetics.functions.push(MirFunction {
            id,
            source: None,
            name: None,
            params: nested.storage.params,
            locals: nested.storage.locals,
            temps: nested.temps,
            blocks,
            return_ty: term_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        });
        self.synthetics.functions.extend(nested_synthetics);
        self.closures.environments.extend(nested_environments);
        self.synthetics.device_metadata.extend(nested_metadata);
        self.synthetics
            .device_metadata
            .insert(id, scan_closure_metadata(self.signature.parent_function_id, id));
        Some((id, captures))
    }

    /// Build one key helper from caller-checked captures, followed by coordinate parameters.
    ///
    /// The caller must reject shared captures and supply the analyzed key type and capture order
    /// used in the intrinsic's operand segment. `group` supplies coordinate-use types, defaulting
    /// unused coordinates to `numerus`; no element parameter is added. Success registers a private
    /// helper and transfers its nested metadata. `None` means ID exhaustion or failed expression/body
    /// lowering; nested diagnostics are copied into the parent and no result helper is registered.
    /// The key is lowered as an expression with an explicit return, rather than as the term's
    /// statement block. Any non-coordinate binding it uses must therefore be in `captures` or
    /// resolve through the nested builder's ordinary definition lookup.
    fn lower_scan_group_key_function(
        &mut self,
        key: &HirExpression,
        group: &HirExpression,
        coordinates: &[(DefId, Symbol)],
        captures: &[MirClosureCapture],
        key_ty: MirType,
        span: Span,
    ) -> Option<MirFunctionId> {
        let id = scan_synthetic_function_id(self)?;
        let mut nested = FunctionBuilder::for_function(
            self.types,
            None,
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        for capture in captures {
            nested.add_param(
                capture.source,
                capture.name,
                capture.ty.semantic_id(),
                HirParamMode::Owned,
                span,
            );
        }
        for (def_id, name) in coordinates {
            let ty = super::control::reduction_coordinate_type(None, Some(group), *def_id)
                .unwrap_or_else(|| self.types.primitive(Primitive::Int));
            nested.add_param(*def_id, *name, ty, HirParamMode::Owned, span);
        }
        let entry = nested.fresh_block(key.span);
        nested.switch_to(entry);
        nested.emit_copy_param_entries();
        let Some(value) = nested.lower_expr_value(key) else {
            self.errors.extend(nested.errors);
            return None;
        };
        nested.terminate_current(MirTerminatorKind::Return(Some(value)), key.span);
        let blocks = nested.finish_blocks();
        let nested_synthetics = nested.take_synthetic_functions();
        let nested_environments = nested.take_closure_environments();
        let nested_metadata = nested.take_device_function_metadata();
        if !nested.errors.is_empty() {
            self.errors.extend(nested.errors);
            return None;
        }
        self.synthetics.functions.push(MirFunction {
            id,
            source: None,
            name: None,
            params: nested.storage.params,
            locals: nested.storage.locals,
            temps: nested.temps,
            blocks,
            return_ty: key_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        });
        self.synthetics.functions.extend(nested_synthetics);
        self.closures.environments.extend(nested_environments);
        self.synthetics.device_metadata.extend(nested_metadata);
        self.synthetics
            .device_metadata
            .insert(id, scan_closure_metadata(self.signature.parent_function_id, id));
        Some(id)
    }
}

/// Map supported value-prefix reductions to the MIR collective operator.
///
/// `None` excludes coordinate extrema and first-element selection; no diagnostics or state changes
/// occur here, so the caller supplies the scan-specific refusal.
fn scan_mir_reduce_op(op: HirReductionOp) -> Option<MirReduceOp> {
    Some(match op {
        HirReductionOp::Sum => MirReduceOp::Sum,
        HirReductionOp::Product => MirReduceOp::Product,
        HirReductionOp::Max => MirReduceOp::Max,
        HirReductionOp::Min => MirReduceOp::Min,
        HirReductionOp::All => MirReduceOp::All,
        HirReductionOp::Any => MirReduceOp::Any,
        HirReductionOp::Count => MirReduceOp::Count,
        HirReductionOp::ArgMax | HirReductionOp::ArgMin | HirReductionOp::First | HirReductionOp::Param(_) => {
            return None;
        }
    })
}

/// Convert an inclusive integer key domain to its minimum and cardinality.
///
/// A reversed range returns extent zero for the caller to reject. `None` means the width has no
/// integer range, checked arithmetic overflowed, or the extent cannot fit `u64`; no error is added.
/// The inclusive `+ 1` is significant: a singleton domain has extent one, and the full unsigned
/// 64-bit range cannot be represented as an extent even though each endpoint is representable.
pub(super) fn scan_device_key_domain(domain: HirScanKeyDomain) -> Option<(i128, u64)> {
    let (min, max) = match domain {
        HirScanKeyDomain::IntegerRange { min, max } => (min, max),
        HirScanKeyDomain::IntegerWidth(width) => width.integer_range()?,
    };
    if max < min {
        return Some((min, 0));
    }
    let extent = max.checked_sub(min)?.checked_add(1)?;
    Some((min, u64::try_from(extent).ok()?))
}

/// Propose the next helper ID as parent ID plus the number of registered synthetics plus one.
///
/// This does not reserve the ID. The builder must append each helper before requesting the next
/// one, and the surrounding lowering allocator must leave room for these offsets. Nested helpers
/// contribute to that count after transfer; neither the count nor the returned ID is a global
/// reservation. `None` means the count or addition exceeds `u32`; no diagnostic is emitted here.
pub(in crate::lower) fn scan_synthetic_function_id(builder: &FunctionBuilder<'_>) -> Option<MirFunctionId> {
    let offset = u32::try_from(builder.synthetics.functions.len())
        .ok()?
        .checked_add(1)?;
    Some(MirFunctionId(builder.signature.parent_function_id.0.checked_add(offset)?))
}

/// Record a scan helper as a private synthetic compute kernel, rather than infer role from source.
///
/// Requires `id >= parent`; the difference becomes the synthetic ordinal. There is no lane-domain
/// local and no initial backend refusal. The helper's `MirFunction` itself has no source or stage.
/// Metadata always assigns the kernel role, independently of the role inherited by the nested
/// builder while lowering its body; this record alone does not prove backend support.
///
/// # Panics
/// With overflow checks enabled, an ID below its parent panics when computing the ordinal.
pub(in crate::lower) fn scan_closure_metadata(parent: MirFunctionId, id: MirFunctionId) -> MirDeviceFunctionMetadata {
    MirDeviceFunctionMetadata {
        identity: MirSyntheticFunctionIdentity { parent, ordinal: id.0 - parent.0 },
        role: MirDeviceRole::Kernel,
        shader_stage: MirKernelShaderStage::Compute,
        visibility: MirFunctionVisibility::Private,
        origin: MirFunctionOrigin::SyntheticKernelClosure,
        lane_domain_local: None,
        lane_domain_field: None,
        lane_region_mode: Default::default(),
        group_outer_axes: None,
        refused_backends: radix_mir::device::MirRefusedBackends::default(),
        width_refusal: None,
        tier: radix_mir::device::KernelTier::Default,
        prelaunch: None,
        symbol_suffix: None,
        hidden_size_start: None,
    }
}

/// Read the last visited value return's type, including returns inside nested bodies.
///
/// This mirrors the host term-type lookup in `scan.rs`, not type inference or a return-type join.
/// `None` means no value return supplied a type or the last such expression was untyped. The caller
/// relies on analyzed HIR for agreement between term returns; no diagnostic is recorded here.
fn scan_device_term_type(body: &HirBlock) -> Option<MirType> {
    /// Last valued return observed by the HIR walk, not a scope-aware return-type accumulator.
    struct Term(Option<TypeId>);
    impl HirVisitor for Term {
        /// A return's expression is walked too, so nested returns can replace the recorded type.
        fn visit_stmt(&mut self, statement: &HirStatement) {
            if let HirStatementKind::Return(Some(value)) = &statement.kind {
                self.0 = value.ty;
            }
            radix_hir::visit::walk_stmt(self, statement);
        }
    }
    let mut term = Term(None);
    term.visit_block(body);
    term.0.map(MirType::semantic)
}

/// Mirror the host structural totality gate before extracting a device term helper.
///
/// Break/continue in the walked term are refused even in inner loops; nested scans, reductions,
/// and closures are skipped by the escape walk. Accepted returns are value-bearing statements,
/// statement blocks containing them, or if statements with returning blocks on both sides. This
/// predicate does not analyze arbitrary CFG paths or count a block tail as a term return.
fn scan_device_term_is_total(body: &HirBlock) -> bool {
    /// Record explicit loop escapes, excluding the nested callable/collective return scopes below.
    struct Escapes(bool);
    impl HirVisitor for Escapes {
        /// Keep device admission aligned with the host rule, including escapes in inner loops.
        fn visit_stmt(&mut self, statement: &HirStatement) {
            if matches!(statement.kind, HirStatementKind::Continue(_) | HirStatementKind::Break(_)) {
                self.0 = true;
            }
            radix_hir::visit::walk_stmt(self, statement);
        }

        /// Do not let a nested callable/collective's own escape invalidate its enclosing term.
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(
                expr.kind,
                HirExpressionKind::Scan { .. } | HirExpressionKind::Reduction { .. } | HirExpressionKind::Closure(..)
            ) {
                return;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    /// Recognize an unconditional valued return by syntax, without general reachability analysis.
    ///
    /// This recognition must stay aligned with `scan.rs` so routing does not change admission.
    /// Earlier divergence in an unrecognized statement is not examined.
    fn returns(body: &HirBlock) -> bool {
        body.statements
            .iter()
            .any(|statement| match &statement.kind {
                HirStatementKind::Return(Some(_)) => true,
                HirStatementKind::Expr(expr) => match &expr.kind {
                    HirExpressionKind::If { then_block, else_block: Some(other), .. } => {
                        returns(then_block) && returns(other)
                    }
                    HirExpressionKind::Block(inner) => returns(inner),
                    _ => false,
                },
                _ => false,
            })
    }
    let mut escapes = Escapes(false);
    escapes.visit_block(body);
    !escapes.0 && returns(body)
}
