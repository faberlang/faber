//! Grouped (stream) reductions: group keys and key functions, and term functions
//! with their captured bodies.

use super::{
    Arc, DefId, FilumCapture, FilumReduceLowering, FilumTermFunction, FunctionBuilder, FxHashSet,
    GRID_REDUCE_WORKGROUP, HirBlock, HirExpression, HirExpressionKind, HirExpressionLoweringVisitor, HirParamMode,
    HirStatement, HirVisitor, LocalBinding, MirCaptureMode, MirClosureCapture, MirConstant, MirDeviceFunctionMetadata,
    MirDeviceRole, MirError, MirFilumCoordinate, MirFilumForm, MirFilumGroupKey, MirFilumGroupOp, MirFilumReduceOp,
    MirFunction, MirFunctionId, MirFunctionOrigin, MirFunctionVisibility, MirIntrinsic, MirKernelShaderStage,
    MirLocalDecl, MirLocalId, MirOperand, MirParam, MirParamMode, MirStatement, MirSyntheticFunctionIdentity,
    MirTerminatorKind, MirType, Primitive, Span, Symbol, Type, TypeId, TypeTable, filum_term_type,
    grouped_key_tensor_reads_are_proven, i64s_from_literal_index, mir_reduce_op, reduction_coordinate_type,
};
use crate::lower::lane_form::{grid_arg_coordinate_form, grid_result_form, tensor_rank};
use radix_types::{IndexExpr, IndexId, evaluate_index_dimension};

/// Return the output rank when `index_id` is a non-empty tuple of static or
/// size-parameter-derived dimensions with at least one symbolic axis.
fn static_size_param_rank(index_id: IndexId, types: &TypeTable) -> Option<usize> {
    fn is_size_param_dim(index_id: IndexId, types: &TypeTable) -> bool {
        match types.get_index(index_id) {
            IndexExpr::Literal(_) | IndexExpr::Param(_) => true,
            IndexExpr::Affine { base, .. } => is_size_param_dim(*base, types),
            IndexExpr::Divide { numerator, divisor } => *divisor != 0 && is_size_param_dim(*numerator, types),
            _ => false,
        }
    }
    let dims: &[IndexId] = match types.get_index(index_id) {
        IndexExpr::Tuple(dims) => dims,
        _ => std::slice::from_ref(&index_id),
    };
    if dims.is_empty() || !dims.iter().all(|dim| is_size_param_dim(*dim, types)) {
        return None;
    }
    let has_symbolic = dims
        .iter()
        .any(|dim| matches!(evaluate_index_dimension(*dim, types), Ok(None)));
    has_symbolic.then_some(dims.len())
}

#[cfg(test)]
use radix_mir_monomorphize::finalize_filum_group_dimensions;

/// Whether a `FilumReduce` result type has a result cell in its lowering form.
///
/// A grid form takes exactly the result cell admitted for a launched whole-grid reduction, so an
/// optional union, alias, boolean payload, or rank-matched arg coordinate tuple reaches the node
/// rather than being refused after selection already chose the grid form. `arg_coordinates` is
/// the source rank of an ungrouped grid arg extremum; only then may the coordinate-tuple form
/// admit a result. Other forms keep their scalar rules, and a tensor result is admitted only for
/// an explicitly grouped grid reduction.
fn filum_reduce_result_form(
    types: &TypeTable,
    result_ty: TypeId,
    form: MirFilumForm,
    grouped_scalar_op: bool,
    arg_coordinates: Option<usize>,
) -> bool {
    let grid = form == MirFilumForm::Grid;
    if grid
        && (grid_result_form(types, result_ty)
            || arg_coordinates.is_some_and(|rank| grid_arg_coordinate_form(types, result_ty, rank)))
    {
        return true;
    }
    match types.get(result_ty) {
        Type::Primitive(Primitive::Float | Primitive::Int | Primitive::Signed)
        | Type::SizedNumeric(Primitive::Float | Primitive::Int, _) => true,
        Type::Primitive(Primitive::Bool) if form != MirFilumForm::Declared => true,
        Type::Tensor(_, _) if grid && grouped_scalar_op => true,
        _ => false,
    }
}

impl FunctionBuilder<'_> {
    /// Lane width recorded by declared-form distributed reduction nodes.
    const FILUM_LANE_WIDTH: u32 = 32;

    /// The declared name of a `thread lane` reduction's synthesized lane parameter.
    ///
    /// The directive binds no authored name, so the node always reports the
    /// pre-interned lane word; `None` without a context interner and for a
    /// reduction without an authored `thread lane`.
    fn lane_binder_symbol(&self, filum: Option<radix_hir::HirFilumDirective>) -> Option<Symbol> {
        if filum != Some(radix_hir::HirFilumDirective::Lane) {
            return None;
        }
        self.context
            .interner
            .and_then(|interner| interner.lookup("lane"))
    }

    /// Construct a typed `FilumReduce` runtime node, not an executable loop here.
    ///
    /// `request` and `expr` must share analyzed types and binder identities. Grid
    /// form carries extents/identity and may reference a synthetic term function;
    /// declared form captures term statements with function-local binder metadata.
    /// The returned place materializes the node result for later consumers.
    ///
    /// # Errors
    /// Rejects `First`, unsupported source/result types, unproven grouping reads, and
    /// shared captures. Missing facts or failed term/key lowering return `None`;
    /// synthetic-function metadata may already have been appended.
    pub(in crate::lower) fn lower_filum_reduce_expr(
        &mut self,
        request: &FilumReduceLowering<'_>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        use radix_hir::HirReductionOp as Op;
        let FilumReduceLowering {
            op,
            form,
            source,
            group,
            coordinates,
            filum,
            binding,
            filter,
            body,
            identity,
            conversion,
        } = *request;
        let ordered = filum == Some(radix_hir::HirFilumDirective::Ordered);
        if ordered && form == MirFilumForm::Declared {
            self.errors.push(MirError::not_yet(
                expr.span,
                "ordered thread reduction without a defined device region",
            ));
            return None;
        }
        if filter.is_some() {
            let message = if matches!(op, Op::Max | Op::Min | Op::ArgMax | Op::ArgMin | Op::First) {
                "filtered extrema reduction has no device KIR lowering yet"
            } else {
                "filtered reduction has no device KIR lowering yet"
            };
            self.errors.push(MirError::not_yet(expr.span, message));
            return None;
        }
        // A binder conversion needs the prelude's local to feed the term, so the node
        // forms require a term body exactly like the sequential fold; a shaped
        // conversion without one is malformed metadata and refuses.
        let conversion = match conversion {
            Some((prelude, raw)) if body.is_some() => Some((prelude, raw)),
            Some(_) => {
                self.errors.push(MirError::unsupported(
                    expr.span,
                    "reduction binder conversion without a term body",
                ));
                return None;
            }
            None => None,
        };
        // The term helper executes intrinsic conversions on each raw element.
        // Hints are admitted only for float-to-integer conversions, where the
        // device conversion lowering applies that rounding: every hint for an
        // f64 source or a non-i64 target, floor alone for f32 to i64. Other
        // hints and callables remain gated.
        if let Some((prelude, raw)) = conversion {
            let safe = matches!(prelude, [HirStatement {
                kind: radix_hir::HirStatementKind::Local(local), ..
            }] if binding.is_some_and(|(id, _)| local.def_id == *id)
            && matches!(&local.init, Some(HirExpression {
                kind: HirExpressionKind::Conversion {
                    source, target: radix_hir::HirConversionTarget::Type(target),
                    params, route: None, implicit: None, ..
                }, ..
            }) if (params.is_empty() || (self.context.interner.is_some_and(|interner| {
                    params.iter().all(|param| ["floor", "ceil", "half_even", "trunc"]
                        .iter().any(|name| interner.lookup(name) == Some(*param)))
                    && source.ty.is_some_and(|ty| {
                        let source = self.types.get(ty);
                        let target = self.types.get(*target);
                        let float = matches!(source,
                            Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64));
                        let int = matches!(target,
                            Type::SizedNumeric(Primitive::Int, _) | Type::Primitive(Primitive::Int | Primitive::Signed));
                        let f32_to_i64 = matches!(source,
                            Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32))
                            && matches!(target,
                                Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I64));
                        float && int && (!f32_to_i64
                            || params.iter().all(|param| interner.lookup("floor") == Some(*param)))
                    })
                })))
                && raw.is_some_and(|(id, _)| matches!(source.kind, HirExpressionKind::Path(path) if path == *id))));
            if !safe {
                self.errors
                    .push(MirError::not_yet(expr.span, "reduction binder conversion prelude"));
                return None;
            }
        }
        let Some(reduce_op) = mir_reduce_op(op) else {
            self.errors.push(MirError {
                message: "a `thread` first reduction has no device lowering yet".to_owned(),
                issue: crate::lower::lane_form::FIRST_REDUCE_DEVICE_ISSUE.to_owned(),
                span: expr.span,
                definition_span: None,
            });
            return None;
        };
        let device_form = form != MirFilumForm::Declared;
        let grid = form == MirFilumForm::Grid;
        let Some(result_ty) = expr.ty else {
            self.errors
                .push(MirError::missing_type(expr.span, "filum reduce result type"));
            return None;
        };
        // A grid result cell holds the payload scalar; presence comes from the source extent.
        let kernel_result_ty = if grid {
            self.types.nullable_inner(result_ty).unwrap_or(result_ty)
        } else {
            result_ty
        };
        let result_mir_ty = MirType::semantic(kernel_result_ty);
        let (group_payload, group_args) = match group {
            Some(group) => {
                let (group_payload, group_args) =
                    self.lower_filum_group_keys(group, source, coordinates, result_ty, expr.span)?;
                (Some(group_payload), group_args)
            }
            None => (None, Vec::new()),
        };
        let grouped_scalar_op = group.is_some()
            && (matches!(op, Op::Sum | Op::Count | Op::Max | Op::Min)
                || (!ordered && matches!(op, Op::ArgMax | Op::ArgMin))
                || (ordered && op == Op::Product));
        // The coordinate-tuple result form exists only for an ungrouped grid arg extremum; its
        // rank comes from the reduction's own source. Any other op, a grouped reduction, or a
        // non-grid form keeps the scalar/tensor rules, so a tuple result there is refused here
        // rather than unnamed at the result-layout rules below the recipe.
        let arg_coordinates = if grid && group.is_none() && matches!(op, Op::ArgMax | Op::ArgMin) {
            source.ty.and_then(|ty| tensor_rank(self.types, ty))
        } else {
            None
        };
        if !filum_reduce_result_form(self.types, result_ty, form, grouped_scalar_op, arg_coordinates) {
            self.errors
                .push(MirError::not_yet(expr.span, "filum reduce before numeric scalar MIR lowering"));
            return None;
        }
        let Some(source_ty) = source.ty.map(|ty| self.types.peel_access_marker(ty).1) else {
            self.errors
                .push(MirError::missing_type(source.span, "filum reduce source type"));
            return None;
        };
        let element_ty = if let Type::Tensor(element, _) = self.normalized_type(source_ty) {
            *element
        } else {
            self.errors
                .push(MirError::not_yet(source.span, "filum reduce source before tensor MIR lowering"));
            return None;
        };
        // Evaluate the source in real flow, not in disposable term-capture blocks.
        let source_operand = self.lower_expr_value(source)?;
        let source_operand = self.materialize_operand_place(source_operand, MirType::semantic(source_ty), source.span);
        let mut args = vec![MirOperand::Place(source_operand.clone())];
        if device_form {
            if form == MirFilumForm::Nested && coordinates.is_empty() && self.is_host_kernel_lowering() {
                // A source-level host reduction has no authored coordinate binders; the runner
                // derives its flat traversal extent from the source tensor.
            } else {
                args.extend(self.lane_form_extents(&source_operand, source_ty, coordinates.len(), source.span)?);
            }
            if let Some(identity) = identity {
                args.push(self.lower_expr_value(identity)?);
            }
            if let Some(body) = body {
                return self.lower_filum_term_function(FilumTermFunction {
                    virtual_domain: None,
                    virtual_filter: None,
                    op: reduce_op,
                    form,
                    coordinates,
                    filum,
                    binding,
                    conversion,
                    body,
                    element_ty,
                    args,
                    group: group_payload,
                    group_args,
                    result_mir_ty,
                    expr,
                });
            }
        }

        let numerus_ty = MirType::semantic(self.types.primitive(Primitive::Int));
        let mut saved_bindings: Vec<(DefId, Option<LocalBinding>)> = Vec::new();
        let mut coordinate_facts = Vec::with_capacity(coordinates.len());
        for (def_id, name) in coordinates {
            let numerus_ty =
                MirType::semantic(reduction_coordinate_type(body, None, *def_id).unwrap_or(numerus_ty.semantic_id()));
            let local = self.next_local_id();
            self.storage.locals.push(MirLocalDecl {
                id: local,
                name: Some(*name),
                ty: numerus_ty,
                mutable: false,
                span: expr.span,
            });
            saved_bindings.push((
                *def_id,
                self.bindings
                    .insert(*def_id, LocalBinding { local, ty: numerus_ty }),
            ));
            coordinate_facts.push(MirFilumCoordinate { local, name: Some(*name) });
        }
        let binder_local = self.next_local_id();
        let binder_ty = MirType::semantic(element_ty);
        // With a binder conversion the element local carries the raw binder's name and
        // definition; the prelude statement captured ahead of the term declares the
        // authored binder's own local, which the term statements then read.
        let binder_name = match conversion {
            Some((_, Some(raw))) => Some(raw.1),
            // Extras-only or no conversion: the primary binder names the element.
            Some((_, None)) | None => binding.map(|(_, name)| *name),
        };
        let element_binder = match conversion {
            Some((_, Some(raw))) => Some(raw.0),
            Some((_, None)) | None => binding.map(|(def_id, _)| *def_id),
        };
        self.storage.locals.push(MirLocalDecl {
            id: binder_local,
            name: binder_name,
            ty: binder_ty,
            mutable: false,
            span: expr.span,
        });
        if let Some(def_id) = element_binder {
            saved_bindings.push((
                def_id,
                self.bindings
                    .insert(def_id, LocalBinding { local: binder_local, ty: binder_ty }),
            ));
        }

        let term_mir_ty = if device_form {
            match body {
                Some(body) => filum_term_type(body)?,
                None => binder_ty,
            }
        } else {
            result_mir_ty
        };
        let (term_body, term_result) = match body {
            Some(body) => {
                let term_result = self.next_local_id();
                self.storage.locals.push(MirLocalDecl {
                    id: term_result,
                    name: None,
                    ty: term_mir_ty,
                    mutable: true,
                    span: expr.span,
                });
                (
                    self.capture_filum_term_body(
                        body,
                        conversion.map(|(prelude, _)| prelude),
                        term_result,
                        term_mir_ty,
                        expr.span,
                    ),
                    term_result,
                )
            }
            None => (Vec::new(), binder_local),
        };
        for (def_id, binding) in saved_bindings {
            match binding {
                Some(previous) => {
                    self.bindings.insert(def_id, previous);
                }
                None => {
                    self.bindings.remove(&def_id);
                }
            }
        }

        let declaration = MirFilumReduceOp {
            virtual_domain: None,
            op: reduce_op,
            form,
            ordered,
            filum_binder: self.lane_binder_symbol(filum),
            term_binder: binder_local,
            term_binder_name: binder_name,
            coordinates: coordinate_facts,
            lane_width: if device_form {
                GRID_REDUCE_WORKGROUP
            } else {
                Self::FILUM_LANE_WIDTH
            },
            term_body,
            term_captures: None,
            term_result,
            term_ty: term_mir_ty,
            group: group_payload,
        };
        args.extend(group_args);
        let call = self.runtime_call_value(MirIntrinsic::ThreadReduce(declaration), args, result_mir_ty, expr.span);
        let result = self.materialize_operand_place(call, result_mir_ty, expr.span);
        Some(MirOperand::Place(result))
    }

    /// Build key-helper plans and capture/function operands in key order.
    /// Diagnose nonliteral/negative result axes, key-rank mismatch, unproven reads,
    /// or shared captures. Missing key types and failed helper lowering yield `None`.
    pub(super) fn lower_filum_group_keys(
        &mut self,
        group: &HirExpression,
        source: &HirExpression,
        coordinates: &[(DefId, Symbol)],
        result_ty: TypeId,
        span: Span,
    ) -> Option<(MirFilumGroupOp, Vec<MirOperand>)> {
        let (result_element_ty, shape) = if let Type::Tensor(element, shape) = self.normalized_type(result_ty) {
            (*element, *shape)
        } else {
            self.errors
                .push(MirError::not_yet(span, "grouped grid reduction result before tensor lowering"));
            return None;
        };
        let (dimensions, rank) = if let Some(literal_dimensions) = i64s_from_literal_index(shape, self.types) {
            let Ok(dimensions) = literal_dimensions
                .into_iter()
                .map(u64::try_from)
                .collect::<Result<Vec<_>, _>>()
            else {
                self.errors
                    .push(MirError::not_yet(span, "grouped grid reduction result extent is outside u64"));
                return None;
            };
            let rank = dimensions.len();
            (dimensions, rank)
        } else if let Some(rank) = static_size_param_rank(shape, self.types) {
            // `finalize_filum_group_dimensions` populates concrete `dimensions`
            // during monomorphization/instantiation; `validate/intrinsic.rs`
            // enforces `keys.len() == dimensions.len()` before codegen.
            (Vec::new(), rank)
        } else {
            self.errors.push(MirError::not_yet(
                span,
                "grouped grid reduction requires literal result extents",
            ));
            return None;
        };
        let keys = radix_hir::reduction_group_keys(group);
        if rank != keys.len() {
            self.errors
                .push(MirError::unsupported(span, "grouped grid reduction shape/key rank mismatch"));
            return None;
        }
        if !grouped_key_tensor_reads_are_proven(self.types, source, coordinates, group) {
            self.errors.push(MirError {
                message: "a grouped reduction key tensor read is not proven in range for every source coordinate"
                    .to_owned(),
                issue: "grouped_grid_reduction_key_index_unproven".to_owned(),
                span,
                definition_span: None,
            });
            return None;
        }
        let excluded = coordinates.iter().map(|(def_id, _)| *def_id).collect();
        let captures = self.collect_expression_captures(excluded, group);
        if captures
            .iter()
            .any(|capture| capture.mode == MirCaptureMode::Shared)
        {
            self.errors
                .push(MirError::not_yet(span, "grouped grid reduction key captures shared state"));
            return None;
        }
        let mut args = Vec::new();
        let mut key_plans = Vec::with_capacity(keys.len());
        for key in keys {
            let key_ty = MirType::semantic(key.ty?);
            let function = self.lower_filum_group_key_function(key, group, coordinates, &captures, key_ty, span)?;
            args.extend(
                captures
                    .iter()
                    .map(|capture| MirOperand::Place(capture.source_place.clone())),
            );
            args.push(MirOperand::Constant(MirConstant::Function(function)));
            key_plans.push(MirFilumGroupKey { captures: u32::try_from(captures.len()).ok()?, key_ty });
        }
        Some((
            MirFilumGroupOp { dimensions, result_element_ty: MirType::semantic(result_element_ty), keys: key_plans },
            args,
        ))
    }

    /// Build a private key helper with capture parameters before coordinates.
    /// Carry caller-proven tensor index IDs into its context. On success merge nested
    /// functions, environments, and device facts; on failure propagate nested errors.
    pub(super) fn lower_filum_group_key_function(
        &mut self,
        key: &HirExpression,
        group: &HirExpression,
        coordinates: &[(DefId, Symbol)],
        captures: &[MirClosureCapture],
        key_ty: MirType,
        span: Span,
    ) -> Option<MirFunctionId> {
        // The helper has no lane context; carry admission-proven index IDs explicitly.
        struct ProvenReads<'a> {
            types: &'a TypeTable,
            ids: Vec<radix_hir::HirId>,
        }
        impl HirVisitor for ProvenReads<'_> {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if let HirExpressionKind::Index(receiver, _) = &expr.kind
                    && receiver.ty.is_some_and(|ty| {
                        matches!(self.types.get(self.types.peel_access_marker(ty).1), Type::Tensor(..))
                    })
                {
                    self.ids.push(expr.id);
                }
                radix_hir::visit::walk_expr(self, expr);
            }
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.signature.parent_function_id.0 + 1 + self.synthetics.functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            None,
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        let mut reads = ProvenReads { types: self.types, ids: Vec::new() };
        reads.visit_expr(key);
        Arc::make_mut(&mut nested.context.shapes)
            .proven_indexes
            .extend(reads.ids);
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
            let ty = reduction_coordinate_type(None, Some(group), *def_id)
                .unwrap_or_else(|| self.types.primitive(Primitive::Int));
            nested.add_param(*def_id, *name, ty, HirParamMode::Owned, span);
        }
        let entry = nested.fresh_block(span);
        nested.switch_to(entry);
        nested.emit_copy_param_entries();
        let Some(value) = nested.lower_expr_value(key) else {
            self.errors.extend(nested.errors);
            return None;
        };
        nested.terminate_current(MirTerminatorKind::Return(Some(value)), span);
        let blocks = nested.finish_blocks();
        let nested_synthetics = nested.take_synthetic_functions();
        let nested_environments = nested.take_closure_environments();
        let nested_metadata = nested.take_device_function_metadata();
        let nested_error_count = nested.errors.len();
        self.errors.extend(nested.errors);
        if nested_error_count > 0 {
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
        self.synthetics.device_metadata.insert(
            id,
            MirDeviceFunctionMetadata {
                identity: MirSyntheticFunctionIdentity {
                    parent: self.signature.parent_function_id,
                    ordinal: id.0 - self.signature.parent_function_id.0,
                },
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
            },
        );
        Some(id)
    }

    /// Build a grid or nested term helper with captures, coordinates, then element parameters.
    /// Reject shared captures; append capture/function operands before group operands.
    /// Register private device metadata, not an inferred source-less entry role.
    pub(super) fn lower_filum_term_function(&mut self, request: FilumTermFunction<'_>) -> Option<MirOperand> {
        let FilumTermFunction {
            virtual_domain,
            virtual_filter,
            op,
            form,
            coordinates,
            filum,
            binding,
            conversion,
            body,
            element_ty,
            mut args,
            group,
            group_args,
            result_mir_ty,
            expr,
        } = request;
        let span = expr.span;
        let has_fallback = virtual_domain.is_some() && !args.is_empty();
        let term_ty = filum_term_type(body)?;
        let named_axes = virtual_domain
            .map(|domain| self.virtual_space_named_axes(expr.id, &domain.spec))
            .unwrap_or_default();
        let mut excluded = FxHashSet::default();
        excluded.extend(coordinates.iter().map(|(def_id, _)| *def_id));
        excluded.extend(binding.map(|(def_id, _)| *def_id));
        excluded.extend(named_axes.iter().map(|(def_id, _, _, _)| *def_id));
        // A binder conversion reads the raw parameter and declares the authored binder
        // inside the helper, so neither binder is an outer capture.
        if let Some((_, Some(raw))) = conversion {
            excluded.insert(raw.0);
        }
        let captures = match conversion {
            Some((prelude, _)) => self.collect_block_captures_with_prelude(excluded, prelude, body),
            None => self.collect_block_captures(excluded, body),
        };
        if captures
            .iter()
            .any(|capture| capture.mode == MirCaptureMode::Shared)
        {
            self.errors
                .push(MirError::not_yet(span, "filum reduce term capturing a shared binding"));
            return None;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.signature.parent_function_id.0 + 1 + self.synthetics.functions.len() as u32);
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
        let combined = conversion.map(|(prelude, _)| radix_hir::HirBlock {
            discipline: Default::default(),
            statements: prelude
                .iter()
                .cloned()
                .chain(body.statements.iter().cloned())
                .collect(),
            expr: body.expr.clone(),
            span: body.span,
            breakable: body.breakable.clone(),
            end: body.end.clone(),
        });
        let term_body = combined.as_ref().unwrap_or(body);
        let numerus = self.types.primitive(Primitive::Int);
        let coordinate_start = nested.storage.params.len();
        for (def_id, name) in coordinates {
            // Use the checked coordinate width, including reads in conversion preludes.
            let ty = reduction_coordinate_type(Some(term_body), None, *def_id).unwrap_or(numerus);
            nested.add_param(*def_id, *name, ty, HirParamMode::Owned, span);
        }
        let rank = virtual_domain.map_or(coordinates.len(), |domain| domain.rank());
        for _ in coordinates.len()..rank {
            let local = nested.next_local_id();
            let ty = MirType::semantic(numerus);
            nested
                .storage
                .params
                .push(MirParam { local, name: None, ty, mode: MirParamMode::Owned, span });
            nested
                .storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span });
        }
        let coordinate_facts: Vec<MirFilumCoordinate> = (0..rank)
            .map(|axis| MirFilumCoordinate {
                local: nested.storage.params[coordinate_start + axis].local,
                name: coordinates.get(axis).map(|(_, name)| *name),
            })
            .collect();
        // With a binder conversion the element parameter carries the raw binder; the
        // prelude statement prepended to the helper body declares the authored binder
        // as its own local, so the term statements read the converted value.
        let element_param = if virtual_domain.is_some() {
            None
        } else {
            conversion
                .and_then(|(_, raw)| raw.copied())
                .or(binding.copied())
        };
        let binder_name = match conversion {
            Some((_, Some(raw))) => Some(raw.1),
            // Extras-only or no conversion: the primary binder names the element.
            Some((_, None)) | None => binding.map(|(_, name)| *name),
        };
        if let Some((def_id, name)) = element_param {
            nested.add_param(def_id, name, element_ty, HirParamMode::Owned, span);
        } else {
            let local = nested.next_local_id();
            let ty = MirType::semantic(element_ty);
            nested
                .storage
                .params
                .push(MirParam { local, name: None, ty, mode: MirParamMode::Owned, span });
            nested
                .storage
                .locals
                .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span });
        }
        let binder_local = nested.storage.params.last()?.local;
        let blocks = if let Some(domain) = virtual_domain {
            let binding = binding?.0;
            let coordinate_locals: Vec<_> = coordinate_facts
                .iter()
                .map(|coordinate| coordinate.local)
                .collect();
            match nested.lower_virtual_reduction_term(term_body, domain, &named_axes, binding, &coordinate_locals) {
                Some(blocks) => blocks,
                None => {
                    self.errors.extend(nested.errors);
                    return None;
                }
            }
        } else {
            nested.lower_body(term_body)
        };
        let nested_synthetics = nested.take_synthetic_functions();
        let nested_environments = nested.take_closure_environments();
        let nested_metadata = nested.take_device_function_metadata();
        let nested_error_count = nested.errors.len();
        self.errors.extend(nested.errors);
        if nested_error_count > 0 {
            return None;
        }
        args.extend(
            captures
                .iter()
                .map(|capture| MirOperand::Place(capture.source_place.clone())),
        );
        args.push(MirOperand::Constant(MirConstant::Function(id)));
        args.extend(group_args);
        let term_params = nested.storage.params.clone();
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
        self.synthetics.device_metadata.insert(
            id,
            MirDeviceFunctionMetadata {
                identity: MirSyntheticFunctionIdentity {
                    parent: self.signature.parent_function_id,
                    ordinal: id.0 - self.signature.parent_function_id.0,
                },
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
            },
        );
        let virtual_metadata = if let Some(domain) = virtual_domain {
            let (predicate, predicate_args) = self.virtual_reduction_predicate_helper(
                domain,
                &named_axes,
                virtual_filter,
                binding?.0,
                coordinates,
                conversion.map(|(prelude, _)| prelude),
                span,
            )?;
            let predicate_captures = u32::try_from(predicate_args.len()).ok()?;
            args.extend(predicate_args);
            args.push(MirOperand::Constant(MirConstant::Function(predicate)));
            let integer_factor_plan =
                self.build_device_space_factor_plan(&super::reduction::space_opt::DeviceFactorPlanRequest {
                    virtual_domain: domain,
                    virtual_filter,
                    op,
                    form,
                    coordinates,
                    coordinate_facts: &coordinate_facts,
                    binding,
                    conversion,
                    named_axes: &named_axes,
                    body,
                    has_fallback,
                    fallback_operand: has_fallback.then(|| args.first()).flatten(),
                    predicate_captures,
                    captures: &captures,
                    term_params: &term_params,
                    binder_local,
                    group: group.as_ref(),
                    result_mir_ty,
                    expr,
                });
            Some(radix_mir::MirVirtualReduceDomain {
                extents: domain.extents_u64()?,
                has_fallback,
                predicate_captures,
                integer_factor_plan,
            })
        } else {
            None
        };
        let declaration = MirFilumReduceOp {
            virtual_domain: virtual_metadata,
            op,
            form,
            ordered: filum == Some(radix_hir::HirFilumDirective::Ordered),
            filum_binder: self.lane_binder_symbol(filum),
            term_binder: binder_local,
            term_binder_name: binder_name,
            coordinates: coordinate_facts,
            lane_width: GRID_REDUCE_WORKGROUP,
            term_body: Vec::new(),
            term_captures: Some(u32::try_from(captures.len()).ok()?),
            term_result: binder_local,
            term_ty,
            group,
        };
        let call = self.runtime_call_value(MirIntrinsic::ThreadReduce(declaration), args, result_mir_ty, span);
        let result = self.materialize_operand_place(call, result_mir_ty, span);
        Some(MirOperand::Place(result))
    }

    /// Capture declared-form term statements; `stmt.rs` redirects `redde` to `term_result`.
    /// A binder-conversion prelude is visited ahead of the body, so its local lands in
    /// the captured statements and initializes the converted binder per element before
    /// the term runs. Only statements survive, concatenated in allocation order: the body must not
    /// depend on discarded scratch CFG edges. Restore the current block and discard
    /// scratch blocks, but keep allocated storage, value counters, and errors.
    /// No scratch terminator records a missing-term error; the presence of any
    /// terminator is not a check that every path yielded a valued `redde`.
    pub(super) fn capture_filum_term_body(
        &mut self,
        body: &HirBlock,
        prelude: Option<&[HirStatement]>,
        term_result: MirLocalId,
        term_mir_ty: MirType,
        span: Span,
    ) -> Vec<MirStatement> {
        let blocks_mark = self.blocks.len();
        let saved_current = self.storage.frontier.current();
        let capture_entry = self.fresh_block(span);
        let capture_exit = self.fresh_block(span);
        self.storage.frontier.restore_current(Some(capture_entry));
        self.with_breakable(Some(capture_exit), capture_exit, None, None, |builder| {
            builder.with_return_target(
                super::super::ReturnTarget::ThreadCapture(FilumCapture { term_result, ty: term_mir_ty }),
                |builder| {
                    if let Some(prelude) = prelude {
                        for statement in prelude {
                            builder.visit_stmt(statement);
                        }
                    }
                    // A prelude that trapped on every path (a failing conversion with no
                    // recovery) leaves the frontier closed; the term body is unreachable
                    // and must not be visited into a sealed region.
                    if builder.current_is_open() {
                        builder.visit_block(body);
                    }
                },
            );
        });
        if !self.blocks[blocks_mark..]
            .iter()
            .any(|block| block.terminator.is_some())
        {
            self.errors
                .push(MirError::unsupported(span, "filum reduce term body without a valued redde"));
        }
        let term_body: Vec<MirStatement> = self.blocks[blocks_mark..]
            .iter()
            .flat_map(|block| block.statements.iter().cloned())
            .collect();
        self.blocks.truncate(blocks_mark);
        self.storage.frontier.restore_current(saved_current);
        term_body
    }
}

#[cfg(test)]
#[path = "grouped_reduction_test.rs"]
mod tests;
