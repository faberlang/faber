use super::*;

/// Resolve a nested call's shape through its parent instance without interning.
///
/// All IDs and binding symbols must belong to `types` and its companion interner.
/// Literals/runtime origins pass through; parameters follow parent bindings.
/// Changed tuples/arithmetic terms must already exist in the index arena, and
/// folded arithmetic must have an existing literal node. Unchanged expressions
/// are preserved rather than evaluated again.
///
/// `None` means an unbound/self-bound parameter, inference hole, unspecified
/// term, failed arithmetic, or absent interned result. No diagnostic is emitted.
/// Binding chains must not contain indirect cycles: only a direct self-binding
/// is guarded, and indirect cycle freedom is not verified here. Runtime values
/// are never read; key construction chooses the callee's stable formal witness
/// for runtime-bearing sizes, except an aggregate-carried size, whose instance
/// keeps the caller's own index instead.
pub fn resolve_parent_shape_binding(
    types: &TypeTable,
    shape: IndexId,
    parent_shape_bindings: &MirShapeBindings,
) -> Option<IndexId> {
    match types.get_index(shape) {
        IndexExpr::Literal(_) | IndexExpr::Runtime(_) | IndexExpr::LengthRange { .. } => {
            Some(shape)
        }
        IndexExpr::Param(name) => parent_shape_bindings.get(name).copied().and_then(|bound| {
            (bound != shape)
                .then(|| resolve_parent_shape_binding(types, bound, parent_shape_bindings))
                .flatten()
        }),
        IndexExpr::Affine { base, offset } => {
            resolve_affine_parent_shape(types, shape, *base, *offset, parent_shape_bindings)
        }
        IndexExpr::Scale { base, factor } => {
            resolve_scale_parent_shape(types, shape, *base, *factor, parent_shape_bindings)
        }
        IndexExpr::Divide { numerator, divisor } => {
            resolve_divide_parent_shape(types, shape, *numerator, *divisor, parent_shape_bindings)
        }
        IndexExpr::Add { .. } | IndexExpr::Subtract { .. } => {
            radix_types::evaluate_index_dimension(shape, types)
                .ok()
                .flatten()
                .map(|_| shape)
        }
        IndexExpr::Tuple(dims) => {
            resolve_tuple_parent_shape(types, shape, dims, parent_shape_bindings)
        }
        IndexExpr::Infer(_) | IndexExpr::Unspecified => None,
    }
}

/// Resolve an `IndexExpr::Affine` node through `parent_shape_bindings` without
/// interning new index entries.
pub(super) fn resolve_affine_parent_shape(
    types: &TypeTable,
    shape: IndexId,
    base: IndexId,
    offset: i128,
    parent_shape_bindings: &MirShapeBindings,
) -> Option<IndexId> {
    let resolved_base = resolve_parent_shape_binding(types, base, parent_shape_bindings)?;
    if resolved_base == base {
        return Some(shape);
    }
    if let Some(value) = radix_types::evaluate_index_dimension(resolved_base, types).ok()? {
        let value = i128::from(value).checked_add(offset)?;
        return u64::try_from(value)
            .ok()
            .and_then(|value| find_literal_index(types, value));
    }
    (0..types.index_count()).find_map(|index| {
        let candidate = u32::try_from(index).ok().map(IndexId)?;
        matches!(
            types.get_index(candidate),
            IndexExpr::Affine { base, offset: candidate_offset }
                if *base == resolved_base && *candidate_offset == offset
        )
        .then_some(candidate)
    })
}

/// Resolve an `IndexExpr::Scale` node through `parent_shape_bindings` without
/// interning new index entries.
pub(super) fn resolve_scale_parent_shape(
    types: &TypeTable,
    shape: IndexId,
    base: IndexId,
    factor: u64,
    parent_shape_bindings: &MirShapeBindings,
) -> Option<IndexId> {
    let resolved_base = resolve_parent_shape_binding(types, base, parent_shape_bindings)?;
    if resolved_base == base {
        return Some(shape);
    }
    if let Some(value) = radix_types::evaluate_index_dimension(resolved_base, types).ok()? {
        return value
            .checked_mul(factor)
            .and_then(|product| find_literal_index(types, product));
    }
    (0..types.index_count()).find_map(|index| {
        let candidate = u32::try_from(index).ok().map(IndexId)?;
        matches!(
            types.get_index(candidate),
            IndexExpr::Scale { base, factor: candidate_factor }
                if *base == resolved_base && *candidate_factor == factor
        )
        .then_some(candidate)
    })
}

/// Resolve an `IndexExpr::Divide` node through `parent_shape_bindings` without
/// interning new index entries.
pub(super) fn resolve_divide_parent_shape(
    types: &TypeTable,
    shape: IndexId,
    numerator: IndexId,
    divisor: u64,
    parent_shape_bindings: &MirShapeBindings,
) -> Option<IndexId> {
    if divisor == 0 {
        return None;
    }
    let resolved_numerator = resolve_parent_shape_binding(types, numerator, parent_shape_bindings)?;
    if resolved_numerator == numerator {
        return Some(shape);
    }
    if let Some(value) = radix_types::evaluate_index_dimension(resolved_numerator, types).ok()? {
        if value % divisor != 0 {
            return None;
        }
        return find_literal_index(types, value / divisor);
    }
    (0..types.index_count()).find_map(|index| {
        let candidate = u32::try_from(index).ok().map(IndexId)?;
        matches!(
            types.get_index(candidate),
            IndexExpr::Divide { numerator, divisor: candidate_divisor }
                if *numerator == resolved_numerator && *candidate_divisor == divisor
        )
        .then_some(candidate)
    })
}

/// Resolve an `IndexExpr::Tuple` node through `parent_shape_bindings` without
/// interning new index entries.
pub(super) fn resolve_tuple_parent_shape(
    types: &TypeTable,
    shape: IndexId,
    dims: &[IndexId],
    parent_shape_bindings: &MirShapeBindings,
) -> Option<IndexId> {
    let resolved = dims
        .iter()
        .map(|dim| resolve_parent_shape_binding(types, *dim, parent_shape_bindings))
        .collect::<Option<Vec<_>>>()?;
    if resolved == dims {
        return Some(shape);
    }
    (0..types.index_count()).find_map(|index| {
        let candidate = u32::try_from(index).ok().map(IndexId)?;
        matches!(types.get_index(candidate), IndexExpr::Tuple(candidate_dims) if candidate_dims == &resolved)
            .then_some(candidate)
    })
}

/// Interned `IndexExpr::Literal` node for a concrete extent, if present.
pub(super) fn find_literal_index(types: &TypeTable, value: u64) -> Option<IndexId> {
    (0..types.index_count()).find_map(|index| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "IndexId is a u32 arena index by design"
        )]
        let id = IndexId(index as u32);
        matches!(types.get_index(id), IndexExpr::Literal(found) if *found == value).then_some(id)
    })
}

/// Total element count of a concrete size or whole-shape term. A scalar
/// literal is its own extent; a tuple multiplies its literal axes, matching
/// the product a hidden scalar carrier stands for at run time. Any
/// parameter, runtime extent, or arithmetic term returns `None`.
pub fn literal_size_product(types: &TypeTable, index: IndexId) -> Option<u64> {
    match types.get_index(index) {
        IndexExpr::Literal(value) => Some(*value),
        IndexExpr::Tuple(dims) => {
            dims.iter()
                .try_fold(1u64, |product, dim| match types.get_index(*dim) {
                    IndexExpr::Literal(value) => product.checked_mul(*value),
                    IndexExpr::Param(_)
                    | IndexExpr::Runtime(_)
                    | IndexExpr::LengthRange { .. }
                    | IndexExpr::Affine { .. }
                    | IndexExpr::Scale { .. }
                    | IndexExpr::Divide { .. }
                    | IndexExpr::Add { .. }
                    | IndexExpr::Subtract { .. }
                    | IndexExpr::Tuple(_)
                    | IndexExpr::Infer(_)
                    | IndexExpr::Unspecified => None,
                })
        }
        IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => None,
    }
}

/// Find the first interned tuple whose dimensions exactly match literal extents.
///
/// This read-only lookup supports explicit shape witnesses. Every child must be
/// a literal node, not merely an expression evaluating to that literal. Empty
/// `dims` matches an empty tuple; `None` means no exact tuple exists and callers
/// must diagnose a missing witness rather than invent an index.
pub fn find_literal_shape_index(types: &TypeTable, dims: &[u64]) -> Option<IndexId> {
    (0..types.index_count()).find_map(|index| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "IndexId is a u32 arena index by design"
        )]
        let id = IndexId(index as u32);
        let IndexExpr::Tuple(found) = types.get_index(id) else {
            return None;
        };
        (found.len() == dims.len()
            && found.iter().zip(dims).all(
                |(dim, value)| matches!(types.get_index(*dim), IndexExpr::Literal(v) if v == value),
            ))
        .then_some(id)
    })
}

/// Find an existing parameter node for a forwarded symbolic size. Reusing the
/// caller's index identity keeps insert-only shape bindings consistent; absent
/// symbols return `None` without interning a second representation.
pub(super) fn find_param_index(types: &TypeTable, sym: radix_lexer::Symbol) -> Option<IndexId> {
    (0..types.index_count()).find_map(|index| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "IndexId is a u32 arena index by design"
        )]
        let id = IndexId(index as u32);
        matches!(types.get_index(id), IndexExpr::Param(found) if *found == sym).then_some(id)
    })
}

/// Preserve HIR parameter order/kind without carrying syntax into instance keys.
/// Runtime witnesses start absent and are filled from analyzed shape obligations.
pub(super) fn generic_param_names(params: &[radix_hir::HirTypeParam]) -> Vec<OrderedParam> {
    params
        .iter()
        .map(|param| OrderedParam {
            name: param.name,
            kind: match param.kind {
                radix_syntax::GenericParamKind::Type => ParamKind::Typus,
                radix_syntax::GenericParamKind::Size => ParamKind::Magnitudo,
                radix_syntax::GenericParamKind::Policy => ParamKind::Via,
            },
            runtime_witness: None,
        })
        .collect()
}

/// Complete deferred type/shape substitutions before layouts and MIR validation.
///
/// `hir`, `functions`, and instance keys must share definition, type, index, and
/// symbol identities. `types` is the lowering-owned extension arena, not the
/// analyzed module's arena. Keys carry type-only and size-only arguments in
/// declaration order. Each key must supply all declared arguments of each kind;
/// binding construction zips without checking lengths. Records lacking a matching
/// HIR parameter list or function ID are silently skipped, so callers must provide
/// complete side tables. Traversed type/index graphs must be acyclic.
///
/// Matching instances have declaration types and supported statement metadata
/// re-instantiated into `types`, including substitutions the read-only pass
/// deferred. Re-instantiated `MirType` values are semantic-only: input layout
/// handles are discarded rather than reused for a potentially changed type.
/// Shape-size folding produces integer constants for bare size parameters and
/// float constants for extent/tuple-size queries; equal static shape checks are
/// then folded. Runtime-bearing types need not become literal shapes. All
/// supplied functions are then scanned for surviving shape-size constants and
/// passed through deferred vector-operation expansion, including when
/// `monomorphizations` is empty.
///
/// An empty result means these checks succeeded, not that MIR is validated or
/// that every body payload was checked for generic parameters. In particular,
/// the parameter-survivor predicate inspects declarations only. Layout rebuilding
/// and `ValidatedMir` construction remain the caller's responsibility.
///
/// # Errors
///
/// Returns accumulated `MirError` values for failed substitutions, parameters
/// remaining in a finalized instance's declarations, surviving shape-size
/// constants, or failed deferred vector expansion. Mutation is not rolled back
/// on error; callers must discard error-bearing output before backend use.
/// Invalid concrete index arithmetic can be retained structurally by mutable
/// substitution, so the error list is not an arithmetic-validity proof either.
///
/// # Panics
///
/// Invalid type/index handles can panic during arena access. Shape-size total
/// folding multiplies dimensions as `i64` without checked arithmetic: an
/// overflowing intermediate product panics with overflow checks enabled and
/// wraps without them. Callers requiring an exact count must ensure those
/// products fit; this condition is not converted to a `MirError` here.
pub fn finalize_monomorphized_shapes(
    hir: &radix_hir::HirModule,
    types: &mut TypeTable,
    functions: &mut [MirFunction],
    monomorphizations: &[MirMonomorphization],
) -> Vec<MirError> {
    finalize_monomorphized_shapes_with_device_metadata(
        hir,
        types,
        functions,
        monomorphizations,
        None,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn finalize_monomorphized_shapes_with_device_metadata(
    hir: &radix_hir::HirModule,
    types: &mut TypeTable,
    functions: &mut [MirFunction],
    monomorphizations: &[MirMonomorphization],
    device_function_metadata: Option<&super::super::MirDeviceFunctionMetadataMap>,
    projection_context: Option<(
        &radix_semantic_core::scope::Resolver,
        &radix_lexer::Interner,
    )>,
    mut closure_environments: Option<&mut [MirClosureEnvironment]>,
) -> Vec<MirError> {
    let mut errors = Vec::new();
    let param_order = generic_param_order(hir);
    // Mutable indexed instantiation records its own arena additions. Reuse this
    // lookup across the batch; do not build a full-table index for every type.
    let index = ExistingTypeIndex::build(types);
    let function_index = MirFunctionIndex::for_functions(functions);
    for monomorphization in monomorphizations {
        let Some(params) = param_order.get(&monomorphization.key.source) else {
            continue;
        };
        let type_bindings = type_bindings_for_key(params, &monomorphization.key.type_args);
        let mut shape_bindings = shape_bindings_for_key(params, &monomorphization.key.shape_args);
        if let Some((resolver, interner)) = projection_context {
            bind_assoc_size_projections(
                types,
                resolver,
                interner,
                &type_bindings,
                &mut shape_bindings,
            );
        }
        let policy_bindings = policy_bindings_for_key(params, &monomorphization.key.policy_args);
        let mut helpers = Vec::new();
        if let Some(function) = function_index.function_mut(functions, monomorphization.function) {
            collect_synthetic_calls(function, &mut helpers);
            finalize_instance_function(
                types,
                function,
                &type_bindings,
                &shape_bindings,
                &policy_bindings,
                &index,
                &mut errors,
            );
            let shadows = shadowed_owner_sizes(hir, monomorphization.key.source);
            let visible_sizes = params
                .iter()
                .filter(|p| p.kind == ParamKind::Magnitudo)
                .count();
            if !shadows.is_empty()
                && let Some(receiver) = function.params.first()
            {
                let receiver_local = receiver.local;
                if let Type::Applied(base, mut args) = types.get(receiver.ty.semantic_id()).clone()
                {
                    for ((position, _), owner_index) in shadows
                        .iter()
                        .zip(monomorphization.key.shape_args.iter().skip(visible_sizes))
                    {
                        args[*position] = radix_types::AppliedArg::Size(*owner_index);
                    }
                    let receiver_ty = MirType::semantic(types.intern(Type::Applied(base, args)));
                    function.params[0].ty = receiver_ty;
                    if let Some(local) = function
                        .locals
                        .iter_mut()
                        .find(|local| local.id == receiver_local)
                    {
                        local.ty = receiver_ty;
                    }
                }
            }
        }
        if let Some(prelaunch_id) = device_function_metadata
            .and_then(|metadata| metadata.get(&monomorphization.function))
            .and_then(|row| row.prelaunch)
            && let Some(prelaunch) = function_index.function_mut(functions, prelaunch_id)
        {
            collect_synthetic_calls(prelaunch, &mut helpers);
            finalize_instance_function(
                types,
                prelaunch,
                &type_bindings,
                &shape_bindings,
                &policy_bindings,
                &index,
                &mut errors,
            );
        }
        let mut visited = FxHashSet::default();
        while let Some(id) = helpers.pop() {
            if !visited.insert(id) {
                continue;
            }
            let Some(helper) = function_index.function_mut(functions, id) else {
                continue;
            };
            if helper.source.is_some() {
                continue;
            }
            collect_synthetic_calls(helper, &mut helpers);
            if function_contains_param(types, helper) {
                finalize_instance_function(
                    types,
                    helper,
                    &type_bindings,
                    &shape_bindings,
                    &policy_bindings,
                    &index,
                    &mut errors,
                );
            } else {
                super::super::checked_runtime::finalize_byte_view_helper_size(
                    types,
                    helper,
                    &mut errors,
                );
            }
            if let Some(envs) = closure_environments.as_deref_mut()
                && let Some(env) = envs.iter_mut().find(|env| env.function == id)
                && super::monomorphize_closures::closure_env_contains_param(types, env)
            {
                let mut finalizer = ShapeFinalizer {
                    types,
                    type_bindings: &type_bindings,
                    shape_bindings: &shape_bindings,
                    policy_bindings: &policy_bindings,
                    span: helper.span,
                    index: &index,
                    errors: &mut errors,
                };
                if finalizer.finalize_type_in_place(&mut env.value_ty) {
                    for capture in &mut env.captures {
                        if !finalizer.finalize_type_in_place(&mut capture.ty) {
                            break;
                        }
                    }
                }
            }
        }
    }

    // Scan the whole supplied function set, not just recorded instances: a
    // retained template or helper must not leak an unresolved shape-size scalar
    // to a backend. The substitution helpers intentionally leave unresolvable
    // terms intact so this check can give them one stable diagnostic.
    for function in functions.iter_mut() {
        if function_contains_shape_size(function) {
            errors.push(MirError::validation(
                function.span,
                UNRESOLVED_SHAPE_SIZE_SURVIVOR,
            ));
        }
    }
    // Lane expansion needs finalized widths, so it follows substitution. It
    // also visits non-generic functions and can append further errors even if
    // an earlier instance failed; errors prevent the parent from using the MIR.
    for function in functions.iter_mut() {
        if !function_contains_param(types, function) {
            super::super::checked_runtime::finalize_byte_view_helper_size(
                types,
                function,
                &mut errors,
            );
        }
        super::super::expand_deferred_vector_ops(types, function, &mut errors);
    }
    errors
}

/// Gather direct helper calls, closure targets, and function-constant references;
/// concrete and source-owned callees are filtered by the caller.
pub(super) fn collect_synthetic_calls(function: &MirFunction, calls: &mut Vec<MirFunctionId>) {
    struct Collector<'a>(&'a mut Vec<MirFunctionId>);
    impl radix_mir::visit::MirVisitor for Collector<'_> {
        fn visit_callee(&mut self, callee: &MirCallee) {
            match callee {
                MirCallee::Function(id) => self.0.push(*id),
                MirCallee::Closure(closure) => self.0.push(closure.function),
                MirCallee::Value(_) | MirCallee::Definition { .. } => {}
            }
            radix_mir::visit::walk_callee(self, callee);
        }

        fn visit_value(&mut self, value: &MirValue) {
            if let MirValueKind::Closure(closure) = &value.kind {
                self.0.push(closure.function);
            }
            radix_mir::visit::walk_value(self, value);
        }

        fn visit_operand(&mut self, operand: &MirOperand) {
            if let MirOperand::Constant(MirConstant::Function(id)) = operand {
                self.0.push(*id);
            }
            radix_mir::visit::walk_operand(self, operand);
        }
    }
    radix_mir::visit::walk_function(&mut Collector(calls), function);
}

/// Finalize one monomorphized function (or its prelaunch clone), fold literal
/// tensor extents, and reject any surviving generic type parameters.
#[allow(clippy::too_many_arguments)]
pub(super) fn finalize_instance_function(
    types: &mut TypeTable,
    function: &mut MirFunction,
    type_bindings: &MirGenericBindings,
    shape_bindings: &MirShapeBindings,
    policy_bindings: &MirPolicyBindings,
    index: &ExistingTypeIndex,
    errors: &mut Vec<MirError>,
) {
    let mut finalizer = ShapeFinalizer {
        types,
        type_bindings,
        shape_bindings,
        policy_bindings,
        span: function.span,
        index,
        errors,
    };
    if !finalizer.finalize_function(function) {
        return;
    }
    fold_literal_tensor_extents(types, function);
    super::super::checked_runtime::finalize_byte_view_helper_size(types, function, errors);
    if function_contains_param(types, function) {
        errors.push(MirError::validation(
            function.span,
            format!(
                "function f{} contains unresolved generic type parameter",
                function.id.0
            ),
        ));
    }
}

/// Extract a bare storage key for an operand when it reads an unprojected
/// local or temporary.
fn operand_place_key(operand: &MirOperand) -> Option<PlaceKey> {
    match operand {
        MirOperand::Temp(temp) => Some(PlaceKey::Temp(*temp)),
        MirOperand::Place(place) if place.projections.is_empty() => Some(PlaceKey::of(&place.base)),
        MirOperand::Place(_) | MirOperand::Value(_) | MirOperand::Constant(_) => None,
    }
}

/// Collect bare locals/temps whose values reach non-conversion runtime
/// intrinsics directly or through copy assignments.
fn collect_intrinsic_fed_places(function: &MirFunction) -> FxHashSet<PlaceKey> {
    let mut intrinsic_fed: FxHashSet<PlaceKey> = FxHashSet::default();
    for statement in function.blocks.iter().flat_map(|block| &block.statements) {
        if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind
            && !matches!(call.intrinsic, MirIntrinsic::Convert(_))
        {
            intrinsic_fed.extend(call.args.iter().filter_map(operand_place_key));
        }
    }
    loop {
        let before = intrinsic_fed.len();
        for statement in function.blocks.iter().flat_map(|block| &block.statements) {
            if let MirStatementKind::Assign { place, value } = &statement.kind
                && place.projections.is_empty()
                && intrinsic_fed.contains(&PlaceKey::of(&place.base))
                && let MirValueKind::Operand(source) = &value.kind
                && let Some(source) = operand_place_key(source)
            {
                intrinsic_fed.insert(source);
            }
        }
        if intrinsic_fed.len() == before {
            return intrinsic_fed;
        }
    }
}

/// Read the statically known literal extent of `local`'s tensor axis, if its
/// finalized declaration fixes that dimension to a literal integer.
pub(super) fn literal_tensor_extent(
    types: &TypeTable,
    function: &MirFunction,
    local: MirLocalId,
    axis: u32,
) -> Option<i64> {
    let decl = function.locals.iter().find(|decl| decl.id == local)?;
    let Type::Tensor(_, shape) = types.get(decl.ty.semantic_id()) else {
        return None;
    };
    let dims = radix_types::i64s_from_literal_index(*shape, types)?;
    dims.get(usize::try_from(axis).ok()?).copied()
}

/// Return the constant integer extent if `statement` assigns an eligible bare
/// tensor local's static extent into a non-intrinsic-fed place.
fn foldable_tensor_extent(
    types: &TypeTable,
    function: &MirFunction,
    statement: &MirStatement,
    intrinsic_fed: &FxHashSet<PlaceKey>,
) -> Option<i64> {
    let MirStatementKind::Assign { place, value } = &statement.kind else {
        return None;
    };
    if !place.projections.is_empty() || intrinsic_fed.contains(&PlaceKey::of(&place.base)) {
        return None;
    }
    let MirValueKind::TensorExtent {
        tensor: MirOperand::Place(tensor),
        axis,
    } = &value.kind
    else {
        return None;
    };
    let (MirPlaceBase::Local(local), []) = (&tensor.base, tensor.projections.as_slice()) else {
        return None;
    };
    literal_tensor_extent(types, function, *local, *axis)
}

/// Fold each extent read of a bare tensor local whose finalized type fixes
/// that axis into the literal. A body generic over `size Q` reads `Q` from a
/// witnessing tensor's extent; an instance at a literal shape (`Q` bound to
/// 32) then reads 32, so its loop bounds and scales are constants on every
/// backend and a device kernel needs no run-time extent for that axis. An
/// instance at a run-time size keeps its reads.
///
/// An extent that reaches a runtime intrinsic's arguments (directly or
/// through copies) stays a read: reductions and scans take their grid's
/// extents as operands, and their plans trace them back to the tensor. A
/// numeric conversion (`Q ↦ f32`) is an ordinary use and folds.
pub(super) fn fold_literal_tensor_extents(types: &TypeTable, function: &mut MirFunction) {
    let intrinsic_fed = collect_intrinsic_fed_places(function);
    let mut folds = Vec::new();
    for (block_index, block) in function.blocks.iter().enumerate() {
        for (statement_index, statement) in block.statements.iter().enumerate() {
            if let Some(extent) = foldable_tensor_extent(types, function, statement, &intrinsic_fed)
            {
                folds.push((block_index, statement_index, extent));
            }
        }
    }
    for (block_index, statement_index, extent) in folds {
        if let MirStatementKind::Assign { value, .. } =
            &mut function.blocks[block_index].statements[statement_index].kind
        {
            value.kind = MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(extent)));
        }
    }
}

/// A bare storage base, for following copies in `fold_literal_tensor_extents`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum PlaceKey {
    Local(MirLocalId),
    Temp(MirTempId),
}

impl PlaceKey {
    fn of(base: &MirPlaceBase) -> Self {
        match base {
            MirPlaceBase::Local(local) => Self::Local(*local),
            MirPlaceBase::Temp(temp) => Self::Temp(*temp),
        }
    }
}

/// Stable fail-closed diagnostic for a shape-size scalar that survives
/// monomorphization (missing/unresolved/infer/unspecified/out-of-range).
const UNRESOLVED_SHAPE_SIZE_SURVIVOR: &str =
    "unresolved shape-size constant survives monomorphization";

/// Borrowed context for mutable type/shape finalization of one monomorphized
/// instance.
pub(super) struct ShapeFinalizer<'a> {
    pub(super) types: &'a mut TypeTable,
    type_bindings: &'a MirGenericBindings,
    shape_bindings: &'a MirShapeBindings,
    policy_bindings: &'a MirPolicyBindings,
    span: Span,
    index: &'a ExistingTypeIndex,
    pub(super) errors: &'a mut Vec<MirError>,
}

impl ShapeFinalizer<'_> {
    /// Finalize supported types in one instance, then repair/fold shape
    /// constants and static checks. Returns `false` after the first type
    /// failure in this function, preserving earlier mutations and appending
    /// the diagnostic.
    fn finalize_function(&mut self, function: &mut MirFunction) -> bool {
        if !self.finalize_declarations(function) {
            return false;
        }
        for block in &mut function.blocks {
            for statement in &mut block.statements {
                if !self.finalize_statement(statement) {
                    return false;
                }
            }
        }
        // TensorFromFlat producers may carry source-local shape indices: repair
        // them from the finalized result type before the general constant walk.
        // Ignore the helpers' success flags deliberately; unresolvable terms stay
        // intact for the caller's single shape-size survivor diagnostic. Static
        // checks are folded last so they can see the rewritten scalar constants.
        let _ = substitute_tensor_from_flat_shape_size_constants(
            self.types,
            function,
            self.shape_bindings,
        );
        let _ = substitute_shape_size_constants(self.types, function, self.shape_bindings);
        fold_static_shape_checks(self.types, function);
        true
    }

    /// Finalize declaration types on parameters, locals, temps, and exits.
    fn finalize_declarations(&mut self, function: &mut MirFunction) -> bool {
        for param in &mut function.params {
            if !self.finalize_type_in_place(&mut param.ty) {
                return false;
            }
        }
        for local in &mut function.locals {
            if !self.finalize_type_in_place(&mut local.ty) {
                return false;
            }
        }
        for temp in &mut function.temps {
            if !self.finalize_type_in_place(&mut temp.ty) {
                return false;
            }
        }
        if !self.finalize_type_in_place(&mut function.return_ty) {
            return false;
        }
        if let Some(error_ty) = &mut function.error_ty
            && !self.finalize_type_in_place(error_ty)
        {
            return false;
        }
        true
    }

    /// Finalize result, aggregate, and conversion endpoint types stored
    /// directly in statements, not types nested in value/operation payloads.
    /// Ordinary call payloads are left alone here; call discovery and earlier
    /// substitution own their callee rewrites. Terminators are not visited.
    fn finalize_statement(&mut self, statement: &mut MirStatement) -> bool {
        let statement_span = statement.span;
        match &mut statement.kind {
            MirStatementKind::Assign { value, .. } => self.finalize_type_in_place(&mut value.ty),
            MirStatementKind::RuntimeCall { call, .. } => {
                self.finalize_runtime_call(call, statement_span)
            }
            MirStatementKind::Construct { aggregate, .. } => {
                self.finalize_type_in_place(&mut aggregate.ty)
            }
            MirStatementKind::Call { .. } => true,
        }
    }

    /// Finalize term and group-key types on a `FilumReduce` intrinsic and
    /// resolve its grouped output dimensions.
    pub(super) fn finalize_filum_reduce(
        &mut self,
        call_return_ty: MirType,
        filum: &mut MirFilumReduceOp,
        statement_span: Span,
    ) -> bool {
        if !self.finalize_type_in_place(&mut filum.term_ty) {
            return false;
        }
        let Some(group) = &mut filum.group else {
            return true;
        };
        for key in &mut group.keys {
            if !self.finalize_type_in_place(&mut key.key_ty) {
                return false;
            }
        }
        super::super::control::finalize_filum_group_dimensions(
            self.types,
            call_return_ty,
            group,
            statement_span,
            self.errors,
        )
    }

    /// Intern one type/shape substitution in place using the batch index.
    pub(super) fn finalize_type_in_place(&mut self, ty: &mut MirType) -> bool {
        match instantiate_generic_type_with_policies(
            self.types,
            *ty,
            self.type_bindings,
            self.shape_bindings,
            self.policy_bindings,
            self.span,
            self.index,
        ) {
            Ok(updated) => {
                *ty = updated;
                true
            }
            Err(error) => {
                self.errors
                    .push(MirError::validation(error.span, error.message));
                false
            }
        }
    }
}

/// Remove tensor shape-check relations whose two sides evaluate equally.
///
/// `types` must match the function's identities and should already contain its
/// finalized substitutions. Reference/alias paths followed for axis types must
/// terminate. The evaluator uses literal extents of unprojected local/temp
/// places, supported scalar constants, and checked arithmetic; it does not
/// execute code or propagate values through assignments.
///
/// Only destination-free `TensorShapeCheck` runtime calls are changed. Unknown
/// or disagreeing relations remain for runtime checking, and size bindings are
/// always preserved because they can establish witnesses even without relations.
/// A check with neither relations nor size bindings is removed. No errors are
/// emitted and no type entries are created; this is not a validation pass.
/// Other statements keep their order, but removing checks changes statement
/// positions, so saved call-site positions must no longer be in use.
///
/// # Panics
///
/// An out-of-range type or index handle reached through an operand's declared
/// type can panic in the arena accessor; handle validity is a caller invariant.
pub fn fold_static_shape_checks(types: &TypeTable, function: &mut MirFunction) {
    let scope = FunctionTypeScope::from_function(function);
    for block in &mut function.blocks {
        block.statements.retain_mut(|statement| {
            let MirStatementKind::RuntimeCall {
                destination: None,
                call,
            } = &mut statement.kind
            else {
                return true;
            };
            let MirIntrinsic::TensorShapeCheck(check) = &mut call.intrinsic else {
                return true;
            };
            let args = &call.args;
            check.relations.retain(|relation| {
                let left = static_shape_value(types, &scope, args, &relation.left);
                let right = static_shape_value(types, &scope, args, &relation.right);
                !matches!((left, right), (Some(left), Some(right)) if left == right)
            });
            !check.relations.is_empty() || !check.size_bindings.is_empty()
        });
    }
}
