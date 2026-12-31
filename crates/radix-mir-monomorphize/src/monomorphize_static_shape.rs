//! Static shape extent evaluation helpers extracted from `monomorphize.rs`
//! (file-size split, 2026-12-27).

use super::*;

/// Evaluate a scalar-argument operand to a nonnegative `u64` extent when it is
/// a supported constant.
pub(super) fn static_scalar_operand_value(operand: &MirOperand) -> Option<u64> {
    match operand {
        MirOperand::Constant(constant) => match constant {
            MirConstant::Int(value) => u64::try_from(*value).ok(),
            MirConstant::UInt(value) => Some(*value),
            // An extent/tuple-size fold is an integral value carried as a float;
            // bare size-parameter folds use the integer arms above.
            MirConstant::Float(value) => float_shape_extent(*value),
            MirConstant::Magnus(_)
            | MirConstant::Rational { .. }
            | MirConstant::Decimal { .. }
            | MirConstant::Bool(_)
            | MirConstant::Unit
            | MirConstant::String(_)
            | MirConstant::Ascii(_)
            | MirConstant::Nil
            | MirConstant::Bytes(_)
            | MirConstant::Regex { .. }
            | MirConstant::Function(_)
            | MirConstant::ShapeSize { .. } => None,
        },
        MirOperand::Place(_) | MirOperand::Temp(_) | MirOperand::Value(_) => None,
    }
}

/// Evaluate a shape-check expression from constants and declared operand types.
/// `None` conservatively preserves the runtime relation: this includes missing
/// operands/axes, projected or field-axis reads, unsupported constants, overflow,
/// negative results, and non-exact or zero-divisor division.
pub(super) fn static_shape_value(
    types: &TypeTable,
    scope: &FunctionTypeScope,
    args: &[MirOperand],
    expr: &MirShapeExpr,
) -> Option<u64> {
    match expr {
        MirShapeExpr::Literal(value) => Some(*value),
        MirShapeExpr::Product(factors) => factors.iter().try_fold(1u64, |product, factor| {
            product.checked_mul(static_shape_value(types, scope, args, factor)?)
        }),
        MirShapeExpr::ScalarArgument { argument } => {
            static_scalar_operand_value(args.get(usize::try_from(*argument).ok()?)?)
        }
        MirShapeExpr::TensorAxis { argument, axis } => {
            let MirOperand::Place(place) = args.get(usize::try_from(*argument).ok()?)? else {
                return None;
            };
            if !place.projections.is_empty() {
                return None;
            }
            let ty = match place.base {
                MirPlaceBase::Local(local) => scope.locals.get(&local)?,
                MirPlaceBase::Temp(temp) => scope.temps.get(&temp)?,
            };
            static_axis_extent(types, ty.semantic_id(), *axis)
        }
        MirShapeExpr::TensorFieldAxis { .. } => None,
        MirShapeExpr::Affine { base, offset } => {
            let base = i128::from(static_shape_value(types, scope, args, base)?);
            u64::try_from(base.checked_add(*offset)?).ok()
        }
        MirShapeExpr::Divide { numerator, divisor } => {
            let numerator = static_shape_value(types, scope, args, numerator)?;
            (*divisor != 0 && numerator % divisor == 0).then(|| numerator / divisor)
        }
    }
}

/// Convert an integral, nonnegative float extent only when it is inside `u64`.
/// The exclusive 2^64 bound avoids the rounded `u64::MAX as f64` endpoint.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // WHY: validated range and integrality make this float-to-extent cast exact.
pub(super) fn float_shape_extent(value: f64) -> Option<u64> {
    if value.is_finite()
        && value >= 0.0
        && value.fract() == 0.0
        && value < 18_446_744_073_709_551_616.0
    {
        Some(value as u64)
    } else {
        None
    }
}

/// Read a literal tensor/vector/matrix/sparse axis through references/aliases.
/// A scalar shape node describes axis zero; tuple shapes index their dimensions.
/// Missing axes, nonliteral extents, and other type kinds return `None`.
pub(super) fn static_axis_extent(types: &TypeTable, mut ty: TypeId, axis: u32) -> Option<u64> {
    while let Type::Ref(_, inner) | Type::Alias(_, inner) = types.get(ty) {
        ty = *inner;
    }
    let (Type::Tensor(_, shape)
    | Type::Matrix(_, shape)
    | Type::Vector(_, shape)
    | Type::Sparse(_, shape)) = types.get(ty)
    else {
        return None;
    };
    let dim = match types.get_index(*shape) {
        IndexExpr::Tuple(dims) => *dims.get(usize::try_from(axis).ok()?)?,
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified
            if axis == 0 =>
        {
            *shape
        }
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => return None,
    };
    let IndexExpr::Literal(value) = types.get_index(dim) else {
        return None;
    };
    Some(*value)
}

/// Source defs of the `MirCallee::Definition` call sites in one function. A
/// rewritten generic call names a `MirCallee::Function` ID instead, so every
/// entry is a call still resolved by `DefId` when the program runs. Duplicates
/// preserve traversal order. Intrinsic/closure callback definitions are not
/// included; this is the template-retention walk, not a complete call graph.
pub(super) fn definition_callee_sources(function: &MirFunction) -> Vec<DefId> {
    let mut sources = Vec::new();
    for block in &function.blocks {
        for statement in &block.statements {
            if let MirStatementKind::Call {
                callee: MirCallee::Definition { source, .. },
                ..
            } = &statement.kind
            {
                sources.push(*source);
            }
        }
        if let MirTerminatorKind::TryCall {
            callee: MirCallee::Definition { source, .. },
            ..
        } = &block.terminator.kind
        {
            sources.push(*source);
        }
    }
    sources
}

/// Whether a function's declaration types still contain type or size parameters.
///
/// Checks parameters, locals, temporaries, and normal/alternate return types using
/// `type_contains_param` and the matching arena. It does not inspect statement,
/// terminator, callee, or intrinsic payloads, so `false` is not a whole-body proof
/// that all generic metadata has been substituted. The shared predicate also
/// treats nominal definitions as leaves and does not count runtime extents or
/// inference holes as parameters. This is a discovery/survivor predicate, not
/// a test that all types are resolved or that a function is executable.
pub fn function_contains_param(types: &TypeTable, function: &MirFunction) -> bool {
    function
        .params
        .iter()
        .any(|param| type_contains_param(types, param.ty.semantic_id()))
        || function
            .locals
            .iter()
            .any(|local| type_contains_param(types, local.ty.semantic_id()))
        || function
            .temps
            .iter()
            .any(|temp| type_contains_param(types, temp.ty.semantic_id()))
        || type_contains_param(types, function.return_ty.semantic_id())
        || function
            .error_ty
            .is_some_and(|error_ty| type_contains_param(types, error_ty.semantic_id()))
}

/// Recognize the staging representation of a deferred `limes` selector.
/// The pending-selector side table supplies the destination; an unprojected
/// write to that temp with the built-in clamp policy marks the placeholder.
/// Clamp alone is not enough to distinguish a real policy from deferred work.
pub(super) fn is_deferred_limes_placeholder(
    statement: &MirStatement,
    destination: MirTempId,
) -> bool {
    matches!(
        &statement.kind,
        MirStatementKind::RuntimeCall { destination: Some(place), call }
            if place.base == MirPlaceBase::Temp(destination)
                && place.projections.is_empty()
                && matches!(
                    &call.intrinsic,
                    MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp))
                )
    )
}

/// Return the first matching placeholder's recorded result type. `None` means
/// the destination/tag no longer identifies a placeholder in this function.
pub(super) fn deferred_limes_placeholder_return_ty(
    function: &MirFunction,
    destination: MirTempId,
) -> Option<MirType> {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| {
            if !is_deferred_limes_placeholder(statement, destination) {
                return None;
            }
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                return None;
            };
            Some(call.return_ty)
        })
}

/// Extract a policy type parameter through aliases only. Concrete policies,
/// access wrappers, and alias cycles return `None` rather than a guessed name.
pub(super) fn tensor_edge_policy_param_symbol(types: &TypeTable, mut ty: TypeId) -> Option<Symbol> {
    let mut seen = FxHashSet::default();
    while let Type::Alias(_, inner) = types.get(ty) {
        if !seen.insert(ty) {
            return None;
        }
        ty = *inner;
    }
    match types.get(ty) {
        Type::Param(symbol) => Some(*symbol),
        _ => None,
    }
}

/// Read a tensor element and statically known rank through aliases. Tuple length
/// gives rank even with symbolic dimensions; other specified shape expressions
/// denote rank one. Non-tensors, unknown shapes, and alias cycles return `None`.
pub(super) fn tensor_element_and_rank(
    types: &TypeTable,
    mut ty: TypeId,
) -> Option<(TypeId, usize)> {
    let mut seen = FxHashSet::default();
    while let Type::Alias(_, inner) = types.get(ty) {
        if !seen.insert(ty) {
            return None;
        }
        ty = *inner;
    }
    let Type::Tensor(element, shape) = types.get(ty) else {
        return None;
    };
    let rank = match types.get_index(*shape) {
        IndexExpr::Tuple(dimensions) => dimensions.len(),
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. } => 1,
        IndexExpr::Infer(_) | IndexExpr::Unspecified => return None,
    };
    Some((*element, rank))
}

/// Compare alias-resolution results for provider matching, without structural
/// equivalence or reference peeling. The resolver represents an alias cycle as
/// `None`, so two cyclic inputs currently compare equal. Provider metadata must
/// have terminating alias paths; this comparison does not validate that fact.
pub(super) fn same_type_identity(types: &TypeTable, left: TypeId, right: TypeId) -> bool {
    // Provider identities normally terminate at non-alias nodes; guard cycles
    // so malformed metadata does not make this lookup loop forever.
    fn resolved(types: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
        let mut seen = FxHashSet::default();
        while let Type::Alias(_, inner) = types.get(ty) {
            if !seen.insert(ty) {
                return None;
            }
            ty = *inner;
        }
        Some(ty)
    }
    resolved(types, left) == resolved(types, right)
}

#[cfg(test)]
#[path = "monomorphize_test.rs"]
mod tests;

#[cfg(test)]
#[path = "monomorphize_proof_test.rs"]
mod proof_tests;

pub(super) fn shadowed_owner_declarations(hir: &radix_hir::HirModule, source: DefId) -> Vec<DefId> {
    for item in &hir.items {
        if let HirItemKind::Struct(strukt) = &item.kind
            && let Some(method) = strukt.methods.iter().find(|method| method.def_id == source)
        {
            return super::shadowed_owner_size_params(strukt, method)
                .into_iter()
                .map(|(_, owner)| owner.def_id)
                .collect();
        }
    }
    Vec::new()
}

pub(super) fn shadowed_owner_sizes(
    hir: &radix_hir::HirModule,
    source: DefId,
) -> Vec<(usize, Symbol)> {
    for item in &hir.items {
        if let HirItemKind::Struct(strukt) = &item.kind
            && let Some(method) = strukt.methods.iter().find(|method| method.def_id == source)
        {
            return super::shadowed_owner_size_params(strukt, method)
                .into_iter()
                .map(|(i, owner)| (i, owner.name))
                .collect();
        }
    }
    Vec::new()
}
