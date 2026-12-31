//! Shared lowering error, pending-policy, and pure MIR helper types for monomorphization and
//! cross-module generic instantiation.

use handroll::FxHashSet;
use radix_hir::{DefId, HirExpressionKind, HirMethod, HirStruct, HirTypeParam};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::device::MirDeviceFunctionMetadataMap;
use radix_mir::vector_expand::expand_vector_ops;
use radix_mir::{
    MirBinOp, MirConstant, MirFilumGroupOp, MirFunction, MirFunctionId, MirIntrinsic, MirOperand,
    MirStatementKind, MirTempId, MirType, MirValue, MirValueKind,
};
use radix_semantic_facts::analyzed_application::AnalyzedModuleApplicationView;
use radix_types::{
    IndexExpr, IndexId, MirCollectionOp, SemanticMutability, Type, TypeId, TypeTable,
    i64s_from_literal_index,
};
use std::sync::Arc;

use crate::tensor_edge::{MirTensorPolicyDestination, MirTensorPolicyOp};
use handroll::FxHashMap;

/// A lowering or MIR-validation failure, before caller-owned diagnostic rendering.
///
/// Carries unsupported constructs, missing semantic facts, construction errors, and validation
/// failures through the same channel. Text is descriptive; `issue` identifies the failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirError {
    /// Human-readable explanation, not localized diagnostic output.
    pub message: String,
    /// Machine-readable issue; some helpers derive it from normalized detail text.
    pub issue: String,
    /// Primary source byte span; a default span denotes a failure without a specific source site.
    pub span: Span,
    /// Related definition span for composition errors; `None` when no secondary site is attached.
    pub definition_span: Option<Span>,
}

impl MirError {
    /// Unsupported-form error with an issue derived from its description.
    pub fn unsupported(span: Span, what: impl Into<String>) -> Self {
        let what = what.into();
        Self {
            message: format!("unsupported MIR lowering: {what}"),
            issue: mir_lower_issue("unsupported_mir_lowering", &what),
            span,
            definition_span: None,
        }
    }

    /// A feature this crate will never support (language rule, target or ABI limit, or operator ruling).
    pub fn impossible(span: Span, what: impl Into<String>) -> Self {
        Self::unsupported(span, what)
    }

    /// A valid feature this crate has not implemented yet.
    ///
    /// The issue carries the `_not_yet` suffix so a caller can tell a designed gap
    /// from [`Self::impossible`], which keeps the plain `unsupported_mir_lowering` issue.
    pub fn not_yet(span: Span, what: impl Into<String>) -> Self {
        let what = what.into();
        Self {
            message: format!("unsupported MIR lowering: {what}"),
            issue: format!(
                "{}_not_yet",
                mir_lower_issue("unsupported_mir_lowering", &what)
            ),
            span,
            definition_span: None,
        }
    }

    /// Missing semantic fact; lowering must not invent a replacement type.
    pub fn missing_type(span: Span, what: impl Into<String>) -> Self {
        let what = what.into();
        Self {
            message: format!("missing type information for MIR lowering: {what}"),
            issue: mir_lower_issue("missing_type_information_for_mir_lowering", &what),
            span,
            definition_span: None,
        }
    }

    /// Translate invalid produced MIR into the lowering error channel.
    pub fn validation(span: Span, what: impl Into<String>) -> Self {
        let what = what.into();
        Self {
            message: format!("invalid MIR: {what}"),
            issue: mir_lower_issue("invalid_mir", &what),
            span,
            definition_span: None,
        }
    }

    /// Report a source generic AIR definition without its analyzed template.
    pub fn missing_generic_air_template(span: Span, source: u32) -> Self {
        Self {
            message: format!("generic AIR definition #{source} has no analyzed template"),
            issue: "generic_air_template_missing".to_owned(),
            span,
            definition_span: None,
        }
    }
}

impl From<radix_mir_fragment::fragment_instantiation::FragmentInstantiationError> for MirError {
    fn from(error: radix_mir_fragment::fragment_instantiation::FragmentInstantiationError) -> Self {
        Self {
            message: error.message(),
            issue: error.issue.to_owned(),
            span: error.span,
            definition_span: error.definition_span,
        }
    }
}

/// Build an issue suffix from lowercase ASCII alphanumerics and collapsed separators.
pub fn mir_lower_issue(prefix: &str, detail: &str) -> String {
    let mut issue = prefix.to_owned();
    let mut separated = false;
    for ch in detail.chars() {
        if ch.is_ascii_alphanumeric() {
            if !separated {
                issue.push('_');
            }
            issue.push(ch.to_ascii_lowercase());
            separated = true;
        } else if !issue.ends_with('_') {
            issue.push('_');
            separated = true;
        }
    }
    issue.trim_end_matches('_').to_owned()
}

/// One template parameter in source declaration order, using the carrier's arenas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirGenericParam {
    /// Parameter name in the lowering interner.
    pub name: Symbol,
    /// Parameter sort (`Typus`, `Magnitudo`, or `Via`).
    pub kind: radix_syntax::GenericParamKind,
    /// Formal shape witness in the matching index arena, or `None` if none was recorded. Runtime
    /// actual values stay on call operands and do not specialize the body by value.
    pub runtime_witness: Option<IndexId>,
}

/// A placeholder runtime call located by function and destination until callback IDs are assigned.
#[derive(Debug, Clone, Copy)]
pub struct PendingTensorLimes {
    pub function: MirFunctionId,
    pub destination: MirTempId,
    pub dispatch: PendingTensorLimesDispatch,
    pub span: Span,
}

/// Concrete custom callback definitions, or a generic policy type deferred until instantiation.
#[derive(Debug, Clone, Copy)]
pub enum PendingTensorLimesDispatch {
    Custom {
        policy_def: DefId,
        remap: DefId,
        transform: Option<DefId>,
    },
    Deferred {
        policy_type: TypeId,
    },
}

/// A placeholder `MirCollectionOp::Sort` call in a generic template awaiting its concrete
/// `via Dir` direction witness (`ascendens` / `descendens`).
#[derive(Debug, Clone)]
pub struct PendingSortDirection {
    pub function: MirFunctionId,
    pub destination: MirTempId,
    pub policy_param: Symbol,
    pub policy_map: Vec<(String, radix_lexer::KeywordId)>,
    pub span: Span,
}

/// A placeholder `.rope`, `.softmax`, `.attention`, or `.scatter` collection call in a
/// generic template awaiting its concrete `<via>` policy witness.
#[derive(Debug, Clone)]
pub struct PendingTensorPolicy {
    pub function: MirFunctionId,
    pub destination: MirTensorPolicyDestination,
    pub policy_param: Symbol,
    pub policy_map: Vec<(String, radix_lexer::KeywordId)>,
    pub op: MirTensorPolicyOp,
    pub span: Span,
}

/// Borrowed lowering state supplied by `radix-mir-lower` to [`crate::monomorphize::monomorphize`].
pub struct MonomorphizeContext<'a, 'unit> {
    pub unit: AnalyzedModuleApplicationView<'unit>,
    pub types: &'unit TypeTable,
    pub interner: &'unit Interner,
    pub errors: &'a mut Vec<MirError>,
    pub functions: &'a mut Vec<MirFunction>,
    pub closure_environments: &'a mut Vec<radix_mir::MirClosureEnvironment>,
    pub device_function_metadata: &'a mut MirDeviceFunctionMetadataMap,
    pub deferred_tensor_limes: &'a [PendingTensorLimes],
    pub deferred_sort_directions: &'a [PendingSortDirection],
    pub deferred_tensor_policies: &'a [PendingTensorPolicy],
    pub struct_field_types: &'a mut Option<Arc<FxHashMap<DefId, FxHashMap<Symbol, MirType>>>>,
    pub struct_type_params: &'a FxHashMap<DefId, Vec<Symbol>>,
}

impl MonomorphizeContext<'_, '_> {
    pub(crate) fn tensor_edge_policy_type(&self, symbol: Symbol) -> Option<TypeId> {
        resolve_tensor_edge_policy_type(&self.unit, self.interner, symbol)
    }
}

/// Resolve a policy symbol against the analyzed unit's tensor edge-policy provider implementations.
pub fn resolve_tensor_edge_policy_type(
    unit: &AnalyzedModuleApplicationView<'_>,
    interner: &Interner,
    symbol: Symbol,
) -> Option<TypeId> {
    let name = interner.resolve(symbol);
    unit.tensor_edge_policies
        .provider_impls
        .iter()
        .find_map(|provider| {
            let matches = match provider.policy {
                radix_hir::ResolvedTensorEdgePolicy::Builtin(policy) => {
                    radix_types::BuiltinTensorEdgePolicy::from_latin(name) == Some(policy)
                        || matches!(
                            (name, policy),
                            ("clamp", radix_types::BuiltinTensorEdgePolicy::Clamp)
                                | ("reflect", radix_types::BuiltinTensorEdgePolicy::Reflect)
                                | ("wrap", radix_types::BuiltinTensorEdgePolicy::Wrap)
                        )
                }
                radix_hir::ResolvedTensorEdgePolicy::Custom { policy_def, .. } => unit
                    .resolver
                    .get_symbol(policy_def)
                    .is_some_and(|entry| entry.name == symbol),
                _ => false,
            };
            matches.then_some(provider.policy_type)
        })
}

/// Expand deferred vector operations in a concrete function in place.
///
/// `types` must resolve the function's types and literal widths. Appends failures to `errors`
/// without clearing earlier entries; failed sites remain for validation to reject. Successful sites
/// may add storage or split blocks. This mutates MIR, not a validation token.
///
/// # Errors
/// Appends width, operand, arity, or operation-specific refusals as [`MirError`] values. Earlier
/// successful rewrites are not rolled back; callers must reject errors before consuming the result.
///
/// # Panics
/// Can panic if type/index IDs read during expansion are outside `types`.
pub fn expand_deferred_vector_ops(
    types: &TypeTable,
    function: &mut MirFunction,
    errors: &mut Vec<MirError>,
) {
    errors.extend(
        expand_vector_ops(types, function)
            .into_iter()
            .map(|error| MirError {
                message: error.message,
                issue: error.issue,
                span: error.span,
                definition_span: None,
            }),
    );
}

/// Spell a resolved or explicit generic policy argument marker for MIR generic keys.
pub fn checked_policy_marker(
    interner: &Interner,
    policy: radix_types::GenericPolicyArg,
) -> Option<String> {
    use radix_types::GenericPolicyArg;
    match policy {
        GenericPolicyArg::Policy(word) => {
            Some(radix_types::spell_resolved_policy(interner.resolve(word)))
        }
        GenericPolicyArg::Param(name) => {
            Some(radix_types::spell_explicit_policy(interner.resolve(name)))
        }
        GenericPolicyArg::Infer(_) => None,
    }
}

/// Walk a shape for explicit runtime nodes, using `seen` to avoid revisiting shared/cyclic
/// subgraphs.
pub fn index_contains_runtime_extent(
    types: &TypeTable,
    index: IndexId,
    seen: &mut FxHashSet<IndexId>,
) -> bool {
    index_contains_extent(types, index, false, seen)
}

/// Like `index_contains_runtime_extent`, but a symbolic `size` parameter also counts: lowering
/// resolves a witnessed parameter to a run-time tensor axis, so the shape array type must exist
/// before that resolution is known.
pub fn index_may_contain_runtime_extent(
    types: &TypeTable,
    index: IndexId,
    seen: &mut FxHashSet<IndexId>,
) -> bool {
    index_contains_extent(types, index, true, seen)
}

/// Shared shape walk: parameters count only when requested; unresolved/inferred leaves do not
/// count.
fn index_contains_extent(
    types: &TypeTable,
    index: IndexId,
    param_is_runtime: bool,
    seen: &mut FxHashSet<IndexId>,
) -> bool {
    if !seen.insert(index) {
        return false;
    }
    match types.get_index(index) {
        IndexExpr::Runtime(_) | IndexExpr::LengthRange { .. } => true,
        IndexExpr::Param(_) => param_is_runtime,
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            index_contains_extent(types, *base, param_is_runtime, seen)
        }
        IndexExpr::Divide { numerator, .. } => {
            index_contains_extent(types, *numerator, param_is_runtime, seen)
        }
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            index_contains_extent(types, *lhs, param_is_runtime, seen)
                || index_contains_extent(types, *rhs, param_is_runtime, seen)
        }
        IndexExpr::Tuple(items) => items
            .iter()
            .any(|item| index_contains_extent(types, *item, param_is_runtime, seen)),
        IndexExpr::Literal(_) | IndexExpr::Infer(_) | IndexExpr::Unspecified => false,
    }
}

/// Owner sizes forwarded by a class constant and shadowed by a method parameter.
pub fn shadowed_owner_size_params<'a>(
    strukt: &'a HirStruct,
    method: &HirMethod,
) -> Vec<(usize, &'a HirTypeParam)> {
    strukt
        .type_params
        .iter()
        .enumerate()
        .filter(|(_, owner)| {
            owner.kind == radix_syntax::GenericParamKind::Size
                && method
                    .func
                    .type_params
                    .iter()
                    .any(|param| param.name == owner.name)
                && strukt.fields.iter().any(|field| {
                    field.is_static()
                        && field.init.as_ref().is_some_and(|init| {
                            matches!(init.kind, HirExpressionKind::Path(id) if id == owner.def_id)
                        })
                })
        })
        .collect()
}

/// Substitute every type retained by a scaled-contraction payload.
pub fn scaled_contract_types(
    contract: &mut radix_types::scaled_contraction::ScaledContraction,
    mut substitute: impl FnMut(TypeId) -> Option<TypeId>,
) -> bool {
    for ty in [
        &mut contract.peer,
        &mut contract.operand.weights,
        &mut contract.operand.scales,
        &mut contract.element,
    ] {
        let Some(updated) = substitute(*ty) else {
            return false;
        };
        *ty = updated;
    }
    if let Some(ty) = &mut contract.operand.biases {
        let Some(updated) = substitute(*ty) else {
            return false;
        };
        *ty = updated;
    }
    true
}

/// Substitute the types carried by a routed contraction.
pub fn routed_contract_types(
    contract: &mut radix_types::routed_contraction::RoutedContraction,
    mut substitute: impl FnMut(TypeId) -> Option<TypeId>,
) -> bool {
    for ty in [
        &mut contract.bank,
        &mut contract.ids,
        &mut contract.gates,
        &mut contract.x,
        &mut contract.result,
    ] {
        let Some(updated) = substitute(*ty) else {
            return false;
        };
        *ty = updated;
    }
    true
}

/// Refresh routed extent evidence after shape substitution of its bank and ids types.
pub fn routed_contract_extents(
    contract: &mut radix_types::routed_contraction::RoutedContraction,
    types: &TypeTable,
) -> bool {
    use radix_types::routed_contraction::RoutedAxis as AxisSize;
    let axes = |ty| match types.get(ty) {
        Type::Tensor(_, shape) => match types.get_index(*shape) {
            IndexExpr::Tuple(axes) => Some(axes.as_slice()),
            _ => None,
        },
        _ => None,
    };
    let (Some(bank), Some(ids)) = (axes(contract.bank), axes(contract.ids)) else {
        return false;
    };
    let ([e, out, input], [t, k]) = (bank, ids) else {
        return false;
    };
    for (slot, axis) in contract.extents.iter_mut().zip([e, t, k, out, input]) {
        *slot = match types.get_index(*axis) {
            IndexExpr::Literal(0) => return false,
            IndexExpr::Literal(n) => AxisSize::Literal(*n),
            IndexExpr::Param(symbol) => AxisSize::Parameter(*symbol),
            IndexExpr::Runtime(_) => AxisSize::Runtime,
            _ => return false,
        };
    }
    true
}

/// Resolve an authored or canonical policy spelling against a semantic-checked
/// per-site map, returning its canonical keyword key when present.
pub fn canonicalize_deferred_policy_word<'a>(
    word: &'a str,
    policy_map: &[(String, radix_lexer::KeywordId)],
) -> &'a str {
    policy_map
        .iter()
        .find_map(|(authored, key)| (authored == word).then_some(key.canonical_key()))
        .unwrap_or(word)
}

/// Map a canonical sort-direction policy key to its descending flag.
pub fn sort_direction_descending(word: &str) -> Option<bool> {
    match radix_lexer::KeywordId::from_canonical_key(word) {
        Some(radix_lexer::KeywordId::Ascendens) => Some(false),
        Some(radix_lexer::KeywordId::Descendens) => Some(true),
        _ => None,
    }
}

/// Resolve a canonical RoPE layout policy word (`interleaved` or `half`).
pub fn rope_layout_op(layout: &str) -> Option<MirCollectionOp> {
    match radix_lexer::KeywordId::from_canonical_key(layout) {
        Some(radix_lexer::KeywordId::Interleaved) => Some(MirCollectionOp::TensorRope),
        Some(radix_lexer::KeywordId::Half) => Some(MirCollectionOp::TensorRopeHalf),
        _ => None,
    }
}

/// Resolve a canonical softmax mask policy word (`full` or `causal`).
pub fn softmax_mask_op(mask: &str, base: MirCollectionOp) -> Option<MirCollectionOp> {
    match radix_lexer::KeywordId::from_canonical_key(mask) {
        Some(radix_lexer::KeywordId::Full) => Some(base),
        Some(radix_lexer::KeywordId::Causal) => Some(MirCollectionOp::TensorCausalMaskedSoftmax),
        _ => None,
    }
}

/// MIR policy codes shared by direct and specialized device scatter calls.
pub fn scatter_policy_code(word: &str) -> Option<i64> {
    match radix_lexer::KeywordId::from_canonical_key(word) {
        Some(radix_lexer::KeywordId::Summa) => Some(1),
        Some(radix_lexer::KeywordId::Factum) => Some(2),
        Some(radix_lexer::KeywordId::Maxima) => Some(3),
        Some(radix_lexer::KeywordId::Minima) => Some(4),
        _ => None,
    }
}

/// Construct a diagnostic-issue [`MirError`] for deferred attention specialization.
pub fn attention_error(span: Span, issue: &str) -> MirError {
    MirError {
        message: issue.to_owned(),
        issue: issue.to_owned(),
        span,
        definition_span: None,
    }
}

/// Extract a literal static byte-window size from a borrowed bounded-byte return type.
pub fn byte_view_static_size_in(types: &TypeTable, return_ty: MirType) -> Option<i64> {
    let Type::Ref(SemanticMutability::Immutable, inner) = types.get(return_ty.semantic_id()) else {
        return None;
    };
    let capacity = match types.get(*inner) {
        Type::BoundedBytes { capacity } => *capacity,
        Type::BoundedArray { element, capacity }
            if matches!(types.get(*element), Type::Bits(radix_types::BitsWidth::B8)) =>
        {
            *capacity
        }
        _ => return None,
    };
    match types.get_index(capacity) {
        IndexExpr::Literal(size) => i64::try_from(*size).ok(),
        _ => None,
    }
}

/// Materialize the concrete `i64` window size into a specialized byte-view helper's
/// bounds check and display-end calculation, refusing any unresolved executable size.
pub fn finalize_byte_view_helper_size(
    types: &TypeTable,
    function: &mut MirFunction,
    errors: &mut Vec<MirError>,
) {
    if function.source.is_some() {
        return;
    }
    let has_byte_view_checked = function.blocks.iter().any(|block| {
        block.statements.iter().any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::ByteViewChecked))
            )
        })
    });
    if !has_byte_view_checked {
        return;
    }
    let Some(size) = byte_view_static_size_in(types, function.return_ty) else {
        errors.push(MirError::validation(
            function.span,
            "byte-view helper has unresolved or out-of-range static size",
        ));
        return;
    };
    let room = i64::MAX - size;
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            if let MirStatementKind::Assign {
                value:
                    MirValue {
                        kind: MirValueKind::Binary { op, lhs, rhs },
                        ..
                    },
                ..
            } = &mut statement.kind
            {
                match op {
                    MirBinOp::Gt => {
                        if let MirOperand::Constant(MirConstant::Int(value)) = lhs {
                            *value = size;
                        } else if let MirOperand::Constant(MirConstant::Int(value)) = rhs {
                            *value = room;
                        }
                    }
                    MirBinOp::Add => {
                        if let MirOperand::Constant(MirConstant::Int(value)) = rhs {
                            *value = size;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Populate concrete `group.dimensions` and `group.result_element_ty` from a
/// finalized `FilumReduce` call return type after monomorphization.
pub fn finalize_filum_group_dimensions(
    types: &TypeTable,
    return_ty: MirType,
    group: &mut MirFilumGroupOp,
    span: Span,
    errors: &mut Vec<MirError>,
) -> bool {
    let (result_element_ty, shape) = match types.get(return_ty.semantic_id()) {
        Type::Tensor(element, shape) => (*element, *shape),
        _ => {
            errors.push(MirError::not_yet(
                span,
                "grouped grid reduction result before tensor lowering",
            ));
            return false;
        }
    };
    group.result_element_ty = MirType::semantic(result_element_ty);
    let Some(literal_dimensions) = i64s_from_literal_index(shape, types) else {
        errors.push(MirError::not_yet(
            span,
            "grouped grid reduction requires literal result extents",
        ));
        return false;
    };
    let Ok(dimensions) = literal_dimensions
        .into_iter()
        .map(u64::try_from)
        .collect::<Result<Vec<_>, _>>()
    else {
        errors.push(MirError::not_yet(
            span,
            "grouped grid reduction result extent is outside u64",
        ));
        return false;
    };
    group.dimensions = dimensions;
    true
}

/// A return-only runtime scalar must retain the caller witness in the result
/// type. Its separate hidden formal still carries the value into the body.
pub fn return_tensor_carries_size(types: &TypeTable, ty: TypeId, name: Symbol) -> bool {
    fn contains(types: &TypeTable, index: IndexId, name: Symbol) -> bool {
        match types.get_index(index) {
            IndexExpr::Param(symbol) => *symbol == name,
            IndexExpr::Tuple(items) => items.iter().any(|item| contains(types, *item, name)),
            IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
                contains(types, *base, name)
            }
            IndexExpr::Divide { numerator, .. } => contains(types, *numerator, name),
            IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                contains(types, *lhs, name) || contains(types, *rhs, name)
            }
            _ => false,
        }
    }
    match types.get(ty) {
        Type::Tensor(_, shape) => contains(types, *shape, name),
        Type::Alias(_, inner) => return_tensor_carries_size(types, *inner, name),
        _ => false,
    }
}
