//! Portable tensor edge-policy facts carried alongside MIR in `LoweredMirUnit`.
//!
//! Semantic analysis owns policy selection and callback checking. This module copies its
//! `TensorEdgePolicyTable` providers into identities that no longer depend on a `TypeTable` or
//! `Interner`; it does not lower tensor operations or callbacks. Conversion requires the matching
//! analyzed arenas. Aliases are erased, record names become sorted strings, and shapes must be
//! literal trees. Nominal and callback `DefId`s still belong to the source namespace: portability
//! across arenas is not portability across definition namespaces.
//!
//! Builtins carry a selector and rank; custom providers also retain exact policy/element types.
//! Unsupported custom identities and deferred providers are silently omitted, not approximated.
//! Equal complete rows are deduplicated in first-occurrence order. This is a provider catalog,
//! not a copy of the HIR table's per-call dispatch or shifted-view provenance. Deferred call sites
//! are recorded separately in `generic_limes`; omitting a provider does not remove those sites.
//! These public carriers do not validate arbitrary construction, and an empty catalog is not proof
//! that a deferred call resolves.
//! Conversion assumes valid arena handles and terminating alias/index trees; it emits no diagnostics,
//! performs no I/O, and neither mutates the arenas nor executes edge-policy behavior.
//!
//! `monomorphize.rs` records symbolic `limes` sites against generic templates. Package linking in
//! `radix-program` rewrites definition identities and merges these catalogs; `package_instantiate.rs`
//! matches policy, element, and rank and resolves callback definitions to final MIR function IDs.
//! Final resolution must reject missing or ambiguous providers before validation and execution.

use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::{Interner, Symbol};
use radix_mir::{MirBuiltinEdgePolicy, MirFunctionId, MirLocalId, MirTempId};
use radix_semantic_core::{IndexExpr, IndexId, NumericWidth, Primitive, Type, TypeId, TypeTable};
use radix_types::SemanticMutability;

/// Dispatch identity for a checked tensor edge-policy provider, without runtime policy state.
///
/// Custom callbacks remain source `DefId`s until package linking assigns final MIR function IDs.
/// Callers constructing this enum must supply semantically checked callbacks in the same definition
/// namespace as the provider's type identities. The enum checks no signatures or target support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirTensorEdgePolicySelector {
    /// Compiler-owned shape-aware policy.
    ///
    /// Provider matching also uses the enclosing row's rank; the selector alone is not a provider.
    Builtin(MirBuiltinEdgePolicy),
    /// Checked nominal policy with no instance fields and ordinary callback methods.
    ///
    /// Applied policy arguments live in the provider's `policy_type`, not in this selector.
    Custom {
        /// Definition of the nominal policy class, not a policy instance or a callback function.
        policy_def: DefId,
        /// Required coordinate-remapping method, retained as a source definition until linking.
        remap: DefId,
        /// Optional element-transform method checked for the provider's element type and rank.
        ///
        /// `None` means no transform is supplied, not unresolved lookup or a missing remap method.
        transform: Option<DefId>,
    },
}

/// Arena-independent structure used for exact policy and tensor-element matching.
///
/// The converter erases aliases, retains nominal definition IDs without expanding declarations, and
/// rejects unsupported or symbolic children. Definition IDs must still be remapped when namespaces
/// are merged. Equality compares this structure exactly: tuple/application/union/intersection order
/// is preserved, while record fields are sorted by name. This is not a general semantic-type
/// equivalence algorithm, a layout description, or a validated-type token. Public construction can
/// bypass the converter's restrictions; callers must preserve them when supplying provider metadata.
/// Access markers remain `Ref` nodes, not just their payload identities, so a marked element and
/// its unmarked payload do not match merely because they share a representation.
/// Empty member/argument vectors remain literal empty lists, not unresolved-identity sentinels;
/// validity of the corresponding semantic type is an upstream obligation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirTensorEdgeTypeIdentity {
    /// A primitive leaf, preserving its semantic kind rather than a target layout.
    Primitive(Primitive),
    /// A compiler-owned policy type, not a selected runtime callback.
    BuiltinPolicy(radix_types::BuiltinTensorEdgePolicy),
    /// A nominal struct definition in the current source or remapped package namespace.
    Struct(DefId),
    /// A nominal enum definition, without expanding its variants or payloads.
    Enum(DefId),
    /// A nominal interface definition, without enumerating its implementors.
    Interface(DefId),
    /// A base type followed by its ordered type/size arguments; an empty list is retained.
    Applied(Box<Self>, Vec<MirTensorEdgeAppliedArg>),
    /// An array identity determined by its element, with no length stored here.
    Array(Box<Self>),
    /// An optional value identity determined by its payload type.
    Option(Box<Self>),
    /// An access wrapper retaining its semantic mutability and referent identity.
    Ref(SemanticMutability, Box<Self>),
    /// A tensor element identity and closed shape tree, in that order.
    Tensor(Box<Self>, MirTensorEdgeShapeIdentity),
    /// A register-vector element identity and closed shape tree, in that order.
    Vector(Box<Self>, MirTensorEdgeShapeIdentity),
    /// A matrix element identity and closed shape tree, in that order.
    Matrix(Box<Self>, MirTensorEdgeShapeIdentity),
    /// A sparse-tensor element identity and closed shape tree, in that order.
    Sparse(Box<Self>, MirTensorEdgeShapeIdentity),
    /// A sized numeric primitive and its width, both significant to provider matching.
    SizedNumeric(Primitive, NumericWidth),
    /// A modular word distinguished by its numeric width.
    ModularWord(NumericWidth),
    /// A saturating word distinguished by its numeric width.
    SaturatingWord(NumericWidth),
    /// A floating-point policy and width, both retained rather than reduced to a carrier.
    PolicyFloat(radix_types::FloatPolicy, NumericWidth),
    /// An instant type retaining its declared precision.
    SizedInstant(radix_types::InstansPrecision),
    /// An ordered tuple of element identities; an empty tuple remains representable.
    Tuple(Vec<Self>),
    /// Union alternatives in arena order, without sorting, flattening, or deduplication.
    Union(Vec<Self>),
    /// Intersection members in arena order, without sorting or deduplication.
    Intersection(Vec<Self>),
    /// Record fields as owned names and identities, sorted lexicographically by name.
    Record(Vec<(String, Self)>),
}

/// A closed index-expression tree used as a shape or applied size argument.
///
/// Only literals and tuples are converted; even an evaluable affine/division term is not folded by
/// this module. Tuple order and nesting are significant to equality. These values carry neither an
/// arena handle nor a runtime extent witness, and construction does not check a tensor's rank.
/// A literal and a one-element tuple containing that literal remain distinct identities; this
/// converter does not normalize different shape encodings to a common rank convention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirTensorEdgeShapeIdentity {
    /// A literal size value; zero is a real value rather than an unknown-size sentinel.
    Literal(u64),
    /// An ordered tuple of closed index terms; an empty tuple is retained, not rejected.
    Tuple(Vec<Self>),
}

/// One argument in an applied identity, preserving its type-versus-size distinction.
///
/// The surrounding argument vector keeps declaration order. Size arguments contain closed values,
/// not source `IndexId`s, so they remain comparable after type/index arenas are merged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirTensorEdgeAppliedArg {
    /// A recursively portable semantic type argument.
    Type(MirTensorEdgeTypeIdentity),
    /// A literal or tuple-valued size argument, with no unresolved parameter or runtime witness.
    Size(MirTensorEdgeShapeIdentity),
}

/// A semantically checked provider offered to concrete generic specializations.
///
/// A custom row requires both exact type identities; a builtin row uses neither. Rank is always
/// part of matching, including for builtins. The semantic producer checks callbacks; constructing
/// this public struct does not. Package specialization requires a unique matching row, resolves
/// callbacks, and checks that the specialized call retains this rank; final MIR validation owns
/// the resolved call's well-formedness. Catalog order is not a fallback priority.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirTensorEdgePolicyProvider {
    /// Concrete selector identity (builtin tag or custom source nominal).
    pub selector: MirTensorEdgePolicySelector,
    /// Authored policy name used by policy-stratum specialization.
    pub policy_name: Option<radix_lexer::Symbol>,
    /// Exact custom policy type, including applied arguments; required for custom matching.
    ///
    /// `None` is the builtin convention, not a wildcard custom policy.
    pub policy_type: Option<MirTensorEdgeTypeIdentity>,
    /// Exact tensor element type checked for a custom provider, even without a transform.
    ///
    /// `None` is the builtin convention: builtins match by selector and rank, not element identity.
    pub element_type: Option<MirTensorEdgeTypeIdentity>,
    /// Statically known dimension count accepted by the semantic policy check.
    ///
    /// This is part of the provider key even when all dimensions have dynamic extents.
    /// Zero is a rank value, not an unknown-rank sentinel; extents are not stored in this row.
    pub rank: usize,
}

/// One deferred `limes<P>()` call located in a generic MIR template.
///
/// `monomorphize.rs` constructs these after verifying the owner, formal type parameter, placeholder
/// call, and static tensor rank. Specialization uses `(source, destination)` to find the call in a
/// clone, reads its actual policy argument, and replaces its staging selector. The clone must retain
/// that temporary ID and call shape until resolution; neither this record nor its selector is an
/// executable fallback when resolution fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirTensorLimesTemplate {
    /// Template source identity, rewritten to the package namespace at link.
    pub source: DefId,
    /// Function-local destination temporary locating an unprojected `TensorLimes` runtime call.
    ///
    /// It belongs to the template named by `source`, not to a program-global temporary namespace.
    /// Specialization searches runtime-call destinations for this ID; block position and source
    /// span are not the lookup key. Moving the call must preserve its destination identity.
    pub destination: MirTempId,
    /// Zero-based index among policy arguments only, excluding type and size arguments.
    pub policy_type_argument: usize,
    /// Static tensor dimension count, rechecked against the specialized placeholder's result.
    pub rank: usize,
}

/// One deferred `sort<via Dir>()` / `sorted<via Dir>()` call located in a generic MIR template.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirSortDirectionTemplate {
    /// Template source identity, rewritten to the package namespace at link.
    pub source: DefId,
    /// Function-local destination temporary locating the placeholder `MirCollectionOp::Sort` call.
    pub destination: MirTempId,
    /// Zero-based index among policy arguments in `MirMonomorphizationKey::policy_args`.
    pub policy_argument: usize,
    /// Semantic-checked mapping from authored literal domain spellings to canonical keywords.
    pub policy_map: Vec<(String, radix_lexer::KeywordId)>,
}

/// Which tensor intrinsic collection operation awaits a concrete `<via>` policy witness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirTensorPolicyOp {
    /// `.rope<size D, via Layout>`: `interleaved` → `TensorRope`, `half` → `TensorRopeHalf`.
    RopeLayout,
    /// `.softmax<via Mask>`: `full` → `TensorSoftmax`, `causal` → `TensorCausalMaskedSoftmax`.
    SoftmaxMask,
    /// `.attention<via Mask>`: only causal has a fused kernel.
    AttentionMask,
    /// `.scatter<via Policy>`: specialize the trailing policy operand.
    Scatter,
}

/// Function-local destination identifying a deferred tensor policy call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirTensorPolicyDestination {
    /// Ordinary temporary result.
    Temp(MirTempId),
    /// Addressable result required by the attention device ABI.
    Local(MirLocalId),
}

/// One deferred `.rope<size D, via Layout>`, `.softmax<via Mask>`, or `.scatter<via Op>`
/// call located in a generic MIR template.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirTensorPolicyTemplate {
    /// Template source identity, rewritten to the package namespace at link.
    pub source: DefId,
    /// Function-local destination locating the placeholder `MirCollectionOp` call.
    pub destination: MirTensorPolicyDestination,
    /// Zero-based index among policy arguments in `MirMonomorphizationKey::policy_args`.
    pub policy_argument: usize,
    /// Semantic-checked mapping from authored literal domain spellings to canonical keywords.
    pub policy_map: Vec<(String, radix_lexer::KeywordId)>,
    /// Which tensor policy operation this site dispatches.
    pub op: MirTensorPolicyOp,
}

/// One deferred `.rope<size D, via Layout>`, `.softmax<via Mask>`, or `.scatter<via Op>`
/// call located in a source-less synthetic helper.
///
/// Such a helper has no template source, so its site travels with the helper's function identity
/// and resolves from the enclosing instance's policy bindings when the helper is cloned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirTensorPolicyHelperTemplate {
    /// Helper function identity, shifted with the helper's body when a package appends it.
    pub helper: MirFunctionId,
    /// Function-local destination locating the placeholder `MirCollectionOp` call.
    pub destination: MirTensorPolicyDestination,
    /// Enclosing policy parameter, resolved from the parent instance's policy bindings.
    pub policy_param: Symbol,
    /// Semantic-checked mapping from authored literal domain spellings to canonical keywords.
    pub policy_map: Vec<(String, radix_lexer::KeywordId)>,
    /// Which tensor policy operation this site dispatches.
    pub op: MirTensorPolicyOp,
}

/// Provider catalog and template sites needed to resolve deferred generic `limes`, sort, and tensor-policy calls.
///
/// `LoweredMirUnit` carries these beside the MIR program and generic templates. Package linking
/// remaps nominal/callback/template definitions and merges complete equal rows before specialization.
/// The default contains no facts; it does not select a builtin or certify resolution. Public mutation
/// is unchecked, and consumers must retain the matching templates and definition namespace.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MirTensorEdgePolicyMetadata {
    /// Portable concrete providers collected from analyzed inputs and merged across the package.
    ///
    /// Nonportable custom rows are omitted during conversion. Empty means no providers recorded;
    /// multiple unequal matching rows remain ambiguous, regardless of their vector order.
    pub providers: Vec<MirTensorEdgePolicyProvider>,
    /// Deferred sites retained for generic templates, including templates absent from executable MIR.
    ///
    /// A template's sites must travel with its body when linking or specializing it; keeping only
    /// the concrete provider catalog is insufficient to replace its staging selectors.
    /// Empty means no recorded sites, not that every generic template is free of policy operations.
    pub generic_limes: Vec<MirTensorLimesTemplate>,
    /// Deferred list sort direction sites retained for generic templates with `via Dir` parameters.
    pub generic_sorts: Vec<MirSortDirectionTemplate>,
    /// Deferred tensor rope/softmax policy sites retained for generic templates with `<via>` parameters.
    pub generic_tensor_policies: Vec<MirTensorPolicyTemplate>,
    /// Deferred tensor rope/softmax policy sites retained for source-less synthetic helpers.
    pub generic_tensor_policy_helpers: Vec<MirTensorPolicyHelperTemplate>,
}

/// Expand a placeholder `MirCollectionOp::Sort` writing to `destination` into a stable
/// descending sort (`Reverse` → `Sort` → `Reverse`) when `descending` is `true`.
///
/// When `descending` is `false`, the placeholder `Sort` is already ascending and stays untouched.
pub(super) fn apply_deferred_sort_direction(
    function: &mut radix_mir::MirFunction,
    destination: MirTempId,
    descending: bool,
    span: radix_lexer::Span,
) -> Result<(), super::MirError> {
    if !descending {
        return Ok(());
    }
    let Some(ty) = function
        .temps
        .iter()
        .find(|temp| temp.id == destination)
        .map(|temp| temp.ty)
    else {
        return Err(super::MirError::validation(
            span,
            "deferred list sort destination temporary is missing from specialized function",
        ));
    };
    let next_id = function
        .temps
        .iter()
        .map(|temp| temp.id.0.saturating_add(1))
        .max()
        .unwrap_or(0);
    let reversed_id = MirTempId(next_id);
    let sorted_id = MirTempId(next_id.saturating_add(1));

    for block in &mut function.blocks {
        let Some(position) = block.statements.iter().position(|statement| {
            matches!(
                &statement.kind,
                radix_mir::MirStatementKind::RuntimeCall {
                    destination: Some(place),
                    call,
                } if place.base == radix_mir::MirPlaceBase::Temp(destination)
                    && place.projections.is_empty()
                    && call.intrinsic == radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::Sort)
            )
        }) else {
            continue;
        };
        let orig = block.statements[position].clone();
        let radix_mir::MirStatementKind::RuntimeCall { call, .. } = orig.kind else {
            continue;
        };
        let stmt_span = orig.span;
        let return_ty = call.return_ty;
        function
            .temps
            .push(radix_mir::MirTemp { id: reversed_id, ty, span: stmt_span });
        function
            .temps
            .push(radix_mir::MirTemp { id: sorted_id, ty, span: stmt_span });
        let step_reverse_in = radix_mir::MirStatement {
            kind: radix_mir::MirStatementKind::RuntimeCall {
                destination: Some(radix_mir::MirPlace {
                    base: radix_mir::MirPlaceBase::Temp(reversed_id),
                    projections: Vec::new(),
                }),
                call: radix_mir::MirRuntimeCall {
                    intrinsic: radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::Reverse),
                    args: call.args,
                    return_ty,
                },
            },
            span: stmt_span,
        };
        let step_sort = radix_mir::MirStatement {
            kind: radix_mir::MirStatementKind::RuntimeCall {
                destination: Some(radix_mir::MirPlace {
                    base: radix_mir::MirPlaceBase::Temp(sorted_id),
                    projections: Vec::new(),
                }),
                call: radix_mir::MirRuntimeCall {
                    intrinsic: radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::Sort),
                    args: vec![radix_mir::MirOperand::Temp(reversed_id)],
                    return_ty,
                },
            },
            span: stmt_span,
        };
        let step_reverse_out = radix_mir::MirStatement {
            kind: radix_mir::MirStatementKind::RuntimeCall {
                destination: Some(radix_mir::MirPlace {
                    base: radix_mir::MirPlaceBase::Temp(destination),
                    projections: Vec::new(),
                }),
                call: radix_mir::MirRuntimeCall {
                    intrinsic: radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::Reverse),
                    args: vec![radix_mir::MirOperand::Temp(sorted_id)],
                    return_ty,
                },
            },
            span: stmt_span,
        };
        block
            .statements
            .splice(position..=position, [step_reverse_in, step_sort, step_reverse_out]);
        return Ok(());
    }
    Err(super::MirError::validation(
        span,
        "deferred list sort placeholder was not found in specialized function",
    ))
}

/// Resolve a canonical policy word for a deferred tensor policy op, failing closed on any unknown word.
pub(super) fn resolve_deferred_tensor_policy_op(
    op: MirTensorPolicyOp,
    word: &str,
    span: radix_lexer::Span,
) -> Result<radix_mir::MirCollectionOp, super::MirError> {
    match op {
        MirTensorPolicyOp::RopeLayout => super::runtime::rope_layout_op(word)
            .ok_or_else(|| super::MirError::not_yet(span, format!("unknown rope layout policy `{word}`"))),
        MirTensorPolicyOp::SoftmaxMask => {
            super::runtime::softmax_mask_op(word, radix_mir::MirCollectionOp::TensorSoftmax)
                .ok_or_else(|| super::MirError::not_yet(span, format!("unknown softmax mask policy `{word}`")))
        }
        MirTensorPolicyOp::Scatter => super::runtime::scatter_policy_code(word)
            .map(|_| radix_mir::MirCollectionOp::TensorIndexedScatter)
            .ok_or_else(|| super::MirError::not_yet(span, format!("unknown scatter policy `{word}`"))),
        MirTensorPolicyOp::AttentionMask => match radix_lexer::KeywordId::from_canonical_key(word) {
            Some(radix_lexer::KeywordId::Causal) => Ok(radix_mir::MirCollectionOp::TensorBatchedAttention),
            Some(radix_lexer::KeywordId::Full) => {
                Err(super::runtime::attention_error(span, "attention_policy_full_unsupported"))
            }
            _ => Err(super::MirError::not_yet(
                span,
                format!("unknown attention mask policy `{word}`"),
            )),
        },
    }
}

/// Rewrite the placeholder `MirCollectionOp` writing to `destination` to `target_op`.
///
/// The placeholder must still match the expected family (`TensorRope` for `RopeLayout`,
/// `TensorSoftmax` for `SoftmaxMask`); missing or mutated placeholders fail closed.
pub(super) fn apply_deferred_tensor_policy(
    function: &mut radix_mir::MirFunction,
    destination: MirTensorPolicyDestination,
    op: MirTensorPolicyOp,
    target_op: radix_mir::MirCollectionOp,
    span: radix_lexer::Span,
) -> Result<(), super::MirError> {
    deferred_tensor_call(function, destination, op, span)?.intrinsic = radix_mir::MirIntrinsic::Collection(target_op);
    Ok(())
}

/// Resolve the policy and rewrite either the collection op or scatter's policy operand.
pub(super) fn specialize_deferred_tensor_policy(
    function: &mut radix_mir::MirFunction,
    destination: MirTensorPolicyDestination,
    op: MirTensorPolicyOp,
    word: &str,
    span: radix_lexer::Span,
) -> Result<(), super::MirError> {
    let target_op = resolve_deferred_tensor_policy_op(op, word, span)?;
    if op != MirTensorPolicyOp::Scatter {
        return apply_deferred_tensor_policy(function, destination, op, target_op, span);
    }
    let call = deferred_tensor_call(function, destination, op, span)?;
    let code = super::runtime::scatter_policy_code(word)
        .ok_or_else(|| super::MirError::validation(span, "deferred scatter policy is not concrete"))?;
    let [
        _,
        _,
        _,
        _,
        policy @ radix_mir::MirOperand::Constant(radix_mir::MirConstant::Int(0)),
    ] = call.args.as_mut_slice()
    else {
        return Err(super::MirError::validation(span, "invalid deferred scatter policy placeholder"));
    };
    *policy = radix_mir::MirOperand::Constant(radix_mir::MirConstant::Int(code));
    Ok(())
}

fn deferred_tensor_call(
    function: &mut radix_mir::MirFunction,
    destination: MirTensorPolicyDestination,
    op: MirTensorPolicyOp,
    span: radix_lexer::Span,
) -> Result<&mut radix_mir::MirRuntimeCall, super::MirError> {
    let expected_placeholder = match op {
        MirTensorPolicyOp::RopeLayout => radix_mir::MirCollectionOp::TensorRope,
        MirTensorPolicyOp::SoftmaxMask => radix_mir::MirCollectionOp::TensorSoftmax,
        MirTensorPolicyOp::AttentionMask => radix_mir::MirCollectionOp::TensorBatchedAttention,
        MirTensorPolicyOp::Scatter => radix_mir::MirCollectionOp::TensorIndexedScatter,
    };
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            if let radix_mir::MirStatementKind::RuntimeCall { destination: Some(place), call } = &mut statement.kind
                && match destination {
                    MirTensorPolicyDestination::Temp(id) => place.base == radix_mir::MirPlaceBase::Temp(id),
                    MirTensorPolicyDestination::Local(id) => place.base == radix_mir::MirPlaceBase::Local(id),
                }
                && place.projections.is_empty()
                && call.intrinsic == radix_mir::MirIntrinsic::Collection(expected_placeholder)
            {
                return Ok(call);
            }
        }
    }
    Err(super::MirError::validation(
        span,
        "deferred tensor policy placeholder was not found in specialized function",
    ))
}

/// Copy the concrete provider catalog, deduplicating complete portable rows in encounter order.
///
/// `policies`, `types`, and `interner` must come from the same analyzed input. Builtins discard exact
/// type IDs and retain their rank; custom rows require portable policy and element identities.
/// Deferred or unrepresentable rows are skipped without errors, so an empty result is not an error
/// and does not guarantee later specialization. No arena entries are interned or signatures checked.
/// Cyclic alias/index input is not guarded here and must be excluded by the producer.
///
/// # Panics
/// Invalid arena/symbol handles can panic in their owning lookups.
pub(super) fn portable_tensor_edge_policy_providers(
    policies: &radix_hir::TensorEdgePolicyTable,
    types: &TypeTable,
    interner: &Interner,
    resolver: &radix_semantic_core::Resolver,
) -> Vec<MirTensorEdgePolicyProvider> {
    let mut providers = Vec::new();
    for provider in &policies.provider_impls {
        let (selector, policy_type, element_type) = match provider.policy {
            radix_hir::ResolvedTensorEdgePolicy::Builtin(policy) => (
                MirTensorEdgePolicySelector::Builtin(match policy {
                    radix_types::BuiltinTensorEdgePolicy::Clamp => MirBuiltinEdgePolicy::Clamp,
                    radix_types::BuiltinTensorEdgePolicy::Reflect => MirBuiltinEdgePolicy::Reflect,
                    radix_types::BuiltinTensorEdgePolicy::Wrap => MirBuiltinEdgePolicy::Wrap,
                }),
                None,
                None,
            ),
            radix_hir::ResolvedTensorEdgePolicy::Custom { policy_def, remap, transform } => {
                let (Some(policy_type), Some(element_type)) = (
                    portable_tensor_edge_type_identity(types, interner, provider.policy_type),
                    portable_tensor_edge_type_identity(types, interner, provider.element_type),
                ) else {
                    // A partial custom identity could match an unrelated specialization. Omit the
                    // whole row so required package resolution refuses it instead of guessing.
                    continue;
                };
                (
                    MirTensorEdgePolicySelector::Custom { policy_def, remap, transform },
                    Some(policy_type),
                    Some(element_type),
                )
            }
            radix_hir::ResolvedTensorEdgePolicy::Deferred { .. } => continue,
        };
        let policy_name = match provider.policy {
            radix_hir::ResolvedTensorEdgePolicy::Custom { policy_def, .. } => {
                resolver.get_symbol(policy_def).map(|symbol| symbol.name)
            }
            _ => None,
        };
        let portable =
            MirTensorEdgePolicyProvider { selector, policy_name, policy_type, element_type, rank: provider.rank };
        // Equality covers selector, exact types, and rank. Different callbacks must remain
        // different candidates so later unique-provider matching can detect ambiguity.
        if !providers.contains(&portable) {
            providers.push(portable);
        }
    }
    providers
}

/// Recursively detach a supported semantic type from its type/symbol arenas.
///
/// The input handle and all reachable children must belong to `types`; record symbols must belong
/// to `interner`. Aliases are erased but references and applied argument order are retained. Nominal
/// leaves keep only their `DefId`, without inspecting the declaration or its fields. This is
/// deliberately narrower than all types valid in analyzed HIR. Recursion has no cycle/depth guard,
/// so the producer must supply terminating alias, type-child, and index-expression graphs.
///
/// # Errors
/// Returns `None` without a diagnostic if any represented child has an unsupported type or
/// nonliteral shape. No partial identity is returned.
///
/// # Panics
/// Invalid handles can panic in arena/interner lookups.
pub(super) fn portable_tensor_edge_type_identity(
    types: &TypeTable,
    interner: &Interner,
    ty: TypeId,
) -> Option<MirTensorEdgeTypeIdentity> {
    use radix_types::AppliedArg;

    let identity = match types.get(ty) {
        Type::Primitive(primitive) => MirTensorEdgeTypeIdentity::Primitive(*primitive),
        Type::TensorEdgePolicy(policy) => MirTensorEdgeTypeIdentity::BuiltinPolicy(*policy),
        Type::Struct(definition) => MirTensorEdgeTypeIdentity::Struct(*definition),
        Type::Enum(definition) => MirTensorEdgeTypeIdentity::Enum(*definition),
        Type::Interface(definition) => MirTensorEdgeTypeIdentity::Interface(*definition),
        Type::Alias(_, inner) => return portable_tensor_edge_type_identity(types, interner, *inner),
        Type::Applied(base, args) => MirTensorEdgeTypeIdentity::Applied(
            Box::new(portable_tensor_edge_type_identity(types, interner, *base)?),
            args.iter()
                .map(|argument| match argument {
                    AppliedArg::Type(ty) => Some(MirTensorEdgeAppliedArg::Type(portable_tensor_edge_type_identity(
                        types, interner, *ty,
                    )?)),
                    AppliedArg::Size(shape) => Some(MirTensorEdgeAppliedArg::Size(
                        portable_tensor_edge_shape_identity(types, *shape)?,
                    )),
                    AppliedArg::Policy(_) => None,
                })
                .collect::<Option<Vec<_>>>()?,
        ),
        Type::Array(element) => {
            MirTensorEdgeTypeIdentity::Array(Box::new(portable_tensor_edge_type_identity(types, interner, *element)?))
        }
        Type::Option(element) => {
            MirTensorEdgeTypeIdentity::Option(Box::new(portable_tensor_edge_type_identity(types, interner, *element)?))
        }
        Type::Ref(mutability, referent) => MirTensorEdgeTypeIdentity::Ref(
            *mutability,
            Box::new(portable_tensor_edge_type_identity(types, interner, *referent)?),
        ),
        Type::Tensor(element, shape) => MirTensorEdgeTypeIdentity::Tensor(
            Box::new(portable_tensor_edge_type_identity(types, interner, *element)?),
            portable_tensor_edge_shape_identity(types, *shape)?,
        ),
        Type::Vector(element, shape) => MirTensorEdgeTypeIdentity::Vector(
            Box::new(portable_tensor_edge_type_identity(types, interner, *element)?),
            portable_tensor_edge_shape_identity(types, *shape)?,
        ),
        Type::Matrix(element, shape) => MirTensorEdgeTypeIdentity::Matrix(
            Box::new(portable_tensor_edge_type_identity(types, interner, *element)?),
            portable_tensor_edge_shape_identity(types, *shape)?,
        ),
        Type::Sparse(element, shape) => MirTensorEdgeTypeIdentity::Sparse(
            Box::new(portable_tensor_edge_type_identity(types, interner, *element)?),
            portable_tensor_edge_shape_identity(types, *shape)?,
        ),
        Type::WitnessRangedInt { .. } => return None,
        Type::SizedNumeric(primitive, width) => MirTensorEdgeTypeIdentity::SizedNumeric(*primitive, *width),
        Type::ModularWord(width) => MirTensorEdgeTypeIdentity::ModularWord(*width),
        Type::SaturatingWord(width) => MirTensorEdgeTypeIdentity::SaturatingWord(*width),
        Type::PolicyFloat(policy, width) => MirTensorEdgeTypeIdentity::PolicyFloat(*policy, *width),
        Type::SizedInstant(precision) => MirTensorEdgeTypeIdentity::SizedInstant(*precision),
        Type::Tuple(items) => MirTensorEdgeTypeIdentity::Tuple(
            items
                .iter()
                .map(|item| portable_tensor_edge_type_identity(types, interner, *item))
                .collect::<Option<Vec<_>>>()?,
        ),
        Type::Union(items) => MirTensorEdgeTypeIdentity::Union(
            items
                .iter()
                .map(|item| portable_tensor_edge_type_identity(types, interner, *item))
                .collect::<Option<Vec<_>>>()?,
        ),
        Type::Intersection(items) => MirTensorEdgeTypeIdentity::Intersection(
            items
                .iter()
                .map(|item| portable_tensor_edge_type_identity(types, interner, *item))
                .collect::<Option<Vec<_>>>()?,
        ),
        Type::Record(fields) => portable_tensor_edge_record_identity(types, interner, fields)?,
        // Unsupported carriers are not coerced to their elements or storage types: provider
        // matching requires exact identities, and a partial match would select the wrong callback.
        // A ranged cell has no portable tensor-edge identity.
        Type::Rational
        | Type::RangedInt { .. }
        | Type::RangedFloat { .. }
        | Type::BoundedArray { .. } | Type::RangedArray { .. }
        | Type::Queue(_)
        | Type::BoundedQueue { .. }
        | Type::Stack(_)
        | Type::BoundedStack { .. }
        | Type::Heap { .. }
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedBytes { .. }
        | Type::Map(_, _)
        | Type::Ledger(_, _)
        | Type::Set(_)
        | Type::Promise(_)
        | Type::PromiseFailable(_, _)
        | Type::Cursor(_)
        | Type::AsyncCursor(_, _)
        | Type::Atomic(_)
        | Type::Range(..)
        // Bits have no tensor-edge provider identity.
        | Type::Bits(_)
        | Type::Pages { .. }
        | Type::Complex(_)
        | Type::SymbolicFloat { .. }
        | Type::SymbolicSigned { .. }
        | Type::SymbolicUnsigned { .. }
        | Type::SymbolicBits { .. }
        | Type::SymbolicDecimal { .. }
        | Type::Func(_)
        | Type::Param(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Space(_)
        | Type::Point(_)
        | Type::Field { .. }
        | Type::Error => return None,
    };
    Some(identity)
}

/// Resolve record field names and sort them to remove hash-map/interner allocation order.
///
/// Names use the matching interner's stored spelling; field identities recurse through the same
/// converter. Empty records remain representable. One unrepresentable field returns `None` for the
/// entire record, without emitting a diagnostic or retaining a partial identity.
fn portable_tensor_edge_record_identity(
    types: &TypeTable,
    interner: &Interner,
    fields: &FxHashMap<Symbol, TypeId>,
) -> Option<MirTensorEdgeTypeIdentity> {
    let mut fields = fields
        .iter()
        .map(|(name, field_ty)| {
            Some((
                interner.resolve(*name).to_owned(),
                portable_tensor_edge_type_identity(types, interner, *field_ty)?,
            ))
        })
        .collect::<Option<Vec<_>>>()?;
    // Independent analyses can allocate identical names at different symbol indices and visit
    // maps in different orders. Owned, name-sorted fields make structural equality arena-neutral.
    fields.sort_by(|left, right| left.0.cmp(&right.0));
    Some(MirTensorEdgeTypeIdentity::Record(fields))
}

/// Copy a literal/tuple index tree without evaluating symbolic arithmetic or runtime extents.
///
/// The index and descendants must belong to `types` and form a terminating tree. Empty tuples are
/// retained. Any symbolic/inferred/unspecified descendant returns `None` for the entire shape;
/// no diagnostic is emitted and the index arena is unchanged. Even an arithmetic node whose
/// operands are all literals must have been folded upstream to qualify here.
fn portable_tensor_edge_shape_identity(types: &TypeTable, shape: IndexId) -> Option<MirTensorEdgeShapeIdentity> {
    match types.get_index(shape) {
        IndexExpr::Literal(value) => Some(MirTensorEdgeShapeIdentity::Literal(*value)),
        IndexExpr::Tuple(items) => Some(MirTensorEdgeShapeIdentity::Tuple(
            items
                .iter()
                .map(|item| portable_tensor_edge_shape_identity(types, *item))
                .collect::<Option<Vec<_>>>()?,
        )),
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

impl super::MirLowerer<'_> {
    pub(super) fn tensor_edge_policy_type(&self, symbol: radix_lexer::Symbol) -> Option<TypeId> {
        let name = self.interner.resolve(symbol);
        self.unit
            .tensor_edge_policies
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
                    radix_hir::ResolvedTensorEdgePolicy::Custom { policy_def, .. } => self
                        .unit
                        .resolver
                        .get_symbol(policy_def)
                        .is_some_and(|entry| entry.name == symbol),
                    _ => false,
                };
                matches.then_some(provider.policy_type)
            })
    }
}
