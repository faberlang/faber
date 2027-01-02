//! Catalog-backed typechecking for compiler-owned receiver methods.
//!
//! `call` supplies an already-checked receiver, its arena-local type, authored method
//! symbol, explicit type arguments, and mutable HIR arguments. `radix-intrinsics` owns
//! method identities and signature recipes; this module interprets those recipes in
//! the checker's type arena, applies receiver/mutability gates, and handles signatures
//! requiring element, callback, or shape inference. Nominal user-method lookup remains
//! in `call`; detailed tensor shape relations live in `tensor_index`.
//!
//! Receiver, argument, resolver, and interner identities must come from the same
//! analysis, with valid, acyclic type/index references; these helpers do not validate arena
//! membership. Catalog generic and canonical method names must already be interned by
//! semantic setup. Non-Latin reader packs authorize surface spellings before lookup;
//! a recognized method is canonicalized in HIR for later analyses and MIR lowering.
//! A lookup miss returns `None`; a recognized or explicitly rejected call returns
//! `Some(type)`, which may be `error_type` or a recovery result with diagnostics.
//!
//! Effects are type/index interning, inference, argument annotation, method-symbol
//! rewriting, and checker diagnostics/facts. Tensor shifts and edge-policy calls also
//! record provenance keyed by the active call's HIR ID in `tensor_edge_policies`;
//! `expr` supplies that active ID. Shape-changing results can still contain fresh index
//! holes: argument checking and `tensor_index` must relate them before finalization in
//! `finalize`. No files or processes are accessed. The enclosing typecheck result, not a
//! non-error return type here, gates analyzed HIR consumers.

use super::TypeChecker;
use super::store::argument_site;
use crate::tensor_type_directed::{
    CountProof, CountTerm, complete_tensor_type, count_term, is_tensor_type, normalized_type,
};
use crate::view_qualification::View;
use crate::{
    FuncSig, GenericParamDescriptor, IndexExpr, IndexId, NumericWidth, ParamType, Primitive,
    SemanticErrorKind, SemanticGenericParamDefault, SemanticParamMode, Type, TypeId,
    TypeParamConstraint, TypeTable,
};
use radix_hir::{HirArrayElement, HirCallArg, HirExpression, HirExpressionKind};
use radix_intrinsics::{
    CatalogGenericDefault, CatalogGenericParam, IntrinsicId, IntrinsicMirKind, IntrinsicParamKind,
    IntrinsicReceiver, IntrinsicReturnKind, MethodIntrinsic, is_mutating_receiver,
    is_numeric_bitwise_operator, lookup_method, lookup_method_for_type, lookup_method_named,
    receivers_for_type,
};
use radix_lexer::Symbol;

/// Mutually exclusive substitutions supplied by a receiver family.
#[derive(Debug, Clone, Copy)]
enum ReceiverComponents {
    None,
    Element(TypeId),
    KeyValue { key: TypeId, value: TypeId },
}

impl ReceiverComponents {
    fn inner(self) -> Option<TypeId> {
        match self {
            Self::Element(inner) => Some(inner),
            Self::None | Self::KeyValue { .. } => None,
        }
    }

    fn key(self) -> Option<TypeId> {
        match self {
            Self::KeyValue { key, .. } => Some(key),
            Self::None | Self::Element(_) => None,
        }
    }

    fn value(self) -> Option<TypeId> {
        match self {
            Self::KeyValue { value, .. } => Some(value),
            Self::None | Self::Element(_) => None,
        }
    }
}

/// Receiver-derived substitutions for catalog parameter and return recipes.
/// IDs refer to the checker's type arena; absent components are not inference holes.
#[derive(Debug, Clone, Copy)]
struct IntrinsicTypeContext {
    components: ReceiverComponents,
    /// Resolved receiver, always `Some` for `from_receiver_type` results.
    receiver_ty: Option<TypeId>,
    /// Optional enclosing type expectation for uncommitted whole-number rounding.
    expected_ty: Option<TypeId>,
}

impl IntrinsicTypeContext {
    /// Extract family components after resolving outer aliases and substitutions.
    ///
    /// The caller supplies the value payload, without an access marker or an
    /// unexpanded applied alias. Byte buffers may intern `numerus<u8>`; bounded
    /// text/ASCII use `ascii<1>` for catalog element recipes, independently of
    /// their `littera` iteration type. Unsupported families retain the receiver
    /// identity but leave element/key/value components absent.
    fn from_receiver_type(checker: &mut TypeChecker<'_>, receiver_ty: TypeId) -> Self {
        let resolved = checker.resolve_inferred_type(receiver_ty);
        if matches!(checker.types.get(resolved), Type::BoundedString { .. }) {
            let inner = checker.string_one_type();
            return Self {
                components: ReceiverComponents::Element(inner),
                receiver_ty: Some(resolved),
                expected_ty: None,
            };
        }
        if matches!(checker.types.get(resolved), Type::BoundedAscii { .. }) {
            let inner = checker.ascii_one_type();
            return Self {
                components: ReceiverComponents::Element(inner),
                receiver_ty: Some(resolved),
                expected_ty: None,
            };
        }
        match checker.types.get(resolved) {
            Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::Queue(inner)
            | Type::BoundedQueue { element: inner, .. }
            | Type::Heap { element: inner, .. }
            | Type::Stack(inner)
            | Type::BoundedStack { element: inner, .. }
            | Type::Set(inner)
            | Type::Tensor(inner, _)
            | Type::Sparse(inner, _)
            | Type::Matrix(inner, _)
            | Type::Vector(inner, _)
            | Type::Range(inner, _)
            | Type::Atomic(inner)
            | Type::Complex(inner) => Self {
                components: ReceiverComponents::Element(*inner),
                receiver_ty: Some(resolved),
                expected_ty: None,
            },
            Type::Map(key, value) | Type::Ledger(key, value) => Self {
                components: ReceiverComponents::KeyValue {
                    key: *key,
                    value: *value,
                },
                receiver_ty: Some(resolved),
                expected_ty: None,
            },
            // Byte buffers expose the same numeric element to intrinsic recipes
            // as a list of unsigned eight-bit integers.
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => {
                let u8 = checker
                    .types
                    .find_sized_numeric(Primitive::Int, NumericWidth::U8)
                    .unwrap_or_else(|| {
                        checker
                            .types
                            .sized_numeric(Primitive::Int, NumericWidth::U8)
                    });
                Self {
                    components: ReceiverComponents::Element(u8),
                    receiver_ty: Some(resolved),
                    expected_ty: None,
                }
            }
            _ => Self {
                components: ReceiverComponents::None,
                receiver_ty: Some(resolved),
                expected_ty: None,
            },
        }
    }
}

/// Intrinsic receiver families for a resolved, access-marker-free value type.
///
/// An empty slice means no catalog family, not a failed analysis. A ledger uses
/// its map twin's `Tabula` rows, sharing method identities and locale spellings.
/// This function does not resolve aliases or consult a locale pack.
pub(super) fn receiver_families(receiver_ty: &Type) -> &'static [IntrinsicReceiver] {
    match receiver_ty {
        Type::Ledger(..) => &[IntrinsicReceiver::Map],
        _ => receivers_for_type(receiver_ty),
    }
}

/// Intrinsic receiver families for a resolved value type, admitting `float`-constrained
/// generic type parameters as `[Fractus, Numeric]` and `signed I` / `unsigned U` as the
/// families of plain `numerus`.
fn receiver_families_for_id(
    checker: &TypeChecker<'_>,
    payload_ty: TypeId,
    resolved: &Type,
) -> &'static [IntrinsicReceiver] {
    if matches!(
        resolved,
        Type::Primitive(Primitive::Decimal)
            | Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::D64)
    ) {
        &[
            IntrinsicReceiver::Decimal,
            IntrinsicReceiver::Float,
            IntrinsicReceiver::Numeric,
        ]
    } else if checker.is_float_param_type(payload_ty)
        || checker.is_decimal_param_type(payload_ty)
        || matches!(
            resolved,
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
        )
    {
        &[IntrinsicReceiver::Float, IntrinsicReceiver::Numeric]
    } else if checker.is_integer_param_type(payload_ty) {
        receiver_families(&Type::Primitive(Primitive::Int))
    } else if checker.is_point_param_type(payload_ty) {
        &[IntrinsicReceiver::Point]
    } else {
        radix_intrinsics::receivers_for_type_id(payload_ty, checker.types)
    }
}

/// Whether `id` is one of the four scalar rounding intrinsics (`floor`, `round`, `ceiling`, `truncate`).
pub(in crate::typecheck) fn is_rounding_intrinsic_id(id: IntrinsicId) -> bool {
    matches!(
        id,
        IntrinsicId::Floor | IntrinsicId::Ceiling | IntrinsicId::Round | IntrinsicId::Truncate
    )
}

/// Whether a method call symbol refers to a scalar rounding glyph or rounding method
/// in the active locale pack.
pub(in crate::typecheck) fn is_rounding_method_symbol(
    checker: &TypeChecker<'_>,
    name: Symbol,
) -> bool {
    let Some(interner) = checker.interner else {
        return false;
    };
    let raw = interner.resolve(name);
    let canonical = if let Some(stripped) = raw.strip_prefix("__faber_glyph_round:") {
        stripped
    } else if let Some(pack) = checker.config.locale_pack
        && pack.metadata.id != "la"
    {
        pack.intrinsic_canonical(IntrinsicReceiver::Float, raw)
            .unwrap_or(raw)
    } else {
        raw
    };
    IntrinsicId::from_canonical_key(canonical).is_some_and(is_rounding_intrinsic_id)
}

/// Sign-negating `Numeric` methods an `unsigned U` body cannot call: its instances have no
/// negative values to produce.
const UNSIGNED_PARAM_REFUSED_METHODS: &[IntrinsicId] = &[IntrinsicId::Negate, IntrinsicId::Negated];

/// `Space` queries guaranteed for every unconstrained `space S` witness parameter.
/// Positional queries (`rank`, `shape`, `indices`) are excluded because a witness may
/// instantiate to a non-rectangular mapping space `D → C`.
const SPACE_PARAM_GUARANTEED_METHODS: &[IntrinsicId] = &[
    IntrinsicId::Length,
    IntrinsicId::Capacity,
    IntrinsicId::Ordinal,
];

/// `Point` queries guaranteed for every unconstrained `point P` or `point<S>` receiver.
/// Positional `indices()` is excluded because a witness may instantiate to a mapping point.
const POINT_PARAM_GUARANTEED_METHODS: &[IntrinsicId] = &[IntrinsicId::Ordinal];

/// Whether a normalized value type has at least one compiler-owned method family.
///
/// This is not a method-name or arity check. `call` uses it to make registry
/// misses on builtin receivers explicit errors instead of inferred calls.
pub(super) fn receiver_supports_intrinsics(receiver_ty: &Type) -> bool {
    !receiver_families(receiver_ty).is_empty()
}

/// Translate catalog generic declarations into semantic parameter descriptors.
///
/// Preserves declaration order and sort, uses unconstrained type bounds, and
/// translates the catalog's `Value` default into this arena's primitive type.
/// An empty catalog produces an empty vector. Names must be pre-interned by
/// analysis setup: a missing interner or name silently falls back to `Symbol(0)`
/// rather than emitting a diagnostic, so callers must establish that precondition.
pub(super) fn interned_catalog_generics(
    checker: &mut TypeChecker<'_>,
    generic: &[CatalogGenericParam],
) -> Vec<GenericParamDescriptor> {
    let mut out = Vec::with_capacity(generic.len());
    for param in generic {
        let name = interned_catalog_name(checker, param.name).unwrap_or(Symbol(0));
        let default = match param.default {
            Some(CatalogGenericDefault::Value) => Some(SemanticGenericParamDefault::Type(
                checker.types.primitive(Primitive::Value),
            )),
            Some(CatalogGenericDefault::PolicyWord(word)) => {
                let symbol = interned_catalog_name(checker, word).unwrap_or(Symbol(0));
                Some(SemanticGenericParamDefault::Policy(
                    radix_types::GenericPolicyArg::Policy(symbol),
                ))
            }
            None => None,
        };
        out.push(GenericParamDescriptor {
            domain: None,
            name,
            sort: param.sort,
            constraint: TypeParamConstraint::Any,
            default,
        });
    }
    out
}

/// Apply the receiver-write restrictions shared by intrinsic calls and into-sink targets.
///
/// The operator has no authored method call to dispatch, but its aggregate target has the same
/// mutating receiver contract as the localized `.sink()` method.
pub(super) fn check_mutating_receiver_writability(
    checker: &mut TypeChecker<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) {
    let place = TypeChecker::method_receiver_place(receiver);
    if checker.expr_is_ref_view(place) {
        checker.error_id(
            SemanticErrorKind::AssignToImmutableBorrow,
            radix_diagnostics::DiagnosticId::MutatingReceiverThroughRef,
            span,
        );
        // Match method-call recovery: a borrowed receiver still checks its arguments.
        checker.typecheck_call_arg_exprs(args);
        return;
    }
    if let HirExpressionKind::Path(binding_id) = &place.kind
        && !checker.path_binding_is_mutable(place)
    {
        let binding = checker
            .binding_names
            .get(binding_id)
            .or_else(|| {
                checker
                    .resolver
                    .get_symbol(*binding_id)
                    .map(|symbol| &symbol.name)
            })
            .and_then(|symbol| checker.interner.map(|interner| interner.resolve(*symbol)))
            .unwrap_or("value")
            .to_owned();
        checker.error_id_with_args(
            SemanticErrorKind::ImmutableAssignment,
            radix_diagnostics::DiagnosticId::ImperativusOperatorMethodRequiresMutReceiver,
            span,
            &[("binding", binding), ("method", method_name.to_owned())],
        );
        return;
    }
    if let Some(root) = const_local_projection_root(checker, place) {
        let binding = checker
            .binding_names
            .get(&root)
            .and_then(|symbol| checker.interner.map(|interner| interner.resolve(*symbol)))
            .unwrap_or("value")
            .to_owned();
        checker.error_id_with_args(
            SemanticErrorKind::ImmutableAssignment,
            radix_diagnostics::DiagnosticId::MutatingReceiverThroughConst,
            span,
            &[("binding", binding), ("method", method_name.to_owned())],
        );
    }
}

/// Apply the shared receiver checks to the operator's implicit sink call.
pub(super) fn check_sink_target_writability(
    checker: &mut TypeChecker<'_>,
    receiver: &HirExpression,
    span: radix_lexer::Span,
) {
    check_mutating_receiver_writability(checker, receiver, "sink", &mut [], span);
}

/// Find a receiver row, retaining generic rows for explicit arity diagnostics.
///
/// Primary lookup includes value arity. On a miss, only a generic row may be
/// recovered by name so `reject_catalog_arity` can report its contract rather
/// than letting it become an unknown method. A nongeneric name with the wrong
/// value arity therefore remains a miss; this helper does not diagnose it.
fn lookup_intrinsic_row(
    receiver_ty: &Type,
    method: &str,
    arg_count: usize,
) -> Option<&'static MethodIntrinsic> {
    // A ledger dispatches through its map twin so the arity-checked primary
    // lookup sees the shared `Tabula` rows.
    let ledger_twin;
    let lookup_ty = if let Type::Ledger(key, value) = receiver_ty {
        ledger_twin = Type::Map(*key, *value);
        &ledger_twin
    } else {
        receiver_ty
    };
    lookup_method_for_type(lookup_ty, method, arg_count).or_else(|| {
        if matches!(lookup_ty, Type::Tensor(_, _)) && method == "topk" && arg_count > 1 {
            return lookup_method(IntrinsicReceiver::Tensor, "topk", 1);
        }
        receiver_families(receiver_ty)
            .iter()
            .find_map(|family| lookup_method_named(*family, method))
            .filter(|entry| !entry.generic.is_empty())
    })
}

fn lookup_intrinsic_row_for_id(
    checker: &TypeChecker<'_>,
    payload_ty: TypeId,
    resolved: &Type,
    method: &str,
    arg_count: usize,
) -> Option<&'static MethodIntrinsic> {
    if checker.is_float_param_type(payload_ty)
        || ((checker.is_decimal_param_type(payload_ty)
            || matches!(resolved, Type::Primitive(Primitive::Decimal))
            || matches!(
                resolved,
                Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
            ))
            && IntrinsicId::from_canonical_key(method).is_some_and(is_rounding_intrinsic_id))
    {
        lookup_intrinsic_row(&Type::Primitive(Primitive::Float), method, arg_count)
    } else if checker.is_integer_param_type(payload_ty) {
        if checker.is_unsigned_param_type(payload_ty)
            && IntrinsicId::from_canonical_key(method)
                .is_some_and(|id| UNSIGNED_PARAM_REFUSED_METHODS.contains(&id))
        {
            return None;
        }
        lookup_intrinsic_row(&Type::Primitive(Primitive::Int), method, arg_count)
    } else if checker.is_point_param_type(payload_ty) {
        if !IntrinsicId::from_canonical_key(method)
            .is_some_and(|id| POINT_PARAM_GUARANTEED_METHODS.contains(&id))
        {
            return None;
        }
        lookup_method(IntrinsicReceiver::Point, method, arg_count)
    } else if let Type::Point(radix_types::SpaceRef::Named(def_id)) = resolved
        && checker.is_space_param_def(*def_id)
    {
        if !IntrinsicId::from_canonical_key(method)
            .is_some_and(|id| POINT_PARAM_GUARANTEED_METHODS.contains(&id))
        {
            return None;
        }
        lookup_method(IntrinsicReceiver::Point, method, arg_count)
    } else if let Type::Space(def_id) = resolved
        && checker.is_space_param_def(*def_id)
    {
        if !IntrinsicId::from_canonical_key(method)
            .is_some_and(|id| SPACE_PARAM_GUARANTEED_METHODS.contains(&id))
        {
            return None;
        }
        lookup_method(IntrinsicReceiver::Space, method, arg_count)
    } else if let Type::Ledger(key, value) = resolved {
        lookup_intrinsic_row(&Type::Map(*key, *value), method, arg_count)
    } else {
        radix_intrinsics::lookup_method_for_type_id(payload_ty, checker.types, method, arg_count)
            .or_else(|| {
                if matches!(resolved, Type::Tensor(_, _)) && method == "topk" && arg_count > 1 {
                    return lookup_method(IntrinsicReceiver::Tensor, "topk", 1);
                }
                radix_intrinsics::receivers_for_type_id(payload_ty, checker.types)
                    .iter()
                    .find_map(|family| lookup_method_named(*family, method))
                    .filter(|entry| !entry.generic.is_empty())
            })
    }
}

/// Look up a pre-interned catalog name without mutating the interner.
///
/// `None` means either no interner was supplied or setup omitted the name.
fn interned_catalog_name(checker: &TypeChecker<'_>, name: &str) -> Option<Symbol> {
    let interner = checker.interner?;
    interner.lookup(name)
}

/// Reject missing/excess explicit generic arguments or values on a zero-value row.
///
/// `arg_count` is the catalog's declared value arity; nonzero arities are left to
/// later signature checking. Required generics are those without defaults. The
/// optional issue strings select specialized diagnostics, otherwise ordinary
/// wrong-arity issues are used. `diagnostic_method`, when present, adds the method
/// argument to an excess-generic diagnostic.
///
/// A rejection checks all value expressions for recovery and returns `true`.
/// Zero-value arity is checked before generic counts, so at most one of these
/// issues is emitted per invocation. This check neither inserts defaults nor
/// binds generics. `false` means only these prechecks passed: it does not prove
/// value argument types, nonzero value arity, or generic sorts are valid.
/// Map a catalog arity issue slug from `radix-intrinsics` to its central [`DiagnosticId`].
fn catalog_arity_diagnostic_id(
    slug: &'static str,
    fallback: radix_diagnostics::DiagnosticId,
) -> radix_diagnostics::DiagnosticId {
    match slug {
        "slice_view_size_required" => radix_diagnostics::DiagnosticId::SliceViewSizeRequired,
        "tensor_formata_complete_type_arg_required" => {
            radix_diagnostics::DiagnosticId::TensorFormataCompleteTypeArgRequired
        }
        "tensor_formata_forbids_value_args" => {
            radix_diagnostics::DiagnosticId::TensorFormataForbidsValueArgs
        }
        "rope_dim_required" => radix_diagnostics::DiagnosticId::RopeDimRequired,
        "rope_generic_arity" => radix_diagnostics::DiagnosticId::RopeGenericArity,
        "rope_value_arity" => radix_diagnostics::DiagnosticId::RopeValueArity,
        "rope_half_dim_required" | "rope_half_generic_arity" | "rope_half_value_arity" => {
            radix_diagnostics::DiagnosticId::RopeHalfRetired
        }
        "tensor_limes_policy_required"
        | "tensor_limes_policy_arity"
        | "tensor_limes_value_arity" => radix_diagnostics::DiagnosticId::TensorLimesPolicyInvalid,
        "sermo_view_payload_type_arg_count" => {
            radix_diagnostics::DiagnosticId::StreamViewPayloadTypeArgCount
        }
        "tensor_creata_complete_type_arg_required" => {
            radix_diagnostics::DiagnosticId::TensorCreataCompleteTypeArgRequired
        }
        _ => fallback,
    }
}

// WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
#[allow(clippy::too_many_arguments)]
pub(super) fn reject_catalog_arity(
    checker: &mut TypeChecker<'_>,
    generic: &[CatalogGenericParam],
    arg_count: usize,
    missing_generic_issue: Option<&'static str>,
    excess_generic_issue: Option<&'static str>,
    value_arity_issue: Option<&'static str>,
    diagnostic_method: Option<&'static str>,
    explicit_type_args: &[TypeId],
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> bool {
    if arg_count == 0 && !args.is_empty() {
        if let Some(issue) = value_arity_issue {
            checker.invalid_operand_types(
                catalog_arity_diagnostic_id(
                    issue,
                    radix_diagnostics::DiagnosticId::WrongNumberOfArguments,
                ),
                span,
            );
        } else {
            checker.wrong_arity(
                radix_diagnostics::DiagnosticId::WrongNumberOfArguments,
                span,
            );
        }
        checker.typecheck_call_arg_exprs(args);
        return true;
    }
    let required = generic
        .iter()
        .filter(|param| param.default.is_none())
        .count();
    let max = generic.len();
    if explicit_type_args.len() < required {
        if let Some(issue) = missing_generic_issue {
            checker.invalid_operand_types(
                catalog_arity_diagnostic_id(
                    issue,
                    radix_diagnostics::DiagnosticId::WrongNumberOfTypeArguments,
                ),
                span,
            );
        } else {
            checker.wrong_arity(
                radix_diagnostics::DiagnosticId::WrongNumberOfTypeArguments,
                span,
            );
        }
        checker.typecheck_call_arg_exprs(args);
        return true;
    }
    if explicit_type_args.len() > max {
        let id = excess_generic_issue.map_or(
            radix_diagnostics::DiagnosticId::WrongNumberOfTypeArguments,
            |issue| {
                catalog_arity_diagnostic_id(
                    issue,
                    radix_diagnostics::DiagnosticId::WrongNumberOfTypeArguments,
                )
            },
        );
        if let Some(method) = diagnostic_method {
            checker.invalid_operand_types_with_args(id, span, &[("method", method.to_owned())]);
        } else if excess_generic_issue.is_some() {
            checker.invalid_operand_types(id, span);
        } else {
            checker.wrong_arity(id, span);
        }
        checker.typecheck_call_arg_exprs(args);
        return true;
    }
    false
}

/// Probe whether a localized float method has a receiver-preserving result.
///
/// Uses a bare-`fractus` receiver and the same pack-authorized lookup as method
/// checking. Missing interner, spelling, arity, or return recipe yields `false`
/// without diagnostics or HIR rewriting. The probe may intern `fractus`; it does
/// not check a call or establish that a particular receiver is valid.
pub(super) fn is_float_same_as_receiver_method(
    checker: &mut TypeChecker<'_>,
    name: Symbol,
    arg_count: usize,
) -> bool {
    let Some(interner) = checker.interner else {
        return false;
    };
    let raw_surface = interner.resolve(name);
    let surface = if raw_surface == radix_semantic_core::passes::shared::GLYPH_POWER_MARKER {
        "power".to_owned()
    } else {
        raw_surface.to_owned()
    };
    let probe = checker.float_type();
    let probe = checker.types.get(probe);
    let canonical = match checker.config.locale_pack {
        Some(pack) if pack.metadata.id != "la" => {
            receiver_families(probe).iter().find_map(|family| {
                pack.intrinsic_canonical(*family, surface.as_str())
                    .or_else(|| {
                        pack.deprecated_intrinsic(*family, surface.as_str())
                            .map(|matched| matched.key)
                    })
            })
        }
        Some(pack) => Some(surface.as_str())
            .filter(|name| lookup_intrinsic_row(probe, name, arg_count).is_some())
            .or_else(|| {
                receiver_families(probe).iter().find_map(|family| {
                    pack.deprecated_intrinsic(*family, surface.as_str())
                        .map(|matched| matched.key)
                })
            }),
        None => Some(surface.as_str()),
    };
    canonical
        .and_then(|method| lookup_intrinsic_row(probe, method, arg_count))
        .is_some_and(|entry| matches!(entry.return_kind, IntrinsicReturnKind::SameAsReceiver))
}

/// Diagnostic identity for a rejected tensor policy word, including the staged
/// attention signature. Attention remains unavailable to method lookup until its
/// checking and lowering are connected.
#[doc(hidden)]
pub fn tensor_policy_invalid_issue(method: &str) -> &'static str {
    match IntrinsicId::from_canonical_key(method) {
        Some(IntrinsicId::Rope) => "rope_policy_invalid",
        Some(IntrinsicId::Scatter) => "scatter_policy_invalid",
        Some(IntrinsicId::Attention) => "attention_policy_unknown",
        _ => "softmax_policy_invalid",
    }
}

/// Validate explicit `<via Word>` arguments on the tensor policy rows.
///
/// `rope` accepts the layout words `interleaved` and `half`; `softmax` accepts
/// `full` and `causal`. A forwarded enclosing `<via V>` parameter must have a
/// domain contained in the row's words. `rope` also fixes the written order as
/// `<size …, via …>`, so a policy argument before a size argument reports
/// `rope_generic_order`. Returns whether the call was rejected.
fn reject_tensor_policy_args(
    checker: &mut TypeChecker<'_>,
    entry: &MethodIntrinsic,
    explicit_type_args: &[TypeId],
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> bool {
    let Some(interner) = checker.interner else {
        return false;
    };
    let mut saw_size = false;
    for (index, &ty) in explicit_type_args.iter().enumerate() {
        let Type::Param(symbol) = checker.types.get(ty) else {
            continue;
        };
        let symbol = *symbol;
        let spelling = interner.resolve(symbol);
        if radix_types::parse_explicit_size(spelling).is_some() {
            saw_size = true;
            continue;
        }
        let Some(word) = radix_types::parse_explicit_policy(spelling) else {
            continue;
        };
        if IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Rope)
            && !saw_size
            && explicit_type_args[index + 1..].iter().any(|candidate| {
                matches!(
                    checker.types.get(*candidate),
                    Type::Param(candidate_symbol)
                        if radix_types::parse_explicit_size(interner.resolve(*candidate_symbol)).is_some()
                )
            })
        {
            checker.invalid_operand_types(radix_diagnostics::DiagnosticId::RopeGenericOrder, span);
            checker.typecheck_call_arg_exprs(args);
            return true;
        }
        // Holes are bound as inference witnesses and refused at call finalization.
        if word == "_" {
            continue;
        }
        // The parameter maps key the unmarked operand, while `symbol` spells
        // the `via ` transport marker around it.
        let is_forwarded = interner
            .lookup(word)
            .is_some_and(|operand| checker.is_policy_param_symbol(operand));
        if is_forwarded {
            let is_scatter =
                IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Scatter);
            let mut canonical_map: Vec<(String, radix_lexer::KeywordId)> = Vec::new();
            let subset = interner
                .lookup(word)
                .and_then(|operand| checker.fn_scope.generics.policy_domains.get(&operand))
                .is_some_and(|domain| {
                    !domain.members.is_empty()
                        && domain.members.iter().all(|member| {
                            let member_word = interner.resolve(*member);
                            if is_scatter {
                                crate::lower::policy_domain::canonical_builtin_policy_word(
                                    member_word,
                                    checker.config.locale_pack,
                                )
                                .filter(|key| entry.admits_via_word(key))
                                .and_then(radix_lexer::KeywordId::from_canonical_key)
                                .is_some_and(|keyword| {
                                    canonical_map.push((member_word.to_owned(), keyword));
                                    true
                                })
                            } else {
                                let key =
                                    crate::lower::policy_domain::canonical_builtin_policy_word(
                                        member_word,
                                        checker.config.locale_pack,
                                    )
                                    .unwrap_or(member_word);
                                entry.admits_via_word(key)
                            }
                        })
                });
            if !subset {
                checker.invalid_operand_types_with_args(
                    radix_diagnostics::DiagnosticId::PolicyDomainNotSubset,
                    span,
                    &[("policy", word.to_owned())],
                );
                checker.typecheck_call_arg_exprs(args);
                return true;
            }
            if is_scatter
                && !canonical_map.is_empty()
                && let Some(call_id) = checker.shape_site.call
            {
                checker
                    .types
                    .forwarded_builtin_policy_words
                    .insert(call_id.0, canonical_map);
            }
            continue;
        }
        let admitted =
            if IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Scatter) {
                crate::lower::policy_domain::canonical_builtin_policy_word(
                    word,
                    checker.config.locale_pack,
                )
                .is_some_and(|canonical| entry.admits_via_word(canonical))
            } else {
                let canonical = crate::lower::policy_domain::canonical_builtin_policy_word(
                    word,
                    checker.config.locale_pack,
                )
                .unwrap_or(word);
                entry.admits_via_word(canonical)
            };
        if !admitted {
            let id = match tensor_policy_invalid_issue(entry.faber_name) {
                "rope_policy_invalid" => radix_diagnostics::DiagnosticId::RopePolicyInvalid,
                "scatter_policy_invalid" => radix_diagnostics::DiagnosticId::ScatterPolicyInvalid,
                "attention_policy_unknown" => {
                    radix_diagnostics::DiagnosticId::AttentionPolicyUnknown
                }
                _ => radix_diagnostics::DiagnosticId::SoftmaxPolicyInvalid,
            };
            checker.invalid_operand_types(id, span);
            checker.typecheck_call_arg_exprs(args);
            return true;
        }
    }
    false
}

/// Canonicalize a written policy word through the active reader locale pack.
///
/// Sealed packs authorize only their own localized spellings (`asc`/`desc` in `en`,
/// `ascendens`/`descendens` in `la`); absent packs use canonical Latin keys directly.
fn canonical_policy_word<'a>(
    word: &'a str,
    locale_pack: Option<&'a crate::locale::LocalePack>,
) -> Option<&'a str> {
    match locale_pack {
        Some(pack) => pack.keyword_latin_key(word),
        None => Some(word),
    }
}

/// Validate explicit `<via Word>` arguments on list sort rows (`ordina`, `ordinata`).
///
/// Accepts the active pack's spellings of `ascendens` / `descendens` or a forwarded
/// enclosing `<via Dir>` parameter whose domain canonicalizes to a subset of those
/// direction words. Non-policy generic parameters (`T`, `size N`) and holes (`via _`)
/// fall through to the shared generic binder for sort/hole diagnostics.
fn reject_sort_policy_args(
    checker: &mut TypeChecker<'_>,
    entry: &MethodIntrinsic,
    explicit_type_args: &[TypeId],
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> bool {
    let Some(interner) = checker.interner else {
        return false;
    };
    for &ty in explicit_type_args {
        let Type::Param(symbol) = checker.types.get(ty) else {
            continue;
        };
        let spelling = interner.resolve(*symbol);
        let Some(word) = radix_types::parse_explicit_policy(spelling) else {
            continue;
        };
        // Holes are bound as inference witnesses and refused at call finalization.
        if word == "_" {
            continue;
        }
        if let Some(operand) = interner.lookup(word) {
            // Non-policy enclosing parameters fall through so `check_instantiated_call`
            // reports the shared `generic_type_arg_sort` diagnostic.
            if matches!(
                checker.fn_scope.generics.enclosing_kind(operand),
                Some(radix_syntax::GenericParamKind::Type | radix_syntax::GenericParamKind::Size)
            ) {
                continue;
            }
            if checker.is_policy_param_symbol(operand) {
                let mut canonical_map: Vec<(String, radix_lexer::KeywordId)> = Vec::new();
                let subset = checker
                    .fn_scope
                    .generics
                    .policy_domains
                    .get(&operand)
                    .is_some_and(|domain| {
                        !domain.members.is_empty()
                            && domain.members.iter().all(|member| {
                                let member_word = interner.resolve(*member);
                                canonical_policy_word(member_word, checker.config.locale_pack)
                                    .filter(|canonical| entry.admits_via_word(canonical))
                                    .and_then(radix_lexer::KeywordId::from_canonical_key)
                                    .is_some_and(|keyword| {
                                        canonical_map.push((member_word.to_owned(), keyword));
                                        true
                                    })
                            })
                    });
                if !subset {
                    checker.invalid_operand_types_with_args(
                        radix_diagnostics::DiagnosticId::PolicyDomainNotSubset,
                        span,
                        &[("policy", word.to_owned())],
                    );
                    checker.typecheck_call_arg_exprs(args);
                    return true;
                }
                if !canonical_map.is_empty()
                    && let Some(call_id) = checker.shape_site.call
                {
                    checker
                        .types
                        .forwarded_builtin_policy_words
                        .insert(call_id.0, canonical_map);
                }
                continue;
            }
        }
        let admitted = canonical_policy_word(word, checker.config.locale_pack)
            .is_some_and(|canonical| entry.admits_via_word(canonical));
        if !admitted {
            checker
                .invalid_operand_types(radix_diagnostics::DiagnosticId::OrdinaPolicyInvalid, span);
            checker.typecheck_call_arg_exprs(args);
            return true;
        }
    }
    false
}

/// Validate explicit `<via Word>` arguments on list `biseca` (`bisect`) rows.
///
/// Accepts the active pack's spellings of `inferior` / `superior` or a forwarded
/// enclosing `<via Bound>` parameter whose literal domain members all resolve in
/// the active pack to those bound words.
fn reject_bisect_policy_args(
    checker: &mut TypeChecker<'_>,
    entry: &MethodIntrinsic,
    explicit_type_args: &[TypeId],
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> bool {
    let Some(interner) = checker.interner else {
        return false;
    };
    for &ty in explicit_type_args {
        let Type::Param(symbol) = checker.types.get(ty) else {
            continue;
        };
        let spelling = interner.resolve(*symbol);
        let Some(word) = radix_types::parse_explicit_policy(spelling) else {
            continue;
        };
        if word == "_" {
            continue;
        }
        if let Some(operand) = interner.lookup(word) {
            if matches!(
                checker.fn_scope.generics.enclosing_kind(operand),
                Some(radix_syntax::GenericParamKind::Type | radix_syntax::GenericParamKind::Size)
            ) {
                continue;
            }
            if checker.is_policy_param_symbol(operand) {
                let mut canonical_map: Vec<(String, radix_lexer::KeywordId)> = Vec::new();
                let subset = checker
                    .fn_scope
                    .generics
                    .policy_domains
                    .get(&operand)
                    .is_some_and(|domain| {
                        !domain.members.is_empty()
                            && domain.members.iter().all(|member| {
                                let member_word = interner.resolve(*member);
                                canonical_policy_word(member_word, checker.config.locale_pack)
                                    .filter(|canonical| entry.admits_via_word(canonical))
                                    .and_then(radix_lexer::KeywordId::from_canonical_key)
                                    .is_some_and(|keyword| {
                                        canonical_map.push((member_word.to_owned(), keyword));
                                        true
                                    })
                            })
                    });
                if !subset {
                    checker.invalid_operand_types_with_args(
                        radix_diagnostics::DiagnosticId::PolicyDomainNotSubset,
                        span,
                        &[("policy", word.to_owned())],
                    );
                    checker.typecheck_call_arg_exprs(args);
                    return true;
                }
                if !canonical_map.is_empty()
                    && let Some(call_id) = checker.shape_site.call
                {
                    checker
                        .types
                        .forwarded_builtin_policy_words
                        .insert(call_id.0, canonical_map);
                }
                continue;
            }
        }
        let admitted = canonical_policy_word(word, checker.config.locale_pack)
            .is_some_and(|canonical| entry.admits_via_word(canonical));
        if !admitted {
            checker.invalid_operand_types_with_args(
                radix_diagnostics::DiagnosticId::PolicyArgOutsideDomain,
                span,
                &[("policy", word.to_owned())],
            );
            checker.typecheck_call_arg_exprs(args);
            return true;
        }
    }
    false
}

// Resolution is read-only: diagnostics and HIR rewriting happen only after the
// complete lookup outcome is known. A deprecated spelling cannot exist without
// its corresponding registry row.
enum MethodResolution<'a> {
    Missing,
    WrongLocale,
    Found {
        entry: &'static MethodIntrinsic,
        canonical: &'a str,
        deprecated: Option<(String, String, Option<radix_diagnostics::Edition>)>,
    },
}

fn resolve_method<'a>(
    checker: &TypeChecker<'a>,
    payload_ty: TypeId,
    method: &'a str,
    glyph: Option<&'a str>,
    arg_count: usize,
) -> MethodResolution<'a> {
    let resolved = checker.types.get(payload_ty);
    let lookup = |name| lookup_intrinsic_row_for_id(checker, payload_ty, resolved, name, arg_count);
    let found = |entry, canonical| MethodResolution::Found {
        entry,
        canonical,
        deprecated: None,
    };
    if let Some(canonical) = glyph {
        return lookup(canonical)
            .map_or(MethodResolution::Missing, |entry| found(entry, canonical));
    }
    let pack = checker.config.locale_pack;
    let localized = pack.is_some_and(|pack| pack.metadata.id != "la");
    if let Some(pack) = pack {
        // Latin carries non-identity intrinsic surfaces too (e.g.
        // `permute = "permuta"`), so consult its canonical map before the
        // direct registry lookup; la rows absent from the pack keep the
        // historical direct (identity-surface) lookup as fallback.
        if let Some(canonical) = receiver_families_for_id(checker, payload_ty, resolved)
            .iter()
            .find_map(|family| pack.intrinsic_canonical(*family, method))
            && let Some(entry) = lookup(canonical)
        {
            return found(entry, canonical);
        }
        if !localized && let Some(entry) = lookup(method) {
            // The text byte accessor has a pack spelling even in Latin (`octeti`),
            // so the internal canonical key is not a valid Latin surface spelling.
            if matches!(entry.mir_kind, IntrinsicMirKind::TextBytesView) {
                return MethodResolution::WrongLocale;
            }
            return found(entry, method);
        }
    } else if let Some(entry) = lookup(method) {
        return found(entry, method);
    }
    if let Some(pack) = pack
        && let Some(matched) = receiver_families_for_id(checker, payload_ty, resolved)
            .iter()
            .find_map(|family| pack.deprecated_intrinsic(*family, method))
        && let Some(entry) = lookup(matched.key)
    {
        return MethodResolution::Found {
            entry,
            canonical: matched.key,
            deprecated: Some((
                matched.alias.to_owned(),
                matched.replacement.to_owned(),
                matched.retired,
            )),
        };
    }
    // A registry spelling absent from a non-Latin pack is a wrong-locale
    // error, except retired rows which retain their own named diagnostic.
    // A genuine registry miss remains available for ordinary method lookup.
    if localized && let Some(entry) = lookup(method) {
        return if entry.lifecycle.is_retired() {
            found(entry, method)
        } else {
            MethodResolution::WrongLocale
        };
    }
    MethodResolution::Missing
}

/// Check a compiler-owned method after ordinary receiver expression checking.
///
/// Receiver and argument IDs/types and `name` belong to this analysis. The receiver
/// expression is not checked again; its type is normalized for applied-alias and
/// access-marker dispatch here. Reader packs map family-scoped surface
/// spellings to canonical catalog names; a recognized canonical spelling not
/// authorized by a non-Latin pack is rejected rather than used as a fallback.
/// Latin maps non-identity rows first, then falls back to the registry
/// directly for identity surfaces; absent packs use the registry directly.
/// On a localized match, the pre-interned canonical symbol replaces `name` before
/// argument validation, even if the call is subsequently rejected.
///
/// `None` is a lookup miss for the caller to diagnose or dispatch elsewhere.
/// `Some(error_type)` normally denotes a refusal; `Some(other_type)` may still
/// accompany argument, shape, or failable-call diagnostics. No result alone proves
/// the call valid. Recognized calls may annotate arguments, solve inference,
/// intern types, and update shape/edge-policy facts. Argument recovery varies by
/// rejection path; callers must not assume every refused call checked all values.
pub(super) fn check_intrinsic_method_call(
    checker: &mut TypeChecker<'_>,
    receiver: &HirExpression,
    receiver_ty: TypeId,
    name: &mut Symbol,
    explicit_type_args: &mut [TypeId],
    args: &mut [HirCallArg],
    expected: Option<TypeId>,
    span: radix_lexer::Span,
) -> Option<TypeId> {
    // Normalize both outside and inside the access marker: a borrowed
    // applied alias can otherwise miss its carrier's intrinsic family.
    let receiver_resolved = checker.value_carrier_type(receiver_ty);
    let (_, payload_ty) = checker.types.peel_access_marker(receiver_resolved);
    let payload_ty = checker.value_carrier_type(payload_ty);
    if let Type::Point(space) = checker.types.get(payload_ty)
        && space.has_application()
    {
        let diag = if space.has_binder() {
            radix_diagnostics::DiagnosticId::SpaceBinderLiveUnsupported
        } else {
            radix_diagnostics::DiagnosticId::SpaceFamilyLiveUnsupported
        };
        checker.error_id(SemanticErrorKind::TypeMismatch, diag, span);
        checker.typecheck_call_arg_exprs(args);
        return Some(checker.error_type);
    }
    let method_name = checker.interner.map_or_else(
        || "method".to_owned(),
        |interner| interner.resolve(*name).to_owned(),
    );
    let is_power_glyph = method_name == radix_semantic_core::passes::shared::GLYPH_POWER_MARKER;
    let is_rounding_glyph = method_name.starts_with("__faber_glyph_round:");
    let glyph_canonical = method_name
        .strip_prefix("__faber_glyph_round:")
        .or_else(|| is_power_glyph.then_some("power"));
    let is_modular = matches!(checker.types.get(payload_ty), Type::ModularWord(_));
    let (entry, effective_name, deprecated_match) = match resolve_method(
        checker,
        payload_ty,
        &method_name,
        glyph_canonical,
        args.len(),
    ) {
        MethodResolution::Missing => {
            return super::intrinsics_word_bit::diagnose_word_bit_receiver_rejection(
                checker,
                payload_ty,
                &method_name,
                args,
                span,
            );
        }
        MethodResolution::WrongLocale => {
            checker.undefined_member(radix_diagnostics::DiagnosticId::UnknownMethod, span);
            return Some(checker.error_type);
        }
        MethodResolution::Found {
            entry,
            canonical,
            deprecated,
        } => (entry, canonical, deprecated),
    };
    if let Type::Space(id) = checker.types.get(payload_ty).clone()
        && (checker.types.space_dependent_domain(id).is_some()
            || checker.types.space_family(id).is_some())
    {
        let is_ragged = checker
            .types
            .space_dependent_domain(id)
            .is_some_and(radix_types::DependentSpaceSpec::has_axis_domain_dependency)
            || checker
                .types
                .space_family(id)
                .and_then(|f| f.dependent_domain.as_ref())
                .is_some_and(radix_types::DependentSpaceSpec::has_axis_domain_dependency);
        let supported_op = match entry.faber_name {
            "longitudo" | "rank" => true,
            "capacitas" | "shape" => !is_ragged,
            _ => false,
        };
        if !supported_op || !checker.host_bound_space_supported() {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SpaceFamilyLiveUnsupported,
                span,
            );
            checker.typecheck_call_arg_exprs(args);
            return Some(checker.error_type);
        }
    }
    if let Type::Space(id) = checker.types.get(payload_ty).clone()
        && let Some(spec) = checker.types.space_binder(id).cloned()
    {
        let allowed = match entry.faber_name {
            "longitudo" => true,
            "ordinalis" => match spec.op {
                radix_syntax::SpaceBinderOp::Product => checker.host_bound_space_supported(),
                radix_syntax::SpaceBinderOp::Sum => {
                    spec.sum_point_member_space().is_some() && checker.host_bound_space_supported()
                }
            },
            _ => false,
        };
        if !allowed {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SpaceBinderLiveUnsupported,
                span,
            );
            checker.typecheck_call_arg_exprs(args);
            return Some(checker.error_type);
        }
    }
    if entry.receiver == IntrinsicReceiver::Point
        && let Type::Point(space_ref) = checker.types.get(payload_ty).clone()
        && let Some(spec) = checker.types.resolve_space_binder_spec(&space_ref).cloned()
    {
        let allowed = entry.faber_name == "ordinalis"
            && checker.host_bound_space_supported()
            && match spec.op {
                radix_syntax::SpaceBinderOp::Product => true,
                radix_syntax::SpaceBinderOp::Sum => spec.sum_point_member_space().is_some(),
            };
        if !allowed {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SpaceBinderLiveUnsupported,
                span,
            );
            checker.typecheck_call_arg_exprs(args);
            return Some(checker.error_type);
        }
    }
    if matches!(checker.types.get(payload_ty), Type::Space(id) if checker.types.space_relation(*id).is_some())
    {
        if !matches!(entry.faber_name, "capacitas" | "longitudo" | "ordinalis") {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SpaceRelationNotImplemented,
                span,
            );
            checker.typecheck_call_arg_exprs(args);
            return Some(checker.error_type);
        }
        if let Type::Space(id) = checker.types.get(payload_ty).clone()
            && !checker.require_relation_operation(id, span)
        {
            checker.typecheck_call_arg_exprs(args);
            return Some(checker.error_type);
        }
    }
    if let Type::Point(space_ref) = checker.types.get(payload_ty).clone()
        && checker.types.is_relation_ref(&space_ref)
    {
        if entry.receiver != IntrinsicReceiver::Point
            || !matches!(
                entry.faber_name,
                "ordinalis"
                    | "paria"
                    | "fibra_sinistra"
                    | "fibra_dextra"
                    | "conversa"
                    | "unio"
                    | "intersectio"
                    | "differentia"
                    | "compone"
            )
            || !radix_types::space_mapping::is_direct_relation_ref(&space_ref, checker.types)
        {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SpaceRelationNotImplemented,
                span,
            );
            checker.typecheck_call_arg_exprs(args);
            return Some(checker.error_type);
        }
        if !checker.require_relation_operation_ref(&space_ref, span) {
            checker.typecheck_call_arg_exprs(args);
            return Some(checker.error_type);
        }
    } else if entry.receiver == IntrinsicReceiver::Point
        && (entry.faber_name == "paria"
            || (matches!(
                entry.faber_name,
                "fibra_sinistra" | "fibra_dextra" | "power"
            ) && !matches!(
                checker.types.get(payload_ty),
                Type::Point(space_ref)
                    if radix_types::space_mapping::is_mapping_ref(space_ref, checker.types)
            )))
    {
        checker.undefined_member(radix_diagnostics::DiagnosticId::UnknownMethod, span);
        checker.typecheck_call_arg_exprs(args);
        return Some(checker.error_type);
    } else if entry.receiver == IntrinsicReceiver::Point
        && matches!(
            entry.faber_name,
            "conversa" | "unio" | "intersectio" | "differentia"
        )
        && let Type::Point(space_ref) = checker.types.get(payload_ty).clone()
        && !radix_types::space_mapping::is_mapping_ref(&space_ref, checker.types)
    {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::SpaceRelationNotImplemented,
            span,
        );
        checker.typecheck_call_arg_exprs(args);
        return Some(checker.error_type);
    }
    if matches!(checker.types.get(payload_ty), Type::Space(id) if checker.types.space_mapping(*id).is_some())
        && !matches!(entry.faber_name, "capacitas" | "longitudo" | "ordinalis")
    {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::SpaceMappingNotImplemented,
            span,
        );
        return Some(checker.error_type);
    }
    if entry.faber_name == "ordinalis"
        && let Type::Space(id) = checker.types.get(payload_ty).clone()
        && checker.types.space_mapping(id).is_some()
        && !checker.require_mapping_operation(id, span)
    {
        checker.typecheck_call_arg_exprs(args);
        return Some(checker.error_type);
    }
    if entry.receiver == IntrinsicReceiver::Point
        && let Type::Point(space_ref) = checker.types.get(payload_ty).clone()
        && radix_types::space_mapping::is_mapping_ref(&space_ref, checker.types)
    {
        if !matches!(entry.faber_name, "ordinalis" | "fibra_dextra" | "power") {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SpaceMappingNotImplemented,
                span,
            );
            checker.typecheck_call_arg_exprs(args);
            return Some(checker.error_type);
        }
        if !checker.require_mapping_operation_ref(&space_ref, span) {
            checker.typecheck_call_arg_exprs(args);
            return Some(checker.error_type);
        }
    }
    if let Some((alias, replacement, retired)) = deprecated_match {
        let method_span = checker.current_member_name_span(span);
        checker.emit_deprecated_spelling(
            crate::locale::DeprecatedSpellingKind::Intrinsic,
            &alias,
            &replacement,
            retired,
            method_span,
        );
    }
    // Rewrite the HIR method symbol to the canonical registry spelling so the
    // canonical name flows to lint and MIR lowering unchanged (they match the
    // registry by name and never see the pack). Only on a resolved entry: an
    // unresolvable surface keeps its spelling and today's miss behavior. The
    // canonical spelling was pre-interned by the pack-spelling registration
    // pass, so its symbol is recovered from the intern table (no mutable
    // interner needed here). Rounding and power glyphs keep their marker
    // spellings so downstream targets distinguish them from method spellings.
    if !is_rounding_glyph
        && !is_power_glyph
        && effective_name != method_name.as_str()
        && let Some(interner) = checker.interner
        && let Some(canonical_symbol) = interner.lookup(effective_name)
    {
        *name = canonical_symbol;
    }
    // Rounding methods are the infallible twins of the rounding glyphs:
    // carry the glyph marker so every backend lowers both spellings identically.
    if !is_rounding_glyph
        && entry.receiver == IntrinsicReceiver::Float
        && matches!(
            IntrinsicId::from_canonical_key(entry.faber_name),
            Some(
                IntrinsicId::Floor
                    | IntrinsicId::Ceiling
                    | IntrinsicId::Round
                    | IntrinsicId::Truncate
            )
        )
        && let Some(interner) = checker.interner
        && let Some(marker) = interner.lookup(&format!("__faber_glyph_round:{}", entry.faber_name))
    {
        *name = marker;
    }
    // On modular receivers `subtrahe` is a value-returning wrapping operation,
    // not the in-place numeric mutation; use `subtracta`'s signature recipe.
    let entry = if is_modular
        && IntrinsicId::from_canonical_key(effective_name) == Some(IntrinsicId::Subtract)
    {
        lookup_method(
            IntrinsicReceiver::Numeric,
            IntrinsicId::Subtracted.canonical_key(),
            args.len(),
        )
        .unwrap_or(entry)
    } else {
        entry
    };
    if check_intrinsic_lifecycle(checker, entry.lifecycle, span) {
        checker.typecheck_call_arg_exprs(args);
        return Some(checker.error_type);
    }
    super::intrinsic_arg_markers::normalize_intrinsic_call_arg_markers(checker, args);
    if matches!(
        entry.mir_kind,
        IntrinsicMirKind::Collection(radix_types::MirCollectionOp::TensorTopk)
    ) {
        return Some(super::intrinsics_tensor_topk::check_tensor_topk(
            checker,
            payload_ty,
            explicit_type_args,
            args,
            span,
            entry.faber_name == "argsort",
        ));
    }
    if let Type::Heap { element, .. } = *checker.types.get(payload_ty) {
        let element = checker.resolve_inferred_type(element);
        if !crate::heap_type::orderable(checker.types, element) {
            checker.invalid_operand_types_with_args(
                radix_diagnostics::DiagnosticId::HeapElementUnordered,
                span,
                &[("type", checker.format_type_for_diagnostic(element))],
            );
            checker.typecheck_call_arg_exprs(args);
            return Some(checker.error_type);
        }
    }
    if !validate_intrinsic_method_generics(checker, entry, explicit_type_args, args, span) {
        return Some(checker.error_type);
    }
    if entry.receiver == IntrinsicReceiver::Point
        && matches!(
            entry.faber_name,
            "conversa" | "unio" | "intersectio" | "differentia"
        )
        && let Type::Point(space_ref) = checker.types.get(payload_ty).clone()
    {
        return Some(checker.check_relation_point_intrinsic(
            entry.faber_name,
            payload_ty,
            &space_ref,
            args,
            span,
        ));
    }
    if entry.receiver == IntrinsicReceiver::Point
        && IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Compose)
    {
        return Some(checker.check_relation_compose(payload_ty, explicit_type_args, args, span));
    }
    if entry.receiver == IntrinsicReceiver::Point
        && let Some(id) = IntrinsicId::from_canonical_key(entry.faber_name)
        && matches!(id, IntrinsicId::LeftFiber | IntrinsicId::RightFiber)
    {
        return Some(checker.check_relation_or_mapping_fiber(
            payload_ty,
            explicit_type_args,
            args,
            span,
            id == IntrinsicId::RightFiber,
        ));
    }
    if entry.receiver == IntrinsicReceiver::Point
        && IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Power)
    {
        return Some(checker.check_mapping_power(payload_ty, explicit_type_args, args, span));
    }
    if let IntrinsicMirKind::WordBit(op) = entry.mir_kind {
        return Some(super::intrinsics_word_bit::check_word_bit_intrinsic(
            checker,
            entry,
            op,
            payload_ty,
            &method_name,
            args,
            span,
        ));
    }
    if IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Routed) {
        return Some(super::intrinsics_routed::check_tensor_routed(
            checker, payload_ty, args, span,
        ));
    }
    if IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Scaled) {
        return Some(super::intrinsics_scaled::check_tensor_scaled(
            checker, payload_ty, args, span,
        ));
    }
    if IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Dot4) {
        let peer_ty = checker.check_expr(&mut args[0].expr);
        let peer_ty = checker.value_carrier_type(peer_ty);
        let peer_ty = checker.types.peel_access_marker(peer_ty).1;
        let left = checker.resolve_inferred_type(payload_ty);
        let right = checker.resolve_inferred_type(peer_ty);
        if crate::dot4::concrete_dot4_operands(checker.types, left, right).is_none() {
            checker.invalid_operand_types(
                radix_diagnostics::DiagnosticId::Dot4OperandsUnsupported,
                span,
            );
            return Some(checker.error_type);
        }
        return Some(
            checker
                .types
                .sized_numeric(crate::Primitive::Int, crate::NumericWidth::I32),
        );
    }
    if IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Attention) {
        return Some(super::intrinsics_attention::check_tensor_attention(
            checker,
            receiver_ty,
            args,
            span,
        ));
    }
    if matches!(entry.mir_kind, IntrinsicMirKind::TensorSliceView) {
        return Some(check_tensor_slice_view(
            checker,
            receiver,
            payload_ty,
            explicit_type_args,
            args,
            span,
        ));
    }

    // Source-preserving targets (`Target::HirFhir`, `Target::HirFaber`) carry
    // well-formed `TextBytesView` calls for serialization or re-emission;
    // execution/emission targets that cannot lower `TextBytesView` refuse it
    // by name.
    if matches!(entry.mir_kind, IntrinsicMirKind::TextBytesView)
        && checker.config.check_backend
        && View::Bytes.refusal(checker.config.target).is_some()
        && !crate::PassConfig::target_preserves_authored_hir(checker.config.target)
    {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TextBytesViewTargetUnsupported,
            span,
        );
        return Some(checker.error_type);
    }

    if matches!(entry.mir_kind, IntrinsicMirKind::ByteSliceView) {
        return Some(check_byte_slice_view(
            checker,
            payload_ty,
            explicit_type_args,
            args,
            span,
        ));
    }
    // Edge-policy resolution consumes a pending shifted view, while shift creates
    // one. Dispatch both before the ordinary-method gate that refuses such views;
    // their own checks decide whether the source provenance is usable.
    if matches!(entry.mir_kind, IntrinsicMirKind::TensorEdgePolicy) {
        return Some(check_tensor_limes(
            checker,
            receiver,
            receiver_ty,
            explicit_type_args,
            args,
            span,
        ));
    }
    if matches!(
        entry.mir_kind,
        IntrinsicMirKind::Collection(radix_types::MirCollectionOp::TensorShift)
    ) {
        let mut ctx = IntrinsicTypeContext::from_receiver_type(checker, payload_ty);
        ctx.expected_ty = expected;
        let params = resolve_param_types(checker, entry, &ctx);
        let ret = resolve_return_type(checker, entry, &ctx, span);
        check_tensor_method_args(checker, entry, &params, args, ret, receiver_ty, span);
        return Some(check_tensor_shift(
            checker,
            receiver,
            receiver_ty,
            args,
            span,
        ));
    }
    if checker
        .tensor_policy
        .tensor_edge_policies
        .shifted_expressions
        .contains(&receiver.id)
    {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorEdgeViewRequiresResolution,
            span,
        );
        checker.typecheck_call_arg_exprs(args);
        return Some(checker.error_type);
    }
    let resolved = checker.types.get(payload_ty);
    let bounded_appende =
        collection_method_is_failable(resolved, IntrinsicId::from_canonical_key(entry.faber_name));
    let plain_list_receiver =
        matches!(resolved, Type::Array(_) | Type::Primitive(Primitive::Bytes));
    let mut ctx = IntrinsicTypeContext::from_receiver_type(checker, payload_ty);
    ctx.expected_ty = expected;

    if matches!(entry.mir_kind, IntrinsicMirKind::ListExtend) && !plain_list_receiver {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::ExtendRequiresPlainList,
            span,
        );
        checker.typecheck_call_arg_exprs(args);
        return Some(checker.error_type);
    }

    // Linear `lista<textus>` join: the receiver must be a plain list whose element
    // is unbounded `textus`. A recipe row carries the receiver family and the text
    // separator parameter, but not the element type, so the gate lives here and
    // applies to the method spelling only (there is no infix twin).
    if matches!(
        entry.mir_kind,
        IntrinsicMirKind::Collection(radix_types::MirCollectionOp::Join)
    ) && !(plain_list_receiver
        && ctx
            .components
            .inner()
            .is_some_and(|inner| checker.is_text(inner)))
    {
        checker.invalid_operand_types(radix_diagnostics::DiagnosticId::TypeMismatch, span);
        checker.typecheck_call_arg_exprs(args);
        return Some(checker.error_type);
    }

    // The extrema twins are elementwise clamp methods on numeric lists. Keep
    // the element gate here with the method registry path so infix sugar and
    // an explicit `.maximus(n)` / `.minimus(n)` call cannot diverge.
    if matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::List)
        && matches!(
            IntrinsicId::from_canonical_key(entry.faber_name),
            Some(IntrinsicId::Maximum) | Some(IntrinsicId::Minimum)
        )
        && !ctx
            .components
            .inner()
            .is_some_and(|inner| checker.is_numeric(inner) || checker.is_rational_type(inner))
    {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::NumericListElementsRequired,
            span,
        );
        return Some(checker.error_type);
    }

    // `value!.method()` writes through `value`: look through the non-null
    // assertion so the mandatory spelling for an optional receiver meets the
    // same gates as the direct call on a plain binding.
    let place = TypeChecker::method_receiver_place(receiver);
    checker.check_loop_shape_method(place, entry, &method_name, span);
    if is_mutating_receiver(entry) {
        let errors_before = checker.errors.len();
        check_mutating_receiver_writability(checker, receiver, &method_name, args, span);
        if checker.errors.len() != errors_before {
            return Some(checker.error_type);
        }
    }

    if is_numeric_bitwise_operator(effective_name) && checker.is_float(receiver_ty) {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::BitwiseMethodRequiresIntReceiver,
            span,
        );
        return Some(checker.error_type);
    }

    if let Some(op) = shaped_compare_op(entry) {
        return Some(checker.check_shaped_compare_method(op, payload_ty, args, span));
    }

    if !tensor_numeric_element_allowed(checker, entry, ctx.components.inner(), span) {
        return Some(checker.error_type);
    }

    if !tensor_float_element_allowed(checker, entry, ctx.components.inner(), span) {
        return Some(checker.error_type);
    }

    if !matrix_numeric_element_allowed(checker, entry, ctx.components.inner(), span) {
        return Some(checker.error_type);
    }

    if matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Range)
        && IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Length)
        && let Some(bound) = ctx.components.inner()
        && !checker.check_intervallum_longitudo_bound(bound, span)
    {
        return Some(checker.error_type);
    }

    if let Some(result) = check_range_and_shaped_methods(checker, entry, receiver_ty, args, span) {
        return Some(result);
    }

    if matches!(entry.mir_kind, IntrinsicMirKind::HigherOrderSortBy) {
        return Some(check_sort_by_key(
            checker,
            entry,
            ctx.components.inner(),
            explicit_type_args,
            args,
            span,
        ));
    }

    // Bisect, both sorting methods, and the two selection methods share the same
    // ordering contract.
    if list_method_requires_ordering(
        entry.receiver,
        IntrinsicId::from_canonical_key(entry.faber_name),
    ) && let Some(inner) = ctx.components.inner()
    {
        let element = checker.resolve_inferred_type(inner);
        let (_, payload) = checker.types.peel_access_marker(element);
        // Optional sorting remains a backend decision, but bisect cannot yet
        // compare optional cells consistently across backends.
        let optional_bisect = matches!(entry.receiver, IntrinsicReceiver::List)
            && IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Bisect)
            && matches!(checker.types.get(payload), Type::Option(_));
        if element != checker.error_type
            && (optional_bisect
                || (!matches!(checker.types.get(payload), Type::Param(_) | Type::Option(_))
                    && !super::sort_expr::is_sort_orderable(checker, element)))
        {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SortSourceUnordered,
                span,
            );
            return Some(checker.error_type);
        }
    }

    if matches!(entry.return_kind, IntrinsicReturnKind::ShapedBoolMask) {
        return Some(check_shaped_bool_mask(checker, payload_ty, args, span));
    }

    if matches!(entry.mir_kind, IntrinsicMirKind::ListExtend) {
        return Some(check_list_extend(
            checker,
            ctx.components.inner(),
            args,
            span,
        ));
    }

    if entry.params == [IntrinsicParamKind::LdexpExponent] {
        return Some(check_ldexp_intrinsic(
            checker, entry, payload_ty, args, span,
        ));
    }

    if matches!(
        entry.receiver,
        radix_intrinsics::IntrinsicReceiver::Tensor
            | radix_intrinsics::IntrinsicReceiver::Vector
            | radix_intrinsics::IntrinsicReceiver::Matrix
    ) && entry.faber_name == "lerp"
    {
        return Some(check_shaped_lerp_intrinsic(
            checker,
            entry,
            payload_ty,
            ctx.components.inner(),
            args,
            span,
        ));
    }

    // A syntactic closure selects callback replacement. Other expressions use
    // the catalog's text replacement expectation, not a callable union type.
    if entry.params.contains(&IntrinsicParamKind::StringOrReplacer)
        && args
            .get(1)
            .is_some_and(|arg| matches!(arg.expr.kind, HirExpressionKind::Closure(..)))
    {
        return Some(check_regex_replace_closure(checker, args, span));
    }

    if let Some(kind) = CollectionCallback::from_return_kind(entry.return_kind) {
        return Some(check_collection_callback(
            checker,
            kind,
            ctx.components.inner(),
            expected,
            args,
            span,
        ));
    }
    Some(
        check_plain_scalar_extremum_join(
            checker,
            entry,
            &ctx,
            payload_ty,
            receiver,
            receiver_ty,
            explicit_type_args,
            args,
            span,
        )
        .unwrap_or_else(|| {
            check_registered_intrinsic(
                checker,
                entry,
                ctx,
                bounded_appende,
                is_rounding_glyph,
                is_power_glyph,
                receiver,
                receiver_ty,
                explicit_type_args,
                args,
                expected,
                span,
            )
        }),
    )
}

/// Callback recipes carry their result carrier explicitly; unrelated catalog
/// recipes continue through ordinary intrinsic dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CollectionCallback {
    Map(MapCarrier),
    Reduce(ReduceCarrier),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MapCarrier {
    Array,
    Set,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReduceCarrier {
    Scalar,
    Array,
}

impl CollectionCallback {
    fn from_return_kind(kind: IntrinsicReturnKind) -> Option<Self> {
        use IntrinsicReturnKind as R;
        match kind {
            R::MapperArray => Some(Self::Map(MapCarrier::Array)),
            R::MapperSet => Some(Self::Map(MapCarrier::Set)),
            R::ReducerInfer => Some(Self::Reduce(ReduceCarrier::Scalar)),
            R::ReducerArray => Some(Self::Reduce(ReduceCarrier::Array)),
            R::Void
            | R::Bool
            | R::ShapedBoolMask
            | R::Int
            | R::String
            | R::StringOne
            | R::OptionStringOne
            | R::AsciiOne
            | R::OptionAsciiOne
            | R::Inner
            | R::Value
            | R::NumericInner
            | R::NumericSum
            | R::OptionInner
            | R::OptionValue
            | R::ArrayInner
            | R::ArrayKey
            | R::ArrayInt
            | R::TopKPair
            | R::RelationPairs
            | R::RelationFiber
            | R::TensorTopkPair
            | R::ArrayValue
            | R::SetInner
            | R::SameAsReceiver
            | R::SameWidthUnsigned
            | R::SinCosPair
            | R::OptionReceiver
            | R::OptionInt
            | R::OptionTextIndex
            | R::IntFromFloat
            | R::FloatFromElement
            | R::DenseFromSparse
            | R::GatherShape
            | R::StringArray
            | R::OptionMatch
            | R::MatchArray
            | R::OptionString
            | R::CursorStringOne
            | R::CursorAsciiOne
            | R::TextBytesView
            | R::GenericType => None,
        }
    }
}

fn check_collection_callback(
    checker: &mut TypeChecker<'_>,
    kind: CollectionCallback,
    inner: Option<TypeId>,
    expected: Option<TypeId>,
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> TypeId {
    let Some(inner) = inner else {
        return checker.error_type;
    };
    match kind {
        CollectionCallback::Map(carrier) => {
            // A matching result context constrains the callback's result too.
            let mapped = expected
                .map(|ty| checker.peel_nominal_aliases(checker.resolve_inferred_type(ty)))
                .and_then(|ty| {
                    let ty = checker.types.get(ty);
                    match carrier {
                        MapCarrier::Array => {
                            if let Type::Array(inner) = ty {
                                Some(*inner)
                            } else {
                                None
                            }
                        }
                        MapCarrier::Set => {
                            if let Type::Set(inner) = ty {
                                Some(*inner)
                            } else {
                                None
                            }
                        }
                    }
                })
                .unwrap_or_else(|| checker.fresh_infer());
            let mapper_ty = checker
                .types
                .function(simple_callback_sig(vec![inner], mapped));
            let sig = simple_sig(vec![mapper_ty], mapped);
            checker.check_call_args(&sig, args, span);
            let ret = checker.resolve_inferred_type(mapped);
            match carrier {
                MapCarrier::Array => checker.types.array(ret),
                MapCarrier::Set => checker.types.set(ret),
            }
        }
        CollectionCallback::Reduce(carrier) => {
            // A written accumulator type is a concrete return store, not a generic
            // witness. Keep it concrete so arithmetic gets its checked store node.
            // Otherwise the seed and accumulator positions share an inference hole.
            let acc = args
                .first()
                .and_then(|arg| match &arg.expr.kind {
                    HirExpressionKind::Closure(params, ..) => params.first().map(|param| param.ty),
                    _ => None,
                })
                .map(|ty| checker.resolve_inferred_type(ty))
                .filter(|ty| {
                    checker.is_declared_slot(*ty)
                        && !matches!(
                            checker.types.get(checker.peel_nominal_aliases(*ty)),
                            Type::Param(_)
                        )
                })
                .unwrap_or_else(|| checker.fresh_infer());
            let reducer_ty = checker
                .types
                .function(simple_callback_sig(vec![acc, inner], acc));
            let sig = simple_sig(vec![reducer_ty, acc], acc);
            checker.check_call_args(&sig, args, span);
            let resolved = checker.resolve_inferred_type(acc);
            match carrier {
                ReduceCarrier::Scalar => resolved,
                ReduceCarrier::Array => checker.types.array(resolved),
            }
        }
    }
}

/// Classify collection mutations whose bounds are reported through a text error channel.
/// An unbounded upper end makes append infallible, but a ranged list still has
/// a positive lower bound and its removals can fail. The sink operator traps;
/// the corresponding method uses the same fallible channel as append.
fn collection_method_is_failable(receiver: &Type, method: Option<IntrinsicId>) -> bool {
    let append = matches!(method, Some(IntrinsicId::Append | IntrinsicId::Sink))
        && matches!(
            receiver,
            Type::BoundedArray { .. }
                | Type::RangedArray { max: Some(_), .. }
                | Type::BoundedQueue { .. }
                | Type::BoundedStack { .. }
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
                | Type::BoundedBytes { .. }
        );
    let removal = matches!(
        method,
        Some(IntrinsicId::RemoveFirst | IntrinsicId::RemoveLast)
    ) && matches!(receiver, Type::RangedArray { .. });
    let heap_push = method == Some(IntrinsicId::HeapPush)
        && matches!(
            receiver,
            Type::Heap {
                capacity: Some(_),
                ..
            }
        );
    append || removal || heap_push
}

/// Check a sized leading-axis window, preserving the receiver’s tail extents.
fn check_tensor_slice_view(
    checker: &mut TypeChecker<'_>,
    receiver: &HirExpression,
    receiver_ty: TypeId,
    explicit_type_args: &[TypeId],
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> TypeId {
    let number = checker.number_type();
    let params = vec![ParamType {
        ty: number,
        mode: SemanticParamMode::Owned,
        optional: false,
        sponte: false,
    }];
    checker.check_known_method_args(args, params, checker.error_type, span);
    let Some(size_arg) = explicit_type_args.first().copied() else {
        return checker.error_type; // The generic validator reports the missing witness.
    };
    let Some(size) = checker.explicit_size_witness_index(size_arg) else {
        checker.invalid_operand_types_with_args(
            radix_diagnostics::DiagnosticId::GenericTypeArgSort,
            span,
            &[
                ("param", "N".to_owned()),
                ("expected", "a size argument".to_owned()),
            ],
        );
        return checker.error_type;
    };
    if !matches!(
        checker.types.get_index(size),
        IndexExpr::Literal(_) | IndexExpr::Param(_)
    ) {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::SliceViewSizeNotStatic,
            span,
        );
        return checker.error_type;
    }
    if let Type::Tensor(elem, shape) = *checker.types.get(receiver_ty) {
        let shape = checker.resolve_index(shape);
        let rank_one = match checker.types.get_index(shape) {
            IndexExpr::Tuple(dims) => dims.len() == 1,
            IndexExpr::Literal(_)
            | IndexExpr::Param(_)
            | IndexExpr::Runtime(_)
            | IndexExpr::LengthRange { .. }
            | IndexExpr::Affine { .. }
            | IndexExpr::Divide { .. }
            | IndexExpr::Add { .. }
            | IndexExpr::Subtract { .. }
            | IndexExpr::Scale { .. } => true,
            IndexExpr::Infer(_) | IndexExpr::Unspecified => false,
        };
        if let IndexExpr::Tuple(dims) = checker.types.get_index(shape)
            && !dims.is_empty()
        {
            let size_val = match checker.types.get_index(size) {
                IndexExpr::Literal(n) => Some(*n),
                _ => None,
            };
            let direct_kernel_vector_bridge = checker.body.posture.is_nucleum_entry()
                && checker
                    .expr_handoff
                    .admit_kernel_vector_slice_expr
                    .is_some()
                && checker.expr_handoff.admit_kernel_vector_slice_expr == checker.shape_site.call
                && rank_one
                && matches!(size_val, Some(2 | 3 | 4))
                && matches!(
                    &receiver.kind,
                    HirExpressionKind::Path(def_id)
                        if !checker.access_state.kernel_slice_bindings.contains(def_id)
                );
            if !direct_kernel_vector_bridge
                && checker.config.target != radix_target::Target::HirFhir
                && let Some(id) = View::Tensor.refusal(checker.config.target)
            {
                checker.invalid_operand_types(id, span);
                return checker.error_type;
            }
            let mut dims = dims.clone();
            dims[0] = size;
            let shape = checker.types.intern_index(IndexExpr::Tuple(dims));
            return checker.types.tensor_with_shape(elem, shape);
        }
    }
    checker.invalid_operand_types(
        radix_diagnostics::DiagnosticId::TensorSliceViewRequiresStaticShape,
        span,
    );
    checker.error_type
}

/// Pure catalog decision, independent of inference and diagnostic emission.
fn list_method_requires_ordering(receiver: IntrinsicReceiver, method: Option<IntrinsicId>) -> bool {
    matches!(receiver, IntrinsicReceiver::List)
        && matches!(
            method,
            Some(
                IntrinsicId::Bisect
                    | IntrinsicId::Sort
                    | IntrinsicId::Sorted
                    | IntrinsicId::Argsort
                    | IntrinsicId::TopK
            )
        )
}

/// Fused whole-aggregate ordered comparisons (`below`, `beloweq`, `above`, `aboveeq`).
///
/// They share the exact operand validation and HIR lowering of `⊏`/`⊑`/`⊐`/`⊒`, so
/// the caller hands the operation to `check_shaped_compare_method`. A shaped receiver
/// is required: the same catalog names on any other family are ordinary methods.
fn shaped_compare_op(
    entry: &MethodIntrinsic,
) -> Option<radix_types::shaped_compare::ShapedCompareOp> {
    use radix_types::shaped_compare::ShapedCompareOp;
    if !matches!(
        entry.receiver,
        radix_intrinsics::IntrinsicReceiver::Tensor
            | radix_intrinsics::IntrinsicReceiver::Vector
            | radix_intrinsics::IntrinsicReceiver::Matrix
    ) {
        return None;
    }
    match IntrinsicId::from_canonical_key(entry.faber_name) {
        Some(IntrinsicId::Below) => Some(ShapedCompareOp::Below),
        Some(IntrinsicId::BelowEq) => Some(ShapedCompareOp::BelowEq),
        Some(IntrinsicId::Above) => Some(ShapedCompareOp::Above),
        Some(IntrinsicId::AboveEq) => Some(ShapedCompareOp::AboveEq),
        Some(_) | None => None,
    }
}

/// Dispatch methods whose result depends on range bounds or aggregate shape.
/// Returning `None` leaves ordinary catalog dispatch responsible for the call.
fn check_range_and_shaped_methods(
    checker: &mut TypeChecker<'_>,
    entry: &MethodIntrinsic,
    receiver_ty: TypeId,
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> Option<TypeId> {
    // Stepped intersection, union, coercion, and inclusion cannot use helpers
    // that assume unit-stride point sets. Query methods (`length`, `contains`)
    // read the stride directly.
    if matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Range)
        && matches!(
            IntrinsicId::from_canonical_key(entry.faber_name),
            Some(IntrinsicId::Clamp)
                | Some(IntrinsicId::Intersect)
                | Some(IntrinsicId::UnionShared)
                | Some(IntrinsicId::Subset)
                | Some(IntrinsicId::Subseteq)
                | Some(IntrinsicId::Supset)
                | Some(IntrinsicId::Supseteq)
        )
        && checker.intervallum_type_id(receiver_ty).is_some()
        && !checker.intervallum_step_is_one(receiver_ty)
    {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::IntervalValueStepUnsupported,
            span,
        );
        return Some(checker.error_type);
    }

    // `range.subset/subseteq/supset/supseteq(other)` requires another unit-step
    // range with an invariantly matching bound type.
    if matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Range)
        && matches!(
            IntrinsicId::from_canonical_key(entry.faber_name),
            Some(IntrinsicId::Subset)
                | Some(IntrinsicId::Subseteq)
                | Some(IntrinsicId::Supset)
                | Some(IntrinsicId::Supseteq)
        )
    {
        return Some(check_range_inclusion(checker, receiver_ty, args, span));
    }

    // `range.clamp(x)` clamps either a scalar bound value (returning the bound
    // type) or another range of the same bound type (returning the range type).
    if matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Range)
        && IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Clamp)
    {
        return Some(check_intervallum_clamp(checker, receiver_ty, args, span));
    }

    // Matrix `applica`: matrix[R,C] × vector[C] → vector[R] (CPU register subset).
    if matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Matrix)
        && IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Apply)
    {
        return Some(check_matrix_applica(checker, receiver_ty, args, span));
    }

    // A scalar operand broadcasts across vector lanes; both it and a peer
    // vector preserve the receiver shape, unlike a generic binary signature.
    if matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Vector)
        && IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Multiplied)
    {
        return Some(check_vector_multiplicata(checker, receiver_ty, args, span));
    }

    // Tensor and register extrema accept either an element scalar or a peer;
    // the specialized checker relates the peer shape to the receiver.
    if matches!(
        entry.receiver,
        radix_intrinsics::IntrinsicReceiver::Tensor
            | radix_intrinsics::IntrinsicReceiver::Vector
            | radix_intrinsics::IntrinsicReceiver::Matrix
    ) && matches!(
        IntrinsicId::from_canonical_key(entry.faber_name),
        Some(IntrinsicId::Maximum) | Some(IntrinsicId::Minimum)
    ) {
        return Some(checker.check_tensor_extremum(receiver_ty, args, span));
    }

    if matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Matrix)
        && IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Determinant)
    {
        let resolved = checker.value_carrier_type(receiver_ty);
        let &Type::Matrix(element, shape) = checker.types.get(resolved) else {
            return Some(checker.error_type);
        };
        let valid_shape = crate::literal_matrix_shape(shape, checker.types)
            .is_some_and(|(rows, columns)| rows == columns && (2..=4).contains(&rows));
        let valid_element = matches!(
            checker.types.binary_float_format(element),
            Some(radix_types::FloatFormat::F32 | radix_types::FloatFormat::F64)
        );
        if !valid_shape || !valid_element {
            checker.invalid_operand_types_with_args(
                radix_diagnostics::DiagnosticId::MatrixDeterminantUnsupported,
                span,
                &[(
                    "method",
                    IntrinsicId::Determinant.canonical_key().to_owned(),
                )],
            );
            return Some(checker.error_type);
        }
        return Some(element);
    }

    // Matrix `transpose`: [R, C] → [C, R] — the result shape is swapped, so
    // `SameAsReceiver` cannot publish it. The registry owns the zero-arity
    // contract; this helper only swaps the shape terms.
    if matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Matrix)
        && IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Transpose)
    {
        return Some(check_matrix_transpone(checker, receiver_ty));
    }

    // Matrix `matmul`: matrix[M, K] × matrix[K, N] → matrix[M, N].
    if matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Matrix)
        && IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Matmul)
    {
        return Some(check_matrix_matmul(checker, receiver_ty, args, span));
    }

    None
}

/// Validate catalog policy and generic arguments before specialized dispatch.
/// A rejection has already visited value arguments where the original gate requires it.
fn validate_intrinsic_method_generics(
    checker: &mut TypeChecker<'_>,
    entry: &MethodIntrinsic,
    explicit_type_args: &mut [TypeId],
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> bool {
    if matches!(
        IntrinsicId::from_canonical_key(entry.faber_name),
        Some(IntrinsicId::Rope)
            | Some(IntrinsicId::Softmax)
            | Some(IntrinsicId::Scatter)
            | Some(IntrinsicId::Attention)
    ) && reject_tensor_policy_args(checker, entry, explicit_type_args, args, span)
    {
        return false;
    }
    // Only a resolved scatter row owns these reduction policy identities. Keep
    // the authored word until admission above, then install its canonical AIR carrier.
    if entry.faber_name == "scatter"
        && let Some(interner) = checker.interner
    {
        for ty in explicit_type_args.iter_mut() {
            if let Type::Param(sym) = checker.types.get(*ty)
                && let Some(word) = radix_types::parse_explicit_policy(interner.resolve(*sym))
                && !interner
                    .lookup(word)
                    .is_some_and(|operand| checker.is_policy_param_symbol(operand))
                && let Some(canonical) = crate::lower::policy_domain::canonical_builtin_policy_word(
                    word,
                    checker.config.locale_pack,
                )
                && let Some(marked) =
                    interner.lookup(&radix_types::spell_explicit_policy(canonical))
            {
                *ty = checker.types.intern(Type::Param(marked));
            }
        }
    }
    if matches!(entry.receiver, IntrinsicReceiver::List)
        && matches!(
            IntrinsicId::from_canonical_key(entry.faber_name),
            Some(
                IntrinsicId::Sort | IntrinsicId::Sorted | IntrinsicId::Argsort | IntrinsicId::TopK
            )
        )
        && reject_sort_policy_args(checker, entry, explicit_type_args, args, span)
    {
        return false;
    }
    if matches!(entry.receiver, IntrinsicReceiver::List)
        && IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Bisect)
        && reject_bisect_policy_args(checker, entry, explicit_type_args, args, span)
    {
        return false;
    }
    // Scatter's value arguments need structural ID checking rather than generic
    // signature assignment, but its explicit argument must still have via sort.
    if entry.faber_name == "scatter"
        && let Some(&ty) = explicit_type_args.first()
    {
        let is_hole = match checker.types.get(ty) {
            Type::Param(symbol) => checker.interner.is_some_and(|interner| {
                radix_types::parse_explicit_policy(interner.resolve(*symbol)) == Some("_")
            }),
            _ => false,
        };
        // No scatter operand or result carries the policy, so this hole cannot
        // acquire a witness from the call signature.
        if is_hole {
            checker
                .invalid_operand_types(radix_diagnostics::DiagnosticId::PolicyHoleUnsolved, span);
            checker.typecheck_call_arg_exprs(args);
            return false;
        }
        let is_policy = match checker.types.get(ty) {
            Type::Param(symbol) => checker.interner.is_some_and(|interner| {
                radix_types::parse_explicit_policy(interner.resolve(*symbol)).is_some()
            }),
            _ => false,
        };
        if !is_policy {
            checker.invalid_operand_types_with_args(
                radix_diagnostics::DiagnosticId::GenericTypeArgSort,
                span,
                &[
                    ("param", "policy".to_owned()),
                    ("expected", "a policy argument".to_owned()),
                ],
            );
            checker.typecheck_call_arg_exprs(args);
            return false;
        }
    }
    if entry.generic.is_empty() && !explicit_type_args.is_empty() {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::IntrinsicMethodTypeArgs,
            span,
        );
        checker.typecheck_call_arg_exprs(args);
        return false;
    }
    if !entry.generic.is_empty()
        && reject_catalog_arity(
            checker,
            entry.generic,
            entry.arg_count,
            entry.missing_generic_issue,
            entry.excess_generic_issue,
            entry.value_arity_issue,
            None,
            explicit_type_args,
            args,
            span,
        )
    {
        return false;
    }
    true
}

/// Check a plain scalar `maximus`/`minimus` call at arithmetic's width join.
///
/// Both operands of an extremum are read, so a wider argument must widen the
/// call instead of being narrowed to the receiver's cell: a checked narrowing
/// would trap on a value the cell cannot hold. The argument is checked against
/// one value slot, so its own width survives (a written literal keeps the
/// receiver's width, matching literal shaping in arithmetic), and the result is
/// the same plain-width join arithmetic uses. `None` means a receiver or row
/// this rule does not own, leaving the ordinary intrinsic check in charge.
// WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
#[allow(clippy::too_many_arguments)]
fn check_plain_scalar_extremum_join(
    checker: &mut TypeChecker<'_>,
    entry: &MethodIntrinsic,
    ctx: &IntrinsicTypeContext,
    payload_ty: TypeId,
    receiver: &HirExpression,
    receiver_ty: TypeId,
    explicit_type_args: &[TypeId],
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> Option<TypeId> {
    if !matches!(entry.receiver, IntrinsicReceiver::Numeric)
        || !matches!(
            IntrinsicId::from_canonical_key(entry.faber_name),
            Some(IntrinsicId::Maximum) | Some(IntrinsicId::Minimum)
        )
        || !matches!(entry.return_kind, IntrinsicReturnKind::SameAsReceiver)
        || args.len() != 1
        || !matches!(
            checker.types.get(payload_ty),
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
                | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
        )
    {
        return None;
    }
    let operand = checker.fresh_infer();
    if super::ops::is_numeric_literal(&args[0].expr) {
        checker.unify_assign_issue(
            operand,
            payload_ty,
            args[0].span,
            radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
        );
    }
    let promoted = IntrinsicTypeContext {
        components: ctx.components,
        receiver_ty: Some(operand),
        expected_ty: ctx.expected_ty,
    };
    check_registered_intrinsic(
        checker,
        entry,
        promoted,
        false,
        false,
        false,
        receiver,
        receiver_ty,
        explicit_type_args,
        args,
        None,
        span,
    );
    let argument_ty = checker.resolve_inferred_type(operand);
    if argument_ty == checker.error_type {
        return Some(checker.error_type);
    }
    if checker.numeric_shape(payload_ty).is_none() || checker.numeric_shape(argument_ty).is_none() {
        // The value slot admitted a non-numeric argument; keep the ordinary
        // argument-slot diagnostic instead of inventing a numeric join.
        checker.unify_assign_issue(
            argument_ty,
            payload_ty,
            args[0].span,
            radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
        );
        return Some(checker.error_type);
    }
    // Bare integer operands already share the plain native carrier. Keep it
    // rather than manufacturing a sized slot for the result of their join.
    if payload_ty == checker.number_type() && argument_ty == payload_ty {
        return Some(payload_ty);
    }
    Some(checker.numeric_arithmetic_bin(payload_ty, argument_ty, span))
}

/// Check `lista<b8>.sectio<magnitudo N>(off)` / `list<b8>.slice<size N>(off)`.
///
/// The receiver must be a byte list, `N` must be a compile-time literal or a
/// forwarded `magnitudo` parameter, and the result is a read-only view of
/// exactly `N` bytes. A runtime `N` is refused rather than boxed into a
/// run-time-sized view; the offset stays a runtime `numerus` and is checked
/// by the failable alternate-exit contract. Both refusals are declared
/// unconditionally by the grammar, so they precede the backend gate that
/// rejects a lowering this target does not provide.
fn check_byte_slice_view(
    checker: &mut TypeChecker<'_>,
    payload_ty: TypeId,
    explicit_type_args: &[TypeId],
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> TypeId {
    let resolved = checker.resolve_inferred_type(payload_ty);
    let byte = match checker.types.get(resolved).clone() {
        Type::Array(element) | Type::BoundedArray { element, .. }
            if matches!(
                checker.types.get(element),
                Type::Bits(radix_types::BitsWidth::B8)
            ) =>
        {
            Some(element)
        }
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => {
            Some(checker.types.bits(radix_types::BitsWidth::B8))
        }
        _ => None,
    };
    let Some(byte) = byte else {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::SliceViewRequiresByteList,
            span,
        );
        checker.typecheck_call_arg_exprs(args);
        return checker.error_type;
    };
    let Some(size_arg) = explicit_type_args.first().copied() else {
        checker.typecheck_call_arg_exprs(args);
        return checker.error_type;
    };
    let Some(size) = checker.explicit_size_witness_index(size_arg) else {
        checker.invalid_operand_types_with_args(
            radix_diagnostics::DiagnosticId::GenericTypeArgSort,
            span,
            &[
                ("param", "N".to_owned()),
                ("expected", "a size argument".to_owned()),
            ],
        );
        checker.typecheck_call_arg_exprs(args);
        return checker.error_type;
    };
    if !matches!(
        checker.types.get_index(size),
        IndexExpr::Literal(_) | IndexExpr::Param(_)
    ) {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::SliceViewSizeNotStatic,
            span,
        );
        checker.typecheck_call_arg_exprs(args);
        return checker.error_type;
    }
    // The receiver and size refusals above are language rules and hold on every
    // target; only a well-formed view is refused for its lowering.
    if checker.config.check_backend
        && checker.config.target != radix_target::Target::HirFhir
        && let Some(id) = View::Bytes.refusal(checker.config.target)
    {
        checker.typecheck_call_arg_exprs(args);
        checker.invalid_operand_types(id, span);
        return checker.error_type;
    }
    let bounded = checker.types.bounded_array(byte, size);
    let view = checker
        .types
        .reference(radix_types::SemanticMutability::Immutable, bounded);
    let number = checker.number_type();
    let params = vec![ParamType {
        ty: number,
        mode: SemanticParamMode::Owned,
        optional: false,
        sponte: false,
    }];
    let result = checker.check_known_method_args(args, params, view, span);
    if !checker.has_local_error_sink() {
        let err = checker.text_type();
        let sig = FuncSig {
            type_params: Vec::new(),
            params: Vec::new(),
            ret: result,
            err: Some(err),
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        };
        checker.reject_failable_call(&sig, span);
    }
    result
}

/// Check an ordinary catalog row after receiver gates and special dispatch.
///
/// `ctx` must describe this row's receiver in the checker arena. Generic rows use
/// signature instantiation; tensor-family rows use structural index-vector checks;
/// remaining rows use known parameter types. `bounded_appende` adds a text error
/// The failure channel of a failable checked-access row: the enclosing function's
/// declared channel when it is the registered built-in family that names this
/// failure (`MapFault` for a keyed map/ledger receiver, else `IndexFault`), so
/// the raise delivers the exact payload-free variant; any other sink keeps `textus`.
fn checked_access_failure_channel(
    checker: &mut TypeChecker<'_>,
    entry: &MethodIntrinsic,
) -> TypeId {
    use super::state::ErrorSink;
    use crate::Type;
    use crate::builtins::faults::FaultFamilyKind;

    // The failable checked-access rows: `apud` reads and the `sectio` window.
    if entry.faber_name.as_bytes() != b"apud" && entry.faber_name.as_bytes() != b"sectio" {
        return checker.text_type();
    }
    let family = if entry.receiver == IntrinsicReceiver::Map {
        FaultFamilyKind::Map
    } else {
        FaultFamilyKind::Index
    };
    if let Some(ErrorSink::Function(channel)) = checker.body.error_sink
        && let Type::Enum(def) = checker.types.get(checker.resolve_inferred_type(channel))
        && def.is_builtin()
        && checker.resolver.get_symbol(*def).is_some_and(|symbol| {
            checker
                .interner
                .is_some_and(|interner| interner.resolve(symbol.name) == family.latin())
        })
    {
        return channel;
    }
    checker.text_type()
}

/// channel for capacity/minimum-length violations, including ranged removals.
///
/// Nongeneric failable rows require an error sink unless the applicable static
/// access proof discharges failure. A proven out-of-range access diagnoses while
/// retaining its value type; generic rows use the infallible binder signature
/// constructed here. Axis markers, generic tensor targets, integer result ranges,
/// and tensor shape relations are checked after the call signature. The returned
/// type remains available after many diagnostics so shape analysis can continue.
// WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
#[allow(clippy::too_many_arguments)]
fn check_registered_intrinsic(
    checker: &mut TypeChecker<'_>,
    entry: &MethodIntrinsic,
    ctx: IntrinsicTypeContext,
    bounded_appende: bool,
    is_rounding_glyph: bool,
    is_power_glyph: bool,
    receiver: &HirExpression,
    receiver_ty: TypeId,
    explicit_type_args: &[TypeId],
    args: &mut [HirCallArg],
    expected: Option<TypeId>,
    span: radix_lexer::Span,
) -> TypeId {
    let params = resolve_param_types(checker, entry, &ctx);
    let ret = resolve_return_type(checker, entry, &ctx, span);
    // Tensor index-vector slots accept integer lists whose values fit i64.
    // Structural checking preserves sized integer elements; ordinary assignment
    // to `lista<numerus>` would reject them or force a different element type.
    let result = if !entry.generic.is_empty() && entry.faber_name != "scatter" {
        // Catalog generics use the shared signature binder. Nongeneric rows
        // retain the specialized paths so receiver-owned shape parameters are
        // not mistaken for call-local variables.
        let type_params = interned_catalog_generics(checker, entry.generic);
        let sig = FuncSig {
            type_params,
            params,
            ret,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        };
        checker.check_instantiated_call(&sig, explicit_type_args, args, span, None)
    } else if matches!(
        entry.receiver,
        radix_intrinsics::IntrinsicReceiver::Tensor
            | radix_intrinsics::IntrinsicReceiver::Sparse
            | radix_intrinsics::IntrinsicReceiver::Matrix
    ) {
        let value_ty =
            check_tensor_method_args(checker, entry, &params, args, ret, receiver_ty, span);
        if entry.failable {
            if IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Slice) {
                // Proven windows need no sink. Even literal invalid windows must
                // reach an active handler rather than become a static index error.
                if !matches!(
                    super::tensor_index::classify_static_tensor_slice(checker, receiver_ty, args),
                    super::tensor_index::StaticIndexRange::InRange { .. }
                ) || checker.has_local_error_sink()
                {
                    let err = checker.text_type();
                    let sig = FuncSig {
                        type_params: Vec::new(),
                        params: Vec::new(),
                        ret: value_ty,
                        err: Some(err),
                        is_async: false,
                        is_generator: false,
                        is_capturing: false,
                        is_pure: false,
                        is_readonly: false,
                        is_static: false,
                    };
                    checker.reject_failable_call(&sig, span);
                }
            } else {
                // A statically in-range access needs no error sink; an out-of-range
                // access is a compile-time error. Only an unknown range requires the
                // normal handler/default/enclosing alternate-exit contract.
                let range = entry
                    .range_checked_arg
                    .and_then(|position| args.get(position))
                    .map(|arg| {
                        let index = arg.expr.clone();
                        let range = super::tensor_index::classify_static_index_range(
                            checker,
                            receiver_ty,
                            &index,
                        );
                        (index, range)
                    });
                match range {
                    Some((
                        _,
                        super::tensor_index::StaticIndexRange::InRange {
                            evidence: super::tensor_index::InRangeEvidence::Literal,
                        },
                    )) => {}
                    Some((
                        _,
                        super::tensor_index::StaticIndexRange::InRange {
                            evidence: super::tensor_index::InRangeEvidence::DeclaredCell,
                        },
                    )) => {
                        // The declared cell proves the read, but an explicitly
                        // written local handler must still receive its error
                        // type: like the list/text rule, the proven call is
                        // counted and rejected so the sink stays typed and the
                        // default is recorded as dead. Without a sink nothing
                        // is needed.
                        if checker.has_local_error_sink() {
                            checker.failable_calls.record_proven_call();
                            let err = checker.text_type();
                            let sig = FuncSig {
                                type_params: Vec::new(),
                                params: Vec::new(),
                                ret: value_ty,
                                err: Some(err),
                                is_async: false,
                                is_generator: false,
                                is_capturing: false,
                                is_pure: false,
                                is_readonly: false,
                                is_static: false,
                            };
                            checker.reject_failable_call(&sig, span);
                            if let Some(id) = checker.active_throw_expr {
                                checker.failable_calls.throw_sites.remove(&id);
                            }
                        }
                    }
                    Some((
                        index,
                        range @ (super::tensor_index::StaticIndexRange::OutOfRange { .. }
                        | super::tensor_index::StaticIndexRange::RangeNotContained {
                            ..
                        }),
                    )) => {
                        super::tensor_index::report_static_index_oob(checker, &index, &range);
                    }
                    _ => {
                        let err = checker.text_type();
                        let sig = FuncSig {
                            type_params: Vec::new(),
                            params: Vec::new(),
                            ret: value_ty,
                            err: Some(err),
                            is_async: false,
                            is_generator: false,
                            is_capturing: false,
                            is_pure: false,
                            is_readonly: false,
                            is_static: false,
                        };
                        checker.reject_failable_call(&sig, span);
                    }
                }
            }
        }
        value_ty
    } else if entry.failable
        && !is_rounding_glyph
        && !(is_power_glyph
            && entry.receiver == IntrinsicReceiver::Numeric
            && IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Power))
    {
        // Bounds/key failure uses a text error channel. A proven list/text read
        // or slice can omit a sink, but an explicitly written local handler must
        // still receive its error type: stronger compiler proofs must not make
        // existing recovery syntax ill-typed.
        // The insert value is the last checked argument. Preserve the source carrier
        // for open-data stores, including optional destinations, so MIR can box or
        // refuse the actual representation. Literals retain contextual typing.
        let errors_before = checker.errors.len();
        let mut value_ty = checker.check_known_method_args(args, params, ret, span);
        if entry.receiver == IntrinsicReceiver::String
            && IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Slice)
            && args.len() == 2
        {
            value_ty = checker.text_range_result_type(
                receiver_ty,
                receiver,
                &args[0].expr,
                &args[1].expr,
                radix_hir::HirRangeKind::Exclusive,
            );
        }
        if entry.receiver == IntrinsicReceiver::List
            && IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Insere)
            && args.len() == 2
            && checker.errors.len() == errors_before
            && ctx.components.inner().is_some_and(|ty| {
                let ty = checker.resolve_inferred_type(ty);
                let payload = checker.types.nullable_inner(ty).unwrap_or(ty);
                matches!(
                    checker.types.get(payload),
                    Type::Primitive(Primitive::Value)
                )
            })
            && matches!(
                args[1].expr.kind,
                HirExpressionKind::Path(_)
                    | HirExpressionKind::Call(..)
                    | HirExpressionKind::MethodCall(..)
                    | HirExpressionKind::Field(..)
                    | HirExpressionKind::Index(..)
                    | HirExpressionKind::Marked { .. }
            )
            && checker.expr_handoff.last_synthesized_expr == Some(args[1].expr.id)
            && let Some(source) = checker.expr_handoff.last_synthesized_type
        {
            let source = checker.resolve_inferred_type(source);
            if ctx.components.inner().is_some_and(|target| {
                checker
                    .types
                    .is_assignable(source, checker.resolve_inferred_type(target))
            }) {
                args[1].expr.ty = Some(source);
            }
        }
        let access_proven = checker.list_text_access_proven(entry, receiver, args);
        if let Some(expr_id) = checker.shape_site.call {
            if access_proven {
                match IntrinsicId::from_canonical_key(entry.faber_name) {
                    Some(IntrinsicId::Slice) => {
                        checker.shape_obligations.proven_slices.insert(expr_id);
                    }
                    Some(IntrinsicId::At) => {
                        checker.shape_obligations.proven_ats.insert(expr_id);
                    }
                    _ => {}
                }
            }
            if checker.is_suffix_slice_call(entry, receiver, args) {
                checker.shape_obligations.suffix_slices.insert(expr_id);
            }
        }
        if !access_proven || checker.has_local_error_sink() {
            if access_proven {
                checker.failable_calls.record_proven_call();
            }
            let err = checked_access_failure_channel(checker, entry);
            let sig = FuncSig {
                type_params: Vec::new(),
                params: Vec::new(),
                ret: value_ty,
                err: Some(err),
                is_async: false,
                is_generator: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
            };
            checker.reject_failable_call(&sig, span);
            if access_proven && let Some(id) = checker.active_throw_expr {
                checker.failable_calls.throw_sites.remove(&id);
            }
        }
        value_ty
    } else if bounded_appende {
        // Capacity/minimum-length violations are recoverable method failures;
        // do not give these calls the infallible unbounded-list signature.
        let err = checker.text_type();
        let sig = FuncSig {
            type_params: Vec::new(),
            params,
            ret,
            err: Some(err),
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        };
        checker.check_instantiated_call(&sig, &[], args, span, None)
    } else if entry.receiver == IntrinsicReceiver::Space {
        let prev = checker.store_state.disallow_checked_point_store;
        checker.store_state.disallow_checked_point_store = true;
        let ty = checker.check_known_method_args(args, params, ret, span);
        checker.store_state.disallow_checked_point_store = prev;
        ty
    } else {
        checker.check_known_method_args(args, params, ret, span)
    };
    // The marker is part of the slot contract, not a property of its numeric
    // value: require it at the declared axis position and reject it elsewhere.
    for (index, arg) in args.iter().enumerate() {
        let declared = entry.axis_arg == Some(index);
        checker.check_axis_marker(arg, declared);
    }
    if entry.faber_name == IntrinsicId::LogSumExp.canonical_key() {
        return check_logsumexp(checker, receiver_ty, args, span);
    }
    if matches!(entry.faber_name, "gather" | "scatter")
        && entry.axis_arg == Some(0)
        && args
            .first()
            .is_some_and(|arg| super::tensor_index::static_number_literal(&arg.expr).is_none())
    {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::IndexedAxisNotConstant,
            args[0].span,
        );
    }
    let result = if matches!(entry.return_kind, IntrinsicReturnKind::GenericType) {
        validate_generic_typus_tensor(
            checker,
            receiver_ty,
            result,
            (explicit_type_args.len() == 1
                && matches!(checker.types.get(explicit_type_args[0]), Type::Infer(_)))
            .then_some(expected),
            span,
        )
    } else {
        result
    };
    let result = if entry.faber_name == radix_intrinsics::IntrinsicId::Permute.canonical_key()
        && result != checker.error_type
    {
        check_permute_axis_correspondence(checker, receiver, receiver_ty, result, span)
    } else {
        result
    };
    if checker.reject_negative_potentia_exponent(entry, receiver_ty, args) {
        return checker.error_type;
    }
    let result = checker.integer_method_range_type(entry, receiver, receiver_ty, args, result);
    if IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Get)
        && !entry.failable
        && !args.is_empty()
    {
        super::tensor_index::reject_static_bounded_index_oob(checker, receiver_ty, &args[0].expr);
    }
    if matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Tensor) {
        super::tensor_index::apply_tensor_intrinsic_shape_constraints(
            checker,
            entry.faber_name,
            receiver,
            receiver_ty,
            result,
            args,
            span,
        );
    }
    result
}

/// Infer the axis-deleted tensor type and leave a checked literal axis for both lowerers.
fn check_logsumexp(
    checker: &mut TypeChecker<'_>,
    receiver: TypeId,
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> TypeId {
    use radix_diagnostics::DiagnosticId;

    let [axis_arg] = args else {
        return checker.error_type;
    };
    if axis_arg.name.is_some() || axis_arg.spread {
        checker.wrong_arity(DiagnosticId::WrongNumberOfArguments, axis_arg.span);
        return checker.error_type;
    }
    let receiver = checker.value_carrier_type(receiver);
    let receiver = checker.value_carrier_type(checker.types.peel_access_marker(receiver).1);
    let Type::Tensor(element, shape) = *checker.types.get(receiver) else {
        return checker.error_type;
    };
    let element = checker.resolve_inferred_type(element);
    if !matches!(
        checker.types.get(element),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
    ) {
        checker.invalid_operand_types(DiagnosticId::LogSumExpRequiresF32, span);
        return checker.error_type;
    }
    let shape = checker.resolve_index(shape);
    let mut dims = match checker.types.get_index(shape) {
        IndexExpr::Tuple(dims) => dims.clone(),
        IndexExpr::Literal(_) => vec![shape],
        _ => {
            checker.invalid_operand_types(DiagnosticId::LogSumExpShapeNotStatic, span);
            return checker.error_type;
        }
    };
    for dim in &mut dims {
        *dim = checker.resolve_index(*dim);
        if !matches!(checker.types.get_index(*dim), IndexExpr::Literal(_)) {
            checker.invalid_operand_types(DiagnosticId::LogSumExpShapeNotStatic, span);
            return checker.error_type;
        }
    }
    let Some(axis) = super::integer_range::const_int_value_resolved(
        &axis_arg.expr,
        &checker.const_values.const_int_values,
    ) else {
        checker.invalid_operand_types(DiagnosticId::AxisReductionNotConstant, axis_arg.span);
        return checker.error_type;
    };
    let Some(axis) = usize::try_from(axis).ok().filter(|&axis| axis < dims.len()) else {
        checker.invalid_operand_types(DiagnosticId::AxisReductionOutOfRange, axis_arg.span);
        return checker.error_type;
    };
    axis_arg.expr.kind = HirExpressionKind::Literal(radix_hir::HirLiteral::Int(axis as u64));
    axis_arg.expr.ty = Some(checker.number_type());
    dims.remove(axis);
    let shape = checker.types.intern_index(IndexExpr::Tuple(dims));
    checker.types.tensor_with_shape(element, shape)
}

/// Check callback replacement with a compiler-supplied match parameter type.
///
/// The closure receives `Primitive::Match` and must return `textus` replacement
/// text; the result need not be a literal. Checks the two value arguments through
/// an owned, synchronous signature and returns `textus` even after argument diagnostics.
/// Also interns the match and text array carriers that MIR lowering looks up through
/// a read-only arena.
fn check_regex_replace_closure(
    checker: &mut TypeChecker<'_>,
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> TypeId {
    let found = checker.types.primitive(Primitive::Match);
    let text = checker.text_type();
    // WHY: MIR lowering runs the closure over `lista<match>` and joins a
    // `lista<textus>` through a read-only type table; intern both carriers
    // here where the form is admitted.
    checker.types.array(found);
    checker.types.array(text);
    let replacer = checker
        .types
        .function(simple_callback_sig(vec![found], text));
    let sig = simple_sig(vec![text, replacer], text);
    checker.check_call_args(&sig, args, span);
    text
}

/// Infer an in-place sort key and require a numeric or text result.
///
/// `inner` is the receiver element; `None` returns `error_type` without a new
/// diagnostic. For an in-place row, the callback's inferred key type is checked
/// after argument typing and its array carrier is interned for lowering; a valid
/// row returns `vacuum`. Retired copy-sort rows instead emit `sorted_key_retired`
/// before key validation and retain an array result for recovery rather than
/// cascading through an unusable result type.
fn check_sort_by_key(
    checker: &mut TypeChecker<'_>,
    entry: &MethodIntrinsic,
    inner: Option<TypeId>,
    explicit_type_args: &[TypeId],
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> TypeId {
    let Some(inner) = inner else {
        return checker.error_type;
    };
    let key = checker.fresh_infer();
    let key_fn = checker
        .types
        .function(simple_callback_sig(vec![inner], key));
    let vacuum = checker.vacuum_type();
    let ret = if matches!(entry.return_kind, IntrinsicReturnKind::Void) {
        vacuum
    } else {
        checker.types.array(inner)
    };
    let sig = FuncSig {
        type_params: interned_catalog_generics(checker, entry.generic),
        params: vec![ParamType {
            ty: key_fn,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let result = checker.check_instantiated_call(&sig, explicit_type_args, args, span, None);
    if !matches!(entry.return_kind, IntrinsicReturnKind::Void) {
        if result == checker.error_type {
            return checker.error_type;
        }
        // Preserve the historical result shape only for error recovery; the
        // diagnostic prevents this retired form from becoming analyzed output.
        checker.invalid_operand_types(radix_diagnostics::DiagnosticId::SortedKeyRetired, span);
        // The result stays the copy's `lista` so the refusal does not cascade.
        return ret;
    }
    if result == checker.error_type {
        return checker.error_type;
    }
    let key = checker.resolve_inferred_type(key);
    if key != checker.error_type && !checker.is_numeric(key) && !checker.is_text(key) {
        checker.invalid_operand_types(radix_diagnostics::DiagnosticId::OrdinaKeyNotOrdered, span);
        return checker.error_type;
    }
    // WHY: MIR lowering carries the keys as a `lista<key>` through a
    // read-only type table; intern the carrier here where it is admitted.
    checker.types.array(key);
    vacuum
}

/// Enforce numeric elements for sparse rows and numeric tensor operations.
///
/// Unaffected rows return `true`. Missing element context returns `false`
/// silently; a present but unsupported element emits the tensor numeric issue.
fn tensor_numeric_element_allowed(
    checker: &mut TypeChecker<'_>,
    entry: &MethodIntrinsic,
    inner: Option<TypeId>,
    span: radix_lexer::Span,
) -> bool {
    let requires_numeric = matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Sparse)
        || (matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Tensor)
            && crate::numeric_width::tensor_method_requires_numeric_element(entry.faber_name))
        || (matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Vector)
            && matches!(
                entry.mir_kind,
                radix_intrinsics::IntrinsicMirKind::RegisterMath(_)
            ));
    if !requires_numeric {
        return true;
    }
    let Some(inner) = inner else {
        return false;
    };
    if checker.is_tensor_numeric_element(inner) {
        return true;
    }
    checker.invalid_operand_types(
        radix_diagnostics::DiagnosticId::TensorArithmeticNumericElementRequired,
        span,
    );
    false
}

/// Enforce float elements for catalog operations marked float-only.
///
/// Covers tensor math rows, the lane-lifted vector and matrix math rows, and
/// the codegen-only scalar-weighted `lerp` composition on tensors, vectors and
/// matrices. Other rows pass unchanged. A
/// missing or non-float element emits the dedicated tensor math issue and
/// returns `false`, without introducing a conversion.
fn tensor_float_element_allowed(
    checker: &mut TypeChecker<'_>,
    entry: &MethodIntrinsic,
    inner: Option<TypeId>,
    span: radix_lexer::Span,
) -> bool {
    let float_only = matches!(
        entry.receiver,
        radix_intrinsics::IntrinsicReceiver::Tensor
            | radix_intrinsics::IntrinsicReceiver::Vector
            | radix_intrinsics::IntrinsicReceiver::Matrix
    ) && matches!(
        entry.mir_kind,
        IntrinsicMirKind::Collection(radix_types::MirCollectionOp::TensorMath(function))
            | IntrinsicMirKind::RegisterMath(function)
            if function.float_only()
    ) || matches!(
        entry.mir_kind,
        IntrinsicMirKind::Collection(
            radix_types::MirCollectionOp::TensorMath2(_)
                | radix_types::MirCollectionOp::TensorLdexp
                | radix_types::MirCollectionOp::TensorFma
        )
    ) || (matches!(
        entry.receiver,
        radix_intrinsics::IntrinsicReceiver::Vector | radix_intrinsics::IntrinsicReceiver::Matrix
    ) && matches!(
        entry.mir_kind,
        IntrinsicMirKind::Collection(
            radix_types::MirCollectionOp::Ldexp | radix_types::MirCollectionOp::Fma
        )
    )) || (matches!(
        entry.receiver,
        radix_intrinsics::IntrinsicReceiver::Tensor
            | radix_intrinsics::IntrinsicReceiver::Vector
            | radix_intrinsics::IntrinsicReceiver::Matrix
    ) && entry.mir_kind == IntrinsicMirKind::CodegenOnly
        && entry.faber_name == "lerp");
    let complex_lifted_abs = matches!(
        entry.receiver,
        radix_intrinsics::IntrinsicReceiver::Tensor
            | radix_intrinsics::IntrinsicReceiver::Vector
            | radix_intrinsics::IntrinsicReceiver::Matrix
    ) && matches!(
        entry.mir_kind,
        IntrinsicMirKind::Collection(radix_types::MirCollectionOp::TensorMath(
            radix_types::MirMathFunction::Abs
        )) | IntrinsicMirKind::RegisterMath(radix_types::MirMathFunction::Abs)
    ) && inner.is_some_and(|inner| {
        let (_, mut payload) = checker.types.peel_access_marker(inner);
        while let Type::Alias(_, next) = checker.types.get(payload) {
            payload = *next;
        }
        matches!(checker.types.get(payload), Type::Complex(_))
    });
    if !float_only && !complex_lifted_abs {
        return true;
    }
    if inner.is_some_and(|inner| checker.is_tensor_float_element(inner)) {
        return true;
    }
    checker.invalid_operand_types(
        radix_diagnostics::DiagnosticId::TensorMathFloatElementRequired,
        span,
    );
    false
}

/// Require numeric elements for matrix catalog rows.
///
/// Non-matrix rows pass. Missing element context fails silently; a nonnumeric
/// matrix element emits the matrix arithmetic issue and returns `false`.
fn matrix_numeric_element_allowed(
    checker: &mut TypeChecker<'_>,
    entry: &MethodIntrinsic,
    inner: Option<TypeId>,
    span: radix_lexer::Span,
) -> bool {
    if !matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Matrix) {
        return true;
    }
    let Some(inner) = inner else {
        return false;
    };
    if checker.is_tensor_numeric_element(inner) {
        return true;
    }
    checker.invalid_operand_types(
        radix_diagnostics::DiagnosticId::MatrixArithmeticNumericElementRequired,
        span,
    );
    false
}

/// Whether `ty` is a fixed signed or unsigned integer carrier (excluding `d64` and `inf`).
fn is_ldexp_integer_scalar(types: &crate::TypeTable, ty: TypeId) -> bool {
    let (_, peeled) = types.peel_access_marker(ty);
    match types.get(peeled) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => true,
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => width.integer_range().is_some(),
        _ => false,
    }
}

/// Type-check `.ldexp(k)` on `Fractus`, `Tensor`, `Vector`, or `Matrix`.
fn check_ldexp_intrinsic(
    checker: &mut TypeChecker<'_>,
    entry: &MethodIntrinsic,
    receiver_ty: TypeId,
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> TypeId {
    if args.len() != 1 {
        checker.wrong_arity(
            radix_diagnostics::DiagnosticId::WrongNumberOfArguments,
            span,
        );
        checker.typecheck_call_arg_exprs(args);
        return checker.error_type;
    }
    let arg_ty = checker.check_expr(&mut args[0].expr);
    let arg_ty = checker.resolve_inferred_type(arg_ty);
    let arg_span = args[0].expr.span;
    if matches!(checker.types.get(arg_ty), Type::Error) {
        return receiver_ty;
    }
    if is_ldexp_integer_scalar(checker.types, arg_ty) {
        return receiver_ty;
    }
    let (_, recv_peeled) = checker.types.peel_access_marker(receiver_ty);
    let (_, arg_peeled) = checker.types.peel_access_marker(arg_ty);
    let matched_shape = match (
        entry.receiver,
        checker.types.get(recv_peeled).clone(),
        checker.types.get(arg_peeled).clone(),
    ) {
        (
            radix_intrinsics::IntrinsicReceiver::Tensor,
            Type::Tensor(_, recv_shape),
            Type::Tensor(arg_elem, arg_shape),
        ) if is_ldexp_integer_scalar(checker.types, arg_elem) => Some((recv_shape, arg_shape)),
        (
            radix_intrinsics::IntrinsicReceiver::Vector,
            Type::Vector(_, recv_w),
            Type::Vector(arg_elem, arg_w),
        ) if is_ldexp_integer_scalar(checker.types, arg_elem) => Some((recv_w, arg_w)),
        (
            radix_intrinsics::IntrinsicReceiver::Matrix,
            Type::Matrix(_, recv_s),
            Type::Matrix(arg_elem, arg_s),
        ) if is_ldexp_integer_scalar(checker.types, arg_elem) => Some((recv_s, arg_s)),
        _ => None,
    };
    if let Some((recv_shape, arg_shape)) = matched_shape {
        if super::tensor_index::unify_tensor_shape_indices(checker, recv_shape, arg_shape, arg_span)
            .is_err()
        {
            return checker.error_type;
        }
        return receiver_ty;
    }
    checker.invalid_operand_types(
        radix_diagnostics::DiagnosticId::LdexpExponentMustBeInteger,
        arg_span,
    );
    checker.error_type
}

/// Type-check `.lerp(b, t)` on `Tensor`, `Vector`, or `Matrix`: `b` must match the receiver's
/// shaped type, while `t` accepts either a scalar of the receiver's float element type (broadcast
/// across every lane) or an equal-shaped aggregate of the same family and element type.
fn check_shaped_lerp_intrinsic(
    checker: &mut TypeChecker<'_>,
    entry: &MethodIntrinsic,
    receiver_ty: TypeId,
    inner: Option<TypeId>,
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> TypeId {
    if args.len() != 2 {
        checker.wrong_arity(
            radix_diagnostics::DiagnosticId::WrongNumberOfArguments,
            span,
        );
        checker.typecheck_call_arg_exprs(args);
        return checker.error_type;
    }
    let Some(recv_elem) = inner else {
        checker.typecheck_call_arg_exprs(args);
        return checker.error_type;
    };
    let b_ty = checker.check_expr_with_expected(&mut args[0].expr, Some(receiver_ty));
    let b_span = args[0].span;
    if !matches!(checker.types.get(b_ty), Type::Error) {
        checker.unify_carrier_assign(
            b_ty,
            receiver_ty,
            b_span,
            radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
        );
    }

    let t_hint = super::ops::operands::is_numeric_literal(&args[1].expr).then_some(recv_elem);
    let t_ty = checker.check_expr_with_expected(&mut args[1].expr, t_hint);
    let t_span = args[1].span;
    let t_resolved = checker.resolve_inferred_type(t_ty);
    if matches!(checker.types.get(t_resolved), Type::Error) {
        return receiver_ty;
    }
    let (_, t_payload) = checker.types.peel_access_marker(t_resolved);
    let shaped_t = matches!(
        checker.types.get(t_payload),
        Type::Tensor(..) | Type::Vector(..) | Type::Matrix(..)
    );
    if shaped_t {
        let same_family = matches!(
            (entry.receiver, checker.types.get(t_payload)),
            (
                radix_intrinsics::IntrinsicReceiver::Tensor,
                Type::Tensor(..)
            ) | (
                radix_intrinsics::IntrinsicReceiver::Vector,
                Type::Vector(..)
            ) | (
                radix_intrinsics::IntrinsicReceiver::Matrix,
                Type::Matrix(..)
            )
        );
        if same_family {
            checker.unify_carrier_assign(
                t_payload,
                receiver_ty,
                t_span,
                radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
            );
        } else {
            checker.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch011,
                t_span,
            );
            return checker.error_type;
        }
    } else {
        checker.unify_carrier_assign(
            t_ty,
            recv_elem,
            t_span,
            radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
        );
    }
    receiver_ty
}

/// Build a synchronous, infallible, monomorphic signature with required owned slots.
///
/// Construct a callback function signature admitting both capture-free and capturing closures.
fn simple_callback_sig(params: Vec<TypeId>, ret: TypeId) -> FuncSig {
    FuncSig {
        is_capturing: true,
        ..simple_sig(params, ret)
    }
}

/// Construct an infallible, capture-free function signature with required owned parameters.
///
/// Empty `params` means zero arguments; no optional, implicit, async, or error channels
/// are added. All supplied type IDs must belong to the checker arena.
fn simple_sig(params: Vec<TypeId>, ret: TypeId) -> FuncSig {
    FuncSig {
        type_params: Vec::new(),
        params: params
            .into_iter()
            .map(|ty| ParamType {
                ty,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            })
            .collect(),
        ret,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }
}

/// Expand each catalog parameter recipe into a required owned semantic slot.
///
/// Preserves catalog order, including an empty parameter list. Type resolution
/// can intern callback, list, or tensor types and allocate fresh inference holes.
fn resolve_param_types(
    checker: &mut TypeChecker<'_>,
    entry: &MethodIntrinsic,
    ctx: &IntrinsicTypeContext,
) -> Vec<ParamType> {
    entry
        .params
        .iter()
        .map(|kind| ParamType {
            ty: resolve_param_kind(checker, *kind, ctx),
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        })
        .collect()
}

/// Interpret one parameter recipe against receiver-derived component types.
///
/// Missing required components produce `error_type` without a diagnostic. `Inner`
/// falls back to the whole receiver for scalar rows. Peer tensors get independent
/// shape holes so later broadcast/contraction constraints, not assignment alone,
/// relate them. Reducer/accumulator recipes are handled by specialized dispatch
/// and return the error sentinel if they reach this resolver.
fn resolve_param_kind(
    checker: &mut TypeChecker<'_>,
    kind: IntrinsicParamKind,
    ctx: &IntrinsicTypeContext,
) -> TypeId {
    match kind {
        IntrinsicParamKind::SpacePoint => {
            let Some(receiver) = ctx.receiver_ty else {
                return checker.error_type;
            };
            let Type::Space(def_id) = checker.types.get(receiver) else {
                return checker.error_type;
            };
            checker.types.point(radix_types::SpaceRef::Named(*def_id))
        }
        IntrinsicParamKind::Inner => ctx
            .components
            .inner()
            .or(ctx.receiver_ty)
            .unwrap_or(checker.error_type),
        IntrinsicParamKind::AtomicElement => ctx.components.inner().unwrap_or(checker.error_type),
        IntrinsicParamKind::Key => ctx.components.key().unwrap_or(checker.error_type),
        IntrinsicParamKind::Value => ctx.components.value().unwrap_or(checker.error_type),
        IntrinsicParamKind::IntIndex => checker.number_type(),
        IntrinsicParamKind::IntArray => {
            let number = checker.number_type();
            checker.types.array(number)
        }
        IntrinsicParamKind::ElementArray => {
            let Some(inner) = ctx.components.inner() else {
                return checker.error_type;
            };
            checker.types.array(inner)
        }
        // The staged indexed signature needs specialized i32/u32 checking before use.
        IntrinsicParamKind::TensorIntegerIds => checker.error_type,
        IntrinsicParamKind::TensorIndexIds => {
            // Gather IDs are rank-one u32 tensors. A fresh extent hole lets the
            // argument supply its own length for the gather result constraint.
            let u32_ty = checker
                .types
                .sized_numeric(crate::Primitive::Int, crate::NumericWidth::U32);
            let extent = checker.fresh_index_hole();
            let shape = checker
                .types
                .intern_index(crate::IndexExpr::Tuple(vec![extent]));
            checker.types.tensor_with_shape(u32_ty, shape)
        }
        IntrinsicParamKind::String | IntrinsicParamKind::StringOrReplacer => checker.text_type(),
        IntrinsicParamKind::SetInner => {
            let Some(inner) = ctx.components.inner() else {
                return checker.error_type;
            };
            checker.types.set(inner)
        }
        IntrinsicParamKind::Predicate => {
            let Some(inner) = ctx.components.inner() else {
                return checker.error_type;
            };
            let bool_ty = checker.bool_type();
            checker
                .types
                .function(simple_callback_sig(vec![inner], bool_ty))
        }
        IntrinsicParamKind::Mapper => {
            let Some(inner) = ctx.components.inner() else {
                return checker.error_type;
            };
            let ret = checker.fresh_infer();
            checker
                .types
                .function(simple_callback_sig(vec![inner], ret))
        }
        IntrinsicParamKind::ReceiverSelf => ctx.receiver_ty.unwrap_or(checker.error_type),
        IntrinsicParamKind::LdexpExponent => checker.number_type(),
        IntrinsicParamKind::TensorPeer => {
            // WHY: broadcast elementwise operands share the receiver's element
            // type (strict) but carry an independent shape hole so the argument
            // shape is not forced equal to the receiver shape. The broadcast
            // merge forms the result shape in `apply_tensor_intrinsic_shape_constraints`.
            let Some(inner) = ctx.components.inner() else {
                return checker.error_type;
            };
            let shape = checker.fresh_index_hole();
            checker.types.tensor_with_shape(inner, shape)
        }
        IntrinsicParamKind::TensorMatmulPeer => {
            // WHY: matmul peer operand shares the receiver's element type (strict)
            // but carries an independent shape hole. The contraction shape policy
            // in `constrain_matmul_result_shape` enforces rank-2 + inner-dim match
            // and produces a concrete [M,N] result shape, not a hole.
            let Some(inner) = ctx.components.inner() else {
                return checker.error_type;
            };
            let shape = checker.fresh_index_hole();
            checker.types.tensor_with_shape(inner, shape)
        }
        IntrinsicParamKind::Reducer | IntrinsicParamKind::Accumulator => checker.error_type,
    }
}

/// Preserve an already nullable element, otherwise intern `Option(inner)`.
///
/// Alias peeling is only a probe: an existing option or a union directly containing
/// `nihil` returns the original `inner` ID, preserving its alias identity. This does
/// not recursively flatten arbitrary union members or resolve inference holes.
/// An optional read must not add another nullable layer: a read over
/// `lista<numerus ∪ nihil>` stays `numerus ∪ nihil`, so one unwrap suffices.
fn optional_of(checker: &mut TypeChecker<'_>, inner: TypeId) -> TypeId {
    let mut peeled = inner;
    while let Type::Alias(_, target) = checker.types.get(peeled) {
        peeled = *target;
    }
    let nihil = checker.types.primitive(Primitive::None);
    let already_optional = match checker.types.get(peeled) {
        Type::Option(_) => true,
        Type::Union(members) => members
            .iter()
            .any(|member| checker.types.equals(*member, nihil)),
        _ => false,
    };
    if already_optional {
        inner
    } else {
        checker.types.option(inner)
    }
}

/// Interpret a result recipe, interning any collection/cursor carriers it needs.
///
/// `ctx` and `entry` must agree on receiver family. Missing required components
/// return `error_type`; unsupported numeric reductions can also emit diagnostics.
/// Shape-changing tensor rows publish fresh holes for `tensor_index` to constrain
/// after argument checking, not final dimensions. Higher-order mapper/reducer rows
/// have separate dispatch and return `error_type` if they reach this resolver.
/// Unwrap a policy/ranged float scalar to its bare float representation.
fn bare_float_scalar(checker: &mut TypeChecker<'_>, ty: TypeId) -> TypeId {
    let resolved = checker.resolve_inferred_type(ty);
    match checker.types.get(resolved) {
        Type::PolicyFloat(_, width) => {
            let width = *width;
            checker.types.sized_numeric(Primitive::Float, width)
        }
        Type::RangedFloat { .. } => checker.types.ranged_float_base_existing(resolved),
        _ => resolved,
    }
}

/// Choose the bare result type for a scalar or shaped rounding glyph or method call.
///
/// For scalar float receivers, unconstrained, `Infer`, and `i64` expectations materialize
/// as `i64`; float or non-`i64` integer expectations preserve the receiver's bare float
/// type (or `d64` for decimal receivers) so `expr_dispatch` can embed or convert without
/// an intermediate `i64` detour.
///
/// For shaped float receivers (`tensor`, `vector`, `matrix`), always return the receiver's
/// shaped bare-float type so the inner `TensorMath`/`RegisterMath` operation stays
/// float-to-float; `wrap_rounding_result` then applies uncommitted whole-number
/// materialization (`ℝ → ℤ` with `ℤ ↪ ℝ`) from the enclosing expectation.
fn resolve_rounding_return_type(
    checker: &mut TypeChecker<'_>,
    receiver_ty: Option<TypeId>,
    expected_ty: Option<TypeId>,
) -> TypeId {
    let Some(recv_ty) = receiver_ty else {
        return checker.number_type();
    };
    let recv_resolved = checker.resolve_inferred_type(recv_ty);
    let (_, recv_payload) = checker.types.peel_access_marker(recv_resolved);
    let recv_payload = checker.peel_nominal_aliases(recv_payload);
    match checker.types.get(recv_payload).clone() {
        Type::Tensor(elem, shape) => {
            let bare = bare_float_scalar(checker, elem);
            return checker.types.intern(Type::Tensor(bare, shape));
        }
        Type::Vector(elem, width) => {
            let bare = bare_float_scalar(checker, elem);
            return checker.types.intern(Type::Vector(bare, width));
        }
        Type::Matrix(elem, shape) => {
            let bare = bare_float_scalar(checker, elem);
            return checker.types.intern(Type::Matrix(bare, shape));
        }
        _ => {}
    }
    if checker.is_decimal_param_type(recv_resolved)
        || matches!(
            checker.types.get(recv_resolved),
            Type::Primitive(Primitive::Decimal)
        )
        || matches!(
            checker.types.get(recv_resolved),
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
        )
    {
        let Some(exp) = expected_ty else {
            return checker.number_type();
        };
        let exp = checker.numeric_expected_type(checker.resolve_inferred_type(exp));
        return match checker.numeric_shape(exp) {
            Some(shape) if shape.is_decimal() => recv_resolved,
            _ => checker.number_type(),
        };
    }
    let recv_bare = bare_float_scalar(checker, recv_resolved);
    let Some(exp) = expected_ty else {
        return checker.number_type();
    };
    let exp = checker.numeric_expected_type(checker.resolve_inferred_type(exp));
    if matches!(
        checker.types.get(exp),
        Type::Infer(_)
            | Type::Primitive(Primitive::Int | Primitive::Signed)
            | Type::SizedNumeric(Primitive::Int, NumericWidth::I64)
    ) {
        checker.number_type()
    } else if checker.numeric_shape(exp).is_some() {
        recv_bare
    } else {
        checker.number_type()
    }
}

fn check_shaped_bool_mask(
    checker: &mut TypeChecker<'_>,
    payload_ty: TypeId,
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> TypeId {
    let resolved = checker.resolve_inferred_type(payload_ty);
    let bool_ty = checker.bool_type();
    let (recv_elem, result_ty) = match checker.types.get(resolved).clone() {
        Type::Tensor(elem, shape) => (elem, checker.types.intern(Type::Tensor(bool_ty, shape))),
        Type::Vector(elem, width) => (elem, checker.types.intern(Type::Vector(bool_ty, width))),
        Type::Matrix(elem, shape) => (elem, checker.types.intern(Type::Matrix(bool_ty, shape))),
        _ => {
            checker.typecheck_call_arg_exprs(args);
            return checker.error_type;
        }
    };
    let [arg] = args else {
        checker.typecheck_call_arg_exprs(args);
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch011,
            span,
        );
        return checker.error_type;
    };
    let hint = super::ops::operands::is_numeric_literal(&arg.expr).then_some(recv_elem);
    let arg_ty = checker.check_expr_with_expected(&mut arg.expr, hint);
    if recv_elem == checker.error_type || arg_ty == checker.error_type {
        return checker.error_type;
    }
    let arg_resolved = checker.resolve_inferred_type(arg_ty);
    let (_, arg_payload) = checker.types.peel_access_marker(arg_resolved);
    let arg_elem = match (
        checker.types.get(resolved).clone(),
        checker.types.get(arg_payload).clone(),
    ) {
        (Type::Tensor(_, l_shape), Type::Tensor(r_elem, r_shape)) => {
            let before = checker.errors.len();
            checker.constrain_index_equal(l_shape, r_shape, span);
            if checker.errors.len() != before {
                return checker.error_type;
            }
            r_elem
        }
        (Type::Vector(_, l_w), Type::Vector(r_elem, r_w)) => {
            let before = checker.errors.len();
            checker.constrain_index_equal(l_w, r_w, span);
            if checker.errors.len() != before {
                return checker.error_type;
            }
            r_elem
        }
        (Type::Matrix(_, l_shape), Type::Matrix(r_elem, r_shape)) => {
            let before = checker.errors.len();
            checker.constrain_index_equal(l_shape, r_shape, span);
            if checker.errors.len() != before {
                return checker.error_type;
            }
            r_elem
        }
        (
            _,
            Type::Tensor(..)
            | Type::Vector(..)
            | Type::Matrix(..)
            | Type::Array(..)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. },
        ) => {
            checker.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch011,
                arg.span,
            );
            return checker.error_type;
        }
        _ => arg_payload,
    };
    let before = checker.errors.len();
    checker.numeric_value_equality_types(recv_elem, arg_elem, span);
    if checker.errors.len() != before {
        return checker.error_type;
    }
    result_ty
}

fn mapping_ordinal_return_type(
    checker: &mut TypeChecker<'_>,
    space: &radix_types::SpaceRef,
) -> TypeId {
    checker
        .types
        .sized_numeric(Primitive::Int, NumericWidth::Inf);
    let mut arena = radix_types::space_expr::SpaceExprArena::default();
    let max = match radix_types::space_mapping::member_count(space, checker.types, &mut arena) {
        Ok(Some(radix_types::space_expr::SpaceMemberCount::Exact(count))) => {
            arena.materialize(count, 65_536).map(|n| {
                n.checked_sub(&radix_types::space_count::SpaceCount::ONE)
                    .unwrap_or(radix_types::space_count::SpaceCount::ZERO)
            })
        }
        _ => None,
    };
    if let Some(max) = max {
        if max.to_u128().is_some_and(|n| n <= i64::MAX as u128) {
            return checker.number_type();
        }
        if let Ok(bits) = u16::try_from(max.bit_len()) {
            let width = if bits == 64 {
                NumericWidth::U64
            } else {
                NumericWidth::UnsignedBits(bits)
            };
            return checker.types.sized_numeric(Primitive::Int, width);
        }
    }
    checker
        .types
        .sized_numeric(Primitive::Int, NumericWidth::Inf)
}

fn space_domain_int_return_type(
    checker: &mut TypeChecker<'_>,
    spec: &radix_types::SpaceDomainSpec,
    faber_name: &str,
    expected_ty: Option<TypeId>,
    span: radix_lexer::Span,
) -> TypeId {
    // A deferred membership count is bounded by capacity, never equal to it
    // by assumption. Its result type must accommodate that bound.
    let exact = if faber_name == "longitudo" {
        spec.cardinality(checker.types)
            .ok()
            .and_then(|c| c.exact().cloned())
    } else {
        spec.capacity(checker.types).ok().flatten()
    };
    // An ordinal is at most capacity minus one, not the capacity itself.
    let exact = if faber_name == "ordinalis" {
        exact.map(|n| {
            n.checked_sub(&radix_types::space_count::SpaceCount::ONE)
                .unwrap_or(radix_types::space_count::SpaceCount::ZERO)
        })
    } else {
        exact
    };
    let count = exact
        .clone()
        .or_else(|| spec.capacity(checker.types).ok().flatten());
    if faber_name != "ordinalis"
        && let Some(exact) = exact
        && let Some(width) = expected_ty.and_then(|ty| checker.plain_int_width(ty))
        && let Some((_, max)) = width.integer_bounds_magnus()
        && exact.to_magnus() > max
    {
        checker.number_literal_out_of_range(span);
    }
    if let Some(count) = count {
        if faber_name == "ordinalis" {
            checker
                .types
                .sized_numeric(Primitive::Int, NumericWidth::Inf);
        }
        if count.to_u128().is_some_and(|n| n <= i64::MAX as u128) {
            return checker.number_type();
        }
        let width = match u16::try_from(count.bit_len()) {
            Ok(64) => NumericWidth::U64,
            Ok(bits) => NumericWidth::UnsignedBits(bits),
            Err(_) => NumericWidth::Inf,
        };
        return checker.types.sized_numeric(Primitive::Int, width);
    }
    checker
        .types
        .sized_numeric(Primitive::Int, NumericWidth::Inf)
}

fn resolve_return_type(
    checker: &mut TypeChecker<'_>,
    entry: &MethodIntrinsic,
    ctx: &IntrinsicTypeContext,
    span: radix_lexer::Span,
) -> TypeId {
    match entry.return_kind {
        IntrinsicReturnKind::Void => checker.vacuum_type(),
        IntrinsicReturnKind::Bool => checker.bool_type(),
        IntrinsicReturnKind::ShapedBoolMask => {
            let bool_ty = checker.bool_type();
            match ctx.receiver_ty.map(|ty| checker.types.get(ty)) {
                Some(Type::Tensor(_, shape)) => {
                    let shape = *shape;
                    checker.types.intern(Type::Tensor(bool_ty, shape))
                }
                Some(Type::Vector(_, width)) => {
                    let width = *width;
                    checker.types.intern(Type::Vector(bool_ty, width))
                }
                Some(Type::Matrix(_, shape)) => {
                    let shape = *shape;
                    checker.types.intern(Type::Matrix(bool_ty, shape))
                }
                _ => checker.error_type,
            }
        }
        IntrinsicReturnKind::Int => {
            if entry.receiver == IntrinsicReceiver::Space
                && entry.faber_name == "ordinalis"
                && let Some(Type::Space(id)) = ctx.receiver_ty.map(|ty| checker.types.get(ty))
                && (checker.types.space_mapping(*id).is_some()
                    || checker.types.space_relation(*id).is_some()
                    || checker
                        .types
                        .space_binder(*id)
                        .is_some_and(|spec| spec.op == radix_syntax::SpaceBinderOp::Product))
            {
                let id = *id;
                return mapping_ordinal_return_type(checker, &radix_types::SpaceRef::Named(id));
            }
            if entry.receiver == IntrinsicReceiver::Point
                && entry.faber_name == "ordinalis"
                && let Some(Type::Point(space_ref)) =
                    ctx.receiver_ty.map(|ty| checker.types.get(ty).clone())
            {
                if radix_types::space_mapping::is_mapping_ref(&space_ref, checker.types)
                    || radix_types::space_mapping::is_direct_relation_ref(&space_ref, checker.types)
                    || radix_types::space_mapping::is_product_binder_ref(&space_ref, checker.types)
                {
                    return mapping_ordinal_return_type(checker, &space_ref);
                }
                if checker
                    .types
                    .resolve_space_binder_spec(&space_ref)
                    .is_some_and(|spec| spec.op == radix_syntax::SpaceBinderOp::Sum)
                {
                    use radix_types::space_mapping::{MappingNumericError, numeric_count};
                    let count = match numeric_count(&space_ref, checker.types) {
                        Ok(count) => count,
                        Err(reason) => {
                            let diagnostic = match reason {
                                MappingNumericError::BudgetExceeded => {
                                    radix_diagnostics::DiagnosticId::SpaceCountBudgetExceeded
                                }
                                MappingNumericError::Unresolved => {
                                    radix_diagnostics::DiagnosticId::SpaceCountUnresolved
                                }
                                MappingNumericError::DeferredPredicate => {
                                    radix_diagnostics::DiagnosticId::SpaceCountPredicateDeferred
                                }
                            };
                            checker.error_id(SemanticErrorKind::TypeMismatch, diagnostic, span);
                            return checker.error_type;
                        }
                    };
                    if count.to_u128().is_some_and(|n| n <= i64::MAX as u128) {
                        return checker.number_type();
                    }
                    let width = match u16::try_from(count.bit_len()) {
                        Ok(64) => NumericWidth::U64,
                        Ok(bits) => NumericWidth::UnsignedBits(bits),
                        Err(_) => NumericWidth::Inf,
                    };
                    return checker.types.sized_numeric(Primitive::Int, width);
                }
                if let Ok(Some(spec)) = checker.types.resolve_space_ref_domain(&space_ref) {
                    return space_domain_int_return_type(
                        checker,
                        &spec,
                        entry.faber_name,
                        ctx.expected_ty,
                        span,
                    );
                }
                return checker
                    .types
                    .sized_numeric(Primitive::Int, NumericWidth::Inf);
            }
            if entry.receiver == IntrinsicReceiver::Space
                && matches!(entry.faber_name, "capacitas" | "longitudo" | "ordinalis")
                && let Some(Type::Space(id)) = ctx.receiver_ty.map(|ty| checker.types.get(ty))
                && (checker.types.space_mapping(*id).is_some()
                    || checker.types.space_relation(*id).is_some()
                    || (matches!(entry.faber_name, "longitudo" | "ordinalis")
                        && checker.types.space_binder(*id).is_some()))
            {
                let id = *id;
                use radix_types::space_mapping::{MappingNumericError, numeric_count};
                let count = match numeric_count(&radix_types::SpaceRef::Named(id), checker.types) {
                    Ok(count) => count,
                    Err(reason) => {
                        let diagnostic = match reason {
                            MappingNumericError::BudgetExceeded => {
                                radix_diagnostics::DiagnosticId::SpaceCountBudgetExceeded
                            }
                            MappingNumericError::Unresolved => {
                                radix_diagnostics::DiagnosticId::SpaceCountUnresolved
                            }
                            MappingNumericError::DeferredPredicate => {
                                radix_diagnostics::DiagnosticId::SpaceCountPredicateDeferred
                            }
                        };
                        checker.error_id(SemanticErrorKind::TypeMismatch, diagnostic, span);
                        return checker.error_type;
                    }
                };
                if let Some(width) = ctx.expected_ty.and_then(|ty| checker.plain_int_width(ty))
                    && let Some((_, max)) = width.integer_bounds_magnus()
                    && count.to_magnus() > max
                {
                    checker.number_literal_out_of_range(span);
                }
                if count.to_u128().is_some_and(|n| n <= i64::MAX as u128) {
                    return checker.number_type();
                }
                let width = match u16::try_from(count.bit_len()) {
                    Ok(64) => NumericWidth::U64,
                    Ok(bits) => NumericWidth::UnsignedBits(bits),
                    Err(_) => NumericWidth::Inf,
                };
                return checker.types.sized_numeric(Primitive::Int, width);
            }
            if entry.receiver == IntrinsicReceiver::Point
                && entry.faber_name == "ordinalis"
                && ctx
                    .receiver_ty
                    .is_some_and(|ty| checker.is_point_param_type(ty))
            {
                return checker
                    .types
                    .sized_numeric(Primitive::Int, NumericWidth::Inf);
            }
            if entry.receiver == IntrinsicReceiver::Space
                && matches!(entry.faber_name, "capacitas" | "longitudo" | "ordinalis")
                && let Some(Type::Space(def_id)) = ctx.receiver_ty.map(|ty| checker.types.get(ty))
                && checker.is_space_param_def(*def_id)
            {
                return checker
                    .types
                    .sized_numeric(Primitive::Int, NumericWidth::Inf);
            }
            if entry.receiver == IntrinsicReceiver::Space
                && matches!(entry.faber_name, "capacitas" | "longitudo" | "ordinalis")
                && let Some(Type::Space(def_id)) = ctx.receiver_ty.map(|ty| checker.types.get(ty))
                && let Some(spec) = checker.types.space_domain(*def_id).cloned()
            {
                return space_domain_int_return_type(
                    checker,
                    &spec,
                    entry.faber_name,
                    ctx.expected_ty,
                    span,
                );
            }
            checker.number_type()
        }
        IntrinsicReturnKind::IntFromFloat => {
            resolve_rounding_return_type(checker, ctx.receiver_ty, ctx.expected_ty)
        }
        IntrinsicReturnKind::String => checker.text_type(),
        IntrinsicReturnKind::StringOne => checker.string_one_type(),
        IntrinsicReturnKind::OptionStringOne => {
            let ch = checker.string_one_type();
            checker.types.option(ch)
        }
        IntrinsicReturnKind::AsciiOne => checker.ascii_one_type(),
        IntrinsicReturnKind::OptionAsciiOne => {
            let ch = checker.ascii_one_type();
            checker.types.option(ch)
        }
        IntrinsicReturnKind::NumericInner | IntrinsicReturnKind::NumericSum => {
            let Some(inner) = ctx.components.inner() else {
                return checker.error_type;
            };
            // A tensor sum over complex cells is still a numeric sum: the dense
            // bridge sums its component pair and re-rounds to the declared
            // component format. A flat list keeps numeric-only elements.
            let complex_tensor_sum = matches!(entry.return_kind, IntrinsicReturnKind::NumericSum)
                && matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Tensor)
                && checker.complex_component_of(inner).is_some();
            if !checker.is_numeric(inner) && !complex_tensor_sum && !checker.is_rational_type(inner)
            {
                checker.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::NumericListElementsRequired,
                    span,
                );
                return checker.error_type;
            }
            if matches!(entry.return_kind, IntrinsicReturnKind::NumericSum) {
                return checker.sum_result_type(inner);
            }
            inner
        }
        IntrinsicReturnKind::OptionInner => {
            let Some(inner) = ctx.components.inner() else {
                return checker.error_type;
            };
            // A list whose length range starts at one or more is never empty:
            // `primus` / `ultimus` / `decapita` / `detrahe` return `T`, not
            // `T ∪ none` (the removals report a violated minimum on `⇥`).
            let non_empty = (entry.reads_list_end()
                && ctx
                    .receiver_ty
                    .is_some_and(|ty| matches!(checker.types.get(ty), Type::RangedArray { .. })))
                || (matches!(entry.mir_kind, IntrinsicMirKind::Collection(radix_types::MirCollectionOp::TensorMax | radix_types::MirCollectionOp::TensorMin))
                    && ctx.receiver_ty.is_some_and(|ty| match checker.types.get(ty) {
                        Type::Tensor(_, shape) => match checker.types.get_index(*shape) {
                            IndexExpr::Tuple(dims) => dims.iter().all(|dim| matches!(checker.types.get_index(*dim), IndexExpr::Literal(n) if *n > 0)),
                            _ => false,
                        },
                        _ => false,
                    }));
            if non_empty {
                return inner;
            }
            optional_of(checker, inner)
        }
        IntrinsicReturnKind::OptionTextIndex => {
            let number = checker.number_type();
            checker.types.option(number)
        }
        IntrinsicReturnKind::OptionInt => {
            // An empty source has no extremum index. Encode absence as an
            // option so coalescing uses ordinary nullable typing, not a sentinel
            // index that might be mistaken for a valid position.
            let Some(inner) = ctx.components.inner() else {
                return checker.error_type;
            };
            if !checker.is_numeric(inner) && !checker.is_rational_type(inner) {
                checker.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::NumericListElementsRequired,
                    span,
                );
                return checker.error_type;
            }
            let number = checker.number_type();
            checker.types.option(number)
        }
        IntrinsicReturnKind::Value => ctx.components.value().unwrap_or(checker.error_type),
        IntrinsicReturnKind::OptionValue => {
            let Some(value) = ctx.components.value() else {
                return checker.error_type;
            };
            optional_of(checker, value)
        }
        IntrinsicReturnKind::ArrayInner => {
            if matches!(
                entry.receiver,
                radix_intrinsics::IntrinsicReceiver::Tensor
                    | radix_intrinsics::IntrinsicReceiver::Sparse
                    | radix_intrinsics::IntrinsicReceiver::Space
                    | radix_intrinsics::IntrinsicReceiver::Point
            ) && matches!(
                IntrinsicId::from_canonical_key(entry.faber_name),
                Some(IntrinsicId::Shape | IntrinsicId::Indices)
            ) {
                // A known rank fixes the shape list's capacity even when the
                // dimension values are runtime data. A whole-shape parameter or
                // unresolved rank must keep the unbounded list result.
                let number = checker.number_type();
                let rank = ctx.receiver_ty.and_then(|receiver| {
                    let ty = checker.types.get(receiver).clone();
                    match ty {
                        Type::Tensor(_, shape) | Type::Sparse(_, shape) => {
                            let shape = checker.resolve_index(shape);
                            static_shape_rank(checker.types, shape)
                        }
                        Type::Space(def_id) => checker
                            .types
                            .space_domain(def_id)
                            .map(|domain| domain.axes.len())
                            .or_else(|| {
                                checker
                                    .types
                                    .space_dependent_domain(def_id)
                                    .map(|dep| dep.axes.len())
                            })
                            .or_else(|| {
                                checker.types.space_family(def_id).and_then(|fam| {
                                    fam.dependent_domain.as_ref().map(|d| d.axes.len()).or_else(
                                        || fam.constant_domain.as_ref().map(|d| d.axes.len()),
                                    )
                                })
                            }),
                        Type::Point(space_ref) => checker
                            .types
                            .resolve_space_ref_domain(&space_ref)
                            .ok()
                            .flatten()
                            .map(|domain| domain.axes.len()),
                        _ => None,
                    }
                });
                let Some(rank) = rank else {
                    return checker.types.array(number);
                };
                let capacity = checker.types.intern_index(IndexExpr::Literal(rank as u64));
                return checker.types.bounded_array(number, capacity);
            }
            let Some(inner) = ctx.components.inner() else {
                return checker.error_type;
            };
            checker.types.array(inner)
        }
        IntrinsicReturnKind::ArrayInt => {
            let number = checker.number_type();
            checker.types.array(number)
        }
        IntrinsicReturnKind::TopKPair => {
            let Some(inner) = ctx.components.inner() else {
                return checker.error_type;
            };
            let values = checker.types.array(inner);
            let number = checker.number_type();
            let indices = checker.types.array(number);
            checker.types.intern(Type::Tuple(vec![values, indices]))
        }
        IntrinsicReturnKind::RelationPairs => {
            let Some(Type::Point(space_ref)) =
                ctx.receiver_ty.map(|ty| checker.types.get(ty).clone())
            else {
                return checker.error_type;
            };
            let Some((left_sym, right_sym)) = checker
                .interner
                .and_then(|interner| Some((interner.lookup("left")?, interner.lookup("right")?)))
            else {
                return checker.error_type;
            };
            let Ok(Some(operands)) =
                radix_types::space_mapping::relation_operands(&space_ref, checker.types)
            else {
                return checker.error_type;
            };
            let left_pt = checker.types.intern(Type::Point(operands.left));
            let right_pt = checker.types.intern(Type::Point(operands.right));
            let mut fields = handroll::FxHashMap::default();
            fields.insert(left_sym, left_pt);
            fields.insert(right_sym, right_pt);
            let pair_ty = checker.types.intern(Type::Record(fields));
            let _ = checker.types.primitive(Primitive::Bool);
            let _ = checker.types.primitive(Primitive::Int);
            let _ = checker.types.primitive(Primitive::Void);
            let _ = checker
                .types
                .sized_numeric(Primitive::Int, NumericWidth::Inf);
            checker.types.array(pair_ty)
        }
        // WHY: `check_relation_or_mapping_fiber` intercepts fiber calls before recipe resolution.
        IntrinsicReturnKind::RelationFiber | IntrinsicReturnKind::TensorTopkPair => {
            checker.error_type
        }
        IntrinsicReturnKind::SinCosPair => {
            let Some(receiver) = ctx.receiver_ty else {
                return checker.error_type;
            };
            checker.types.intern(Type::Tuple(vec![receiver, receiver]))
        }
        IntrinsicReturnKind::ArrayKey => {
            let Some(key) = ctx.components.key() else {
                return checker.error_type;
            };
            checker.types.array(key)
        }
        IntrinsicReturnKind::ArrayValue => {
            let Some(value) = ctx.components.value() else {
                return checker.error_type;
            };
            checker.types.array(value)
        }
        IntrinsicReturnKind::SetInner => {
            let Some(inner) = ctx.components.inner() else {
                return checker.error_type;
            };
            checker.types.set(inner)
        }
        IntrinsicReturnKind::SameWidthUnsigned => {
            let Some(receiver) = ctx.receiver_ty else {
                return checker.error_type;
            };
            let Some(result) = radix_intrinsics::same_width_unsigned(checker.types.get(receiver))
            else {
                return checker.error_type;
            };
            checker.types.intern(result)
        }
        IntrinsicReturnKind::SameAsReceiver => {
            if matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Tensor)
                && super::tensor_index::tensor_intrinsic_changes_shape(entry.faber_name)
            {
                let Some(inner) = ctx.components.inner() else {
                    return checker.error_type;
                };
                return super::tensor_index::tensor_with_fresh_shape(checker, inner);
            }
            let Some(receiver_ty) = ctx.receiver_ty else {
                return checker.error_type;
            };
            // A policy-float cell reads as an ordinary float: method math is a
            // value computation, not a store, so a trapping receiver yields the
            // bare width and the destination decides the policy — the same
            // result selection arithmetic over the cell already uses.
            if let Type::PolicyFloat(policy, width) = *checker.types.get(receiver_ty)
                && policy == radix_types::FloatPolicy::Trapping
            {
                return checker.bare_float_type(width);
            }
            // A saturating integer cell reads as an exact integer: method math
            // computes in the 64-bit exact carrier and the store applies
            // saturation, matching binary arithmetic on the cell.
            if let Type::SaturatingWord(width) = *checker.types.get(receiver_ty) {
                return if width == radix_types::NumericWidth::U64 {
                    checker
                        .types
                        .sized_numeric(Primitive::Int, radix_types::NumericWidth::U64)
                } else {
                    checker.number_type()
                };
            }
            receiver_ty
        }
        IntrinsicReturnKind::OptionReceiver => {
            let Some(receiver_ty) = ctx.receiver_ty else {
                return checker.error_type;
            };
            checker.types.option(receiver_ty)
        }
        IntrinsicReturnKind::FloatFromElement => {
            // Mean uses a float result to avoid integer division. The shared
            // width helper selects its carrier; unsupported widths need a
            // diagnostic rather than a guessed floating-point type.
            let Some(inner) = ctx.components.inner() else {
                return checker.error_type;
            };
            if let Some(width) = crate::numeric_width::tensor_media_width(checker.types, inner) {
                checker.types.sized_numeric(Primitive::Float, width)
            } else if matches!(
                checker.types.get(checker.resolve_inferred_type(inner)),
                Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
            ) {
                // Decimal elements have a dedicated refusal so the diagnostic
                // identifies the unsupported mean carrier, not generic arithmetic.
                checker.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::TensorMeanDecimalRejected,
                    span,
                );
                checker.error_type
            } else {
                checker.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::TensorArithmeticNumericElementRequired,
                    span,
                );
                checker.error_type
            }
        }
        IntrinsicReturnKind::StringArray => {
            let text = checker.text_type();
            checker.types.array(text)
        }
        IntrinsicReturnKind::MatchArray => {
            let found = checker.types.primitive(Primitive::Match);
            checker.types.array(found)
        }
        IntrinsicReturnKind::OptionMatch => {
            let found = checker.types.primitive(Primitive::Match);
            checker.types.option(found)
        }
        IntrinsicReturnKind::OptionString => {
            let text = checker.text_type();
            checker.types.option(text)
        }
        IntrinsicReturnKind::CursorStringOne => {
            let element = checker.string_one_type();
            checker.types.cursor(element)
        }
        IntrinsicReturnKind::CursorAsciiOne => {
            let element = checker.ascii_one_type();
            checker.types.cursor(element)
        }
        IntrinsicReturnKind::TextBytesView => {
            let byte = checker.types.bits(radix_types::BitsWidth::B8);
            let bytes = checker.types.array(byte);
            checker
                .types
                .reference(radix_types::SemanticMutability::Immutable, bytes)
        }
        IntrinsicReturnKind::Inner => {
            let Some(inner) = ctx.components.inner() else {
                return checker.error_type;
            };
            // WHY: sparsa `accipe` returns the element type directly (zero for
            // absent entries), unlike tensor `accipe` which returns `T ∪ nihil`.
            inner
        }
        IntrinsicReturnKind::DenseFromSparse => {
            // `sparsa.densata()` materializes to `tensor<T, Figura>` with the
            // same element type and shape as the receiver sparsa.
            if let Some(ty) = ctx.receiver_ty.and_then(|rt| {
                let resolved = checker.resolve_inferred_type(rt);
                match checker.types.get(resolved) {
                    Type::Sparse(inner, shape) => {
                        Some(checker.types.tensor_with_shape(*inner, *shape))
                    }
                    _ => None,
                }
            }) {
                ty
            } else {
                checker.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::DensataRequiresSparsaReceiver,
                    span,
                );
                checker.error_type
            }
        }
        IntrinsicReturnKind::GatherShape => {
            // The result keeps the receiver element but needs dimensions derived
            // from the gather arguments. Do not reuse the receiver's shape here;
            // tensor_index constrains the fresh result hole after argument checks.
            let Some(inner) = ctx.components.inner() else {
                return checker.error_type;
            };
            super::tensor_index::tensor_with_fresh_shape(checker, inner)
        }
        IntrinsicReturnKind::MapperArray
        | IntrinsicReturnKind::MapperSet
        | IntrinsicReturnKind::ReducerInfer
        | IntrinsicReturnKind::ReducerArray => checker.error_type,
        IntrinsicReturnKind::GenericType => {
            let Some(name) = entry
                .generic
                .first()
                .and_then(|param| interned_catalog_name(checker, param.name))
            else {
                return checker.error_type;
            };
            checker.types.intern(Type::Param(name))
        }
    }
}

impl TypeChecker<'_> {
    /// How a receiver and target element count are proven equal symbolically.
    ///
    /// `Static` is identical normalized terms. `Fact` is a dominating `si` guard
    /// or `adfirma` assertion establishing the product equality on this edge.
    /// Equal terms need no fact; a fact can never equate a zero coefficient.
    pub(super) fn count_proof(
        &self,
        recv_count: &CountTerm,
        target_count: &CountTerm,
    ) -> Option<CountProof> {
        if recv_count == target_count {
            return Some(CountProof::Static);
        }
        self.flow
            .range_flow
            .proves_equal_counts(recv_count, target_count)
            .then_some(CountProof::Fact)
    }
}

/// Reject a target permutation whose moving axes cannot be matched uniquely (E1914).
///
/// Identity is the size-parameter symbol; static extents fall back when the
/// parameter identity is absent. Only the resolver's `Ambiguous` outcome is
/// diagnosed here; rank/type/count failures belong to the generic validation.
fn check_permute_axis_correspondence(
    checker: &mut TypeChecker<'_>,
    receiver: &HirExpression,
    receiver_ty: TypeId,
    result: TypeId,
    span: radix_lexer::Span,
) -> TypeId {
    use crate::axis_correspondence::{AxisPermutationError, resolve_tensor_axis_correspondence};
    let size_of = |index: crate::IndexId| -> Option<radix_hir::DefId> {
        match checker.types.get_index(index) {
            IndexExpr::Param(name) => Some(radix_hir::DefId(name.0)),
            _ => None,
        }
    };
    let resolved =
        resolve_tensor_axis_correspondence(receiver_ty, result, checker.types, size_of, size_of);
    match resolved {
        Ok(map) => {
            // Publish the pre-specialization map for both lowerers. A rank AIR cannot
            // carry is left unpublished, so AIR lowering fails closed instead of guessing.
            if let Ok(map) = map
                .as_slice()
                .iter()
                .map(|&axis| u8::try_from(axis))
                .collect::<Result<Vec<_>, _>>()
            {
                checker.types.tensor_permutations.insert(receiver.id.0, map);
            }
        }
        Err(AxisPermutationError::Ambiguous { extent }) => {
            // Static-extent collisions supply `{extent}`; size-identity collisions
            // leave the optional pack fragment out rather than rendering `unknown`.
            match extent {
                Some(extent) => checker.error_id_with_args(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::TensorPermuteDuplicateExtentAmbiguous,
                    span,
                    &[("extent", extent)],
                ),
                None => checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::TensorPermuteDuplicateExtentAmbiguous,
                    span,
                ),
            }
            return checker.error_type;
        }
        Err(_) => {}
    }
    result
}

/// Validate a generic tensor target and return its normalized tensor type.
///
/// `result` and `receiver_ty` must belong to the checker's arena. `result` must
/// resolve to a tensor with statically evaluable natural dimensions fitting i64,
/// or to a symbolic reshape with identical normalized nonzero count terms;
/// otherwise emits a diagnostic and returns `error_type`. When
/// `receiver_ty` resolves directly to a tensor, its element must equal the target
/// element. Complete shapes with unequal representable counts are diagnosed;
/// symbolic count terms must match, while unknown runtime shapes retain their
/// existing runtime obligation.
///
/// Namespace constructors pass a non-tensor dummy receiver to skip receiver
/// checks. Success interns the target's element/shape carrier. Runtime-shaped
/// receivers with a concrete target retain their existing reshape obligation.
pub(super) fn validate_generic_typus_tensor(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    result: TypeId,
    hole_expected: Option<Option<TypeId>>,
    span: radix_lexer::Span,
) -> TypeId {
    let mut resolved = checker.resolve_inferred_type(result);
    if matches!(checker.types.get(resolved), Type::Infer(_))
        && let Some(expected) = hole_expected
    {
        let expected = expected.map(|ty| checker.resolve_inferred_type(ty));
        match expected.filter(|ty| is_tensor_type(*ty, checker.types)) {
            Some(ty) => resolved = ty,
            None => {
                checker.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::TensorFormataHoleRequiresExpectedType,
                    span,
                );
                return checker.error_type;
            }
        }
    }
    if !is_tensor_type(resolved, checker.types) {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorTypeArgIncomplete,
            span,
        );
        return checker.error_type;
    }
    let Some(complete) = complete_tensor_type(resolved, checker.types) else {
        let recv = checker.resolve_inferred_type(receiver_ty);
        if let (Type::Tensor(target_elem, target_shape), Type::Tensor(recv_elem, recv_shape)) = (
            normalized_type(resolved, checker.types),
            normalized_type(recv, checker.types),
        ) {
            let (target_elem, target_shape, recv_elem, recv_shape) =
                (*target_elem, *target_shape, *recv_elem, *recv_shape);
            if !checker.types.equals(recv_elem, target_elem) {
                checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::TensorFormataElementTypeMismatch,
                    span,
                );
                return checker.error_type;
            }
            if let Some(target_count) = count_term(target_shape, checker.types) {
                let recv_count = count_term(recv_shape, checker.types);
                // A zero product loses its symbolic factors during normalization; it
                // cannot establish that every target extent has a runtime witness.
                if target_count.coefficient != 0
                    && i64::try_from(target_count.coefficient).is_ok()
                    && recv_count
                        .as_ref()
                        .is_some_and(|recv| checker.count_proof(recv, &target_count).is_some())
                {
                    return checker.types.tensor_with_shape(target_elem, target_shape);
                }
                checker.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::TensorFormataUnprovenSymbolicReshape,
                    span,
                );
                return checker.error_type;
            }
        }
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorTypeArgIncomplete,
            span,
        );
        return checker.error_type;
    };
    let recv = checker.resolve_inferred_type(receiver_ty);
    if let Type::Tensor(elem, _) = normalized_type(recv, checker.types)
        && !checker.types.equals(*elem, complete.elem)
    {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::TensorFormataElementTypeMismatch,
            span,
        );
        return checker.error_type;
    }
    // Only representable static counts can be compared here. Dynamic receiver
    // extents retain a runtime reshape obligation instead of a guessed count.
    if let Some(receiver_complete) = complete_tensor_type(recv, checker.types)
        && let Some(receiver_count) = tensor_element_count(&receiver_complete.dims)
        && let Some(target_count) = tensor_element_count(&complete.dims)
        && receiver_count != target_count
    {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::TensorFormataElementCountMismatch,
            span,
        );
        return checker.error_type;
    }
    // A declared symbolic receiver needs a count proof even when the target is literal.
    // Runtime/unknown receivers retain the existing runtime reshape obligation.
    if complete_tensor_type(recv, checker.types).is_none()
        && let Type::Tensor(_, recv_shape) = normalized_type(recv, checker.types)
        && let (Some(recv_count), Some(target_count)) = (
            count_term(*recv_shape, checker.types),
            count_term(complete.shape, checker.types),
        )
        && checker.count_proof(&recv_count, &target_count).is_none()
    {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorFormataUnprovenSymbolicReshape,
            span,
        );
        return checker.error_type;
    }
    checker
        .types
        .tensor_with_shape(complete.elem, complete.shape)
}

/// Multiply the expected nonnegative static dimensions with checked i64 arithmetic.
///
/// An empty shape has product one. Overflow or a negative final product returns
/// `None`, so the caller skips the static count comparison. This helper does not
/// independently validate each extent; dimensions come from complete tensor types.
fn tensor_element_count(dims: &[i64]) -> Option<i64> {
    dims.iter()
        .try_fold(1_i64, |count, dim| count.checked_mul(*dim))
        .filter(|count| *count >= 0)
}

/// Check matrix application as `matrix[R,C]` times `vector[C]`, yielding `vector[R]`.
///
/// The element type is preserved. When both axes are literal u8 values, either
/// exceeding four diagnoses the CPU register subset limit. Other shapes must
/// expose a two-term tuple; its raw column/row terms become peer/result widths
/// without that limit check. Wrong arity or unusable shape returns `error_type`;
/// peer mismatches retain the result vector after a diagnostic. A non-matrix
/// receiver fails silently.
fn check_matrix_applica(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> TypeId {
    let resolved = checker.value_carrier_type(receiver_ty);
    let &Type::Matrix(element_ty, shape) = checker.types.get(resolved) else {
        return checker.error_type;
    };
    let (peer_width, result_width) = if let Some((rows, columns)) =
        crate::literal_matrix_shape(shape, checker.types)
    {
        if rows > 4 || columns > 4 {
            checker.invalid_operand_types(
                radix_diagnostics::DiagnosticId::MatrixMaterializeUnsupported,
                span,
            );
            return checker.error_type;
        }
        (
            checker
                .types
                .intern_index(crate::IndexExpr::Literal(u64::from(columns))),
            checker
                .types
                .intern_index(crate::IndexExpr::Literal(u64::from(rows))),
        )
    } else {
        // Keep raw terms when the literal-u8 probe fails, so symbolic row and
        // column parameters survive in the peer/result widths. This fallback
        // does not independently distinguish symbolic terms from larger literals.
        let Some((rows, columns)) = super::tensor_index::matrix_shape_dims(checker, shape) else {
            checker.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticMatrixShapeTwoDim010,
                span,
            );
            return checker.error_type;
        };
        (columns, rows)
    };
    if args.len() != 1 {
        checker.wrong_arity(
            radix_diagnostics::DiagnosticId::WrongNumberOfArguments,
            span,
        );
        return checker.error_type;
    }
    let peer_ty = checker.types.vector_with_width(element_ty, peer_width);
    let arg_ty = checker.check_expr_with_expected(&mut args[0].expr, Some(peer_ty));
    checker.unify_assign_issue(
        arg_ty,
        peer_ty,
        args[0].span,
        radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
    );
    checker.types.vector_with_width(element_ty, result_width)
}

/// Return a matrix with row and column terms swapped, preserving the element.
///
/// The caller's catalog lookup owns the zero-argument contract. A shape that
/// does not expose a two-term tuple is returned unchanged for later resolution;
/// a non-matrix receiver returns `error_type`. Neither case emits a diagnostic.
fn check_matrix_transpone(checker: &mut TypeChecker<'_>, receiver_ty: TypeId) -> TypeId {
    let resolved = checker.value_carrier_type(receiver_ty);
    let &Type::Matrix(element_ty, shape) = checker.types.get(resolved) else {
        return checker.error_type;
    };
    let Some((rows, columns)) = super::tensor_index::matrix_shape_dims(checker, shape) else {
        return resolved;
    };
    let shape = checker
        .types
        .intern_index(crate::IndexExpr::Tuple(vec![columns, rows]));
    checker.types.matrix_with_shape(element_ty, shape)
}

/// Check `matrix.matmul(other)` (`[M, K] ⋅ [K, N] → [M, N]`) with an independent
/// peer shape hole and contraction shape constraints.
fn check_matrix_matmul(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> TypeId {
    if args.len() != 1 {
        checker.wrong_arity(
            radix_diagnostics::DiagnosticId::WrongNumberOfArguments,
            span,
        );
        return checker.error_type;
    }
    let resolved = checker.value_carrier_type(receiver_ty);
    let &Type::Matrix(element_ty, _) = checker.types.get(resolved) else {
        return checker.error_type;
    };
    let peer_shape = checker.fresh_index_hole();
    let peer_ty = checker.types.matrix_with_shape(element_ty, peer_shape);
    let arg_ty = checker.check_expr_with_expected(&mut args[0].expr, Some(peer_ty));
    checker.unify_assign_issue(
        arg_ty,
        peer_ty,
        args[0].span,
        radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
    );
    let result_shape = checker.fresh_index_hole();
    let ret_ty = checker.types.matrix_with_shape(element_ty, result_shape);
    super::tensor_index::constrain_matmul_result_shape(
        checker,
        receiver_ty,
        arg_ty,
        result_shape,
        span,
    );
    ret_ty
}

/// Check the source of an in-place list extension after receiver admission.
///
/// `inner` is the target element; `None` returns `error_type` silently. Exactly
/// one argument is required. List literals inherit that element expectation;
/// other expressions keep their own capacity/range type. Matching list elements
/// (including bounded byte buffers' bit elements) pass structurally; other types
/// use ordinary assignment checking against an unbounded list. Returns `vacuum`
/// after element diagnostics, but `error_type` on wrong arity.
fn check_list_extend(
    checker: &mut TypeChecker<'_>,
    inner: Option<TypeId>,
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> TypeId {
    let vacuum = checker.vacuum_type();
    let Some(inner) = inner else {
        return checker.error_type;
    };
    if args.len() != 1 {
        checker.wrong_arity(
            radix_diagnostics::DiagnosticId::WrongNumberOfArguments,
            span,
        );
        return checker.error_type;
    }
    let source_ty = checker.types.array(inner);
    // A list literal takes its element type from the receiver (`xs.extend([])`
    // and `xs.extend(copy [])`); any other source keeps its own type, so a
    // bounded list is not coerced.
    let source_expr = match &args[0].expr.kind {
        HirExpressionKind::Marked { expr, .. } => expr.as_ref(),
        _ => &args[0].expr,
    };
    let expected = matches!(source_expr.kind, HirExpressionKind::Array(_)).then_some(source_ty);
    let arg_ty = checker.check_expr_with_expected(&mut args[0].expr, expected);
    let resolved = checker.resolve_inferred_type(arg_ty);
    let (_, resolved) = checker.types.peel_access_marker(resolved);
    let source_element = match checker.types.get(resolved).clone() {
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. } => Some(element),
        Type::BoundedBytes { .. } => Some(checker.types.bits(radix_types::BitsWidth::B8)),
        _ => None,
    };
    if source_element.is_some_and(|element| checker.types.equals(element, inner)) {
        return vacuum;
    }
    checker.unify_assign_issue(
        arg_ty,
        source_ty,
        args[0].span,
        radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
    );
    vacuum
}

/// Check a range clamp against a scalar bound or another range.
///
/// The operand is synthesized without an expected type to distinguish the two.
/// Returns the bound or receiver range type, respectively, after assignment
/// checking; invalid receivers, unsupported bounds, and error operands return
/// `error_type`. Wrong arity is diagnosed before checking the operand.
fn check_intervallum_clamp(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> TypeId {
    if args.len() != 1 {
        checker.wrong_arity(
            radix_diagnostics::DiagnosticId::WrongNumberOfArguments,
            span,
        );
        return checker.error_type;
    }
    let Some(receiver_intervallum) = checker.intervallum_type_id(receiver_ty) else {
        return checker.error_type;
    };
    let Some(bound) = checker.intervallum_bound_type(receiver_intervallum) else {
        return checker.error_type;
    };
    if !checker.is_intervallum_runtime_number_bound(bound) {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::IntervalHelperBoundUnsupported,
            span,
        );
        return checker.error_type;
    }
    let arg_ty = checker.check_expr_with_expected(&mut args[0].expr, None);
    let arg_resolved = checker.resolve_inferred_type(arg_ty);
    if matches!(checker.types.get(arg_resolved), Type::Error) {
        return checker.error_type;
    }
    if checker.intervallum_type_id(arg_resolved).is_some() {
        checker.unify_assign_issue(
            arg_ty,
            receiver_intervallum,
            args[0].span,
            radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
        );
        return receiver_intervallum;
    }
    checker.unify_assign_issue(
        arg_ty,
        bound,
        args[0].span,
        radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
    );
    bound
}

/// Type-check `range.{subset,subseteq,supset,supseteq}(other)`.
///
/// Requires a single argument whose resolved type is a unit-step `intervallum<T>`
/// with an invariantly matching bound type (rejecting stepped ranges with
/// `intervallum_value_step_unsupported` and mismatched bounds or non-ranges with
/// `argument_type_mismatch`).
fn check_range_inclusion(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> TypeId {
    if args.len() != 1 {
        checker.wrong_arity(
            radix_diagnostics::DiagnosticId::WrongNumberOfArguments,
            span,
        );
        return checker.bool_type();
    }
    let Some(receiver_range) = checker.intervallum_type_id(receiver_ty) else {
        return checker.bool_type();
    };
    let Some(receiver_bound) = checker.intervallum_bound_type(receiver_range) else {
        return checker.bool_type();
    };
    let arg_ty = checker.check_expr_with_expected(&mut args[0].expr, None);
    let arg_carrier = checker.value_carrier_type(arg_ty);
    let (_, arg_peeled) = checker.types.peel_access_marker(arg_carrier);
    let arg_resolved = checker.resolve_inferred_type(arg_peeled);
    if matches!(checker.types.get(arg_resolved), Type::Error) {
        return checker.bool_type();
    }
    if let Some(arg_range) = checker.intervallum_type_id(arg_resolved) {
        if !checker.intervallum_step_is_one(arg_range) {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::IntervalValueStepUnsupported,
                args[0].span,
            );
            return checker.bool_type();
        }
        if let Some(arg_bound) = checker.intervallum_bound_type(arg_range) {
            checker.unify_invariant_issue(
                arg_bound,
                receiver_bound,
                args[0].span,
                radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
            );
        }
        return checker.bool_type();
    }
    checker.unify_assign_issue(
        arg_ty,
        receiver_range,
        args[0].span,
        radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
    );
    checker.bool_type()
}

/// Check vector multiplication by an element scalar or a same-type peer vector.
///
/// Returns the resolved receiver, preserving its width even after a peer mismatch.
/// A non-vector receiver returns `error_type` silently; wrong arity is diagnosed.
fn check_vector_multiplicata(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> TypeId {
    let resolved = checker.resolve_inferred_type(receiver_ty);
    let Type::Vector(element_ty, _) = checker.types.get(resolved).clone() else {
        return checker.error_type;
    };
    if args.len() != 1 {
        checker.wrong_arity(
            radix_diagnostics::DiagnosticId::WrongNumberOfArguments,
            span,
        );
        return checker.error_type;
    }
    let arg_ty = checker.check_expr_with_expected(&mut args[0].expr, None);
    let arg_resolved = checker.resolve_inferred_type(arg_ty);
    if checker.types.equals(arg_resolved, element_ty) {
        return resolved;
    }
    checker.unify_assign_issue(
        arg_ty,
        resolved,
        args[0].span,
        radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
    );
    resolved
}

/// Check tensor-family arguments without forcing index lists to bare `numerus`.
///
/// `params` must be the expansion of `entry.params` in the same order. Integer
/// list slots use structural i64-boundary admission; selected shape slots admit
/// holes; bare symbolic size paths are accepted at numeric index slots only.
/// Other slots use expected-type assignment checks. The enclosing shape argument
/// and return contexts are suspended during checking and restored afterward.
///
/// Arity errors are diagnosed, but traversal continues over the zipped catalog,
/// parameter, and argument slices; excess arguments are checked without an expected
/// type. Always returns `ret` so later constraints can inspect its shape after errors.
fn check_tensor_method_args(
    checker: &mut TypeChecker<'_>,
    entry: &MethodIntrinsic,
    params: &[ParamType],
    args: &mut [HirCallArg],
    ret: TypeId,
    receiver_ty: TypeId,
    span: radix_lexer::Span,
) -> TypeId {
    let required = params.iter().filter(|param| !param.optional).count();
    if args.len() < required || args.len() > params.len() {
        checker.wrong_arity(
            radix_diagnostics::DiagnosticId::WrongNumberOfArguments,
            span,
        );
    }
    // The active call/return shape boundary belongs to the method expression
    // as a whole. Its peer operands are checked against intrinsic parameter
    // types, so inheriting that boundary would reject a fresh TensorPeer shape
    // hole before the intrinsic can relate it to the receiver.
    let weighted_cross_entropy = entry.faber_name
        == radix_intrinsics::IntrinsicId::CrossEntropy.canonical_key()
        && args.len() == 2;
    checker.with_cleared_shape_boundary(|tc| {
        for (arg_index, ((arg, kind), param)) in args
            .iter_mut()
            .zip(entry.params.iter())
            .zip(params.iter())
            .enumerate()
        {
            if *kind == IntrinsicParamKind::IntArray {
                if hir_array_has_shape_hole(&arg.expr) {
                    if tensor_shape_hole_argument(entry.faber_name, arg_index) {
                        check_tensor_shape_hole_argument(tc, arg);
                    } else {
                        tc.invalid_operand_types(
                            radix_diagnostics::DiagnosticId::TensorShapeHoleRequiresShapeArgument,
                            arg.span,
                        );
                        check_tensor_shape_hole_argument(tc, arg);
                    }
                } else {
                    check_integer_index_vector_arg(tc, arg, span);
                }
            } else if *kind == IntrinsicParamKind::TensorIntegerIds {
                let arg_ty = tc.check_expr(&mut arg.expr);
                let resolved = tc.resolve_inferred_type(arg_ty);
                let valid = match tc.types.get(resolved).clone() {
                    Type::Tensor(element, shape) => {
                        let element = tc.resolve_inferred_type(element);
                        let shape = tc.resolve_index(shape);
                        matches!(tc.types.get(element), Type::SizedNumeric(Primitive::Int, NumericWidth::I32 | NumericWidth::U32))
                            && matches!(tc.types.get_index(shape), IndexExpr::Tuple(dims) if dims.len() == 1)
                    }
                    Type::Error => true,
                    _ => false,
                };
                if !valid {
                    tc.invalid_operand_types(radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch, arg.span);
                }
            } else if *kind == IntrinsicParamKind::IntIndex && arg_is_symbolic_size(tc, &arg.expr) {
                // A body-visible size parameter carries a rigid Type::Param marker.
                // Checking without an expected runtime type preserves that identity;
                // this exception is local to numeric index slots, not general values.
                tc.check_expr(&mut arg.expr);
            } else if arg_index == 0
                && entry.faber_name
                    == radix_intrinsics::IntrinsicId::CrossEntropy.canonical_key()
            {
                // The ruled integer-target cross-entropy overload passes class
                // IDs as a rank-one `i32`/`u32` tensor. The dense peer recipe
                // must keep refusing that spelling, so the operand is checked
                // without the dense peer expectation first: an integer ID tensor
                // takes the fused overload (its batch relation is checked here
                // and its operand role is resolved during AIR or MIR lowering), while a
                // numeric peer unifies against the dense row exactly as before.
                let arg_ty = tc.check_expr(&mut arg.expr);
                if tensor_integer_class_ids(tc, arg_ty) {
                    check_integer_cross_entropy_batch(tc, receiver_ty, arg_ty, span, arg.span);
                } else if weighted_cross_entropy {
                    // Dense cross-entropy has no mask operand. In particular it
                    // must never reach the dense MIR operation with three args.
                    tc.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
                        arg.span,
                    );
                } else {
                    tc.unify_assign_issue(
                        arg_ty,
                        param.ty,
                        arg.span,
                        radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
                    );
                }
            } else if weighted_cross_entropy && arg_index == 1 {
                let weights_ty = tc.check_expr(&mut arg.expr);
                check_integer_cross_entropy_weights(tc, receiver_ty, weights_ty, arg.span);
            } else {
                let site = argument_site(arg.name)
                    .allow_checked_point_store(entry.receiver != IntrinsicReceiver::Space);
                let arg_ty = tc.check_store_expr(&mut arg.expr, param.ty, site);
                tc.unify_assign_issue(
                    arg_ty,
                    param.ty,
                    arg.span,
                    radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
                );
            }
        }
        let extra = params.len().min(args.len());
        tc.typecheck_call_arg_exprs(&mut args[extra..]);
    });
    ret
}

/// Normalize tensor aliases inside and outside borrowed access markers.
fn cross_entropy_carrier(checker: &mut TypeChecker<'_>, ty: TypeId) -> TypeId {
    let resolved = checker.value_carrier_type(ty);
    let (_, payload) = checker.types.peel_access_marker(resolved);
    checker.value_carrier_type(payload)
}

/// Validate the rank, element type and batch extent of the optional row weights.
fn check_integer_cross_entropy_weights(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    weights_ty: TypeId,
    span: radix_lexer::Span,
) {
    let receiver_ty = cross_entropy_carrier(checker, receiver_ty);
    let Type::Tensor(element, receiver_shape) = checker.types.get(receiver_ty).clone() else {
        return;
    };
    let weights_ty = cross_entropy_carrier(checker, weights_ty);
    let Type::Tensor(weight_element, weight_shape) = checker.types.get(weights_ty).clone() else {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
            span,
        );
        return;
    };
    // A tensor is passed as a buffer, not elementwise through a store; do
    // not accept a scalar widening that the fused kernel would never perform.
    checker.unify_invariant_issue(
        weight_element,
        element,
        span,
        radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
    );
    let receiver_shape = checker.resolve_index(receiver_shape);
    let weight_shape = checker.resolve_index(weight_shape);
    let Some(weight_batch) = cross_entropy_row_extent(checker.types, weight_shape) else {
        if super::expr::tensor_shape_rank(checker.types, weight_shape).is_some() {
            checker.invalid_operand_types(
                radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
                span,
            );
        }
        return;
    };
    if let IndexExpr::Tuple(dims) = checker.types.get_index(receiver_shape)
        && let [batch, _] = dims.as_slice()
    {
        let _batch_relation =
            super::tensor_index::unify_tensor_shape_indices(checker, *batch, weight_batch, span);
    }
}

/// Check the statically known batch relation of the integer-target
/// overload. An unresolved whole shape remains a later lowering obligation.
fn check_integer_cross_entropy_batch(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    ids_ty: TypeId,
    receiver_span: radix_lexer::Span,
    ids_span: radix_lexer::Span,
) {
    let receiver_ty = cross_entropy_carrier(checker, receiver_ty);
    let Type::Tensor(element, receiver_shape) = checker.types.get(receiver_ty).clone() else {
        return;
    };
    let element = checker.resolve_inferred_type(element);
    if !matches!(checker.types.get(element), Type::Error | Type::Infer(_))
        && !checker.is_tensor_float_element(element)
    {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
            receiver_span,
        );
    }
    let receiver_shape = checker.resolve_index(receiver_shape);
    let batch = match checker.types.get_index(receiver_shape) {
        IndexExpr::Tuple(dims) if dims.len() == 2 => dims[0],
        _ => {
            if super::expr::tensor_shape_rank(checker.types, receiver_shape).is_some() {
                checker.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
                    receiver_span,
                );
            }
            return;
        }
    };
    let ids_ty = cross_entropy_carrier(checker, ids_ty);
    let Type::Tensor(_, ids_shape) = checker.types.get(ids_ty).clone() else {
        return;
    };
    let ids_shape = checker.resolve_index(ids_shape);
    if let Some(id_batch) = cross_entropy_row_extent(checker.types, ids_shape) {
        let _batch_relation =
            super::tensor_index::unify_tensor_shape_indices(checker, batch, id_batch, ids_span);
    }
}

/// Read a rank-one row extent, stored as either `[B]` or the bare index `B`.
fn cross_entropy_row_extent(types: &TypeTable, shape: IndexId) -> Option<IndexId> {
    match types.get_index(shape) {
        IndexExpr::Tuple(dims) if dims.len() == 1 => Some(dims[0]),
        _ if super::expr::tensor_shape_rank(types, shape) == Some(1) => Some(shape),
        _ => None,
    }
}

/// Whether a type is the ruled integer-target cross-entropy class-ID operand:
/// a rank-one tensor of `i32` or `u32` elements.
///
/// Extent relation to the receiver batch dimension and optional weight
/// validation are checked separately.
fn tensor_integer_class_ids(checker: &mut TypeChecker<'_>, ty: TypeId) -> bool {
    let resolved = cross_entropy_carrier(checker, ty);
    match checker.types.get(resolved).clone() {
        Type::Tensor(element, shape) => {
            let element = checker.resolve_inferred_type(element);
            let shape = checker.resolve_index(shape);
            matches!(
                checker.types.get(element),
                Type::SizedNumeric(Primitive::Int, NumericWidth::I32 | NumericWidth::U32)
            ) && cross_entropy_row_extent(checker.types, shape).is_some()
        }
        _ => false,
    }
}

/// Type a shift as a tensor of optional elements with the original shape.
///
/// Arguments have already been checked against the catalog signature. Rejects
/// non-tensors, already-shifted or optional-element receivers, unknown rank, and
/// a plain literal offset array of the wrong length. Failures diagnose and return
/// `error_type`. Nonliteral offset lengths are not proven here.
///
/// When an active call ID and offset argument exist, records the shifted marker,
/// source shape, and offset expression ID for later edge resolution. Without that
/// context the type is still returned but no provenance entry is made. The view
/// stays unresolved until an edge policy or tensor coalescing handles its cells.
fn check_tensor_shift(
    checker: &mut TypeChecker<'_>,
    receiver: &HirExpression,
    receiver_ty: TypeId,
    args: &[HirCallArg],
    span: radix_lexer::Span,
) -> TypeId {
    let resolved = checker.resolve_inferred_type(receiver_ty);
    let Type::Tensor(element, shape) = checker.types.get(resolved).clone() else {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorShiftNullableSourceUnsupported,
            span,
        );
        return checker.error_type;
    };
    let element = checker.resolve_inferred_type(element);
    if checker
        .tensor_policy
        .tensor_edge_policies
        .shifted_expressions
        .contains(&receiver.id)
        || matches!(checker.types.get(element), Type::Option(_))
    {
        // A second shift would create nested optional edge state, which the
        // carrier intentionally cannot represent as an ordinary Tensor<T>.
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorShiftNullableSourceUnsupported,
            span,
        );
        return checker.error_type;
    }
    let Some(rank) = tensor_shape_rank_from_index(checker.types, shape) else {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorShiftOffsetRankMismatch,
            span,
        );
        return checker.error_type;
    };
    if let Some(HirCallArg {
        expr:
            HirExpression {
                kind: HirExpressionKind::Array(elements),
                ..
            },
        ..
    }) = args.first()
        && elements
            .iter()
            .all(|element| matches!(element, HirArrayElement::Expr(_)))
        && elements.len() != rank
    {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorShiftOffsetRankMismatch,
            span,
        );
        return checker.error_type;
    }

    let optional_element = checker.types.option(element);
    let result = checker.types.tensor_with_shape(optional_element, shape);
    if let (Some(call), Some(offsets)) = (checker.shape_site.call, args.first()) {
        checker
            .tensor_policy
            .tensor_edge_policies
            .shifted_expressions
            .insert(call);
        checker
            .tensor_policy
            .tensor_edge_policies
            .shifted_view_expressions
            .insert(
                call,
                crate::TensorShiftContext {
                    source_shape: shape,
                    shift_expression: offsets.expr.id,
                },
            );
    }
    result
}

/// Resolve an edge policy on a tensor carrying recorded shifted-view provenance.
///
/// The caller checks catalog generic arity. This helper requires no value args,
/// one available policy type, a known rank, and exactly one optional element layer.
/// Builtin policies use compiler identities; parameters constrained as edge
/// policies are deferred; concrete user policies use structural callback validation.
/// Refusals emit an issue and return `error_type`.
///
/// Success removes the optional element layer and preserves shape. With an active
/// call ID it also records the resolved/deferred policy and original shift context
/// in `tensor_edge_policies`; it does not remove the source's shifted marker.
fn check_tensor_limes(
    checker: &mut TypeChecker<'_>,
    receiver: &HirExpression,
    receiver_ty: TypeId,
    explicit_type_args: &[TypeId],
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> TypeId {
    if !args.is_empty() {
        checker.typecheck_call_arg_exprs(args);
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorLimesPolicyInvalid,
            span,
        );
        return checker.error_type;
    }
    if !checker
        .tensor_policy
        .tensor_edge_policies
        .shifted_expressions
        .contains(&receiver.id)
    {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorLimesRequiresShiftedView,
            span,
        );
        return checker.error_type;
    }
    let Some(shift_context) = checker
        .tensor_policy
        .tensor_edge_policies
        .shifted_view_expressions
        .get(&receiver.id)
        .copied()
    else {
        // The sidecar is also consumed by kernel legality and callback range
        // analysis. A shifted marker without its source provenance is not a
        // usable proof of an edge-policy call.
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorLimesRequiresShiftedView,
            span,
        );
        return checker.error_type;
    };
    let resolved = checker.resolve_inferred_type(receiver_ty);
    let Type::Tensor(optional_element, shape) = checker.types.get(resolved).clone() else {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorLimesRequiresShiftedView,
            span,
        );
        return checker.error_type;
    };
    let optional_element = checker.resolve_inferred_type(optional_element);
    let Type::Option(element) = checker.types.get(optional_element).clone() else {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorLimesRequiresShiftedView,
            span,
        );
        return checker.error_type;
    };
    let resolved_element = checker.resolve_inferred_type(element);
    if matches!(checker.types.get(resolved_element), Type::Option(_)) {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorLimesRequiresShiftedView,
            span,
        );
        return checker.error_type;
    }
    let Some(&policy_arg) = explicit_type_args.first() else {
        // The catalog arity check normally catches this. Keep the helper
        // fail-closed when reached from recovery or a synthetic HIR caller.
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorLimesPolicyInvalid,
            span,
        );
        return checker.error_type;
    };
    if !matches!(checker.types.get(policy_arg), Type::Error)
        && checker
            .tensor_edge_policy_argument_type(policy_arg)
            .is_none()
    {
        let name = checker.format_type_for_diagnostic(policy_arg);
        let via = checker
            .config
            .locale_pack
            .map_or(radix_lexer::KeywordId::Via.canonical_key(), |pack| {
                pack.contextual_keyword_surface(radix_lexer::KeywordId::Via.canonical_key())
            });
        checker.error_id_with_args(
            crate::SemanticErrorKind::ModeMismatch,
            radix_diagnostics::DiagnosticId::ViaMarkerRequired,
            span,
            &[("suggestion", format!("{via} {name}"))],
        );
        return checker.error_type;
    }
    let policy_type = match checker.tensor_edge_policy_argument_type(policy_arg) {
        Some(ty) => ty,
        None => {
            checker.invalid_operand_types(
                radix_diagnostics::DiagnosticId::TensorLimesPolicyInvalid,
                span,
            );
            return checker.error_type;
        }
    };
    let Some(rank) = tensor_shape_rank_from_index(checker.types, shape) else {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorLimesPolicyInvalid,
            span,
        );
        return checker.error_type;
    };
    let policy_type_resolved = checker.resolve_inferred_type(policy_type);
    let policy = if let Some(policy) = checker.types.tensor_edge_policy_kind(policy_type_resolved) {
        crate::ResolvedTensorEdgePolicy::Builtin(policy)
    } else {
        match checker.types.get(policy_type_resolved).clone() {
            Type::Param(_) if checker.is_tensor_edge_policy_type_param(policy_type_resolved) => {
                crate::ResolvedTensorEdgePolicy::Deferred { policy_type }
            }
            Type::Param(_) => {
                checker.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::TensorLimesPolicyInvalid,
                    span,
                );
                return checker.error_type;
            }
            _ => {
                if let Some(policy) =
                    check_custom_tensor_edge_policy(checker, policy_type, element, rank)
                {
                    policy
                } else {
                    checker.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::TensorLimesPolicyInvalid,
                        span,
                    );
                    return checker.error_type;
                }
            }
        }
    };
    if let Some(call) = checker.shape_site.call {
        checker
            .tensor_policy
            .tensor_edge_policies
            .calls
            .insert(call, policy);
        checker
            .tensor_policy
            .tensor_edge_policies
            .limes_contexts
            .insert(call, shift_context);
    }
    checker.types.tensor_with_shape(element, shape)
}

/// Read the statically fixed rank, excluding a bare whole-shape parameter.
///
/// A bare `size` parameter in shape position binds an entire shape at instantiation,
/// so it fixes no rank. Every other form repeats the rank rule of
/// `tensor_shape_rank_from_index` without solving dimensions; `None` also covers
/// inference and unspecified shapes.
fn static_shape_rank(types: &crate::TypeTable, shape: IndexId) -> Option<usize> {
    match types.get_index(shape) {
        IndexExpr::Tuple(dims) => Some(dims.len()),
        IndexExpr::Literal(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Scale { .. } => Some(1),
        // A bare shape parameter binds a whole shape at instantiation; inference
        // and the omitted-shape sentinel fix no rank either.
        IndexExpr::Param(_) | IndexExpr::Infer(_) | IndexExpr::Unspecified => None,
    }
}

/// Read rank from the outer index-expression form without solving its dimensions.
///
/// Tuples yield their length (including zero); scalar literal, symbolic, runtime,
/// affine, and divided terms yield one. Inference and unspecified shapes return
/// `None`. A bare shape parameter is treated as rank one here; callers needing
/// the whole-shape-parameter interpretation use `static_shape_rank` instead.
/// `shape` must belong to `types`; no diagnostics or arena mutation occur.
pub(super) fn tensor_shape_rank_from_index(
    types: &crate::TypeTable,
    shape: IndexId,
) -> Option<usize> {
    match types.get_index(shape) {
        IndexExpr::Tuple(dims) => Some(dims.len()),
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Scale { .. } => Some(1),
        IndexExpr::Infer(_) | IndexExpr::Unspecified => None,
    }
}

/// Recognize a zero-instance-field nominal class as an edge policy for this element/rank.
///
/// Requires collected field counts and method signatures plus interned callback
/// names. `remap` is mandatory; `transform` is optional. Applied class arguments
/// are substituted before signature checking, and both callbacks must agree on
/// the coordinate type. A missing optional transform remains `None` in the policy.
///
/// Returns `None` on missing metadata or any structural/signature mismatch, without
/// diagnosing; the caller chooses the policy-invalid issue. `element` and all policy
/// type/definition IDs must belong to this analysis. Substitution may intern types,
/// but this helper does not record a policy-call side-table entry or inspect callback
/// bodies. `tensor_edge_policy_generic` also uses it when discharging a deferred
/// policy requirement at a concrete call site.
pub(super) fn check_custom_tensor_edge_policy(
    checker: &mut TypeChecker<'_>,
    policy_type: TypeId,
    element: TypeId,
    rank: usize,
) -> Option<crate::ResolvedTensorEdgePolicy> {
    let mut nominal = checker.resolve_inferred_type(policy_type);
    while let Type::Alias(_, inner) = checker.types.get(nominal) {
        nominal = *inner;
    }
    let def = checker.struct_def_from_type(nominal)?;
    if checker.nominals.instance_field_counts.get(&def).copied()? != 0 {
        return None;
    }
    let remap_name = checker.interner?.lookup("remap")?;
    let transform_name = checker.interner?.lookup("transform");
    // Implicit dispatch bypasses ordinary method-call availability checks.
    // A declaration-only callback has no body to carry into a specialization.
    if [Some(remap_name), transform_name]
        .into_iter()
        .flatten()
        .any(|name| {
            checker
                .callables
                .unavailable_methods
                .contains_key(&(def, name))
        })
    {
        return None;
    }
    let remap_def = *checker.callables.method_defs.get(&(def, remap_name))?;
    let remap_sig = checker
        .nominals
        .structs
        .get(&def)?
        .methods
        .get(&remap_name)?
        .clone();
    let remap_sig = instantiate_edge_policy_method(checker, nominal, def, &remap_sig)?;
    let coordinate =
        validate_edge_policy_callback_signature(checker, &remap_sig, element, rank, false)?;

    let transform = if let Some(name) = transform_name
        && let Some(def_id) = checker.callables.method_defs.get(&(def, name)).copied()
    {
        let sig = checker
            .nominals
            .structs
            .get(&def)?
            .methods
            .get(&name)?
            .clone();
        let sig = instantiate_edge_policy_method(checker, nominal, def, &sig)?;
        validate_edge_policy_callback_signature(checker, &sig, element, rank, true)
            .filter(|transform_coord| checker.types.equals(*transform_coord, coordinate))?;
        Some(def_id)
    } else {
        None
    };
    Some(crate::ResolvedTensorEdgePolicy::Custom {
        policy_def: def,
        remap: remap_def,
        transform,
    })
}

/// Substitute a policy class's applied type/size arguments into a callback.
///
/// Method-level generics are refused. Only struct/applied nominal carriers with
/// exactly as many arguments as collected class parameters are accepted. `None`
/// is a silent structural failure; an empty parameter/argument pair is valid.
fn instantiate_edge_policy_method(
    checker: &mut TypeChecker<'_>,
    nominal: TypeId,
    def: radix_hir::DefId,
    signature: &FuncSig,
) -> Option<FuncSig> {
    if !signature.type_params.is_empty() {
        return None;
    }
    let names = checker
        .nominals
        .type_params_by_def
        .get(&def)
        .cloned()
        .unwrap_or_default();
    let applied = match checker.types.get(nominal).clone() {
        Type::Applied(_, args) => args,
        Type::Struct(_) => Vec::new(),
        _ => return None,
    };
    if names.len() != applied.len() {
        return None;
    }
    let mut type_vars = handroll::FxHashMap::default();
    let mut shape_vars = handroll::FxHashMap::default();
    for (name, argument) in names.into_iter().zip(applied) {
        match argument {
            radix_types::AppliedArg::Type(ty) => {
                type_vars.insert(name, ty);
            }
            radix_types::AppliedArg::Size(size) => {
                shape_vars.insert(name, size);
            }
            radix_types::AppliedArg::Policy(_) => {}
        }
    }
    Some(checker.substitute_func_sig(signature, &mut type_vars, Some(&mut shape_vars)))
}

/// Validate a synchronous, infallible, nongenerator policy callback signature.
///
/// Remap takes and returns one integer coordinate vector of width `rank`;
/// transform takes that coordinate plus an element and returns the element.
/// All slots must be required and owned. Returns the coordinate type so the
/// caller can compare callbacks, or `None` silently on a mismatch. Does not
/// check method-level generics; instantiation owns that restriction.
fn validate_edge_policy_callback_signature(
    checker: &TypeChecker<'_>,
    signature: &FuncSig,
    element: TypeId,
    rank: usize,
    transform: bool,
) -> Option<TypeId> {
    if signature.err.is_some() || signature.is_async || signature.is_generator {
        return None;
    }
    let expected_arity = if transform { 2 } else { 1 };
    if signature.params.len() != expected_arity
        || signature
            .params
            .iter()
            .any(|param| param.optional || param.mode != SemanticParamMode::Owned)
    {
        return None;
    }
    let coordinate = checker.resolve_inferred_type(signature.params[0].ty);
    let Type::Vector(coordinate_element, width) = checker.types.get(coordinate) else {
        return None;
    };
    if !checker.is_index_scalar(*coordinate_element)
        || radix_types::evaluate_index_dimension(*width, checker.types)
            .ok()
            .flatten()
            != u64::try_from(rank).ok()
    {
        return None;
    }
    if transform {
        let value = checker.resolve_inferred_type(signature.params[1].ty);
        if !checker.types.equals(value, element) || !checker.types.equals(signature.ret, element) {
            return None;
        }
        // Transform's result is the tensor element, while its first argument
        // and the remap result are coordinates. The caller separately checks
        // the coordinate against `remap`.
        Some(coordinate)
    } else {
        if !checker.types.equals(coordinate, signature.ret) {
            return None;
        }
        Some(coordinate)
    }
}

/// Whether this canonical method/zero-based argument slot admits shape holes.
///
/// Only shape operands of reshape, expansion, and dynamic constructors qualify;
/// accepting holes in arbitrary numeric lists would leave ordinary values untyped.
fn tensor_shape_hole_argument(method: &str, arg_index: usize) -> bool {
    matches!(
        (IntrinsicId::from_canonical_key(method), arg_index),
        (Some(IntrinsicId::Reshape | IntrinsicId::Expanded), 0)
            | (Some(IntrinsicId::Create | IntrinsicId::Build), 1)
    )
}

/// Detect a direct array literal containing at least one shape-inference element.
///
/// Does not recurse into nested expressions or treat an empty array as a hole.
fn hir_array_has_shape_hole(expr: &HirExpression) -> bool {
    matches!(&expr.kind, HirExpressionKind::Array(elements)
        if elements.iter().any(|element| matches!(element, HirArrayElement::Infer(_))))
}

/// Check concrete shape entries while leaving inference entries for constraints.
///
/// Integer scalar entries are required; spreads are checked for nested errors
/// and then refused. The outer array is annotated as `lista<numerus>` even after
/// diagnostics, rather than inferring an ordinary list from its holes. A non-array
/// recovery input delegates to expression checking. The caller decides whether
/// this method slot is permitted to contain holes at all.
fn check_tensor_shape_hole_argument(checker: &mut TypeChecker<'_>, arg: &mut HirCallArg) {
    let HirExpressionKind::Array(elements) = &mut arg.expr.kind else {
        // The shape-hole probe only admits array expressions; check anything
        // else as an ordinary argument.
        checker.check_expr(&mut arg.expr);
        return;
    };
    for element in elements {
        match element {
            HirArrayElement::Expr(expr) => {
                let ty = checker.check_expr(expr);
                if !checker.is_index_scalar(checker.resolve_inferred_type(ty)) {
                    checker.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::TensorIndexVectorIntegerElements,
                        expr.span,
                    );
                }
            }
            HirArrayElement::Spread(expr) => {
                checker.check_expr(expr);
                checker.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::TensorIndexVectorIntegerElements,
                    expr.span,
                );
            }
            HirArrayElement::Infer(_) => {}
        }
    }
    let number = checker.number_type();
    arg.expr.ty = Some(checker.types.array(number));
}

/// Detect a bare path whose resolver type is a rigid `Type::Param` marker.
///
/// Lowering uses this representation for body-visible size parameters; this
/// predicate only inspects the path and symbol type, not the symbol kind or
/// generic parameter declaration. It performs no diagnostics or inference.
fn arg_is_symbolic_size(checker: &TypeChecker<'_>, expr: &HirExpression) -> bool {
    let HirExpressionKind::Path(def_id) = &expr.kind else {
        return false;
    };
    checker
        .resolver
        .get_symbol(*def_id)
        .and_then(|symbol| symbol.ty)
        .is_some_and(|ty| matches!(checker.types.get(ty), Type::Param(_)))
}

/// Typecheck an integer-list argument against the runtime i64 index boundary.
///
/// Nonempty expressions synthesize their element width rather than being forced
/// to `lista<numerus>`; structural validation accepts unbounded, bounded, and
/// length-ranged integer lists. Unsigned 64-bit, unbounded integer, decimal,
/// noninteger, and non-list carriers are rejected by the shared numeric predicate.
/// An empty literal instead receives the canonical `lista<numerus>` expectation
/// so it does not leave an unresolved element variable.
///
/// Annotates the argument and emits the index-vector issue at the supplied call
/// `span` on structural failure; does not prove individual index values in range.
fn check_integer_index_vector_arg(
    checker: &mut TypeChecker<'_>,
    arg: &mut HirCallArg,
    span: radix_lexer::Span,
) {
    // An empty literal has no element from which to infer a width. Give it the
    // canonical index-list expectation so structural checking does not reject an
    // unresolved element variable. A nonempty scalar list is checked slot by slot
    // at the i64 index boundary, so exact arithmetic over a counted-loop binder
    // (`j + 1`) narrows through the checked index store instead of widening the
    // list to a width the boundary refuses. Other list forms keep ordinary
    // expression checking.
    let arg_ty = match &mut arg.expr.kind {
        HirExpressionKind::Array(elements) if elements.is_empty() => {
            let number = checker.number_type();
            let canonical = checker.types.array(number);
            checker.check_expr_with_expected(&mut arg.expr, Some(canonical))
        }
        HirExpressionKind::Array(elements)
            if elements.iter().all(|element| {
                matches!(
                    element,
                    HirArrayElement::Expr(expr)
                        if !matches!(expr.kind, HirExpressionKind::Range { .. })
                )
            }) =>
        {
            let mut element_ty = None;
            for element in elements {
                let HirArrayElement::Expr(expr) = element else {
                    continue;
                };
                let ty = super::tensor_index::check_index_scalar_expr(checker, expr);
                element_ty = Some(match element_ty {
                    None => ty,
                    Some(existing) => checker.array_common_type(existing, ty, expr.span),
                });
            }
            let element_ty = element_ty.unwrap_or_else(|| checker.number_type());
            let ty = checker.types.array(element_ty);
            arg.expr.ty = Some(ty);
            ty
        }
        _ => checker.check_expr(&mut arg.expr),
    };
    if !crate::numeric_width::is_integer_index_vector(checker.types, arg_ty) {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorIndexVectorIntegerElements,
            span,
        );
    }
}

/// Find a const-local root through a nonempty field/index/deref projection chain.
///
/// A bare path is deliberately excluded because the caller's binding-level gate
/// owns it. `None` also covers non-place expressions and roots absent from the
/// checker's `const_locals`; this is syntactic provenance, not alias analysis.
fn const_local_projection_root(
    checker: &TypeChecker<'_>,
    place: &HirExpression,
) -> Option<radix_hir::DefId> {
    let mut current = match &place.kind {
        HirExpressionKind::Field(object, _)
        | HirExpressionKind::Index(object, _)
        | HirExpressionKind::Deref(object) => object.as_ref(),
        _ => return None,
    };
    loop {
        match &current.kind {
            HirExpressionKind::Field(object, _)
            | HirExpressionKind::Index(object, _)
            | HirExpressionKind::Deref(object) => current = object.as_ref(),
            HirExpressionKind::Path(def_id) => {
                return checker.const_locals.contains(def_id).then_some(*def_id);
            }
            _ => return None,
        }
    }
}

/// Pure lifecycle evaluator for [`radix_intrinsics::IntrinsicLifecycle`], shared across
/// method, constructor, and namespace intrinsic call sites.
///
/// Returns `(diagnostic, rejected)`:
/// - `Active` -> `(None, false)`
/// - `Retired { diagnostic }` -> `(Some(Error), true)`
/// - `Deprecated { diagnostic, replacement }`: projects `replacement` through
///   [`crate::locale::LocalePack::intrinsic_surface`] (when a pack is active), attaches a
///   `MachineApplicable` `TextEdit` at `fix_span`, and returns `(Some(advisory), false)` before
///   `retired` or `(Some(hard_error), true)` at/after `retired`.
pub fn evaluate_intrinsic_lifecycle(
    lifecycle: radix_intrinsics::IntrinsicLifecycle,
    edition: radix_diagnostics::Edition,
    locale_pack: Option<&crate::locale::LocalePack>,
    call_span: radix_lexer::Span,
    fix_span: radix_lexer::Span,
) -> (Option<crate::SemanticError>, bool) {
    match lifecycle {
        radix_intrinsics::IntrinsicLifecycle::Active => (None, false),
        radix_intrinsics::IntrinsicLifecycle::Retired { diagnostic } => (
            Some(
                crate::SemanticError::from_id(
                    diagnostic,
                    SemanticErrorKind::OperandTypesInvalid,
                    call_span,
                )
                .with_hard_error(true),
            ),
            true,
        ),
        radix_intrinsics::IntrinsicLifecycle::Deprecated {
            diagnostic,
            replacement,
        } => {
            let retired = diagnostic.entry().deprecation.and_then(|spec| spec.retired);
            let is_retired = retired.is_some_and(|r| edition >= r);
            let kind = if is_retired {
                SemanticErrorKind::OperandTypesInvalid
            } else {
                SemanticErrorKind::Warning(crate::WarningKind::DeprecatedApiUse)
            };
            let mut err = crate::SemanticError::from_id(diagnostic, kind, call_span)
                .with_hard_error(is_retired);
            if let Some(canonical_replacement) = replacement {
                let surface = locale_pack
                    .map(|pack| pack.intrinsic_surface(canonical_replacement))
                    .unwrap_or(canonical_replacement);
                err = err.with_arg("replacement", surface).with_fix(
                    radix_diagnostics::DiagnosticFix::single(
                        radix_diagnostics::FixApplicability::MachineApplicable,
                        fix_span,
                        surface.to_owned(),
                    ),
                );
            }
            if let Some(r) = retired {
                err = err.with_arg("retired", r.name());
            }
            (Some(err), is_retired)
        }
    }
}

/// Enforce [`radix_intrinsics::IntrinsicLifecycle`] for a method, constructor, or namespace
/// intrinsic call against `checker.edition` and `checker.locale_pack`.
pub(super) fn check_intrinsic_lifecycle(
    checker: &mut TypeChecker<'_>,
    lifecycle: radix_intrinsics::IntrinsicLifecycle,
    call_span: radix_lexer::Span,
) -> bool {
    let fix_span = checker.current_member_name_span(call_span);
    let (diag, rejected) = evaluate_intrinsic_lifecycle(
        lifecycle,
        checker.config.edition,
        checker.config.locale_pack,
        call_span,
        fix_span,
    );
    if let Some(err) = diag {
        checker.errors.push(err);
    }
    rejected
}
