//! Builtin and nominal named-type lowering plus generic-argument tagging.
//!
//! Splits named-head dispatch (`saturatus`/`exactus`/`modulus`, primitives, collections,
//! `intervallum`, `verba`/`paginae`, structural/frame builtins, and user declarations)
//! out of [`super::lower_types`] so declaration-level fixed points and named-head lowering
//! stay focused and readable.

use crate::numeric_width::WidthLowerIssue;
use crate::{CollectionKind, IndexExpr, Primitive, Resolver, SymbolKind, Type, TypeId, TypeTable};
use radix_lexer::Interner;
use radix_syntax::{GenericArgExpr, ShapeExpr, TypeExpr, TypeExprKind};
use radix_types::{AppliedArg, BuiltinTypeHead, TensorFamilyKind};

use super::lower_types::{TypeLowerError, lower_type_expr, type_lower_error_from_message};
use super::type_expr::named_type_is_ascii_format_hint;
use super::{
    ISSUE_ASCII_FORMAT_HINT_NOT_CAPACITY, ISSUE_ATOMIC_ARITY, ISSUE_ATOMIC_INCOMPLETE,
    ISSUE_BOUNDED_CAPACITY_NOT_NATURAL, ISSUE_FIGURA_TYPE_PARAM_IN_INDEX, ISSUE_INTERVALLUM_ARITY,
    ISSUE_INTERVALLUM_BOUND, ISSUE_INTERVALLUM_STEP_BOUND_NOT_INTEGER,
    ISSUE_INTERVALLUM_STEP_MUST_BE_CONSTANT, ISSUE_MATRIX_INCOMPLETE, ISSUE_MATRIX_MISSING_FIGURA,
    ISSUE_MISSING_TYPE_SYMBOL_INFO, ISSUE_PRIMITIVE_PARAMS, ISSUE_SCRINIUM_ARITY,
    ISSUE_SCRINIUM_MISSING_BUILTIN, ISSUE_SERIES_PARAMS, ISSUE_SERMO_ARITY,
    ISSUE_SERMO_MISSING_BUILTIN, ISSUE_SPARSA_INCOMPLETE, ISSUE_SPARSA_MISSING_FIGURA,
    ISSUE_TENSOR_INCOMPLETE, ISSUE_TENSOR_MISSING_FIGURA, ISSUE_TYPE_NAME_NOT_TYPE,
    ISSUE_UNKNOWN_TYPE_NAME,
};

/// Lower `ascii`/`textus` with zero or one capacity argument.
///
/// No capacity returns the ordinary primitive. One argument is an index term,
/// not a type argument; an ASCII formatting hint has a dedicated rejection.
/// Extra arguments are primitive-parameter errors.
fn lower_bounded_primitive(
    prim: Primitive,
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    match params {
        [] => Ok(types.primitive(prim)),
        [capacity]
            if prim == Primitive::Ascii && named_type_is_ascii_format_hint(capacity, interner) =>
        {
            Err(TypeLowerError::Issue(ISSUE_ASCII_FORMAT_HINT_NOT_CAPACITY))
        }
        [capacity] => {
            let capacity = lower_bounded_capacity_arg(capacity, resolver, interner, types)?;
            match prim {
                Primitive::Ascii => Ok(types.bounded_ascii(capacity)),
                Primitive::String => Ok(types.bounded_textus(capacity)),
                _ => Err(TypeLowerError::Issue(ISSUE_PRIMITIVE_PARAMS)),
            }
        }
        _ => Err(TypeLowerError::Issue(ISSUE_PRIMITIVE_PARAMS)),
    }
}

/// Lower a list element and optional capacity or count range.
///
/// One argument makes an unbounded array; a second index makes a bounded array.
/// A second range uses the shared ranged-list helper, whose first reported issue
/// turns its recovery type into an error here. Other arities are rejected.
fn lower_list_type(
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    match params {
        [elem] => {
            let elem = lower_generic_type_arg(elem, resolver, interner, types)?;
            Ok(types.array(elem))
        }
        [elem, GenericArgExpr::Range(range)] => {
            let elem = lower_generic_type_arg(elem, resolver, interner, types)?;
            let mut issue = None;
            let ty = radix_types::lower_ranged_list(elem, range, types, &mut |found| {
                issue.get_or_insert(found);
            });
            match issue {
                Some(issue) => Err(TypeLowerError::Issue(issue.issue())),
                None => Ok(ty),
            }
        }
        [elem, capacity] => {
            let elem = lower_generic_type_arg(elem, resolver, interner, types)?;
            let capacity = lower_bounded_capacity_arg(capacity, resolver, interner, types)?;
            Ok(types.bounded_array(elem, capacity))
        }
        _ => Err(TypeLowerError::CollectionArity(CollectionKind::List)),
    }
}

/// Lower a queue or stack element with an optional capacity index.
///
/// The caller must select one of those two collection kinds. Any other kind or
/// unsupported argument count returns that kind's collection-arity error.
fn lower_queue_stack_type(
    collection: CollectionKind,
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    match params {
        [elem] => {
            let elem = lower_generic_type_arg(elem, resolver, interner, types)?;
            match collection {
                CollectionKind::Queue => Ok(types.queue(elem)),
                CollectionKind::Stack => Ok(types.stack(elem)),
                _ => Err(TypeLowerError::CollectionArity(collection)),
            }
        }
        [elem, capacity] => {
            let elem = lower_generic_type_arg(elem, resolver, interner, types)?;
            let capacity = lower_bounded_capacity_arg(capacity, resolver, interner, types)?;
            match collection {
                CollectionKind::Queue => Ok(types.bounded_queue(elem, capacity)),
                CollectionKind::Stack => Ok(types.bounded_stack(elem, capacity)),
                _ => Err(TypeLowerError::CollectionArity(collection)),
            }
        }
        _ => Err(TypeLowerError::CollectionArity(collection)),
    }
}

/// Clone a type argument, or normalize a bare name into an unmarked named type.
///
/// `None` rejects size/range arguments for type-only helper APIs. The synthesized
/// name retains its source span but has no tuple label, access mode, or nullability.
fn generic_type_expr(arg: &GenericArgExpr) -> Option<TypeExpr> {
    match arg {
        GenericArgExpr::Type(ty) => Some(ty.clone()),
        GenericArgExpr::Name(name) => Some(TypeExpr {
            nullable: false,
            mode: None,
            kind: TypeExprKind::Named(name.clone(), Vec::new()),
            builtin_head: None,
            span: name.span,
            form: radix_syntax::TypeFormLevel::LONG,
            iuncta_label: None,
        }),
        GenericArgExpr::Size(_)
        | GenericArgExpr::Range(_)
        | GenericArgExpr::Policy { .. }
        | GenericArgExpr::PolicyInfer { .. } => None,
    }
}

/// Normalize an argument row for a type-only helper, rejecting any size/range slot.
///
/// An empty row returns `Some` of an empty vector, not a missing application.
fn generic_type_exprs(params: &[GenericArgExpr]) -> Option<Vec<TypeExpr>> {
    params.iter().map(generic_type_expr).collect()
}

/// Lower a type-position argument, rejecting size and range forms by named issues.
///
/// Bare names use the same builtin/nominal lookup as named type expressions.
fn lower_generic_type_arg(
    arg: &GenericArgExpr,
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    match arg {
        GenericArgExpr::Type(ty) => lower_type_expr(ty, resolver, interner, types),
        GenericArgExpr::Name(name) => lower_named_type(name, None, &[], resolver, interner, types),
        GenericArgExpr::Size(_) => Err(TypeLowerError::Issue(
            "generic_size_argument_in_type_position",
        )),
        GenericArgExpr::Policy { .. } | GenericArgExpr::PolicyInfer { .. } => Err(
            TypeLowerError::Issue("generic_policy_argument_in_type_position"),
        ),
        GenericArgExpr::Range(_) => Err(TypeLowerError::Issue(WidthLowerIssue::RANGED_ARITY)),
    }
}

/// Lower the compile-time step argument of `intervallum<T, S>`.
///
/// Shared with HIR type lowering so both sites accept exactly a positive
/// `Size(Literal)` payload. Success interns a literal index in `types` and
/// returns an ID owned by that arena; no expression is evaluated at runtime.
///
/// # Errors
///
/// Returns `range_step_not_positive` for zero and
/// `intervallum_step_must_be_constant` for every nonliteral shape, including
/// names, arithmetic, and inference holes. Neither failure interns a step.
pub(crate) fn intervallum_step_index(
    arg: &GenericArgExpr,
    types: &mut TypeTable,
) -> Result<radix_types::IndexId, &'static str> {
    let GenericArgExpr::Size(ShapeExpr::Literal(value)) = arg else {
        return Err(ISSUE_INTERVALLUM_STEP_MUST_BE_CONSTANT);
    };
    if *value == 0 {
        return Err("range_step_not_positive");
    }
    Ok(types.intern_index(IndexExpr::Literal(*value)))
}

/// True when an `intervallum` bound is an integer type.
///
/// Shared with HIR type lowering for the stepped-interval check. Recognizes
/// only direct `Number` primitives or sized numeric carriers with that base;
/// aliases, access wrappers, and options are not unwrapped. The caller supplies
/// a valid ID from `types`. Other interval-bound validation is separate.
#[must_use]
pub(crate) fn is_integer_intervallum_bound(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(ty),
        Type::Primitive(Primitive::Int | Primitive::Signed) | Type::SizedNumeric(Primitive::Int, _)
    )
}

/// Lower a bounded-capacity argument (`[N]`, `[_]`, `[N + 1]`, or legacy `size N`),
/// unwrapping a single-dimension bracket tuple into its scalar index.
fn lower_bounded_capacity_arg(
    arg: &GenericArgExpr,
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<radix_types::IndexId, TypeLowerError> {
    if let GenericArgExpr::Size(ShapeExpr::Tuple(dims)) = arg {
        return match dims.as_slice() {
            [inner] if !matches!(inner, ShapeExpr::Tuple(_) | ShapeExpr::Range(_)) => {
                crate::lower_figura_expr(inner, resolver, types).map_err(|msg| match msg {
                    crate::FIGURA_NOT_INDEX_PARAM_MSG | crate::FIGURA_UNKNOWN_INDEX_MSG => {
                        TypeLowerError::Issue(ISSUE_BOUNDED_CAPACITY_NOT_NATURAL)
                    }
                    other => type_lower_error_from_message(other),
                })
            }
            _ => Err(TypeLowerError::Issue(ISSUE_BOUNDED_CAPACITY_NOT_NATURAL)),
        };
    }
    lower_generic_index_arg(arg, resolver, interner, types)
}

/// Lower an index-position argument, including holes and bare index parameters.
///
/// A `Type(Infer)` gets a fresh index variable, distinct from a type inference
/// hole. Named `Type` payloads can encode natural digit spellings; other named
/// arguments must resolve as index parameters. Ranges are not scalar indices.
fn lower_generic_index_arg(
    arg: &GenericArgExpr,
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<radix_types::IndexId, TypeLowerError> {
    match arg {
        GenericArgExpr::Size(figura) => {
            crate::lower_figura_expr(figura, resolver, types).map_err(type_lower_error_from_message)
        }
        GenericArgExpr::Type(TypeExpr {
            kind: TypeExprKind::Infer,
            ..
        }) => {
            let var = types.fresh_index_infer_var();
            Ok(types.intern_index(IndexExpr::Infer(var)))
        }
        GenericArgExpr::Name(ident) => lower_named_index_ident(ident, resolver, types),
        // The parser can retain a bare index name as `Type(Named(...))` in a
        // capacity slot. This shape also admits natural digit spellings; the
        // `Name` arm above accepts only a declared index parameter.
        GenericArgExpr::Type(TypeExpr {
            kind: TypeExprKind::Named(ident, nested),
            ..
        }) if nested.is_empty() => {
            if let Some(value) = radix_types::parse_natural_capacity(interner.resolve(ident.name)) {
                return Ok(types.intern_index(IndexExpr::Literal(value)));
            }
            lower_named_index_ident(ident, resolver, types)
        }
        GenericArgExpr::Type(_)
        | GenericArgExpr::Policy { .. }
        | GenericArgExpr::PolicyInfer { .. } => {
            Err(TypeLowerError::Issue(ISSUE_FIGURA_TYPE_PARAM_IN_INDEX))
        }
        GenericArgExpr::Range(_) => Err(TypeLowerError::Issue(WidthLowerIssue::RANGED_ARITY)),
    }
}

/// Intern a visible index parameter by its symbol, or explain a wrong-kind name.
///
/// A type parameter has its own issue; missing names and other value kinds are
/// rejected as non-natural capacities. This does not evaluate local values.
fn lower_named_index_ident(
    ident: &radix_syntax::Ident,
    resolver: &Resolver,
    types: &mut TypeTable,
) -> Result<radix_types::IndexId, TypeLowerError> {
    let kind = resolver
        .lookup(ident.name)
        .and_then(|def_id| resolver.get_symbol(def_id))
        .map(|symbol| symbol.kind);
    match kind {
        Some(SymbolKind::IndexParam) => Ok(types.intern_index(IndexExpr::Param(ident.name))),
        Some(SymbolKind::TypeParam) => Err(TypeLowerError::Issue(ISSUE_FIGURA_TYPE_PARAM_IN_INDEX)),
        _ => Err(TypeLowerError::Issue(ISSUE_BOUNDED_CAPACITY_NOT_NATURAL)),
    }
}

/// Preserve an applied argument's type-versus-size tag in the semantic arena.
///
/// Explicit sizes lower as indices. A bare `Name` uses index kind when visible;
/// other names and explicit `Type` shapes lower as types, including type holes.
/// This classifies syntax but does not bind arguments to declaration descriptors.
pub(super) fn lower_applied_arg(
    arg: &GenericArgExpr,
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<AppliedArg, TypeLowerError> {
    match arg {
        GenericArgExpr::Size(_) => {
            lower_generic_index_arg(arg, resolver, interner, types).map(AppliedArg::Size)
        }
        GenericArgExpr::Type(ty) if matches!(ty.kind, TypeExprKind::Infer) => {
            lower_type_expr(ty, resolver, interner, types).map(AppliedArg::Type)
        }
        GenericArgExpr::Name(ident) => {
            let is_index = resolver
                .lookup(ident.name)
                .and_then(|def_id| resolver.get_symbol(def_id))
                .is_some_and(|symbol| symbol.kind == SymbolKind::IndexParam);
            if is_index {
                lower_generic_index_arg(arg, resolver, interner, types).map(AppliedArg::Size)
            } else {
                lower_generic_type_arg(arg, resolver, interner, types).map(AppliedArg::Type)
            }
        }
        GenericArgExpr::Type(ty) => {
            lower_type_expr(ty, resolver, interner, types).map(AppliedArg::Type)
        }
        GenericArgExpr::Policy { name, .. } => {
            let is_policy_param = resolver
                .lookup(name.name)
                .and_then(|def_id| resolver.get_symbol(def_id))
                .is_some_and(|symbol| symbol.kind == SymbolKind::PolicyParam);
            let policy = if is_policy_param {
                radix_types::GenericPolicyArg::Param(name.name)
            } else {
                radix_types::GenericPolicyArg::Policy(name.name)
            };
            Ok(AppliedArg::Policy(policy))
        }
        GenericArgExpr::PolicyInfer { .. } => Ok(AppliedArg::Policy(
            radix_types::GenericPolicyArg::Infer(types.fresh_policy_var()),
        )),
        GenericArgExpr::Range(_) => Err(TypeLowerError::Issue(WidthLowerIssue::RANGED_ARITY)),
    }
}

/// Look up an unshadowed module-level static size snapshot for type-position bounds.
///
/// A generic type or size parameter shadows a module static of the same spelling and
/// has no snapshot here, leaving it refused as non-constant.
pub(super) fn resolve_static_size_for_type(
    resolver: &Resolver,
    symbol: radix_lexer::Symbol,
) -> Option<u64> {
    let shadowed_by_generic = resolver
        .lookup(symbol)
        .and_then(|def_id| resolver.get_symbol(def_id))
        .is_some_and(|entry| matches!(entry.kind, SymbolKind::TypeParam | SymbolKind::IndexParam));
    if shadowed_by_generic {
        None
    } else {
        resolver.module_static_size(symbol)
    }
}

/// Pre-intern any symbolic `magnitudo` parameter bounds of a ranged policy integer type.
///
/// Interning before the ranged lowering call lets the lookup callback stay read-only
/// while `types` is mutably borrowed; a literal snapshot still wins in `size_value`.
fn collect_range_size_indices(
    params: &[GenericArgExpr],
    resolver: &Resolver,
    types: &mut TypeTable,
) -> Vec<(radix_lexer::Symbol, radix_types::IndexId)> {
    let mut size_indices = Vec::new();
    let [_, GenericArgExpr::Range(range)] = params else {
        return size_indices;
    };
    for bound in [&range.lo, &range.hi] {
        let name = match bound {
            radix_syntax::RangeBoundExpr::Name { name, .. }
            | radix_syntax::RangeBoundExpr::Affine { name, .. } => name,
            _ => continue,
        };
        let is_index_param = resolver
            .lookup(name.name)
            .and_then(|def_id| resolver.get_symbol(def_id))
            .is_some_and(|entry| entry.kind == SymbolKind::IndexParam);
        if is_index_param {
            size_indices.push((name.name, types.intern_index(IndexExpr::Param(name.name))));
        }
    }
    size_indices
}

/// Lower a policy-integer type head (`saturatus`, `exactus`, `modulus`).
fn lower_policy_int_type(
    policy: radix_types::IntPolicy,
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let size_indices = collect_range_size_indices(params, resolver, types);
    let mut ranged_issue = None;
    let mut static_lookup =
        |ident: &radix_syntax::Ident| resolve_static_size_for_type(resolver, ident.name);
    let mut index_lookup = |ident: &radix_syntax::Ident| {
        size_indices
            .iter()
            .find(|(name, _)| *name == ident.name)
            .map(|(_, index)| *index)
    };
    if let Some(ty) = crate::numeric_width::lower_ranged_word_with_sizes(
        policy,
        params,
        interner,
        types,
        &mut static_lookup,
        &mut index_lookup,
        &mut |issue| {
            ranged_issue.get_or_insert(issue);
        },
    ) {
        return match ranged_issue {
            Some(issue) => Err(TypeLowerError::Issue(issue.issue())),
            None => Ok(ty),
        };
    }

    let Some(type_params) = generic_type_exprs(params) else {
        return Err(TypeLowerError::Issue(
            "generic_size_argument_in_type_position",
        ));
    };
    let mut error = None;
    let ty = match policy {
        radix_types::IntPolicy::Saturating => crate::numeric_width::lower_saturating_word(
            &type_params,
            interner,
            types,
            &mut |issue| error = Some(issue),
        ),
        radix_types::IntPolicy::Trapping => {
            crate::numeric_width::lower_trapping_word(&type_params, interner, types, &mut |issue| {
                error = Some(issue)
            })
        }
        radix_types::IntPolicy::Wrapping => {
            crate::numeric_width::lower_modular_word(&type_params, interner, types, &mut |issue| {
                error = Some(issue)
            })
        }
    };
    if let Some(issue) = error {
        return Err(TypeLowerError::Issue(issue.issue()));
    }
    Ok(ty)
}

/// Lower a primitive type head, handling bounded `ascii`/`textus` and precision-marked `instans`.
fn lower_primitive_named_type(
    prim: Primitive,
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    // Bounded text/ascii capacities are index arguments, so they
    // must bypass the width/type-only generic argument path.
    if matches!(prim, Primitive::Ascii | Primitive::String) {
        return lower_bounded_primitive(prim, params, resolver, interner, types);
    }
    let Some(type_params) = generic_type_exprs(params) else {
        if matches!(
            prim,
            Primitive::Int
                | Primitive::Signed
                | Primitive::Unsigned
                | Primitive::Float
                | Primitive::Instant
        ) {
            return Err(TypeLowerError::Issue(
                "generic_size_argument_in_type_position",
            ));
        }
        return Err(TypeLowerError::Issue(ISSUE_PRIMITIVE_PARAMS));
    };
    if matches!(prim, Primitive::Instant) {
        let mut error = None;
        let ty = crate::instant_precision::lower_sized_instans(
            &type_params,
            interner,
            types,
            &mut |message| {
                error = Some(message.to_owned());
            },
        );
        if let Some(message) = error {
            return Err(type_lower_error_from_message(&message));
        }
        return Ok(ty);
    }
    if !params.is_empty() {
        return Err(TypeLowerError::Issue(ISSUE_PRIMITIVE_PARAMS));
    }
    Ok(types.primitive(prim))
}

/// Lower a builtin collection head (`lista`, `queue`, `stack`, `tabula`, etc.).
fn lower_collection_named_type(
    collection: CollectionKind,
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    if collection == CollectionKind::List {
        return lower_list_type(params, resolver, interner, types);
    }
    if matches!(collection, CollectionKind::Queue | CollectionKind::Stack) {
        return lower_queue_stack_type(collection, params, resolver, interner, types);
    }
    if collection == CollectionKind::Heap {
        let (element, capacity, direction) =
            crate::heap_type::slots(params, interner).map_err(TypeLowerError::Issue)?;
        let element = lower_generic_type_arg(element, resolver, interner, types)?;
        if !crate::heap_type::orderable(types, element) {
            let display = crate::format_type::format_faber_type(element, types, interner, &|def| {
                format!("type#{}", def.0)
            });
            return Err(TypeLowerError::HeapElementUnordered(display));
        }
        let capacity = capacity
            .map(|shape| {
                crate::lower_figura_expr(shape, resolver, types)
                    .ok()
                    .filter(|index| {
                        matches!(
                            types.get_index(*index),
                            IndexExpr::Literal(_) | IndexExpr::Param(_)
                        )
                    })
                    .ok_or(TypeLowerError::Issue(ISSUE_BOUNDED_CAPACITY_NOT_NATURAL))
            })
            .transpose()?;
        return Ok(types.heap(element, capacity, direction));
    }
    if !collection.accepts_arity(params.len()) {
        return Err(TypeLowerError::CollectionArity(collection));
    }
    let lowered = params
        .iter()
        .map(|param| lower_generic_type_arg(param, resolver, interner, types))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(collection.lower(types, &lowered))
}

/// Lower `intervallum<T>` or stepped `intervallum<T, S>`.
fn lower_intervallum_named_type(
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    if params.len() != 1 && params.len() != 2 {
        return Err(TypeLowerError::Issue(ISSUE_INTERVALLUM_ARITY));
    }
    let bound = lower_generic_type_arg(&params[0], resolver, interner, types)?;
    if !crate::is_intervallum_bound_type(types, bound) {
        return Err(TypeLowerError::Issue(ISSUE_INTERVALLUM_BOUND));
    }
    let Some(step_arg) = params.get(1) else {
        return Ok(types.intervallum(bound));
    };
    let step = intervallum_step_index(step_arg, types).map_err(TypeLowerError::Issue)?;
    if !is_integer_intervallum_bound(types, bound) {
        return Err(TypeLowerError::Issue(
            ISSUE_INTERVALLUM_STEP_BOUND_NOT_INTEGER,
        ));
    }
    Ok(types.intervallum_with_step(bound, step))
}

/// Lower explicit `verba<N>` or `paginae<N>` storage-count types.
fn lower_words_or_pages_named_type(
    is_words: bool,
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let [arg] = params else {
        return Err(TypeLowerError::Issue(ISSUE_PRIMITIVE_PARAMS));
    };
    let static_name = match arg {
        GenericArgExpr::Size(ShapeExpr::Var(ident)) | GenericArgExpr::Name(ident) => Some(ident),
        GenericArgExpr::Size(ShapeExpr::Lift(extent)) => match &**extent {
            radix_syntax::LiftExtent::Name(ident) => Some(ident),
            _ => None,
        },
        GenericArgExpr::Type(TypeExpr {
            kind: TypeExprKind::Named(ident, nested),
            ..
        }) if nested.is_empty() => Some(ident),
        _ => None,
    };
    let count = if let Some(value) =
        static_name.and_then(|ident| resolve_static_size_for_type(resolver, ident.name))
    {
        types.intern_index(IndexExpr::Literal(value))
    } else {
        lower_generic_index_arg(arg, resolver, interner, types)?
    };
    let (max, issue) = if is_words {
        (
            radix_types::numeric_width::MAX_WORDS_COUNT,
            "words_count_out_of_range",
        )
    } else {
        (
            radix_types::numeric_width::MAX_PAGES_COUNT,
            "pages_count_out_of_range",
        )
    };
    if let IndexExpr::Literal(n) = types.get_index(count)
        && (*n == 0 || *n > max)
    {
        return Err(TypeLowerError::CountRange { issue, count: *n });
    }
    if is_words {
        match radix_types::evaluate_index_dimension(count, types) {
            Ok(Some(n)) => {
                let Some(width) = radix_types::BitsWidth::from_word_count(n) else {
                    return Err(TypeLowerError::CountRange { issue, count: n });
                };
                Ok(types.bits(width))
            }
            Ok(None) => {
                let scaled = radix_types::scale_index(types, count, 32)
                    .map_err(|_| TypeLowerError::CountRange { issue, count: 0 })?;
                Ok(types.symbolic_bits(scaled))
            }
            Err(_) => Err(TypeLowerError::CountRange { issue, count: 0 }),
        }
    } else {
        Ok(types.pages(count))
    }
}

/// Lower `sermo<Opener, Reply>` typed dialog handle.
fn lower_sermo_type(
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let Some(def_id) = crate::builtins::frame_types::sermo_def_id(resolver) else {
        return Err(TypeLowerError::Issue(ISSUE_SERMO_MISSING_BUILTIN));
    };
    let [opener, reply] = params else {
        return Err(TypeLowerError::Issue(ISSUE_SERMO_ARITY));
    };
    let opener = lower_generic_type_arg(opener, resolver, interner, types)?;
    let reply = lower_generic_type_arg(reply, resolver, interner, types)?;
    Ok(crate::builtins::frame_types::sermo_typed_type_id(
        types, def_id, opener, reply,
    ))
}

/// Lower `scrinium` or `scrinium<Payload>` frame container type.
fn lower_scrinium_type(
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let Some(def_id) = crate::builtins::frame_types::scrinium_def_id(resolver) else {
        return Err(TypeLowerError::Issue(ISSUE_SCRINIUM_MISSING_BUILTIN));
    };
    let payload_ty = match params {
        [] => types.primitive(Primitive::Value),
        [payload] => lower_generic_type_arg(payload, resolver, interner, types)?,
        _ => return Err(TypeLowerError::Issue(ISSUE_SCRINIUM_ARITY)),
    };
    Ok(crate::builtins::frame_types::scrinium_payload_type_id(
        types, def_id, payload_ty,
    ))
}

/// Lower `complexus<F>`, validating that the component is a binary float.
fn lower_complexus_type(
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    if params.len() != 1 {
        return Err(TypeLowerError::Issue("complex_arity"));
    }
    let GenericArgExpr::Type(param) = &params[0] else {
        return Err(TypeLowerError::Issue("complex_component_not_binary_float"));
    };
    if matches!(param.kind, TypeExprKind::UnionHole) {
        return Err(TypeLowerError::Issue("complex_component_not_binary_float"));
    }
    let component = lower_type_expr(param, resolver, interner, types)?;
    match radix_types::validate_complex_component(types, component) {
        Ok(_) => Ok(types.complex(component)),
        Err(issue) => Err(TypeLowerError::Issue(
            crate::passes::typecheck::complex::complex_component_issue_name(issue),
        )),
    }
}

/// Lower `iuncta<...>` tuple types.
fn lower_iuncta_type(
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let mut elements = Vec::with_capacity(params.len());
    for arg in params {
        let GenericArgExpr::Type(param) = arg else {
            return Err(TypeLowerError::Issue("iuncta_type_arg_shape"));
        };
        if matches!(param.kind, TypeExprKind::UnionHole) {
            return Err(TypeLowerError::Issue("iuncta_union_type_arg_unsupported"));
        }
        elements.push(lower_type_expr(param, resolver, interner, types)?);
    }
    Ok(types.tuple(elements))
}

/// Lower `ratio<...>` labeled structural record types.
fn lower_ratio_type(
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let mut fields = Vec::with_capacity(params.len());
    for arg in params {
        let GenericArgExpr::Type(param) = arg else {
            continue;
        };
        let Some(label) = param.iuncta_label.as_ref() else {
            continue;
        };
        let field_ty = lower_type_expr(param, resolver, interner, types)?;
        fields.push((label.name, field_ty));
    }
    Ok(types.record(fields))
}

/// Return the incomplete/missing-shape issue for an unparsed tensor-family head.
fn incomplete_tensor_family_issue(
    family: TensorFamilyKind,
    empty_params: bool,
) -> Option<&'static str> {
    let (incomplete, missing_shape) = match family {
        TensorFamilyKind::Atomic => (ISSUE_ATOMIC_INCOMPLETE, ISSUE_ATOMIC_ARITY),
        TensorFamilyKind::Tensor => (ISSUE_TENSOR_INCOMPLETE, ISSUE_TENSOR_MISSING_FIGURA),
        TensorFamilyKind::Sparse => (ISSUE_SPARSA_INCOMPLETE, ISSUE_SPARSA_MISSING_FIGURA),
        TensorFamilyKind::Matrix => (ISSUE_MATRIX_INCOMPLETE, ISSUE_MATRIX_MISSING_FIGURA),
        TensorFamilyKind::Vector | TensorFamilyKind::Range => return None,
    };
    Some(if empty_params {
        incomplete
    } else {
        missing_shape
    })
}

/// Lower structural, frame, complex, or incomplete tensor-family builtin heads after the
/// type-only generic-argument check.
fn lower_post_guard_builtin_type(
    head: Option<BuiltinTypeHead>,
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Option<Result<TypeId, TypeLowerError>> {
    match head? {
        BuiltinTypeHead::TensorFamily(family) => {
            incomplete_tensor_family_issue(family, params.is_empty())
                .map(|issue| Err(TypeLowerError::Issue(issue)))
        }
        // A dynamic SQL row is structural: column names map to `valor` rather
        // than introducing a separate nominal declaration.
        BuiltinTypeHead::Series => {
            if !params.is_empty() {
                return Some(Err(TypeLowerError::Issue(ISSUE_SERIES_PARAMS)));
            }
            let text = types.primitive(Primitive::String);
            let value = types.primitive(Primitive::Value);
            Some(Ok(types.map(text, value)))
        }
        BuiltinTypeHead::Channel if !params.is_empty() => {
            Some(lower_sermo_type(params, resolver, interner, types))
        }
        BuiltinTypeHead::Channel => resolver
            .builtin_sermo_def_id()
            .map(|def_id| lower_def_id_type(def_id, params, resolver, interner, types)),
        BuiltinTypeHead::Status => resolver
            .builtin_status_def_id()
            .map(|def_id| lower_def_id_type(def_id, params, resolver, interner, types)),
        BuiltinTypeHead::SendView => resolver
            .builtin_meus_def_id()
            .map(|def_id| lower_def_id_type(def_id, params, resolver, interner, types)),
        BuiltinTypeHead::ReceiveView => resolver
            .builtin_tuus_def_id()
            .map(|def_id| lower_def_id_type(def_id, params, resolver, interner, types)),
        BuiltinTypeHead::Template => resolver
            .builtin_forma_def_id()
            .map(|def_id| lower_def_id_type(def_id, params, resolver, interner, types)),
        BuiltinTypeHead::Trapped => resolver
            .builtin_trapped_def_id()
            .map(|def_id| lower_def_id_type(def_id, params, resolver, interner, types)),
        BuiltinTypeHead::Error => interner
            .lookup(BuiltinTypeHead::Error.canonical_name())
            .and_then(|sym| resolver.lookup_type(sym))
            .filter(|def_id| def_id.is_builtin())
            .map(|def_id| lower_def_id_type(def_id, params, resolver, interner, types)),
        BuiltinTypeHead::Frame => Some(lower_scrinium_type(params, resolver, interner, types)),
        BuiltinTypeHead::Complex => Some(lower_complexus_type(params, resolver, interner, types)),
        BuiltinTypeHead::Tuple => Some(lower_iuncta_type(params, resolver, interner, types)),
        BuiltinTypeHead::Record => Some(lower_ratio_type(params, resolver, interner, types)),
        _ => None,
    }
}

/// Lower a resolved `DefId` (user-declared or compiler-registered nominal) with any generic arguments.
fn lower_def_id_type(
    def_id: crate::DefId,
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let Some(symbol) = resolver.get_symbol(def_id) else {
        return Err(TypeLowerError::Issue(ISSUE_MISSING_TYPE_SYMBOL_INFO));
    };

    let base = match symbol.kind {
        SymbolKind::Struct => types.intern(Type::Struct(def_id)),
        SymbolKind::Enum => types.intern(Type::Enum(def_id)),
        SymbolKind::Interface => types.intern(Type::Interface(def_id)),
        SymbolKind::TypeAlias => match resolver.resolved_builtin_alias(def_id, types) {
            Some(alias_ty) => {
                let body = crate::index::freshen_alias_index_holes(types, alias_ty);
                types.intern(Type::Alias(def_id, body))
            }
            None => return Err(TypeLowerError::UnboundAlias),
        },
        SymbolKind::TypeParam => types.intern(Type::Param(symbol.name)),
        SymbolKind::Schema => {
            // Reuse the nominal carrier for type arguments, but retain the
            // Schema symbol kind: relational column metadata is stored in the
            // resolver, not in a struct field table. This does not construct a value.
            types.intern(Type::Struct(def_id))
        }
        SymbolKind::Space => types.intern(Type::Error),
        _ => return Err(TypeLowerError::Issue(ISSUE_TYPE_NAME_NOT_TYPE)),
    };

    if params.is_empty() {
        return Ok(base);
    }

    let args = params
        .iter()
        .map(|param| lower_applied_arg(param, resolver, interner, types))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(types.intern(Type::Applied(base, args)))
}

/// Lower a user-declared or selectively imported nominal type head and its arguments.
fn lower_declared_named_type(
    name: &radix_syntax::Ident,
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    let Some(def_id) = resolver.lookup_type(name.name) else {
        if let Some(type_id) = resolver.lookup_selective_import_type(name.name) {
            return lower_selective_import_type(type_id, params, resolver, interner, types);
        }
        return Err(TypeLowerError::Issue(ISSUE_UNKNOWN_TYPE_NAME));
    };

    lower_def_id_type(def_id, params, resolver, interner, types)
}

/// Return an imported type ID unchanged, or intern its written application arguments.
///
/// The base must already belong to `types`; no payload is loaded or remapped here. This
/// preserves the same imported head as qualified lookup, but does not itself check export
/// membership, declaration arity/defaults, or generic constraints. Argument-lowering errors
/// propagate with any partial arena allocations retained.
fn lower_selective_import_type(
    type_id: TypeId,
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    if params.is_empty() {
        return Ok(type_id);
    }
    let args = params
        .iter()
        .map(|param| lower_applied_arg(param, resolver, interner, types))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(types.intern(Type::Applied(type_id, args)))
}

/// Lower a builtin application or a nominal type head in the current environment.
///
/// Builtin families must run before general nominal lookup: capacity, precision,
/// range policy, and interval-step slots are not interchangeable type arguments.
/// A resolved alias keeps its identity around its body; every stored index
/// inference hole in that body freshens per use through
/// `freshen_alias_index_holes`, so one use's solve cannot lock another. A
/// still-untyped alias yields `UnboundAlias` for fixed-point
/// retry. Nominal applications retain ordered argument tags without substituting the body,
/// applying declaration defaults, or checking all generic bounds here. After the builtin
/// special cases, the type-only argument guard rejects explicit size/range arguments even
/// for nominal heads; bare names that denote index parameters can still reach tagging.
pub(super) fn lower_named_type(
    name: &radix_syntax::Ident,
    head: Option<BuiltinTypeHead>,
    params: &[GenericArgExpr],
    resolver: &Resolver,
    interner: &Interner,
    types: &mut TypeTable,
) -> Result<TypeId, TypeLowerError> {
    // Consult user-declared, type-parameter, and selectively imported bindings
    // under the authored identifier before dispatching to any built-in head.
    if resolver.has_user_type_binding(name.name) {
        return lower_declared_named_type(name, params, resolver, interner, types);
    }

    let name_str = interner.resolve(name.name);

    match head {
        Some(BuiltinTypeHead::Rational) => {
            return if params.is_empty() {
                Ok(resolver
                    .lookup_type(name.name)
                    .and_then(|id| resolver.resolved_builtin_alias(id, types))
                    .unwrap_or_else(|| types.rational()))
            } else {
                Err(TypeLowerError::Issue(ISSUE_PRIMITIVE_PARAMS))
            };
        }
        Some(BuiltinTypeHead::IntPolicy(policy)) => {
            return lower_policy_int_type(policy, params, resolver, interner, types);
        }
        Some(BuiltinTypeHead::Primitive(prim)) => {
            return lower_primitive_named_type(prim, params, resolver, interner, types);
        }
        Some(BuiltinTypeHead::Signed) => {
            return lower_primitive_named_type(
                Primitive::Signed,
                params,
                resolver,
                interner,
                types,
            );
        }
        Some(BuiltinTypeHead::Unsigned) => {
            return lower_primitive_named_type(
                Primitive::Unsigned,
                params,
                resolver,
                interner,
                types,
            );
        }
        Some(BuiltinTypeHead::Decimal) => {
            return lower_primitive_named_type(
                Primitive::Decimal,
                params,
                resolver,
                interner,
                types,
            );
        }
        Some(BuiltinTypeHead::Collection(collection)) => {
            return lower_collection_named_type(collection, params, resolver, interner, types);
        }
        // `intervallum<T, S>` takes a type bound and an optional compile-time
        // natural step. Its second argument is not a type position, so this arm
        // sits ahead of the type-only generic-argument guard below; the step shape
        // is validated when the type is lowered.
        Some(BuiltinTypeHead::TensorFamily(TensorFamilyKind::Range)) => {
            return lower_intervallum_named_type(params, resolver, interner, types);
        }
        Some(BuiltinTypeHead::Words) => {
            return lower_words_or_pages_named_type(true, params, resolver, interner, types);
        }
        Some(BuiltinTypeHead::Pages) => {
            return lower_words_or_pages_named_type(false, params, resolver, interner, types);
        }
        Some(BuiltinTypeHead::Bits) => {
            return Err(TypeLowerError::Issue(
                crate::numeric_width::WidthLowerIssue::BARE_BITS_REQUIRES_WIDTH,
            ));
        }
        _ => {}
    }

    let Some(type_params) = generic_type_exprs(params) else {
        return Err(TypeLowerError::Issue(
            "generic_size_argument_in_type_position",
        ));
    };
    let mut width_error = None;
    if let Some(ty) = crate::numeric_width::lower_standalone_width_type(
        name_str,
        &type_params,
        types,
        &mut |issue| {
            width_error = Some(issue);
        },
    ) {
        return match width_error {
            Some(issue) => Err(TypeLowerError::Issue(issue.issue())),
            None => Ok(ty),
        };
    }

    if let Some(result) = lower_post_guard_builtin_type(head, params, resolver, interner, types) {
        return result;
    }

    lower_declared_named_type(name, params, resolver, interner, types)
}
