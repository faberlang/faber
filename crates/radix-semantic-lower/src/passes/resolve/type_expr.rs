//! AST type-expression name checking before HIR lowering.
//!
//! This submodule checks source type names, extents, precision markers, and capacity
//! slots without interning semantic `TypeId` values. Declaration-type lowering for
//! aliases, generic defaults, and schemas lives in [`super::lower_types`].

use crate::{CollectionKind, Primitive, Resolver, SemanticError, SemanticErrorKind, SymbolKind};
use radix_lexer::Interner;
use radix_syntax::{GenericArgExpr, ShapeExpr, TypeExpr, TypeExprKind};
use radix_types::{BuiltinTypeHead, TensorFamilyKind};

use super::named_types::resolve_static_size_for_type;
use super::{
    ISSUE_ASCII_FORMAT_HINT_NOT_CAPACITY, ISSUE_ATOMIC_ARITY, ISSUE_ATOMIC_INCOMPLETE,
    ISSUE_BOUNDED_CAPACITY_NOT_NATURAL, ISSUE_CAPACITY_HOLE_REQUIRES_SIZE,
    ISSUE_FIGURA_NOT_INDEX_PARAM, ISSUE_FIGURA_TYPE_PARAM_IN_INDEX, ISSUE_FIGURA_UNKNOWN_INDEX,
    ISSUE_MATRIX_INCOMPLETE, ISSUE_MATRIX_MISSING_FIGURA, ISSUE_NAME_NOT_TYPE,
    ISSUE_PRECISION_MARKER_PARAMS, ISSUE_PRECISION_MARKER_SHAPE, ISSUE_PRIMITIVE_PARAMS,
    ISSUE_QUALIFIED_TYPE_MIDDLE_NOT_NAMESPACE, ISSUE_QUALIFIED_TYPE_NOT_EXPORTED,
    ISSUE_QUALIFIED_TYPE_PREFIX_NOT_NAMESPACE, ISSUE_SPARSA_INCOMPLETE,
    ISSUE_SPARSA_MISSING_FIGURA, ISSUE_TENSOR_INCOMPLETE, ISSUE_TENSOR_MISSING_FIGURA,
    ISSUE_UNKNOWN_NAMESPACE, ISSUE_UNKNOWN_QUALIFIED_TYPE, ISSUE_UNKNOWN_TYPE,
    ISSUE_VECTOR_INCOMPLETE, ISSUE_VECTOR_MISSING_WIDTH, instans_precision_marker_error,
    lowering_error, type_mismatch_error, undefined_type_error, unknown_type_name_error,
};

/// Identify a vector lane count that lacks the explicit extent marker.
///
/// Literals, names, and bare holes in the long vector form require `size`. The
/// width-prefixed `vf32`/`vf32[_]` forms and a spelled lift or tuple extent are not
/// bare counts; their shape restrictions are checked separately.
fn vector_width_is_bare_count(figura: &radix_syntax::ShapeExpr) -> bool {
    matches!(
        figura,
        ShapeExpr::Infer
            | ShapeExpr::Literal(_)
            | ShapeExpr::Var(_)
            | ShapeExpr::Add(..)
            | ShapeExpr::Subtract(..)
            | ShapeExpr::Divide(..)
    )
}

/// Check names and explicit marker forms within a source type expression.
///
/// This is a lexical walk, not the declaration-type lowerer in `lower_types`. Holes are
/// accepted without inference, and many arity/shape checks wait until a type is lowered.
/// Special heads distinguish type, extent, precision, and capacity positions so
/// marker spellings are not incorrectly looked up as nominal type declarations.
pub(super) fn resolve_type_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    ty: &TypeExpr,
    errors: &mut Vec<SemanticError>,
) {
    match &ty.kind {
        TypeExprKind::Infer | TypeExprKind::FieldListHole | TypeExprKind::UnionHole => {}
        TypeExprKind::Point(space) => resolve_space_expr(resolver, interner, space, errors),
        TypeExprKind::Field {
            domain, element, ..
        } => {
            resolve_space_expr(resolver, interner, domain, errors);
            resolve_type_expr(resolver, interner, element, errors);
        }
        TypeExprKind::Vector(elem, figura) => {
            resolve_vector_type_expr(resolver, interner, ty, elem, figura, errors);
        }
        TypeExprKind::Tensor(elem, figura)
        | TypeExprKind::Matrix(elem, figura)
        | TypeExprKind::Sparse(elem, figura) => {
            resolve_type_expr(resolver, interner, elem, errors);
            resolve_figura_expr(resolver, interner, figura, errors);
        }
        TypeExprKind::ParamInt { width, .. }
        | TypeExprKind::ParamBits { width }
        | TypeExprKind::ParamWords { count: width }
        | TypeExprKind::ParamPages { count: width } => {
            resolve_figura_expr(resolver, interner, width, errors);
        }
        TypeExprKind::ParamFloat { sign, exp, mant } => {
            if let Some(sign) = sign {
                resolve_figura_expr(resolver, interner, sign, errors);
            }
            resolve_figura_expr(resolver, interner, exp, errors);
            resolve_figura_expr(resolver, interner, mant, errors);
        }
        TypeExprKind::ParamDecimal { width, scale } => {
            if let Some(width) = width {
                resolve_figura_expr(resolver, interner, width, errors);
            }
            resolve_figura_expr(resolver, interner, scale, errors);
        }
        TypeExprKind::Atomic(elem) => resolve_type_expr(resolver, interner, elem, errors),
        TypeExprKind::AsyncCursor(item, alternate) => {
            resolve_type_expr(resolver, interner, item, errors);
            if let Some(alternate) = alternate {
                resolve_type_expr(resolver, interner, alternate, errors);
            }
        }
        TypeExprKind::PromiseFailable(success, alternate) => {
            resolve_type_expr(resolver, interner, success, errors);
            resolve_type_expr(resolver, interner, alternate, errors);
        }
        TypeExprKind::Named(name, params) => {
            resolve_named_type_expr(
                resolver,
                interner,
                name,
                ty.builtin_head.map(BuiltinTypeHead::from_syntax),
                params,
                errors,
            );
        }
        TypeExprKind::Qualified(path, params) => {
            resolve_qualified_type_path(resolver, interner, path, errors);
            resolve_generic_args(resolver, interner, params, errors);
        }
        TypeExprKind::Func(func) => resolve_func_type_expr(resolver, interner, func, errors),
        TypeExprKind::Union(members) | TypeExprKind::Intersection(members) => {
            for member in members {
                resolve_type_expr(resolver, interner, member, errors);
            }
        }
    }
}

/// Resolve a vector type expression, requiring an explicit `size` marker on long forms.
fn resolve_vector_type_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    ty: &TypeExpr,
    elem: &TypeExpr,
    figura: &ShapeExpr,
    errors: &mut Vec<SemanticError>,
) {
    resolve_type_expr(resolver, interner, elem, errors);
    if ty.form == radix_syntax::TypeFormLevel::LONG && vector_width_is_bare_count(figura) {
        let issue = if matches!(figura, ShapeExpr::Infer) {
            ISSUE_CAPACITY_HOLE_REQUIRES_SIZE
        } else {
            crate::numeric_width::WidthLowerIssue::VECTOR_WIDTH_NEEDS_SIZE
        };
        errors.push(lowering_error(issue, ty.span));
    }
    resolve_figura_expr(resolver, interner, figura, errors);
}

/// Resolve a function type expression's parameter, return, and error type annotations.
fn resolve_func_type_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    func: &radix_syntax::FuncTypeExpr,
    errors: &mut Vec<SemanticError>,
) {
    for param in &func.params {
        resolve_type_expr(resolver, interner, param, errors);
    }
    resolve_type_expr(resolver, interner, &func.ret, errors);
    // The error type in a Func type expression must be name-resolved
    // too; otherwise an unknown type name in the error position is
    // silently accepted.
    if let Some(err_ty) = &func.err {
        super::stmt::resolve_failure_type(resolver, interner, err_ty, errors);
    }
}

/// Resolve a named type expression's head and head-specific generic arguments.
fn resolve_named_type_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    name: &radix_syntax::Ident,
    builtin_head: Option<BuiltinTypeHead>,
    params: &[GenericArgExpr],
    errors: &mut Vec<SemanticError>,
) {
    let builtin_head = if resolver.has_user_type_binding(name.name) {
        None
    } else {
        builtin_head
    };
    resolve_type_ident_with_head(resolver, interner, name, builtin_head, errors);
    match builtin_head {
        Some(BuiltinTypeHead::Primitive(prim))
            if resolve_primitive_type_params(resolver, interner, prim, name, params, errors) =>
        {
            return;
        }
        Some(BuiltinTypeHead::Words | BuiltinTypeHead::Pages) => {
            resolve_words_or_pages_type_params(resolver, interner, name, params, errors);
            return;
        }
        Some(BuiltinTypeHead::Bits) => {
            resolve_generic_args(resolver, interner, params, errors);
            errors.push(lowering_error(
                crate::numeric_width::WidthLowerIssue::BARE_BITS_REQUIRES_WIDTH,
                name.span,
            ));
            return;
        }
        Some(BuiltinTypeHead::Complex) => {
            resolve_generic_args(resolver, interner, params, errors);
            return;
        }
        Some(BuiltinTypeHead::TensorFamily(TensorFamilyKind::Range)) => {
            // The first argument is the bound type; the optional second is
            // the compile-time step, which the type-lowering sites validate
            // by shape. A bare name there is not an unknown type — it is
            // `intervallum_step_must_be_constant`.
            if let Some(bound) = params.first() {
                resolve_generic_arg(resolver, interner, bound, errors);
            }
            return;
        }
        Some(BuiltinTypeHead::Collection(collection)) => {
            resolve_collection_type_params(
                resolver, interner, collection, name.span, params, errors,
            );
            return;
        }
        // Tensor-family heads report incomplete/shape errors after their
        // arguments resolve, so unknown element types are reported too.
        Some(BuiltinTypeHead::TensorFamily(family)) => {
            if let Some((incomplete, missing_shape)) = tensor_family_head_issues(family) {
                resolve_generic_args(resolver, interner, params, errors);
                let issue = if params.is_empty() {
                    incomplete
                } else {
                    missing_shape
                };
                errors.push(type_mismatch_error(issue, name.span));
                return;
            }
        }
        _ => {}
    }
    resolve_generic_args(resolver, interner, params, errors);
}

/// Check special parameter rules for `instans`, `ascii`, and `textus`.
///
/// Returns `true` when this primitive owns specialized argument validation and the
/// caller should not run ordinary generic-argument resolution.
fn resolve_primitive_type_params(
    resolver: &Resolver,
    interner: &Interner,
    prim: Primitive,
    name: &radix_syntax::Ident,
    params: &[GenericArgExpr],
    errors: &mut Vec<SemanticError>,
) -> bool {
    match prim {
        Primitive::Instant => {
            for param in params {
                validate_instans_precision_param(interner, param, errors);
            }
            true
        }
        Primitive::Ascii | Primitive::String => {
            match params {
                [] => {}
                [capacity]
                    if prim == Primitive::Ascii
                        && named_type_is_ascii_format_hint(capacity, interner) =>
                {
                    errors.push(lowering_error(
                        ISSUE_ASCII_FORMAT_HINT_NOT_CAPACITY,
                        generic_arg_span(capacity),
                    ));
                }
                [capacity] => {
                    validate_count_param(
                        resolver,
                        interner,
                        capacity,
                        crate::numeric_width::WidthLowerIssue::CAPACITY_NEEDS_SIZE,
                        true,
                        name.span,
                        errors,
                    );
                }
                _ => errors.push(lowering_error(ISSUE_PRIMITIVE_PARAMS, name.span)),
            }
            true
        }
        _ => false,
    }
}

/// Check the single count argument of `verba<size N>` / `paginae<size N>`.
fn resolve_words_or_pages_type_params(
    resolver: &Resolver,
    interner: &Interner,
    name: &radix_syntax::Ident,
    params: &[GenericArgExpr],
    errors: &mut Vec<SemanticError>,
) {
    match params {
        [] => errors.push(lowering_error(ISSUE_PRIMITIVE_PARAMS, name.span)),
        [GenericArgExpr::Size(ShapeExpr::Lift(extent))]
            if is_unshadowed_static_lift(resolver, extent) => {}
        [count] => {
            validate_count_param(
                resolver,
                interner,
                count,
                crate::numeric_width::WidthLowerIssue::CAPACITY_NEEDS_SIZE,
                false,
                name.span,
                errors,
            );
        }
        _ => errors.push(lowering_error(ISSUE_PRIMITIVE_PARAMS, name.span)),
    }
}

/// Whether a lifted extent names an unshadowed module-level static size.
fn is_unshadowed_static_lift(resolver: &Resolver, extent: &radix_syntax::LiftExtent) -> bool {
    matches!(
        extent,
        radix_syntax::LiftExtent::Name(ident)
            if resolve_static_size_for_type(resolver, ident.name).is_some()
    )
}

/// Check generic arguments for builtin collections, validating capacity/range count slots.
fn resolve_collection_type_params(
    resolver: &mut Resolver,
    interner: &Interner,
    collection: CollectionKind,
    head_span: radix_lexer::Span,
    params: &[GenericArgExpr],
    errors: &mut Vec<SemanticError>,
) {
    if !matches!(
        collection,
        CollectionKind::List | CollectionKind::Queue | CollectionKind::Stack
    ) {
        resolve_generic_args(resolver, interner, params, errors);
        return;
    }
    match params {
        [elem] => resolve_generic_arg(resolver, interner, elem, errors),
        // A count range, `lista<T, magnitudo lo‥hi>` or `lista<T, [lo‥hi]>`, is not a
        // capacity: its ends fold when the type lowers. A bare
        // range bounds a value, so a list refuses it by name.
        [elem, GenericArgExpr::Range(range)] if collection == CollectionKind::List => {
            resolve_generic_arg(resolver, interner, elem, errors);
            if !range.sized {
                errors.push(lowering_error(
                    crate::numeric_width::WidthLowerIssue::LIST_COUNT_NEEDS_SIZE,
                    range.span,
                ));
            }
        }
        [elem, capacity] => {
            resolve_generic_arg(resolver, interner, elem, errors);
            let needs_size = if collection == CollectionKind::List {
                crate::numeric_width::WidthLowerIssue::LIST_COUNT_NEEDS_SIZE
            } else {
                crate::numeric_width::WidthLowerIssue::CAPACITY_NEEDS_SIZE
            };
            validate_count_param(
                resolver, interner, capacity, needs_size, true, head_span, errors,
            );
        }
        _ => resolve_generic_args(resolver, interner, params, errors),
    }
}

/// Map a bare tensor-family head to its `(incomplete, missing_shape)` issue pair.
fn tensor_family_head_issues(family: TensorFamilyKind) -> Option<(&'static str, &'static str)> {
    match family {
        TensorFamilyKind::Tensor => Some((ISSUE_TENSOR_INCOMPLETE, ISSUE_TENSOR_MISSING_FIGURA)),
        TensorFamilyKind::Sparse => Some((ISSUE_SPARSA_INCOMPLETE, ISSUE_SPARSA_MISSING_FIGURA)),
        TensorFamilyKind::Atomic => Some((ISSUE_ATOMIC_INCOMPLETE, ISSUE_ATOMIC_ARITY)),
        TensorFamilyKind::Vector => Some((ISSUE_VECTOR_INCOMPLETE, ISSUE_VECTOR_MISSING_WIDTH)),
        TensorFamilyKind::Matrix => Some((ISSUE_MATRIX_INCOMPLETE, ISSUE_MATRIX_MISSING_FIGURA)),
        TensorFamilyKind::Range => None,
    }
}

/// Resolve each generic argument in source order.
fn resolve_generic_args(
    resolver: &mut Resolver,
    interner: &Interner,
    params: &[GenericArgExpr],
    errors: &mut Vec<SemanticError>,
) {
    for param in params {
        resolve_generic_arg(resolver, interner, param, errors);
    }
}

/// Resolve an argument without yet choosing a declared type-versus-index slot.
///
/// Bare named shapes permit index parameters as well as type names. Ranges need
/// constant-bound validation during lowering, so this walk deliberately skips them.
fn resolve_generic_arg(
    resolver: &mut Resolver,
    interner: &Interner,
    arg: &GenericArgExpr,
    errors: &mut Vec<SemanticError>,
) {
    match arg {
        GenericArgExpr::Type(ty) => match &ty.kind {
            // A bare named argument may bind a magnitudo/index slot, so it
            // validates leniently exactly like the `Name` shape.
            TypeExprKind::Named(ident, nested) if nested.is_empty() => {
                resolve_named_generic_arg_ident(
                    resolver,
                    interner,
                    ident,
                    ty.builtin_head.map(BuiltinTypeHead::from_syntax),
                    errors,
                );
            }
            _ => resolve_type_expr(resolver, interner, ty, errors),
        },
        GenericArgExpr::Size(figura) => resolve_figura_expr(resolver, interner, figura, errors),
        GenericArgExpr::Name(ident) => {
            resolve_named_generic_arg_ident(resolver, interner, ident, None, errors);
        }
        // A range bound that is a name resolves when the type lowers, against
        // a module static size (`ranged_policy_bound_not_constant` otherwise).
        GenericArgExpr::Range(_) => {}
        // Policy arguments are contextual names or enclosing `via` parameters;
        // sort and binding validation run during lowering and typechecking.
        GenericArgExpr::Policy { .. } => {}
        // A policy inference hole solves or is refused during typechecking.
        GenericArgExpr::PolicyInfer { .. } => {}
    }
}

/// Accept a builtin type head or a visible type/index-kind generic argument.
///
/// Uses the nearest lexical binding for type/index-kind arguments and also admits
/// visible selective-import types, marking their import as used. This is
/// only a kind-availability check; the enclosing application's argument sorts and
/// arity are not bound here.
/// `builtin_head` is the parser-classified identity of the written spelling: the
/// parser wall keeps the authored word (`value` under the English pack) while the
/// static spelling tables hold canonical Latin keys, so a lexical or spelling-only
/// match would report the localized builtin as an unknown or non-type name.
fn resolve_named_generic_arg_ident(
    resolver: &mut Resolver,
    interner: &Interner,
    ident: &radix_syntax::Ident,
    builtin_head: Option<BuiltinTypeHead>,
    errors: &mut Vec<SemanticError>,
) {
    if builtin_head
        .is_some_and(|head| head.is_resolvable_builtin_head() || head.is_frame_carrier_or_view())
    {
        return;
    }
    if is_builtin_type(interner.resolve(ident.name)) {
        return;
    }
    if resolver.lookup_selective_import_type(ident.name).is_some() {
        resolver.mark_namespace_used(ident.name);
        if is_selective_space(resolver, ident.name) {
            errors.push(space_requires_point_type_error(
                interner.resolve(ident.name),
                ident.span,
            ));
        }
        return;
    }
    let Some(def_id) = resolver.lookup(ident.name) else {
        errors.push(unknown_type_name_error(
            interner.resolve(ident.name),
            ident.span,
        ));
        return;
    };
    let Some(symbol) = resolver.get_symbol(def_id) else {
        errors.push(undefined_type_error(ISSUE_UNKNOWN_TYPE, ident.span));
        return;
    };
    if symbol.kind == SymbolKind::Space {
        errors.push(space_requires_point_type_error(
            interner.resolve(ident.name),
            ident.span,
        ));
        return;
    }
    if !matches!(
        symbol.kind,
        SymbolKind::Struct
            | SymbolKind::Enum
            | SymbolKind::Interface
            | SymbolKind::TypeAlias
            | SymbolKind::TypeParam
            | SymbolKind::IndexParam
            | SymbolKind::PolicyParam
            | SymbolKind::Schema
    ) {
        errors.push(undefined_type_error(ISSUE_NAME_NOT_TYPE, ident.span));
    }
}

/// Resolve names in an extent term without evaluating its shape or arithmetic.
///
/// Index parameters denote compile-time terms; locals and formal parameters are
/// also admitted for runtime extents. Arithmetic recurses through its variable
/// operand, and a spelled lift delegates its negative-literal check.
pub(super) fn resolve_figura_expr(
    resolver: &Resolver,
    interner: &Interner,
    figura: &radix_syntax::ShapeExpr,
    errors: &mut Vec<SemanticError>,
) {
    match figura {
        ShapeExpr::Infer | ShapeExpr::Literal(_) | ShapeExpr::Range(_) => {}
        ShapeExpr::Add(value, _)
        | radix_syntax::ShapeExpr::Subtract(value, _)
        | radix_syntax::ShapeExpr::Divide(value, _) => {
            resolve_figura_expr(resolver, interner, value, errors);
        }
        ShapeExpr::AddExpr(lhs, rhs) | ShapeExpr::SubtractExpr(lhs, rhs) => {
            resolve_figura_expr(resolver, interner, lhs, errors);
            resolve_figura_expr(resolver, interner, rhs, errors);
        }
        radix_syntax::ShapeExpr::Tuple(dims) => {
            for dim in dims {
                resolve_figura_expr(resolver, interner, dim, errors);
            }
        }
        ShapeExpr::Proj {
            base, member, span, ..
        } => {
            let matches = resolver
                .lookup_type(base.name)
                .and_then(|id| resolver.assoc_size_projection(id, member.name));
            let diagnostic = match matches {
                None => Some(radix_diagnostics::DiagnosticId::AssocSizeParamUnbounded),
                Some(matches) if matches.is_empty() => {
                    Some(radix_diagnostics::DiagnosticId::AssocSizeMemberUnknown)
                }
                Some(_) => None,
            };
            if let Some(id) = diagnostic {
                errors.push(
                    SemanticError::from_id(id, SemanticErrorKind::TypeUndefined, *span)
                        .with_arg("base", interner.resolve(base.name))
                        .with_arg("member", interner.resolve(member.name)),
                );
            }
        }
        radix_syntax::ShapeExpr::Var(ident) => {
            let Some(def_id) = resolver.lookup(ident.name) else {
                errors.push(undefined_type_error(ISSUE_FIGURA_UNKNOWN_INDEX, ident.span));
                return;
            };
            let Some(symbol) = resolver.get_symbol(def_id) else {
                return;
            };
            // An index parameter remains a compile-time term. A local or
            // formal value can also supply an extent at runtime; lowering
            // records its binding/parameter identity for boundary checks.
            if !matches!(
                symbol.kind,
                SymbolKind::IndexParam | SymbolKind::Local | SymbolKind::Param
            ) {
                errors.push(type_mismatch_error(
                    ISSUE_FIGURA_NOT_INDEX_PARAM,
                    ident.span,
                ));
            }
        }
        radix_syntax::ShapeExpr::Lift(extent) => {
            resolve_lift_extent(resolver, interner, extent, errors);
        }
    }
}

/// Resolve a spelled size lift payload. The lift is a store: a negative
/// literal fails at compile time (`size_lift_negative`), mirroring the
/// size-declaration check.
fn resolve_lift_extent(
    resolver: &Resolver,
    interner: &Interner,
    extent: &radix_syntax::LiftExtent,
    errors: &mut Vec<SemanticError>,
) {
    match extent {
        radix_syntax::LiftExtent::Infer | radix_syntax::LiftExtent::Literal(_) => {}
        radix_syntax::LiftExtent::Negative { span, .. } => {
            errors.push(SemanticError::from_id(
                radix_diagnostics::DiagnosticId::SizeLiftNegative,
                SemanticErrorKind::ConversionInvalid,
                *span,
            ));
        }
        radix_syntax::LiftExtent::Name(ident) => {
            resolve_figura_expr(
                resolver,
                interner,
                &radix_syntax::ShapeExpr::Var(ident.clone()),
                errors,
            );
        }
        radix_syntax::LiftExtent::Proj {
            base,
            member,
            span,
            symbol,
        } => resolve_figura_expr(
            resolver,
            interner,
            &ShapeExpr::Proj {
                base: base.clone(),
                member: member.clone(),
                span: *span,
                symbol: *symbol,
            },
            errors,
        ),
        radix_syntax::LiftExtent::Paren(term) => {
            resolve_figura_expr(resolver, interner, term, errors);
        }
        radix_syntax::LiftExtent::Shape(dims) => {
            for dim in dims {
                resolve_figura_expr(resolver, interner, dim, errors);
            }
        }
    }
}

/// Choose the available diagnostic anchor for a generic argument.
///
/// Spanless extent literals/holes yield `Span::default()`; explicit types retain a span.
/// Arithmetic uses its operand's anchor; tuples use the first dimension, or the
/// default span when empty. The result need not cover the complete written argument.
fn generic_arg_span(arg: &GenericArgExpr) -> radix_lexer::Span {
    match arg {
        GenericArgExpr::Type(ty) => ty.span,
        GenericArgExpr::Size(figura) => generic_figura_span(figura),
        GenericArgExpr::Range(range) => range.span,
        GenericArgExpr::Name(ident) => ident.span,
        GenericArgExpr::Policy { span, .. } => *span,
        GenericArgExpr::PolicyInfer { span } => *span,
    }
}

/// Find an extent's diagnostic anchor, using the first tuple dimension if any.
///
/// Spanless literals/holes and empty tuples yield `Span::default()`; arithmetic
/// inherits its operand's span rather than constructing a synthetic full range.
fn generic_figura_span(figura: &ShapeExpr) -> radix_lexer::Span {
    match figura {
        ShapeExpr::Infer | ShapeExpr::Literal(_) => radix_lexer::Span::default(),
        ShapeExpr::Range(range) => range.span,
        ShapeExpr::Var(ident) => ident.span,
        ShapeExpr::Proj { span, .. } => *span,
        ShapeExpr::Lift(extent) => lift_extent_span(extent),
        ShapeExpr::Add(value, _)
        | ShapeExpr::Subtract(value, _)
        | ShapeExpr::AddExpr(value, _)
        | ShapeExpr::SubtractExpr(value, _)
        | ShapeExpr::Divide(value, _) => generic_figura_span(value),
        ShapeExpr::Tuple(dims) => dims.first().map(generic_figura_span).unwrap_or_default(),
    }
}

/// Find a size-lift anchor through names, parentheses, or the first shape dimension.
///
/// Only negative literals retain a literal span. Positive literals and empty shapes
/// return `Span::default()` because their AST payload has no narrower location.
fn lift_extent_span(extent: &radix_syntax::LiftExtent) -> radix_lexer::Span {
    match extent {
        radix_syntax::LiftExtent::Infer | radix_syntax::LiftExtent::Literal(_) => {
            radix_lexer::Span::default()
        }
        radix_syntax::LiftExtent::Name(ident) => ident.span,
        radix_syntax::LiftExtent::Proj { span, .. } => *span,
        radix_syntax::LiftExtent::Negative { span, .. } => *span,
        radix_syntax::LiftExtent::Paren(term) => generic_figura_span(term),
        radix_syntax::LiftExtent::Shape(dims) => {
            dims.first().map(generic_figura_span).unwrap_or_default()
        }
    }
}

/// Extract a named argument and whether it carries nested type arguments.
///
/// Both `Name` and `Type(Named)` participate; `None` means a non-named shape, not an
/// unresolved name. The boolean lets marker validators reject applications without
/// first trying to resolve the marker as an ordinary type.
fn generic_arg_named_shape(arg: &GenericArgExpr) -> Option<(&radix_syntax::Ident, bool)> {
    match arg {
        GenericArgExpr::Name(ident) => Some((ident, false)),
        GenericArgExpr::Type(ty) => match &ty.kind {
            TypeExprKind::Named(ident, nested) => Some((ident, !nested.is_empty())),
            _ => None,
        },
        GenericArgExpr::Size(_)
        | GenericArgExpr::Range(_)
        | GenericArgExpr::Policy { .. }
        | GenericArgExpr::PolicyInfer { .. } => None,
    }
}

/// Validate one precision-marker shape without resolving it as a declaration.
///
/// A type inference hole is accepted. Other arguments must be a bare recognized
/// marker, with no nested parameters. This helper does not check the enclosing
/// `instans` application's total argument count.
fn validate_instans_precision_param(
    interner: &Interner,
    param: &GenericArgExpr,
    errors: &mut Vec<SemanticError>,
) {
    let Some((ident, nested)) = generic_arg_named_shape(param) else {
        if matches!(param, GenericArgExpr::Type(ty) if matches!(ty.kind, TypeExprKind::Infer)) {
            return;
        }
        errors.push(undefined_type_error(
            ISSUE_PRECISION_MARKER_SHAPE,
            generic_arg_span(param),
        ));
        return;
    };
    if nested {
        errors.push(undefined_type_error(
            ISSUE_PRECISION_MARKER_PARAMS,
            generic_arg_span(param),
        ));
        return;
    }
    let marker = interner.resolve(ident.name);
    if let Err(err) = crate::InstansPrecision::from_marker(marker) {
        errors.push(instans_precision_marker_error(err, ident.span));
    }
}

/// Recognize a bare ASCII formatting hint mistakenly written as a capacity.
///
/// Parameterized names are not hints here; callers retain a dedicated diagnostic
/// rather than reporting the hint as an unknown natural-capacity binding.
pub(super) fn named_type_is_ascii_format_hint(param: &GenericArgExpr, interner: &Interner) -> bool {
    if let GenericArgExpr::Size(ShapeExpr::Tuple(dims)) = param {
        return matches!(
            dims.as_slice(),
            [ShapeExpr::Var(ident)]
                if crate::numeric_width::is_ascii_format_hint(interner.resolve(ident.name))
        );
    }
    generic_arg_named_shape(param).is_some_and(|(ident, nested)| {
        !nested && crate::numeric_width::is_ascii_format_hint(interner.resolve(ident.name))
    })
}

/// A bounded head's count slot (`list<T, [4]>`, `list<T, size 4>`, `queue<T, [4]>`,
/// `string[8]`): the capacity checks of every bounded head, plus the bracket or
/// `size` marker each requires. A bare number or name (`queue<T, 4>`) is
/// rejected with `needs_size`; a bare hole requires `[ _ ]` or `size _`.
/// Content errors take precedence over a missing marker, so a type parameter
/// in an index position keeps its specific diagnostic.
fn validate_count_param(
    resolver: &Resolver,
    interner: &Interner,
    param: &GenericArgExpr,
    needs_size: &'static str,
    allow_bracket_capacity: bool,
    fallback_span: radix_lexer::Span,
    errors: &mut Vec<SemanticError>,
) {
    if allow_bracket_capacity && let GenericArgExpr::Size(ShapeExpr::Tuple(dims)) = param {
        validate_bracketed_capacity_dims(resolver, interner, dims, fallback_span, errors);
        return;
    }
    if let GenericArgExpr::Size(ShapeExpr::Lift(extent)) = param
        && matches!(&**extent, radix_syntax::LiftExtent::Proj { .. })
    {
        resolve_lift_extent(resolver, interner, extent, errors);
        return;
    }
    let issue = match param {
        // A spelled literal count is the sugar for `size 0…N`.
        GenericArgExpr::Size(ShapeExpr::Lift(extent))
            if matches!(**extent, radix_syntax::LiftExtent::Literal(_)) =>
        {
            return;
        }
        _ => capacity_index_issue(param, resolver, interner),
    };
    let issue = issue.or_else(|| {
        let marked_or_hole = matches!(
            param,
            GenericArgExpr::Size(ShapeExpr::Lift(_) | ShapeExpr::Infer)
                | GenericArgExpr::Type(TypeExpr {
                    kind: TypeExprKind::Infer,
                    ..
                })
        );
        (!marked_or_hole).then_some(needs_size)
    });
    if let Some(issue) = issue {
        let span = generic_arg_span(param);
        errors.push(
            if issue == needs_size || issue == ISSUE_CAPACITY_HOLE_REQUIRES_SIZE {
                lowering_error(issue, span)
            } else {
                undefined_type_error(issue, span)
            },
        );
    }
}

/// Validate a bracketed single-dimension capacity (`[8]`, `[_]`, `[N]`, `[N + 1]`).
fn validate_bracketed_capacity_dims(
    resolver: &Resolver,
    interner: &Interner,
    dims: &[ShapeExpr],
    fallback_span: radix_lexer::Span,
    errors: &mut Vec<SemanticError>,
) {
    let [dim] = dims else {
        let span = dims
            .first()
            .map(generic_figura_span)
            .filter(|span| *span != radix_lexer::Span::default())
            .unwrap_or(fallback_span);
        errors.push(undefined_type_error(
            ISSUE_BOUNDED_CAPACITY_NOT_NATURAL,
            span,
        ));
        return;
    };
    validate_bracketed_capacity_term(resolver, interner, dim, fallback_span, errors);
}

/// Validate one scalar capacity term inside `[...]` on a bounded type head.
fn validate_bracketed_capacity_term(
    resolver: &Resolver,
    interner: &Interner,
    term: &ShapeExpr,
    fallback_span: radix_lexer::Span,
    errors: &mut Vec<SemanticError>,
) {
    match term {
        ShapeExpr::Infer | ShapeExpr::Literal(_) => {}
        ShapeExpr::Proj { .. } => resolve_figura_expr(resolver, interner, term, errors),
        ShapeExpr::Var(ident) => {
            if resolve_static_size_for_type(resolver, ident.name).is_some() {
                return;
            }
            let kind = resolver
                .lookup(ident.name)
                .and_then(|def_id| resolver.get_symbol(def_id))
                .map(|symbol| symbol.kind);
            match kind {
                Some(SymbolKind::IndexParam) => {}
                Some(SymbolKind::TypeParam) => {
                    errors.push(undefined_type_error(
                        ISSUE_FIGURA_TYPE_PARAM_IN_INDEX,
                        ident.span,
                    ));
                }
                _ => {
                    errors.push(undefined_type_error(
                        ISSUE_BOUNDED_CAPACITY_NOT_NATURAL,
                        ident.span,
                    ));
                }
            }
        }
        ShapeExpr::Add(base, _) | ShapeExpr::Subtract(base, _) | ShapeExpr::Divide(base, _) => {
            validate_bracketed_capacity_term(resolver, interner, base, fallback_span, errors);
        }
        ShapeExpr::AddExpr(lhs, rhs) | ShapeExpr::SubtractExpr(lhs, rhs) => {
            validate_bracketed_capacity_term(resolver, interner, lhs, fallback_span, errors);
            validate_bracketed_capacity_term(resolver, interner, rhs, fallback_span, errors);
        }
        ShapeExpr::Lift(extent) => match &**extent {
            radix_syntax::LiftExtent::Infer | radix_syntax::LiftExtent::Literal(_) => {}
            radix_syntax::LiftExtent::Negative { span, .. } => {
                errors.push(SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::SizeLiftNegative,
                    SemanticErrorKind::ConversionInvalid,
                    *span,
                ));
            }
            radix_syntax::LiftExtent::Name(ident) => {
                validate_bracketed_capacity_term(
                    resolver,
                    interner,
                    &ShapeExpr::Var(ident.clone()),
                    fallback_span,
                    errors,
                );
            }
            radix_syntax::LiftExtent::Proj {
                base,
                member,
                span,
                symbol,
            } => validate_bracketed_capacity_term(
                resolver,
                interner,
                &ShapeExpr::Proj {
                    base: base.clone(),
                    member: member.clone(),
                    span: *span,
                    symbol: *symbol,
                },
                fallback_span,
                errors,
            ),
            radix_syntax::LiftExtent::Paren(inner) => {
                validate_bracketed_capacity_term(resolver, interner, inner, fallback_span, errors);
            }
            radix_syntax::LiftExtent::Shape(_) => {
                errors.push(undefined_type_error(
                    ISSUE_BOUNDED_CAPACITY_NOT_NATURAL,
                    fallback_span,
                ));
            }
        },
        ShapeExpr::Tuple(_) | ShapeExpr::Range(_) => {
            let span = generic_figura_span(term);
            let span = if span == radix_lexer::Span::default() {
                fallback_span
            } else {
                span
            };
            errors.push(undefined_type_error(
                ISSUE_BOUNDED_CAPACITY_NOT_NATURAL,
                span,
            ));
        }
    }
}

/// Classify a capacity's content failure, without enforcing the `size` marker.
///
/// `None` admits a literal/hole, natural-number spelling, or index parameter. It
/// does not prove the marker was written; `validate_count_param` checks that next.
/// A type parameter gets a distinct issue from non-natural or unresolved names.
/// Spelled literal lifts are handled by the caller before reaching this helper.
fn capacity_index_issue(
    param: &GenericArgExpr,
    resolver: &Resolver,
    interner: &Interner,
) -> Option<&'static str> {
    let (ident, nested) = match param {
        GenericArgExpr::Size(ShapeExpr::Infer | ShapeExpr::Literal(_)) => return None,
        GenericArgExpr::Type(TypeExpr {
            kind: TypeExprKind::Infer,
            ..
        }) => return Some(ISSUE_CAPACITY_HOLE_REQUIRES_SIZE),
        GenericArgExpr::Size(ShapeExpr::Var(ident)) | GenericArgExpr::Name(ident) => (ident, false),
        GenericArgExpr::Size(ShapeExpr::Lift(extent)) => match &**extent {
            radix_syntax::LiftExtent::Infer => return None,
            // A spelled lift as a capacity behaves like its name payload.
            radix_syntax::LiftExtent::Name(ident) => (ident, false),
            _ => return Some(ISSUE_BOUNDED_CAPACITY_NOT_NATURAL),
        },
        GenericArgExpr::Size(
            ShapeExpr::Tuple(_) | ShapeExpr::Range(_) | ShapeExpr::Proj { .. },
        )
        | GenericArgExpr::Range(_)
        | GenericArgExpr::Policy { .. }
        | GenericArgExpr::PolicyInfer { .. } => {
            return Some(ISSUE_BOUNDED_CAPACITY_NOT_NATURAL);
        }
        GenericArgExpr::Type(TypeExpr {
            kind: TypeExprKind::Named(ident, nested),
            ..
        }) => (ident, !nested.is_empty()),
        GenericArgExpr::Size(
            ShapeExpr::Add(_, _)
            | ShapeExpr::Subtract(_, _)
            | ShapeExpr::AddExpr(_, _)
            | ShapeExpr::SubtractExpr(_, _)
            | ShapeExpr::Divide(_, _),
        )
        | GenericArgExpr::Type(_) => return Some(ISSUE_BOUNDED_CAPACITY_NOT_NATURAL),
    };
    if nested {
        return Some(ISSUE_BOUNDED_CAPACITY_NOT_NATURAL);
    }
    let name = interner.resolve(ident.name);
    if radix_types::parse_natural_capacity(name).is_some() {
        return None;
    }
    let Some(def_id) = resolver.lookup(ident.name) else {
        return Some(ISSUE_BOUNDED_CAPACITY_NOT_NATURAL);
    };
    let Some(symbol) = resolver.get_symbol(def_id) else {
        return Some(ISSUE_BOUNDED_CAPACITY_NOT_NATURAL);
    };
    match symbol.kind {
        SymbolKind::IndexParam => None,
        SymbolKind::TypeParam => Some(ISSUE_FIGURA_TYPE_PARAM_IN_INDEX),
        _ => Some(ISSUE_BOUNDED_CAPACITY_NOT_NATURAL),
    }
}

/// Resolve a conversion target while retaining its primitive-head special case.
///
/// Parameterized `numerus`/`fractus` use the normal type walk. Other recognized
/// primitive heads with parameters return after resolving the head, without
/// traversing their arguments. Nonprimitive targets use the full type walk;
/// conversion legality and hint interpretation are not established here.
pub(super) fn resolve_conversion_target_type(
    resolver: &mut Resolver,
    interner: &Interner,
    ty: &TypeExpr,
    errors: &mut Vec<SemanticError>,
) {
    let builtin_head = match &ty.kind {
        TypeExprKind::Named(name, _) if resolver.has_user_type_binding(name.name) => None,
        _ => ty.builtin_head.map(BuiltinTypeHead::from_syntax),
    };
    match &ty.kind {
        TypeExprKind::Named(name, params)
            if let Some(BuiltinTypeHead::Primitive(prim)) = builtin_head =>
        {
            resolve_type_ident_with_head(resolver, interner, name, builtin_head, errors);
            // Keep the ordinary walk for numeric heads; their arguments must
            // not bypass declaration-type checks. Other parameterized primitive
            // heads stop at this boundary, leaving their arguments to lowering.
            if !params.is_empty() && !matches!(prim, Primitive::Int | Primitive::Float) {
                return;
            }
        }
        _ => {}
    }

    resolve_type_expr(resolver, interner, ty, errors);
}

/// Resolve a nominal type head, admitting builtins and selective type imports.
///
/// Uses the type namespace so a nearer value does not hide an outer type. A
/// selectively imported type marks the import as used rather than changing the
/// binding's value kind. No type expression is interned by this check.
pub(super) fn resolve_type_ident(
    resolver: &mut Resolver,
    interner: &Interner,
    ident: &radix_syntax::Ident,
    errors: &mut Vec<SemanticError>,
) {
    let builtin_head = BuiltinTypeHead::from_canonical_name(interner.resolve(ident.name));
    resolve_type_ident_with_head(resolver, interner, ident, builtin_head, errors);
}

/// Resolve a nominal type head using the parser-classified built-in head when available.
///
/// A directional view head (`meus`/`tuus`, spelled `send`/`receive` under a localized
/// pack) is compiler-owned but deliberately outside the plain name-availability
/// allowlist, so it also admits here: the frame table registers the canonical Latin
/// keys only, and the authored spelling must not be looked up as a declaration.
fn resolve_type_ident_with_head(
    resolver: &mut Resolver,
    interner: &Interner,
    ident: &radix_syntax::Ident,
    builtin_head: Option<BuiltinTypeHead>,
    errors: &mut Vec<SemanticError>,
) {
    if builtin_head
        .is_some_and(|head| head.is_resolvable_builtin_head() || head.is_frame_carrier_or_view())
    {
        return;
    }

    let name = interner.resolve(ident.name);
    if is_builtin_sugar_type(name) {
        return;
    }

    let Some(def_id) = resolver.lookup_type(ident.name) else {
        if resolver.lookup_selective_import_type(ident.name).is_some() {
            // A selective type binding used in type position counts as a
            // use of the import, like a namespace named by a qualified path.
            resolver.mark_namespace_used(ident.name);
            if is_selective_space(resolver, ident.name) {
                errors.push(space_requires_point_type_error(name, ident.span));
            }
        } else {
            errors.push(unknown_type_name_error(
                interner.resolve(ident.name),
                ident.span,
            ));
        }
        return;
    };

    let Some(symbol) = resolver.get_symbol(def_id) else {
        errors.push(undefined_type_error(ISSUE_UNKNOWN_TYPE, ident.span));
        return;
    };

    match symbol.kind {
        SymbolKind::Struct
        | SymbolKind::Enum
        | SymbolKind::Interface
        | SymbolKind::TypeAlias
        | SymbolKind::TypeParam
        | SymbolKind::Schema => {}
        SymbolKind::Space => {
            errors.push(space_requires_point_type_error(name, ident.span));
        }
        _ => errors.push(undefined_type_error(ISSUE_NAME_NOT_TYPE, ident.span)),
    }
}

/// Check a parser-shaped qualified type path and mark its prefix import used.
///
/// The path must have at least two segments. An empty path is ignored; a singleton
/// is not supported by the middle-segment slice. Middle names must be visible
/// module bindings; the export and imported-type lookup use the first/last pair,
/// not a recursively traversed module hierarchy. Export-seam rejection takes
/// precedence over an unknown qualified type.
fn resolve_qualified_type_path(
    resolver: &mut Resolver,
    interner: &Interner,
    path: &[radix_syntax::Ident],
    errors: &mut Vec<SemanticError>,
) {
    let Some((namespace, type_name)) = path.first().zip(path.last()) else {
        return;
    };
    // Middle segments (indices 1..len-1) must be Module-kind bindings, not
    // just successful lookups.
    for segment in &path[1..path.len().saturating_sub(1)] {
        let Some(def_id) = resolver.lookup(segment.name) else {
            errors.push(undefined_type_error(ISSUE_UNKNOWN_NAMESPACE, segment.span));
            return;
        };
        if !matches!(
            resolver.get_symbol(def_id).map(|symbol| symbol.kind),
            Some(SymbolKind::Module)
        ) {
            errors.push(undefined_type_error(
                ISSUE_QUALIFIED_TYPE_MIDDLE_NOT_NAMESPACE,
                segment.span,
            ));
            return;
        }
    }
    let Some(namespace_def_id) = resolver.lookup(namespace.name) else {
        errors.push(undefined_type_error(
            ISSUE_UNKNOWN_NAMESPACE,
            namespace.span,
        ));
        return;
    };
    if !matches!(
        resolver
            .get_symbol(namespace_def_id)
            .map(|symbol| symbol.kind),
        Some(SymbolKind::Module)
    ) {
        errors.push(undefined_type_error(
            ISSUE_QUALIFIED_TYPE_PREFIX_NOT_NAMESPACE,
            namespace.span,
        ));
        return;
    }
    resolver.mark_namespace_used(namespace.name);
    if !resolver.namespace_exports_member(namespace.name, type_name.name) {
        if let Some(issue) =
            resolver.namespace_member_rejection_issue(namespace.name, type_name.name)
        {
            errors.push(crate::passes::import_seam::diagnostic(
                type_name.span,
                issue,
                interner.resolve(type_name.name),
            ));
        } else {
            errors.push(undefined_type_error(
                ISSUE_QUALIFIED_TYPE_NOT_EXPORTED,
                type_name.span,
            ));
        }
        return;
    }
    if resolver
        .namespace_file_type(namespace.name, type_name.name)
        .is_some()
    {
        if resolver
            .namespace_file_type_def(namespace.name, type_name.name)
            .and_then(|def_id| resolver.get_symbol(def_id))
            .is_some_and(|sym| sym.kind == SymbolKind::Space)
        {
            errors.push(space_requires_point_type_error(
                interner.resolve(type_name.name),
                type_name.span,
            ));
            return;
        }
        if let Some(dep) = resolver.imported_export_deprecation(namespace.name, type_name.name) {
            errors.push(crate::locale::deprecated_spelling_semantic_error(
                resolver.edition(),
                crate::locale::DeprecatedSpellingKind::LibraryMember,
                &dep.alias,
                &dep.replacement,
                dep.retired,
                type_name.span,
            ));
        }
        return;
    }
    errors.push(undefined_type_error(
        ISSUE_UNKNOWN_QUALIFIED_TYPE,
        type_name.span,
    ));
}

fn is_selective_space(resolver: &Resolver, name: radix_lexer::Symbol) -> bool {
    resolver
        .lookup(name)
        .and_then(|binding| resolver.selective_import_nominal(binding))
        .and_then(|def_id| resolver.get_symbol(def_id))
        .is_some_and(|sym| sym.kind == SymbolKind::Space)
}

fn space_requires_point_type_error(name: &str, span: radix_lexer::Span) -> SemanticError {
    SemanticError::from_id(
        radix_diagnostics::DiagnosticId::SpaceRequiresPointType,
        SemanticErrorKind::TypeMismatch,
        span,
    )
    .with_arg("name", name)
}

fn generic_argument_kind_mismatch_error(span: radix_lexer::Span) -> SemanticError {
    SemanticError::from_id(
        radix_diagnostics::DiagnosticId::GenericArgumentKindMismatch,
        SemanticErrorKind::TypeMismatch,
        span,
    )
}

fn space_expr_witness_kinds(
    resolver: &Resolver,
    base: &radix_syntax::SpaceExpr,
) -> Option<Vec<Option<radix_syntax::SpaceParamKind>>> {
    match &base.kind {
        radix_syntax::SpaceExprKind::Paren(inner) => space_expr_witness_kinds(resolver, inner),
        radix_syntax::SpaceExprKind::Named(path) => {
            let def_id = resolver.resolve_space_path_def_id(path)?;
            resolver.space_witness_kinds(def_id).map(ToOwned::to_owned)
        }
        _ => None,
    }
}

fn validate_space_witness_arg(
    resolver: &mut Resolver,
    interner: &Interner,
    arg: &GenericArgExpr,
    errors: &mut Vec<SemanticError>,
) {
    if let Some(path) = arg.bare_path() {
        if resolver.resolve_space_path_def_id(path).is_some() {
            if path.len() > 1 {
                resolver.mark_namespace_used(path[0].name);
            }
            return;
        }
        if let [ident] = path
            && resolver.lookup(ident.name).is_none()
            && resolver.lookup_type(ident.name).is_none()
            && resolver.lookup_selective_import_type(ident.name).is_none()
            && !is_builtin_type(interner.resolve(ident.name))
        {
            errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::SpaceUnknown,
                    SemanticErrorKind::TypeUndefined,
                    ident.span,
                )
                .with_arg("name", interner.resolve(ident.name)),
            );
            return;
        }
        errors.push(generic_argument_kind_mismatch_error(generic_arg_span(arg)));
        return;
    }
    if let GenericArgExpr::Type(ty) = arg {
        resolve_type_expr(resolver, interner, ty, errors);
        errors.push(generic_argument_kind_mismatch_error(ty.span));
        return;
    }
    errors.push(generic_argument_kind_mismatch_error(generic_arg_span(arg)));
}

fn validate_point_type_witness_arg(
    resolver: &mut Resolver,
    interner: &Interner,
    arg: &GenericArgExpr,
    errors: &mut Vec<SemanticError>,
) {
    match arg {
        GenericArgExpr::Type(ty) if matches!(ty.kind, TypeExprKind::Point(_)) => {
            resolve_type_expr(resolver, interner, ty, errors);
        }
        GenericArgExpr::Type(ty)
            if matches!(&ty.kind, TypeExprKind::Named(_, args) if args.is_empty())
                && ty.mode.is_none()
                && !ty.nullable
                && ty.iuncta_label.is_none() =>
        {
            let TypeExprKind::Named(ident, _) = &ty.kind else {
                return;
            };
            validate_point_type_witness_ident(resolver, interner, ident, errors);
        }
        GenericArgExpr::Name(ident) => {
            validate_point_type_witness_ident(resolver, interner, ident, errors);
        }
        GenericArgExpr::Type(ty) => {
            resolve_type_expr(resolver, interner, ty, errors);
            errors.push(generic_argument_kind_mismatch_error(ty.span));
        }
        _ => {
            errors.push(generic_argument_kind_mismatch_error(generic_arg_span(arg)));
        }
    }
}

fn validate_point_type_witness_ident(
    resolver: &mut Resolver,
    interner: &Interner,
    ident: &radix_syntax::Ident,
    errors: &mut Vec<SemanticError>,
) {
    if is_selective_space(resolver, ident.name) {
        resolver.mark_namespace_used(ident.name);
        errors.push(generic_argument_kind_mismatch_error(ident.span));
        return;
    }
    if let Some(def_id) = resolver
        .lookup_type(ident.name)
        .or_else(|| resolver.lookup(ident.name))
    {
        if resolver.is_point_type_param(def_id) {
            return;
        }
        // Defer type-alias target verification until alias bodies have lowered.
        if resolver
            .get_symbol(def_id)
            .is_some_and(|s| s.kind == SymbolKind::TypeAlias)
        {
            return;
        }
        errors.push(generic_argument_kind_mismatch_error(ident.span));
        return;
    }
    if is_builtin_type(interner.resolve(ident.name)) {
        errors.push(generic_argument_kind_mismatch_error(ident.span));
        return;
    }
    errors.push(unknown_type_name_error(
        interner.resolve(ident.name),
        ident.span,
    ));
}

/// Resolve space references, domain algebra operands, generic arguments, and inline refinements.
pub(super) fn resolve_space_expr(
    resolver: &mut Resolver,
    interner: &Interner,
    space: &radix_syntax::SpaceExpr,
    errors: &mut Vec<SemanticError>,
) {
    match &space.kind {
        radix_syntax::SpaceExprKind::Named(path) => match path.as_slice() {
            [] => {}
            [ident] => {
                if let Some(def_id) = resolver.lookup_type(ident.name) {
                    if resolver
                        .get_symbol(def_id)
                        .is_some_and(|sym| sym.kind == SymbolKind::Space)
                    {
                        return;
                    }
                    errors.push(
                        SemanticError::from_id(
                            radix_diagnostics::DiagnosticId::SpaceNameNotSpace,
                            SemanticErrorKind::TypeMismatch,
                            ident.span,
                        )
                        .with_arg("name", interner.resolve(ident.name)),
                    );
                    return;
                }
                if let Some(binding) = resolver.lookup(ident.name) {
                    if let Some(def_id) = resolver.selective_import_nominal(binding)
                        && resolver
                            .get_symbol(def_id)
                            .is_some_and(|sym| sym.kind == SymbolKind::Space)
                    {
                        resolver.mark_namespace_used(ident.name);
                        return;
                    }
                    errors.push(
                        SemanticError::from_id(
                            radix_diagnostics::DiagnosticId::SpaceNameNotSpace,
                            SemanticErrorKind::TypeMismatch,
                            ident.span,
                        )
                        .with_arg("name", interner.resolve(ident.name)),
                    );
                    return;
                }
                errors.push(
                    SemanticError::from_id(
                        radix_diagnostics::DiagnosticId::SpaceUnknown,
                        SemanticErrorKind::TypeUndefined,
                        ident.span,
                    )
                    .with_arg("name", interner.resolve(ident.name)),
                );
            }
            [namespace, rest @ .., member] => {
                for segment in rest {
                    let Some(def_id) = resolver.lookup(segment.name) else {
                        errors.push(
                            SemanticError::from_id(
                                radix_diagnostics::DiagnosticId::SpaceUnknown,
                                SemanticErrorKind::TypeUndefined,
                                segment.span,
                            )
                            .with_arg("name", interner.resolve(segment.name)),
                        );
                        return;
                    };
                    if !matches!(
                        resolver.get_symbol(def_id).map(|sym| sym.kind),
                        Some(SymbolKind::Module)
                    ) {
                        errors.push(
                            SemanticError::from_id(
                                radix_diagnostics::DiagnosticId::SpaceNameNotSpace,
                                SemanticErrorKind::TypeMismatch,
                                segment.span,
                            )
                            .with_arg("name", interner.resolve(segment.name)),
                        );
                        return;
                    }
                }
                let Some(ns_def) = resolver.lookup(namespace.name) else {
                    errors.push(
                        SemanticError::from_id(
                            radix_diagnostics::DiagnosticId::SpaceUnknown,
                            SemanticErrorKind::TypeUndefined,
                            namespace.span,
                        )
                        .with_arg("name", interner.resolve(namespace.name)),
                    );
                    return;
                };
                if !matches!(
                    resolver.get_symbol(ns_def).map(|sym| sym.kind),
                    Some(SymbolKind::Module)
                ) {
                    errors.push(
                        SemanticError::from_id(
                            radix_diagnostics::DiagnosticId::SpaceNameNotSpace,
                            SemanticErrorKind::TypeMismatch,
                            namespace.span,
                        )
                        .with_arg("name", interner.resolve(namespace.name)),
                    );
                    return;
                }
                resolver.mark_namespace_used(namespace.name);
                if let Some(def_id) = resolver.namespace_file_type_def(namespace.name, member.name)
                {
                    if resolver
                        .get_symbol(def_id)
                        .is_some_and(|sym| sym.kind == SymbolKind::Space)
                    {
                        if let Some(dep) =
                            resolver.imported_export_deprecation(namespace.name, member.name)
                        {
                            errors.push(crate::locale::deprecated_spelling_semantic_error(
                                resolver.edition(),
                                crate::locale::DeprecatedSpellingKind::LibraryMember,
                                &dep.alias,
                                &dep.replacement,
                                dep.retired,
                                member.span,
                            ));
                        }
                        return;
                    }
                    errors.push(
                        SemanticError::from_id(
                            radix_diagnostics::DiagnosticId::SpaceNameNotSpace,
                            SemanticErrorKind::TypeMismatch,
                            member.span,
                        )
                        .with_arg("name", interner.resolve(member.name)),
                    );
                } else if resolver
                    .namespace_file_type(namespace.name, member.name)
                    .is_some()
                    || resolver
                        .namespace_file_function(namespace.name, member.name)
                        .is_some()
                    || resolver
                        .namespace_file_const(namespace.name, member.name)
                        .is_some()
                {
                    errors.push(
                        SemanticError::from_id(
                            radix_diagnostics::DiagnosticId::SpaceNameNotSpace,
                            SemanticErrorKind::TypeMismatch,
                            member.span,
                        )
                        .with_arg("name", interner.resolve(member.name)),
                    );
                } else {
                    errors.push(
                        SemanticError::from_id(
                            radix_diagnostics::DiagnosticId::SpaceUnknown,
                            SemanticErrorKind::TypeUndefined,
                            member.span,
                        )
                        .with_arg("name", interner.resolve(member.name)),
                    );
                }
            }
        },
        radix_syntax::SpaceExprKind::Paren(inner) => {
            resolve_space_expr(resolver, interner, inner, errors);
        }
        radix_syntax::SpaceExprKind::Apply { base, args } => {
            resolve_space_expr(resolver, interner, base, errors);
            for arg in args.0.iter() {
                super::expr::resolve_expr(resolver, interner, arg, errors);
            }
        }
        radix_syntax::SpaceExprKind::Binder {
            binder,
            domain,
            body,
            ..
        } => {
            // Domain resolves outside the binder's scope; only the braced body sees it.
            resolve_space_expr(resolver, interner, domain, errors);
            resolver.enter_scope(crate::ScopeKind::Block);
            super::stmt::define_symbol(
                resolver,
                binder.name,
                binder.span,
                SymbolKind::Local,
                false,
                errors,
            );
            resolve_space_expr(resolver, interner, body, errors);
            resolver.exit_scope();
        }
        radix_syntax::SpaceExprKind::Specialize { base, args } => {
            resolve_space_expr(resolver, interner, base, errors);
            let witness_kinds = space_expr_witness_kinds(resolver, base);
            for (index, arg) in args.iter().enumerate() {
                match witness_kinds.as_deref() {
                    Some(kinds) => match kinds.get(index).copied().flatten() {
                        Some(radix_syntax::SpaceParamKind::Space) => {
                            validate_space_witness_arg(resolver, interner, arg, errors);
                        }
                        Some(radix_syntax::SpaceParamKind::Point) => {
                            validate_point_type_witness_arg(resolver, interner, arg, errors);
                        }
                        None => {
                            if let Some(path) = arg.bare_path()
                                && resolver.resolve_space_path_def_id(path).is_some()
                            {
                                if path.len() > 1 {
                                    resolver.mark_namespace_used(path[0].name);
                                }
                                errors.push(generic_argument_kind_mismatch_error(path[0].span));
                                continue;
                            }
                            resolve_generic_arg(resolver, interner, arg, errors);
                        }
                    },
                    None => {
                        if let Some(path) = arg.bare_path()
                            && resolver.resolve_space_path_def_id(path).is_some()
                        {
                            if path.len() > 1 {
                                resolver.mark_namespace_used(path[0].name);
                            }
                            continue;
                        }
                        resolve_generic_arg(resolver, interner, arg, errors);
                    }
                }
            }
        }
        radix_syntax::SpaceExprKind::Refine { base, refinement } => {
            resolve_space_expr(resolver, interner, base, errors);
            let axes = resolver.space_expr_axes(base);
            resolver.enter_scope(crate::ScopeKind::Module);
            for (axis_def_id, axis_name) in axes {
                let _ = resolver.bind_name_in_current_scope(
                    axis_name,
                    axis_def_id,
                    SymbolKind::SpaceAxis,
                );
            }
            for constraint in &refinement.0.constraints {
                super::expr::resolve_expr(resolver, interner, &constraint.predicate, errors);
            }
            resolver.exit_scope();
        }
        radix_syntax::SpaceExprKind::Mapping {
            domain: left,
            codomain: right,
        } => {
            resolve_space_expr(resolver, interner, left, errors);
            resolve_space_expr(resolver, interner, right, errors);
        }
        radix_syntax::SpaceExprKind::Binary { left, right, .. }
        | radix_syntax::SpaceExprKind::Relation { left, right } => {
            resolve_space_expr(resolver, interner, left, errors);
            resolve_space_expr(resolver, interner, right, errors);
        }
    }
}

/// Recognize numeric/storage width sugar heads that need no collected lexical declaration.
fn is_builtin_sugar_type(name: &str) -> bool {
    crate::numeric_width::is_numeric_width_type_sugar(name)
        || crate::numeric_width::complex_sugar_width_marker(name).is_some()
        || crate::numeric_width::parse_out_of_range_int_width(name).is_some()
}

/// Recognize compiler-owned type heads that need no collected lexical declaration.
///
/// This is a name-availability allowlist, not proof that a bare head is complete or
/// that an applied form is legal. Width sugar delegates to the shared numeric
/// catalog; application validation still belongs to the type-lowering helpers.
pub(super) fn is_builtin_type(name: &str) -> bool {
    BuiltinTypeHead::from_canonical_name(name)
        .is_some_and(BuiltinTypeHead::is_resolvable_builtin_head)
        || is_builtin_sugar_type(name)
}
