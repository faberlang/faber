//! Type and finite-domain checks for ordered prefix scans
//! (`scan via <op> ex <source> apud [coords] [pro keys] filum f sit s { … }`).
//!
//! A scan walks a shaped source in order and emits one output element per
//! source position, so the result keeps the source's tensor shape. This file
//! owns three things: admission (operator set, source shape, the shared
//! `apud` arity law, kernel placement), the body's term type (a numeric
//! scalar, or `bivalens` for the boolean operators), and the proof that a
//! grouped scan's key components have finite integer domains — written onto
//! the node as `HirScanGroupDomain`, the fact device lowering schedules
//! group-local work from.
//!
//! Input is the lowered `Scan` node handed over by the expression checker in
//! `expr.rs`; output is the result `TypeId` plus collected diagnostics. The
//! body laws (exactly one valued `redde`, fragment-compatible effects) are
//! shared with the reduction family and live in `reduction.rs`; the integer
//! interval arithmetic behind key domains is owned by the shared range
//! analysis in `integer_range.rs` and `radix-types`.
//!
//! The `filum` binder is the scan's running carry; the `sit` binder is the
//! current element. A scan always binds both.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_hir::{
    HirArrayElement, HirExpressionKind, HirReductionOp, HirScanGroupDomain, HirScanKeyDomain,
    HirScanTotal,
};
use radix_types::{NumericWidth, Primitive, Type};

/// The source is not a shaped tensor or matrix.
const ISSUE_SCAN_SOURCE_REQUIRES_SHAPE: &str = "scan_requires_shaped_iterable";
/// A scan outside an `@ nucleum` kernel (the distributed carry is
/// device-only in this version).
const ISSUE_SCAN_REQUIRES_KERNEL: &str = "scan_thread_requires_nucleum_kernel";
/// A non-boolean operator whose term is not a numeric scalar.
const ISSUE_SCAN_TERM_TYPE_NON_SCALAR: &str = "scan_term_type_non_scalar";
/// A boolean operator (`omnia`, `quilibet`, `numeratio`) whose term is not
/// `bivalens`.
const ISSUE_SCAN_TERM_TYPE_NOT_BOOL: &str = "scan_term_type_not_bool";
/// `argmax`, `argmin` and `first` have no prefix-scan form.
const ISSUE_SCAN_OPERATOR_UNSUPPORTED: &str = "scan_operator_unsupported";
/// An exclusive scan of `max`/`min` has no identity element to seed the
/// carry with.
const ISSUE_SCAN_EXCLUSIVE_EXTREMUM_UNSUPPORTED: &str = "scan_exclusive_extremum_unsupported";
/// Group keys must be written as literal expressions, not spreads, holes or
/// collection-typed values.
const ISSUE_SCAN_GROUP_KEYS_NOT_LITERAL: &str = "scan_group_keys_not_literal";
/// A group key whose type is not an integer width.
const ISSUE_SCAN_GROUP_KEY_NOT_INTEGER: &str = "scan_group_key_not_integer";
/// No finite domain could be proven for a group key; device lowering cannot
/// size its key space.
const ISSUE_SCAN_GROUP_DOMAIN_UNBOUNDED: &str = "scan_group_domain_unbounded";

/// Type one source-shaped prefix scan and attach its proven finite key
/// domain.
///
/// The scan is kernel-only and always binds a `filum` carry and an element
/// binder; the result keeps the source's tensor shape with the operator's
/// output element. A grouped scan records its key domains on the node only
/// when every key proved finite; otherwise the result is the error type.
pub(super) fn check_scan_expr(
    checker: &mut TypeChecker<'_>,
    op: HirReductionOp,
    total: HirScanTotal,
    source: &mut HirExpression,
    coordinates: &[(radix_hir::DefId, Symbol)],
    group: Option<&mut Box<HirExpression>>,
    group_domain: &mut Option<HirScanGroupDomain>,
    filum: (radix_hir::DefId, Symbol),
    binding: (radix_hir::DefId, Symbol),
    body: &mut HirBlock,
    span: radix_lexer::Span,
) -> TypeId {
    // The node's domain field is this check's output: recompute it from
    // scratch rather than trust whatever lowering left there.
    *group_domain = None;
    // Positional operators are refused by name but the walk continues, so
    // the source, body and term still report their own errors instead of a
    // single opaque refusal.
    if matches!(
        op,
        HirReductionOp::ArgMax | HirReductionOp::ArgMin | HirReductionOp::First
    ) {
        checker.error_issue(
            SemanticErrorKind::TypeMismatch,
            ISSUE_SCAN_OPERATOR_UNSUPPORTED,
            span,
        );
    }
    let source_ty = checker.check_expr(source);
    let dispatch = checker
        .types
        .peel_access_marker(checker.resolve_inferred_type(source_ty))
        .1;
    let (element, shape) = match checker.types.get(dispatch) {
        Type::Tensor(element, shape) | Type::Matrix(element, shape) => (*element, *shape),
        _ => {
            checker.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_SCAN_SOURCE_REQUIRES_SHAPE,
                span,
            );
            return checker.error_type;
        }
    };
    let element = checker.resolve_inferred_type(element);
    let dimensions = crate::i64s_from_literal_index(shape, checker.types);
    match super::expr::apud_arity(checker.types, dispatch, true, coordinates.len()) {
        super::expr::ApudArity::Admitted => {}
        super::expr::ApudArity::RequiresShaped => checker.error_issue(
            SemanticErrorKind::TypeMismatch,
            super::expr::ISSUE_ITERA_APUD_REQUIRES_SHAPED_ITERABLE,
            span,
        ),
        super::expr::ApudArity::Mismatch { expected, actual } => checker.errors.push(
            SemanticError::structured(SemanticErrorKind::TypeMismatch, span)
                .with_arg("issue", super::expr::ISSUE_ITERA_APUD_ARITY_MISMATCH)
                .with_arg("expected", expected.to_string())
                .with_arg("actual", actual.to_string()),
        ),
    }
    if !checker.current_nucleum_entry {
        checker.error_issue(
            SemanticErrorKind::TypeMismatch,
            ISSUE_SCAN_REQUIRES_KERNEL,
            span,
        );
    }
    if matches!(total, HirScanTotal::Exclusive)
        && matches!(op, HirReductionOp::Max | HirReductionOp::Min)
    {
        checker.error_issue(
            SemanticErrorKind::TypeMismatch,
            ISSUE_SCAN_EXCLUSIVE_EXTREMUM_UNSUPPORTED,
            span,
        );
    }

    checker.push_scope();
    // Coordinates are `i32` inside a kernel (the device index width) and
    // `numerus` elsewhere; the scan itself is kernel-only, so the `numerus`
    // arm only accompanies the kernel-placement diagnostic above.
    let coordinate_ty = if checker.current_nucleum_entry {
        checker.width_type(NumericWidth::I32)
    } else {
        checker.numerus_type()
    };
    // The coordinate list type is interned here because lowering reads it
    // from the read-only type table, not from the source form.
    checker.types.array(coordinate_ty);
    for (id, _) in coordinates {
        checker.insert_binding(*id, coordinate_ty);
    }
    checker.seed_coordinates(dispatch, None, coordinates);
    checker.insert_binding(filum.0, coordinate_ty);
    let mut grouped = false;
    if let Some(group) = group {
        grouped = true;
        let checked_group_ty = checker.check_expr(group);
        let group_ty = checker.resolve_inferred_type(checked_group_ty);
        let keys = scan_group_components(checker, group, group_ty, span);
        // A group is only recorded when every key component proved a finite
        // domain; one unproven key leaves the node without a domain, and the
        // result below becomes the error type so nothing trusts a shape.
        if let Some(keys) = keys {
            let key_count = keys.len();
            let mut domains = Vec::with_capacity(key_count);
            let mut proven = true;
            for key in keys {
                let key_ty = checker.resolve_inferred_type(key.ty.unwrap_or(checker.error_type));
                let Some(width) = radix_types::numeric_width::numerus_integer_width(
                    checker.types,
                    checker.types.peel_access_marker(key_ty).1,
                ) else {
                    checker.error_issue(
                        SemanticErrorKind::TypeMismatch,
                        ISSUE_SCAN_GROUP_KEY_NOT_INTEGER,
                        key.span,
                    );
                    proven = false;
                    continue;
                };
                let domain =
                    scan_key_domain(checker, key, width, coordinates, dimensions.as_deref());
                if let Some(domain) = domain {
                    domains.push(domain);
                } else {
                    checker.error_issue(
                        SemanticErrorKind::TypeMismatch,
                        ISSUE_SCAN_GROUP_DOMAIN_UNBOUNDED,
                        key.span,
                    );
                    proven = false;
                }
            }
            if proven && domains.len() == key_count {
                *group_domain = Some(HirScanGroupDomain {
                    key_domains: domains,
                });
            }
        }
    }
    checker.insert_binding(binding.0, element);
    // Like a sort body, the term is the block's `redde` expression: the
    // checker's return state is saved and restored around it.
    let previous_return = checker.current_return.take();
    let previous_inferred = checker.inferred_return.take();
    let previous_allow = checker.allow_inferred_return;
    checker.allow_inferred_return = true;
    checker.check_block(body, None);
    let term_ty = checker.inferred_return.unwrap_or(checker.error_type);
    checker.current_return = previous_return;
    checker.inferred_return = previous_inferred;
    checker.allow_inferred_return = previous_allow;
    super::reduction::check_reducta_body_laws(checker, coordinates, Some(filum), binding, body);
    checker.release_range_binders(coordinates.iter().map(|(id, _)| *id));
    checker.pop_scope();

    let term_ty = checker.resolve_inferred_type(term_ty);
    let boolean = checker.types.primitive(Primitive::Bivalens);
    if matches!(
        op,
        HirReductionOp::All | HirReductionOp::Any | HirReductionOp::Count
    ) {
        if term_ty != boolean {
            checker.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_SCAN_TERM_TYPE_NOT_BOOL,
                body.span,
            );
        }
    } else if !super::reduction::is_numeric_scalar(checker.types, term_ty) {
        checker.error_issue(
            SemanticErrorKind::TypeMismatch,
            ISSUE_SCAN_TERM_TYPE_NON_SCALAR,
            body.span,
        );
    }

    let output_element = match op {
        // `numeratio` counts positions, so its output is the coordinate
        // integer even though its term is a predicate.
        HirReductionOp::Count => coordinate_ty,
        HirReductionOp::All | HirReductionOp::Any => boolean,
        HirReductionOp::Sum | HirReductionOp::Product => checker.summa_result_type(term_ty),
        HirReductionOp::Max | HirReductionOp::Min => term_ty,
        // Already refused by name above; the error type keeps the match
        // exhaustive without inventing a positional result shape.
        HirReductionOp::ArgMax | HirReductionOp::ArgMin | HirReductionOp::First => {
            checker.error_type
        }
    };
    checker.types.array(output_element);
    let result = checker.types.tensor_with_shape(output_element, shape);
    if grouped && group_domain.is_none() {
        // A grouped scan without a proven key domain cannot be lowered; the
        // per-key diagnostics above already name the cause.
        checker.error_type
    } else {
        result
    }
}

/// Split a group expression into its key components.
///
/// An array literal is the multi-key spelling and must hold plain
/// expressions only (a spread or hole is not a literal key). A group whose
/// *type* is a list, tuple, tensor or matrix was not written as a literal key
/// list and is refused for the same reason. Any other expression is a single
/// key (`pro k` being the one-key case of `pro [k]`). Returns `None` after a
/// named refusal.
fn scan_group_components<'a>(
    checker: &mut TypeChecker<'_>,
    group: &'a HirExpression,
    group_ty: TypeId,
    span: radix_lexer::Span,
) -> Option<Vec<&'a HirExpression>> {
    if let HirExpressionKind::Array(elements) = &group.kind {
        if elements.is_empty()
            || elements
                .iter()
                .any(|element| !matches!(element, HirArrayElement::Expr(_)))
        {
            checker.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_SCAN_GROUP_KEYS_NOT_LITERAL,
                group.span,
            );
            return None;
        }
        return Some(
            elements
                .iter()
                .filter_map(|element| match element {
                    HirArrayElement::Expr(expr) => Some(expr),
                    HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => None,
                })
                .collect(),
        );
    }
    if matches!(
        checker.types.get(group_ty),
        Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Tuple(_)
            | Type::Tensor(..)
            | Type::Matrix(..)
    ) {
        checker.error_issue(
            SemanticErrorKind::TypeMismatch,
            ISSUE_SCAN_GROUP_KEYS_NOT_LITERAL,
            span,
        );
        None
    } else {
        Some(vec![group])
    }
}

/// Prove a finite domain for one group key.
///
/// A compile-time constant is a point range. A coordinate path takes its
/// axis extent from the source shape. Anything else falls back to interval
/// analysis; the domain is recorded as the key's full integer width when the
/// proven interval is exactly that width's range (no narrower fact is kept),
/// and as an explicit range otherwise. Returns `None` when no finite domain
/// could be proven.
fn scan_key_domain(
    checker: &TypeChecker<'_>,
    key: &HirExpression,
    width: NumericWidth,
    coordinates: &[(radix_hir::DefId, Symbol)],
    dimensions: Option<&[i64]>,
) -> Option<HirScanKeyDomain> {
    if let Some(value) =
        super::integer_range::const_int_value_resolved(key, &checker.const_int_values)
    {
        return Some(HirScanKeyDomain::IntegerRange {
            min: value,
            max: value,
        });
    }
    let coordinate_axis = match &key.kind {
        HirExpressionKind::Path(def_id) => coordinates
            .iter()
            .position(|(coordinate, _)| coordinate == def_id),
        _ => None,
    };
    if let Some(axis) = coordinate_axis
        && let Some(extent) = dimensions.and_then(|dims| dims.get(axis))
    {
        return Some(HirScanKeyDomain::IntegerRange {
            min: 0,
            max: i128::from(*extent) - 1,
        });
    }
    let (min, max) = scan_key_interval(checker, key, coordinates, dimensions)?;
    // The shared i128 range analysis saturates when an exact result exceeds
    // its carrier. A saturated endpoint is not a proven key bound, so decline
    // instead of treating that sentinel as a finite interval.
    if min == i128::MIN || max == i128::MAX {
        return None;
    }
    if (scan_key_is_stored_boundary(key) || coordinate_axis.is_some())
        && width.integer_range() == Some((min, max))
    {
        Some(HirScanKeyDomain::IntegerWidth(width))
    } else {
        Some(HirScanKeyDomain::IntegerRange { min, max })
    }
}

/// Interval bounds of one key, recursively: constants are points, a
/// coordinate is its axis extent (or its width's range when the extent is
/// unknown), binary operators compose through the shared i128 analysis, and
/// a stored value (see `scan_key_is_stored_boundary`) reads the checker's
/// recorded value range. `None` when the expression carries no interval
/// fact.
fn scan_key_interval(
    checker: &TypeChecker<'_>,
    key: &HirExpression,
    coordinates: &[(radix_hir::DefId, Symbol)],
    dimensions: Option<&[i64]>,
) -> Option<(i128, i128)> {
    if let Some(value) =
        super::integer_range::const_int_value_resolved(key, &checker.const_int_values)
    {
        return Some((value, value));
    }
    match &key.kind {
        HirExpressionKind::Path(def_id) => {
            if let Some(axis) = coordinates
                .iter()
                .position(|(coordinate, _)| coordinate == def_id)
            {
                if let Some(extent) = dimensions.and_then(|dims| dims.get(axis)) {
                    Some((0, i128::from(*extent) - 1))
                } else {
                    key.ty
                        .and_then(|ty| {
                            radix_types::numeric_width::numerus_integer_width(checker.types, ty)
                        })
                        .and_then(NumericWidth::integer_range)
                }
            } else {
                checker.value_range(key, key.ty)
            }
        }
        HirExpressionKind::Binary(op, lhs, rhs) => TypeChecker::binary_value_range(
            *op,
            scan_key_interval(checker, lhs, coordinates, dimensions)?,
            scan_key_interval(checker, rhs, coordinates, dimensions)?,
        ),
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, operand) => {
            scan_key_interval(checker, operand, coordinates, dimensions)
                .map(radix_types::numeric_range::neg)
        }
        HirExpressionKind::Unary(radix_hir::HirUnOp::BitNot, operand) => {
            scan_key_interval(checker, operand, coordinates, dimensions)
                .map(radix_types::numeric_range::bit_not)
        }
        _ if scan_key_is_stored_boundary(key) => checker.value_range(key, key.ty),
        _ => None,
    }
}

/// Keys whose value lives in a cell the checker may have a recorded range
/// for: named paths, field and index reads, calls, method calls, `verte`
/// objects, and converted or widened values.
fn scan_key_is_stored_boundary(key: &HirExpression) -> bool {
    matches!(
        &key.kind,
        HirExpressionKind::Path(_)
            | HirExpressionKind::Field(..)
            | HirExpressionKind::Index(..)
            | HirExpressionKind::Call(..)
            | HirExpressionKind::MethodCall(..)
            | HirExpressionKind::Verte { .. }
            | HirExpressionKind::Conversio { .. }
            | HirExpressionKind::Widen { .. }
    )
}
