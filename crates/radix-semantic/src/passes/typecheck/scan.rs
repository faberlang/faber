//! Prefix-scan typing and finite integer domains for grouped scan keys.
//!
//! `expr.rs` supplies a lowered `Scan` with a shaped source, coordinates, required lane and
//! element binders, and a term block. All HIR identities, type/index IDs, symbols, and constant
//! or range facts must belong to this checker. This module checks kernel placement, scan
//! operators, coordinate arity, term types, and group-key domains. Structural return/effect
//! laws are shared with `reduction.rs`; integer interval operations live in `integer_range.rs`
//! and `radix-types`. Scan direction is retained in HIR and does not affect type selection here.
//!
//! The result is a tensor with the source tensor/matrix shape and the operator's output
//! element type. Coordinates receive the coordinate integer type
//! (`i32` in a kernel), not an accumulator-element type; `sit` receives the source element.
//! The `thread lane` directive binds nothing, so no binder is typed for it.
//! Grouped scans additionally write a source-ordered `HirScanGroupDomain` onto the node only
//! when every key passes the integer/domain checks. Ungrouped scans leave that field `None`;
//! for a grouped scan, `None` means the proof failed. Existing domain data is always cleared.
//!
//! Checking annotates child HIR, interns result/list types, seeds coordinate ranges, and
//! restores the term's temporary return state and lexical scope. Named diagnostics accumulate;
//! an invalid source stops early, while most other refusals keep checking and can return a
//! provisional type. Missing group-domain proof returns the error type. Neither a non-error
//! result nor a populated domain proves the absence of other diagnostics or target resource
//! admission. No files or processes are touched. Later semantic/device qualification and
//! analyzed-HIR consumers use these facts; this module does not schedule or execute a scan.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_hir::{
    HirArrayElement, HirExpressionKind, HirReductionOp, HirScanGroupDomain, HirScanKeyDomain,
    HirScanTotal,
};
use radix_types::{NumericWidth, Primitive, Type};

/// The source is not a shaped tensor or matrix.
const ISSUE_SCAN_SOURCE_REQUIRES_SHAPE: &str = "scan_requires_shaped_iterable";
/// A scan outside an `@ nucleum` entry-kernel context, where distributed lanes are admitted.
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
/// Group syntax is not a nonempty array of plain key expressions or a single scalar key.
/// This rejects spreads, holes, and collection-valued non-array spellings, not dynamic keys.
const ISSUE_SCAN_GROUP_KEYS_NOT_LITERAL: &str = "scan_group_keys_not_literal";
/// A group key whose type is not an integer width.
const ISSUE_SCAN_GROUP_KEY_NOT_INTEGER: &str = "scan_group_key_not_integer";
/// No finite domain could be proven for a group key; device lowering cannot
/// size its key space.
const ISSUE_SCAN_GROUP_DOMAIN_UNBOUNDED: &str = "scan_group_domain_unbounded";

/// Check a source-shaped prefix scan and replace its optional finite grouping-domain fact.
///
/// The source must resolve through access markers to a tensor or matrix. Coordinate arity is
/// checked as an explicit `apud` list, even when empty. `binding` receives the source element
/// type; the `thread lane` directive binds nothing. The group is checked before
/// the element binding is introduced. The caller supplies analysis-local IDs and the node's
/// actual `group_domain` slot, which is cleared before any check, including early failures.
///
/// `group: None` leaves the domain absent. A present group must have one or more integer
/// key expressions; constants, source-axis extents, and stored-value/arithmetic intervals
/// can establish inclusive domains. Every component must prove a domain before the complete
/// ordered list is published. Full-width domains are facts, not a target resource guarantee.
///
/// The term block uses isolated return inference and the reduction body's structural laws.
/// Return state is restored, coordinate range facts released, and scope popped after checking.
/// Concrete operators enforce their own term law (all/any/count need `bivalens`, others need
/// plain numeric scalars) and output element type. A symbolic `<via V>` policy parameter skips
/// op-specific term laws until specialization and takes its output element from a written
/// expected tensor/matrix type (refusing absent/inferred expectations with
/// `reducta_param_requires_expected_type`) while keeping the source-shaped tensor output.
///
/// # Diagnostics
///
/// Appends errors for non-kernel placement, invalid coordinate counts or terms, unsupported
/// positional operators, exclusive min/max (no identity seed), missing expected type on a
/// symbolic policy parameter, and invalid keys/domains.
/// A non-shaped source returns the error type before group/body traversal. Failed group-domain
/// proof also returns it, but other refusals may leave a provisional tensor type or domain;
/// callers must use diagnostics for admission. Child HIR and arena changes are not rolled back.
// WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
#[allow(clippy::too_many_arguments)]
pub(super) fn check_scan_expr(
    checker: &mut TypeChecker<'_>,
    op: HirReductionOp,
    total: HirScanTotal,
    source: &mut HirExpression,
    coordinates: &[(radix_hir::DefId, Symbol)],
    group: Option<&mut Box<HirExpression>>,
    group_domain: &mut Option<HirScanGroupDomain>,
    binding: (radix_hir::DefId, Symbol),
    body: &mut HirBlock,
    expected: Option<TypeId>,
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
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::ForLoopApudArityMismatch,
                SemanticErrorKind::TypeMismatch,
                span,
            )
            .with_arg("expected", expected.to_string())
            .with_arg("actual", actual.to_string()),
        ),
    }
    if !checker.body.posture.is_nucleum_entry() {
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
    let coordinate_ty = if checker.body.posture.is_nucleum_entry() {
        checker.width_type(NumericWidth::I32)
    } else {
        checker.number_type()
    };
    // The coordinate list type is interned here because lowering reads it
    // from the read-only type table, not from the source form.
    checker.types.array(coordinate_ty);
    for (id, _) in coordinates {
        checker.insert_binding(*id, coordinate_ty);
    }
    checker.seed_coordinates(dispatch, None, coordinates);
    let grouped = group.is_some();
    if let Some(group) = group {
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
    // A scan term's `redde` must not constrain the enclosing function's return channel.
    // Infer its type locally, then restore the outer channels before enforcing body laws.
    let ((), inferred) = checker.with_inferred_return(|tc| {
        tc.check_block(body, None);
    });
    let term_ty = inferred.unwrap_or(checker.error_type);
    super::reduction::check_reducta_body_laws(checker, coordinates, binding, body);
    checker.release_range_binders(coordinates.iter().map(|(id, _)| *id));
    checker.pop_scope();

    let term_ty = checker.resolve_inferred_type(term_ty);
    let boolean = checker.types.primitive(Primitive::Bool);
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
    } else if !matches!(op, HirReductionOp::Param(_))
        && !super::reduction::is_numeric_scalar(checker.types, term_ty)
    {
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
        HirReductionOp::Sum | HirReductionOp::Product => checker.sum_result_type(term_ty),
        HirReductionOp::Max | HirReductionOp::Min => term_ty,
        HirReductionOp::Param(_) => {
            let Some(expected_ty) = super::reduction::concrete_expected_type(checker, expected)
            else {
                checker.error_issue(
                    SemanticErrorKind::LoweringError,
                    super::reduction::ISSUE_REDUCTA_PARAM_REQUIRES_EXPECTED_TYPE,
                    span,
                );
                return checker.error_type;
            };
            if expected_ty == checker.error_type {
                return checker.error_type;
            }
            match checker.types.get(expected_ty) {
                Type::Tensor(elem, _) | Type::Matrix(elem, _) => {
                    let elem = checker.resolve_inferred_type(*elem);
                    if checker.is_infer(elem) || checker.infer_union_var_of(elem).is_some() {
                        checker.error_issue(
                            SemanticErrorKind::LoweringError,
                            super::reduction::ISSUE_REDUCTA_PARAM_REQUIRES_EXPECTED_TYPE,
                            span,
                        );
                        return checker.error_type;
                    }
                    elem
                }
                _ => term_ty,
            }
        }
        // Positional operators are refused by name above; the error type keeps
        // the match exhaustive without inventing a positional result shape.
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

/// Borrow source-ordered key expressions from an already-checked group.
///
/// A nonempty array of plain expressions is the multi-key spelling. Spreads, holes, and
/// empty arrays diagnose at the group's span. A non-array expression of list, tuple, tensor,
/// or matrix type diagnoses at the supplied scan span; otherwise it is the single-key case.
/// Returns `None` after a syntax refusal. `Some` checks neither key integer types nor finite
/// domains, which the caller validates separately; dynamic expressions can be valid keys.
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

/// Derive one inclusive finite key domain using an already-established integer width.
///
/// `key` must be checked HIR; `coordinates` map paths to source axes, and `dimensions` is the
/// literal extent list when available. A resolved integer constant gives a point domain; a
/// coordinate with a known extent gives `0..=extent-1`. A zero extent intentionally yields
/// `max < min`, the HIR representation of an empty domain.
///
/// Other expressions use `scan_key_interval`. Saturated fallback endpoints at `i128::MIN`
/// or `i128::MAX` are refused, not treated as proven bounds. A complete width range is stored
/// as `IntegerWidth` only for a coordinate or stored-value boundary; arithmetic keeps an
/// explicit interval, preserving widened bounds. Returns `None` silently when proof fails;
/// the caller emits the domain diagnostic. Does not check dense-state resource limits.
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

/// Compose a key's inclusive mathematical interval without narrowing intermediate arithmetic.
///
/// Constants are points. Coordinate paths use literal axis extents, or their annotated
/// integer width if extents are unavailable. Other paths and stored boundaries consult
/// `value_range`; absent types/facts can therefore lose a proof. Supported binary operators
/// and unary negation/bit-not recurse through shared interval arithmetic, including its
/// saturating endpoints, which `scan_key_domain` must reject before publishing a domain.
/// All other shapes or unsupported binary range operations return `None` without diagnostics.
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

/// Identify key forms eligible for the checker's stored-value range lookup.
///
/// Paths, field/index reads, calls, method calls, `verte`, conversions, and widening qualify.
/// True only selects a lookup/full-width representation policy; it does not guarantee that
/// a type or range fact exists. Ordinary arithmetic is excluded so its wider intermediate
/// interval cannot be replaced by a destination integer width.
fn scan_key_is_stored_boundary(key: &HirExpression) -> bool {
    matches!(
        &key.kind,
        HirExpressionKind::Path(_)
            | HirExpressionKind::Field(..)
            | HirExpressionKind::Index(..)
            | HirExpressionKind::Call(..)
            | HirExpressionKind::MethodCall(..)
            | HirExpressionKind::Ascribe { .. }
            | HirExpressionKind::Conversion { .. }
            | HirExpressionKind::Widen { .. }
    )
}
