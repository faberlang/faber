//! Typecheck aligned list iteration represented by HIR `IteraLockstep`.
//!
//! `lower/stmt.rs` produces name binders and normally at least two sources;
//! `expr.rs` dispatches here with the mutable source expressions and body.
//! Definition IDs, types, and symbols must belong to the checker's current HIR,
//! arena, and interner. Sources are checked before the binder scope is installed.
//! Tensor sources are admitted only when every source is a tensor, the shape
//! preflight proves equal rank and every extent, and storage independence is
//! proved separately; equal shape is never a storage-identity certificate.
//!
//! Admission requires one binder per source, at most one shared coordinate, and
//! either all list carriers (after access-marker peeling) or all proved-equal,
//! storage-independent tensor carriers. Lockstep lists are admitted only
//! when exact lengths agree, a dominating flow fact equates immutable source
//! lengths, the sources are one immutable binding, or adjacent half-open
//! windows partition a common immutable list as `[0 ‥ n - 1]` and `[1 ‥ n]`.
//! Exact evidence comes from expression-only array literals and immutable paths
//! with a recorded initializer length; bounded capacity is only an upper bound.
//! Direct range heads admit unknown lengths on guarded paths and on targets
//! that walk to the shortest range; other targets retain the explicit-only refusal.
//! Direct interval HIR prepares bound types and constant count evidence;
//! lowering retains authored range-lockstep heads in this node so their sources
//! and binders reach these scope and length laws.
//!
//! Diagnostics accumulate while source and body checking continue, and the
//! expression returns `vacuum` even on error. Scope and coordinate range facts
//! are removed on normal return; source/body typing, inference changes, and
//! diagnostics remain. `lockstep_shape.rs` owns the tensor evidence comparison
//! and `lockstep_independence.rs` owns storage separation and body accesses;
//! `loop_shape.rs` protects named iterated collections in the body. Neither
//! successful type recovery nor equal tensor shapes authorize emission of a
//! program with errors.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_lexer::Span;
use radix_types::Magnus;

/// Check source/binder alignment, type loop-local names, and check the body.
///
/// The caller supplies lowered name bindings with distinct definition identities
/// and a nonempty source list (normally two or more); this function does not
/// enforce the minimum source count. Coordinates are `numerus`, and paired value
/// binders receive source element types. No expected type is imposed on sources.
///
/// Arity, coordinate, carrier, and known-length failures append type diagnostics
/// without stopping traversal. On a binder-count error only zipped source/binder
/// pairs are installed for recovery, never a valid partial walk. Returns the
/// arena's `vacuum` type, not a success token; callers must retain diagnostics.
/// A temporary scope and loop-shape context are restored before returning.
/// Excess coordinates are all installed for body recovery after their diagnostic;
/// neither binder recovery nor the body's tail expression changes the unit result.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn check_lockstep_expr(
    checker: &mut TypeChecker<'_>,
    sources: &mut [HirExpression],
    coordinates: &[(DefId, Symbol)],
    bindings: &[(DefId, Symbol)],
    mutable: bool,
    guard_prelude_len: usize,
    carried_head: bool,
    threaded: bool,
    guard: Option<&mut radix_hir::HirLoopGuard>,
    filter: Option<&mut HirExpression>,
    body: &mut HirBlock,
    span: Span,
) -> TypeId {
    check_lockstep_expr_with_lane(
        checker,
        sources,
        coordinates,
        bindings,
        mutable,
        guard_prelude_len,
        carried_head,
        threaded,
        false,
        guard,
        filter,
        body,
        span,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn check_lockstep_expr_with_lane(
    checker: &mut TypeChecker<'_>,
    sources: &mut [HirExpression],
    coordinates: &[(DefId, Symbol)],
    bindings: &[(DefId, Symbol)],
    mutable: bool,
    guard_prelude_len: usize,
    carried_head: bool,
    threaded: bool,
    lane_body: bool,
    guard: Option<&mut radix_hir::HirLoopGuard>,
    filter: Option<&mut HirExpression>,
    body: &mut HirBlock,
    span: Span,
) -> TypeId {
    // A mismatched walk cannot be admitted. Continue checking its children
    // to collect independent errors, rather than treating zip's truncation as
    // a valid interpretation of the source.
    if sources.len() != bindings.len() {
        checker.errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::ForLoopLockstepSourceBinderArityMismatch,
                SemanticErrorKind::TypeMismatch,
                span,
            )
            .with_arg("expected", sources.len().to_string())
            .with_arg("actual", bindings.len().to_string()),
        );
    }

    // Shared `apud` cardinality: one coordinate names the shared index; more
    // than one never grows with the series.
    if coordinates.len() > 1 {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::ForLoopLockstepAtCoordinateCardinality,
            span,
        );
    }

    let number = checker.number_type();
    let mut element_tys = Vec::with_capacity(bindings.len());
    let mut lengths = Vec::with_capacity(sources.len());
    let mut tensor_shapes = Vec::new();
    let mut all_tensor_sources = true;
    let mut all_length_sources = true;
    // Source expressions see only the surrounding scope, never the binders
    // introduced by this head. Keep all element types, including error sentinels,
    // so a refused carrier does not prevent checking its corresponding binder.
    for source in sources.iter_mut() {
        let errors_before = checker.errors.len();
        // A range source is a direct walk entry: a literal nonpositive step is
        // deferred to that source's `RangeStep` trap, as for every loop head.
        let source_ty = if matches!(source.kind, HirExpressionKind::Range { .. }) {
            checker.check_expr_as_direct_walk_source(source)
        } else {
            checker.check_expr(source)
        };
        // An invalid source cannot establish a meaningful length comparison,
        // even if interval recovery produced a usable bound type.
        if matches!(source.kind, HirExpressionKind::Range { .. })
            && checker.errors.len() != errors_before
        {
            all_length_sources = false;
        }
        // Only direct interval heads are prepared here. An interval-valued
        // collection expression retains the existing carrier refusal.
        if matches!(source.kind, HirExpressionKind::Range { .. })
            && let Some(bound) = checker.intervallum_bound_type(source_ty)
        {
            all_tensor_sources = false;
            element_tys.push(bound);
            lengths.push(range_length_wide(source, checker.types));
            continue;
        }
        let dispatch_ty = checker
            .types
            .peel_access_marker(checker.resolve_inferred_type(source_ty))
            .1;
        let source_kind = checker.types.get(dispatch_ty).clone();
        let (element, length) = match source_kind {
            Type::Array(inner) => {
                all_tensor_sources = false;
                (inner, source_length(checker, source).map(Magnus::from_u64))
            }
            Type::BoundedArray { element, .. } | Type::RangedArray { element, .. } => {
                all_tensor_sources = false;
                (
                    element,
                    source_length(checker, source).map(Magnus::from_u64),
                )
            }
            Type::Tensor(elem, shape) => {
                tensor_shapes.push((shape, source.span));
                // Concrete tensor extents also contribute an element-count
                // witness to the independent equal-length check below.
                (elem, tensor_static_length_wide(checker, shape))
            }
            // A record or genus subject is walked with one `apud` name, never
            // joined; refuse the comma/`et` head by name instead of asking for
            // a list carrier the source never claimed to be.
            Type::Record(_) | Type::Struct(_) => {
                all_length_sources = false;
                super::for_fields::refuse_joined_field_walk(checker, dispatch_ty, source.span);
                (checker.error_type, None)
            }
            Type::Map(..) | Type::Ledger(..) | Type::Set(_) => {
                all_tensor_sources = false;
                all_length_sources = false;
                checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ForLoopLockstepMapOrSetUnsupported,
                    source.span,
                );
                (checker.error_type, None)
            }
            Type::Error => {
                all_tensor_sources = false;
                all_length_sources = false;
                (checker.error_type, None)
            }
            _ => {
                all_tensor_sources = false;
                // Preserve the ordinary not-iterable/cursor diagnostic for
                // sources with no iteration surface. Other iterable carriers
                // receive the lockstep-specific list requirement.
                let errors_before = checker.errors.len();
                checker.itera_element_type(dispatch_ty, radix_hir::HirForMode::From, source.span);
                if checker.errors.len() == errors_before {
                    checker.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::ForLoopLockstepSourceRequiresList,
                        source.span,
                    );
                }
                (checker.error_type, None)
            }
        };
        element_tys.push(element);
        lengths.push(length);
    }

    // Only tensor terms participate in shape comparison, even when the head
    // mixes carrier kinds. Equal shapes are necessary evidence; independence
    // below is the separate storage proof, so equal shape never certifies
    // distinct storage. Mixed carrier heads or unproved tensor shapes keep
    // the list-carrier refusal.
    let shape_errors_before = checker.errors.len();
    super::lockstep_shape::check_tensor_shapes(checker, &tensor_shapes);
    let tensor_shapes_proven = all_tensor_sources
        && !tensor_shapes.is_empty()
        && tensor_shapes.len() == sources.len()
        && checker.errors.len() == shape_errors_before;
    if tensor_shapes_proven {
        super::lockstep_independence::prove_tensor_independence(
            checker,
            sources,
            coordinates,
            body,
        );
    } else {
        for (_, span) in &tensor_shapes {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ForLoopLockstepSourceRequiresList,
                *span,
            );
        }
    }

    // Known mismatches are rejected; unknown range lengths require a runtime guard.
    // Preserve explicit-only refusal on other targets, whose range emitters may
    // still stop at the shortest cursor. The pre-existing implied-range admission
    // is unchanged; the guarded MIR and Rust paths also admit explicit ranges.
    // CLIF, Rust, Swift, TypeScript, Go and Python guard desugared carried range heads.
    // Other carried heads retain their static proof requirement. Faber re-emits
    // the authored head, leaving its runtime guard to the eventual target.
    let carried_range_target = checker.config.target.guards_carried_range_lockstep()
        || matches!(checker.config.target, Target::MirClif | Target::HirFaber)
        || checker.config.target.supports_python_range_lockstep();
    let guarded_range_target =
        checker.config.target.guards_range_lockstep() || (carried_head && carried_range_target);
    // Go guards mixed machine and unbounded integer range heads.
    let go_integer_mixed = checker.config.target.is_go()
        && sources.iter().zip(&element_tys).all(|(source, ty)| {
            !matches!(source.kind, HirExpressionKind::Range { .. })
                || match checker.types.get(checker.resolve_inferred_type(*ty)) {
                    Type::Primitive(Primitive::Int | Primitive::Signed) => true,
                    Type::SizedNumeric(Primitive::Int, width) => width.is_unbounded(),
                    _ => false,
                }
        });
    // A non-threaded, non-carried head mixing a written range with a
    // collection: guarded targets admit it, Go admits integer range heads,
    // and the artifact targets admit it because Faber re-emission and the
    // analyzed artifact carry the authored head unchanged, leaving the
    // entry guard (or the backend's own named refusal) to the eventual target.
    let artifact_target = matches!(checker.config.target, Target::HirFaber | Target::HirFhir);
    let written_range =
        |source: &HirExpression| matches!(source.kind, HirExpressionKind::Range { .. });
    let mixed_range_head = !threaded
        && !carried_head
        && sources.iter().any(|source| written_range(source))
        && sources.iter().any(|source| !written_range(source));
    let guarded =
        checker.config.target.guards_mixed_range_lockstep() || go_integer_mixed || artifact_target;
    // A mismatch among exact witnesses is more informative than an unrelated
    // unknown source length, so report it once and do not add `unproven` too.
    if all_length_sources
        && sources.len() > 1
        && !tensor_shapes_proven
        && !(matches!(checker.config.target, Target::MirClif | Target::MirStepper)
            && sources.iter().any(range_needs_entry_step_check))
    {
        let expected_length = lengths.iter().flatten().next();
        if let Some(expected) = expected_length
            && let Some(actual) = lengths.iter().flatten().find(|actual| *actual != expected)
        {
            checker.errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch,
                    SemanticErrorKind::TypeMismatch,
                    span,
                )
                .with_arg("expected", expected.to_string())
                .with_arg("actual", actual.to_string()),
            );
        } else if lengths.iter().any(Option::is_none)
            && !(!threaded
                && sources
                    .iter()
                    .all(|source| matches!(source.kind, HirExpressionKind::Range { .. }))
                && (!carried_head || carried_range_target)
                && (guarded_range_target
                    || (carried_head && checker.config.target.supports_python_range_lockstep())
                    || sources.iter().any(|source| {
                        matches!(
                            source.kind,
                            HirExpressionKind::Range {
                                implied_start: true,
                                ..
                            }
                        )
                    })))
            && !(mixed_range_head && guarded)
            && !all_same_immutable_path(checker, sources)
            && !all_pair_lengths_proven(checker, sources)
        {
            // A head that mixes a written range with a collection is admitted
            // only where the target guards its lengths at entry (Go admits
            // integer range heads and names its own refusal downstream). On an
            // unguarded target it keeps the named mixed-source refusal instead
            // of the generic unproven length.
            let issue = if mixed_range_head {
                radix_diagnostics::DiagnosticId::ForLoopLockstepMixedSourceModes
            } else {
                radix_diagnostics::DiagnosticId::ForLoopLockstepLengthUnproven
            };
            checker.error_id(SemanticErrorKind::TypeMismatch, issue, span);
        }
    }

    let mut coordinate_types = vec![number; coordinates.len()];
    if threaded
        && tensor_shapes_proven
        && let Some(first_ty) = sources.first().and_then(|first| first.ty)
    {
        if checker.body.posture.is_air_function() || checker.body.posture.is_nucleum_entry() {
            checker.kernel_apud_coordinates(first_ty, &mut coordinate_types);
        }
        super::tensor_index::record_coordinate_binder_extents(checker, first_ty, coordinates);
    }
    checker.push_scope();
    for ((def_id, _), ty) in coordinates.iter().zip(coordinate_types) {
        checker.insert_binding(*def_id, ty);
        if threaded {
            checker.loop_facts.dimension_binders.insert(*def_id);
        }
    }
    for ((def_id, _), element) in bindings.iter().zip(element_tys.iter()) {
        checker.insert_binding_with_scalar(*def_id, *element, false, mutable);
    }
    // The range producer decides which carriers and sources provide a bound.
    if let Some(first) = sources.first()
        && let Some(first_ty) = first.ty
    {
        checker.seed_coordinates(first_ty, Some(first), coordinates);
    }
    for source in sources.iter() {
        checker.mark_loop_bounds_fact_sensitive(source);
    }
    if lane_body {
        checker.flow.fact_loss.thread_lane_body_depth += 1;
    }
    checker.check_loop_block_guarded_over(sources.iter(), guard_prelude_len, guard, filter, body);
    if lane_body {
        checker.flow.fact_loss.thread_lane_body_depth -= 1;
    }
    checker.release_range_binders(coordinates.iter().map(|(def_id, _)| *def_id));
    checker.pop_scope();
    checker.vacuum_type()
}

/// Check exact length equality for a lockstep reduction whose sources are all written ranges.
pub(super) fn check_range_lockstep_lengths(
    checker: &mut TypeChecker<'_>,
    sources: &[&HirExpression],
    span: Span,
) {
    if sources.len() < 2 {
        return;
    }
    let defer_mismatch = matches!(checker.config.target, Target::MirClif | Target::MirStepper)
        && sources
            .iter()
            .any(|source| range_needs_entry_step_check(source));
    let lengths: Vec<_> = sources
        .iter()
        .map(|source| {
            if matches!(source.kind, HirExpressionKind::Range { .. }) {
                range_length_wide(source, checker.types).or_else(|| {
                    // An implied range ending at or below its start has zero or
                    // one member for every valid stride. Validate the stride at entry.
                    if checker.config.target != Target::MirClif {
                        return None;
                    }
                    let HirExpressionKind::Range {
                        start, end, kind, ..
                    } = &source.kind
                    else {
                        return None;
                    };
                    let start = exact_range_bound(start, checker.types)?;
                    let end = exact_range_bound(end, checker.types)?;
                    if end < start
                        || (end == start && matches!(kind, radix_hir::HirRangeKind::Exclusive))
                    {
                        Some(Magnus::zero())
                    } else if end == start && matches!(kind, radix_hir::HirRangeKind::Inclusive) {
                        Some(Magnus::one())
                    } else {
                        None
                    }
                })
            } else {
                let ty = source.ty?;
                let ty = checker
                    .types
                    .peel_access_marker(checker.resolve_inferred_type(ty))
                    .1;
                match checker.types.get(ty) {
                    Type::Tensor(_, shape) | Type::Matrix(_, shape) => {
                        tensor_static_length_wide(checker, *shape)
                    }
                    _ => None,
                }
            }
        })
        .collect();
    if defer_mismatch {
        if sources
            .iter()
            .any(|source| !matches!(source.kind, HirExpressionKind::Range { .. }))
            && !sources
                .iter()
                .filter(|source| matches!(source.kind, HirExpressionKind::Range { .. }))
                .all(|source| mir_guarded_range_carrier(checker, source))
        {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ForLoopLockstepLengthUnproven,
                span,
            );
        }
        return;
    }
    let expected = lengths.iter().flatten().next();
    if let Some(expected) = expected
        && let Some(actual) = lengths.iter().flatten().find(|actual| *actual != expected)
    {
        checker.errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch,
                SemanticErrorKind::TypeMismatch,
                span,
            )
            .with_arg("expected", expected.to_string())
            .with_arg("actual", actual.to_string()),
        );
    } else if lengths.iter().any(Option::is_none)
        && !(checker.config.target.guards_dynamic_range_reductions()
            && sources
                .iter()
                .all(|source| matches!(source.kind, HirExpressionKind::Range { .. })))
        // The artifact targets carry the authored mixed head unchanged, as for
        // loops: the eventual target guards its extents or refuses by name.
        && !((checker.config.target.guards_mixed_tensor_range_reductions()
            || matches!(checker.config.target, Target::HirFaber | Target::HirFhir))
            && (!matches!(checker.config.target, Target::MirClif | Target::MirStepper)
                || sources.iter().any(|source| !matches!(source.kind, HirExpressionKind::Range { .. })))
            && sources.iter().all(|source| {
                if matches!(checker.config.target, Target::MirClif | Target::MirStepper)
                    && matches!(source.kind, HirExpressionKind::Range { .. })
                {
                    return mir_guarded_range_carrier(checker, source);
                }
                matches!(source.kind, HirExpressionKind::Range { .. })
                    || source.ty.is_some_and(|ty| {
                        let ty = checker
                            .types
                            .peel_access_marker(checker.resolve_inferred_type(ty))
                            .1;
                        matches!(checker.types.get(ty), Type::Tensor(..) | Type::Matrix(..))
                    })
            }))
    {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::ForLoopLockstepLengthUnproven,
            span,
        );
    }
}

// MIR's guarded extent arithmetic uses signed machine-width endpoints.
fn mir_guarded_range_carrier(checker: &TypeChecker<'_>, source: &HirExpression) -> bool {
    source.ty.is_some_and(|ty| {
        let ty = checker
            .types
            .peel_access_marker(checker.resolve_inferred_type(ty))
            .1;
        let Type::Range(element, _) = checker.types.get(ty) else {
            return false;
        };
        let element = checker
            .types
            .peel_access_marker(checker.resolve_inferred_type(*element))
            .1;
        match checker.types.get(element) {
            Type::Primitive(Primitive::Int | Primitive::Signed) => true,
            Type::SizedNumeric(Primitive::Int, width) => {
                width.integer_range().is_some_and(|(min, max)| {
                    min >= i128::from(i64::MIN) && max <= i128::from(i64::MAX)
                })
            }
            _ => false,
        }
    })
}

// A nonpositive step traps at source entry, before length preflight. On MIR,
// an unknown step must also reach its entry check before a mismatch can trap.
fn range_needs_entry_step_check(source: &HirExpression) -> bool {
    match &source.kind {
        HirExpressionKind::Range {
            step_fact: radix_hir::HirRangeStepFact::KnownNonpositive,
            ..
        } => true,
        HirExpressionKind::Range {
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            step: Some(_),
            ..
        } => true,
        _ => false,
    }
}

/// Exact count for a literal interval, without assuming dynamic steps are valid.
fn range_length_wide(source: &HirExpression, types: &TypeTable) -> Option<Magnus> {
    let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        ..
    } = &source.kind
    else {
        return None;
    };
    let start = exact_range_bound(start, types)?;
    let end = exact_range_bound(end, types)?;
    let step = match step {
        Some(step) => exact_range_bound(step, types)?,
        None => Magnus::one(),
    };
    if step <= Magnus::zero() {
        return None;
    }
    // Every range (ascending `range`/`exclusive`/`inclusive` and descending
    // `reverse`) shares the same ascending interval `[start, end)` / `[start, end]`:
    // inverted bounds are empty, and `reverse` walks the same element count downward.
    if end < start {
        return Some(Magnus::zero());
    }
    if let (Some(start), Some(end), Some(step)) = (start.to_i128(), end.to_i128(), step.to_i128())
        && let Some(length) = literal_range_length_wide(
            start,
            end,
            step,
            matches!(kind, radix_hir::HirRangeKind::Inclusive),
        )
    {
        return Some(Magnus::from_u128(length));
    }
    let distance = &end - &start;
    let inclusive = matches!(kind, radix_hir::HirRangeKind::Inclusive);
    if inclusive {
        Some(&distance.div_floor(&step).ok()? + &Magnus::one())
    } else if distance.is_zero() {
        Some(Magnus::zero())
    } else {
        Some(&(&distance - &Magnus::one()).div_floor(&step).ok()? + &Magnus::one())
    }
}

// Fold only literal conversions whose destination provably contains the value.
// Routed or recovering conversions may have other semantics.
fn exact_range_bound(expr: &HirExpression, types: &TypeTable) -> Option<Magnus> {
    if let HirExpressionKind::Conversion {
        source,
        target: radix_hir::HirConversionTarget::Type(target),
        params,
        recovery: None,
        route: None,
        ..
    } = &expr.kind
        && params.is_empty()
        && is_integer_literal(source)
    {
        let value = super::integer_range::const_int_exact(source)?;
        if matches!(types.get(*target), Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() || width.integer_range().is_some_and(|(min, max)| value.to_i128().is_some_and(|v| v >= min && v <= max)))
        {
            return Some(value);
        }
    }
    let value = super::integer_range::const_int_exact(expr)?;
    // Large arithmetic may have overflowed a bounded intermediate before reaching
    // this bound. Only extend the old i128 proof to unbounded literal values.
    (value.to_i128().is_some() || is_integer_literal(expr)).then_some(value)
}

fn is_integer_literal(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::BigInt(_)) => true,
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => matches!(
            inner.kind,
            HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::BigInt(_))
        ),
        _ => false,
    }
}

fn literal_range_length_wide(start: i128, end: i128, step: i128, inclusive: bool) -> Option<u128> {
    if step <= 0 {
        return None;
    }
    if end < start {
        return Some(0);
    }
    // Bounds may span the full signed domain even when a large step makes
    // their iteration count small enough to prove. Compute distance unsigned.
    let distance = start.abs_diff(end);
    let step = step as u128;
    let count = if inclusive {
        (distance / step).checked_add(1)?
    } else {
        let quotient = distance / step;
        quotient.checked_add(u128::from(distance % step != 0))?
    };
    Some(count)
}

/// Exact length evidence for a list source, including immutable local snapshots.
///
/// A capacity annotation is deliberately absent: it proves an upper bound, not
/// the current number of elements. Mutable paths cannot reuse their initializer
/// snapshot because later stores or calls may have changed the live length.
fn source_length(checker: &TypeChecker<'_>, source: &HirExpression) -> Option<u64> {
    match &source.kind {
        HirExpressionKind::Array(elements)
            if elements
                .iter()
                .all(|entry| matches!(entry, HirArrayElement::Expr(_))) =>
        {
            u64::try_from(elements.len()).ok()
        }
        HirExpressionKind::Path(def_id) if !checker.path_binding_is_mutable(source) => checker
            .const_values
            .static_collection_lengths
            .get(def_id)
            .copied(),
        _ => None,
    }
}

/// Exact element count evidence for a tensor with concrete extents.
///
/// This count participates only in the equal-length diagnostic. Tensor sources
/// still receive `itera_lockstep_source_requires_lista` and can never be
/// admitted by this proof.
pub(super) fn tensor_static_length(checker: &mut TypeChecker<'_>, shape: IndexId) -> Option<u64> {
    tensor_static_length_wide(checker, shape)?.to_u64()
}

fn tensor_static_length_wide(checker: &mut TypeChecker<'_>, shape: IndexId) -> Option<Magnus> {
    let shape = checker.canonicalize_index(shape);
    let extents = match checker.types.get_index(shape) {
        IndexExpr::Tuple(dimensions) => dimensions.clone(),
        IndexExpr::Infer(_) | IndexExpr::Unspecified => return None,
        _ => vec![shape],
    };
    let extents: Option<Vec<_>> = extents
        .into_iter()
        .map(|extent| {
            let extent = checker.resolve_index(extent);
            radix_types::evaluate_index_dimension(extent, checker.types).ok()?
        })
        .collect();
    let extents = extents?;
    if extents.contains(&0) {
        return Some(Magnus::zero());
    }
    Some(extents.into_iter().fold(Magnus::one(), |length, extent| {
        &length * &Magnus::from_u64(extent)
    }))
}

fn all_pair_lengths_proven(checker: &TypeChecker<'_>, sources: &[HirExpression]) -> bool {
    if sources.len() < 2 {
        return false;
    }
    for left in 0..sources.len() {
        for right in left + 1..sources.len() {
            let same_immutable = matches!(
                (&sources[left].kind, &sources[right].kind),
                (HirExpressionKind::Path(a), HirExpressionKind::Path(b))
                    if a == b && !checker.path_binding_is_mutable(&sources[left])
            );
            let guarded = match (&sources[left].kind, &sources[right].kind) {
                (HirExpressionKind::Path(a), HirExpressionKind::Path(b))
                    if !checker.path_binding_is_mutable(&sources[left])
                        && !checker.path_binding_is_mutable(&sources[right]) =>
                {
                    checker.flow.range_flow.proves_equal_length(*a, *b)
                }
                _ => false,
            };
            if !same_immutable
                && !guarded
                && !adjacent_pair_slices(checker, &sources[left], &sources[right])
            {
                return false;
            }
        }
    }
    true
}

/// Recognize the adjacent half-open windows `[0 ‥ n - 1]` and `[1 ‥ n]`
/// over the same immutable list binding. This structural witness says the two
/// windows have the same number of elements without evaluating either length.
fn adjacent_pair_slices(
    checker: &TypeChecker<'_>,
    left: &HirExpression,
    right: &HirExpression,
) -> bool {
    fn literal(expr: &HirExpression, expected: u64) -> bool {
        matches!(&expr.kind, HirExpressionKind::Literal(HirLiteral::Int(value)) if *value == expected)
    }
    fn path(expr: &HirExpression) -> Option<DefId> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => Some(*def_id),
            _ => None,
        }
    }
    fn bounds(expr: &HirExpression) -> Option<(&HirExpression, &HirExpression, &HirExpression)> {
        let HirExpressionKind::Index(base, range) = &expr.kind else {
            return None;
        };
        path(base)?;
        let HirExpressionKind::Range {
            start,
            end,
            step: None,
            kind: radix_hir::HirRangeKind::Exclusive,
            ..
        } = &range.kind
        else {
            return None;
        };
        Some((base, start, end))
    }
    let (Some((left_base, left_start, left_end)), Some((right_base, right_start, right_end))) =
        (bounds(left), bounds(right))
    else {
        return false;
    };
    if path(left_base) != path(right_base)
        || checker.path_binding_is_mutable(left_base)
        || !literal(left_start, 0)
        || !literal(right_start, 1)
    {
        return false;
    }
    let HirExpressionKind::Binary(HirBinOp::Sub, n_minus_one, one) = &left_end.kind else {
        return false;
    };
    if !literal(one, 1) {
        return false;
    }
    path(n_minus_one).is_some_and(|left_n| path(right_end) == Some(left_n))
}

/// Whether every source is the same visible immutable binding.
///
/// Identity proves pairwise equality even when no exact numerical length is
/// available. The rule intentionally excludes mutable bindings and arbitrary
/// equivalent-looking expressions.
fn all_same_immutable_path(checker: &TypeChecker<'_>, sources: &[HirExpression]) -> bool {
    let Some(HirExpression {
        kind: HirExpressionKind::Path(first),
        ..
    }) = sources.first()
    else {
        return false;
    };
    sources.iter().all(|source| {
        matches!(source.kind, HirExpressionKind::Path(def_id) if def_id == *first)
            && !checker.path_binding_is_mutable(source)
    })
}

#[cfg(test)]
#[path = "lockstep_length_test.rs"]
mod length_tests;

#[cfg(test)]
#[path = "lockstep_range_test.rs"]
mod range_tests;
