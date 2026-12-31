//! Member counts for finite mappings and their space operands.
//!
//! Expression and index handles are local to the supplied arena and type table.
//! Generic mappings are instantiated before counting, so opaque index arithmetic
//! is re-evaluated after specialization rather than guessed from its display.

use handroll::{FxHashMap, FxHashSet};
use radix_lexer::Symbol;

use crate::space::{
    DensePosition, EXACT_COUNT_BUDGET, SpaceAxisDomain, SpaceAxisValue, SpaceBinderFiber,
    SpaceBinderSpec, SpaceCapacityError, SpaceCardinality, SpaceCardinalityUnknownReason,
    SpaceDomainSpec, SpacePointValue, SpacePredicateExpr, SpaceSetError, SpaceSpecializeError,
    substitute_index_expr,
};
use crate::space_count::SpaceCount;
use crate::space_expr::{SpaceExprArena, SpaceExprId, SpaceExprLimit, SpaceMemberCount};
use crate::{AppliedArg, DefId, IndexArithmeticError, IndexExpr, IndexId, SpaceRef, TypeTable};

/// Maximum bits materialized for a numeric mapping count query.
/// Describing and inspecting a larger exact expression remains possible.
pub const NUMERIC_COUNT_BITS: u64 = 131_072;

/// Why a numeric mapping count cannot be materialized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MappingNumericError {
    /// An operand or size-dependent extent remains unresolved.
    Unresolved,
    /// The admitted-member predicate has no exact count yet.
    DeferredPredicate,
    /// The exact integer exceeds the numeric materialization budget.
    BudgetExceeded,
}

/// Materialize an admitted member count within the fixed numeric query budget.
pub fn numeric_count(
    space: &SpaceRef,
    types: &mut TypeTable,
) -> Result<SpaceCount, MappingNumericError> {
    let mut arena = SpaceExprArena::default();
    let count = member_count(space, types, &mut arena).map_err(|err| match err {
        MappingCountError::BudgetExceeded => MappingNumericError::BudgetExceeded,
        _ => MappingNumericError::Unresolved,
    })?;
    match count {
        Some(SpaceMemberCount::Exact(id)) if arena.is_concrete(id) => arena
            .materialize(id, NUMERIC_COUNT_BITS)
            .ok_or(MappingNumericError::BudgetExceeded),
        Some(SpaceMemberCount::Exact(_)) | None => Err(MappingNumericError::Unresolved),
        Some(SpaceMemberCount::UnknownPredicate) => Err(MappingNumericError::DeferredPredicate),
    }
}

/// Prove a concrete admitted-member count reaches a bounded threshold.
/// Unknown predicates and unresolved size parameters never establish a bound.
#[must_use]
pub fn count_at_least(space: &SpaceRef, types: &mut TypeTable, bound: u128) -> bool {
    let mut arena = SpaceExprArena::default();
    matches!(member_count(space, types, &mut arena), Ok(Some(SpaceMemberCount::Exact(id)))
        if arena.proves_at_least(id, bound))
}

/// Failure to resolve or count a mapping operand.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MappingCountError {
    /// An operand's specialization failed.
    Specialize(SpaceSpecializeError),
    /// An index substitution or extent is invalid.
    Arithmetic(IndexArithmeticError),
    /// Existing rectangular count computation failed.
    Capacity(SpaceCapacityError),
    /// Recursive mapping declarations or excessive nesting.
    Recursion,
    /// Symbolic expression resource limit reached.
    ExpressionLimit,
    /// Enumerating fibers for a non-constant dependent binder exceeded the count budget.
    BudgetExceeded,
}

/// The two point domains of a mapping after resolving named aliases and size arguments.
/// Refinements are scoped to this resolution and must accompany their source spans.
#[derive(Debug, Clone)]
pub struct SpaceMappingOperands {
    /// Admitted input points.
    pub domain: SpaceRef,
    /// Admitted output points.
    pub codomain: SpaceRef,
    /// Specialized predicates keyed by their original refinement spans.
    pub refinements: FxHashMap<(u32, u32), SpacePredicateExpr>,
}

/// The two ordered endpoint domains of a binary relation after resolving named aliases.
/// Refinements are scoped to this resolution and must accompany their source spans.
#[derive(Debug, Clone)]
pub struct SpaceRelationOperands {
    /// Left endpoint domain (first key).
    pub left: SpaceRef,
    /// Right endpoint domain (second key).
    pub right: SpaceRef,
    /// Specialized predicates keyed by their original refinement spans.
    pub refinements: FxHashMap<(u32, u32), SpacePredicateExpr>,
}

/// Resolve a binary relation's ordered endpoint references without expanding either side.
///
/// `None` means the reference is not a direct relation (for example a mapping whose
/// codomain happens to contain a relation). Named relation aliases are followed with
/// cycle detection.
pub fn relation_operands(
    space: &SpaceRef,
    types: &mut TypeTable,
) -> Result<Option<SpaceRelationOperands>, MappingCountError> {
    fn resolve(
        space: &SpaceRef,
        types: &mut TypeTable,
        active: &mut FxHashSet<DefId>,
        depth: usize,
    ) -> Result<Option<(SpaceRef, SpaceRef)>, MappingCountError> {
        if depth >= 128 {
            return Err(MappingCountError::Recursion);
        }
        match space {
            SpaceRef::Relation { left, right } => Ok(Some(((**left).clone(), (**right).clone()))),
            SpaceRef::Named(id) => {
                let Some(relation) = types.space_relation(*id).cloned() else {
                    return Ok(None);
                };
                if !active.insert(*id) {
                    return Err(MappingCountError::Recursion);
                }
                let result = resolve(&relation, types, active, depth + 1);
                active.remove(id);
                result
            }
            SpaceRef::Specialize { .. }
            | SpaceRef::Refine { .. }
            | SpaceRef::Binary { .. }
            | SpaceRef::Mapping { .. }
            | SpaceRef::Apply { .. }
            | SpaceRef::Binder { .. } => Ok(None),
        }
    }
    let Some((left, right)) = resolve(space, types, &mut FxHashSet::default(), 0)? else {
        return Ok(None);
    };
    Ok(Some(SpaceRelationOperands {
        left,
        right,
        refinements: FxHashMap::default(),
    }))
}

/// Whether `space` directly denotes an admitted or declared finite mapping space.
#[must_use]
pub fn is_mapping_ref(space: &SpaceRef, types: &TypeTable) -> bool {
    match space {
        SpaceRef::Mapping { .. } => true,
        SpaceRef::Named(id) => types.space_mapping(*id).is_some(),
        SpaceRef::Specialize { base, .. } => is_mapping_ref(base, types),
        SpaceRef::Refine { .. }
        | SpaceRef::Binary { .. }
        | SpaceRef::Relation { .. }
        | SpaceRef::Apply { .. }
        | SpaceRef::Binder { .. } => false,
    }
}

/// Whether `space` directly denotes a binary relation space (following named
/// aliases), rather than a mapping or product that merely contains one.
#[must_use]
pub fn is_direct_relation_ref(space: &SpaceRef, types: &TypeTable) -> bool {
    let mut current = space;
    for _ in 0..128 {
        match current {
            SpaceRef::Relation { .. } => return true,
            SpaceRef::Named(id) => match types.space_relation(*id) {
                Some(next) => current = next,
                None => return false,
            },
            SpaceRef::Specialize { .. }
            | SpaceRef::Refine { .. }
            | SpaceRef::Binary { .. }
            | SpaceRef::Mapping { .. }
            | SpaceRef::Apply { .. }
            | SpaceRef::Binder { .. } => return false,
        }
    }
    false
}

/// Resolve a mapping without expanding its input points.
///
/// `None` means the reference is not a known mapping. Any specialized predicate
/// overlay must be used when interpreting the returned operand references.
pub fn mapping_operands(
    space: &SpaceRef,
    types: &mut TypeTable,
) -> Result<Option<SpaceMappingOperands>, MappingCountError> {
    fn resolve(
        space: &SpaceRef,
        types: &mut TypeTable,
        active: &mut FxHashSet<DefId>,
        overlay: &mut FxHashMap<(u32, u32), SpacePredicateExpr>,
        depth: usize,
    ) -> Result<Option<(SpaceRef, SpaceRef)>, MappingCountError> {
        if depth >= 128 {
            return Err(MappingCountError::Recursion);
        }
        match space {
            SpaceRef::Mapping { domain, codomain } => {
                Ok(Some(((**domain).clone(), (**codomain).clone())))
            }
            SpaceRef::Named(id) => {
                let Some(spec) = types.space_mapping(*id).cloned() else {
                    return Ok(None);
                };
                if !active.insert(*id) {
                    return Err(MappingCountError::Recursion);
                }
                let result = if let Some(alias) = spec.alias {
                    resolve(&alias, types, active, overlay, depth + 1)
                } else {
                    Ok(Some((spec.domain, spec.codomain)))
                };
                active.remove(id);
                result
            }
            SpaceRef::Specialize { base, args } => {
                let SpaceRef::Named(id) = base.as_ref() else {
                    return Ok(None);
                };
                let Some(spec) = types.space_mapping(*id).cloned() else {
                    return Ok(None);
                };
                if spec.type_param_names.len() != args.len() {
                    return Err(MappingCountError::Specialize(
                        SpaceSpecializeError::ArityMismatch,
                    ));
                }
                let mut subst = FxHashMap::default();
                for (&name, arg) in spec.type_param_names.iter().zip(args) {
                    let AppliedArg::Size(index) = arg else {
                        return Err(MappingCountError::Specialize(
                            SpaceSpecializeError::SortMismatch,
                        ));
                    };
                    subst.insert(name, *index);
                }
                if !active.insert(*id) {
                    return Err(MappingCountError::Recursion);
                }
                let result = (|| {
                    let mut visited = FxHashSet::default();
                    if let Some(alias) = spec.alias {
                        let alias = substitute_ref(
                            &alias,
                            types,
                            &subst,
                            overlay,
                            &mut visited,
                            depth + 1,
                        )?;
                        resolve(&alias, types, active, overlay, depth + 1)
                    } else {
                        let domain = substitute_ref(
                            &spec.domain,
                            types,
                            &subst,
                            overlay,
                            &mut visited,
                            depth + 1,
                        )?;
                        let codomain = substitute_ref(
                            &spec.codomain,
                            types,
                            &subst,
                            overlay,
                            &mut visited,
                            depth + 1,
                        )?;
                        Ok(Some((domain, codomain)))
                    }
                })();
                active.remove(id);
                result
            }
            SpaceRef::Refine { .. }
            | SpaceRef::Binary { .. }
            | SpaceRef::Relation { .. }
            | SpaceRef::Apply { .. }
            | SpaceRef::Binder { .. } => Ok(None),
        }
    }
    let mut refinements = FxHashMap::default();
    let Some((domain, codomain)) =
        resolve(space, types, &mut FxHashSet::default(), &mut refinements, 0)?
    else {
        return Ok(None);
    };
    Ok(Some(SpaceMappingOperands {
        domain,
        codomain,
        refinements,
    }))
}

impl From<SpaceExprLimit> for MappingCountError {
    fn from(_: SpaceExprLimit) -> Self {
        Self::ExpressionLimit
    }
}

/// Count admitted members of a space, including nested finite mappings.
///
/// `Ok(None)` means an operand or a scalar extent cannot yet be resolved.
/// Predicates that cannot be counted yield `UnknownPredicate`, never capacity.
/// Specialization may append index nodes to `types`. The returned IDs belong to `arena`.
pub fn member_count(
    space: &SpaceRef,
    types: &mut TypeTable,
    arena: &mut SpaceExprArena,
) -> Result<Option<SpaceMemberCount>, MappingCountError> {
    count_ref(
        space,
        types,
        arena,
        &mut FxHashSet::default(),
        &FxHashMap::default(),
        &mut FxHashMap::default(),
        0,
    )
}

fn count_ref(
    space: &SpaceRef,
    types: &mut TypeTable,
    arena: &mut SpaceExprArena,
    active: &mut FxHashSet<DefId>,
    overlay: &FxHashMap<(u32, u32), SpacePredicateExpr>,
    memo: &mut FxHashMap<SpaceRef, Option<SpaceMemberCount>>,
    depth: usize,
) -> Result<Option<SpaceMemberCount>, MappingCountError> {
    if depth >= 128 {
        return Err(MappingCountError::Recursion);
    }
    if let SpaceRef::Named(id) = space
        && active.contains(id)
    {
        return Err(MappingCountError::Recursion);
    }
    if overlay.is_empty()
        && let Some(cached) = memo.get(space)
    {
        return Ok(*cached);
    }
    let result = match space {
        SpaceRef::Apply { .. } => Ok(None),
        SpaceRef::Binder { span, .. } => match types.space_binder_expr(*span).cloned() {
            Some(spec) => count_binder(&spec, types, arena, active, overlay, memo, depth + 1),
            None => Ok(None),
        },
        SpaceRef::Named(id) if types.space_binder(*id).is_some() => {
            let Some(spec) = types.space_binder(*id).cloned() else {
                return Ok(None);
            };
            if !active.insert(*id) {
                return Err(MappingCountError::Recursion);
            }
            let result = count_binder(&spec, types, arena, active, overlay, memo, depth + 1);
            active.remove(id);
            result
        }
        SpaceRef::Relation { left, right } => {
            count_relation(left, right, types, arena, active, overlay, memo, depth + 1)
        }
        SpaceRef::Named(id) if types.space_relation(*id).is_some() => {
            let Some(relation) = types.space_relation(*id).cloned() else {
                return Ok(None);
            };
            if !active.insert(*id) {
                return Err(MappingCountError::Recursion);
            }
            let result = count_ref(&relation, types, arena, active, overlay, memo, depth + 1);
            active.remove(id);
            result
        }
        SpaceRef::Mapping { domain, codomain } => count_mapping(
            domain,
            codomain,
            types,
            arena,
            active,
            overlay,
            memo,
            depth + 1,
        ),
        SpaceRef::Named(id) if types.space_mapping(*id).is_some() => {
            let Some(spec) = types.space_mapping(*id).cloned() else {
                return Ok(None);
            };
            if !active.insert(*id) {
                return Err(MappingCountError::Recursion);
            }
            let result = if let Some(alias) = &spec.alias {
                count_ref(alias, types, arena, active, overlay, memo, depth + 1)
            } else {
                count_mapping(
                    &spec.domain,
                    &spec.codomain,
                    types,
                    arena,
                    active,
                    overlay,
                    memo,
                    depth + 1,
                )
            };
            active.remove(id);
            result
        }
        SpaceRef::Specialize { base, args } => {
            if let SpaceRef::Named(id) = base.as_ref() {
                if let Some(spec) = types.space_mapping(*id).cloned() {
                    if spec.type_param_names.len() != args.len() {
                        return Err(MappingCountError::Specialize(
                            SpaceSpecializeError::ArityMismatch,
                        ));
                    }
                    let mut subst = FxHashMap::default();
                    for (&name, arg) in spec.type_param_names.iter().zip(args) {
                        match arg {
                            AppliedArg::Size(index) => {
                                subst.insert(name, *index);
                            }
                            AppliedArg::Type(_) | AppliedArg::Policy(_) => {
                                return Err(MappingCountError::Specialize(
                                    SpaceSpecializeError::SortMismatch,
                                ));
                            }
                        }
                    }
                    if !active.insert(*id) {
                        return Err(MappingCountError::Recursion);
                    }
                    let result = (|| {
                        let mut local_overlay = overlay.clone();
                        let mut local_memo = FxHashMap::default();
                        let mut visited = FxHashSet::default();
                        if let Some(alias) = &spec.alias {
                            let alias = substitute_ref(
                                alias,
                                types,
                                &subst,
                                &mut local_overlay,
                                &mut visited,
                                depth + 1,
                            )?;
                            return count_ref(
                                &alias,
                                types,
                                arena,
                                active,
                                &local_overlay,
                                &mut local_memo,
                                depth + 1,
                            );
                        }
                        let domain = substitute_ref(
                            &spec.domain,
                            types,
                            &subst,
                            &mut local_overlay,
                            &mut visited,
                            depth + 1,
                        )?;
                        let codomain = substitute_ref(
                            &spec.codomain,
                            types,
                            &subst,
                            &mut local_overlay,
                            &mut visited,
                            depth + 1,
                        )?;
                        count_mapping(
                            &domain,
                            &codomain,
                            types,
                            arena,
                            active,
                            &local_overlay,
                            &mut local_memo,
                            depth + 1,
                        )
                    })();
                    active.remove(id);
                    return result;
                }
            }
            count_rectangular(space, types, arena, active, overlay, memo, depth)
        }
        SpaceRef::Refine { span, .. }
            if !overlay.contains_key(span) && types.space_refinement(*span).is_none() =>
        {
            Ok(None)
        }
        SpaceRef::Named(id) => {
            if !active.insert(*id) {
                return Err(MappingCountError::Recursion);
            }
            let result = count_rectangular(space, types, arena, active, overlay, memo, depth);
            active.remove(id);
            result
        }
        SpaceRef::Refine { .. } | SpaceRef::Binary { .. } => {
            count_rectangular(space, types, arena, active, overlay, memo, depth)
        }
    };
    if overlay.is_empty()
        && let Ok(value) = result
    {
        memo.insert(space.clone(), value);
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn count_binder(
    spec: &SpaceBinderSpec,
    types: &mut TypeTable,
    arena: &mut SpaceExprArena,
    active: &mut FxHashSet<DefId>,
    overlay: &FxHashMap<(u32, u32), SpacePredicateExpr>,
    memo: &mut FxHashMap<SpaceRef, Option<SpaceMemberCount>>,
    depth: usize,
) -> Result<Option<SpaceMemberCount>, MappingCountError> {
    if depth >= 128 {
        return Err(MappingCountError::Recursion);
    }
    let Some(base_count) = count_ref(&spec.domain, types, arena, active, overlay, memo, depth)?
    else {
        return Ok(None);
    };
    let Some(body_fiber) = &spec.body_fiber else {
        return Ok(None);
    };
    match body_fiber {
        SpaceBinderFiber::Constant(fiber_ref) => {
            let Some(fiber_count) =
                count_ref(fiber_ref, types, arena, active, overlay, memo, depth)?
            else {
                // Empty base still determines constant sum (0) and constant product (1).
                return if matches!(base_count, SpaceMemberCount::Exact(b) if arena.materialize(b, 1) == Some(SpaceCount::ZERO))
                {
                    let val = match spec.op {
                        radix_syntax::SpaceBinderOp::Sum => SpaceCount::ZERO,
                        radix_syntax::SpaceBinderOp::Product => SpaceCount::ONE,
                    };
                    Ok(Some(SpaceMemberCount::Exact(arena.constant(val)?)))
                } else {
                    Ok(None)
                };
            };
            Ok(Some(arena.constant_dependent_count(
                spec.op,
                base_count,
                fiber_count,
            )?))
        }
        SpaceBinderFiber::ConstantDomain { domain, .. } => {
            let Some(fiber_count) =
                count_domain_inner(domain, types, arena, active, overlay, memo, depth)?
            else {
                return if matches!(base_count, SpaceMemberCount::Exact(b) if arena.materialize(b, 1) == Some(SpaceCount::ZERO))
                {
                    let val = match spec.op {
                        radix_syntax::SpaceBinderOp::Sum => SpaceCount::ZERO,
                        radix_syntax::SpaceBinderOp::Product => SpaceCount::ONE,
                    };
                    Ok(Some(SpaceMemberCount::Exact(arena.constant(val)?)))
                } else {
                    Ok(None)
                };
            };
            Ok(Some(arena.constant_dependent_count(
                spec.op,
                base_count,
                fiber_count,
            )?))
        }
        SpaceBinderFiber::Family {
            dependent_domain,
            binder_param_def_id,
            ..
        } => {
            match base_count {
                SpaceMemberCount::UnknownPredicate => {
                    return Ok(Some(SpaceMemberCount::UnknownPredicate));
                }
                SpaceMemberCount::Exact(id) if !arena.is_concrete(id) => {
                    return Ok(None);
                }
                SpaceMemberCount::Exact(id) => {
                    let Some(base_n) = arena.materialize(id, 64).and_then(|c| c.to_u128()) else {
                        return Err(MappingCountError::BudgetExceeded);
                    };
                    if base_n == 0 {
                        let empty_val = match spec.op {
                            radix_syntax::SpaceBinderOp::Sum => SpaceCount::ZERO,
                            radix_syntax::SpaceBinderOp::Product => SpaceCount::ONE,
                        };
                        return Ok(Some(SpaceMemberCount::Exact(arena.constant(empty_val)?)));
                    }
                    if base_n > EXACT_COUNT_BUDGET {
                        return Err(MappingCountError::BudgetExceeded);
                    }
                }
            }
            let Some(dep_spec) = dependent_domain else {
                return Ok(None);
            };
            let Some(binder_param_def_id) = *binder_param_def_id else {
                return Ok(None);
            };
            let Some(base_domain) = resolve_domain(&spec.domain, types, overlay, depth)? else {
                return Ok(None);
            };
            let Some(capacity) = base_domain
                .capacity(types)
                .map_err(MappingCountError::Capacity)?
            else {
                return Ok(None);
            };
            let Some(total_pos) = capacity.to_u128() else {
                return Err(MappingCountError::BudgetExceeded);
            };
            if total_pos > EXACT_COUNT_BUDGET {
                return Err(MappingCountError::BudgetExceeded);
            }
            let admitted_points = {
                let codec = base_domain
                    .coordinate_codec(types)
                    .map_err(|_| MappingCountError::ExpressionLimit)?;
                let mut points = Vec::new();
                for pos in 0..total_pos {
                    let point = codec
                        .decode_position(DensePosition(pos))
                        .map_err(|_| MappingCountError::ExpressionLimit)?;
                    if point.is_member {
                        points.push(point.coordinates);
                    }
                }
                points
            };
            if admitted_points.is_empty() {
                let empty_val = match spec.op {
                    radix_syntax::SpaceBinderOp::Sum => SpaceCount::ZERO,
                    radix_syntax::SpaceBinderOp::Product => SpaceCount::ONE,
                };
                return Ok(Some(SpaceMemberCount::Exact(arena.constant(empty_val)?)));
            }
            let mut remaining = EXACT_COUNT_BUDGET.saturating_sub(total_pos);
            let mut fibers = Vec::with_capacity(admitted_points.len());
            for coordinates in admitted_points {
                let mut env = FxHashMap::default();
                env.insert(
                    binder_param_def_id,
                    SpaceAxisValue::Point(SpacePointValue {
                        space: spec.domain.clone(),
                        coordinates,
                    }),
                );
                let metrics = dep_spec
                    .metrics_with_values_and_budget(&env, types, remaining)
                    .map_err(|_| MappingCountError::ExpressionLimit)?;
                match metrics.cardinality {
                    SpaceCardinality::Exact(count) => {
                        // Charge actual enumerated candidate steps (capacity for filtered
                        // rectangular fibers, step count for ragged domains) rather than
                        // admitted cardinality alone.
                        if metrics.enumerated_steps > remaining {
                            return Err(MappingCountError::BudgetExceeded);
                        }
                        remaining = remaining.saturating_sub(metrics.enumerated_steps);
                        fibers.push(SpaceMemberCount::Exact(arena.constant(count)?));
                    }
                    SpaceCardinality::Unknown {
                        reason: SpaceCardinalityUnknownReason::BudgetExceeded { .. },
                    } => {
                        return Err(MappingCountError::BudgetExceeded);
                    }
                    SpaceCardinality::Unknown { .. } => {
                        fibers.push(SpaceMemberCount::UnknownPredicate);
                    }
                }
            }
            let folded = match spec.op {
                radix_syntax::SpaceBinderOp::Sum => arena.dependent_sum_count(&fibers)?,
                radix_syntax::SpaceBinderOp::Product => arena.dependent_product_count(&fibers)?,
            };
            Ok(Some(folded))
        }
        SpaceBinderFiber::Nested => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
fn count_mapping(
    domain: &SpaceRef,
    codomain: &SpaceRef,
    types: &mut TypeTable,
    arena: &mut SpaceExprArena,
    active: &mut FxHashSet<DefId>,
    overlay: &FxHashMap<(u32, u32), SpacePredicateExpr>,
    memo: &mut FxHashMap<SpaceRef, Option<SpaceMemberCount>>,
    depth: usize,
) -> Result<Option<SpaceMemberCount>, MappingCountError> {
    let Some(domain) = count_ref(domain, types, arena, active, overlay, memo, depth)? else {
        return Ok(None);
    };
    let Some(codomain) = count_ref(codomain, types, arena, active, overlay, memo, depth)? else {
        return Ok(None);
    };
    Ok(Some(arena.mapping_count(domain, codomain)?))
}

#[allow(clippy::too_many_arguments)]
fn count_relation(
    left: &SpaceRef,
    right: &SpaceRef,
    types: &mut TypeTable,
    arena: &mut SpaceExprArena,
    active: &mut FxHashSet<DefId>,
    overlay: &FxHashMap<(u32, u32), SpacePredicateExpr>,
    memo: &mut FxHashMap<SpaceRef, Option<SpaceMemberCount>>,
    depth: usize,
) -> Result<Option<SpaceMemberCount>, MappingCountError> {
    let Some(left) = count_ref(left, types, arena, active, overlay, memo, depth)? else {
        return Ok(None);
    };
    let Some(right) = count_ref(right, types, arena, active, overlay, memo, depth)? else {
        return Ok(None);
    };
    Ok(Some(arena.relation_count(left, right)?))
}

fn count_rectangular(
    space: &SpaceRef,
    types: &mut TypeTable,
    arena: &mut SpaceExprArena,
    active: &mut FxHashSet<DefId>,
    overlay: &FxHashMap<(u32, u32), SpacePredicateExpr>,
    memo: &mut FxHashMap<SpaceRef, Option<SpaceMemberCount>>,
    depth: usize,
) -> Result<Option<SpaceMemberCount>, MappingCountError> {
    let Some(domain) = resolve_domain(space, types, overlay, depth)? else {
        return Ok(None);
    };
    count_domain_inner(&domain, types, arena, active, overlay, memo, depth)
}

fn resolve_domain(
    space: &SpaceRef,
    types: &mut TypeTable,
    overlay: &FxHashMap<(u32, u32), SpacePredicateExpr>,
    depth: usize,
) -> Result<Option<SpaceDomainSpec>, MappingCountError> {
    if depth >= 128 {
        return Err(MappingCountError::Recursion);
    }
    match space {
        SpaceRef::Named(id) => Ok(types.space_domain(*id).cloned()),
        SpaceRef::Mapping { .. }
        | SpaceRef::Relation { .. }
        | SpaceRef::Apply { .. }
        | SpaceRef::Binder { .. } => Ok(None),
        SpaceRef::Specialize { base, args } => {
            let Some(domain) = resolve_domain(base, types, overlay, depth + 1)? else {
                return Ok(None);
            };
            domain
                .specialize(args, types)
                .map(Some)
                .map_err(MappingCountError::Specialize)
        }
        SpaceRef::Refine { base, span } => {
            let Some(mut domain) = resolve_domain(base, types, overlay, depth + 1)? else {
                return Ok(None);
            };
            let Some(predicate) = overlay
                .get(span)
                .or_else(|| types.space_refinement(*span))
                .cloned()
            else {
                return Ok(None);
            };
            domain.predicate = SpacePredicateExpr::conjoin(domain.predicate, predicate);
            Ok(Some(domain))
        }
        SpaceRef::Binary { left, op, right } => {
            let Some(left) = resolve_domain(left, types, overlay, depth + 1)? else {
                return Ok(None);
            };
            let Some(right) = resolve_domain(right, types, overlay, depth + 1)? else {
                return Ok(None);
            };
            if *op == radix_syntax::SpaceBinOp::Product {
                return Ok(left.product(&right).ok());
            }
            left.set_operation(&right, *op, types)
                .map(Some)
                .map_err(|error| {
                    MappingCountError::Specialize(match error {
                        SpaceSetError::Unspecialized => SpaceSpecializeError::ArityMismatch,
                        SpaceSetError::IncompatibleAxes | SpaceSetError::IncompatibleMethods => {
                            SpaceSpecializeError::IncompatibleSpaceOperands
                        }
                    })
                })
        }
    }
}

/// Count one resolved rectangular domain, preserving an unknown predicate
/// and retaining exact symbolic extents for nested point or mapping axes.
pub fn count_domain(
    domain: &SpaceDomainSpec,
    types: &mut TypeTable,
    arena: &mut SpaceExprArena,
) -> Result<Option<SpaceMemberCount>, MappingCountError> {
    count_domain_inner(
        domain,
        types,
        arena,
        &mut FxHashSet::default(),
        &FxHashMap::default(),
        &mut FxHashMap::default(),
        0,
    )
}

fn count_domain_inner(
    domain: &SpaceDomainSpec,
    types: &mut TypeTable,
    arena: &mut SpaceExprArena,
    active: &mut FxHashSet<DefId>,
    overlay: &FxHashMap<(u32, u32), SpacePredicateExpr>,
    memo: &mut FxHashMap<SpaceRef, Option<SpaceMemberCount>>,
    depth: usize,
) -> Result<Option<SpaceMemberCount>, MappingCountError> {
    if depth >= 128 {
        return Err(MappingCountError::Recursion);
    }
    match domain
        .cardinality(types)
        .map_err(MappingCountError::Capacity)?
    {
        SpaceCardinality::Exact(value) => {
            return Ok(Some(SpaceMemberCount::Exact(arena.constant(value)?)));
        }
        SpaceCardinality::Unknown { .. } => {}
    }
    if domain.predicate.constant_bool(Some(types)) != Some(true) {
        return Ok(Some(SpaceMemberCount::UnknownPredicate));
    }
    let mut product = arena.constant(SpaceCount::ONE)?;
    let mut unknown_predicate = false;
    for axis in &domain.axes {
        let count = match &axis.domain {
            SpaceAxisDomain::Space(source_ref) => {
                count_ref(source_ref, types, arena, active, overlay, memo, depth + 1)?
            }
            SpaceAxisDomain::Values(_) | SpaceAxisDomain::IntRange { .. } => {
                index_count(axis.extent, types, arena, 0)?.map(SpaceMemberCount::Exact)
            }
        };
        match count {
            Some(SpaceMemberCount::Exact(extent)) => {
                product = arena.product(product, extent)?;
            }
            Some(SpaceMemberCount::UnknownPredicate) => {
                unknown_predicate = true;
            }
            None => return Ok(None),
        }
    }
    if unknown_predicate {
        return Ok(Some(SpaceMemberCount::UnknownPredicate));
    }
    Ok(Some(SpaceMemberCount::Exact(product)))
}

fn index_count(
    index: IndexId,
    types: &TypeTable,
    arena: &mut SpaceExprArena,
    depth: usize,
) -> Result<Option<SpaceExprId>, MappingCountError> {
    if depth >= 128 {
        return Err(MappingCountError::Recursion);
    }
    let expr = types.get_index(index);
    let id = match expr {
        IndexExpr::Literal(n) => arena.constant(SpaceCount::from(u128::from(*n)))?,
        IndexExpr::Param(name) => arena.symbol(format!("size#{}", name.0))?,
        IndexExpr::Scale { base, factor } => {
            let Some(base) = index_count(*base, types, arena, depth + 1)? else {
                return Ok(None);
            };
            let factor = arena.constant(SpaceCount::from(u128::from(*factor)))?;
            arena.product(base, factor)?
        }
        IndexExpr::Unspecified | IndexExpr::Tuple(_) => return Ok(None),
        IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. } => arena.symbol(format!("index#{}", index.0))?,
    };
    Ok(Some(id))
}

fn substitute_ref(
    space: &SpaceRef,
    types: &mut TypeTable,
    subst: &FxHashMap<Symbol, IndexId>,
    overlay: &mut FxHashMap<(u32, u32), SpacePredicateExpr>,
    visited: &mut FxHashSet<(u32, u32)>,
    depth: usize,
) -> Result<SpaceRef, MappingCountError> {
    if depth >= 128 {
        return Err(MappingCountError::Recursion);
    }
    Ok(match space {
        SpaceRef::Binder {
            op,
            domain,
            body,
            span,
        } => SpaceRef::Binder {
            op: *op,
            domain: Box::new(substitute_ref(
                domain,
                types,
                subst,
                overlay,
                visited,
                depth + 1,
            )?),
            body: Box::new(substitute_ref(
                body,
                types,
                subst,
                overlay,
                visited,
                depth + 1,
            )?),
            span: *span,
        },
        SpaceRef::Apply { base, span } => SpaceRef::Apply {
            base: Box::new(substitute_ref(
                base,
                types,
                subst,
                overlay,
                visited,
                depth + 1,
            )?),
            span: *span,
        },
        SpaceRef::Named(id) => SpaceRef::Named(*id),
        SpaceRef::Mapping { domain, codomain } => SpaceRef::Mapping {
            domain: Box::new(substitute_ref(
                domain,
                types,
                subst,
                overlay,
                visited,
                depth + 1,
            )?),
            codomain: Box::new(substitute_ref(
                codomain,
                types,
                subst,
                overlay,
                visited,
                depth + 1,
            )?),
        },
        SpaceRef::Specialize { base, args } => {
            let base = Box::new(substitute_ref(
                base,
                types,
                subst,
                overlay,
                visited,
                depth + 1,
            )?);
            let mut new_args = Vec::with_capacity(args.len());
            for arg in args {
                new_args.push(match arg {
                    AppliedArg::Size(index) => AppliedArg::Size(
                        substitute_index_expr(types, *index, subst)
                            .map_err(MappingCountError::Arithmetic)?,
                    ),
                    AppliedArg::Type(ty) => AppliedArg::Type(*ty),
                    AppliedArg::Policy(policy) => AppliedArg::Policy(policy.clone()),
                });
            }
            SpaceRef::Specialize {
                base,
                args: new_args,
            }
        }
        SpaceRef::Refine { base, span } => {
            if visited.insert(*span) {
                if let Some(predicate) = overlay
                    .get(span)
                    .or_else(|| types.space_refinement(*span))
                    .cloned()
                {
                    let predicate = predicate
                        .substitute(subst, types)
                        .map_err(MappingCountError::Arithmetic)?;
                    overlay.insert(*span, predicate);
                }
            }
            SpaceRef::Refine {
                base: Box::new(substitute_ref(
                    base,
                    types,
                    subst,
                    overlay,
                    visited,
                    depth + 1,
                )?),
                span: *span,
            }
        }
        SpaceRef::Relation { left, right } => SpaceRef::Relation {
            left: Box::new(substitute_ref(
                left,
                types,
                subst,
                overlay,
                visited,
                depth + 1,
            )?),
            right: Box::new(substitute_ref(
                right,
                types,
                subst,
                overlay,
                visited,
                depth + 1,
            )?),
        },
        SpaceRef::Binary { left, op, right } => SpaceRef::Binary {
            left: Box::new(substitute_ref(
                left,
                types,
                subst,
                overlay,
                visited,
                depth + 1,
            )?),
            op: *op,
            right: Box::new(substitute_ref(
                right,
                types,
                subst,
                overlay,
                visited,
                depth + 1,
            )?),
        },
    })
}

/// Whether `space` directly denotes a dependent product / section binder (`∏`).
#[must_use]
pub fn is_product_binder_ref(space: &SpaceRef, types: &TypeTable) -> bool {
    types
        .resolve_space_binder_spec(space)
        .is_some_and(|spec| spec.op == radix_syntax::SpaceBinderOp::Product)
}

/// Resolved mixed-radix host layout for a bounded dependent product (`∏`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionLayout {
    /// Base domain reference (`B`).
    pub base_domain: SpaceRef,
    /// Resolved fiber classification for decoding `s(b)`.
    pub body_fiber: SpaceBinderFiber,
    /// Per-base-member fiber cardinalities `[|F(b_0)|, ..., |F(b_{k-1})|]`
    /// in compact base-ordinal order.
    pub radices: Vec<SpaceCount>,
    /// Exact product of `radices` when within [`NUMERIC_COUNT_BITS`].
    /// `None` indicates the product exceeds the numeric materialization budget.
    pub total_count: Option<SpaceCount>,
}

impl SectionLayout {
    /// Return the exact section cardinality when it fits in `u64`.
    #[must_use]
    pub fn total_count_u64(&self) -> Option<u64> {
        self.total_count
            .as_ref()
            .and_then(SpaceCount::to_u128)
            .and_then(|value| u64::try_from(value).ok())
    }

    /// Compute trailing mixed-radix suffix products when every radix and suffix fits in `u64`.
    ///
    /// Callers must check for an empty fiber (`total_count == Some(0)`) first.
    #[must_use]
    pub fn suffix_products_u64(&self) -> Option<Vec<u64>> {
        let mut suffixes = vec![1_u64; self.radices.len()];
        let mut running = 1_u64;
        for (idx, radix) in self.radices.iter().enumerate().rev() {
            suffixes[idx] = running;
            let r = u64::try_from(radix.to_u128()?).ok()?;
            running = running.checked_mul(r)?;
        }
        Some(suffixes)
    }
}

/// Resolve a bounded product binder's mixed-radix fiber layout without mutating `types`.
///
/// Charges base candidate positions and fiber enumeration steps against
/// [`EXACT_COUNT_BUDGET`], matching [`member_count`]. Returns `Ok(None)` for
/// non-product binders, nested binders, or unresolved/deferred counts.
///
/// # Errors
/// Returns [`MappingCountError::BudgetExceeded`] when enumerating fibers exceeds
/// [`EXACT_COUNT_BUDGET`], or [`MappingCountError::Recursion`] /
/// [`MappingCountError::ExpressionLimit`] on malformed/excessive graphs.
pub fn section_layout_readonly(
    space: &SpaceRef,
    types: &TypeTable,
) -> Result<Option<SectionLayout>, MappingCountError> {
    let Some(spec) = types.resolve_space_binder_spec(space).cloned() else {
        return Ok(None);
    };
    if spec.op != radix_syntax::SpaceBinderOp::Product {
        return Ok(None);
    }
    let Some(body_fiber) = spec.body_fiber else {
        return Ok(None);
    };
    if matches!(body_fiber, SpaceBinderFiber::Nested) {
        return Ok(None);
    }
    let Some(base_domain) = types
        .resolve_space_ref_domain_readonly(&spec.domain)
        .map_err(|err| MappingCountError::Specialize(err))?
    else {
        return Ok(None);
    };
    let Some(base_capacity) = base_domain
        .capacity(types)
        .map_err(MappingCountError::Capacity)?
    else {
        return Ok(None);
    };
    let Some(total_pos) = base_capacity.to_u128() else {
        return Err(MappingCountError::BudgetExceeded);
    };
    if total_pos > EXACT_COUNT_BUDGET {
        return Err(MappingCountError::BudgetExceeded);
    }
    let admitted_points =
        if base_domain.predicate.constant_bool(Some(types)) == Some(true) && total_pos == 0 {
            Vec::new()
        } else {
            let codec = base_domain
                .coordinate_codec(types)
                .map_err(|_| MappingCountError::ExpressionLimit)?;
            let mut points = Vec::new();
            for pos in 0..total_pos {
                let point = codec
                    .decode_position(DensePosition(pos))
                    .map_err(|_| MappingCountError::ExpressionLimit)?;
                if point.is_member {
                    points.push(point.coordinates);
                }
            }
            points
        };
    if admitted_points.is_empty() {
        return Ok(Some(SectionLayout {
            base_domain: spec.domain,
            body_fiber,
            radices: Vec::new(),
            total_count: Some(SpaceCount::ONE),
        }));
    }
    let mut remaining = EXACT_COUNT_BUDGET.saturating_sub(total_pos);
    let radices = match &body_fiber {
        SpaceBinderFiber::Constant(fiber_ref) => {
            let Some(fiber_count) =
                readonly_space_count(fiber_ref, types, &mut FxHashSet::default(), remaining, 0)?
            else {
                return Ok(None);
            };
            vec![fiber_count; admitted_points.len()]
        }
        SpaceBinderFiber::ConstantDomain { domain, .. } => {
            let Some((fiber_count, _)) = readonly_domain_count(domain, types, remaining)? else {
                return Ok(None);
            };
            vec![fiber_count; admitted_points.len()]
        }
        SpaceBinderFiber::Family {
            dependent_domain,
            binder_param_def_id,
            ..
        } => {
            let Some(dep_spec) = dependent_domain else {
                return Ok(None);
            };
            let Some(binder_param_def_id) = *binder_param_def_id else {
                return Ok(None);
            };
            let mut radices = Vec::with_capacity(admitted_points.len());
            for coordinates in admitted_points {
                let mut env = FxHashMap::default();
                env.insert(
                    binder_param_def_id,
                    SpaceAxisValue::Point(SpacePointValue {
                        space: spec.domain.clone(),
                        coordinates,
                    }),
                );
                let metrics = dep_spec
                    .metrics_with_values_and_budget_readonly(&env, types, remaining)
                    .map_err(|_| MappingCountError::ExpressionLimit)?;
                match metrics.cardinality {
                    SpaceCardinality::Exact(count) => {
                        if metrics.enumerated_steps > remaining {
                            return Err(MappingCountError::BudgetExceeded);
                        }
                        remaining = remaining.saturating_sub(metrics.enumerated_steps);
                        radices.push(count);
                    }
                    SpaceCardinality::Unknown {
                        reason: SpaceCardinalityUnknownReason::BudgetExceeded { .. },
                    } => {
                        return Err(MappingCountError::BudgetExceeded);
                    }
                    SpaceCardinality::Unknown { .. } => return Ok(None),
                }
            }
            radices
        }
        SpaceBinderFiber::Nested => return Ok(None),
    };
    let total_count = section_total_count(&radices);
    Ok(Some(SectionLayout {
        base_domain: spec.domain,
        body_fiber,
        radices,
        total_count,
    }))
}

fn section_total_count(radices: &[SpaceCount]) -> Option<SpaceCount> {
    if radices.iter().any(|r| *r == SpaceCount::ZERO) {
        return Some(SpaceCount::ZERO);
    }
    let mut product = SpaceCount::ONE;
    for radix in radices {
        if *radix == SpaceCount::ONE {
            continue;
        }
        if u64::from(product.bit_len()).saturating_add(u64::from(radix.bit_len()))
            > NUMERIC_COUNT_BITS.saturating_add(1)
        {
            return None;
        }
        product = &product * radix;
        if u64::from(product.bit_len()) > NUMERIC_COUNT_BITS {
            return None;
        }
    }
    Some(product)
}

fn readonly_domain_count(
    domain: &SpaceDomainSpec,
    types: &TypeTable,
    remaining: u128,
) -> Result<Option<(SpaceCount, u128)>, MappingCountError> {
    let metrics = domain
        .metrics_with_budget(types, remaining)
        .map_err(MappingCountError::Capacity)?;
    let steps = if domain.predicate.constant_bool(Some(types)).is_none() {
        metrics
            .capacity
            .as_ref()
            .and_then(SpaceCount::to_u128)
            .unwrap_or_else(|| remaining.saturating_add(1))
    } else {
        0
    };
    match metrics.cardinality {
        SpaceCardinality::Exact(count) => {
            if steps > remaining {
                return Err(MappingCountError::BudgetExceeded);
            }
            Ok(Some((count, steps)))
        }
        SpaceCardinality::Unknown {
            reason: SpaceCardinalityUnknownReason::BudgetExceeded { .. },
        } => Err(MappingCountError::BudgetExceeded),
        SpaceCardinality::Unknown { .. } => Ok(None),
    }
}

fn readonly_bounded_pow(base: &SpaceCount, exp: &SpaceCount) -> Option<SpaceCount> {
    if *exp == SpaceCount::ZERO {
        return Some(SpaceCount::ONE);
    }
    if *base == SpaceCount::ZERO {
        return Some(SpaceCount::ZERO);
    }
    if *base == SpaceCount::ONE {
        return Some(SpaceCount::ONE);
    }
    let mut result = SpaceCount::ONE;
    let mut factor = base.clone();
    let mut remaining = exp.clone();
    let two = SpaceCount::from(2);
    while remaining != SpaceCount::ZERO {
        let (half, bit) = remaining.div_rem(&two)?;
        if bit != SpaceCount::ZERO {
            if u64::from(result.bit_len()).saturating_add(u64::from(factor.bit_len()))
                > NUMERIC_COUNT_BITS.saturating_add(1)
            {
                return None;
            }
            result = &result * &factor;
            if u64::from(result.bit_len()) > NUMERIC_COUNT_BITS {
                return None;
            }
        }
        remaining = half;
        if remaining != SpaceCount::ZERO {
            if u64::from(factor.bit_len()).saturating_mul(2) > NUMERIC_COUNT_BITS.saturating_add(1)
            {
                return None;
            }
            factor = &factor * &factor;
        }
    }
    Some(result)
}

fn readonly_space_count(
    space: &SpaceRef,
    types: &TypeTable,
    active: &mut FxHashSet<DefId>,
    remaining: u128,
    depth: usize,
) -> Result<Option<SpaceCount>, MappingCountError> {
    if depth >= 128 {
        return Err(MappingCountError::Recursion);
    }
    match space {
        SpaceRef::Named(id) => {
            if !active.insert(*id) {
                return Err(MappingCountError::Recursion);
            }
            let result = if let Some(mapping) = types.space_mapping(*id) {
                if let Some(alias) = &mapping.alias {
                    readonly_space_count(alias, types, active, remaining, depth + 1)
                } else {
                    match (
                        readonly_space_count(&mapping.domain, types, active, remaining, depth + 1)?,
                        readonly_space_count(
                            &mapping.codomain,
                            types,
                            active,
                            remaining,
                            depth + 1,
                        )?,
                    ) {
                        (Some(d), Some(c)) => Ok(readonly_bounded_pow(&c, &d)),
                        _ => Ok(None),
                    }
                }
            } else if let Some(relation) = types.space_relation(*id) {
                readonly_space_count(relation, types, active, remaining, depth + 1)
            } else if let Some(domain) = types.space_domain(*id) {
                Ok(readonly_domain_count(domain, types, remaining)?.map(|(count, _)| count))
            } else {
                Ok(None)
            };
            active.remove(id);
            result
        }
        SpaceRef::Mapping { domain, codomain } => {
            let Some(d) = readonly_space_count(domain, types, active, remaining, depth + 1)? else {
                return Ok(None);
            };
            let Some(c) = readonly_space_count(codomain, types, active, remaining, depth + 1)?
            else {
                return Ok(None);
            };
            Ok(readonly_bounded_pow(&c, &d))
        }
        SpaceRef::Relation { left, right } => {
            let Some(l) = readonly_space_count(left, types, active, remaining, depth + 1)? else {
                return Ok(None);
            };
            let Some(r) = readonly_space_count(right, types, active, remaining, depth + 1)? else {
                return Ok(None);
            };
            Ok(readonly_bounded_pow(&SpaceCount::from(2), &(&l * &r)))
        }
        _ => match types.resolve_space_ref_domain_readonly(space) {
            Ok(Some(domain)) => {
                Ok(readonly_domain_count(&domain, types, remaining)?.map(|(count, _)| count))
            }
            Ok(None) => Ok(None),
            Err(err) => Err(MappingCountError::Specialize(err)),
        },
    }
}

#[cfg(test)]
#[path = "space_mapping_test.rs"]
mod tests;
