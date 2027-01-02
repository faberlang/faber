use super::*;
use crate::lower::control::reduction::space_opt::candidate::{
    ExtremumDirection, NanOrderingPolicy, SpaceComparisonPolicy, TieBreakPolicy,
};
use crate::lower::control::reduction::space_opt::layout::{FactorLayoutConfig, FactorLayoutRequest, FactorTableLayout};
use crate::lower::control::reduction::space_opt::range_proof::{
    ExactIntRange, ExecutionTargetContract, FactorIntermediateRanges, IntegerRangeProof, ProvenIntWidth,
};
use crate::lower::control::reduction::space_opt::safety::{ReuseLegality, SpaceSafetyReport};
use crate::lower::control::reduction::space_opt::seed::{
    IncumbentState, SeedConfig, inject_verified_seed, seed_host_search,
};
use crate::lower::space::SpaceLoweringDescriptor;
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::{
    IndexExpr, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpacePredicateBinOp,
    SpacePredicateExpr, TypeTable, USER_DEF_ID_BASE,
};
use std::collections::BTreeMap;
use std::fmt;
use std::rc::Rc;

/// Independent plain-table quadratic model completely decoupled from `FactorTableLayout`
/// offsets, `PairRowExtrema`, and `SpaceDenseLayout` strides/decoding.
#[derive(Clone)]
struct RawProblem {
    constant: i128,
    extents: Vec<u64>,
    unary: Vec<Option<Vec<i128>>>,
    pairs: BTreeMap<(usize, usize), Vec<Vec<i128>>>,
    mask_fn: Rc<dyn Fn(&[u64]) -> bool>,
}

impl RawProblem {
    fn new(
        constant: i128,
        extents: Vec<u64>,
        unary: Vec<Option<Vec<i128>>>,
        pairs: BTreeMap<(usize, usize), Vec<Vec<i128>>>,
        mask_fn: Rc<dyn Fn(&[u64]) -> bool>,
    ) -> Self {
        Self { constant, extents, unary, pairs, mask_fn }
    }

    fn mask(&self, coords: &[u64]) -> bool {
        (self.mask_fn)(coords)
    }
}

/// Checked direct score `constant + sum_i unary[i][coords[i]] + sum_{i<j} pairs[(i,j)][coords[i]][coords[j]]`
/// with zero calls to `FactorTableLayout` or `PrefixBoundTable`.
fn raw_score(problem: &RawProblem, coords: &[u64]) -> Option<i128> {
    if coords.len() != problem.extents.len() {
        return None;
    }
    let mut acc = problem.constant;
    for (axis, &pos) in coords.iter().enumerate() {
        if pos >= problem.extents[axis] {
            return None;
        }
        if let Some(table) = problem.unary.get(axis).and_then(|u| u.as_ref()) {
            let idx = usize::try_from(pos).ok()?;
            let val = *table.get(idx)?;
            acc = acc.checked_add(val)?;
        }
    }
    for (&(left, right), matrix) in &problem.pairs {
        if left >= right || right >= coords.len() {
            return None;
        }
        let lx = usize::try_from(coords[left]).ok()?;
        let ry = usize::try_from(coords[right]).ok()?;
        let val = *matrix.get(lx)?.get(ry)?;
        acc = acc.checked_add(val)?;
    }
    Some(acc)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CompletionSummary {
    legal_count: usize,
    min_score: i128,
    min_winner: Vec<u64>,
    max_score: i128,
    max_winner: Vec<u64>,
}

/// Simple lexicographical odometer over `extents[prefix.len()..]` with zero calls to
/// `SpaceDenseLayout` strides or decoding.
fn enumerate_legal_completions(problem: &RawProblem, prefix: &[u64]) -> Option<CompletionSummary> {
    let rank = problem.extents.len();
    if prefix.len() > rank {
        return None;
    }
    for (axis, &pos) in prefix.iter().enumerate() {
        if pos >= problem.extents[axis] {
            return None;
        }
    }
    let suffix_extents = &problem.extents[prefix.len()..];
    if suffix_extents.iter().any(|&ext| ext == 0) {
        return None;
    }

    let mut summary: Option<CompletionSummary> = None;
    let mut coords = Vec::with_capacity(rank);
    coords.extend_from_slice(prefix);

    if suffix_extents.is_empty() {
        if !problem.mask(&coords) {
            return None;
        }
        let score = raw_score(problem, &coords)?;
        return Some(CompletionSummary {
            legal_count: 1,
            min_score: score,
            min_winner: coords.clone(),
            max_score: score,
            max_winner: coords,
        });
    }

    let suffix_len = suffix_extents.len();
    coords.resize(rank, 0);
    loop {
        if problem.mask(&coords) {
            let score = raw_score(problem, &coords)?;
            match &mut summary {
                None => {
                    summary = Some(CompletionSummary {
                        legal_count: 1,
                        min_score: score,
                        min_winner: coords.clone(),
                        max_score: score,
                        max_winner: coords.clone(),
                    });
                }
                Some(s) => {
                    s.legal_count += 1;
                    // Strict `<` / `>` preserves earliest-ordinal winner in row-major odometer order.
                    if score < s.min_score {
                        s.min_score = score;
                        s.min_winner.clone_from(&coords);
                    }
                    if score > s.max_score {
                        s.max_score = score;
                        s.max_winner.clone_from(&coords);
                    }
                }
            }
        }

        let mut carry = true;
        for rel in (0..suffix_len).rev() {
            let abs_axis = prefix.len() + rel;
            if coords[abs_axis] + 1 < problem.extents[abs_axis] {
                coords[abs_axis] += 1;
                carry = false;
                break;
            }
            coords[abs_axis] = 0;
        }
        if carry {
            break;
        }
    }

    summary
}

fn enumerate_prefixes_odometer(extents: &[u64], split_depth: usize) -> Vec<Vec<u64>> {
    if split_depth == 0 {
        return vec![Vec::new()];
    }
    let fixed_extents = &extents[..split_depth];
    if fixed_extents.iter().any(|&ext| ext == 0) {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut prefix = vec![0u64; split_depth];
    loop {
        out.push(prefix.clone());
        let mut carry = true;
        for axis in (0..split_depth).rev() {
            if prefix[axis] + 1 < fixed_extents[axis] {
                prefix[axis] += 1;
                carry = false;
                break;
            }
            prefix[axis] = 0;
        }
        if carry {
            break;
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OracleFailure {
    case_name: String,
    rank: usize,
    extents: Vec<u64>,
    direction: ExtremumDirection,
    split_depth: usize,
    prefix: Vec<u64>,
    computed_bound: Option<i128>,
    exact_extremum: Option<i128>,
    incumbent_score: Option<i128>,
    incumbent_pos: Option<Vec<u64>>,
    reason: String,
}

impl fmt::Display for OracleFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "OracleFailure(case={}, rank={}, extents={:?}, dir={:?}, split={}, prefix={:?}, bound={:?}, exact={:?}, inc_score={:?}, inc_pos={:?}): {}",
            self.case_name,
            self.rank,
            self.extents,
            self.direction,
            self.split_depth,
            self.prefix,
            self.computed_bound,
            self.exact_extremum,
            self.incumbent_score,
            self.incumbent_pos,
            self.reason
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct OracleAuditSummary {
    splits_checked: usize,
    total_prefixes: usize,
    empty_prefixes: usize,
    nonempty_prefixes: usize,
    eliminated_min: usize,
    eliminated_max: usize,
    kept_min: usize,
    kept_max: usize,
}

fn make_failure(
    case_name: &str,
    problem: &RawProblem,
    direction: ExtremumDirection,
    split_depth: usize,
    prefix: &[u64],
    computed_bound: Option<i128>,
    exact_extremum: Option<i128>,
    incumbent: &IncumbentState,
    reason: impl Into<String>,
) -> OracleFailure {
    let (incumbent_score, incumbent_pos) = match incumbent {
        IncumbentState::Absent => (None, None),
        IncumbentState::Present(inc) => (Some(inc.score), Some(inc.axis_indices.clone())),
    };
    OracleFailure {
        case_name: case_name.to_string(),
        rank: problem.extents.len(),
        extents: problem.extents.clone(),
        direction,
        split_depth,
        prefix: prefix.to_vec(),
        computed_bound,
        exact_extremum,
        incumbent_score,
        incumbent_pos,
        reason: reason.into(),
    }
}

fn check_direction_for_prefix(
    case_name: &str,
    problem: &RawProblem,
    direction: ExtremumDirection,
    split_depth: usize,
    prefix: &[u64],
    eval: Result<PrefixBoundEvaluation, PrefixBoundDecline>,
    completion: Option<&CompletionSummary>,
    global_completion: Option<&CompletionSummary>,
    incumbent: &IncumbentState,
    prune_fn: &dyn Fn(&PrefixBoundEvaluation, &IncumbentState, ExtremumDirection) -> PrefixPruneDecision,
    summary: &mut OracleAuditSummary,
) -> Result<(), OracleFailure> {
    let eval = eval.map_err(|err| {
        make_failure(
            case_name,
            problem,
            direction,
            split_depth,
            prefix,
            None,
            completion.map(|c| match direction {
                ExtremumDirection::Min => c.min_score,
                ExtremumDirection::Max => c.max_score,
            }),
            incumbent,
            format!("evaluate_prefix_bound returned error: {err:?}"),
        )
    })?;

    let decision = prune_fn(&eval, incumbent, direction);
    let suffix_has_zero_axis = problem.extents[split_depth..].contains(&0);

    let Some(comp) = completion else {
        if suffix_has_zero_axis {
            if eval != PrefixBoundEvaluation::EmptySuffix {
                return Err(make_failure(
                    case_name,
                    problem,
                    direction,
                    split_depth,
                    prefix,
                    None,
                    None,
                    incumbent,
                    "zero-length free axis must yield EmptySuffix evaluation",
                ));
            }
            if decision != PrefixPruneDecision::EmptySuffix {
                return Err(make_failure(
                    case_name,
                    problem,
                    direction,
                    split_depth,
                    prefix,
                    None,
                    None,
                    incumbent,
                    format!("EmptySuffix evaluation yielded unexpected decision {decision:?}"),
                ));
            }
        } else {
            let PrefixBoundEvaluation::Bounded(breakdown) = &eval else {
                return Err(make_failure(
                    case_name,
                    problem,
                    direction,
                    split_depth,
                    prefix,
                    None,
                    None,
                    incumbent,
                    "masked empty prefix with nonzero free extents must yield Bounded evaluation",
                ));
            };
            if incumbent.is_present() {
                if !matches!(decision, PrefixPruneDecision::Keep | PrefixPruneDecision::EliminateStrict) {
                    return Err(make_failure(
                        case_name,
                        problem,
                        direction,
                        split_depth,
                        prefix,
                        Some(breakdown.total_bound),
                        None,
                        incumbent,
                        format!("seeded masked empty prefix yielded {decision:?} instead of Keep or EliminateStrict"),
                    ));
                }
            } else if decision != PrefixPruneDecision::Unseeded {
                return Err(make_failure(
                    case_name,
                    problem,
                    direction,
                    split_depth,
                    prefix,
                    Some(breakdown.total_bound),
                    None,
                    incumbent,
                    format!("unseeded empty masked prefix yielded {decision:?} instead of Unseeded"),
                ));
            }
        }
        return Ok(());
    };

    let exact_ext = match direction {
        ExtremumDirection::Min => comp.min_score,
        ExtremumDirection::Max => comp.max_score,
    };

    let PrefixBoundEvaluation::Bounded(breakdown) = &eval else {
        return Err(make_failure(
            case_name,
            problem,
            direction,
            split_depth,
            prefix,
            None,
            Some(exact_ext),
            incumbent,
            "nonempty legal prefix unexpectedly returned EmptySuffix",
        ));
    };

    let bound = breakdown.total_bound;
    let valid_inequality = match direction {
        ExtremumDirection::Min => bound <= exact_ext,
        ExtremumDirection::Max => bound >= exact_ext,
    };
    if !valid_inequality {
        return Err(make_failure(
            case_name,
            problem,
            direction,
            split_depth,
            prefix,
            Some(bound),
            Some(exact_ext),
            incumbent,
            format!("conservative bound inequality violated: bound={bound}, exact_extremum={exact_ext}"),
        ));
    }

    match incumbent {
        IncumbentState::Absent => {
            if decision != PrefixPruneDecision::Unseeded {
                return Err(make_failure(
                    case_name,
                    problem,
                    direction,
                    split_depth,
                    prefix,
                    Some(bound),
                    Some(exact_ext),
                    incumbent,
                    format!("unseeded nonempty prefix yielded {decision:?} instead of Unseeded"),
                ));
            }
        }
        IncumbentState::Present(inc) => {
            if bound == inc.score && decision != PrefixPruneDecision::Keep {
                return Err(make_failure(
                    case_name,
                    problem,
                    direction,
                    split_depth,
                    prefix,
                    Some(bound),
                    Some(exact_ext),
                    incumbent,
                    format!("equality bound == incumbent.score ({bound}) must Keep, got {decision:?}"),
                ));
            }

            let global_ext = global_completion.map(|g| match direction {
                ExtremumDirection::Min => g.min_score,
                ExtremumDirection::Max => g.max_score,
            });
            let contains_best_or_tied_with_incumbent = match direction {
                ExtremumDirection::Min => exact_ext <= inc.score,
                ExtremumDirection::Max => exact_ext >= inc.score,
            };
            let contains_global_opt = global_ext.is_some_and(|g| match direction {
                ExtremumDirection::Min => exact_ext <= g,
                ExtremumDirection::Max => exact_ext >= g,
            });

            if (contains_best_or_tied_with_incumbent || contains_global_opt) && decision != PrefixPruneDecision::Keep {
                return Err(make_failure(
                    case_name,
                    problem,
                    direction,
                    split_depth,
                    prefix,
                    Some(bound),
                    Some(exact_ext),
                    incumbent,
                    format!(
                        "illegal prune {decision:?}: prefix contains completion {exact_ext} <=/>= incumbent {} / global {:?}",
                        inc.score, global_ext
                    ),
                ));
            }

            match decision {
                PrefixPruneDecision::EliminateStrict => {
                    let strictly_worse = match direction {
                        ExtremumDirection::Min => exact_ext > inc.score,
                        ExtremumDirection::Max => exact_ext < inc.score,
                    };
                    if !strictly_worse {
                        return Err(make_failure(
                            case_name,
                            problem,
                            direction,
                            split_depth,
                            prefix,
                            Some(bound),
                            Some(exact_ext),
                            incumbent,
                            "EliminateStrict discarded better or tied legal completion",
                        ));
                    }
                    match direction {
                        ExtremumDirection::Min => summary.eliminated_min += 1,
                        ExtremumDirection::Max => summary.eliminated_max += 1,
                    }
                }
                PrefixPruneDecision::Keep => match direction {
                    ExtremumDirection::Min => summary.kept_min += 1,
                    ExtremumDirection::Max => summary.kept_max += 1,
                },
                other => {
                    return Err(make_failure(
                        case_name,
                        problem,
                        direction,
                        split_depth,
                        prefix,
                        Some(bound),
                        Some(exact_ext),
                        incumbent,
                        format!("unexpected decision {other:?} on bounded seeded prefix"),
                    ));
                }
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn audit_all_prefixes_with_hooks(
    case_name: &str,
    problem: &RawProblem,
    descriptor: &SpaceLoweringDescriptor,
    tables_min: &[PrefixBoundTable],
    tables_max: &[PrefixBoundTable],
    seed_min: &IncumbentState,
    seed_max: &IncumbentState,
    eval_fn: &dyn Fn(&PrefixBoundTable, &[u64]) -> Result<PrefixBoundEvaluation, PrefixBoundDecline>,
    prune_fn: &dyn Fn(&PrefixBoundEvaluation, &IncumbentState, ExtremumDirection) -> PrefixPruneDecision,
) -> Result<OracleAuditSummary, OracleFailure> {
    let rank = problem.extents.len();
    if descriptor.extents() != problem.extents.as_slice() {
        return Err(make_failure(
            case_name,
            problem,
            ExtremumDirection::Min,
            0,
            &[],
            None,
            None,
            seed_min,
            format!(
                "descriptor extents {:?} mismatch raw problem extents {:?}",
                descriptor.extents(),
                problem.extents
            ),
        ));
    }
    if tables_min.len() != rank + 1 || tables_max.len() != rank + 1 {
        return Err(make_failure(
            case_name,
            problem,
            ExtremumDirection::Min,
            0,
            &[],
            None,
            None,
            seed_min,
            format!(
                "expected {} bound tables per direction, got min={} max={}",
                rank + 1,
                tables_min.len(),
                tables_max.len()
            ),
        ));
    }

    let global_completion = enumerate_legal_completions(problem, &[]);
    let mut summary = OracleAuditSummary::default();

    for split_depth in 0..=rank {
        summary.splits_checked += 1;
        let tbl_min = &tables_min[split_depth];
        let tbl_max = &tables_max[split_depth];
        if tbl_min.plan.split_depth != split_depth || tbl_min.plan.direction != ExtremumDirection::Min {
            return Err(make_failure(
                case_name,
                problem,
                ExtremumDirection::Min,
                split_depth,
                &[],
                None,
                None,
                seed_min,
                "min table metadata mismatch",
            ));
        }
        if tbl_max.plan.split_depth != split_depth || tbl_max.plan.direction != ExtremumDirection::Max {
            return Err(make_failure(
                case_name,
                problem,
                ExtremumDirection::Max,
                split_depth,
                &[],
                None,
                None,
                seed_max,
                "max table metadata mismatch",
            ));
        }

        let prefixes = enumerate_prefixes_odometer(&problem.extents, split_depth);
        for prefix in prefixes {
            summary.total_prefixes += 1;
            let completion = enumerate_legal_completions(problem, &prefix);
            if completion.is_none() {
                summary.empty_prefixes += 1;
            } else {
                summary.nonempty_prefixes += 1;
            }

            check_direction_for_prefix(
                case_name,
                problem,
                ExtremumDirection::Min,
                split_depth,
                &prefix,
                eval_fn(tbl_min, &prefix),
                completion.as_ref(),
                global_completion.as_ref(),
                seed_min,
                prune_fn,
                &mut summary,
            )?;

            check_direction_for_prefix(
                case_name,
                problem,
                ExtremumDirection::Max,
                split_depth,
                &prefix,
                eval_fn(tbl_max, &prefix),
                completion.as_ref(),
                global_completion.as_ref(),
                seed_max,
                prune_fn,
                &mut summary,
            )?;
        }
    }

    Ok(summary)
}

fn audit_all_prefixes(
    case_name: &str,
    problem: &RawProblem,
    descriptor: &SpaceLoweringDescriptor,
    tables_min: &[PrefixBoundTable],
    tables_max: &[PrefixBoundTable],
    seed_min: &IncumbentState,
    seed_max: &IncumbentState,
) -> Result<OracleAuditSummary, OracleFailure> {
    audit_all_prefixes_with_hooks(
        case_name,
        problem,
        descriptor,
        tables_min,
        tables_max,
        seed_min,
        seed_max,
        &|tbl, prefix| tbl.evaluate_prefix_bound(prefix),
        &decide_prefix_pruning,
    )
}

struct PreparedBundle {
    descriptor: SpaceLoweringDescriptor,
    layout: FactorTableLayout,
    cells: Vec<i128>,
    proof: IntegerRangeProof,
    tables_min: Vec<PrefixBoundTable>,
    tables_max: Vec<PrefixBoundTable>,
    seed_min: IncumbentState,
    seed_max: IncumbentState,
}

fn policy_for(direction: ExtremumDirection) -> SpaceComparisonPolicy {
    SpaceComparisonPolicy {
        direction,
        tie_break: TieBreakPolicy::FirstByDeclarationOrdinal,
        nan_ordering: NanOrderingPolicy::ReplaceNanWithNumeric,
    }
}

fn build_bundle(
    problem: &RawProblem,
    predicate: SpacePredicateExpr,
    safety: &SpaceSafetyReport,
    space_offset: u32,
) -> PreparedBundle {
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let space_def_id = DefId(USER_DEF_ID_BASE + space_offset);
    let axes = problem
        .extents
        .iter()
        .enumerate()
        .map(|(axis_idx, &extent)| {
            let domain = if extent == 0 {
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(0),
                    inclusive: false,
                    step: 1,
                }
            } else {
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(i128::from(extent) - 1),
                    inclusive: true,
                    step: 1,
                }
            };
            SpaceAxisSpec {
                def_id: DefId(USER_DEF_ID_BASE + space_offset + 1 + axis_idx as u32),
                origin: None,
                name: Symbol(100 + space_offset + axis_idx as u32),
                order: axis_idx as u32,
                ty: int_ty,
                domain,
                extent: types.intern_index(IndexExpr::Literal(extent)),
                requires_runtime_uniqueness_check: false,
            }
        })
        .collect();
    types.register_space_domain(
        space_def_id,
        SpaceDomainSpec { space_def_id, type_param_names: Vec::new(), axes, methods: Vec::new(), predicate },
    );
    let descriptor = SpaceLoweringDescriptor::from_space_def(space_def_id, &types)
        .expect("registered space")
        .expect("concrete descriptor");

    let present_unary_axes: Vec<usize> = problem
        .unary
        .iter()
        .enumerate()
        .filter_map(|(axis, vals)| vals.as_ref().map(|_| axis))
        .collect();
    let present_pairs: Vec<(usize, usize)> = problem.pairs.keys().copied().collect();
    let layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: problem.extents.clone(),
        present_unary_axes,
        present_pairs,
        config: FactorLayoutConfig::host_i64(1 << 20),
    })
    .expect("valid factor layout");

    let mut cells = vec![0i128; layout.logical_cell_count as usize];
    cells[layout.constant.offset_cells as usize] = problem.constant;

    let mut unary_ranges = BTreeMap::new();
    for (&axis, slice) in &layout.unary {
        let vals = problem.unary[axis].as_ref().expect("present unary");
        let mut lo = i128::MAX;
        let mut hi = i128::MIN;
        for pos in 0..slice.extent {
            let v = vals[pos as usize];
            lo = lo.min(v);
            hi = hi.max(v);
            let cell_idx = layout.unary_cell_index(axis, pos).expect("unary cell");
            cells[cell_idx as usize] = v;
        }
        if slice.extent > 0 {
            unary_ranges.insert(axis, ExactIntRange { lo, hi });
        } else {
            unary_ranges.insert(axis, ExactIntRange::singleton(0));
        }
    }

    let mut pair_ranges = BTreeMap::new();
    for (&(left, right), slice) in &layout.pairs {
        let mat = &problem.pairs[&(left, right)];
        let mut lo = i128::MAX;
        let mut hi = i128::MIN;
        for x in 0..slice.left_extent {
            for y in 0..slice.right_extent {
                let v = mat[x as usize][y as usize];
                lo = lo.min(v);
                hi = hi.max(v);
                let cell_idx = layout
                    .pair_cell_index(left, x, right, y)
                    .expect("pair cell");
                cells[cell_idx as usize] = v;
            }
        }
        if slice.left_extent > 0 && slice.right_extent > 0 {
            pair_ranges.insert((left, right), ExactIntRange { lo, hi });
        } else {
            pair_ranges.insert((left, right), ExactIntRange::singleton(0));
        }
    }

    let const_range = ExactIntRange::singleton(problem.constant);
    let mut hull = const_range;
    for &r in unary_ranges.values().chain(pair_ranges.values()) {
        hull = ExactIntRange::hull(hull, r);
    }
    let proof = IntegerRangeProof {
        authorized_target: ExecutionTargetContract::HostExact,
        table_cell_width: ProvenIntWidth::I64,
        accumulator_width: ProvenIntWidth::I64,
        original_store_proven_equivalent: true,
        ranges: FactorIntermediateRanges {
            constant_range: const_range,
            unary_ranges,
            pair_ranges,
            running_total_peak: hull,
            final_score_range: hull,
            overall_intermediate_hull: hull,
        },
        preflight: None,
    };

    let rank = problem.extents.len();
    let mut tables_min = Vec::with_capacity(rank + 1);
    let mut tables_max = Vec::with_capacity(rank + 1);
    for split_depth in 0..=rank {
        tables_min.push(
            build_prefix_bound_table(
                &layout,
                &cells,
                &proof,
                safety,
                &descriptor,
                split_depth,
                ExtremumDirection::Min,
            )
            .expect("min bound table"),
        );
        tables_max.push(
            build_prefix_bound_table(
                &layout,
                &cells,
                &proof,
                safety,
                &descriptor,
                split_depth,
                ExtremumDirection::Max,
            )
            .expect("max bound table"),
        );
    }

    let seed_min = seed_host_search(
        &descriptor,
        &layout,
        &cells,
        &proof,
        policy_for(ExtremumDirection::Min),
        SeedConfig::default(),
        |pt| problem.mask(&pt.axis_indices),
    )
    .expect("seed min")
    .incumbent;

    let seed_max = seed_host_search(
        &descriptor,
        &layout,
        &cells,
        &proof,
        policy_for(ExtremumDirection::Max),
        SeedConfig::default(),
        |pt| problem.mask(&pt.axis_indices),
    )
    .expect("seed max")
    .incumbent;

    PreparedBundle { descriptor, layout, cells, proof, tables_min, tables_max, seed_min, seed_max }
}

fn total_safety(domain_empty: bool) -> SpaceSafetyReport {
    let legality = if domain_empty {
        ReuseLegality::GuardedByMaskOnly { guarded_exprs: Vec::new() }
    } else {
        ReuseLegality::SpeculatableUnconditionally
    };
    SpaceSafetyReport {
        legality,
        expr_safety: FxHashMap::default(),
        captured_inputs: FxHashMap::default(),
        domain_empty,
        admitted_member_count: None,
    }
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_signed(&mut self, bound: i128, zero_bias_pct: u64) -> i128 {
        if (self.next_u64() % 100) < zero_bias_pct {
            return 0;
        }
        let span = u64::try_from(bound * 2 + 1).expect("small bound");
        let raw = i128::from(self.next_u64() % span);
        raw - bound
    }
}

fn generate_deterministic_problem(
    rng: &mut SplitMix64,
    extents: Vec<u64>,
    drop_unary_mask: u32,
    drop_pair_stride: usize,
    zero_bias_pct: u64,
) -> RawProblem {
    let rank = extents.len();
    let constant = rng.next_signed(25, zero_bias_pct);
    let mut unary = Vec::with_capacity(rank);
    for (axis, &extent) in extents.iter().enumerate() {
        if (drop_unary_mask & (1u32 << axis)) != 0 {
            unary.push(None);
        } else {
            let vals = (0..extent)
                .map(|_| rng.next_signed(25, zero_bias_pct))
                .collect();
            unary.push(Some(vals));
        }
    }
    let mut pairs = BTreeMap::new();
    let mut pair_ord = 0usize;
    for i in 0..rank {
        for j in (i + 1)..rank {
            pair_ord += 1;
            if drop_pair_stride > 0 && pair_ord.is_multiple_of(drop_pair_stride) {
                continue;
            }
            let mut mat = Vec::with_capacity(extents[i] as usize);
            for _ in 0..extents[i] {
                let row = (0..extents[j])
                    .map(|_| rng.next_signed(25, zero_bias_pct))
                    .collect();
                mat.push(row);
            }
            pairs.insert((i, j), mat);
        }
    }
    RawProblem::new(constant, extents, unary, pairs, Rc::new(|_| true))
}

#[test]
fn space_opt_4_3_ranks_one_to_four_deterministic_exhaustive_audit() {
    let mut rng = SplitMix64::new(0x4309_1A2B_3C4D_5E6F);
    let extent_shapes: &[&[u64]] = &[
        &[5],
        &[1],
        &[3, 4],
        &[5, 2],
        &[2, 4, 3],
        &[3, 2, 5],
        &[2, 3, 2, 3],
        &[3, 2, 2, 2],
    ];

    let safety = total_safety(false);
    let mut next_space_offset = 1000u32;

    for (shape_idx, &shape) in extent_shapes.iter().enumerate() {
        let rank = shape.len();
        // Variant 0: dense (all unary & all pairs, moderate zeros)
        // Variant 1: sparse (missing unary axis + missing pair tables)
        // Variant 2: negative-heavy / zero-heavy mixed terms
        for variant in 0..3usize {
            let drop_unary_mask = if variant == 1 && rank >= 2 { 0b0101 } else { 0 };
            let drop_pair_stride = if variant == 1 && rank >= 3 { 2 } else { 0 };
            let zero_bias_pct = if variant == 2 { 35 } else { 15 };

            let mut problem = generate_deterministic_problem(
                &mut rng,
                shape.to_vec(),
                drop_unary_mask,
                drop_pair_stride,
                zero_bias_pct,
            );
            if variant == 2 {
                // Force negative cross/unary presence.
                problem.constant = -17;
                if let Some(Some(u0)) = problem.unary.first_mut()
                    && !u0.is_empty()
                {
                    u0[0] = -23;
                }
                if let Some(first_mat) = problem.pairs.values_mut().next()
                    && !first_mat.is_empty()
                    && !first_mat[0].is_empty()
                {
                    first_mat[0][0] = -19;
                }
            }

            let bundle = build_bundle(&problem, SpacePredicateExpr::bool(true), &safety, next_space_offset);
            next_space_offset += 16;

            let case_name = format!("rank{rank}_shape{shape_idx}_var{variant}");
            let summary = audit_all_prefixes(
                &case_name,
                &problem,
                &bundle.descriptor,
                &bundle.tables_min,
                &bundle.tables_max,
                &bundle.seed_min,
                &bundle.seed_max,
            )
            .unwrap_or_else(|err| panic!("{err}"));

            assert_eq!(summary.splits_checked, rank + 1);
            assert_eq!(summary.empty_prefixes, 0);
            assert!(summary.nonempty_prefixes > 0);
            assert!(bundle.seed_min.is_present());
            assert!(bundle.seed_max.is_present());
        }
    }
}

#[test]
fn space_opt_4_3_hand_inconsistent_minima_and_exact_loose_equal_bounds() {
    let safety = total_safety(false);

    // 1) Exact hand case from #3091: binary x, y in {0, 1}, Ux = [0, 0], Uy = [0, 5], V_xy = [[5, 0], [5, 0]].
    //    At split_depth = 0: relaxed lower bound is 0, true exhaustive minimum is 5 (0 <= 5).
    let hand_problem = RawProblem::new(
        0,
        vec![2, 2],
        vec![Some(vec![0, 0]), Some(vec![0, 5])],
        BTreeMap::from([((0, 1), vec![vec![5, 0], vec![5, 0]])]),
        Rc::new(|_| true),
    );
    let hand_bundle = build_bundle(&hand_problem, SpacePredicateExpr::bool(true), &safety, 2000);
    let hand_summary = audit_all_prefixes(
        "hand_inconsistent_minima",
        &hand_problem,
        &hand_bundle.descriptor,
        &hand_bundle.tables_min,
        &hand_bundle.tables_max,
        &hand_bundle.seed_min,
        &hand_bundle.seed_max,
    )
    .unwrap_or_else(|err| panic!("{err}"));
    assert_eq!(hand_summary.splits_checked, 3);
    assert_eq!(hand_summary.empty_prefixes, 0);

    let hand_d0_min = hand_bundle.tables_min[0]
        .evaluate_prefix_bound(&[])
        .expect("split 0 min");
    let PrefixBoundEvaluation::Bounded(ref hand_b0_min) = hand_d0_min else {
        panic!("expected bounded split 0 min");
    };
    assert_eq!(hand_b0_min.total_bound, 0);

    let hand_d0_max = hand_bundle.tables_max[0]
        .evaluate_prefix_bound(&[])
        .expect("split 0 max");
    let PrefixBoundEvaluation::Bounded(ref hand_b0_max) = hand_d0_max else {
        panic!("expected bounded split 0 max");
    };
    assert_eq!(hand_b0_max.total_bound, 10);

    let global_hand = enumerate_legal_completions(&hand_problem, &[]).expect("nonempty");
    assert_eq!(global_hand.min_score, 5);
    assert_eq!(global_hand.max_score, 5);
    assert!(hand_b0_min.total_bound < global_hand.min_score);
    assert!(hand_b0_max.total_bound > global_hand.max_score);

    // 2) Explicit strictness helper checks: equality ALWAYS keeps; strict inequality eliminates.
    assert!(!prefix_bound_strictly_eliminates(ExtremumDirection::Min, 10, 10));
    assert!(!prefix_bound_strictly_eliminates(ExtremumDirection::Min, 9, 10));
    assert!(prefix_bound_strictly_eliminates(ExtremumDirection::Min, 11, 10));
    assert!(!prefix_bound_strictly_eliminates(ExtremumDirection::Max, 10, 10));
    assert!(!prefix_bound_strictly_eliminates(ExtremumDirection::Max, 11, 10));
    assert!(prefix_bound_strictly_eliminates(ExtremumDirection::Max, 9, 10));

    // Unseeded & EmptySuffix & mismatched direction checks.
    assert_eq!(
        decide_prefix_pruning(&hand_d0_min, &IncumbentState::Absent, ExtremumDirection::Min),
        PrefixPruneDecision::Unseeded
    );
    assert_eq!(
        decide_prefix_pruning(&hand_d0_min, &hand_bundle.seed_min, ExtremumDirection::Max),
        PrefixPruneDecision::Keep
    );
    assert_eq!(
        decide_prefix_pruning(
            &PrefixBoundEvaluation::EmptySuffix,
            &hand_bundle.seed_min,
            ExtremumDirection::Min
        ),
        PrefixPruneDecision::EmptySuffix
    );
    assert_eq!(
        decide_prefix_pruning(
            &PrefixBoundEvaluation::EmptySuffix,
            &IncumbentState::Absent,
            ExtremumDirection::Max
        ),
        PrefixPruneDecision::EmptySuffix
    );

    // 3) Tied global winners across separate prefixes with later tied winner injected via inject_verified_seed:
    //    extents [2, 2], Ux = [0, 0], Uy = [2, 5], V_xy = [[0, 0], [0, 0]]:
    //      Min ties at (0,0)=2 and (1,0)=2; Max ties at (0,1)=5 and (1,1)=5.
    let tied_problem = RawProblem::new(
        0,
        vec![2, 2],
        vec![Some(vec![0, 0]), Some(vec![2, 5])],
        BTreeMap::from([((0, 1), vec![vec![0, 0], vec![0, 0]])]),
        Rc::new(|_| true),
    );
    let tied_bundle = build_bundle(&tied_problem, SpacePredicateExpr::bool(true), &safety, 2050);

    // Inject later tied Min winner (1, 0) (dense ordinal 2, score 2).
    let later_min_pos = tied_bundle
        .descriptor
        .encode_dense_indices(&[1, 0])
        .expect("later min pos");
    let later_min_seed = IncumbentState::Present(
        inject_verified_seed(
            &tied_bundle.descriptor,
            &tied_bundle.layout,
            &tied_bundle.cells,
            &tied_bundle.proof,
            later_min_pos,
            |_| true,
        )
        .expect("verified later min seed"),
    );

    // Inject later tied Max winner (1, 1) (dense ordinal 3, score 5).
    let later_max_pos = tied_bundle
        .descriptor
        .encode_dense_indices(&[1, 1])
        .expect("later max pos");
    let later_max_seed = IncumbentState::Present(
        inject_verified_seed(
            &tied_bundle.descriptor,
            &tied_bundle.layout,
            &tied_bundle.cells,
            &tied_bundle.proof,
            later_max_pos,
            |_| true,
        )
        .expect("verified later max seed"),
    );

    let eval_p0_min = tied_bundle.tables_min[1]
        .evaluate_prefix_bound(&[0])
        .expect("p0 min");
    assert_eq!(
        decide_prefix_pruning(&eval_p0_min, &later_min_seed, ExtremumDirection::Min),
        PrefixPruneDecision::Keep
    );
    let eval_p0_max = tied_bundle.tables_max[1]
        .evaluate_prefix_bound(&[0])
        .expect("p0 max");
    assert_eq!(
        decide_prefix_pruning(&eval_p0_max, &later_max_seed, ExtremumDirection::Max),
        PrefixPruneDecision::Keep
    );

    audit_all_prefixes(
        "tied_later_seed_keep",
        &tied_problem,
        &tied_bundle.descriptor,
        &tied_bundle.tables_min,
        &tied_bundle.tables_max,
        &later_min_seed,
        &later_max_seed,
    )
    .unwrap_or_else(|err| panic!("{err}"));

    // 4) Exact, loose, and strict-elimination bounds for both Min and Max on a rank-3 problem
    //    at split_depth = 1 (2 free suffix axes with inconsistent free-free pair V_{1,2}):
    //    extents [4, 2, 2], U_0 = [0, 10, 20, 30], U_1 = [0, 0], U_2 = [0, 5],
    //    V_{1,2} = [[5, 0], [5, 0]], V_{0,2} = [[0, 0], [5, 0], [5, 0], [0, 0]].
    //    Prefix bounds vs exact suffix extrema at split_depth = 1:
    //      [0]: exact=(5, 5),   d1_min=0  (loose < 5),   d1_max=10 (loose > 5)
    //      [1]: exact=(15, 20), d1_min=15 (exact == 15), d1_max=20 (exact == 20)
    //      [2]: exact=(25, 30), d1_min=25 (exact == 25), d1_max=30 (exact == 30)
    //      [3]: exact=(35, 35), d1_min=30 (loose < 35),  d1_max=40 (loose > 35)
    let split_problem = RawProblem::new(
        0,
        vec![4, 2, 2],
        vec![Some(vec![0, 10, 20, 30]), Some(vec![0, 0]), Some(vec![0, 5])],
        BTreeMap::from([
            ((0, 2), vec![vec![0, 0], vec![5, 0], vec![5, 0], vec![0, 0]]),
            ((1, 2), vec![vec![5, 0], vec![5, 0]]),
        ]),
        Rc::new(|_| true),
    );
    let split_bundle = build_bundle(&split_problem, SpacePredicateExpr::bool(true), &safety, 2100);

    // Seed Min at (1, 0, 1) (score 15):
    //   [0]: loose bound 0  < 15 -> Keep
    //   [1]: exact bound 15 == 15 -> Keep (equality keeps!)
    //   [2]: exact bound 25 > 15 -> EliminateStrict
    //   [3]: loose bound 30 > 15 -> EliminateStrict
    let inc_min = IncumbentState::Present(
        inject_verified_seed(
            &split_bundle.descriptor,
            &split_bundle.layout,
            &split_bundle.cells,
            &split_bundle.proof,
            split_bundle
                .descriptor
                .encode_dense_indices(&[1, 0, 1])
                .expect("pos"),
            |_| true,
        )
        .expect("seed 1,0,1"),
    );
    assert_eq!(inc_min.get().expect("present").score, 15);

    // Seed Max at (2, 0, 0) (score 30):
    //   [0]: loose bound 10 < 30 -> EliminateStrict
    //   [1]: exact bound 20 < 30 -> EliminateStrict
    //   [2]: exact bound 30 == 30 -> Keep (equality keeps!)
    //   [3]: loose bound 40 > 30 -> Keep
    let inc_max = IncumbentState::Present(
        inject_verified_seed(
            &split_bundle.descriptor,
            &split_bundle.layout,
            &split_bundle.cells,
            &split_bundle.proof,
            split_bundle
                .descriptor
                .encode_dense_indices(&[2, 0, 0])
                .expect("pos"),
            |_| true,
        )
        .expect("seed 2,0,0"),
    );
    assert_eq!(inc_max.get().expect("present").score, 30);

    let expected_min_cases: [(u64, i128, i128, PrefixPruneDecision); 4] = [
        (0, 0, 5, PrefixPruneDecision::Keep),
        (1, 15, 15, PrefixPruneDecision::Keep),
        (2, 25, 25, PrefixPruneDecision::EliminateStrict),
        (3, 30, 35, PrefixPruneDecision::EliminateStrict),
    ];
    for (p, exp_bound, exp_exact, exp_decision) in expected_min_cases {
        let eval = split_bundle.tables_min[1]
            .evaluate_prefix_bound(&[p])
            .expect("min eval");
        let PrefixBoundEvaluation::Bounded(ref bd) = eval else {
            panic!("expected bounded min eval for prefix [{p}]");
        };
        let comp = enumerate_legal_completions(&split_problem, &[p]).expect("completions");
        assert_eq!(comp.min_score, exp_exact);
        assert_eq!(bd.total_bound, exp_bound);
        assert!(bd.total_bound <= comp.min_score);
        assert_eq!(decide_prefix_pruning(&eval, &inc_min, ExtremumDirection::Min), exp_decision);
    }

    let expected_max_cases: [(u64, i128, i128, PrefixPruneDecision); 4] = [
        (0, 10, 5, PrefixPruneDecision::EliminateStrict),
        (1, 20, 20, PrefixPruneDecision::EliminateStrict),
        (2, 30, 30, PrefixPruneDecision::Keep),
        (3, 40, 35, PrefixPruneDecision::Keep),
    ];
    for (p, exp_bound, exp_exact, exp_decision) in expected_max_cases {
        let eval = split_bundle.tables_max[1]
            .evaluate_prefix_bound(&[p])
            .expect("max eval");
        let PrefixBoundEvaluation::Bounded(ref bd) = eval else {
            panic!("expected bounded max eval for prefix [{p}]");
        };
        let comp = enumerate_legal_completions(&split_problem, &[p]).expect("completions");
        assert_eq!(comp.max_score, exp_exact);
        assert_eq!(bd.total_bound, exp_bound);
        assert!(bd.total_bound >= comp.max_score);
        assert_eq!(decide_prefix_pruning(&eval, &inc_max, ExtremumDirection::Max), exp_decision);
    }

    let split_summary = audit_all_prefixes(
        "exact_loose_equal_split_rank3",
        &split_problem,
        &split_bundle.descriptor,
        &split_bundle.tables_min,
        &split_bundle.tables_max,
        &inc_min,
        &inc_max,
    )
    .unwrap_or_else(|err| panic!("{err}"));
    assert!(split_summary.eliminated_min > 0);
    assert!(split_summary.eliminated_max > 0);
}

fn transpose_matrix(mat: &[Vec<i128>]) -> Vec<Vec<i128>> {
    let rows = mat.len();
    let cols = mat.first().map_or(0, Vec::len);
    let mut out = vec![vec![0i128; rows]; cols];
    for (r, row) in mat.iter().enumerate() {
        for (c, &val) in row.iter().enumerate() {
            out[c][r] = val;
        }
    }
    out
}

fn permute_problem(base: &RawProblem, perm: &[usize]) -> RawProblem {
    let rank = base.extents.len();
    let extents: Vec<u64> = perm.iter().map(|&old| base.extents[old]).collect();
    let unary: Vec<Option<Vec<i128>>> = perm.iter().map(|&old| base.unary[old].clone()).collect();
    let mut pairs = BTreeMap::new();
    for new_i in 0..rank {
        for new_j in (new_i + 1)..rank {
            let old_i = perm[new_i];
            let old_j = perm[new_j];
            if old_i < old_j {
                if let Some(mat) = base.pairs.get(&(old_i, old_j)) {
                    pairs.insert((new_i, new_j), mat.clone());
                }
            } else if let Some(mat) = base.pairs.get(&(old_j, old_i)) {
                pairs.insert((new_i, new_j), transpose_matrix(mat));
            }
        }
    }
    RawProblem::new(base.constant, extents, unary, pairs, Rc::new(|_| true))
}

#[test]
fn space_opt_4_3_axis_permutations_transposed_pairs_and_region_masks() {
    let safety = total_safety(false);
    let mut rng = SplitMix64::new(0x9988_7766_5544_3322);
    let mut next_offset = 3000u32;

    // 1) All 6 permutations of rank-3 [2, 4, 3].
    let base3 = generate_deterministic_problem(&mut rng, vec![2, 4, 3], 0, 0, 10);
    let base3_global = enumerate_legal_completions(&base3, &[]).expect("base3 nonempty");
    let perms3: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    for perm in perms3 {
        let permuted = permute_problem(&base3, &perm);
        let perm_global = enumerate_legal_completions(&permuted, &[]).expect("permuted nonempty");
        assert_eq!(perm_global.min_score, base3_global.min_score);
        assert_eq!(perm_global.max_score, base3_global.max_score);

        let bundle = build_bundle(&permuted, SpacePredicateExpr::bool(true), &safety, next_offset);
        next_offset += 16;
        audit_all_prefixes(
            &format!("perm3_{perm:?}"),
            &permuted,
            &bundle.descriptor,
            &bundle.tables_min,
            &bundle.tables_max,
            &bundle.seed_min,
            &bundle.seed_max,
        )
        .unwrap_or_else(|err| panic!("{err}"));
    }

    // 2) Cyclic & reversed permutations of rank-4 [2, 3, 2, 4].
    let base4 = generate_deterministic_problem(&mut rng, vec![2, 3, 2, 4], 0, 0, 15);
    let base4_global = enumerate_legal_completions(&base4, &[]).expect("base4 nonempty");
    let perms4: [[usize; 4]; 4] = [[0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 2, 1, 0]];
    for perm in perms4 {
        let permuted = permute_problem(&base4, &perm);
        let perm_global = enumerate_legal_completions(&permuted, &[]).expect("permuted4 nonempty");
        assert_eq!(perm_global.min_score, base4_global.min_score);
        assert_eq!(perm_global.max_score, base4_global.max_score);

        let bundle = build_bundle(&permuted, SpacePredicateExpr::bool(true), &safety, next_offset);
        next_offset += 16;
        audit_all_prefixes(
            &format!("perm4_{perm:?}"),
            &permuted,
            &bundle.descriptor,
            &bundle.tables_min,
            &bundle.tables_max,
            &bundle.seed_min,
            &bundle.seed_max,
        )
        .unwrap_or_else(|err| panic!("{err}"));
    }

    // 3) Masked scenarios over rank-3 base3:
    let axis_eq = |axis: u32, val: i128| SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Eq,
        lhs: Box::new(SpacePredicateExpr::Axis(axis)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(val))),
    };

    // (a1) Mask out the single global best point (global min winner).
    let best_min_pt = base3_global.min_winner.clone();
    let mask_a1_pred = SpacePredicateExpr::not(SpacePredicateExpr::conjunction(
        best_min_pt
            .iter()
            .enumerate()
            .map(|(axis, &val)| axis_eq(axis as u32, i128::from(val)))
            .collect::<Vec<_>>(),
    ));
    let mut prob_a1 = base3.clone();
    let best_min_clone = best_min_pt.clone();
    prob_a1.mask_fn = Rc::new(move |coords: &[u64]| coords != best_min_clone.as_slice());
    let bundle_a1 = build_bundle(&prob_a1, mask_a1_pred, &safety, next_offset);
    next_offset += 16;
    assert!(bundle_a1.descriptor.requires_membership_guard());
    let summary_a1 = audit_all_prefixes(
        "mask_single_global_min_best",
        &prob_a1,
        &bundle_a1.descriptor,
        &bundle_a1.tables_min,
        &bundle_a1.tables_max,
        &bundle_a1.seed_min,
        &bundle_a1.seed_max,
    )
    .unwrap_or_else(|err| panic!("{err}"));
    // At split_depth = rank (3), the masked point itself is 1 empty prefix.
    assert_eq!(summary_a1.empty_prefixes, 1);
    assert!(summary_a1.nonempty_prefixes > 0);

    // (a2) Symmetric mask excluding the single global max winner.
    let best_max_pt = base3_global.max_winner.clone();
    let mask_a2_pred = SpacePredicateExpr::not(SpacePredicateExpr::conjunction(
        best_max_pt
            .iter()
            .enumerate()
            .map(|(axis, &val)| axis_eq(axis as u32, i128::from(val)))
            .collect::<Vec<_>>(),
    ));
    let mut prob_a2 = base3.clone();
    let best_max_clone = best_max_pt.clone();
    prob_a2.mask_fn = Rc::new(move |coords: &[u64]| coords != best_max_clone.as_slice());
    let bundle_a2 = build_bundle(&prob_a2, mask_a2_pred, &safety, next_offset);
    next_offset += 16;
    assert!(bundle_a2.descriptor.requires_membership_guard());
    let summary_a2 = audit_all_prefixes(
        "mask_single_global_max_best",
        &prob_a2,
        &bundle_a2.descriptor,
        &bundle_a2.tables_min,
        &bundle_a2.tables_max,
        &bundle_a2.seed_min,
        &bundle_a2.seed_max,
    )
    .unwrap_or_else(|err| panic!("{err}"));
    assert_eq!(summary_a2.empty_prefixes, 1);
    assert!(summary_a2.nonempty_prefixes > 0);

    // (b) Mask out an entire prefix/region (axis 0 == 0), causing empty prefixes at split_depth >= 1!
    let mask_b_pred = SpacePredicateExpr::not(axis_eq(0, 0));
    let mut prob_b = base3.clone();
    prob_b.mask_fn = Rc::new(|coords: &[u64]| coords[0] != 0);
    let bundle_b = build_bundle(&prob_b, mask_b_pred, &safety, next_offset);
    next_offset += 16;
    let summary_b = audit_all_prefixes(
        "mask_entire_prefix_region",
        &prob_b,
        &bundle_b.descriptor,
        &bundle_b.tables_min,
        &bundle_b.tables_max,
        &bundle_b.seed_min,
        &bundle_b.seed_max,
    )
    .unwrap_or_else(|err| panic!("{err}"));
    assert!(summary_b.empty_prefixes > 1);
    assert!(summary_b.nonempty_prefixes > 0);

    // (c1) Mask out the entire domain via membership filter (0 legal members on non-empty box).
    let mut prob_c1 = generate_deterministic_problem(&mut rng, vec![2, 3], 0, 0, 10);
    prob_c1.mask_fn = Rc::new(|_| false);
    let bundle_c1 = build_bundle(&prob_c1, SpacePredicateExpr::bool(true), &safety, next_offset);
    next_offset += 16;
    assert_eq!(bundle_c1.seed_min, IncumbentState::Absent);
    assert_eq!(bundle_c1.seed_max, IncumbentState::Absent);
    let summary_c1 = audit_all_prefixes(
        "mask_entire_domain_filter",
        &prob_c1,
        &bundle_c1.descriptor,
        &bundle_c1.tables_min,
        &bundle_c1.tables_max,
        &bundle_c1.seed_min,
        &bundle_c1.seed_max,
    )
    .unwrap_or_else(|err| panic!("{err}"));
    assert_eq!(summary_c1.nonempty_prefixes, 0);
    assert!(summary_c1.empty_prefixes > 0);

    // (c2) Constantly-false space predicate returns Absent seed and declines unguarded superset bounds safely.
    let empty_safety = total_safety(true);
    let mut types_c2 = TypeTable::new();
    let int_ty_c2 = types_c2.primitive(Primitive::Int);
    let space_c2 = DefId(USER_DEF_ID_BASE + next_offset);
    let ext0_c2 = types_c2.intern_index(IndexExpr::Literal(2));
    let ext1_c2 = types_c2.intern_index(IndexExpr::Literal(3));
    types_c2.register_space_domain(
        space_c2,
        SpaceDomainSpec {
            space_def_id: space_c2,
            type_param_names: Vec::new(),
            axes: vec![
                SpaceAxisSpec {
                    def_id: DefId(USER_DEF_ID_BASE + next_offset + 1),
                    origin: None,
                    name: Symbol(401),
                    order: 0,
                    ty: int_ty_c2,
                    domain: SpaceAxisDomain::IntRange {
                        start: SpaceAxisValue::Int(0),
                        end: SpaceAxisValue::Int(1),
                        inclusive: true,
                        step: 1,
                    },
                    extent: ext0_c2,
                    requires_runtime_uniqueness_check: false,
                },
                SpaceAxisSpec {
                    def_id: DefId(USER_DEF_ID_BASE + next_offset + 2),
                    origin: None,
                    name: Symbol(402),
                    order: 1,
                    ty: int_ty_c2,
                    domain: SpaceAxisDomain::IntRange {
                        start: SpaceAxisValue::Int(0),
                        end: SpaceAxisValue::Int(2),
                        inclusive: true,
                        step: 1,
                    },
                    extent: ext1_c2,
                    requires_runtime_uniqueness_check: false,
                },
            ],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::bool(false),
        },
    );
    let desc_c2 = SpaceLoweringDescriptor::from_space_def(space_c2, &types_c2)
        .expect("desc_c2")
        .expect("concrete desc_c2");
    let seed_c2 = seed_host_search(
        &desc_c2,
        &bundle_c1.layout,
        &bundle_c1.cells,
        &bundle_c1.proof,
        policy_for(ExtremumDirection::Min),
        SeedConfig::default(),
        |_| true,
    )
    .expect("empty constantly false seed");
    assert_eq!(seed_c2.incumbent, IncumbentState::Absent);
    assert_eq!(seed_c2.accounting.membership_probes, 0);
    assert_eq!(
        build_prefix_bound_table(
            &bundle_c1.layout,
            &bundle_c1.cells,
            &bundle_c1.proof,
            &empty_safety,
            &desc_c2,
            0,
            ExtremumDirection::Min,
        ),
        Err(PrefixBoundDecline::MaskedReadRequiresGuard)
    );
    next_offset += 16;

    // (c3) Zero-length axis empty domain: EmptySuffix + Absent seed across splits.
    let prob_c3 = RawProblem::new(0, vec![2, 0, 3], vec![None, None, None], BTreeMap::new(), Rc::new(|_| true));
    let bundle_c3 = build_bundle(&prob_c3, SpacePredicateExpr::bool(true), &empty_safety, next_offset);
    assert_eq!(bundle_c3.seed_min, IncumbentState::Absent);
    assert_eq!(bundle_c3.seed_max, IncumbentState::Absent);
    let summary_c3 = audit_all_prefixes(
        "zero_extent_empty_domain",
        &prob_c3,
        &bundle_c3.descriptor,
        &bundle_c3.tables_min,
        &bundle_c3.tables_max,
        &bundle_c3.seed_min,
        &bundle_c3.seed_max,
    )
    .unwrap_or_else(|err| panic!("{err}"));
    assert_eq!(summary_c3.nonempty_prefixes, 0);
    assert!(summary_c3.empty_prefixes > 0);
}

#[test]
fn space_opt_4_3_local_negative_controls_catch_wrong_const_doubled_pair_and_strictness() {
    let safety = total_safety(false);

    // 1) Deliberately wrong constant: bound + 1 for Min, bound - 1 for Max.
    let tiny_const_prob = RawProblem::new(
        10,
        vec![2, 2],
        vec![Some(vec![1, 2]), Some(vec![3, 4])],
        BTreeMap::new(),
        Rc::new(|_| true),
    );
    let tiny_const_bundle = build_bundle(&tiny_const_prob, SpacePredicateExpr::bool(true), &safety, 4000);

    let wrong_const_min = audit_all_prefixes_with_hooks(
        "neg_ctrl_wrong_const_min",
        &tiny_const_prob,
        &tiny_const_bundle.descriptor,
        &tiny_const_bundle.tables_min,
        &tiny_const_bundle.tables_max,
        &tiny_const_bundle.seed_min,
        &tiny_const_bundle.seed_max,
        &|tbl, prefix| {
            let mut eval = tbl.evaluate_prefix_bound(prefix)?;
            if tbl.plan.direction == ExtremumDirection::Min
                && let PrefixBoundEvaluation::Bounded(ref mut b) = eval
            {
                b.total_bound += 1;
            }
            Ok(eval)
        },
        &decide_prefix_pruning,
    )
    .expect_err("wrong Min constant must be caught by oracle");
    assert_eq!(wrong_const_min.direction, ExtremumDirection::Min);
    assert_eq!(wrong_const_min.split_depth, 0);
    assert_eq!(wrong_const_min.prefix, Vec::<u64>::new());
    assert_eq!(wrong_const_min.computed_bound, Some(15));
    assert_eq!(wrong_const_min.exact_extremum, Some(14));
    assert!(
        wrong_const_min
            .reason
            .contains("conservative bound inequality violated")
    );
    assert!(
        wrong_const_min
            .to_string()
            .contains("neg_ctrl_wrong_const_min")
    );

    let wrong_const_max = audit_all_prefixes_with_hooks(
        "neg_ctrl_wrong_const_max",
        &tiny_const_prob,
        &tiny_const_bundle.descriptor,
        &tiny_const_bundle.tables_min,
        &tiny_const_bundle.tables_max,
        &tiny_const_bundle.seed_min,
        &tiny_const_bundle.seed_max,
        &|tbl, prefix| {
            let mut eval = tbl.evaluate_prefix_bound(prefix)?;
            if tbl.plan.direction == ExtremumDirection::Max
                && let PrefixBoundEvaluation::Bounded(ref mut b) = eval
            {
                b.total_bound -= 1;
            }
            Ok(eval)
        },
        &decide_prefix_pruning,
    )
    .expect_err("wrong Max constant must be caught by oracle");
    assert_eq!(wrong_const_max.direction, ExtremumDirection::Max);
    assert_eq!(wrong_const_max.split_depth, 0);
    assert_eq!(wrong_const_max.prefix, Vec::<u64>::new());
    assert_eq!(wrong_const_max.computed_bound, Some(15));
    assert_eq!(wrong_const_max.exact_extremum, Some(16));
    assert!(
        wrong_const_max
            .reason
            .contains("conservative bound inequality violated")
    );
    assert!(
        wrong_const_max
            .to_string()
            .contains("neg_ctrl_wrong_const_max")
    );

    // 2) Deliberately doubled free-free pair (adding a free-free pair twice):
    //    Positive pair for Min -> doubled bound > direct_min.
    //    Negative pair for Max -> doubled bound < direct_max.
    let doubled_pair_eval =
        |tbl: &PrefixBoundTable, prefix: &[u64]| -> Result<PrefixBoundEvaluation, PrefixBoundDecline> {
            let mut eval = tbl.evaluate_prefix_bound(prefix)?;
            if let PrefixBoundEvaluation::Bounded(ref mut b) = eval {
                for &(left, right) in &tbl.plan.present_free_free_pairs {
                    if let Some(row_ext) = tbl.pair_row_extrema(left, right)
                        && let Some(&extra) = match tbl.plan.direction {
                            ExtremumDirection::Min => row_ext.row_extrema.iter().min(),
                            ExtremumDirection::Max => row_ext.row_extrema.iter().max(),
                        }
                    {
                        b.total_bound += extra;
                    }
                }
            }
            Ok(eval)
        };

    let pos_pair_prob = RawProblem::new(
        0,
        vec![2, 2],
        vec![None, None],
        BTreeMap::from([((0, 1), vec![vec![3, 4], vec![5, 6]])]),
        Rc::new(|_| true),
    );
    let pos_pair_bundle = build_bundle(&pos_pair_prob, SpacePredicateExpr::bool(true), &safety, 4050);
    let doubled_min_err = audit_all_prefixes_with_hooks(
        "neg_ctrl_doubled_pair_min",
        &pos_pair_prob,
        &pos_pair_bundle.descriptor,
        &pos_pair_bundle.tables_min,
        &pos_pair_bundle.tables_max,
        &pos_pair_bundle.seed_min,
        &pos_pair_bundle.seed_max,
        &doubled_pair_eval,
        &decide_prefix_pruning,
    )
    .expect_err("doubled positive pair for Min must be caught by oracle");
    assert_eq!(doubled_min_err.direction, ExtremumDirection::Min);
    assert_eq!(doubled_min_err.split_depth, 0);
    assert_eq!(doubled_min_err.prefix, Vec::<u64>::new());
    assert_eq!(doubled_min_err.computed_bound, Some(6));
    assert_eq!(doubled_min_err.exact_extremum, Some(3));
    assert!(
        doubled_min_err
            .reason
            .contains("conservative bound inequality violated")
    );

    let neg_pair_prob = RawProblem::new(
        0,
        vec![2, 2],
        vec![None, None],
        BTreeMap::from([((0, 1), vec![vec![-3, -4], vec![-5, -6]])]),
        Rc::new(|_| true),
    );
    let neg_pair_bundle = build_bundle(&neg_pair_prob, SpacePredicateExpr::bool(true), &safety, 4100);
    let doubled_max_err = audit_all_prefixes_with_hooks(
        "neg_ctrl_doubled_pair_max",
        &neg_pair_prob,
        &neg_pair_bundle.descriptor,
        &neg_pair_bundle.tables_min,
        &neg_pair_bundle.tables_max,
        &neg_pair_bundle.seed_min,
        &neg_pair_bundle.seed_max,
        &doubled_pair_eval,
        &decide_prefix_pruning,
    )
    .expect_err("doubled negative pair for Max must be caught by oracle");
    assert_eq!(doubled_max_err.direction, ExtremumDirection::Max);
    assert_eq!(doubled_max_err.split_depth, 0);
    assert_eq!(doubled_max_err.prefix, Vec::<u64>::new());
    assert_eq!(doubled_max_err.computed_bound, Some(-6));
    assert_eq!(doubled_max_err.exact_extremum, Some(-3));
    assert!(
        doubled_max_err
            .reason
            .contains("conservative bound inequality violated")
    );

    // 3) Deliberately broken strictness rule (pruning on `bound >= incumbent` for Min, `bound <= incumbent` for Max):
    //    Tied winners in prefixes [0] and [1], seeded from later tied winner in [1].
    let tied_prob = RawProblem::new(
        0,
        vec![2, 2],
        vec![Some(vec![0, 0]), Some(vec![2, 5])],
        BTreeMap::new(),
        Rc::new(|_| true),
    );
    let tied_bundle = build_bundle(&tied_prob, SpacePredicateExpr::bool(true), &safety, 4150);
    let later_min_seed = IncumbentState::Present(
        inject_verified_seed(
            &tied_bundle.descriptor,
            &tied_bundle.layout,
            &tied_bundle.cells,
            &tied_bundle.proof,
            tied_bundle
                .descriptor
                .encode_dense_indices(&[1, 0])
                .expect("pos"),
            |_| true,
        )
        .expect("later min seed"),
    );
    let later_max_seed = IncumbentState::Present(
        inject_verified_seed(
            &tied_bundle.descriptor,
            &tied_bundle.layout,
            &tied_bundle.cells,
            &tied_bundle.proof,
            tied_bundle
                .descriptor
                .encode_dense_indices(&[1, 1])
                .expect("pos"),
            |_| true,
        )
        .expect("later max seed"),
    );

    let broken_strict_min =
        |eval: &PrefixBoundEvaluation, incumbent: &IncumbentState, dir: ExtremumDirection| -> PrefixPruneDecision {
            if dir == ExtremumDirection::Min
                && let PrefixBoundEvaluation::Bounded(b) = eval
                && b.direction == dir
                && let IncumbentState::Present(inc) = incumbent
                && b.total_bound >= inc.score
            {
                return PrefixPruneDecision::EliminateStrict;
            }
            decide_prefix_pruning(eval, incumbent, dir)
        };
    let strict_min_err = audit_all_prefixes_with_hooks(
        "neg_ctrl_broken_strict_min",
        &tied_prob,
        &tied_bundle.descriptor,
        &tied_bundle.tables_min,
        &tied_bundle.tables_max,
        &later_min_seed,
        &later_max_seed,
        &|tbl, prefix| tbl.evaluate_prefix_bound(prefix),
        &broken_strict_min,
    )
    .expect_err("broken Min equality-pruning must be caught by oracle");
    assert_eq!(strict_min_err.direction, ExtremumDirection::Min);
    assert_eq!(strict_min_err.split_depth, 0);
    assert_eq!(strict_min_err.prefix, Vec::<u64>::new());
    assert_eq!(strict_min_err.computed_bound, Some(2));
    assert_eq!(strict_min_err.incumbent_score, Some(2));
    assert!(
        strict_min_err
            .reason
            .contains("equality bound == incumbent.score")
    );

    let broken_strict_max =
        |eval: &PrefixBoundEvaluation, incumbent: &IncumbentState, dir: ExtremumDirection| -> PrefixPruneDecision {
            if dir == ExtremumDirection::Max
                && let PrefixBoundEvaluation::Bounded(b) = eval
                && b.direction == dir
                && let IncumbentState::Present(inc) = incumbent
                && b.total_bound <= inc.score
            {
                return PrefixPruneDecision::EliminateStrict;
            }
            decide_prefix_pruning(eval, incumbent, dir)
        };
    let strict_max_err = audit_all_prefixes_with_hooks(
        "neg_ctrl_broken_strict_max",
        &tied_prob,
        &tied_bundle.descriptor,
        &tied_bundle.tables_min,
        &tied_bundle.tables_max,
        &later_min_seed,
        &later_max_seed,
        &|tbl, prefix| tbl.evaluate_prefix_bound(prefix),
        &broken_strict_max,
    )
    .expect_err("broken Max equality-pruning must be caught by oracle");
    assert_eq!(strict_max_err.direction, ExtremumDirection::Max);
    assert_eq!(strict_max_err.split_depth, 0);
    assert_eq!(strict_max_err.prefix, Vec::<u64>::new());
    assert_eq!(strict_max_err.computed_bound, Some(5));
    assert_eq!(strict_max_err.incumbent_score, Some(5));
    assert!(
        strict_max_err
            .reason
            .contains("equality bound == incumbent.score")
    );

    // Also catch broken strictness specifically on a non-empty prefix [0] at split_depth = 1,
    // where split_depth = 0 is loose (Min bound 0 < 2, Max bound 7 > 5) so split_depth = 0 passes
    // and split_depth = 1 prefix [0] triggers the exact equality-pruning failure.
    let tied_split1_prob = RawProblem::new(
        0,
        vec![2, 2],
        vec![Some(vec![0, 0]), Some(vec![0, 5])],
        BTreeMap::from([((0, 1), vec![vec![2, 0], vec![2, 0]])]),
        Rc::new(|_| true),
    );
    let tied_split1_bundle = build_bundle(&tied_split1_prob, SpacePredicateExpr::bool(true), &safety, 4200);
    let later_s1_min_seed = IncumbentState::Present(
        inject_verified_seed(
            &tied_split1_bundle.descriptor,
            &tied_split1_bundle.layout,
            &tied_split1_bundle.cells,
            &tied_split1_bundle.proof,
            tied_split1_bundle
                .descriptor
                .encode_dense_indices(&[1, 0])
                .expect("pos"),
            |_| true,
        )
        .expect("later s1 min seed"),
    );
    let later_s1_max_seed = IncumbentState::Present(
        inject_verified_seed(
            &tied_split1_bundle.descriptor,
            &tied_split1_bundle.layout,
            &tied_split1_bundle.cells,
            &tied_split1_bundle.proof,
            tied_split1_bundle
                .descriptor
                .encode_dense_indices(&[1, 1])
                .expect("pos"),
            |_| true,
        )
        .expect("later s1 max seed"),
    );

    let strict_s1_min_err = audit_all_prefixes_with_hooks(
        "neg_ctrl_broken_strict_split1_min",
        &tied_split1_prob,
        &tied_split1_bundle.descriptor,
        &tied_split1_bundle.tables_min,
        &tied_split1_bundle.tables_max,
        &later_s1_min_seed,
        &later_s1_max_seed,
        &|tbl, prefix| tbl.evaluate_prefix_bound(prefix),
        &broken_strict_min,
    )
    .expect_err("broken Min equality-pruning at split_depth=1 prefix [0] must be caught");
    assert_eq!(strict_s1_min_err.direction, ExtremumDirection::Min);
    assert_eq!(strict_s1_min_err.split_depth, 1);
    assert_eq!(strict_s1_min_err.prefix, vec![0]);
    assert_eq!(strict_s1_min_err.computed_bound, Some(2));
    assert_eq!(strict_s1_min_err.incumbent_score, Some(2));
    assert!(
        strict_s1_min_err
            .reason
            .contains("equality bound == incumbent.score")
    );

    let strict_s1_max_err = audit_all_prefixes_with_hooks(
        "neg_ctrl_broken_strict_split1_max",
        &tied_split1_prob,
        &tied_split1_bundle.descriptor,
        &tied_split1_bundle.tables_min,
        &tied_split1_bundle.tables_max,
        &later_s1_min_seed,
        &later_s1_max_seed,
        &|tbl, prefix| tbl.evaluate_prefix_bound(prefix),
        &broken_strict_max,
    )
    .expect_err("broken Max equality-pruning at split_depth=1 prefix [0] must be caught");
    assert_eq!(strict_s1_max_err.direction, ExtremumDirection::Max);
    assert_eq!(strict_s1_max_err.split_depth, 1);
    assert_eq!(strict_s1_max_err.prefix, vec![0]);
    assert_eq!(strict_s1_max_err.computed_bound, Some(5));
    assert_eq!(strict_s1_max_err.incumbent_score, Some(5));
    assert!(
        strict_s1_max_err
            .reason
            .contains("equality bound == incumbent.score")
    );
}
