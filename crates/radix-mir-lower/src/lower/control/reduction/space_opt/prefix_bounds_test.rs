use super::*;
use crate::lower::FunctionBuilder;
use crate::lower::control::reduction::ReductionExpr;
use crate::lower::control::reduction::space_opt::candidate::SpaceExtremumCandidate;
use crate::lower::control::reduction::space_opt::deps::DependencyBudget;
use crate::lower::control::reduction::space_opt::layout::{FactorLayoutConfig, FactorLayoutRequest, FactorTableLayout};
use crate::lower::control::reduction::space_opt::normalize::{NormalizeBudget, NormalizedQuadratic};
use crate::lower::control::reduction::space_opt::range_proof::{
    DynamicPreflightGuard, ExecutionTargetContract, FactorIntermediateRanges, prove_normalized_quadratic_ranges,
};
use crate::lower::control::reduction::space_opt::safety::{SafetyDeclineReason, SafetyInputFacts};
use crate::lower::space::SpaceLoweringDescriptor;
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirReductionOp, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_types::{
    IndexExpr, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpacePredicateBinOp,
    SpacePredicateExpr, SpaceRef, TypeId, TypeTable, USER_DEF_ID_BASE,
};
use std::cell::Cell;
use std::collections::BTreeMap;

struct SpaceTestFixture {
    types: TypeTable,
    int_ty: TypeId,
    next_hir_id: Cell<u32>,
}

impl SpaceTestFixture {
    fn new() -> Self {
        let types = TypeTable::new();
        let int_ty = types.primitive(Primitive::Int);
        Self { types, int_ty, next_hir_id: Cell::new(12000) }
    }

    fn alloc_id(&self) -> HirId {
        let id = self.next_hir_id.get();
        self.next_hir_id.set(id + 1);
        HirId(id)
    }

    fn expr(&self, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
        HirExpression { id: self.alloc_id(), kind, ty, span: Span::default() }
    }

    fn path(&self, def_id: DefId, ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Path(def_id), Some(ty))
    }

    fn int_lit(&self, value: u64) -> HirExpression {
        self.expr(HirExpressionKind::Literal(HirLiteral::Int(value)), Some(self.int_ty))
    }

    fn point_field(&self, point_def: DefId, point_ty: TypeId, sym: Symbol) -> HirExpression {
        let point = self.path(point_def, point_ty);
        self.expr(HirExpressionKind::Field(Box::new(point), sym), Some(self.int_ty))
    }

    fn bin(&self, op: HirBinOp, lhs: HirExpression, rhs: HirExpression) -> HirExpression {
        self.expr(HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)), Some(self.int_ty))
    }

    fn return_stmt(&self, value: HirExpression) -> HirStatement {
        HirStatement { id: self.alloc_id(), kind: HirStatementKind::Return(Some(value)), span: Span::default() }
    }

    fn reduction_shell(&self, op: HirReductionOp, source: &HirExpression, result_ty: TypeId) -> HirExpression {
        self.expr(
            HirExpressionKind::Reduction {
                op,
                source: Box::new(source.clone()),
                lockstep: Vec::new(),
                coordinates: Vec::new(),
                walk_coordinates: Vec::new(),
                group: None,
                filum: None,
                binding: None,
                filter: None,
                body: None,
                identity: None,
                mutable: false,
                prelude: Vec::new(),
                raw_binding: None,
            },
            Some(result_ty),
        )
    }

    fn register_space(
        &mut self,
        space_def_id: DefId,
        axes: Vec<(DefId, Symbol, SpaceAxisDomain, u64)>,
        predicate: SpacePredicateExpr,
    ) -> (TypeId, TypeId, SpaceLoweringDescriptor) {
        let axis_specs = axes
            .into_iter()
            .enumerate()
            .map(|(order, (def_id, name, domain, extent))| SpaceAxisSpec {
                def_id,
                origin: None,
                name,
                order: order as u32,
                ty: self.int_ty,
                domain,
                extent: self.types.intern_index(IndexExpr::Literal(extent)),
                requires_runtime_uniqueness_check: false,
            })
            .collect();
        let spec = SpaceDomainSpec {
            space_def_id,
            type_param_names: Vec::new(),
            axes: axis_specs,
            methods: Vec::new(),
            predicate,
        };
        self.types.register_space_domain(space_def_id, spec);
        let space_ty = self.types.space(space_def_id);
        let point_ty = self.types.point(SpaceRef::Named(space_def_id));
        let descriptor = SpaceLoweringDescriptor::from_space_def(space_def_id, &self.types)
            .expect("registered space")
            .expect("concrete descriptor");
        (space_ty, point_ty, descriptor)
    }
}

fn axis_int_values(descriptor: &SpaceLoweringDescriptor, axis_index: usize) -> Vec<i128> {
    match &descriptor.spec.axes[axis_index].domain {
        SpaceAxisDomain::Values(vals) => vals
            .iter()
            .map(|v| match v {
                SpaceAxisValue::Int(i) => *i,
                _ => panic!("expected integer axis value"),
            })
            .collect(),
        SpaceAxisDomain::IntRange { start, end, inclusive, step } => {
            let SpaceAxisValue::Int(lo) = start else {
                panic!("expected int start");
            };
            let SpaceAxisValue::Int(end_val) = end else {
                panic!("expected int end");
            };
            let hi = if *inclusive { *end_val } else { *end_val - 1 };
            let mut out = Vec::new();
            let mut cur = *lo;
            while cur <= hi {
                out.push(cur);
                cur += i128::from(*step);
            }
            out
        }
        SpaceAxisDomain::Space(_) => panic!("unexpected nested space axis"),
    }
}

fn populate_cells_from_normalized(
    layout: &FactorTableLayout,
    normalized: &NormalizedQuadratic,
    descriptor: &SpaceLoweringDescriptor,
) -> Vec<i128> {
    let mut cells = vec![0i128; layout.logical_cell_count as usize];
    cells[layout.constant.offset_cells as usize] = normalized.constant;

    for (&axis, slice) in &layout.unary {
        let vals = axis_int_values(descriptor, axis);
        for (pos, val) in vals.into_iter().enumerate() {
            let idx = layout
                .unary_cell_index(axis, pos as u64)
                .expect("valid unary index");
            cells[idx as usize] = normalized
                .evaluate_unary(axis, val)
                .expect("unary evaluation");
        }
        assert_eq!(slice.extent as usize, layout.extents[axis] as usize);
    }

    for &(left, right) in layout.pairs.keys() {
        let lvals = axis_int_values(descriptor, left);
        let rvals = axis_int_values(descriptor, right);
        for (pl, &lv) in lvals.iter().enumerate() {
            for (pr, &rv) in rvals.iter().enumerate() {
                let idx = layout
                    .pair_cell_index(left, pl as u64, right, pr as u64)
                    .expect("valid pair index");
                cells[idx as usize] = normalized
                    .evaluate_pair(left, right, lv, rv)
                    .expect("pair evaluation");
            }
        }
    }

    cells
}

fn enumerate_prefixes(extents: &[u64], split_depth: usize) -> Vec<Vec<u64>> {
    let mut out = vec![Vec::with_capacity(split_depth)];
    for &extent in &extents[..split_depth] {
        let mut next = Vec::new();
        for prefix in out {
            for idx in 0..extent {
                let mut extended = prefix.clone();
                extended.push(idx);
                next.push(extended);
            }
        }
        out = next;
    }
    out
}

/// Independent naive exhaustive evaluator over legal suffix completions (does not touch
/// `FactorTableLayout` offsets or `PrefixBoundTable`).
fn naive_prefix_extrema<F>(
    extents: &[u64],
    prefix: &[u64],
    is_legal: &dyn Fn(&[u64]) -> bool,
    score_fn: &F,
) -> Option<(i128, i128, usize)>
where
    F: Fn(&[u64]) -> i128,
{
    fn dfs<F>(
        extents: &[u64],
        cur: &mut Vec<u64>,
        is_legal: &dyn Fn(&[u64]) -> bool,
        score_fn: &F,
        best: &mut Option<(i128, i128, usize)>,
    ) where
        F: Fn(&[u64]) -> i128,
    {
        if cur.len() == extents.len() {
            if !is_legal(cur) {
                return;
            }
            let score = score_fn(cur);
            *best = Some(match *best {
                None => (score, score, 1),
                Some((lo, hi, count)) => (lo.min(score), hi.max(score), count + 1),
            });
            return;
        }
        let axis = cur.len();
        for pos in 0..extents[axis] {
            cur.push(pos);
            dfs(extents, cur, is_legal, score_fn, best);
            cur.pop();
        }
    }

    let mut cur = prefix.to_vec();
    let mut best = None;
    dfs(extents, &mut cur, is_legal, score_fn, &mut best);
    best
}

fn synthetic_proof(
    constant: ExactIntRange,
    unary_ranges: BTreeMap<usize, ExactIntRange>,
    pair_ranges: BTreeMap<(usize, usize), ExactIntRange>,
    table_cell_width: ProvenIntWidth,
    accumulator_width: ProvenIntWidth,
) -> IntegerRangeProof {
    let mut hull = constant;
    for &r in unary_ranges.values().chain(pair_ranges.values()) {
        hull = ExactIntRange::hull(hull, r);
    }
    IntegerRangeProof {
        authorized_target: ExecutionTargetContract::HostExact,
        table_cell_width,
        accumulator_width,
        original_store_proven_equivalent: true,
        ranges: FactorIntermediateRanges {
            constant_range: constant,
            unary_ranges,
            pair_ranges,
            running_total_peak: hull,
            final_score_range: hull,
            overall_intermediate_hull: hull,
        },
        preflight: None,
    }
}

fn simple_safety(legality: ReuseLegality, domain_empty: bool) -> SpaceSafetyReport {
    SpaceSafetyReport {
        legality,
        expr_safety: FxHashMap::default(),
        captured_inputs: FxHashMap::default(),
        domain_empty,
        admitted_member_count: None,
    }
}

fn analyze_and_prepare(
    fx: &SpaceTestFixture,
    red: ReductionExpr<'_>,
    descriptor: &SpaceLoweringDescriptor,
) -> (
    SpaceExtremumCandidate,
    SpaceSafetyReport,
    NormalizedQuadratic,
    IntegerRangeProof,
    FactorTableLayout,
    Vec<i128>,
) {
    let builder = FunctionBuilder::new(&fx.types);
    let candidate = builder
        .discover_space_extremum_candidate(red)
        .expect("candidate");
    let deps = builder
        .analyze_space_extremum_dependencies(&candidate, red, DependencyBudget::default())
        .expect("deps");
    let safety = builder.analyze_space_extremum_safety(&candidate, red, &deps, &SafetyInputFacts::default());
    let normalized = builder
        .normalize_space_extremum_quadratic(&candidate, red, &safety, NormalizeBudget::default())
        .expect("normalize");
    let proof = prove_normalized_quadratic_ranges(
        &candidate,
        descriptor,
        &safety,
        &normalized,
        ExecutionTargetContract::HostExact,
    )
    .expect("range proof");
    let config = match proof.table_cell_width {
        ProvenIntWidth::I128 => FactorLayoutConfig::host_i128(1 << 20),
        _ => FactorLayoutConfig::host_i64(1 << 20),
    };
    let layout = FactorTableLayout::from_normalized(&normalized, descriptor, config).expect("layout");
    let cells = populate_cells_from_normalized(&layout, &normalized, descriptor);
    (candidate, safety, normalized, proof, layout, cells)
}

#[test]
fn space_opt_4_2_dials_extended_a9_exact_breakdown_and_all_splits() {
    let mut fx = SpaceTestFixture::new();
    let space_def = DefId(USER_DEF_ID_BASE + 1);
    let a_def = DefId(USER_DEF_ID_BASE + 2);
    let b_def = DefId(USER_DEF_ID_BASE + 3);
    let c_def = DefId(USER_DEF_ID_BASE + 4);
    let a_sym = Symbol(10);
    let b_sym = Symbol(11);
    let c_sym = Symbol(12);

    let a_vals = vec![0i128, 2, 1, 9];
    let b_vals = vec![0i128, 1, 3];
    let c_vals = vec![0i128, 2];

    let (space_ty, point_ty, descriptor) = fx.register_space(
        space_def,
        vec![
            (
                a_def,
                a_sym,
                SpaceAxisDomain::Values(a_vals.iter().copied().map(SpaceAxisValue::Int).collect()),
                4,
            ),
            (
                b_def,
                b_sym,
                SpaceAxisDomain::Values(b_vals.iter().copied().map(SpaceAxisValue::Int).collect()),
                3,
            ),
            (
                c_def,
                c_sym,
                SpaceAxisDomain::Values(c_vals.iter().copied().map(SpaceAxisValue::Int).collect()),
                2,
            ),
        ],
        SpacePredicateExpr::bool(true),
    );

    let point_def = DefId(100);
    let binding = (point_def, Symbol(100));
    let source = fx.path(space_def, space_ty);
    let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, point_ty);

    let a = fx.point_field(point_def, point_ty, a_sym);
    let b = fx.point_field(point_def, point_ty, b_sym);
    let c = fx.point_field(point_def, point_ty, c_sym);

    let u = fx.bin(
        HirBinOp::Sub,
        fx.bin(HirBinOp::Add, fx.bin(HirBinOp::Add, a.clone(), b.clone()), c.clone()),
        fx.int_lit(4),
    );
    let v = fx.bin(
        HirBinOp::Sub,
        fx.bin(
            HirBinOp::Add,
            fx.bin(HirBinOp::Sub, fx.bin(HirBinOp::Mul, fx.int_lit(2), a), b),
            fx.bin(HirBinOp::Mul, fx.int_lit(2), c),
        ),
        fx.int_lit(1),
    );
    let score = fx.bin(
        HirBinOp::Add,
        fx.bin(HirBinOp::Mul, u.clone(), u),
        fx.bin(HirBinOp::Mul, v.clone(), v),
    );
    let body = HirBlock::simple(vec![fx.return_stmt(score)], None, Span::default());

    let red = ReductionExpr {
        op: HirReductionOp::ArgMin,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&body),
        identity: None,
        conversion: None,
        expr: &shell,
    };

    let (_, safety, _, proof, layout, cells) = analyze_and_prepare(&fx, red, &descriptor);

    let naive_score = |idx: &[u64]| -> i128 {
        let av = a_vals[idx[0] as usize];
        let bv = b_vals[idx[1] as usize];
        let cv = c_vals[idx[2] as usize];
        let u_val = av + bv + cv - 4;
        let v_val = 2 * av - bv + 2 * cv - 1;
        u_val * u_val + v_val * v_val
    };

    // Required exact hand-checked breakdown for prefix a = 9 (index 3), split_depth = 1.
    let min_table_d1 =
        build_prefix_bound_table(&layout, &cells, &proof, &safety, &descriptor, 1, ExtremumDirection::Min)
            .expect("split_depth = 1 min bound table");
    assert_eq!(min_table_d1.row_extrema_cell_count(), 3);
    assert_eq!(min_table_d1.row_extrema_byte_count(), Some(24));

    let eval_a9 = min_table_d1
        .evaluate_prefix_bound(&[3])
        .expect("evaluate prefix a=9");
    let PrefixBoundEvaluation::Bounded(breakdown) = eval_a9 else {
        panic!("expected bounded evaluation for a=9");
    };
    assert_eq!(breakdown.direction, ExtremumDirection::Min);
    assert_eq!(breakdown.split_depth, 1);
    assert_eq!(breakdown.fixed_cost, 314);
    assert_eq!(breakdown.free_axis_bounds, vec![(1, -66), (2, 0)]);
    assert_eq!(breakdown.total_bound, 248);

    let (exact_min_a9, _, completion_count) =
        naive_prefix_extrema(descriptor.extents(), &[3], &|_| true, &naive_score).expect("non-empty suffix");
    assert_eq!(completion_count, 6);
    assert_eq!(exact_min_a9, 260);
    assert!(breakdown.total_bound <= exact_min_a9);

    // Exhaustively verify all split depths 0..=3 and every prefix for both Min and Max.
    let expected_row_extrema_cells = [11u64, 3, 0, 0];
    for split_depth in 0..=3 {
        let min_tbl = build_prefix_bound_table(
            &layout,
            &cells,
            &proof,
            &safety,
            &descriptor,
            split_depth,
            ExtremumDirection::Min,
        )
        .expect("min bound table");
        let max_tbl = build_prefix_bound_table(
            &layout,
            &cells,
            &proof,
            &safety,
            &descriptor,
            split_depth,
            ExtremumDirection::Max,
        )
        .expect("max bound table");

        assert_eq!(min_tbl.row_extrema_cell_count(), expected_row_extrema_cells[split_depth]);
        assert_eq!(max_tbl.row_extrema_cell_count(), expected_row_extrema_cells[split_depth]);

        for prefix in enumerate_prefixes(descriptor.extents(), split_depth) {
            let (exact_min, exact_max, _) =
                naive_prefix_extrema(descriptor.extents(), &prefix, &|_| true, &naive_score).expect("completions");
            let PrefixBoundEvaluation::Bounded(lo) = min_tbl.evaluate_prefix_bound(&prefix).expect("min eval") else {
                panic!("expected bounded min");
            };
            let PrefixBoundEvaluation::Bounded(hi) = max_tbl.evaluate_prefix_bound(&prefix).expect("max eval") else {
                panic!("expected bounded max");
            };
            assert!(
                lo.total_bound <= exact_min,
                "split={split_depth} prefix={prefix:?}: lower {} > exact_min {exact_min}",
                lo.total_bound
            );
            assert!(
                hi.total_bound >= exact_max,
                "split={split_depth} prefix={prefix:?}: upper {} < exact_max {exact_max}",
                hi.total_bound
            );
            if split_depth == 3 {
                assert!(lo.free_axis_bounds.is_empty());
                assert!(hi.free_axis_bounds.is_empty());
                assert_eq!(lo.total_bound, exact_min);
                assert_eq!(hi.total_bound, exact_max);
            }
        }
    }
}

#[test]
fn space_opt_4_2_fully_fixed_zero_length_free_axis_and_missing_pairs() {
    let mut fx = SpaceTestFixture::new();

    // 1) Missing unary axis (axis 1 has no unary term) and missing pair (0, 2) on rank 3.
    let space_def = DefId(USER_DEF_ID_BASE + 30);
    let (space_ty, point_ty, descriptor) = fx.register_space(
        space_def,
        vec![
            (
                DefId(USER_DEF_ID_BASE + 31),
                Symbol(31),
                SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(-2), SpaceAxisValue::Int(3)]),
                2,
            ),
            (
                DefId(USER_DEF_ID_BASE + 32),
                Symbol(32),
                SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(1), SpaceAxisValue::Int(-4), SpaceAxisValue::Int(5)]),
                3,
            ),
            (
                DefId(USER_DEF_ID_BASE + 33),
                Symbol(33),
                SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(2), SpaceAxisValue::Int(-1)]),
                2,
            ),
        ],
        SpacePredicateExpr::bool(true),
    );

    let point_def = DefId(300);
    let binding = (point_def, Symbol(300));
    let source = fx.path(space_def, space_ty);
    let shell = fx.reduction_shell(HirReductionOp::Min, &source, fx.int_ty);

    let x0 = fx.point_field(point_def, point_ty, Symbol(31));
    let x1 = fx.point_field(point_def, point_ty, Symbol(32));
    let x2 = fx.point_field(point_def, point_ty, Symbol(33));
    // score = 10 + (x0^2 - 3*x0) + (2*x2^2) + (-5*x0*x1) + (4*x1*x2)
    // Notice U_1 == 0 and V_{0,2} == 0!
    let term_x0 = fx.bin(
        HirBinOp::Sub,
        fx.bin(HirBinOp::Mul, x0.clone(), x0.clone()),
        fx.bin(HirBinOp::Mul, fx.int_lit(3), x0.clone()),
    );
    let term_x2 = fx.bin(HirBinOp::Mul, fx.int_lit(2), fx.bin(HirBinOp::Mul, x2.clone(), x2.clone()));
    let term_01 = fx.bin(
        HirBinOp::Sub,
        fx.int_lit(0),
        fx.bin(HirBinOp::Mul, fx.int_lit(5), fx.bin(HirBinOp::Mul, x0, x1.clone())),
    );
    let term_12 = fx.bin(HirBinOp::Mul, fx.int_lit(4), fx.bin(HirBinOp::Mul, x1, x2));
    let expr = fx.bin(
        HirBinOp::Add,
        fx.bin(HirBinOp::Add, fx.int_lit(10), term_x0),
        fx.bin(HirBinOp::Add, term_x2, fx.bin(HirBinOp::Add, term_01, term_12)),
    );
    let body = HirBlock::simple(vec![fx.return_stmt(expr)], None, Span::default());
    let red = ReductionExpr {
        op: HirReductionOp::Min,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&body),
        identity: None,
        conversion: None,
        expr: &shell,
    };

    let (_, safety, normalized, proof, layout, cells) = analyze_and_prepare(&fx, red, &descriptor);
    assert!(!layout.unary.contains_key(&1));
    assert!(!layout.pairs.contains_key(&(0, 2)));
    assert_eq!(normalized.present_unary_axes(), vec![0, 2]);
    assert_eq!(normalized.present_pairs(), vec![(0, 1), (1, 2)]);

    let x0_vals = [-2i128, 3];
    let x1_vals = [1i128, -4, 5];
    let x2_vals = [2i128, -1];
    let naive_missing = |idx: &[u64]| -> i128 {
        let a = x0_vals[idx[0] as usize];
        let b = x1_vals[idx[1] as usize];
        let c = x2_vals[idx[2] as usize];
        10 + (a * a - 3 * a) + (2 * c * c) - 5 * a * b + 4 * b * c
    };

    for split_depth in 0..=3 {
        let min_tbl = build_prefix_bound_table(
            &layout,
            &cells,
            &proof,
            &safety,
            &descriptor,
            split_depth,
            ExtremumDirection::Min,
        )
        .expect("missing-factor min table");
        let max_tbl = build_prefix_bound_table(
            &layout,
            &cells,
            &proof,
            &safety,
            &descriptor,
            split_depth,
            ExtremumDirection::Max,
        )
        .expect("missing-factor max table");

        for prefix in enumerate_prefixes(descriptor.extents(), split_depth) {
            let (exact_min, exact_max, _) =
                naive_prefix_extrema(descriptor.extents(), &prefix, &|_| true, &naive_missing).expect("completions");
            let PrefixBoundEvaluation::Bounded(lo) = min_tbl.evaluate_prefix_bound(&prefix).expect("min") else {
                panic!("expected bounded min");
            };
            let PrefixBoundEvaluation::Bounded(hi) = max_tbl.evaluate_prefix_bound(&prefix).expect("max") else {
                panic!("expected bounded max");
            };
            assert!(lo.total_bound <= exact_min);
            assert!(hi.total_bound >= exact_max);
            if split_depth == 3 {
                assert!(lo.free_axis_bounds.is_empty());
                assert!(hi.free_axis_bounds.is_empty());
                assert_eq!(lo.fixed_cost, exact_min);
                assert_eq!(lo.total_bound, exact_min);
                assert_eq!(hi.fixed_cost, exact_max);
                assert_eq!(hi.total_bound, exact_max);
            }
        }
    }

    // 2) Zero-length free axis: extents = [3, 0, 2], split_depth = 1 -> EmptySuffix.
    let empty_space_def = DefId(USER_DEF_ID_BASE + 40);
    let (_, _, empty_desc) = fx.register_space(
        empty_space_def,
        vec![
            (
                DefId(USER_DEF_ID_BASE + 41),
                Symbol(41),
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(2),
                    inclusive: true,
                    step: 1,
                },
                3,
            ),
            (
                DefId(USER_DEF_ID_BASE + 42),
                Symbol(42),
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(5),
                    end: SpaceAxisValue::Int(5),
                    inclusive: false,
                    step: 1,
                },
                0,
            ),
            (
                DefId(USER_DEF_ID_BASE + 43),
                Symbol(43),
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(1),
                    inclusive: true,
                    step: 1,
                },
                2,
            ),
        ],
        SpacePredicateExpr::bool(true),
    );
    assert_eq!(empty_desc.extents(), &[3, 0, 2]);
    let empty_layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![3, 0, 2],
        present_unary_axes: vec![0, 1, 2],
        present_pairs: vec![(0, 1), (0, 2), (1, 2)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("empty axis layout");
    let empty_cells = vec![0i128; empty_layout.logical_cell_count as usize];
    let empty_proof = synthetic_proof(
        ExactIntRange::singleton(0),
        BTreeMap::from([
            (0, ExactIntRange::singleton(0)),
            (1, ExactIntRange::singleton(0)),
            (2, ExactIntRange::singleton(0)),
        ]),
        BTreeMap::from([
            ((0, 1), ExactIntRange::singleton(0)),
            ((0, 2), ExactIntRange::singleton(0)),
            ((1, 2), ExactIntRange::singleton(0)),
        ]),
        ProvenIntWidth::I64,
        ProvenIntWidth::I64,
    );
    let empty_safety = simple_safety(ReuseLegality::GuardedByMaskOnly { guarded_exprs: Vec::new() }, true);

    for dir in [ExtremumDirection::Min, ExtremumDirection::Max] {
        let tbl =
            build_prefix_bound_table(&empty_layout, &empty_cells, &empty_proof, &empty_safety, &empty_desc, 1, dir)
                .expect("empty suffix table");
        assert_eq!(tbl.row_extrema_cell_count(), 0);
        assert_eq!(tbl.evaluate_prefix_bound(&[0]), Ok(PrefixBoundEvaluation::EmptySuffix));
        assert_eq!(tbl.evaluate_prefix_bound(&[2]), Ok(PrefixBoundEvaluation::EmptySuffix));
        assert_eq!(
            tbl.evaluate_prefix_bound(&[3]),
            Err(PrefixBoundDecline::IndexError(FactorIndexError::PositionOutOfBounds {
                axis: 0,
                position: 3,
                extent: 3,
            }))
        );
    }

    // 3) Zero-length fixed axis (extents = [0, 3, 2], split_depth = 1 vs 0):
    //    split_depth = 0 returns EmptySuffix; split_depth = 1 rejects any fixed prefix index.
    let fixed_zero_def = DefId(USER_DEF_ID_BASE + 45);
    let (_, _, fixed_zero_desc) = fx.register_space(
        fixed_zero_def,
        vec![
            (
                DefId(USER_DEF_ID_BASE + 46),
                Symbol(46),
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(5),
                    end: SpaceAxisValue::Int(5),
                    inclusive: false,
                    step: 1,
                },
                0,
            ),
            (
                DefId(USER_DEF_ID_BASE + 47),
                Symbol(47),
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(2),
                    inclusive: true,
                    step: 1,
                },
                3,
            ),
            (
                DefId(USER_DEF_ID_BASE + 48),
                Symbol(48),
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(1),
                    inclusive: true,
                    step: 1,
                },
                2,
            ),
        ],
        SpacePredicateExpr::bool(true),
    );
    let fixed_zero_layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![0, 3, 2],
        present_unary_axes: vec![0, 1, 2],
        present_pairs: vec![(0, 1), (0, 2), (1, 2)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("fixed zero layout");
    let fixed_zero_cells = vec![0i128; fixed_zero_layout.logical_cell_count as usize];
    let fz_d0 = build_prefix_bound_table(
        &fixed_zero_layout,
        &fixed_zero_cells,
        &empty_proof,
        &empty_safety,
        &fixed_zero_desc,
        0,
        ExtremumDirection::Min,
    )
    .expect("fixed zero split 0");
    assert_eq!(fz_d0.evaluate_prefix_bound(&[]), Ok(PrefixBoundEvaluation::EmptySuffix));
    let fz_d1 = build_prefix_bound_table(
        &fixed_zero_layout,
        &fixed_zero_cells,
        &empty_proof,
        &empty_safety,
        &fixed_zero_desc,
        1,
        ExtremumDirection::Min,
    )
    .expect("fixed zero split 1");
    assert_eq!(
        fz_d1.evaluate_prefix_bound(&[0]),
        Err(PrefixBoundDecline::IndexError(FactorIndexError::PositionOutOfBounds {
            axis: 0,
            position: 0,
            extent: 0,
        }))
    );
}

#[test]
fn space_opt_4_2_negative_pairs_asymmetric_extents_signed_min_and_safety_declines() {
    let mut fx = SpaceTestFixture::new();

    // 1) Asymmetric extents [2, 5, 3, 4] with negative unaries, negative pairs, mixed signs.
    let asym_space = DefId(USER_DEF_ID_BASE + 50);
    let (_, _, asym_desc) = fx.register_space(
        asym_space,
        vec![
            (
                DefId(USER_DEF_ID_BASE + 51),
                Symbol(51),
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(1),
                    inclusive: true,
                    step: 1,
                },
                2,
            ),
            (
                DefId(USER_DEF_ID_BASE + 52),
                Symbol(52),
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(4),
                    inclusive: true,
                    step: 1,
                },
                5,
            ),
            (
                DefId(USER_DEF_ID_BASE + 53),
                Symbol(53),
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(2),
                    inclusive: true,
                    step: 1,
                },
                3,
            ),
            (
                DefId(USER_DEF_ID_BASE + 54),
                Symbol(54),
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(3),
                    inclusive: true,
                    step: 1,
                },
                4,
            ),
        ],
        SpacePredicateExpr::bool(true),
    );
    let asym_layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![2, 5, 3, 4],
        present_unary_axes: vec![0, 1, 2, 3],
        present_pairs: vec![(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("asymmetric layout");

    let mut asym_cells = vec![0i128; asym_layout.logical_cell_count as usize];
    let constant_val = -19i128;
    asym_cells[asym_layout.constant.offset_cells as usize] = constant_val;
    let unary_tables: [Vec<i128>; 4] = [
        vec![-12, 7],
        vec![4, -15, 9, -20, 3],
        vec![-8, 11, -30],
        vec![5, -14, 18, -6],
    ];
    for (axis, vals) in unary_tables.iter().enumerate() {
        for (pos, &val) in vals.iter().enumerate() {
            let idx = asym_layout
                .unary_cell_index(axis, pos as u64)
                .expect("unary");
            asym_cells[idx as usize] = val;
        }
    }

    let pair_val = |left: usize, x: usize, right: usize, y: usize| -> i128 {
        match (left, right) {
            (0, 1) => -((x as i128 + 1) * (y as i128 - 2) * 7),
            (0, 2) => (if x == 0 { -5 } else { 9 }) * (y as i128 - 1),
            (0, 3) => -11 * (x as i128) + 4 * (y as i128) - 6,
            (1, 2) => -3 * ((x as i128) - 2) * ((y as i128) + 1) - 8,
            (1, 3) => ((x as i128) * 5 - 13) * ((y as i128) - 2),
            (2, 3) => -((x as i128 + 2) * (y as i128 + 1)) + 3,
            _ => unreachable!(),
        }
    };
    let mut asym_unary_ranges = BTreeMap::new();
    for (axis, vals) in unary_tables.iter().enumerate() {
        let lo = *vals.iter().min().expect("nonempty");
        let hi = *vals.iter().max().expect("nonempty");
        asym_unary_ranges.insert(axis, ExactIntRange { lo, hi });
    }
    let mut asym_pair_ranges = BTreeMap::new();
    for &(left, right) in asym_layout.pairs.keys() {
        let mut lo = i128::MAX;
        let mut hi = i128::MIN;
        for x in 0..(asym_layout.extents[left] as usize) {
            for y in 0..(asym_layout.extents[right] as usize) {
                let v = pair_val(left, x, right, y);
                lo = lo.min(v);
                hi = hi.max(v);
                let idx = asym_layout
                    .pair_cell_index(left, x as u64, right, y as u64)
                    .expect("pair");
                asym_cells[idx as usize] = v;
            }
        }
        asym_pair_ranges.insert((left, right), ExactIntRange { lo, hi });
    }
    let asym_proof = synthetic_proof(
        ExactIntRange::singleton(constant_val),
        asym_unary_ranges,
        asym_pair_ranges,
        ProvenIntWidth::I64,
        ProvenIntWidth::I64,
    );
    let asym_safety = simple_safety(ReuseLegality::SpeculatableUnconditionally, false);

    let naive_asym = |idx: &[u64]| -> i128 {
        let mut total = constant_val;
        for axis in 0..4 {
            total += unary_tables[axis][idx[axis] as usize];
        }
        for left in 0..4 {
            for right in (left + 1)..4 {
                total += pair_val(left, idx[left] as usize, right, idx[right] as usize);
            }
        }
        total
    };

    for split_depth in 0..=4 {
        let min_tbl = build_prefix_bound_table(
            &asym_layout,
            &asym_cells,
            &asym_proof,
            &asym_safety,
            &asym_desc,
            split_depth,
            ExtremumDirection::Min,
        )
        .expect("asym min");
        let max_tbl = build_prefix_bound_table(
            &asym_layout,
            &asym_cells,
            &asym_proof,
            &asym_safety,
            &asym_desc,
            split_depth,
            ExtremumDirection::Max,
        )
        .expect("asym max");
        for prefix in enumerate_prefixes(asym_desc.extents(), split_depth) {
            let (exact_min, exact_max, _) =
                naive_prefix_extrema(asym_desc.extents(), &prefix, &|_| true, &naive_asym).expect("completions");
            let PrefixBoundEvaluation::Bounded(lo) = min_tbl.evaluate_prefix_bound(&prefix).expect("min eval") else {
                panic!("expected bounded min");
            };
            let PrefixBoundEvaluation::Bounded(hi) = max_tbl.evaluate_prefix_bound(&prefix).expect("max eval") else {
                panic!("expected bounded max");
            };
            assert!(lo.total_bound <= exact_min);
            assert!(hi.total_bound >= exact_max);
        }
    }

    // 2) Extreme signed minimum (i64::MIN and i128::MIN) in Max direction succeeds without negation overflow.
    let smin_space = DefId(USER_DEF_ID_BASE + 60);
    let (_, _, smin_desc) = fx.register_space(
        smin_space,
        vec![
            (
                DefId(USER_DEF_ID_BASE + 61),
                Symbol(61),
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(1),
                    inclusive: true,
                    step: 1,
                },
                2,
            ),
            (
                DefId(USER_DEF_ID_BASE + 62),
                Symbol(62),
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(1),
                    inclusive: true,
                    step: 1,
                },
                2,
            ),
        ],
        SpacePredicateExpr::bool(true),
    );
    let smin_layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![2, 2],
        present_unary_axes: Vec::new(),
        present_pairs: vec![(0, 1)],
        config: FactorLayoutConfig::host_i128(4096),
    })
    .expect("smin layout");
    let smin_i64 = i128::from(i64::MIN);
    let smin_cells = vec![0i128, smin_i64, smin_i64 + 1, smin_i64 + 2, smin_i64];
    let smin_proof = synthetic_proof(
        ExactIntRange::singleton(0),
        BTreeMap::new(),
        BTreeMap::from([((0, 1), ExactIntRange { lo: smin_i64, hi: smin_i64 + 2 })]),
        ProvenIntWidth::I64,
        ProvenIntWidth::I64,
    );
    let smin_max_tbl = build_prefix_bound_table(
        &smin_layout,
        &smin_cells,
        &smin_proof,
        &asym_safety,
        &smin_desc,
        0,
        ExtremumDirection::Max,
    )
    .expect("i64::MIN Max bound must succeed without negation overflow");
    assert_eq!(
        smin_max_tbl
            .pair_row_extrema(0, 1)
            .expect("row extrema")
            .row_extrema,
        vec![smin_i64 + 1, smin_i64 + 2]
    );
    let PrefixBoundEvaluation::Bounded(smin_eval) = smin_max_tbl.evaluate_prefix_bound(&[]).expect("eval") else {
        panic!("expected bounded");
    };
    assert_eq!(smin_eval.total_bound, smin_i64 + 2);

    let smin_128_cells = vec![0i128, i128::MIN, i128::MIN + 1, i128::MIN, i128::MIN];
    let smin_128_proof = synthetic_proof(
        ExactIntRange::singleton(0),
        BTreeMap::new(),
        BTreeMap::from([((0, 1), ExactIntRange { lo: i128::MIN, hi: i128::MIN + 1 })]),
        ProvenIntWidth::I128,
        ProvenIntWidth::I128,
    );
    let smin_128_tbl = build_prefix_bound_table(
        &smin_layout,
        &smin_128_cells,
        &smin_128_proof,
        &asym_safety,
        &smin_desc,
        0,
        ExtremumDirection::Max,
    )
    .expect("i128::MIN Max bound must succeed without negation overflow");
    let PrefixBoundEvaluation::Bounded(smin_128_eval) = smin_128_tbl.evaluate_prefix_bound(&[]).expect("eval") else {
        panic!("expected bounded");
    };
    assert_eq!(smin_128_eval.total_bound, i128::MIN + 1);

    // 3) Unsafe accumulator width (I64 where inconsistent independent choices push relaxed
    //    intermediate sum past i64::MAX / below i64::MIN) is rejected statically and at runtime.
    let half_max = i128::from(i64::MAX) / 2 + 100;
    let half_min = i128::from(i64::MIN) / 2 - 100;
    let unsafe_layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![2, 2],
        present_unary_axes: vec![0],
        present_pairs: vec![(0, 1)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("unsafe layout");
    let unsafe_proof_inconsistent = synthetic_proof(
        ExactIntRange::singleton(0),
        BTreeMap::from([(0, ExactIntRange { lo: 0, hi: half_max })]),
        BTreeMap::from([((0, 1), ExactIntRange { lo: -half_max, hi: half_max })]),
        ProvenIntWidth::I64,
        ProvenIntWidth::I64,
    );
    let static_err = plan_prefix_bounds(
        &smin_desc,
        &unsafe_layout,
        &unsafe_proof_inconsistent,
        &asym_safety,
        0,
        ExtremumDirection::Min,
    )
    .expect_err("inconsistent relaxed sum exceeding i64::MAX must be declined");
    assert!(matches!(
        static_err,
        PrefixBoundDecline::AccumulatorRangeExceeded {
            accumulator_width: ProvenIntWidth::I64,
            required_range: Some(r),
        } if r.hi > i128::from(i64::MAX)
    ));

    // Also test negative overflow below i64::MIN under I64 accumulator width.
    let unsafe_proof_neg = synthetic_proof(
        ExactIntRange::singleton(0),
        BTreeMap::from([(0, ExactIntRange { lo: half_min, hi: 0 })]),
        BTreeMap::from([((0, 1), ExactIntRange { lo: half_min, hi: 0 })]),
        ProvenIntWidth::I64,
        ProvenIntWidth::I64,
    );
    let neg_err = plan_prefix_bounds(
        &smin_desc,
        &unsafe_layout,
        &unsafe_proof_neg,
        &asym_safety,
        0,
        ExtremumDirection::Min,
    )
    .expect_err("inconsistent relaxed sum below i64::MIN must be declined");
    assert!(matches!(
        neg_err,
        PrefixBoundDecline::AccumulatorRangeExceeded {
            accumulator_width: ProvenIntWidth::I64,
            required_range: Some(r),
        } if r.lo < i128::from(i64::MIN)
    ));

    // Also verify runtime AccumulatorOverflow if cells exceed I64 sum despite understated proof.
    let understated_proof = synthetic_proof(
        ExactIntRange::singleton(0),
        BTreeMap::from([(0, ExactIntRange::singleton(0))]),
        BTreeMap::from([((0, 1), ExactIntRange::singleton(0))]),
        ProvenIntWidth::I64,
        ProvenIntWidth::I64,
    );
    let overflow_cells = vec![
        0i128,
        i128::from(i64::MAX),
        i128::from(i64::MAX),
        i128::from(i64::MAX),
        i128::from(i64::MAX),
        i128::from(i64::MAX),
        i128::from(i64::MAX),
    ];
    let overflow_tbl = build_prefix_bound_table(
        &unsafe_layout,
        &overflow_cells,
        &understated_proof,
        &asym_safety,
        &smin_desc,
        0,
        ExtremumDirection::Max,
    )
    .expect("understated static proof builds table");
    assert_eq!(
        overflow_tbl.evaluate_prefix_bound(&[]),
        Err(PrefixBoundDecline::AccumulatorOverflow)
    );

    // Confirm I128 accumulator admits the exact same inconsistent-minimizer proof cleanly.
    let widened_proof = IntegerRangeProof { accumulator_width: ProvenIntWidth::I128, ..unsafe_proof_inconsistent };
    let widened_plan = plan_prefix_bounds(
        &smin_desc,
        &unsafe_layout,
        &widened_proof,
        &asym_safety,
        0,
        ExtremumDirection::Min,
    )
    .expect("widening inconsistent proof to I128 must succeed");
    assert!(widened_plan.authorizes(ExecutionTargetContract::HostExact));
    assert!(widened_plan.range_summary.overall_intermediate_hull.lo <= 0);

    // 4) Constrained space with holes: GuardedByMaskOnly / Declined -> MaskedReadRequiresGuard;
    //    SpeculatableUnconditionally -> admitted and encloses every surviving legal completion.
    let axis_eq = |axis: u32, val: i128| SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Eq,
        lhs: Box::new(SpacePredicateExpr::Axis(axis)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(val))),
    };
    let hole_pred = SpacePredicateExpr::not(SpacePredicateExpr::conjunction([axis_eq(0, 0), axis_eq(1, 3)]));
    let hole_space = DefId(USER_DEF_ID_BASE + 70);
    let (hole_space_ty, hole_point_ty, hole_desc) = fx.register_space(
        hole_space,
        vec![
            (
                DefId(USER_DEF_ID_BASE + 71),
                Symbol(71),
                SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(2)]),
                2,
            ),
            (
                DefId(USER_DEF_ID_BASE + 72),
                Symbol(72),
                SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(3)]),
                2,
            ),
            (
                DefId(USER_DEF_ID_BASE + 73),
                Symbol(73),
                SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(2)]),
                2,
            ),
        ],
        hole_pred,
    );
    assert!(hole_desc.requires_membership_guard());

    let hp_def = DefId(700);
    let h_binding = (hp_def, Symbol(700));
    let h_source = fx.path(hole_space, hole_space_ty);
    let h_shell = fx.reduction_shell(HirReductionOp::Min, &h_source, fx.int_ty);
    let ha = fx.point_field(hp_def, hole_point_ty, Symbol(71));
    let hb = fx.point_field(hp_def, hole_point_ty, Symbol(72));
    let hc = fx.point_field(hp_def, hole_point_ty, Symbol(73));
    let h_sum = fx.bin(
        HirBinOp::Sub,
        fx.bin(HirBinOp::Add, fx.bin(HirBinOp::Add, ha, hb), hc),
        fx.int_lit(3),
    );
    let h_sq = fx.bin(HirBinOp::Mul, h_sum.clone(), h_sum);
    let h_body = HirBlock::simple(vec![fx.return_stmt(h_sq)], None, Span::default());
    let h_red = ReductionExpr {
        op: HirReductionOp::Min,
        source: &h_source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&h_binding),
        filter: None,
        body: Some(&h_body),
        identity: None,
        conversion: None,
        expr: &h_shell,
    };

    let (_, total_hole_safety, _, hole_proof, hole_layout, hole_cells) = analyze_and_prepare(&fx, h_red, &hole_desc);
    assert!(total_hole_safety.can_speculate_unconditionally());

    let masked_only_safety =
        simple_safety(ReuseLegality::GuardedByMaskOnly { guarded_exprs: vec![fx.alloc_id()] }, false);
    assert_eq!(
        build_prefix_bound_table(
            &hole_layout,
            &hole_cells,
            &hole_proof,
            &masked_only_safety,
            &hole_desc,
            1,
            ExtremumDirection::Min,
        ),
        Err(PrefixBoundDecline::MaskedReadRequiresGuard)
    );

    let declined_safety = simple_safety(
        ReuseLegality::Declined { failing_expr: None, reason: SafetyDeclineReason::PotentialDivisionOrModByZero },
        false,
    );
    assert_eq!(
        plan_prefix_bounds(
            &hole_desc,
            &hole_layout,
            &hole_proof,
            &declined_safety,
            1,
            ExtremumDirection::Min,
        ),
        Err(PrefixBoundDecline::MaskedReadRequiresGuard)
    );
    assert_eq!(
        plan_prefix_bounds(
            &asym_desc,
            &asym_layout,
            &asym_proof,
            &declined_safety,
            1,
            ExtremumDirection::Min,
        ),
        Err(PrefixBoundDecline::SafetyNotAdmitted(
            SafetyDeclineReason::PotentialDivisionOrModByZero
        ))
    );

    // SpeculatableUnconditionally on the constrained space with holes IS admitted and encloses all
    // surviving legal completions for every split depth and prefix.
    let ha_vals = [0i128, 2];
    let hb_vals = [0i128, 3];
    let hc_vals = [0i128, 2];
    let is_legal_hole = |idx: &[u64]| -> bool { !(idx[0] == 0 && idx[1] == 1) };
    let hole_score = |idx: &[u64]| -> i128 {
        let s = ha_vals[idx[0] as usize] + hb_vals[idx[1] as usize] + hc_vals[idx[2] as usize] - 3;
        s * s
    };

    for split_depth in 0..=3 {
        let min_tbl = build_prefix_bound_table(
            &hole_layout,
            &hole_cells,
            &hole_proof,
            &total_hole_safety,
            &hole_desc,
            split_depth,
            ExtremumDirection::Min,
        )
        .expect("total read on hole space admitted");
        let max_tbl = build_prefix_bound_table(
            &hole_layout,
            &hole_cells,
            &hole_proof,
            &total_hole_safety,
            &hole_desc,
            split_depth,
            ExtremumDirection::Max,
        )
        .expect("total read on hole space admitted");

        for prefix in enumerate_prefixes(hole_desc.extents(), split_depth) {
            if let Some((exact_min, exact_max, _)) =
                naive_prefix_extrema(hole_desc.extents(), &prefix, &is_legal_hole, &hole_score)
            {
                let PrefixBoundEvaluation::Bounded(lo) = min_tbl.evaluate_prefix_bound(&prefix).expect("min") else {
                    panic!("expected bounded");
                };
                let PrefixBoundEvaluation::Bounded(hi) = max_tbl.evaluate_prefix_bound(&prefix).expect("max") else {
                    panic!("expected bounded");
                };
                assert!(lo.total_bound <= exact_min);
                assert!(hi.total_bound >= exact_max);
            }
        }
    }
}

#[test]
fn space_opt_4_2_proof_contract_layout_and_edge_declines() {
    let mut fx = SpaceTestFixture::new();
    let space_def = DefId(USER_DEF_ID_BASE + 80);
    let (_, _, desc) = fx.register_space(
        space_def,
        vec![
            (
                DefId(USER_DEF_ID_BASE + 81),
                Symbol(81),
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(1),
                    inclusive: true,
                    step: 1,
                },
                2,
            ),
            (
                DefId(USER_DEF_ID_BASE + 82),
                Symbol(82),
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(2),
                    inclusive: true,
                    step: 1,
                },
                3,
            ),
        ],
        SpacePredicateExpr::bool(true),
    );
    let layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![2, 3],
        present_unary_axes: vec![0],
        present_pairs: vec![(0, 1)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("layout");
    let base_proof = synthetic_proof(
        ExactIntRange::singleton(5),
        BTreeMap::from([(0, ExactIntRange { lo: 1, hi: 4 })]),
        BTreeMap::from([((0, 1), ExactIntRange { lo: 2, hi: 8 })]),
        ProvenIntWidth::I64,
        ProvenIntWidth::I64,
    );
    let safety = simple_safety(ReuseLegality::SpeculatableUnconditionally, false);
    let cells = vec![5i128, 1, 4, 2, 3, 4, 5, 6, 8];

    // 1) Dynamic preflight proofs must fail closed.
    let preflight_proof = IntegerRangeProof {
        preflight: Some(DynamicPreflightGuard { row_extent: 2, input_guards: Vec::new() }),
        ..base_proof.clone()
    };
    assert_eq!(
        prove_prefix_bound_ranges(&layout, &preflight_proof, 0),
        Err(PrefixBoundDecline::DynamicPreflightNotSupported)
    );
    assert_eq!(
        plan_prefix_bounds(&desc, &layout, &preflight_proof, &safety, 0, ExtremumDirection::Min),
        Err(PrefixBoundDecline::DynamicPreflightNotSupported)
    );

    // 2) Target authorization, original_store_proven_equivalent, width compatibility, and cell bytes.
    let host_plan =
        plan_prefix_bounds(&desc, &layout, &base_proof, &safety, 0, ExtremumDirection::Min).expect("host plan");
    assert!(host_plan.authorizes(ExecutionTargetContract::HostExact));
    assert!(!host_plan.authorizes(ExecutionTargetContract::DeviceFinite { max_accumulator_bits: 64 }));
    let host_tbl = host_plan.build_table(&cells).expect("host table");
    assert!(host_tbl.authorizes(ExecutionTargetContract::HostExact));
    assert!(!host_tbl.authorizes(ExecutionTargetContract::DeviceFinite { max_accumulator_bits: 64 }));

    let dev64_contract = ExecutionTargetContract::DeviceFinite { max_accumulator_bits: 64 };
    let dev64_proof = IntegerRangeProof { authorized_target: dev64_contract, ..base_proof.clone() };
    let dev_plan =
        plan_prefix_bounds(&desc, &layout, &dev64_proof, &safety, 0, ExtremumDirection::Min).expect("dev64 plan");
    assert!(dev_plan.authorizes(dev64_contract));
    assert!(!dev_plan.authorizes(ExecutionTargetContract::HostExact));

    let dev64_i128 = IntegerRangeProof {
        authorized_target: dev64_contract,
        accumulator_width: ProvenIntWidth::I128,
        ..base_proof.clone()
    };
    assert_eq!(
        prove_prefix_bound_ranges(&layout, &dev64_i128, 0),
        Err(PrefixBoundDecline::TargetWidthNotAuthorized { target: dev64_contract, width: ProvenIntWidth::I128 })
    );

    let dev32_contract = ExecutionTargetContract::DeviceFinite { max_accumulator_bits: 32 };
    let dev32_i64 = IntegerRangeProof { authorized_target: dev32_contract, ..base_proof.clone() };
    assert_eq!(
        prove_prefix_bound_ranges(&layout, &dev32_i64, 0),
        Err(PrefixBoundDecline::TargetWidthNotAuthorized { target: dev32_contract, width: ProvenIntWidth::I64 })
    );

    let unproven_store = IntegerRangeProof { original_store_proven_equivalent: false, ..base_proof.clone() };
    assert_eq!(
        prove_prefix_bound_ranges(&layout, &unproven_store, 0),
        Err(PrefixBoundDecline::UnprovenOriginalStoreEquivalence)
    );

    let inverted_widths = IntegerRangeProof {
        table_cell_width: ProvenIntWidth::I128,
        accumulator_width: ProvenIntWidth::I64,
        ..base_proof.clone()
    };
    assert_eq!(
        prove_prefix_bound_ranges(&layout, &inverted_widths, 0),
        Err(PrefixBoundDecline::IncompatibleWidths {
            table_cell_width: ProvenIntWidth::I128,
            accumulator_width: ProvenIntWidth::I64,
        })
    );

    let i128_proof = IntegerRangeProof {
        table_cell_width: ProvenIntWidth::I128,
        accumulator_width: ProvenIntWidth::I128,
        ..base_proof.clone()
    };
    assert_eq!(
        prove_prefix_bound_ranges(&layout, &i128_proof, 0),
        Err(PrefixBoundDecline::CellSizeTooSmall { cell_size_bytes: 8, required_bytes: 16 })
    );

    // 3) Unconstrained non-empty descriptor with SpeculatableUnconditionally && domain_empty == true declines.
    let empty_flag_safety = simple_safety(ReuseLegality::SpeculatableUnconditionally, true);
    assert_eq!(
        plan_prefix_bounds(&desc, &layout, &base_proof, &empty_flag_safety, 0, ExtremumDirection::Min),
        Err(PrefixBoundDecline::SafetyNotAdmitted(
            SafetyDeclineReason::UnsupportedExpression
        ))
    );

    // 4) Layout vs proof.ranges mismatches and inverted ranges fail closed.
    let mut extra_unary_proof = base_proof.clone();
    extra_unary_proof
        .ranges
        .unary_ranges
        .insert(1, ExactIntRange { lo: 1, hi: 2 });
    assert_eq!(
        prove_prefix_bound_ranges(&layout, &extra_unary_proof, 0),
        Err(PrefixBoundDecline::FactorProofLayoutMismatch)
    );

    let mut extra_zero_unary_proof = base_proof.clone();
    extra_zero_unary_proof
        .ranges
        .unary_ranges
        .insert(1, ExactIntRange::singleton(0));
    assert!(prove_prefix_bound_ranges(&layout, &extra_zero_unary_proof, 0).is_ok());

    let mut transposed_pair_proof = base_proof.clone();
    transposed_pair_proof
        .ranges
        .pair_ranges
        .insert((1, 0), ExactIntRange { lo: 1, hi: 2 });
    assert_eq!(
        prove_prefix_bound_ranges(&layout, &transposed_pair_proof, 0),
        Err(PrefixBoundDecline::FactorProofLayoutMismatch)
    );

    let mut inverted_const_proof = base_proof.clone();
    inverted_const_proof.ranges.constant_range = ExactIntRange { lo: 10, hi: 5 };
    assert_eq!(
        prove_prefix_bound_ranges(&layout, &inverted_const_proof, 0),
        Err(PrefixBoundDecline::InvalidProofRange)
    );

    let mut inverted_unary_proof = base_proof.clone();
    inverted_unary_proof
        .ranges
        .unary_ranges
        .insert(0, ExactIntRange { lo: 4, hi: 1 });
    assert_eq!(
        prove_prefix_bound_ranges(&layout, &inverted_unary_proof, 0),
        Err(PrefixBoundDecline::InvalidProofRange)
    );

    // Missing unary axis 1 still records 0 in overall_intermediate_hull when other terms are positive.
    let summary = prove_prefix_bound_ranges(&layout, &base_proof, 0).expect("summary");
    assert_eq!(summary.overall_intermediate_hull.lo, 0);

    // 5) Input validation declines: split_depth, extent mismatch, prefix length, cell count/width.
    assert_eq!(
        plan_prefix_bounds(&desc, &layout, &base_proof, &safety, 3, ExtremumDirection::Min),
        Err(PrefixBoundDecline::InvalidSplitDepth { split_depth: 3, rank: 2 })
    );

    let wrong_layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![2, 4],
        present_unary_axes: vec![0],
        present_pairs: vec![(0, 1)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("wrong layout");
    assert_eq!(
        plan_prefix_bounds(&desc, &wrong_layout, &base_proof, &safety, 0, ExtremumDirection::Min),
        Err(PrefixBoundDecline::ExtentMismatch { layout_extents: vec![2, 4], descriptor_extents: vec![2, 3] })
    );

    assert_eq!(
        host_tbl.evaluate_prefix_bound(&[0]),
        Err(PrefixBoundDecline::InvalidPrefixLength { expected: 0, actual: 1 })
    );
    assert_eq!(
        host_plan.build_table(&cells[..cells.len() - 1]),
        Err(PrefixBoundDecline::CellCountMismatch { actual_cells: 8, expected_cells: 9 })
    );

    let mut bad_cells = cells;
    bad_cells[1] = i128::from(i64::MAX) + 1;
    assert_eq!(
        host_plan.build_table(&bad_cells),
        Err(PrefixBoundDecline::CellValueOutOfRange {
            cell_index: 1,
            value: i128::from(i64::MAX) + 1,
            expected_width: ProvenIntWidth::I64,
        })
    );
}
