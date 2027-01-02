use super::*;
use crate::lower::FunctionBuilder;
use crate::lower::control::reduction::ReductionExpr;
use crate::lower::control::reduction::space_opt::deps::DependencyBudget;
use crate::lower::control::reduction::space_opt::normalize::NormalizeBudget;
use crate::lower::control::reduction::space_opt::safety::{InputStability, SafetyDeclineReason, SafetyInputFacts};
use crate::lower::space::SpaceLoweringDescriptor;
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirReductionOp, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_types::{
    IndexExpr, IntPolicy, NumericWidth, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec,
    SpacePredicateExpr, SpaceRef, Type, TypeId, TypeTable, USER_DEF_ID_BASE,
};
use std::cell::Cell;

struct RangeProofFixture {
    types: TypeTable,
    int_ty: TypeId,
    i32_ty: TypeId,
    inf_ty: TypeId,
    mod_i64_ty: TypeId,
    sat_i64_ty: TypeId,
    ranged_i32_ty: TypeId,
    float_ty: TypeId,
    next_hir_id: Cell<u32>,
}

impl RangeProofFixture {
    fn new() -> Self {
        let mut types = TypeTable::new();
        let int_ty = types.primitive(Primitive::Int);
        let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
        let inf_ty = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
        let mod_i64_ty = types.intern(Type::ModularWord(NumericWidth::I64));
        let sat_i64_ty = types.intern(Type::SaturatingWord(NumericWidth::I64));
        let ranged_i32_ty = types.ranged_int(IntPolicy::Trapping, NumericWidth::I32, 0, 10);
        let float_ty = types.primitive(Primitive::Float);
        Self {
            types,
            int_ty,
            i32_ty,
            inf_ty,
            mod_i64_ty,
            sat_i64_ty,
            ranged_i32_ty,
            float_ty,
            next_hir_id: Cell::new(9000),
        }
    }

    fn hir_id(&self) -> HirId {
        let id = self.next_hir_id.get();
        self.next_hir_id.set(id + 1);
        HirId(id)
    }

    fn expr(&self, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
        HirExpression { id: self.hir_id(), kind, ty, span: Span::default() }
    }

    fn path(&self, def_id: DefId, ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Path(def_id), Some(ty))
    }

    fn int_lit(&self, value: u64, ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Literal(HirLiteral::Int(value)), Some(ty))
    }

    fn point_field(&self, point_def: DefId, field_sym: Symbol, point_ty: TypeId, field_ty: TypeId) -> HirExpression {
        let point = self.path(point_def, point_ty);
        self.expr(HirExpressionKind::Field(Box::new(point), field_sym), Some(field_ty))
    }

    fn bin(&self, op: HirBinOp, lhs: HirExpression, rhs: HirExpression, ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)), Some(ty))
    }

    fn return_stmt(&self, value: HirExpression) -> HirStatement {
        HirStatement { id: self.hir_id(), kind: HirStatementKind::Return(Some(value)), span: Span::default() }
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
        axes: Vec<(DefId, Symbol, TypeId, SpaceAxisDomain, u64)>,
    ) -> (TypeId, TypeId, SpaceLoweringDescriptor) {
        let axis_specs = axes
            .into_iter()
            .enumerate()
            .map(|(order, (def_id, name, ty, domain, extent))| SpaceAxisSpec {
                def_id,
                origin: None,
                name,
                order: order as u32,
                ty,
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
            predicate: SpacePredicateExpr::bool(true),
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

fn contains(range: ExactIntRange, v: i128) -> bool {
    range.lo <= v && v <= range.hi
}

#[test]
fn space_opt_2_4_dials_safe_ranges_negative_terms_and_intermediate_peaks() {
    let mut fx = RangeProofFixture::new();
    let space_def = DefId(USER_DEF_ID_BASE + 10);
    let a_def = DefId(USER_DEF_ID_BASE + 11);
    let b_def = DefId(USER_DEF_ID_BASE + 12);
    let c_def = DefId(USER_DEF_ID_BASE + 13);
    let a_sym = Symbol(10);
    let b_sym = Symbol(11);
    let c_sym = Symbol(12);

    let (space_ty, point_ty, descriptor) = fx.register_space(
        space_def,
        vec![
            (
                a_def,
                a_sym,
                fx.int_ty,
                SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(2), SpaceAxisValue::Int(1)]),
                3,
            ),
            (
                b_def,
                b_sym,
                fx.int_ty,
                SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(1), SpaceAxisValue::Int(3)]),
                3,
            ),
            (
                c_def,
                c_sym,
                fx.int_ty,
                SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(2)]),
                2,
            ),
        ],
    );

    let point_def = DefId(100);
    let binding = (point_def, Symbol(100));
    let source = fx.path(space_def, space_ty);
    let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, point_ty);

    let a = fx.point_field(point_def, a_sym, point_ty, fx.int_ty);
    let b = fx.point_field(point_def, b_sym, point_ty, fx.int_ty);
    let c = fx.point_field(point_def, c_sym, point_ty, fx.int_ty);

    // (a + b + c - 4)^2 + (2a - b + 2c - 1)^2
    let u = fx.bin(
        HirBinOp::Sub,
        fx.bin(
            HirBinOp::Add,
            fx.bin(HirBinOp::Add, a.clone(), b.clone(), fx.int_ty),
            c.clone(),
            fx.int_ty,
        ),
        fx.int_lit(4, fx.int_ty),
        fx.int_ty,
    );
    let v = fx.bin(
        HirBinOp::Sub,
        fx.bin(
            HirBinOp::Add,
            fx.bin(
                HirBinOp::Sub,
                fx.bin(HirBinOp::Mul, fx.int_lit(2, fx.int_ty), a, fx.int_ty),
                b,
                fx.int_ty,
            ),
            fx.bin(HirBinOp::Mul, fx.int_lit(2, fx.int_ty), c, fx.int_ty),
            fx.int_ty,
        ),
        fx.int_lit(1, fx.int_ty),
        fx.int_ty,
    );
    let score = fx.bin(
        HirBinOp::Add,
        fx.bin(HirBinOp::Mul, u.clone(), u, fx.int_ty),
        fx.bin(HirBinOp::Mul, v.clone(), v, fx.int_ty),
        fx.int_ty,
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

    let builder = FunctionBuilder::new(&fx.types);
    let candidate = builder.discover_space_extremum_candidate(red).unwrap();
    let deps = builder
        .analyze_space_extremum_dependencies(&candidate, red, DependencyBudget::default())
        .unwrap();
    let safety = builder.analyze_space_extremum_safety(&candidate, red, &deps, &SafetyInputFacts::default());
    let normalized = builder
        .normalize_space_extremum_quadratic(&candidate, red, &safety, NormalizeBudget::default())
        .unwrap();

    let host_contract = ExecutionTargetContract::HostExact;
    let dev_contract = ExecutionTargetContract::DeviceFinite { max_accumulator_bits: 64 };

    let host_proof =
        prove_normalized_quadratic_ranges(&candidate, &descriptor, &safety, &normalized, host_contract).unwrap();
    let dev_proof =
        prove_normalized_quadratic_ranges(&candidate, &descriptor, &safety, &normalized, dev_contract).unwrap();

    assert_eq!(host_proof.table_cell_width, ProvenIntWidth::I64);
    assert_eq!(host_proof.accumulator_width, ProvenIntWidth::I64);
    assert!(host_proof.original_store_proven_equivalent);
    assert!(host_proof.authorizes(host_contract));
    assert!(!host_proof.authorizes(dev_contract));

    assert_eq!(dev_proof.table_cell_width, ProvenIntWidth::I64);
    assert_eq!(dev_proof.accumulator_width, ProvenIntWidth::I64);
    assert!(dev_proof.original_store_proven_equivalent);
    assert!(dev_proof.authorizes(dev_contract));
    assert!(!dev_proof.authorizes(host_contract));

    assert_eq!(
        select_host_or_device_route(&dev_proof, host_contract, None),
        Err(RangeProofDecline::TargetWidthExceeded {
            target: host_contract,
            required_hull: dev_proof.ranges.overall_intermediate_hull,
        })
    );
    assert_eq!(
        select_host_or_device_route(&host_proof, host_contract, None),
        Ok(RuntimePreflightDecision::AdmitFactored)
    );

    let r = &host_proof.ranges;
    assert_eq!(r.constant_range, ExactIntRange::singleton(17));
    // Negative terms and pre-cancellation intermediates must be included:
    assert!(contains(r.unary_ranges[&0], -7));
    assert!(contains(r.unary_ranges[&0], 20)); // 5a^2 up to 20
    assert!(contains(r.unary_ranges[&1], -4));
    assert!(contains(r.unary_ranges[&2], -7));
    assert!(contains(r.pair_ranges[&(0, 1)], -12));
    assert!(contains(r.pair_ranges[&(0, 2)], 40)); // +10ac up to 40
    assert!(contains(r.pair_ranges[&(1, 2)], -12));

    // Peak before cancellation strictly exceeds both final minimum (1) and maximum score (49).
    assert!(r.overall_intermediate_hull.hi >= 40);
    assert!(r.running_total_peak.hi > 49);
    assert!(r.final_score_range.lo <= 1);
}

#[test]
fn space_opt_2_4_near_limit_partials_widen_on_host_decline_on_device_and_signed_min() {
    let mut fx = RangeProofFixture::new();
    let space_def = DefId(USER_DEF_ID_BASE + 20);
    let a_def = DefId(USER_DEF_ID_BASE + 21);
    let b_def = DefId(USER_DEF_ID_BASE + 22);
    let a_sym = Symbol(20);
    let b_sym = Symbol(21);

    let (space_ty, point_ty, descriptor) = fx.register_space(
        space_def,
        vec![
            (
                a_def,
                a_sym,
                fx.int_ty,
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(4_000_000_000),
                    end: SpaceAxisValue::Int(4_000_000_001),
                    inclusive: true,
                    step: 1,
                },
                2,
            ),
            (
                b_def,
                b_sym,
                fx.int_ty,
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(4_000_000_000),
                    end: SpaceAxisValue::Int(4_000_000_001),
                    inclusive: true,
                    step: 1,
                },
                2,
            ),
        ],
    );

    let point_def = DefId(200);
    let binding = (point_def, Symbol(200));
    let source = fx.path(space_def, space_ty);
    let shell = fx.reduction_shell(HirReductionOp::Min, &source, fx.int_ty);

    let a = fx.point_field(point_def, a_sym, point_ty, fx.int_ty);
    let b = fx.point_field(point_def, b_sym, point_ty, fx.int_ty);
    let diff = fx.bin(HirBinOp::Sub, a, b, fx.int_ty);
    let sq = fx.bin(HirBinOp::Mul, diff.clone(), diff, fx.int_ty);
    let body = HirBlock::simple(vec![fx.return_stmt(sq)], None, Span::default());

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

    let builder = FunctionBuilder::new(&fx.types);
    let candidate = builder.discover_space_extremum_candidate(red).unwrap();
    let deps = builder
        .analyze_space_extremum_dependencies(&candidate, red, DependencyBudget::default())
        .unwrap();
    let safety = builder.analyze_space_extremum_safety(&candidate, red, &deps, &SafetyInputFacts::default());
    let normalized = builder
        .normalize_space_extremum_quadratic(&candidate, red, &safety, NormalizeBudget::default())
        .unwrap();

    let host_contract = ExecutionTargetContract::HostExact;
    let dev_contract = ExecutionTargetContract::DeviceFinite { max_accumulator_bits: 64 };

    // HostExact widens cleanly to I128 for expanded a^2, b^2, -2ab intermediates (~1.6e19 > i64::MAX).
    let host_proof =
        prove_normalized_quadratic_ranges(&candidate, &descriptor, &safety, &normalized, host_contract).unwrap();
    assert_eq!(host_proof.table_cell_width, ProvenIntWidth::I128);
    assert_eq!(host_proof.accumulator_width, ProvenIntWidth::I128);
    assert!(host_proof.original_store_proven_equivalent);
    assert!(host_proof.ranges.running_total_peak.hi > i128::from(i64::MAX));
    assert!(host_proof.ranges.overall_intermediate_hull.lo < i128::from(i64::MIN));
    assert!(host_proof.authorizes(host_contract));
    assert!(!host_proof.authorizes(dev_contract));
    assert!(matches!(
        select_host_or_device_route(&host_proof, dev_contract, None),
        Err(RangeProofDecline::TargetWidthExceeded { target, .. }) if target == dev_contract
    ));

    // DeviceFinite { max_accumulator_bits: 64 } must decline cleanly and never authorize host execution.
    let dev_err =
        prove_normalized_quadratic_ranges(&candidate, &descriptor, &safety, &normalized, dev_contract).unwrap_err();
    assert!(matches!(
        dev_err,
        RangeProofDecline::TargetWidthExceeded { target, required_hull }
        if target == dev_contract && required_hull.hi > i128::from(i64::MAX)
    ));

    // Signed minimum (i64::MIN / i128::MIN) interval operations must never panic.
    let smin_64 = ExactIntRange::singleton(i128::from(i64::MIN));
    assert_eq!(smin_64.checked_square(), Some(ExactIntRange::singleton(1i128 << 126)));
    assert_eq!(smin_64.checked_neg(), Some(ExactIntRange::singleton(-(i128::from(i64::MIN)))));

    let smin_128 = ExactIntRange::singleton(i128::MIN);
    assert_eq!(smin_128.checked_square(), None);
    assert_eq!(smin_128.checked_neg(), None);

    // Axis signed a in [i64::MIN, i64::MIN + 1] through prove_normalized_quadratic_ranges:
    let min_space_def = DefId(USER_DEF_ID_BASE + 25);
    let ma_def = DefId(USER_DEF_ID_BASE + 26);
    let ma_sym = Symbol(26);
    let (min_space_ty, min_point_ty, min_desc) = fx.register_space(
        min_space_def,
        vec![(
            ma_def,
            ma_sym,
            fx.inf_ty,
            SpaceAxisDomain::IntRange {
                start: SpaceAxisValue::Int(i128::from(i64::MIN)),
                end: SpaceAxisValue::Int(i128::from(i64::MIN) + 1),
                inclusive: true,
                step: 1,
            },
            2,
        )],
    );
    let min_source = fx.path(min_space_def, min_space_ty);
    let min_shell = fx.reduction_shell(HirReductionOp::Min, &min_source, fx.inf_ty);
    let ma = fx.point_field(point_def, ma_sym, min_point_ty, fx.inf_ty);
    let ma_sq = fx.bin(HirBinOp::Mul, ma.clone(), ma, fx.inf_ty);
    let min_body = HirBlock::simple(vec![fx.return_stmt(ma_sq)], None, Span::default());
    let min_red = ReductionExpr {
        op: HirReductionOp::Min,
        source: &min_source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&min_body),
        identity: None,
        conversion: None,
        expr: &min_shell,
    };

    let min_builder = FunctionBuilder::new(&fx.types);
    let min_cand = min_builder
        .discover_space_extremum_candidate(min_red)
        .unwrap();
    let min_deps = min_builder
        .analyze_space_extremum_dependencies(&min_cand, min_red, DependencyBudget::default())
        .unwrap();
    let min_safety =
        min_builder.analyze_space_extremum_safety(&min_cand, min_red, &min_deps, &SafetyInputFacts::default());
    let min_norm = min_builder
        .normalize_space_extremum_quadratic(&min_cand, min_red, &min_safety, NormalizeBudget::default())
        .unwrap();

    let min_host_proof =
        prove_normalized_quadratic_ranges(&min_cand, &min_desc, &min_safety, &min_norm, host_contract).unwrap();
    assert_eq!(min_host_proof.accumulator_width, ProvenIntWidth::I128);
    assert_eq!(min_host_proof.ranges.final_score_range.hi, 1i128 << 126);

    // Same [i64::MIN, i64::MIN + 1] axis stored back into finite i64 destination for a^2 declines cleanly:
    let mut i64_dest_cand = min_cand.clone();
    i64_dest_cand.arithmetic_policy.term_policy =
        NumericArithmeticPolicy::ExactSignedInt { width_bits: Some(64), policy: None, ranged: false };
    i64_dest_cand.arithmetic_policy.result_policy = i64_dest_cand.arithmetic_policy.term_policy;
    assert_eq!(
        prove_normalized_quadratic_ranges(&i64_dest_cand, &min_desc, &min_safety, &min_norm, host_contract),
        Err(RangeProofDecline::OriginalStorePolicyWouldChange)
    );

    // i128::MIN squared returns IntermediateOverflow128 cleanly without panicking.
    let ov_space_def = DefId(USER_DEF_ID_BASE + 27);
    let oa_def = DefId(USER_DEF_ID_BASE + 28);
    let oa_sym = Symbol(28);
    let (_, _, ov_desc) = fx.register_space(
        ov_space_def,
        vec![(
            oa_def,
            oa_sym,
            fx.inf_ty,
            SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(i128::MIN)]),
            1,
        )],
    );
    let mut inf_cand = min_cand;
    inf_cand.arithmetic_policy.term_policy = NumericArithmeticPolicy::UnboundedInt;
    inf_cand.arithmetic_policy.result_policy = NumericArithmeticPolicy::UnboundedInt;
    assert_eq!(
        prove_normalized_quadratic_ranges(&inf_cand, &ov_desc, &min_safety, &min_norm, host_contract),
        Err(RangeProofDecline::IntermediateOverflow128)
    );
}

#[test]
fn space_opt_2_4_original_store_policies_and_dynamic_preflight_fallback() {
    let mut fx = RangeProofFixture::new();
    let space_def = DefId(USER_DEF_ID_BASE + 30);
    let a_def = DefId(USER_DEF_ID_BASE + 31);
    let a_sym = Symbol(30);

    let (space_ty, point_ty, descriptor) = fx.register_space(
        space_def,
        vec![(
            a_def,
            a_sym,
            fx.int_ty,
            SpaceAxisDomain::IntRange {
                start: SpaceAxisValue::Int(0),
                end: SpaceAxisValue::Int(10),
                inclusive: true,
                step: 1,
            },
            11,
        )],
    );

    let point_def = DefId(300);
    let binding = (point_def, Symbol(300));
    let source = fx.path(space_def, space_ty);
    let shell = fx.reduction_shell(HirReductionOp::Min, &source, fx.int_ty);
    let a = fx.point_field(point_def, a_sym, point_ty, fx.int_ty);
    let a_sq = fx.bin(HirBinOp::Mul, a.clone(), a, fx.int_ty);
    let body = HirBlock::simple(vec![fx.return_stmt(a_sq)], None, Span::default());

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

    let builder = FunctionBuilder::new(&fx.types);
    let base_cand = builder.discover_space_extremum_candidate(red).unwrap();
    let deps = builder
        .analyze_space_extremum_dependencies(&base_cand, red, DependencyBudget::default())
        .unwrap();
    let safety = builder.analyze_space_extremum_safety(&base_cand, red, &deps, &SafetyInputFacts::default());
    let norm = builder
        .normalize_space_extremum_quadratic(&base_cand, red, &safety, NormalizeBudget::default())
        .unwrap();

    // 1. Wrapping, saturating, narrow ranged/trapping policies decline with OriginalStorePolicyWouldChange.
    let wrap_policy = NumericArithmeticPolicy::ExactSignedInt {
        width_bits: Some(64),
        policy: Some(IntPolicy::Wrapping),
        ranged: false,
    };
    let sat_policy = NumericArithmeticPolicy::ExactSignedInt {
        width_bits: Some(64),
        policy: Some(IntPolicy::Saturating),
        ranged: false,
    };
    let ranged_trap_policy = NumericArithmeticPolicy::ExactSignedInt {
        width_bits: Some(32),
        policy: Some(IntPolicy::Trapping),
        ranged: true,
    };
    let narrow_i8_policy = NumericArithmeticPolicy::ExactSignedInt { width_bits: Some(8), policy: None, ranged: false };
    let _ = (fx.mod_i64_ty, fx.sat_i64_ty, fx.ranged_i32_ty, fx.i32_ty);

    for bad_policy in [wrap_policy, sat_policy, ranged_trap_policy, narrow_i8_policy] {
        // Wait: 10^2 = 100 fits in signed i8 [-128, 127], so test narrow_i8 with scaled norm or check 2*a^2!
        let mut cand = base_cand.clone();
        cand.arithmetic_policy.term_policy = bad_policy;
        cand.arithmetic_policy.result_policy = bad_policy;
        let mut check_norm = norm.clone();
        if bad_policy == narrow_i8_policy {
            // 2 * 10^2 = 200 > 127 (exceeds i8 trapping carrier)
            if let Some(term) = check_norm.unary.get_mut(&0) {
                term.square_coeff = 2;
            }
        }
        assert_eq!(
            prove_normalized_quadratic_ranges(
                &cand,
                &descriptor,
                &safety,
                &check_norm,
                ExecutionTargetContract::HostExact
            ),
            Err(RangeProofDecline::OriginalStorePolicyWouldChange)
        );
    }

    // Float policy declines with NonExactArithmeticPolicy.
    let mut float_cand = base_cand.clone();
    float_cand.arithmetic_policy.term_policy =
        NumericArithmeticPolicy::Float { width: Some(NumericWidth::F64), policy: None, ranged: false };
    float_cand.arithmetic_policy.result_policy = float_cand.arithmetic_policy.term_policy;
    let _ = fx.float_ty;
    assert_eq!(
        prove_normalized_quadratic_ranges(&float_cand, &descriptor, &safety, &norm, ExecutionTargetContract::HostExact),
        Err(RangeProofDecline::NonExactArithmeticPolicy)
    );

    // Declined safety report declines with SafetyNotAdmitted.
    let mut declined_safety = safety;
    declined_safety.legality =
        ReuseLegality::Declined { failing_expr: None, reason: SafetyDeclineReason::EffectfulOperation };
    assert_eq!(
        prove_normalized_quadratic_ranges(
            &base_cand,
            &descriptor,
            &declined_safety,
            &norm,
            ExecutionTargetContract::HostExact
        ),
        Err(RangeProofDecline::SafetyNotAdmitted(SafetyDeclineReason::EffectfulOperation))
    );

    // 2. Dynamic preflight guard for proven read-only tensors vs mutable/unproven tensors.
    let tensor_x = DefId(USER_DEF_ID_BASE + 90);
    let tensor_y = DefId(USER_DEF_ID_BASE + 91);
    let dev_contract = ExecutionTargetContract::DeviceFinite { max_accumulator_bits: 64 };

    let proof = prove_dynamic_row_sum_preflight(
        16,
        3,
        &[
            (tensor_x, InputStability::ProvenReadOnlyContainer { extents: vec![16, 3] }),
            (tensor_y, InputStability::ProvenReadOnlyContainer { extents: vec![16, 3] }),
        ],
        Some(ExactIntRange::singleton(2)),
        dev_contract,
    )
    .unwrap();
    let guard = proof.preflight.as_ref().expect("dynamic preflight guard");
    assert_eq!(guard.row_extent, 16);
    assert_eq!(guard.input_guards.len(), 2);
    assert!(
        guard
            .input_guards
            .iter()
            .all(|g| g.provenance_safe_to_preflight)
    );
    let limit = guard.input_guards[0].allowed_range.hi;
    assert!(limit > 0);

    // Within-bound runtime observation -> AdmitFactored.
    let mut ok_obs = FxHashMap::default();
    ok_obs.insert(tensor_x, ExactIntRange { lo: -100, hi: 100 });
    ok_obs.insert(tensor_y, ExactIntRange { lo: -limit, hi: limit });
    assert_eq!(guard.check_runtime_inputs(&ok_obs), RuntimePreflightDecision::AdmitFactored);
    assert_eq!(
        select_host_or_device_route(&proof, dev_contract, Some(&ok_obs)),
        Ok(RuntimePreflightDecision::AdmitFactored)
    );

    // Out-of-bound runtime observation -> FallbackToOriginal { failing_tensor }.
    let mut bad_obs = ok_obs.clone();
    bad_obs.insert(tensor_y, ExactIntRange { lo: 0, hi: limit + 1 });
    assert_eq!(
        guard.check_runtime_inputs(&bad_obs),
        RuntimePreflightDecision::FallbackToOriginal { failing_tensor: tensor_y }
    );
    assert_eq!(
        select_host_or_device_route(&proof, dev_contract, Some(&bad_obs)),
        Ok(RuntimePreflightDecision::FallbackToOriginal { failing_tensor: tensor_y })
    );

    // Missing runtime observation -> FallbackToOriginal { failing_tensor }.
    let mut missing_obs = ok_obs.clone();
    missing_obs.remove(&tensor_x);
    assert_eq!(
        guard.check_runtime_inputs(&missing_obs),
        RuntimePreflightDecision::FallbackToOriginal { failing_tensor: tensor_x }
    );

    // Target mismatch rejects even with valid observations.
    assert!(matches!(
        select_host_or_device_route(&proof, ExecutionTargetContract::HostExact, Some(&ok_obs)),
        Err(RangeProofDecline::TargetWidthExceeded { target: ExecutionTargetContract::HostExact, .. })
    ));

    // Mutable or unproven container declines at compile time with UnsafeDynamicPreflight.
    assert_eq!(
        prove_dynamic_row_sum_preflight(
            16,
            3,
            &[
                (tensor_x, InputStability::ProvenReadOnlyContainer { extents: vec![16, 3] }),
                (tensor_y, InputStability::UnknownOrMutableAlias),
            ],
            None,
            dev_contract,
        ),
        Err(RangeProofDecline::UnsafeDynamicPreflight(tensor_y))
    );
    assert_eq!(
        prove_dynamic_row_sum_preflight(16, 3, &[(tensor_x, InputStability::ProvenReadOnlyScalar)], None, dev_contract,),
        Err(RangeProofDecline::UnsafeDynamicPreflight(tensor_x))
    );

    // 32-bit finite device contract produces ProvenIntWidth::I32.
    let dev_32 = ExecutionTargetContract::DeviceFinite { max_accumulator_bits: 32 };
    let proof_32 = prove_dynamic_row_sum_preflight(
        4,
        2,
        &[(tensor_x, InputStability::ProvenReadOnlyContainer { extents: vec![4, 2] })],
        None,
        dev_32,
    )
    .unwrap();
    assert_eq!(proof_32.table_cell_width, ProvenIntWidth::I32);
    assert_eq!(proof_32.accumulator_width, ProvenIntWidth::I32);

    // Gigantic row_extent where even M = 1 overflows device 64-bit accumulator declines with TargetWidthExceeded.
    assert!(matches!(
        prove_dynamic_row_sum_preflight(
            u64::MAX,
            4,
            &[(tensor_x, InputStability::ProvenReadOnlyContainer { extents: vec![10, 4] })],
            None,
            dev_contract,
        ),
        Err(RangeProofDecline::TargetWidthExceeded { target, .. }) if target == dev_contract
    ));
}
