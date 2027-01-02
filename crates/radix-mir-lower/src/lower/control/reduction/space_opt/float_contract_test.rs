use super::*;
use crate::lower::FunctionBuilder;
use crate::lower::control::reduction::ReductionExpr;
use crate::lower::control::reduction::space_opt::candidate::{
    ExtremumDirection, NanOrderingPolicy, SpaceExtremumCandidate, TieBreakPolicy,
};
use crate::lower::control::reduction::space_opt::deps::DependencyBudget;
use crate::lower::control::reduction::space_opt::safety::{
    ReuseLegality, SafetyDeclineReason, SafetyInputFacts, SpaceSafetyReport,
};
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirCallArg, HirConversionTarget, HirExpression, HirExpressionKind, HirFilumDirective,
    HirFunction, HirId, HirLiteral, HirLocal, HirLocalSize, HirParam, HirParamMode, HirRangeKind, HirRangeStepFact,
    HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::abi::kernel_vocabulary::GRID_REDUCE_WORKGROUP;
use radix_syntax::CallablePosture;
use radix_types::{
    FloatPolicy, IndexExpr, NumericWidth, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec,
    SpaceMethodSpec, SpacePredicateExpr, Type, TypeId, TypeTable, USER_DEF_ID_BASE,
};
use std::cell::Cell;

struct FloatContractFixture {
    types: TypeTable,
    space_def_id: DefId,
    space_ty: TypeId,
    point_ty: TypeId,
    int_ty: TypeId,
    bool_ty: TypeId,
    f16_ty: TypeId,
    bf16_ty: TypeId,
    f32_ty: TypeId,
    f64_ty: TypeId,
    trap_f32_ty: TypeId,
    tensor_f32_ty: TypeId,
    a_sym: Symbol,
    b_sym: Symbol,
    next_hir_id: Cell<u32>,
}

impl FloatContractFixture {
    fn new() -> Self {
        Self::with_methods(Vec::new())
    }

    fn with_methods(methods: Vec<SpaceMethodSpec>) -> Self {
        let mut types = TypeTable::new();
        let int_ty = types.primitive(Primitive::Int);
        let bool_ty = types.primitive(Primitive::Bool);
        let f16_ty = types.sized_numeric(Primitive::Float, NumericWidth::F16);
        let bf16_ty = types.sized_numeric(Primitive::Float, NumericWidth::BF16);
        let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
        let trap_f32_ty = types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32));
        let d4 = types.intern_index(IndexExpr::Literal(4));
        let tensor_f32_ty = types.tensor_with_shape(f32_ty, d4);
        let space_def_id = DefId(USER_DEF_ID_BASE + 1);
        let a_id = DefId(USER_DEF_ID_BASE + 2);
        let b_id = DefId(USER_DEF_ID_BASE + 3);
        let a_sym = Symbol(10);
        let b_sym = Symbol(11);
        let spec = SpaceDomainSpec {
            space_def_id,
            type_param_names: Vec::new(),
            axes: vec![
                SpaceAxisSpec {
                    def_id: a_id,
                    origin: None,
                    name: a_sym,
                    order: 0,
                    ty: f32_ty,
                    domain: SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(1)]),
                    extent: types.intern_index(IndexExpr::Literal(2)),
                    requires_runtime_uniqueness_check: false,
                },
                SpaceAxisSpec {
                    def_id: b_id,
                    origin: None,
                    name: b_sym,
                    order: 1,
                    ty: f32_ty,
                    domain: SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(1)]),
                    extent: types.intern_index(IndexExpr::Literal(2)),
                    requires_runtime_uniqueness_check: false,
                },
            ],
            methods,
            predicate: SpacePredicateExpr::bool(true),
        };
        types.register_space_domain(space_def_id, spec);
        let space_ty = types.space(space_def_id);
        let point_ty = types.point(radix_types::SpaceRef::Named(space_def_id));
        Self {
            types,
            space_def_id,
            space_ty,
            point_ty,
            int_ty,
            bool_ty,
            f16_ty,
            bf16_ty,
            f32_ty,
            f64_ty,
            trap_f32_ty,
            tensor_f32_ty,
            a_sym,
            b_sym,
            next_hir_id: Cell::new(2000),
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

    fn int_lit(&self, value: u64) -> HirExpression {
        self.expr(HirExpressionKind::Literal(HirLiteral::Int(value)), Some(self.int_ty))
    }

    fn bool_lit(&self, value: bool) -> HirExpression {
        self.expr(HirExpressionKind::Literal(HirLiteral::Bool(value)), Some(self.bool_ty))
    }

    fn float_lit(&self, value: f64, ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Literal(HirLiteral::Float(value)), Some(ty))
    }

    fn point_field(&self, point_def: DefId, field_sym: Symbol, ty: TypeId) -> HirExpression {
        let point = self.path(point_def, self.point_ty);
        self.expr(HirExpressionKind::Field(Box::new(point), field_sym), Some(ty))
    }

    fn bin(&self, op: HirBinOp, lhs: HirExpression, rhs: HirExpression, ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)), Some(ty))
    }

    fn convert(&self, source: HirExpression, target_ty: TypeId) -> HirExpression {
        self.expr(
            HirExpressionKind::Conversion {
                source: Box::new(source),
                target: HirConversionTarget::Type(target_ty),
                params: Vec::new(),
                recovery: None,
                route: None,
                implicit: None,
            },
            Some(target_ty),
        )
    }

    fn range_0_to(&self, end_exclusive: u64) -> HirExpression {
        self.expr(
            HirExpressionKind::Range {
                start: Box::new(self.int_lit(0)),
                end: Box::new(self.int_lit(end_exclusive)),
                step: None,
                implied_start: false,
                descending: false,
                kind: HirRangeKind::Exclusive,
                step_fact: HirRangeStepFact::KnownPositive,
            },
            Some(self.int_ty),
        )
    }

    fn local_stmt(&self, def_id: DefId, name: Symbol, ty: TypeId, init: HirExpression) -> HirStatement {
        HirStatement {
            id: self.hir_id(),
            kind: HirStatementKind::Local(HirLocal {
                def_id,
                name,
                ty: Some(ty),
                init: Some(init),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: HirLocalSize::None,
            }),
            span: Span::default(),
        }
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

    fn inner_sum(
        &self,
        source: HirExpression,
        row_var: DefId,
        row_sym: Symbol,
        filum: Option<HirFilumDirective>,
        filter: Option<HirExpression>,
        body: HirBlock,
        result_ty: TypeId,
    ) -> HirExpression {
        self.expr(
            HirExpressionKind::Reduction {
                op: HirReductionOp::Sum,
                source: Box::new(source),
                lockstep: Vec::new(),
                coordinates: Vec::new(),
                walk_coordinates: Vec::new(),
                group: None,
                filum,
                binding: Some((row_var, row_sym)),
                filter: filter.map(Box::new),
                body: Some(body),
                identity: None,
                mutable: false,
                prelude: Vec::new(),
                raw_binding: None,
            },
            Some(result_ty),
        )
    }

    fn method_call(&self, receiver: HirExpression, name: Symbol, ret_ty: TypeId) -> HirExpression {
        self.expr(
            HirExpressionKind::MethodCall(Box::new(receiver), name, Vec::new(), Vec::new(), None),
            Some(ret_ty),
        )
    }

    fn call(&self, fn_def: DefId, args: Vec<HirExpression>, ret_ty: TypeId) -> HirExpression {
        let callee = self.expr(HirExpressionKind::Path(fn_def), None);
        let call_args = args
            .into_iter()
            .map(|expr| HirCallArg { name: None, spread: false, marker: None, expr, span: Span::default() })
            .collect();
        self.expr(
            HirExpressionKind::Call(Box::new(callee), Vec::new(), call_args, None),
            Some(ret_ty),
        )
    }
}

fn make_pure_function(
    name: Symbol,
    params: Vec<(DefId, Symbol, TypeId)>,
    ret_ty: TypeId,
    body: HirBlock,
) -> HirFunction {
    HirFunction {
        name,
        type_params: Vec::new(),
        params: params
            .into_iter()
            .map(|(def_id, p_name, ty)| HirParam {
                def_id,
                name: p_name,
                ty,
                mode: HirParamMode::Owned,
                optional: false,
                sponte: false,
                default: None,
                span: Span::default(),
            })
            .collect(),
        cli_args: None,
        ret_ty: Some(ret_ty),
        err_ty: None,
        body: Some(body),
        posture: CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: true,
        is_readonly: false,
        is_static: false,
        is_arena: false,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
    }
}

fn build_candidate_and_safety<'a>(
    builder: &FunctionBuilder<'a>,
    reduction: ReductionExpr<'a>,
) -> (SpaceExtremumCandidate, SpaceSafetyReport) {
    let candidate = builder
        .discover_space_extremum_candidate(reduction)
        .expect("expected eligible float space extremum candidate");
    let deps = builder
        .analyze_space_extremum_dependencies(&candidate, reduction, DependencyBudget::default())
        .expect("expected dependency analysis to succeed");
    let safety = builder.analyze_space_extremum_safety(&candidate, reduction, &deps, &SafetyInputFacts::default());
    (candidate, safety)
}

#[test]
fn space_opt_5_1_narrow_store_distinguishable_and_sum_retains_contract() {
    let fx = FloatContractFixture::new();
    let point_def = DefId(100);
    let binding = (point_def, Symbol(100));
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let shell = fx.reduction_shell(HirReductionOp::Min, &source, fx.f32_ty);

    // (a) Pre-float_widen without intermediate store: (p.a + 1.0_f32) + 1.0_f32
    let no_store_expr = fx.bin(
        HirBinOp::Add,
        fx.bin(
            HirBinOp::Add,
            fx.point_field(point_def, fx.a_sym, fx.f32_ty),
            fx.float_lit(1.0, fx.f32_ty),
            fx.f32_ty,
        ),
        fx.float_lit(1.0, fx.f32_ty),
        fx.f32_ty,
    );
    let body_no_store = HirBlock::simple(vec![fx.return_stmt(no_store_expr)], None, Span::default());

    // (a_post) Post-float_widen shape: return ((p.a -> f64 + 1.0_f64) + 1.0_f64) -> f32
    let post_widen_inner = fx.bin(
        HirBinOp::Add,
        fx.bin(
            HirBinOp::Add,
            fx.convert(fx.point_field(point_def, fx.a_sym, fx.f32_ty), fx.f64_ty),
            fx.float_lit(1.0, fx.f64_ty),
            fx.f64_ty,
        ),
        fx.float_lit(1.0, fx.f64_ty),
        fx.f64_ty,
    );
    let body_post_widen_no_store = HirBlock::simple(
        vec![fx.return_stmt(fx.convert(post_widen_inner, fx.f32_ty))],
        None,
        Span::default(),
    );

    // (b1) With explicit `let f32 tmp <- (p.a + 1.0_f32)` intermediate store
    let tmp_def = DefId(110);
    let tmp_init = fx.bin(
        HirBinOp::Add,
        fx.point_field(point_def, fx.a_sym, fx.f32_ty),
        fx.float_lit(1.0, fx.f32_ty),
        fx.f32_ty,
    );
    let tmp_stmt = fx.local_stmt(tmp_def, Symbol(110), fx.f32_ty, tmp_init);
    let with_local_ret = fx.bin(
        HirBinOp::Add,
        fx.path(tmp_def, fx.f32_ty),
        fx.float_lit(1.0, fx.f32_ty),
        fx.f32_ty,
    );
    let body_with_local_store = HirBlock::simple(vec![tmp_stmt, fx.return_stmt(with_local_ret)], None, Span::default());

    // (b2) With explicit interior `(p.a + 1.0_f32) -> f32` conversion store
    let explicit_conv = fx.convert(
        fx.bin(
            HirBinOp::Add,
            fx.point_field(point_def, fx.a_sym, fx.f32_ty),
            fx.float_lit(1.0, fx.f32_ty),
            fx.f32_ty,
        ),
        fx.f32_ty,
    );
    let with_conv_ret = fx.bin(HirBinOp::Add, explicit_conv, fx.float_lit(1.0, fx.f32_ty), fx.f32_ty);
    let body_with_conv_store = HirBlock::simple(vec![fx.return_stmt(with_conv_ret)], None, Span::default());

    let builder = FunctionBuilder::new(&fx.types);
    let ctx = FloatEvalContext::default();

    let red_no_store = ReductionExpr {
        op: HirReductionOp::Min,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&body_no_store),
        identity: None,
        conversion: None,
        expr: &shell,
    };
    let red_post_widen = ReductionExpr { body: Some(&body_post_widen_no_store), ..red_no_store };
    let red_local_store = ReductionExpr { body: Some(&body_with_local_store), ..red_no_store };
    let red_conv_store = ReductionExpr { body: Some(&body_with_conv_store), ..red_no_store };

    let (cand_a, safe_a) = build_candidate_and_safety(&builder, red_no_store);
    let (cand_a_post, safe_a_post) = build_candidate_and_safety(&builder, red_post_widen);
    let (cand_b1, safe_b1) = build_candidate_and_safety(&builder, red_local_store);
    let (cand_b2, safe_b2) = build_candidate_and_safety(&builder, red_conv_store);

    let contract_a = builder
        .record_space_extremum_float_contract(&cand_a, red_no_store, &safe_a, &ctx)
        .expect("contract_a");
    let contract_a_post = builder
        .record_space_extremum_float_contract(&cand_a_post, red_post_widen, &safe_a_post, &ctx)
        .expect("contract_a_post");
    let contract_b1 = builder
        .record_space_extremum_float_contract(&cand_b1, red_local_store, &safe_b1, &ctx)
        .expect("contract_b1");
    let contract_b2 = builder
        .record_space_extremum_float_contract(&cand_b2, red_conv_store, &safe_b2, &ctx)
        .expect("contract_b2");

    assert!(!contract_a.factoring_admitted);
    assert!(!contract_a_post.factoring_admitted);
    assert!(!contract_b1.factoring_admitted);
    assert!(!contract_b2.factoring_admitted);
    assert_eq!(contract_a.policy.widening, FloatWideningMode::HostWidenToF64RoundAtStore);

    // Neither pre- nor post-float_widen no-store shapes emit IntermediateStore; both emit ReturnStore.
    assert!(
        !contract_a
            .rounding_boundaries
            .iter()
            .any(|b| matches!(b, FloatRoundingBoundary::IntermediateStore { .. }))
    );
    assert!(
        !contract_a_post
            .rounding_boundaries
            .iter()
            .any(|b| matches!(b, FloatRoundingBoundary::IntermediateStore { .. }))
    );
    assert!(contract_a.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::ReturnStore {
            from_width: FloatScalarWidth::F64,
            store_width: FloatScalarWidth::F32,
            ..
        }
    )));
    assert!(contract_a_post.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::ReturnStore {
            from_width: FloatScalarWidth::F64,
            store_width: FloatScalarWidth::F32,
            ..
        }
    )));

    // Both interior store variants record IntermediateStore with store_width: F32.
    assert!(contract_b1.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::IntermediateStore {
            binding_def_id: Some(id),
            from_width: FloatScalarWidth::F64,
            store_width: FloatScalarWidth::F32,
            ..
        } if *id == tmp_def
    )));
    assert!(contract_b2.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::IntermediateStore {
            binding_def_id: None,
            from_width: FloatScalarWidth::F64,
            store_width: FloatScalarWidth::F32,
            ..
        }
    )));
    assert_ne!(contract_a.rounding_boundaries, contract_b1.rounding_boundaries);
    assert_ne!(contract_a.rounding_boundaries, contract_b2.rounding_boundaries);

    // Inner `reduce via sum` over rounded f32 terms:
    // - sequential Range sum (with filter referencing row var)
    // - Ordered Tensor sum (live compiler requires Type::Tensor, not Range)
    // - Ordered Range sum (must decline cleanly!)
    let row_def = DefId(120);
    let row_sym = Symbol(120);
    let inner_term = fx.bin(
        HirBinOp::Mul,
        fx.point_field(point_def, fx.a_sym, fx.f32_ty),
        fx.float_lit(0.5, fx.f32_ty),
        fx.f32_ty,
    );
    let row_filter = fx.bin(HirBinOp::Gt, fx.path(row_def, fx.int_ty), fx.int_lit(0), fx.bool_ty);
    let inner_body_seq = HirBlock::simple(vec![fx.return_stmt(inner_term.clone())], None, Span::default());
    let tensor_elem_term = fx.bin(
        HirBinOp::Mul,
        fx.path(row_def, fx.f32_ty),
        fx.float_lit(0.5, fx.f32_ty),
        fx.f32_ty,
    );
    let inner_body_ord = HirBlock::simple(vec![fx.return_stmt(tensor_elem_term)], None, Span::default());
    let inner_body_ord_range = HirBlock::simple(vec![fx.return_stmt(inner_term)], None, Span::default());

    let tensor_src_def = DefId(121);
    let seq_sum = fx.inner_sum(
        fx.range_0_to(4),
        row_def,
        row_sym,
        None,
        Some(row_filter),
        inner_body_seq,
        fx.f32_ty,
    );
    let ord_tensor_sum = fx.inner_sum(
        fx.path(tensor_src_def, fx.tensor_f32_ty),
        row_def,
        row_sym,
        Some(HirFilumDirective::Ordered),
        None,
        inner_body_ord,
        fx.f32_ty,
    );
    let ord_range_sum = fx.inner_sum(
        fx.range_0_to(4),
        row_def,
        row_sym,
        Some(HirFilumDirective::Ordered),
        None,
        inner_body_ord_range,
        fx.f32_ty,
    );

    let body_seq = HirBlock::simple(vec![fx.return_stmt(seq_sum)], None, Span::default());
    let body_ord = HirBlock::simple(vec![fx.return_stmt(ord_tensor_sum)], None, Span::default());
    let body_ord_range = HirBlock::simple(vec![fx.return_stmt(ord_range_sum.clone())], None, Span::default());
    let red_seq = ReductionExpr { body: Some(&body_seq), ..red_no_store };
    let red_ord = ReductionExpr { body: Some(&body_ord), ..red_no_store };
    let red_ord_range = ReductionExpr { body: Some(&body_ord_range), ..red_no_store };

    let (cand_seq, safe_seq) = build_candidate_and_safety(&builder, red_seq);
    let cand_ord = builder
        .discover_space_extremum_candidate(red_ord)
        .expect("expected eligible float space extremum candidate for ordered inner sum");
    let contract_seq = builder
        .record_space_extremum_float_contract(&cand_seq, red_seq, &safe_seq, &ctx)
        .expect("contract_seq");
    let contract_ord = builder
        .record_space_extremum_float_contract(&cand_ord, red_ord, &safe_seq, &ctx)
        .expect("contract_ord");

    assert!(contract_seq.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::InnerSum {
            term_width: FloatScalarWidth::F32,
            accumulator_width: FloatScalarWidth::F32,
            rule: FloatSumRule::SequentialLeftToRight { accumulator_width: FloatScalarWidth::F32 },
            term_rounds_before_sum: true,
            ..
        }
    )));
    assert!(contract_ord.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::InnerSum {
            term_width: FloatScalarWidth::F32,
            accumulator_width: FloatScalarWidth::F32,
            rule: FloatSumRule::DefinedHalvingTree { partials, accumulator_width: FloatScalarWidth::F32 },
            term_rounds_before_sum: true,
            ..
        } if *partials == GRID_REDUCE_WORKGROUP
    )));
    assert!(contract_seq.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::ComparisonBoundary { compared_width: FloatScalarWidth::F32, .. }
    )));

    // Range + Ordered is illegal on host and must decline cleanly!
    assert_eq!(
        builder.record_space_extremum_float_contract(&cand_ord, red_ord_range, &safe_seq, &ctx),
        Err(FloatContractDecline::UnsupportedOperation {
            expr_id: ord_range_sum.id,
            kind: FloatUnsupportedOpKind::UnsupportedExpression,
        })
    );
}

#[test]
fn space_opt_5_1_widening_decoupling_helper_if_and_post_widen_comparisons() {
    let fx = FloatContractFixture::new();
    let point_def = DefId(150);
    let binding = (point_def, Symbol(150));
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let ctx = FloatEvalContext::default();

    // 1. Outer reduction returns f64, but contains plain f32 subexpression ((p.a + 1.0_f32) + 1.0_f32) -> f64:
    //    host widening MUST widen the inner f32 arithmetic to F64 (rounds_after_op: false)!
    let f32_add_inner = fx.bin(
        HirBinOp::Add,
        fx.bin(
            HirBinOp::Add,
            fx.point_field(point_def, fx.a_sym, fx.f32_ty),
            fx.float_lit(1.0, fx.f32_ty),
            fx.f32_ty,
        ),
        fx.float_lit(1.0, fx.f32_ty),
        fx.f32_ty,
    );
    let outer_f64_body = HirBlock::simple(
        vec![fx.return_stmt(fx.convert(f32_add_inner.clone(), fx.f64_ty))],
        None,
        Span::default(),
    );
    let shell_f64 = fx.reduction_shell(HirReductionOp::Min, &source, fx.f64_ty);
    let builder = FunctionBuilder::new(&fx.types);
    let red_f64 = ReductionExpr {
        op: HirReductionOp::Min,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&outer_f64_body),
        identity: None,
        conversion: None,
        expr: &shell_f64,
    };
    let (cand_f64, safe_f64) = build_candidate_and_safety(&builder, red_f64);
    let contract_f64 = builder
        .record_space_extremum_float_contract(&cand_f64, red_f64, &safe_f64, &ctx)
        .expect("outer f64 with plain f32 subexpr");
    assert_eq!(contract_f64.policy.widening, FloatWideningMode::ExactBinary64PerOperation);
    assert!(contract_f64.policy.implicit_host_widening_enabled);
    assert!(contract_f64.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::ArithmeticOp {
            expr_id,
            eval_width: FloatScalarWidth::F64,
            rounds_after_op: false,
            ..
        } if *expr_id == f32_add_inner.id
    )));

    // 2. Outer reduction returns plain f32, but contains PolicyFloat (trapping<f32>) arithmetic:
    //    trapping<f32> MUST NOT widen (eval_width: F32, rounds_after_op: true)!
    let trap_cap = DefId(155);
    let trap_op = fx.bin(
        HirBinOp::Add,
        fx.path(trap_cap, fx.trap_f32_ty),
        fx.float_lit(1.0, fx.trap_f32_ty),
        fx.trap_f32_ty,
    );
    let trap_cmp = fx.bin(HirBinOp::Lt, trap_op.clone(), fx.float_lit(10.0, fx.trap_f32_ty), fx.bool_ty);
    let trap_if = fx.expr(
        HirExpressionKind::If {
            cond: Box::new(trap_cmp.clone()),
            then_block: HirBlock::simple(
                Vec::new(),
                Some(Box::new(fx.point_field(point_def, fx.a_sym, fx.f32_ty))),
                Span::default(),
            ),
            then_catch: None,
            else_block: Some(HirBlock::simple(
                Vec::new(),
                Some(Box::new(fx.point_field(point_def, fx.b_sym, fx.f32_ty))),
                Span::default(),
            )),
        },
        Some(fx.f32_ty),
    );
    let outer_f32_body = HirBlock::simple(vec![fx.return_stmt(trap_if)], None, Span::default());
    let shell_f32 = fx.reduction_shell(HirReductionOp::Min, &source, fx.f32_ty);
    let red_trap_sub = ReductionExpr { body: Some(&outer_f32_body), expr: &shell_f32, ..red_f64 };
    let (cand_trap, safe_trap) = build_candidate_and_safety(&builder, red_trap_sub);
    let contract_trap = builder
        .record_space_extremum_float_contract(&cand_trap, red_trap_sub, &safe_trap, &ctx)
        .expect("outer f32 with trapping<f32> subexpr");
    assert_eq!(contract_trap.policy.widening, FloatWideningMode::HostWidenToF64RoundAtStore);
    assert!(contract_trap.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::ArithmeticOp {
            expr_id,
            eval_width: FloatScalarWidth::F32,
            rounds_after_op: true,
            ..
        } if *expr_id == trap_op.id
    )));
    assert!(contract_trap.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::ComparisonBoundary {
            expr_id,
            compared_width: FloatScalarWidth::F32,
            unrounded_host_widened: false,
            ..
        } if *expr_id == trap_cmp.id
    )));

    // 3. Helper call + `if` store boundary + pre/post-widen comparison:
    //    `helper(p.a) < p.b` has unrounded_host_widened: false (helper stores at F32 return),
    //    whereas `(p.a -> f64 + 1.0_f64) < (p.b -> f64)` has unrounded_host_widened: true!
    let helper_id = DefId(160);
    let param_x = DefId(161);
    let helper_body_expr = fx.bin(
        HirBinOp::Add,
        fx.path(param_x, fx.f32_ty),
        fx.float_lit(1.0, fx.f32_ty),
        fx.f32_ty,
    );
    let helper_fn = make_pure_function(
        Symbol(160),
        vec![(param_x, Symbol(161), fx.f32_ty)],
        fx.f32_ty,
        HirBlock::simple(vec![fx.return_stmt(helper_body_expr)], None, Span::default()),
    );
    let mut helper_builder = FunctionBuilder::new(&fx.types);
    helper_builder
        .context
        .frozen_mut()
        .local_functions
        .insert(helper_id, &helper_fn);

    let call_helper = fx.call(helper_id, vec![fx.point_field(point_def, fx.a_sym, fx.f32_ty)], fx.f32_ty);
    let cmp_helper = fx.bin(
        HirBinOp::Lt,
        call_helper.clone(),
        fx.point_field(point_def, fx.b_sym, fx.f32_ty),
        fx.bool_ty,
    );
    let cmp_post_widen = fx.bin(
        HirBinOp::Lt,
        fx.bin(
            HirBinOp::Add,
            fx.convert(fx.point_field(point_def, fx.a_sym, fx.f32_ty), fx.f64_ty),
            fx.float_lit(1.0, fx.f64_ty),
            fx.f64_ty,
        ),
        fx.convert(fx.point_field(point_def, fx.b_sym, fx.f32_ty), fx.f64_ty),
        fx.bool_ty,
    );
    let then_branch = fx.bin(
        HirBinOp::Add,
        fx.point_field(point_def, fx.a_sym, fx.f32_ty),
        fx.float_lit(1.0, fx.f32_ty),
        fx.f32_ty,
    );
    let else_branch = fx.bin(
        HirBinOp::Add,
        fx.point_field(point_def, fx.b_sym, fx.f32_ty),
        fx.float_lit(2.0, fx.f32_ty),
        fx.f32_ty,
    );
    let if_expr = fx.expr(
        HirExpressionKind::If {
            cond: Box::new(cmp_helper.clone()),
            then_block: HirBlock::simple(Vec::new(), Some(Box::new(then_branch.clone())), Span::default()),
            then_catch: None,
            else_block: Some(HirBlock::simple(
                Vec::new(),
                Some(Box::new(else_branch.clone())),
                Span::default(),
            )),
        },
        Some(fx.f32_ty),
    );
    let if_cmp = fx.bin(
        HirBinOp::Lt,
        if_expr,
        fx.point_field(point_def, fx.b_sym, fx.f32_ty),
        fx.bool_ty,
    );
    let combined_cond = fx.bin(HirBinOp::And, if_cmp.clone(), cmp_post_widen.clone(), fx.bool_ty);
    let combined_body = HirBlock::simple(
        vec![fx.return_stmt(fx.point_field(point_def, fx.a_sym, fx.f32_ty))],
        None,
        Span::default(),
    );
    let red_cmp = ReductionExpr { filter: Some(&combined_cond), body: Some(&combined_body), ..red_trap_sub };
    let (cand_cmp, safe_cmp) = build_candidate_and_safety(&helper_builder, red_cmp);
    let contract_cmp = helper_builder
        .record_space_extremum_float_contract(&cand_cmp, red_cmp, &safe_cmp, &ctx)
        .expect("helper and if contract");

    assert!(contract_cmp.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::IntermediateStore { expr_id, store_width: FloatScalarWidth::F32, .. } if *expr_id == call_helper.id
    )));
    assert!(contract_cmp.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::IntermediateStore { expr_id, store_width: FloatScalarWidth::F32, .. } if *expr_id == then_branch.id
    )));
    assert!(contract_cmp.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::IntermediateStore { expr_id, store_width: FloatScalarWidth::F32, .. } if *expr_id == else_branch.id
    )));
    assert!(contract_cmp.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::ComparisonBoundary {
            expr_id,
            compared_width: FloatScalarWidth::F32,
            unrounded_host_widened: false,
            ..
        } if *expr_id == cmp_helper.id
    )));
    assert!(contract_cmp.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::ComparisonBoundary {
            expr_id,
            compared_width: FloatScalarWidth::F32,
            unrounded_host_widened: false,
            ..
        } if *expr_id == if_cmp.id
    )));
    assert!(contract_cmp.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::ComparisonBoundary {
            expr_id,
            compared_width: FloatScalarWidth::F64,
            unrounded_host_widened: true,
            ..
        } if *expr_id == cmp_post_widen.id
    )));

    // 4. Lossless widening checks (`F16 -> F32`, `BF16 -> F32` exact; `F16 -> BF16` lossy).
    let lossy_conv = fx.convert(fx.float_lit(1.0, fx.f16_ty), fx.bf16_ty);
    let exact_f16_f32 = fx.convert(fx.float_lit(1.0, fx.f16_ty), fx.f32_ty);
    let exact_bf16_f32 = fx.convert(fx.float_lit(1.0, fx.bf16_ty), fx.f32_ty);
    let wide_body = HirBlock::simple(
        vec![
            HirStatement { id: fx.hir_id(), kind: HirStatementKind::Expr(lossy_conv.clone()), span: Span::default() },
            HirStatement {
                id: fx.hir_id(),
                kind: HirStatementKind::Expr(exact_f16_f32.clone()),
                span: Span::default(),
            },
            HirStatement {
                id: fx.hir_id(),
                kind: HirStatementKind::Expr(exact_bf16_f32.clone()),
                span: Span::default(),
            },
            fx.return_stmt(fx.point_field(point_def, fx.a_sym, fx.f32_ty)),
        ],
        None,
        Span::default(),
    );
    let red_wide = ReductionExpr { body: Some(&wide_body), ..red_trap_sub };
    let (cand_wide, safe_wide) = build_candidate_and_safety(&builder, red_wide);
    let contract_wide = builder
        .record_space_extremum_float_contract(&cand_wide, red_wide, &safe_wide, &ctx)
        .expect("widening checks");
    assert!(contract_wide.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::Conversion { expr_id, exact_widening: false, .. } if *expr_id == lossy_conv.id
    )));
    assert!(contract_wide.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::Conversion { expr_id, exact_widening: true, .. } if *expr_id == exact_f16_f32.id
    )));
    assert!(contract_wide.rounding_boundaries.iter().any(|b| matches!(
        b,
        FloatRoundingBoundary::Conversion { expr_id, exact_widening: true, .. } if *expr_id == exact_bf16_f32.id
    )));
}

#[test]
fn space_opt_5_1_mode_change_invalidates_facts_and_unsupported_declines_cleanly() {
    let fx = FloatContractFixture::new();
    let point_def = DefId(200);
    let binding = (point_def, Symbol(200));
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let shell = fx.reduction_shell(HirReductionOp::Max, &source, fx.f32_ty);

    let expr = fx.bin(
        HirBinOp::Add,
        fx.point_field(point_def, fx.a_sym, fx.f32_ty),
        fx.float_lit(2.0, fx.f32_ty),
        fx.f32_ty,
    );
    let body = HirBlock::simple(vec![fx.return_stmt(expr)], None, Span::default());
    let red = ReductionExpr {
        op: HirReductionOp::Max,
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
    let (cand, safety) = build_candidate_and_safety(&builder, red);

    let host_bounded = FloatEvalContext::default();
    let host_det = FloatEvalContext { determinism: FloatDeterminismMode::Deterministic, ..host_bounded.clone() };
    let host_device_callable = FloatEvalContext { is_device_callable: true, ..host_bounded.clone() };
    let host_partials_128 = FloatEvalContext { ordered_partials: 128, ..host_bounded.clone() };
    let host_exact_sum = FloatEvalContext { use_exact_dyadic_sum: true, ..host_bounded.clone() };
    let host_no_widen = FloatEvalContext { allow_implicit_host_widening: false, ..host_bounded.clone() };
    let device_bounded = FloatEvalContext {
        target: Some(FloatTargetKind::DeviceKir { target_id: Some("metal".to_owned()) }),
        ..host_bounded.clone()
    };
    let device_unnamed =
        FloatEvalContext { target: Some(FloatTargetKind::DeviceKir { target_id: None }), ..host_bounded.clone() };
    let unknown_target = FloatEvalContext { target: None, ..host_bounded.clone() };

    let c_host = builder
        .record_space_extremum_float_contract(&cand, red, &safety, &host_bounded)
        .expect("host bounded contract");
    let c_host_det = builder
        .record_space_extremum_float_contract(&cand, red, &safety, &host_det)
        .expect("host det contract");
    let c_host_dev_callable = builder
        .record_space_extremum_float_contract(&cand, red, &safety, &host_device_callable)
        .expect("host device callable contract");
    let c_host_128 = builder
        .record_space_extremum_float_contract(&cand, red, &safety, &host_partials_128)
        .expect("host partials 128 contract");
    let c_host_exact_sum = builder
        .record_space_extremum_float_contract(&cand, red, &safety, &host_exact_sum)
        .expect("host exact sum contract");
    let c_host_no_widen = builder
        .record_space_extremum_float_contract(&cand, red, &safety, &host_no_widen)
        .expect("host no widen contract");
    let c_device = builder
        .record_space_extremum_float_contract(&cand, red, &safety, &device_bounded)
        .expect("device bounded contract");

    let mut cache = FloatContractCache::new();
    let key_host = cache.insert(c_host.clone());
    assert!(cache.validate_for(&key_host).is_some());

    for changed in [
        &c_host_det,
        &c_host_dev_callable,
        &c_host_128,
        &c_host_exact_sum,
        &c_host_no_widen,
        &c_device,
    ] {
        assert!(!c_host.policy.is_compatible_with(&changed.policy));
        assert!(
            cache
                .validate_for(&FloatProofCacheKey { candidate_id: cand.expr_id, policy: changed.policy.clone() })
                .is_none()
        );
    }

    // Unknown or unnamed target -> clean decline.
    assert_eq!(
        builder.record_space_extremum_float_contract(&cand, red, &safety, &unknown_target),
        Err(FloatContractDecline::UnknownTargetOrPolicy)
    );
    assert_eq!(
        builder.record_space_extremum_float_contract(&cand, red, &safety, &device_unnamed),
        Err(FloatContractDecline::UnknownTargetOrPolicy)
    );

    // Declined safety -> clean decline.
    let declined_safety = SpaceSafetyReport {
        legality: ReuseLegality::Declined { failing_expr: None, reason: SafetyDeclineReason::EffectfulOperation },
        expr_safety: Default::default(),
        captured_inputs: Default::default(),
        domain_empty: false,
        admitted_member_count: None,
    };
    assert_eq!(
        builder.record_space_extremum_float_contract(&cand, red, &declined_safety, &host_bounded),
        Err(FloatContractDecline::SafetyNotAdmitted(SafetyDeclineReason::EffectfulOperation))
    );

    // Non-floating-point candidate -> NotFloatingPointCandidate.
    let mut non_float_cand = cand.clone();
    non_float_cand.arithmetic_policy.term_policy =
        super::candidate::NumericArithmeticPolicy::ExactSignedInt { width_bits: Some(64), policy: None, ranged: false };
    assert_eq!(
        builder.record_space_extremum_float_contract(&non_float_cand, red, &safety, &host_bounded),
        Err(FloatContractDecline::NotFloatingPointCandidate)
    );

    // Outer identity with non-float or unsupported expression declines cleanly.
    let bad_identity = fx.bool_lit(false);
    let red_bad_identity = ReductionExpr { identity: Some(&bad_identity), ..red };
    assert_eq!(
        builder.record_space_extremum_float_contract(&cand, red_bad_identity, &safety, &host_bounded),
        Err(FloatContractDecline::UnsupportedOperation {
            expr_id: bad_identity.id,
            kind: FloatUnsupportedOpKind::UnsupportedExpression,
        })
    );

    // Transcendental math method -> UnsupportedOperation (without touching builder.errors).
    let mut interner = Interner::new();
    let sqrt_sym = interner.intern("sqrt");
    let sqrt_call = fx.method_call(fx.point_field(point_def, fx.a_sym, fx.f32_ty), sqrt_sym, fx.f32_ty);
    let sqrt_body = HirBlock::simple(vec![fx.return_stmt(sqrt_call.clone())], None, Span::default());
    let sqrt_red = ReductionExpr { body: Some(&sqrt_body), ..red };
    let spec = fx.types.space_domain(fx.space_def_id).expect("space spec");
    assert_eq!(
        record_float_evaluation_contract(
            &cand,
            sqrt_red,
            spec,
            &safety,
            &fx.types,
            builder.context.frozen.as_ref(),
            &host_bounded,
            Some(&interner),
        ),
        Err(FloatContractDecline::UnsupportedOperation {
            expr_id: sqrt_call.id,
            kind: FloatUnsupportedOpKind::TranscendentalOrMathMethod,
        })
    );

    // Opaque function call -> UnsupportedOperation.
    let opaque_fn = DefId(999);
    let opaque_call = fx.call(opaque_fn, vec![fx.point_field(point_def, fx.a_sym, fx.f32_ty)], fx.f32_ty);
    let opaque_body = HirBlock::simple(vec![fx.return_stmt(opaque_call.clone())], None, Span::default());
    let opaque_red = ReductionExpr { body: Some(&opaque_body), ..red };
    assert_eq!(
        builder.record_space_extremum_float_contract(&cand, opaque_red, &safety, &host_bounded),
        Err(FloatContractDecline::UnsupportedOperation {
            expr_id: opaque_call.id,
            kind: FloatUnsupportedOpKind::OpaqueOrEffectfulCall,
        })
    );

    // Recursive helper limit -> HelperRecursionLimit.
    let rec_fn_id = DefId(888);
    let p_id = DefId(889);
    let rec_call_inner = fx.call(rec_fn_id, vec![fx.path(p_id, fx.f32_ty)], fx.f32_ty);
    let rec_body = HirBlock::simple(vec![fx.return_stmt(rec_call_inner.clone())], None, Span::default());
    let rec_fn = make_pure_function(Symbol(888), vec![(p_id, Symbol(889), fx.f32_ty)], fx.f32_ty, rec_body);
    let mut rec_builder = FunctionBuilder::new(&fx.types);
    rec_builder
        .context
        .frozen_mut()
        .local_functions
        .insert(rec_fn_id, &rec_fn);
    let outer_call = fx.call(rec_fn_id, vec![fx.point_field(point_def, fx.a_sym, fx.f32_ty)], fx.f32_ty);
    let outer_body = HirBlock::simple(vec![fx.return_stmt(outer_call)], None, Span::default());
    let outer_red = ReductionExpr { body: Some(&outer_body), ..red };
    assert_eq!(
        rec_builder.record_space_extremum_float_contract(&cand, outer_red, &safety, &host_bounded),
        Err(FloatContractDecline::HelperRecursionLimit { expr_id: rec_call_inner.id })
    );

    assert!(builder.errors.is_empty());
    assert!(rec_builder.errors.is_empty());
}

fn test_policy(
    target: FloatTargetKind,
    widening: FloatWideningMode,
    direction: ExtremumDirection,
) -> FloatEvalPolicyIdentity {
    FloatEvalPolicyIdentity {
        target,
        determinism: FloatDeterminismMode::Deterministic,
        widening,
        implicit_host_widening_enabled: matches!(widening, FloatWideningMode::HostWidenToF64RoundAtStore),
        default_contraction: FloatContractionPolicy::ExplicitFmaOnly,
        comparison: FloatComparisonContract {
            direction,
            tie_break: TieBreakPolicy::FirstByDeclarationOrdinal,
            nan_ordering: NanOrderingPolicy::ReplaceNanWithNumeric,
            signed_zero_rule: SignedZeroRule::PreserveFirstSeenSign,
        },
        is_device_callable: false,
        ordered_partials: GRID_REDUCE_WORKGROUP,
        use_exact_dyadic_sum: false,
    }
}

#[test]
fn space_opt_5_1_direct_control_table_cancellation_store_signed_zero_nan_tie_and_regrouping() {
    let host_widen_policy = test_policy(
        FloatTargetKind::HostClif,
        FloatWideningMode::HostWidenToF64RoundAtStore,
        ExtremumDirection::Min,
    );
    let per_op_f32_policy = test_policy(
        FloatTargetKind::DeviceKir { target_id: Some("cpu".to_owned()) },
        FloatWideningMode::PerOperationDeclaredWidth,
        ExtremumDirection::Min,
    );
    let exact_f64_policy = test_policy(
        FloatTargetKind::HostClif,
        FloatWideningMode::ExactBinary64PerOperation,
        ExtremumDirection::Min,
    );
    let sat_f32_policy = test_policy(
        FloatTargetKind::HostClif,
        FloatWideningMode::PolicyFloatUnwidened(FloatPolicy::Saturating),
        ExtremumDirection::Min,
    );

    // 1. Catastrophic cancellation & regrouping sensitivity:
    let left_assoc = DirectFloatExpr::Binary {
        op: FloatBinaryOp::Sub,
        lhs: Box::new(DirectFloatExpr::Binary {
            op: FloatBinaryOp::Add,
            lhs: Box::new(DirectFloatExpr::Const(1.0e16)),
            rhs: Box::new(DirectFloatExpr::Const(1.0)),
        }),
        rhs: Box::new(DirectFloatExpr::Const(1.0e16)),
    };
    let right_assoc = DirectFloatExpr::Binary {
        op: FloatBinaryOp::Add,
        lhs: Box::new(DirectFloatExpr::Const(1.0e16)),
        rhs: Box::new(DirectFloatExpr::Binary {
            op: FloatBinaryOp::Sub,
            lhs: Box::new(DirectFloatExpr::Const(1.0)),
            rhs: Box::new(DirectFloatExpr::Const(1.0e16)),
        }),
    };
    let regrouped = DirectFloatExpr::Binary {
        op: FloatBinaryOp::Add,
        lhs: Box::new(DirectFloatExpr::Binary {
            op: FloatBinaryOp::Sub,
            lhs: Box::new(DirectFloatExpr::Const(1.0e16)),
            rhs: Box::new(DirectFloatExpr::Const(1.0e16)),
        }),
        rhs: Box::new(DirectFloatExpr::Const(1.0)),
    };

    let res_left = eval_direct_under_policy(&left_assoc, &exact_f64_policy, FloatScalarWidth::F64, &[]).unwrap();
    let res_right = eval_direct_under_policy(&right_assoc, &exact_f64_policy, FloatScalarWidth::F64, &[]).unwrap();
    let res_regrouped = eval_direct_under_policy(&regrouped, &exact_f64_policy, FloatScalarWidth::F64, &[]).unwrap();
    assert_eq!(res_left.to_bits(), 0.0_f64.to_bits());
    assert_eq!(res_right.to_bits(), 0.0_f64.to_bits());
    assert_eq!(res_regrouped.to_bits(), 1.0_f64.to_bits());
    assert_ne!(res_left.to_bits(), res_regrouped.to_bits());

    // Sum rule comparison (including unrounded inputs rounded to F32 inside eval_direct_sum):
    let cancel_sum_terms = [1.0e8_f64, 1.0_f64, -1.0e8_f64, 1.0_f64];
    let seq_f32 = eval_direct_sum(
        &cancel_sum_terms,
        FloatSumRule::SequentialLeftToRight { accumulator_width: FloatScalarWidth::F32 },
    )
    .unwrap();
    let tree_f32_128 = eval_direct_sum(
        &cancel_sum_terms,
        FloatSumRule::DefinedHalvingTree { partials: 128, accumulator_width: FloatScalarWidth::F32 },
    )
    .unwrap();
    let tree_f32_wg = eval_direct_sum(
        &cancel_sum_terms,
        FloatSumRule::DefinedHalvingTree { partials: GRID_REDUCE_WORKGROUP, accumulator_width: FloatScalarWidth::F32 },
    )
    .unwrap();
    let exact_dyadic_cancel =
        eval_direct_sum(&[1.0e16_f64, 1.0_f64, -1.0e16_f64], FloatSumRule::ExactDyadicF64Once).unwrap();
    assert_eq!(seq_f32.to_bits(), 1.0_f64.to_bits());
    assert_eq!(tree_f32_128.to_bits(), 2.0_f64.to_bits());
    assert_eq!(tree_f32_wg.to_bits(), 2.0_f64.to_bits());
    assert_eq!(exact_dyadic_cancel.to_bits(), 1.0_f64.to_bits());

    // Unrounded f64 terms passed directly to eval_direct_sum with F32 accumulator round before adding:
    let unrounded_seq = eval_direct_sum(
        &[16_777_216.0_f64, 1.0_f64, 1.0_f64],
        FloatSumRule::SequentialLeftToRight { accumulator_width: FloatScalarWidth::F32 },
    )
    .unwrap();
    assert_eq!(unrounded_seq.to_bits(), 16_777_216.0_f64.to_bits());

    // 2. Intermediate f32 store vs no intermediate store:
    let no_store = DirectFloatExpr::Binary {
        op: FloatBinaryOp::Add,
        lhs: Box::new(DirectFloatExpr::Binary {
            op: FloatBinaryOp::Add,
            lhs: Box::new(DirectFloatExpr::Const(16_777_216.0)),
            rhs: Box::new(DirectFloatExpr::Const(1.0)),
        }),
        rhs: Box::new(DirectFloatExpr::Const(1.0)),
    };
    let with_store = DirectFloatExpr::Binary {
        op: FloatBinaryOp::Add,
        lhs: Box::new(DirectFloatExpr::Store {
            width: FloatScalarWidth::F32,
            inner: Box::new(DirectFloatExpr::Binary {
                op: FloatBinaryOp::Add,
                lhs: Box::new(DirectFloatExpr::Const(16_777_216.0)),
                rhs: Box::new(DirectFloatExpr::Const(1.0)),
            }),
        }),
        rhs: Box::new(DirectFloatExpr::Const(1.0)),
    };
    let host_no_store = eval_direct_under_policy(&no_store, &host_widen_policy, FloatScalarWidth::F32, &[]).unwrap();
    let host_with_store =
        eval_direct_under_policy(&with_store, &host_widen_policy, FloatScalarWidth::F32, &[]).unwrap();
    let per_op_no_store = eval_direct_under_policy(&no_store, &per_op_f32_policy, FloatScalarWidth::F32, &[]).unwrap();
    assert_eq!(host_no_store.to_bits(), 16_777_218.0_f64.to_bits());
    assert_eq!(host_with_store.to_bits(), 16_777_216.0_f64.to_bits());
    assert_eq!(per_op_no_store.to_bits(), 16_777_216.0_f64.to_bits());

    // 2b. Divisor-sign float remainder (`float_floor_rem`):
    let rem_neg_num = DirectFloatExpr::Binary {
        op: FloatBinaryOp::Mod,
        lhs: Box::new(DirectFloatExpr::Var(0)),
        rhs: Box::new(DirectFloatExpr::Var(1)),
    };
    let rem_res =
        eval_direct_under_policy(&rem_neg_num, &exact_f64_policy, FloatScalarWidth::F64, &[-1.0, 3.0]).unwrap();
    let rem_zero_neg =
        eval_direct_under_policy(&rem_neg_num, &exact_f64_policy, FloatScalarWidth::F64, &[0.0, -3.0]).unwrap();
    assert_eq!(rem_res.to_bits(), 2.0_f64.to_bits());
    assert_eq!(rem_zero_neg.to_bits(), (-0.0_f64).to_bits());

    // 2c. FloatPolicy::Saturating finite clamping and NaN trapping:
    let sat_overflow = DirectFloatExpr::Binary {
        op: FloatBinaryOp::Mul,
        lhs: Box::new(DirectFloatExpr::Var(0)),
        rhs: Box::new(DirectFloatExpr::Const(10.0)),
    };
    let sat_pos = eval_direct_under_policy(&sat_overflow, &sat_f32_policy, FloatScalarWidth::F32, &[1.0e38]).unwrap();
    assert_eq!(sat_pos.to_bits(), f64::from(f32::MAX).to_bits());
    let sat_nan =
        eval_direct_under_policy(&DirectFloatExpr::Var(0), &sat_f32_policy, FloatScalarWidth::F32, &[f64::NAN]);
    assert_eq!(sat_nan, Err(DirectEvalError::TrappedNonFinite));

    // 3. Signed zero preservation (-0.0 vs +0.0):
    let neg_first = reduce_direct_extremum(&host_widen_policy.comparison, &[-0.0_f64, 0.0_f64]).unwrap();
    let pos_first = reduce_direct_extremum(&host_widen_policy.comparison, &[0.0_f64, -0.0_f64]).unwrap();
    assert_eq!(neg_first.score.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(neg_first.ordinal, 0);
    assert_eq!(pos_first.score.to_bits(), 0.0_f64.to_bits());
    assert_eq!(pos_first.ordinal, 0);

    // 4. Nonfinite inputs (NaN, +inf, -inf):
    let max_contract = FloatComparisonContract { direction: ExtremumDirection::Max, ..host_widen_policy.comparison };
    let min_contract = host_widen_policy.comparison;

    let nan1 = f64::from_bits(0x7ff8_0000_0000_0001);
    let nan2 = f64::from_bits(0x7ff8_0000_0000_0002);
    let all_nan = reduce_direct_extremum(&min_contract, &[nan1, nan2]).unwrap();
    assert_eq!(all_nan.score.to_bits(), nan1.to_bits());
    assert_eq!(all_nan.ordinal, 0);

    let min_nonfinite = reduce_direct_extremum(&min_contract, &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY]).unwrap();
    assert_eq!(min_nonfinite.score.to_bits(), f64::NEG_INFINITY.to_bits());
    assert_eq!(min_nonfinite.ordinal, 2);

    let max_nonfinite = reduce_direct_extremum(&max_contract, &[f64::NAN, f64::NEG_INFINITY, f64::INFINITY]).unwrap();
    assert_eq!(max_nonfinite.score.to_bits(), f64::INFINITY.to_bits());
    assert_eq!(max_nonfinite.ordinal, 2);

    // 5. Tie-breaking (equal finite scores retain first declaration-order ordinal):
    let tie = reduce_direct_extremum(&min_contract, &[4.5, 2.25, 2.25, 3.0]).unwrap();
    assert_eq!(tie.score.to_bits(), 2.25_f64.to_bits());
    assert_eq!(tie.ordinal, 1);

    // 6. Exact dyadic case where all supported policies agree bit-for-bit:
    let exact_dyadic_expr = DirectFloatExpr::Sum {
        terms: vec![
            DirectFloatExpr::Const(0.25),
            DirectFloatExpr::Const(0.5),
            DirectFloatExpr::Const(1.5),
        ],
        term_width: FloatScalarWidth::F32,
        rule: FloatSumRule::SequentialLeftToRight { accumulator_width: FloatScalarWidth::F32 },
    };
    let dyadic_host =
        eval_direct_under_policy(&exact_dyadic_expr, &host_widen_policy, FloatScalarWidth::F32, &[]).unwrap();
    let dyadic_per_op =
        eval_direct_under_policy(&exact_dyadic_expr, &per_op_f32_policy, FloatScalarWidth::F32, &[]).unwrap();
    let dyadic_f64 =
        eval_direct_under_policy(&exact_dyadic_expr, &exact_f64_policy, FloatScalarWidth::F64, &[]).unwrap();
    let dyadic_seq_f32 = eval_direct_sum(
        &[0.25, 0.5, 1.5],
        FloatSumRule::SequentialLeftToRight { accumulator_width: FloatScalarWidth::F32 },
    )
    .unwrap();
    let dyadic_tree_f32 = eval_direct_sum(
        &[0.25, 0.5, 1.5],
        FloatSumRule::DefinedHalvingTree { partials: 128, accumulator_width: FloatScalarWidth::F32 },
    )
    .unwrap();
    let dyadic_exact = eval_direct_sum(&[0.25, 0.5, 1.5], FloatSumRule::ExactDyadicF64Once).unwrap();

    let expected_bits = 2.25_f64.to_bits();
    assert_eq!(dyadic_host.to_bits(), expected_bits);
    assert_eq!(dyadic_per_op.to_bits(), expected_bits);
    assert_eq!(dyadic_f64.to_bits(), expected_bits);
    assert_eq!(dyadic_seq_f32.to_bits(), expected_bits);
    assert_eq!(dyadic_tree_f32.to_bits(), expected_bits);
    assert_eq!(dyadic_exact.to_bits(), expected_bits);
}
