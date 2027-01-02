//! Focused producer handoff tests for `MirDeviceSpaceFactorPlan` (`#3099`).

use crate::lower::control::reduction::ReductionExpr;
use crate::lower::control::reduction::space_opt::HostPlanConfig;
use crate::lower::{FunctionBuilder, KernelLowering};
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirConversionTarget, HirExpression, HirExpressionKind, HirId, HirLiteral,
    HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_mir::sexp::serde_codec::{from_sexp, to_sexp};
use radix_mir::{
    MirDeviceIntWidth, MirDeviceMembership, MirDeviceOutputBinding, MirDeviceRole, MirDeviceSpaceExtremumOp,
    MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirProgram, MirStatementKind, MirTerminatorKind, MirType,
    MirValidationContext, MirVirtualReduceDomain, validate_program,
};
use radix_types::{
    IndexExpr, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpacePredicateBinOp,
    SpacePredicateExpr, SpaceRef, TypeId, TypeTable, USER_DEF_ID_BASE,
};
use std::cell::Cell;

struct DeviceDialsFixture {
    types: TypeTable,
    int_ty: TypeId,
    float_ty: TypeId,
    space_def_id: DefId,
    space_ty: TypeId,
    point_ty: TypeId,
    a_sym: Symbol,
    b_sym: Symbol,
    c_sym: Symbol,
    next_hir_id: Cell<u32>,
}

impl DeviceDialsFixture {
    fn new() -> Self {
        let mut types = TypeTable::new();
        let int_ty = types.primitive(Primitive::Int);
        let float_ty = types.primitive(Primitive::Float);
        let space_def_id = DefId(USER_DEF_ID_BASE + 1);
        let a_sym = Symbol(10);
        let b_sym = Symbol(11);
        let c_sym = Symbol(12);
        let spec = SpaceDomainSpec {
            space_def_id,
            type_param_names: Vec::new(),
            axes: vec![
                SpaceAxisSpec {
                    def_id: DefId(USER_DEF_ID_BASE + 2),
                    origin: None,
                    name: a_sym,
                    order: 0,
                    ty: int_ty,
                    domain: SpaceAxisDomain::Values(vec![
                        SpaceAxisValue::Int(0),
                        SpaceAxisValue::Int(2),
                        SpaceAxisValue::Int(1),
                    ]),
                    extent: types.intern_index(IndexExpr::Literal(3)),
                    requires_runtime_uniqueness_check: false,
                },
                SpaceAxisSpec {
                    def_id: DefId(USER_DEF_ID_BASE + 3),
                    origin: None,
                    name: b_sym,
                    order: 1,
                    ty: int_ty,
                    domain: SpaceAxisDomain::Values(vec![
                        SpaceAxisValue::Int(0),
                        SpaceAxisValue::Int(1),
                        SpaceAxisValue::Int(3),
                    ]),
                    extent: types.intern_index(IndexExpr::Literal(3)),
                    requires_runtime_uniqueness_check: false,
                },
                SpaceAxisSpec {
                    def_id: DefId(USER_DEF_ID_BASE + 4),
                    origin: None,
                    name: c_sym,
                    order: 2,
                    ty: int_ty,
                    domain: SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(2)]),
                    extent: types.intern_index(IndexExpr::Literal(2)),
                    requires_runtime_uniqueness_check: false,
                },
            ],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::bool(true),
        };
        types.register_space_domain(space_def_id, spec);
        let space_ty = types.space(space_def_id);
        let point_ty = types.point(SpaceRef::Named(space_def_id));
        Self {
            types,
            int_ty,
            float_ty,
            space_def_id,
            space_ty,
            point_ty,
            a_sym,
            b_sym,
            c_sym,
            next_hir_id: Cell::new(1000),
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

    fn int_lit(&self, value: u64) -> HirExpression {
        self.expr(HirExpressionKind::Literal(HirLiteral::Int(value)), Some(self.int_ty))
    }

    fn point_field(&self, point_def: DefId, axis_sym: Symbol) -> HirExpression {
        let point = self.expr(HirExpressionKind::Path(point_def), Some(self.point_ty));
        self.expr(HirExpressionKind::Field(Box::new(point), axis_sym), Some(self.int_ty))
    }

    fn bin(&self, op: HirBinOp, lhs: HirExpression, rhs: HirExpression) -> HirExpression {
        self.expr(HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)), Some(self.int_ty))
    }

    fn dials_quadratic_body(&self, point_def: DefId) -> HirBlock {
        // (a + b + c - 4)^2 + (2*a - b + 2*c - 1)^2
        let a = self.point_field(point_def, self.a_sym);
        let b = self.point_field(point_def, self.b_sym);
        let c = self.point_field(point_def, self.c_sym);
        let r1 = self.bin(
            HirBinOp::Sub,
            self.bin(HirBinOp::Add, self.bin(HirBinOp::Add, a.clone(), b.clone()), c.clone()),
            self.int_lit(4),
        );
        let two_a = self.bin(HirBinOp::Mul, self.int_lit(2), a);
        let two_c = self.bin(HirBinOp::Mul, self.int_lit(2), c);
        let r2 = self.bin(
            HirBinOp::Sub,
            self.bin(HirBinOp::Add, self.bin(HirBinOp::Sub, two_a, b), two_c),
            self.int_lit(1),
        );
        let sq1 = self.bin(HirBinOp::Mul, r1.clone(), r1);
        let sq2 = self.bin(HirBinOp::Mul, r2.clone(), r2);
        let score = self.bin(HirBinOp::Add, sq1, sq2);
        HirBlock::simple(
            vec![HirStatement {
                id: self.hir_id(),
                kind: HirStatementKind::Return(Some(score)),
                span: Span::default(),
            }],
            None,
            Span::default(),
        )
    }

    fn lower_device_virtual(
        &self,
        op: HirReductionOp,
        result_ty: TypeId,
        point_def: DefId,
        body: &HirBlock,
        max_scratch_bytes: Option<u64>,
    ) -> (MirProgram, MirVirtualReduceDomain) {
        self.lower_device_virtual_custom(
            self.space_def_id,
            self.space_ty,
            op,
            result_ty,
            &[],
            Some((point_def, Symbol(50))),
            None,
            body,
            None,
            false,
            max_scratch_bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_device_virtual_custom(
        &self,
        space_def_id: DefId,
        space_ty: TypeId,
        op: HirReductionOp,
        result_ty: TypeId,
        coordinates: &[(DefId, Symbol)],
        binding: Option<(DefId, Symbol)>,
        conversion: Option<&[HirStatement]>,
        body: &HirBlock,
        identity: Option<&HirExpression>,
        mutable: bool,
        max_scratch_bytes: Option<u64>,
    ) -> (MirProgram, MirVirtualReduceDomain) {
        let span = Span::default();
        let source = self.expr(HirExpressionKind::Path(space_def_id), Some(space_ty));
        let inner_shell = self.expr(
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
                mutable,
                prelude: Vec::new(),
                raw_binding: None,
            },
            Some(result_ty),
        );
        let shell = if mutable {
            self.expr(
                HirExpressionKind::Conversion {
                    source: Box::new(inner_shell),
                    target: HirConversionTarget::Type(result_ty),
                    params: Vec::new(),
                    recovery: None,
                    route: None,
                    implicit: None,
                },
                Some(result_ty),
            )
        } else {
            inner_shell
        };
        let conversion_pair = conversion.map(|prelude| (prelude, None));
        let reduction = ReductionExpr {
            op,
            source: &source,
            lockstep: &[],
            coordinates,
            group: None,
            filum: None,
            binding: binding.as_ref(),
            filter: None,
            body: Some(body),
            identity,
            conversion: conversion_pair,
            expr: &shell,
        };

        let mut builder = FunctionBuilder::new(&self.types);
        builder.context.kernel_lowering = KernelLowering::Device;
        builder.device.role = Some(MirDeviceRole::Kernel);
        if let Some(budget) = max_scratch_bytes {
            builder.space_opt_plan_config = HostPlanConfig { max_scratch_bytes: budget, bounded_counters: None };
        }
        let entry = builder.fresh_block(span);
        builder.switch_to(entry);
        let result_operand = builder
            .lower_virtual_space_reduction(reduction, true)
            .expect("virtual space reduction lowers cleanly");
        assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
        builder.terminate_current(MirTerminatorKind::Return(Some(result_operand)), span);
        let blocks = builder.finish_blocks();
        let synthetics = builder.take_synthetic_functions();

        let main_fn = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: builder.storage.params,
            locals: builder
                .storage
                .locals
                .into_iter()
                .map(|decl| MirLocal {
                    id: decl.id,
                    name: decl.name,
                    ty: decl.ty,
                    mutable: decl.mutable,
                    span: decl.span,
                })
                .collect(),
            temps: builder.temps,
            blocks,
            return_ty: MirType::semantic(result_ty),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        };
        let mut functions = vec![main_fn];
        functions.extend(synthetics);
        let program = MirProgram { functions };
        let ctx = MirValidationContext::new(&self.types);
        validate_program(&program, &ctx).unwrap_or_else(|errs| panic!("lowered device MIR must validate: {errs:?}"));

        let domain = program.functions[0]
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|stmt| match &stmt.kind {
                MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                    MirIntrinsic::ThreadReduce(thread) => thread.virtual_domain.clone(),
                    _ => None,
                },
                _ => None,
            })
            .expect("ThreadReduce with virtual_domain present");
        (program, domain)
    }
}

#[test]
fn space_opt_6_1_dials_scalar_min_and_argmin_emit_validated_device_factor_plans() {
    let fx = DeviceDialsFixture::new();
    let point_def = DefId(200);
    let body = fx.dials_quadratic_body(point_def);

    for (op, result_ty, expected_op, expected_binding) in [
        (
            HirReductionOp::Min,
            fx.int_ty,
            MirDeviceSpaceExtremumOp::Min,
            MirDeviceOutputBinding::ScalarScore { output_width: MirDeviceIntWidth::I64, has_fallback: false },
        ),
        (
            HirReductionOp::ArgMin,
            fx.point_ty,
            MirDeviceSpaceExtremumOp::ArgMin,
            MirDeviceOutputBinding::ArgPointCoordinates { rank: 3 },
        ),
    ] {
        let (program, domain) = fx.lower_device_virtual(op, result_ty, point_def, &body, None);
        let plan = domain
            .integer_factor_plan
            .expect("Dials quadratic must admit a device factor plan");
        assert_eq!(plan.op, expected_op);
        assert_eq!(plan.output_binding, expected_binding);
        assert_eq!(plan.ordered_extents, vec![3, 3, 2]);
        assert_eq!(plan.membership, MirDeviceMembership::Unconstrained);
        assert_eq!(plan.unary.len(), 3);
        assert_eq!(plan.pairs.len(), 3);
        assert_eq!(plan.scratch.logical_cell_count, 30);

        let sexp = to_sexp(&program).expect("encode lowered MIR program");
        let decoded: MirProgram = from_sexp(sexp).expect("decode lowered MIR program");
        assert_eq!(decoded, program);
    }
}

#[test]
fn space_opt_6_1_cubic_3_axis_product_declines_cleanly_to_ordinary_device_mir() {
    let fx = DeviceDialsFixture::new();
    let point_def = DefId(201);
    let a = fx.point_field(point_def, fx.a_sym);
    let b = fx.point_field(point_def, fx.b_sym);
    let c = fx.point_field(point_def, fx.c_sym);
    let cubic = fx.bin(HirBinOp::Mul, fx.bin(HirBinOp::Mul, a, b), c);
    let body = HirBlock::simple(
        vec![HirStatement { id: fx.hir_id(), kind: HirStatementKind::Return(Some(cubic)), span: Span::default() }],
        None,
        Span::default(),
    );

    let (_program, domain) = fx.lower_device_virtual(HirReductionOp::Min, fx.int_ty, point_def, &body, None);
    assert!(
        domain.integer_factor_plan.is_none(),
        "3-axis cubic score must decline cleanly to ordinary device MIR"
    );
}

#[test]
fn space_opt_6_1_float_and_tight_scratch_decline_cleanly_to_ordinary_device_mir() {
    let fx = DeviceDialsFixture::new();
    let point_def = DefId(202);
    let body = fx.dials_quadratic_body(point_def);

    // Scratch budget below 30 cells declines cleanly.
    let (_program, tight_domain) = fx.lower_device_virtual(HirReductionOp::Min, fx.int_ty, point_def, &body, Some(16));
    assert!(tight_domain.integer_factor_plan.is_none());

    // Floating-point term declines cleanly.
    let float_lit = fx.expr(HirExpressionKind::Literal(HirLiteral::Float(2.5)), Some(fx.float_ty));
    let float_body = HirBlock::simple(
        vec![HirStatement { id: fx.hir_id(), kind: HirStatementKind::Return(Some(float_lit)), span: Span::default() }],
        None,
        Span::default(),
    );
    let (_program, float_domain) =
        fx.lower_device_virtual(HirReductionOp::Min, fx.float_ty, point_def, &float_body, None);
    assert!(float_domain.integer_factor_plan.is_none());
}

#[test]
fn space_opt_6_1_coordinate_binder_uniqueness_check_and_mutable_conversion_decline() {
    let mut fx = DeviceDialsFixture::new();
    let point_def = DefId(203);
    let coord0 = DefId(300);
    let coord1 = DefId(301);
    let coord2 = DefId(302);
    let coords = [(coord0, Symbol(60)), (coord1, Symbol(61)), (coord2, Symbol(62))];

    // 1. Body reading dense coordinate binder `coord0` declines cleanly.
    let coord_expr = fx.expr(HirExpressionKind::Path(coord0), Some(fx.int_ty));
    let a = fx.point_field(point_def, fx.a_sym);
    let sum = fx.bin(HirBinOp::Add, coord_expr, a);
    let coord_body = HirBlock::simple(
        vec![HirStatement { id: fx.hir_id(), kind: HirStatementKind::Return(Some(sum)), span: Span::default() }],
        None,
        Span::default(),
    );
    let (_prog, coord_domain) = fx.lower_device_virtual_custom(
        fx.space_def_id,
        fx.space_ty,
        HirReductionOp::Min,
        fx.int_ty,
        &coords,
        Some((point_def, Symbol(50))),
        None,
        &coord_body,
        None,
        false,
        None,
    );
    assert!(
        coord_domain.integer_factor_plan.is_none(),
        "body reading dense coordinate binder must decline to ordinary device MIR"
    );

    // 2. Conversion-wrapped `mutable: true` reduction declines cleanly.
    let quad_body = fx.dials_quadratic_body(point_def);
    let (_prog, mut_domain) = fx.lower_device_virtual_custom(
        fx.space_def_id,
        fx.space_ty,
        HirReductionOp::Min,
        fx.int_ty,
        &[],
        Some((point_def, Symbol(50))),
        None,
        &quad_body,
        None,
        true,
        None,
    );
    assert!(
        mut_domain.integer_factor_plan.is_none(),
        "Conversion-wrapped mutable reduction must decline cleanly"
    );

    // 3. Space axis with `requires_runtime_uniqueness_check: true` declines cleanly.
    let unique_space_id = DefId(USER_DEF_ID_BASE + 50);
    let mut unique_spec = fx.types.space_domain(fx.space_def_id).unwrap().clone();
    unique_spec.space_def_id = unique_space_id;
    unique_spec.axes[0].requires_runtime_uniqueness_check = true;
    fx.types.register_space_domain(unique_space_id, unique_spec);
    let unique_space_ty = fx.types.space(unique_space_id);
    let (_prog, unique_domain) = fx.lower_device_virtual_custom(
        unique_space_id,
        unique_space_ty,
        HirReductionOp::Min,
        fx.int_ty,
        &[],
        Some((point_def, Symbol(50))),
        None,
        &quad_body,
        None,
        false,
        None,
    );
    assert!(
        unique_domain.integer_factor_plan.is_none(),
        "space with requires_runtime_uniqueness_check must decline cleanly"
    );
}

#[test]
fn space_opt_6_1_predicate_helper_space_admits_validated_plan() {
    let mut fx = DeviceDialsFixture::new();
    let pred_space_id = DefId(USER_DEF_ID_BASE + 60);
    let mut pred_spec = fx.types.space_domain(fx.space_def_id).unwrap().clone();
    pred_spec.space_def_id = pred_space_id;
    pred_spec.predicate = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::NotEq,
        lhs: Box::new(SpacePredicateExpr::Axis(0)),
        rhs: Box::new(SpacePredicateExpr::Axis(1)),
    };
    fx.types.register_space_domain(pred_space_id, pred_spec);
    let pred_space_ty = fx.types.space(pred_space_id);

    let point_def = DefId(204);
    let body = fx.dials_quadratic_body(point_def);
    let (_program, domain) = fx.lower_device_virtual_custom(
        pred_space_id,
        pred_space_ty,
        HirReductionOp::Min,
        fx.int_ty,
        &[],
        Some((point_def, Symbol(50))),
        None,
        &body,
        None,
        false,
        None,
    );
    let plan = domain
        .integer_factor_plan
        .expect("guarded 0-capture predicate space should admit a validated device factor plan");
    assert_eq!(plan.membership, MirDeviceMembership::PredicateHelper { predicate_captures: 0 });
}

#[test]
fn space_opt_6_1_fallback_constant_admits_valid_int_and_declines_bad_fallback() {
    let fx = DeviceDialsFixture::new();
    let point_def = DefId(205);
    let body = fx.dials_quadratic_body(point_def);

    // 1. Valid integer fallback constant admits ScalarScore { has_fallback: true }.
    let good_fallback = fx.int_lit(42);
    let (_program, fb_domain) = fx.lower_device_virtual_custom(
        fx.space_def_id,
        fx.space_ty,
        HirReductionOp::Min,
        fx.int_ty,
        &[],
        Some((point_def, Symbol(50))),
        None,
        &body,
        Some(&good_fallback),
        false,
        None,
    );
    assert!(fb_domain.has_fallback);
    let plan = fb_domain
        .integer_factor_plan
        .expect("valid integer fallback must admit a device factor plan");
    assert_eq!(
        plan.output_binding,
        MirDeviceOutputBinding::ScalarScore { output_width: MirDeviceIntWidth::I64, has_fallback: true }
    );

    // 2. Out-of-range UInt fallback declines cleanly.
    let huge_fallback = fx.expr(HirExpressionKind::Literal(HirLiteral::Int(u64::MAX)), Some(fx.int_ty));
    let (_program, huge_domain) = fx.lower_device_virtual_custom(
        fx.space_def_id,
        fx.space_ty,
        HirReductionOp::Min,
        fx.int_ty,
        &[],
        Some((point_def, Symbol(50))),
        None,
        &body,
        Some(&huge_fallback),
        false,
        None,
    );
    assert!(huge_domain.integer_factor_plan.is_none());

    // 3. Float fallback on integer Min declines cleanly.
    let float_fallback = fx.expr(HirExpressionKind::Literal(HirLiteral::Float(1.5)), Some(fx.float_ty));
    let (_program, float_fb_domain) = fx.lower_device_virtual_custom(
        fx.space_def_id,
        fx.space_ty,
        HirReductionOp::Min,
        fx.int_ty,
        &[],
        Some((point_def, Symbol(50))),
        None,
        &body,
        Some(&float_fallback),
        false,
        None,
    );
    assert!(float_fb_domain.integer_factor_plan.is_none());
}
