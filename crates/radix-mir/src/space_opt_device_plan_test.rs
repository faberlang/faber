//! Focused tests for `MirDeviceSpaceFactorPlan` validation, S-exp round-trip, and dumping.

use crate::sexp::serde_codec::{from_sexp, to_sexp};
use crate::{
    MirBlock, MirBlockId, MirConstant, MirDeviceAxisDomain, MirDeviceConstantFactor,
    MirDeviceFactorCapture, MirDeviceFactorCaptureKind, MirDeviceFactorSlice, MirDeviceFactorTerm,
    MirDeviceIntRange, MirDeviceIntWidth, MirDeviceMembership, MirDeviceOutputBinding,
    MirDevicePairFactor, MirDeviceRowAxisIndexMode, MirDeviceScratchLimits,
    MirDeviceSpaceExtremumOp, MirDeviceSpaceFactorPlan, MirDeviceTieBreak, MirDeviceUnaryFactor,
    MirFactorCaptureId, MirFilumCoordinate, MirFilumForm, MirFilumReduceOp, MirFunction,
    MirFunctionId, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode,
    MirPlace, MirProgram, MirReduceOp, MirRuntimeCall, MirScanOp, MirScanTotal, MirStatement,
    MirStatementKind, MirTerminator, MirTerminatorKind, MirType, MirValidationContext,
    MirVirtualReduceDomain, dump_program, validate_program,
};
use radix_hir::DefId;
use radix_lexer::{Span, Symbol};
use radix_types::{
    AccessMarker, IndexExpr, NumericWidth, Primitive, SpaceAxisDomain, SpaceAxisSpec,
    SpaceAxisValue, SpaceDomainSpec, SpacePredicateExpr, SpaceRef, Type, TypeTable,
    USER_DEF_ID_BASE,
};

struct DialsMirFixture {
    types: TypeTable,
    i64_ty: MirType,
    bool_ty: MirType,
    point_ty: MirType,
}

impl DialsMirFixture {
    fn new() -> Self {
        let mut types = TypeTable::new();
        let int_id = types.primitive(Primitive::Int);
        let bool_id = types.primitive(Primitive::Bool);
        let space_id = DefId(USER_DEF_ID_BASE + 1);
        let spec = SpaceDomainSpec {
            space_def_id: space_id,
            type_param_names: Vec::new(),
            axes: vec![
                SpaceAxisSpec {
                    def_id: DefId(USER_DEF_ID_BASE + 2),
                    origin: None,
                    name: radix_lexer::Symbol(1),
                    order: 0,
                    ty: int_id,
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
                    name: radix_lexer::Symbol(2),
                    order: 1,
                    ty: int_id,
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
                    name: radix_lexer::Symbol(3),
                    order: 2,
                    ty: int_id,
                    domain: SpaceAxisDomain::Values(vec![
                        SpaceAxisValue::Int(0),
                        SpaceAxisValue::Int(2),
                    ]),
                    extent: types.intern_index(IndexExpr::Literal(2)),
                    requires_runtime_uniqueness_check: false,
                },
            ],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::bool(true),
        };
        types.register_space_domain(space_id, spec);
        let point_id = types.point(SpaceRef::Named(space_id));
        Self {
            types,
            i64_ty: MirType::semantic(int_id),
            bool_ty: MirType::semantic(bool_id),
            point_ty: MirType::semantic(point_id),
        }
    }

    fn valid_dials_plan(&self, is_arg: bool) -> MirDeviceSpaceFactorPlan {
        // Dials [3, 3, 2]: 1 constant + (3 + 3 + 2) unary + (9 + 6 + 6) pairs = 30 cells.
        let (op, output_binding) = if is_arg {
            (
                MirDeviceSpaceExtremumOp::ArgMin,
                MirDeviceOutputBinding::ArgPointCoordinates { rank: 3 },
            )
        } else {
            (
                MirDeviceSpaceExtremumOp::Min,
                MirDeviceOutputBinding::ScalarScore {
                    output_width: MirDeviceIntWidth::I64,
                    has_fallback: false,
                },
            )
        };
        let slice = |offset_cells: u64, len_cells: u64| MirDeviceFactorSlice {
            offset_cells,
            len_cells,
            offset_bytes: offset_cells * 8,
            len_bytes: len_cells * 8,
        };
        MirDeviceSpaceFactorPlan {
            op,
            tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
            output_binding,
            ordered_extents: vec![3, 3, 2],
            coordinate_locals: vec![MirLocalId(0), MirLocalId(1), MirLocalId(2)],
            term_binder: MirLocalId(3),
            axis_domains: vec![
                MirDeviceAxisDomain::ExplicitValues(vec![0, 2, 1]),
                MirDeviceAxisDomain::ExplicitValues(vec![0, 1, 3]),
                MirDeviceAxisDomain::ExplicitValues(vec![0, 2]),
            ],
            membership: MirDeviceMembership::Unconstrained,
            captures: Vec::new(),
            table_cell_width: MirDeviceIntWidth::I64,
            accumulator_width: MirDeviceIntWidth::I64,
            device_max_bits: 64,
            proven_score_range: MirDeviceIntRange { lo: -73, hi: 200 },
            proven_intermediate_hull: MirDeviceIntRange { lo: -100, hi: 300 },
            constant: MirDeviceConstantFactor {
                slice: slice(0, 1),
                terms: vec![MirDeviceFactorTerm::Constant { value: 17 }],
                proven_range: MirDeviceIntRange { lo: 17, hi: 17 },
            },
            unary: vec![
                MirDeviceUnaryFactor {
                    axis: 0,
                    extent: 3,
                    slice: slice(1, 3),
                    terms: vec![
                        MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: 5 },
                        MirDeviceFactorTerm::AxisLinear {
                            axis: 0,
                            coeff: -12,
                        },
                    ],
                    proven_range: MirDeviceIntRange { lo: -24, hi: 20 },
                },
                MirDeviceUnaryFactor {
                    axis: 1,
                    extent: 3,
                    slice: slice(4, 3),
                    terms: vec![
                        MirDeviceFactorTerm::AxisSquare { axis: 1, coeff: 2 },
                        MirDeviceFactorTerm::AxisLinear { axis: 1, coeff: -6 },
                    ],
                    proven_range: MirDeviceIntRange { lo: -18, hi: 18 },
                },
                MirDeviceUnaryFactor {
                    axis: 2,
                    extent: 2,
                    slice: slice(7, 2),
                    terms: vec![
                        MirDeviceFactorTerm::AxisSquare { axis: 2, coeff: 5 },
                        MirDeviceFactorTerm::AxisLinear {
                            axis: 2,
                            coeff: -12,
                        },
                    ],
                    proven_range: MirDeviceIntRange { lo: -24, hi: 20 },
                },
            ],
            pairs: vec![
                MirDevicePairFactor {
                    left_axis: 0,
                    right_axis: 1,
                    left_extent: 3,
                    right_extent: 3,
                    slice: slice(9, 9),
                    terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                        left_axis: 0,
                        right_axis: 1,
                        coeff: -2,
                    }],
                    proven_range: MirDeviceIntRange { lo: -12, hi: 6 },
                },
                MirDevicePairFactor {
                    left_axis: 0,
                    right_axis: 2,
                    left_extent: 3,
                    right_extent: 2,
                    slice: slice(18, 6),
                    terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                        left_axis: 0,
                        right_axis: 2,
                        coeff: 10,
                    }],
                    proven_range: MirDeviceIntRange { lo: 0, hi: 40 },
                },
                MirDevicePairFactor {
                    left_axis: 1,
                    right_axis: 2,
                    left_extent: 3,
                    right_extent: 2,
                    slice: slice(24, 6),
                    terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                        left_axis: 1,
                        right_axis: 2,
                        coeff: -2,
                    }],
                    proven_range: MirDeviceIntRange { lo: -12, hi: 6 },
                },
            ],
            scratch: MirDeviceScratchLimits {
                cell_size_bytes: 8,
                alignment_bytes: 8,
                max_scratch_bytes: 1_048_576,
                max_address_bytes: u64::from(u32::MAX),
                logical_cell_count: 30,
                padded_total_bytes: 240,
            },
        }
    }

    fn build_virtual_grid_program(
        &self,
        is_arg: bool,
        plan: Option<MirDeviceSpaceFactorPlan>,
    ) -> MirProgram {
        let span = Span::default();
        let ret_ty = if is_arg { self.point_ty } else { self.i64_ty };
        let reduce_op = if is_arg {
            MirReduceOp::ArgMin
        } else {
            MirReduceOp::Min
        };
        let make_param = |id: u32, ty: MirType| MirParam {
            local: MirLocalId(id),
            name: None,
            ty,
            mode: MirParamMode::Owned,
            span,
        };
        let make_local = |id: u32, ty: MirType| MirLocal {
            id: MirLocalId(id),
            name: None,
            ty,
            mutable: false,
            span,
        };
        let term_fn = MirFunction {
            id: MirFunctionId(1),
            source: None,
            name: None,
            params: vec![
                make_param(0, self.i64_ty),
                make_param(1, self.i64_ty),
                make_param(2, self.i64_ty),
                make_param(3, self.i64_ty),
            ],
            locals: vec![
                make_local(0, self.i64_ty),
                make_local(1, self.i64_ty),
                make_local(2, self.i64_ty),
                make_local(3, self.i64_ty),
            ],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        0,
                    )))),
                    span,
                },
                span,
            }],
            return_ty: self.i64_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        };
        let pred_fn = MirFunction {
            id: MirFunctionId(2),
            source: None,
            name: None,
            params: vec![
                make_param(0, self.i64_ty),
                make_param(1, self.i64_ty),
                make_param(2, self.i64_ty),
                make_param(3, self.i64_ty),
            ],
            locals: vec![
                make_local(0, self.i64_ty),
                make_local(1, self.i64_ty),
                make_local(2, self.i64_ty),
                make_local(3, self.i64_ty),
            ],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Bool(
                        true,
                    )))),
                    span,
                },
                span,
            }],
            return_ty: self.bool_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        };
        let filum = MirFilumReduceOp {
            virtual_domain: Some(MirVirtualReduceDomain {
                extents: vec![3, 3, 2],
                has_fallback: false,
                predicate_captures: 0,
                integer_factor_plan: plan,
            }),
            ordered: false,
            op: reduce_op,
            form: MirFilumForm::Grid,
            filum_binder: None,
            term_binder: MirLocalId(3),
            term_binder_name: None,
            coordinates: vec![
                MirFilumCoordinate {
                    local: MirLocalId(0),
                    name: None,
                },
                MirFilumCoordinate {
                    local: MirLocalId(1),
                    name: None,
                },
                MirFilumCoordinate {
                    local: MirLocalId(2),
                    name: None,
                },
            ],
            lane_width: 256,
            term_body: Vec::new(),
            term_captures: Some(0),
            term_result: MirLocalId(3),
            term_ty: self.i64_ty,
            group: None,
        };
        let entry_fn = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![make_local(0, ret_ty)],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::ThreadReduce(filum),
                            args: vec![
                                MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
                                MirOperand::Constant(MirConstant::Function(MirFunctionId(2))),
                            ],
                            return_ty: ret_ty,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                    span,
                },
                span,
            }],
            return_ty: ret_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        };
        MirProgram {
            functions: vec![entry_fn, term_fn, pred_fn],
        }
    }
}

#[test]
fn space_opt_6_1_roundtrips_scalar_min_and_arg_extremum_descriptors() {
    let fx = DialsMirFixture::new();
    let ctx = MirValidationContext::new(&fx.types);

    for is_arg in [false, true] {
        let plan = fx.valid_dials_plan(is_arg);
        let program = fx.build_virtual_grid_program(is_arg, Some(plan));
        validate_program(&program, &ctx)
            .unwrap_or_else(|errs| panic!("expected valid plan (is_arg={is_arg}): {errs:?}"));

        let sexp = to_sexp(&program).expect("encode MIR program");
        let text = sexp.to_string_compact();
        for forbidden in ["0x", "ptr", "host_addr", "invocation_id"] {
            assert!(
                !text.contains(forbidden),
                "serialized factor plan must not contain `{forbidden}`: {text}"
            );
        }
        let decoded: MirProgram = from_sexp(sexp.clone()).expect("decode MIR program");
        assert_eq!(decoded, program);
        assert_eq!(to_sexp(&decoded).expect("re-encode"), sexp);

        let dump_some = dump_program(&program);
        assert!(
            dump_some.contains("factor_plan("),
            "expected factor_plan summary in dump:\n{dump_some}"
        );
        assert!(dump_some.contains("cells=30 bytes=240"), "{dump_some}");

        let baseline = fx.build_virtual_grid_program(is_arg, None);
        let dump_none = dump_program(&baseline);
        assert!(!dump_none.contains("factor_plan("), "{dump_none}");
    }
}

#[test]
fn space_opt_6_1_rejects_malformed_extents_pairs_buffers_and_narrowed_accumulator() {
    let fx = DialsMirFixture::new();
    let ctx = MirValidationContext::new(&fx.types);
    let base = fx.valid_dials_plan(false);

    // 1. Swap unequal extents [3, 3, 2] -> [2, 3, 3]
    let mut swapped_extents = base.clone();
    swapped_extents.ordered_extents = vec![2, 3, 3];
    assert!(
        validate_program(
            &fx.build_virtual_grid_program(false, Some(swapped_extents)),
            &ctx
        )
        .is_err()
    );

    // 2. Swap coordinate binder locals
    let mut swapped_coords = base.clone();
    swapped_coords.coordinate_locals.swap(0, 1);
    assert!(
        validate_program(
            &fx.build_virtual_grid_program(false, Some(swapped_coords)),
            &ctx
        )
        .is_err()
    );

    // 3. Duplicate a pair (0, 1)
    let mut dup_pair = base.clone();
    let dup = dup_pair.pairs[0].clone();
    dup_pair.pairs.insert(1, dup);
    assert!(validate_program(&fx.build_virtual_grid_program(false, Some(dup_pair)), &ctx).is_err());

    // 4. Reverse a pair (1, 0)
    let mut rev_pair = base.clone();
    rev_pair.pairs[0].left_axis = 1;
    rev_pair.pairs[0].right_axis = 0;
    assert!(validate_program(&fx.build_virtual_grid_program(false, Some(rev_pair)), &ctx).is_err());

    // 5. Out-of-range capture / buffer ID in a term and out-of-range term_capture_index
    let mut bad_term_cap = base.clone();
    bad_term_cap
        .constant
        .terms
        .push(MirDeviceFactorTerm::ScalarCapture {
            capture: MirFactorCaptureId(99),
            coeff: 1,
        });
    assert!(
        validate_program(
            &fx.build_virtual_grid_program(false, Some(bad_term_cap)),
            &ctx
        )
        .is_err()
    );

    let mut bad_cap_idx = base.clone();
    bad_cap_idx.captures.push(MirDeviceFactorCapture {
        id: MirFactorCaptureId(0),
        term_capture_index: 5,
        param_local: MirLocalId(99),
        kind: MirDeviceFactorCaptureKind::Scalar {
            width: MirDeviceIntWidth::I64,
        },
    });
    assert!(
        validate_program(
            &fx.build_virtual_grid_program(false, Some(bad_cap_idx)),
            &ctx
        )
        .is_err()
    );

    // 6. Narrow unsafe accumulator (I64 -> I32 when proven ranges exceed i32::MAX)
    let mut narrowed_acc = base.clone();
    narrowed_acc.accumulator_width = MirDeviceIntWidth::I32;
    narrowed_acc.unary[0].proven_range = MirDeviceIntRange {
        lo: 0,
        hi: i64::from(i32::MAX),
    };
    narrowed_acc.unary[1].proven_range = MirDeviceIntRange {
        lo: 0,
        hi: i64::from(i32::MAX),
    };
    narrowed_acc.proven_intermediate_hull = MirDeviceIntRange {
        lo: 0,
        hi: i64::from(i32::MAX),
    };
    narrowed_acc.proven_score_range = MirDeviceIntRange { lo: 0, hi: 10 };
    assert!(
        validate_program(
            &fx.build_virtual_grid_program(false, Some(narrowed_acc)),
            &ctx
        )
        .is_err()
    );

    // 7. Scratch budget overflow
    let mut scratch_overflow = base.clone();
    scratch_overflow.scratch.max_scratch_bytes = 239;
    assert!(
        validate_program(
            &fx.build_virtual_grid_program(false, Some(scratch_overflow)),
            &ctx
        )
        .is_err()
    );

    // 8. Address limit overflow / misaligned or overlapping slices
    let mut addr_overflow = base.clone();
    addr_overflow.scratch.max_address_bytes = u64::from(u32::MAX) + 1;
    assert!(
        validate_program(
            &fx.build_virtual_grid_program(false, Some(addr_overflow)),
            &ctx
        )
        .is_err()
    );

    let mut overlapping = base;
    overlapping.unary[0].slice.offset_bytes = 0;
    assert!(
        validate_program(
            &fx.build_virtual_grid_program(false, Some(overlapping)),
            &ctx
        )
        .is_err()
    );
}

#[test]
fn space_opt_6_1_preserves_ordinary_virtual_grid_and_scan_validation() {
    let mut fx = DialsMirFixture::new();
    let span = Span::default();

    // 1. Virtual grid with integer_factor_plan: None (optimizer decline) passes.
    let decline_prog = fx.build_virtual_grid_program(false, None);
    let ctx = MirValidationContext::new(&fx.types);
    validate_program(&decline_prog, &ctx).expect("optimizer decline None validates");

    // 2. Malformed Some(plan) is rejected while None passes.
    let mut malformed = fx.valid_dials_plan(false);
    malformed.ordered_extents = vec![0, 3, 2];
    let bad_prog = fx.build_virtual_grid_program(false, Some(malformed));
    assert!(validate_program(&bad_prog, &ctx).is_err());

    // 3. Ordinary tensor grid fold and ordinary scan remain valid.
    let i32_id = fx.types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i32_ty = MirType::semantic(i32_id);
    let len4 = fx.types.intern_index(IndexExpr::Literal(4));
    let tensor_id = fx.types.tensor_with_shape(i32_id, len4);
    let tensor_ty = MirType::semantic(tensor_id);

    let grid_term_fn = MirFunction {
        id: MirFunctionId(10),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: i32_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: i32_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: i32_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: i32_ty,
                mutable: false,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        return_ty: i32_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let ordinary_grid = MirFilumReduceOp {
        virtual_domain: None,
        ordered: false,
        op: MirReduceOp::Sum,
        form: MirFilumForm::Grid,
        filum_binder: None,
        term_binder: MirLocalId(1),
        term_binder_name: None,
        coordinates: vec![MirFilumCoordinate {
            local: MirLocalId(0),
            name: None,
        }],
        lane_width: 256,
        term_body: Vec::new(),
        term_captures: Some(0),
        term_result: MirLocalId(1),
        term_ty: i32_ty,
        group: None,
    };
    let scan_op = MirScanOp {
        ordered: false,
        op: MirReduceOp::Sum,
        total: MirScanTotal::Inclusive,
        reverse: false,
        rank: 1,
        term_ty: i32_ty,
        result_element_ty: i32_ty,
        term_captures: 0,
        group: None,
    };
    let caller = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: tensor_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: i32_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: tensor_ty,
                mutable: true,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::ThreadReduce(ordinary_grid),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Constant(MirConstant::Int(4)),
                                MirOperand::Constant(MirConstant::Function(MirFunctionId(10))),
                            ],
                            return_ty: i32_ty,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Scan(scan_op),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Constant(MirConstant::Function(MirFunctionId(10))),
                            ],
                            return_ty: tensor_ty,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        return_ty: i32_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let ordinary_prog = MirProgram {
        functions: vec![caller, grid_term_fn],
    };
    let ctx2 = MirValidationContext::new(&fx.types);
    validate_program(&ordinary_prog, &ctx2)
        .expect("ordinary tensor grid fold and scan remain valid");
}

#[test]
fn space_opt_6_1_rejects_forged_ranges_and_masked_intermediate_overflows() {
    let fx = DialsMirFixture::new();
    let ctx = MirValidationContext::new(&fx.types);
    let base = fx.valid_dials_plan(false);

    // 1. Forged shrunken proven_range smaller than scalar-only poly_iv (17 > 16).
    let mut forged_const = base.clone();
    forged_const.constant.proven_range = MirDeviceIntRange { lo: 0, hi: 16 };
    assert!(
        validate_program(
            &fx.build_virtual_grid_program(false, Some(forged_const)),
            &ctx
        )
        .is_err()
    );

    let mut forged_unary = base.clone();
    forged_unary.unary[0].proven_range = MirDeviceIntRange { lo: -24, hi: 19 };
    assert!(
        validate_program(
            &fx.build_virtual_grid_program(false, Some(forged_unary)),
            &ctx
        )
        .is_err()
    );

    // 2. PredicateHelper plan must STILL enforce scalar-only polynomial overflow checks.
    let mut pred_overflow = base.clone();
    pred_overflow.membership = MirDeviceMembership::PredicateHelper {
        predicate_captures: 0,
    };
    pred_overflow.table_cell_width = MirDeviceIntWidth::I32;
    pred_overflow.accumulator_width = MirDeviceIntWidth::I32;
    pred_overflow.scratch.cell_size_bytes = 4;
    pred_overflow.scratch.alignment_bytes = 4;
    for slice in std::iter::once(&mut pred_overflow.constant.slice)
        .chain(pred_overflow.unary.iter_mut().map(|u| &mut u.slice))
        .chain(pred_overflow.pairs.iter_mut().map(|p| &mut p.slice))
    {
        slice.offset_bytes = slice.offset_cells * 4;
        slice.len_bytes = slice.len_cells * 4;
    }
    pred_overflow.scratch.padded_total_bytes = 30 * 4;
    pred_overflow.axis_domains[0] = MirDeviceAxisDomain::Range {
        start: 100_000,
        step: 1,
        len: 3,
    };
    pred_overflow.unary[0].terms = vec![MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: 1 }];
    assert!(
        validate_program(
            &fx.build_virtual_grid_program(false, Some(pred_overflow.clone())),
            &ctx
        )
        .is_err()
    );

    // 3. Intermediate overflow masked by coeff: 0 (100_000^2 overflows I32 before * 0).
    let mut masked_zero = pred_overflow.clone();
    masked_zero.unary[0].terms = vec![MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: 0 }];
    masked_zero.unary[0].proven_range = MirDeviceIntRange { lo: 0, hi: 0 };
    assert!(
        validate_program(
            &fx.build_virtual_grid_program(false, Some(masked_zero)),
            &ctx
        )
        .is_err()
    );

    // 4. Cancelling intermediate overflow: i32::MAX + 1 - 1 overflows I32 intermediate step.
    let mut cancelling = pred_overflow;
    cancelling.axis_domains[0] = MirDeviceAxisDomain::ExplicitValues(vec![0, 2, 1]);
    cancelling.unary[0].terms = vec![MirDeviceFactorTerm::AxisLinear { axis: 0, coeff: 1 }];
    cancelling.unary[0].proven_range = MirDeviceIntRange { lo: 0, hi: 2 };
    cancelling.constant.terms = vec![
        MirDeviceFactorTerm::Constant {
            value: i64::from(i32::MAX),
        },
        MirDeviceFactorTerm::Constant { value: 1 },
        MirDeviceFactorTerm::Constant { value: -1 },
    ];
    cancelling.constant.proven_range = MirDeviceIntRange {
        lo: i64::from(i32::MAX),
        hi: i64::from(i32::MAX),
    };
    cancelling.proven_intermediate_hull = MirDeviceIntRange {
        lo: -100,
        hi: i64::from(i32::MAX),
    };
    assert!(
        validate_program(
            &fx.build_virtual_grid_program(false, Some(cancelling)),
            &ctx
        )
        .is_err()
    );
}

#[test]
fn space_opt_6_1_rejects_invalid_row_sum_terms_and_tensor_captures() {
    let span = Span::default();
    let make_tensor_program = |cap_ty_fn: &mut dyn FnMut(&mut TypeTable) -> radix_types::TypeId,
                               is_scalar_cap: bool,
                               cap_kind: MirDeviceFactorCaptureKind,
                               axis0_vals: Vec<i64>,
                               row_terms: Vec<MirDeviceFactorTerm>| {
        let mut fx = DialsMirFixture::new();
        let cap_sem = cap_ty_fn(&mut fx.types);
        let cap_ty = MirType::semantic(cap_sem);
        let mut plan = fx.valid_dials_plan(false);
        plan.axis_domains[0] = MirDeviceAxisDomain::ExplicitValues(axis0_vals);
        plan.captures = vec![MirDeviceFactorCapture {
            id: MirFactorCaptureId(0),
            term_capture_index: 0,
            param_local: MirLocalId(10),
            kind: cap_kind,
        }];
        plan.unary[0].terms = row_terms;

        let make_param = |id: u32, ty: MirType| MirParam {
            local: MirLocalId(id),
            name: None,
            ty,
            mode: MirParamMode::Owned,
            span,
        };
        let make_local = |id: u32, ty: MirType| MirLocal {
            id: MirLocalId(id),
            name: None,
            ty,
            mutable: false,
            span,
        };
        let mut prog = fx.build_virtual_grid_program(false, Some(plan));
        // Update term_fn (index 1) to take capture param 10 first.
        prog.functions[1].params.insert(0, make_param(10, cap_ty));
        prog.functions[1].locals.insert(0, make_local(10, cap_ty));
        // Update entry_fn (index 0) to take capture param 5 and pass it as term capture 0.
        prog.functions[0].params.push(make_param(5, cap_ty));
        prog.functions[0].locals.push(make_local(5, cap_ty));
        if let MirStatementKind::RuntimeCall { call, .. } =
            &mut prog.functions[0].blocks[0].statements[0].kind
        {
            call.args
                .insert(0, MirOperand::Place(MirPlace::local(MirLocalId(5))));
            if let MirIntrinsic::ThreadReduce(op) = &mut call.intrinsic {
                op.term_captures = Some(1);
                if is_scalar_cap {
                    // keep term_captures = 1
                }
            }
        }
        (fx.types, prog)
    };

    let shape_4_3 = |types: &mut TypeTable| {
        let i64_id = types.primitive(Primitive::Int);
        let d4 = types.intern_index(IndexExpr::Literal(4));
        let d3 = types.intern_index(IndexExpr::Literal(3));
        let shape = types.intern_index(IndexExpr::Tuple(vec![d4, d3]));
        types.tensor_with_shape(i64_id, shape)
    };

    // Baseline valid RowSumTerm with CoordinatePosition.
    let valid_row_term = MirDeviceFactorTerm::RowSumTerm {
        row_extent: 4,
        row_tensor_capture: MirFactorCaptureId(0),
        row_dim: 0,
        axis_dim: Some((1, 0, MirDeviceRowAxisIndexMode::CoordinatePosition)),
        coeff: 1,
    };
    let (types_ok, prog_ok) = make_tensor_program(
        &mut |t| shape_4_3(t),
        false,
        MirDeviceFactorCaptureKind::ReadOnlyTensor {
            rank: 2,
            elem_width: MirDeviceIntWidth::I64,
            shape: vec![4, 3],
        },
        vec![0, 2, 1],
        vec![valid_row_term.clone()],
    );
    validate_program(&prog_ok, &MirValidationContext::new(&types_ok))
        .expect("baseline RowSumTerm with static 2D i64 tensor validates");

    // 1. row_extent == 0
    let (types_zero, prog_zero) = make_tensor_program(
        &mut |t| shape_4_3(t),
        false,
        MirDeviceFactorCaptureKind::ReadOnlyTensor {
            rank: 2,
            elem_width: MirDeviceIntWidth::I64,
            shape: vec![4, 3],
        },
        vec![0, 2, 1],
        vec![MirDeviceFactorTerm::RowSumTerm {
            row_extent: 0,
            row_tensor_capture: MirFactorCaptureId(0),
            row_dim: 0,
            axis_dim: Some((1, 0, MirDeviceRowAxisIndexMode::CoordinatePosition)),
            coeff: 1,
        }],
    );
    assert!(validate_program(&prog_zero, &MirValidationContext::new(&types_zero)).is_err());

    // 2. row_extent > shape[row_dim] (5 > 4)
    let (types_oob_row, prog_oob_row) = make_tensor_program(
        &mut |t| shape_4_3(t),
        false,
        MirDeviceFactorCaptureKind::ReadOnlyTensor {
            rank: 2,
            elem_width: MirDeviceIntWidth::I64,
            shape: vec![4, 3],
        },
        vec![0, 2, 1],
        vec![MirDeviceFactorTerm::RowSumTerm {
            row_extent: 5,
            row_tensor_capture: MirFactorCaptureId(0),
            row_dim: 0,
            axis_dim: Some((1, 0, MirDeviceRowAxisIndexMode::CoordinatePosition)),
            coeff: 1,
        }],
    );
    assert!(validate_program(&prog_oob_row, &MirValidationContext::new(&types_oob_row)).is_err());

    // 3. Wrong tensor rank (3D tensor with axis_dim: Some requires rank == 2)
    let (types_rank3, prog_rank3) = make_tensor_program(
        &mut |t| {
            let i64_id = t.primitive(Primitive::Int);
            let d4 = t.intern_index(IndexExpr::Literal(4));
            let d3 = t.intern_index(IndexExpr::Literal(3));
            let d2 = t.intern_index(IndexExpr::Literal(2));
            let shape = t.intern_index(IndexExpr::Tuple(vec![d4, d3, d2]));
            t.tensor_with_shape(i64_id, shape)
        },
        false,
        MirDeviceFactorCaptureKind::ReadOnlyTensor {
            rank: 3,
            elem_width: MirDeviceIntWidth::I64,
            shape: vec![4, 3, 2],
        },
        vec![0, 2, 1],
        vec![valid_row_term.clone()],
    );
    assert!(validate_program(&prog_rank3, &MirValidationContext::new(&types_rank3)).is_err());

    // 4. OOB CoordinatePosition (ordered_extents[0] = 3 > shape[1] = 2)
    let (types_coord_oob, prog_coord_oob) = make_tensor_program(
        &mut |t| {
            let i64_id = t.primitive(Primitive::Int);
            let d4 = t.intern_index(IndexExpr::Literal(4));
            let d2 = t.intern_index(IndexExpr::Literal(2));
            let shape = t.intern_index(IndexExpr::Tuple(vec![d4, d2]));
            t.tensor_with_shape(i64_id, shape)
        },
        false,
        MirDeviceFactorCaptureKind::ReadOnlyTensor {
            rank: 2,
            elem_width: MirDeviceIntWidth::I64,
            shape: vec![4, 2],
        },
        vec![0, 2, 1],
        vec![valid_row_term],
    );
    assert!(
        validate_program(
            &prog_coord_oob,
            &MirValidationContext::new(&types_coord_oob)
        )
        .is_err()
    );

    // 5. OOB AxisValue (hi == 3 >= shape[1] == 3, and negative lo == -1 < 0)
    for bad_vals in [vec![0, 3, 1], vec![-1, 2, 1]] {
        let (types_val_oob, prog_val_oob) = make_tensor_program(
            &mut |t| shape_4_3(t),
            false,
            MirDeviceFactorCaptureKind::ReadOnlyTensor {
                rank: 2,
                elem_width: MirDeviceIntWidth::I64,
                shape: vec![4, 3],
            },
            bad_vals,
            vec![MirDeviceFactorTerm::RowSumTerm {
                row_extent: 4,
                row_tensor_capture: MirFactorCaptureId(0),
                row_dim: 0,
                axis_dim: Some((1, 0, MirDeviceRowAxisIndexMode::AxisValue)),
                coeff: 1,
            }],
        );
        assert!(
            validate_program(&prog_val_oob, &MirValidationContext::new(&types_val_oob)).is_err()
        );
    }

    // 6. u32 tensor capture element width rejected
    let (types_u32, prog_u32) = make_tensor_program(
        &mut |t| {
            let u32_id = t.sized_numeric(Primitive::Unsigned, NumericWidth::U32);
            let d4 = t.intern_index(IndexExpr::Literal(4));
            let d3 = t.intern_index(IndexExpr::Literal(3));
            let shape = t.intern_index(IndexExpr::Tuple(vec![d4, d3]));
            t.tensor_with_shape(u32_id, shape)
        },
        false,
        MirDeviceFactorCaptureKind::ReadOnlyTensor {
            rank: 2,
            elem_width: MirDeviceIntWidth::I32,
            shape: vec![4, 3],
        },
        vec![0, 2, 1],
        Vec::new(),
    );
    assert!(validate_program(&prog_u32, &MirValidationContext::new(&types_u32)).is_err());

    // 7. Dynamic-shape tensor capture rejected
    let (types_dyn, prog_dyn) = make_tensor_program(
        &mut |t| {
            let i64_id = t.primitive(Primitive::Int);
            let dyn_d = t.intern_index(IndexExpr::Param(Symbol(99)));
            let d3 = t.intern_index(IndexExpr::Literal(3));
            let shape = t.intern_index(IndexExpr::Tuple(vec![dyn_d, d3]));
            t.tensor_with_shape(i64_id, shape)
        },
        false,
        MirDeviceFactorCaptureKind::ReadOnlyTensor {
            rank: 2,
            elem_width: MirDeviceIntWidth::I64,
            shape: vec![4, 3],
        },
        vec![0, 2, 1],
        Vec::new(),
    );
    assert!(validate_program(&prog_dyn, &MirValidationContext::new(&types_dyn)).is_err());

    // 8. Aliased AccessMarker::Mut tensor capture rejected
    let (types_mut, prog_mut) = make_tensor_program(
        &mut |t| {
            let base = shape_4_3(t);
            let marked = t.access_marker(AccessMarker::Mut, base);
            t.intern(Type::Alias(DefId(77), marked))
        },
        false,
        MirDeviceFactorCaptureKind::ReadOnlyTensor {
            rank: 2,
            elem_width: MirDeviceIntWidth::I64,
            shape: vec![4, 3],
        },
        vec![0, 2, 1],
        Vec::new(),
    );
    assert!(validate_program(&prog_mut, &MirValidationContext::new(&types_mut)).is_err());

    // 9. i16 scalar capture rejected
    let (types_i16, prog_i16) = make_tensor_program(
        &mut |t| t.sized_numeric(Primitive::Int, NumericWidth::I16),
        true,
        MirDeviceFactorCaptureKind::Scalar {
            width: MirDeviceIntWidth::I32,
        },
        vec![0, 2, 1],
        Vec::new(),
    );
    assert!(validate_program(&prog_i16, &MirValidationContext::new(&types_i16)).is_err());
}

#[test]
fn space_opt_6_1_rejects_type_fallback_predicate_and_axis_domain_tampering() {
    let mut fx = DialsMirFixture::new();
    let f64_ty = MirType::semantic(fx.types.primitive(Primitive::Float));
    let i32_ty = MirType::semantic(fx.types.sized_numeric(Primitive::Int, NumericWidth::I32));
    let ctx = MirValidationContext::new(&fx.types);

    // 1. f64 op.term_ty on ArgMin rejected
    let mut bad_term_ty = fx.build_virtual_grid_program(true, Some(fx.valid_dials_plan(true)));
    bad_term_ty.functions[1].return_ty = f64_ty;
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut bad_term_ty.functions[0].blocks[0].statements[0].kind
        && let MirIntrinsic::ThreadReduce(op) = &mut call.intrinsic
    {
        op.term_ty = f64_ty;
    }
    assert!(validate_program(&bad_term_ty, &ctx).is_err());

    // 2. term_fn.return_ty != op.term_ty rejected
    let mut mismatch_term_ret =
        fx.build_virtual_grid_program(false, Some(fx.valid_dials_plan(false)));
    mismatch_term_ret.functions[1].return_ty = i32_ty;
    assert!(validate_program(&mismatch_term_ret, &ctx).is_err());

    // 3. output_width mismatch (ScalarScore I32 vs call.return_ty i64)
    let mut out_width_mismatch = fx.valid_dials_plan(false);
    out_width_mismatch.output_binding = MirDeviceOutputBinding::ScalarScore {
        output_width: MirDeviceIntWidth::I32,
        has_fallback: false,
    };
    assert!(
        validate_program(
            &fx.build_virtual_grid_program(false, Some(out_width_mismatch)),
            &ctx
        )
        .is_err()
    );

    // 4. has_fallback validation: valid Int(42) passes, Float and UInt(u64::MAX) rejected.
    let mut fb_plan = fx.valid_dials_plan(false);
    fb_plan.output_binding = MirDeviceOutputBinding::ScalarScore {
        output_width: MirDeviceIntWidth::I64,
        has_fallback: true,
    };
    let make_fb_prog = |fallback: MirOperand| {
        let mut prog = fx.build_virtual_grid_program(false, Some(fb_plan.clone()));
        if let MirStatementKind::RuntimeCall { call, .. } =
            &mut prog.functions[0].blocks[0].statements[0].kind
        {
            call.args.insert(0, fallback);
            if let MirIntrinsic::ThreadReduce(op) = &mut call.intrinsic
                && let Some(dom) = op.virtual_domain.as_mut()
            {
                dom.has_fallback = true;
            }
        }
        prog
    };
    validate_program(
        &make_fb_prog(MirOperand::Constant(MirConstant::Int(42))),
        &ctx,
    )
    .expect("valid integer constant fallback validates");
    assert!(
        validate_program(
            &make_fb_prog(MirOperand::Constant(MirConstant::Float(1.5))),
            &ctx
        )
        .is_err()
    );
    assert!(
        validate_program(
            &make_fb_prog(MirOperand::Constant(MirConstant::UInt(u64::MAX))),
            &ctx
        )
        .is_err()
    );

    // 5. Wrong pred_fn arity (rank params instead of rank + 1)
    let mut bad_pred_arity = fx.build_virtual_grid_program(false, Some(fx.valid_dials_plan(false)));
    bad_pred_arity.functions[2].params.pop();
    assert!(validate_program(&bad_pred_arity, &ctx).is_err());

    // 6. Tampered Unconstrained over non-trivial pred_fn (returning false, or RuntimeCall)
    let mut bad_pred_false = fx.build_virtual_grid_program(false, Some(fx.valid_dials_plan(false)));
    bad_pred_false.functions[2].blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Bool(false))));
    assert!(validate_program(&bad_pred_false, &ctx).is_err());

    let mut bad_pred_call = fx.build_virtual_grid_program(false, Some(fx.valid_dials_plan(false)));
    let span = Span::default();
    bad_pred_call.functions[2].blocks[0]
        .statements
        .push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Assert,
                    args: vec![MirOperand::Constant(MirConstant::Bool(true))],
                    return_ty: MirType::semantic(fx.types.primitive(Primitive::Void)),
                },
            },
            span,
        });
    assert!(validate_program(&bad_pred_call, &ctx).is_err());

    // 7. Degenerate Range { step: 0, .. }
    let mut step_zero = fx.valid_dials_plan(false);
    step_zero.axis_domains[0] = MirDeviceAxisDomain::Range {
        start: 0,
        step: 0,
        len: 3,
    };
    assert!(
        validate_program(&fx.build_virtual_grid_program(false, Some(step_zero)), &ctx).is_err()
    );

    // 8. Duplicate values in ExplicitValues
    let mut dup_vals = fx.valid_dials_plan(false);
    dup_vals.axis_domains[0] = MirDeviceAxisDomain::ExplicitValues(vec![0, 1, 0]);
    assert!(validate_program(&fx.build_virtual_grid_program(false, Some(dup_vals)), &ctx).is_err());
}

#[test]
fn space_opt_6_1_rejects_capture_masked_poly_overflow_and_narrowed_score_range() {
    let mut fx = DialsMirFixture::new();
    let span = Span::default();
    let i32_id = fx.types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i32_ty = MirType::semantic(i32_id);
    let ctx = MirValidationContext::new(&fx.types);

    // Helper to build a valid I32 table_cell_width plan (matching slice byte offsets).
    let make_i32_plan = |base: &MirDeviceSpaceFactorPlan| {
        let mut plan = base.clone();
        plan.table_cell_width = MirDeviceIntWidth::I32;
        plan.accumulator_width = MirDeviceIntWidth::I32;
        plan.scratch.cell_size_bytes = 4;
        plan.scratch.alignment_bytes = 4;
        for slice in std::iter::once(&mut plan.constant.slice)
            .chain(plan.unary.iter_mut().map(|u| &mut u.slice))
            .chain(plan.pairs.iter_mut().map(|p| &mut p.slice))
        {
            slice.offset_bytes = slice.offset_cells * 4;
            slice.len_bytes = slice.len_cells * 4;
        }
        plan.scratch.padded_total_bytes = 30 * 4;
        plan
    };

    let base = fx.valid_dials_plan(false);

    // 1. Overflowing AxisSquare alongside a valid ScalarCapture must STILL be rejected!
    let mut capture_plan = make_i32_plan(&base);
    capture_plan.captures = vec![MirDeviceFactorCapture {
        id: MirFactorCaptureId(0),
        term_capture_index: 0,
        param_local: MirLocalId(10),
        kind: MirDeviceFactorCaptureKind::Scalar {
            width: MirDeviceIntWidth::I32,
        },
    }];
    capture_plan.unary[0].terms = vec![MirDeviceFactorTerm::ScalarCapture {
        capture: MirFactorCaptureId(0),
        coeff: 1,
    }];
    let make_cap_prog = |plan: MirDeviceSpaceFactorPlan| {
        let make_param = |id: u32, ty: MirType| MirParam {
            local: MirLocalId(id),
            name: None,
            ty,
            mode: MirParamMode::Owned,
            span,
        };
        let make_local = |id: u32, ty: MirType| MirLocal {
            id: MirLocalId(id),
            name: None,
            ty,
            mutable: false,
            span,
        };
        let mut prog = fx.build_virtual_grid_program(false, Some(plan));
        prog.functions[1].params.insert(0, make_param(10, i32_ty));
        prog.functions[1].locals.insert(0, make_local(10, i32_ty));
        prog.functions[0].params.push(make_param(5, i32_ty));
        prog.functions[0].locals.push(make_local(5, i32_ty));
        if let MirStatementKind::RuntimeCall { call, .. } =
            &mut prog.functions[0].blocks[0].statements[0].kind
        {
            call.args
                .insert(0, MirOperand::Place(MirPlace::local(MirLocalId(5))));
            if let MirIntrinsic::ThreadReduce(op) = &mut call.intrinsic {
                op.term_captures = Some(1);
            }
        }
        prog
    };
    validate_program(&make_cap_prog(capture_plan.clone()), &ctx)
        .expect("baseline ScalarCapture plan validates");

    let mut masked_with_capture = capture_plan;
    masked_with_capture.axis_domains[0] = MirDeviceAxisDomain::Range {
        start: 100_000,
        step: 1,
        len: 3,
    };
    masked_with_capture.unary[0]
        .terms
        .push(MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: 0 });
    assert!(validate_program(&make_cap_prog(masked_with_capture), &ctx).is_err());

    // 2. Narrowed proven_score_range ([0, 0]) below re-summed factor bounds must be rejected,
    //    including when re-summed bounds exceed ScalarScore { output_width: I32 }.
    let mut narrowed_score = base.clone();
    narrowed_score.proven_score_range = MirDeviceIntRange { lo: 0, hi: 0 };
    assert!(
        validate_program(
            &fx.build_virtual_grid_program(false, Some(narrowed_score)),
            &ctx
        )
        .is_err()
    );

    let mut i32_bypass = make_i32_plan(&base);
    i32_bypass.output_binding = MirDeviceOutputBinding::ScalarScore {
        output_width: MirDeviceIntWidth::I32,
        has_fallback: false,
    };
    i32_bypass.accumulator_width = MirDeviceIntWidth::I64;
    i32_bypass.constant.terms = vec![MirDeviceFactorTerm::Constant {
        value: i64::from(i32::MAX),
    }];
    i32_bypass.constant.proven_range = MirDeviceIntRange {
        lo: i64::from(i32::MAX),
        hi: i64::from(i32::MAX),
    };
    i32_bypass.unary[0].terms = vec![MirDeviceFactorTerm::AxisLinear { axis: 0, coeff: 1 }];
    i32_bypass.unary[0].proven_range = MirDeviceIntRange { lo: 0, hi: 2 };
    i32_bypass.unary[1].terms = Vec::new();
    i32_bypass.unary[1].proven_range = MirDeviceIntRange { lo: 0, hi: 0 };
    i32_bypass.unary[2].terms = Vec::new();
    i32_bypass.unary[2].proven_range = MirDeviceIntRange { lo: 0, hi: 0 };
    for pair in &mut i32_bypass.pairs {
        pair.terms = Vec::new();
        pair.proven_range = MirDeviceIntRange { lo: 0, hi: 0 };
    }
    i32_bypass.proven_intermediate_hull = MirDeviceIntRange {
        lo: 0,
        hi: i64::from(i32::MAX) + 2,
    };
    i32_bypass.proven_score_range = MirDeviceIntRange { lo: 0, hi: 0 };
    let mut bypass_prog = fx.build_virtual_grid_program(false, Some(i32_bypass));
    bypass_prog.functions[0].locals[0].ty = i32_ty;
    bypass_prog.functions[0].return_ty = i32_ty;
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut bypass_prog.functions[0].blocks[0].statements[0].kind
    {
        call.return_ty = i32_ty;
    }
    assert!(validate_program(&bypass_prog, &ctx).is_err());
}
