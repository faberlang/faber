//! Unit tests for strict-prefix `thread group` symbolic suffix domains and
//! inline pure multi-statement term flattening (`#2751`).

use super::super::body::inline_pure_term_expr;
use super::super::{LaneKernel, lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment};
use super::preflight;
use crate::{LowerError, RefusalClass};
use radix_kir::build::expr;
use radix_kir::ir::{ArithOp, CompareOp, Constant, Expr, FaultRecord, Place, Stmt};
use radix_kir::param::AlignFact;
use radix_kir::size::Size;
use radix_kir::types::AccessWidth;
use radix_kir::{Determinism, KernelTier, ScalarType, Target, Type, VarId};
use radix_kir_oracle::{Buffer, Memory};
use radix_lexer::Span;
use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;
use radix_mir::*;
use radix_types::{IndexExpr, NumericWidth, Primitive, RuntimeExtentId, TypeTable};

#[test]
fn inline_pure_term_expr_flattens_bindings_branches_and_private_lut() {
    let fold_index = VarId(1);
    let tmp_word = VarId(10);
    let tmp_nibble = VarId(11);
    let tmp_lut = VarId(12);
    let result = VarId(13);

    let nibble = Expr::arith(
        ArithOp::BitAnd,
        Expr::arith(ArithOp::Shr, Expr::Var(fold_index), expr::lit_u32(4)),
        expr::lit_u32(0xF),
    );
    let lut_load = Expr::load(
        Place::Private {
            array: "lut_0".to_owned(),
            index: Box::new(Expr::Var(tmp_nibble)),
        },
        AccessWidth::W1,
        AlignFact::Element,
    );
    let branch_cond = Expr::compare(CompareOp::Gt, Expr::Var(tmp_lut), expr::lit_f32(0.0));
    let block = vec![
        Stmt::Var {
            var: result,
            ty: Type::Scalar(ScalarType::F32),
        },
        Stmt::Let {
            var: tmp_word,
            value: nibble,
        },
        Stmt::Let {
            var: tmp_nibble,
            value: Expr::Var(tmp_word),
        },
        Stmt::Let {
            var: tmp_lut,
            value: lut_load.clone(),
        },
        Stmt::If {
            cond: branch_cond,
            then_block: vec![Stmt::Assign {
                var: result,
                value: Expr::arith(ArithOp::Mul, Expr::Var(tmp_lut), expr::lit_f32(2.0)),
            }],
            else_block: vec![Stmt::Assign {
                var: result,
                value: expr::lit_f32(0.0),
            }],
        },
    ];
    let flattened = inline_pure_term_expr(&block, &Expr::Var(result))
        .expect("pure multi-statement term inlines");

    let expected_nibble = Expr::arith(
        ArithOp::BitAnd,
        Expr::arith(ArithOp::Shr, Expr::Var(fold_index), expr::lit_u32(4)),
        expr::lit_u32(0xF),
    );
    let expected_lut = Expr::load(
        Place::Private {
            array: "lut_0".to_owned(),
            index: Box::new(expected_nibble),
        },
        AccessWidth::W1,
        AlignFact::Element,
    );
    let expected = expr::select(
        Expr::compare(CompareOp::Gt, expected_lut.clone(), expr::lit_f32(0.0)),
        Expr::arith(ArithOp::Mul, expected_lut, expr::lit_f32(2.0)),
        expr::lit_f32(0.0),
    );
    assert_eq!(flattened, expected);
}

#[test]
fn inline_pure_term_expr_refuses_faults_stores_loops_and_collectives() {
    let result = VarId(10);
    let faulting = vec![
        Stmt::Var {
            var: result,
            ty: Type::Scalar(ScalarType::F32),
        },
        Stmt::If {
            cond: Expr::Const(Constant::Bool(true)),
            then_block: vec![Stmt::Fault(FaultRecord {
                code: 1,
                detail: None,
            })],
            else_block: vec![Stmt::Assign {
                var: result,
                value: expr::lit_f32(1.0),
            }],
        },
    ];
    assert_eq!(
        inline_pure_term_expr(&faulting, &Expr::Var(result)).unwrap_err(),
        LowerError::Unsupported {
            form: "a thread group fold whose term can fault".into(),
            class: RefusalClass::NotYet,
        }
    );

    let storing = vec![
        Stmt::Var {
            var: result,
            ty: Type::Scalar(ScalarType::F32),
        },
        Stmt::Store {
            target: Place::Buffer {
                param: "b0".to_owned(),
                index: Box::new(expr::lit_u64(0)),
            },
            value: expr::lit_f32(1.0),
            width: AccessWidth::W1,
            policy: radix_kir::ir::StorePolicy::Plain,
            align: AlignFact::Element,
        },
        Stmt::Assign {
            var: result,
            value: expr::lit_f32(1.0),
        },
    ];
    assert_eq!(
        inline_pure_term_expr(&storing, &Expr::Var(result)).unwrap_err(),
        LowerError::Unsupported {
            form: "a thread group fold whose term must be staged".into(),
            class: RefusalClass::NotYet,
        }
    );

    let collective = vec![Stmt::Let {
        var: result,
        value: Expr::WorkgroupBroadcast {
            value: Box::new(expr::lit_f32(1.0)),
        },
    }];
    assert_eq!(
        inline_pure_term_expr(&collective, &Expr::Var(result)).unwrap_err(),
        LowerError::Unsupported {
            form: "a thread group fold whose term must be staged".into(),
            class: RefusalClass::NotYet,
        }
    );
}

#[test]
fn inline_pure_term_expr_refuses_branch_guarded_loads_and_trapping_ops() {
    let idx = VarId(1);
    let tmp = VarId(2);
    let result = VarId(10);
    let expected_err = LowerError::Unsupported {
        form: "a thread group fold whose term must be staged".into(),
        class: RefusalClass::NotYet,
    };
    let guard = Expr::compare(CompareOp::Lt, Expr::Var(idx), expr::lit_u32(4));

    // Branch-guarded buffer load in `then_block` must not be speculated via `Select`.
    let guarded_buffer_load = vec![
        Stmt::Var {
            var: result,
            ty: Type::Scalar(ScalarType::F32),
        },
        Stmt::If {
            cond: guard.clone(),
            then_block: vec![Stmt::Assign {
                var: result,
                value: Expr::load(
                    Place::Buffer {
                        param: "b1".to_owned(),
                        index: Box::new(Expr::Var(idx)),
                    },
                    AccessWidth::W1,
                    AlignFact::Element,
                ),
            }],
            else_block: vec![Stmt::Assign {
                var: result,
                value: expr::lit_f32(0.0),
            }],
        },
    ];
    assert_eq!(
        inline_pure_term_expr(&guarded_buffer_load, &Expr::Var(result)).unwrap_err(),
        expected_err
    );

    // Branch-guarded private array load in `else_block` must also be refused.
    let guarded_private_load = vec![
        Stmt::Var {
            var: result,
            ty: Type::Scalar(ScalarType::F32),
        },
        Stmt::If {
            cond: guard.clone(),
            then_block: vec![Stmt::Assign {
                var: result,
                value: expr::lit_f32(0.0),
            }],
            else_block: vec![Stmt::Assign {
                var: result,
                value: Expr::load(
                    Place::Private {
                        array: "lut_0".to_owned(),
                        index: Box::new(Expr::Var(idx)),
                    },
                    AccessWidth::W1,
                    AlignFact::Element,
                ),
            }],
        },
    ];
    assert_eq!(
        inline_pure_term_expr(&guarded_private_load, &Expr::Var(result)).unwrap_err(),
        expected_err
    );

    // Branch-guarded `PackedLoad` bound by a branch-local `Let` must be refused.
    let guarded_packed_load = vec![
        Stmt::Var {
            var: result,
            ty: Type::Scalar(ScalarType::U32),
        },
        Stmt::If {
            cond: guard.clone(),
            then_block: vec![
                Stmt::Let {
                    var: tmp,
                    value: Expr::PackedLoad {
                        from: Place::Buffer {
                            param: "b1".to_owned(),
                            index: Box::new(Expr::Var(idx)),
                        },
                        width: AccessWidth::W1,
                        align: AlignFact::Bytes(1),
                    },
                },
                Stmt::Assign {
                    var: result,
                    value: Expr::Var(tmp),
                },
            ],
            else_block: vec![Stmt::Assign {
                var: result,
                value: expr::lit_u32(0),
            }],
        },
    ];
    assert_eq!(
        inline_pure_term_expr(&guarded_packed_load, &Expr::Var(result)).unwrap_err(),
        expected_err
    );

    // Branch-guarded load inside a nested `If` condition must be refused.
    let guarded_nested_cond_load = vec![
        Stmt::Var {
            var: result,
            ty: Type::Scalar(ScalarType::F32),
        },
        Stmt::Assign {
            var: result,
            value: expr::lit_f32(0.0),
        },
        Stmt::If {
            cond: guard.clone(),
            then_block: vec![Stmt::If {
                cond: Expr::compare(
                    CompareOp::Gt,
                    Expr::load(
                        Place::Buffer {
                            param: "b1".to_owned(),
                            index: Box::new(Expr::Var(idx)),
                        },
                        AccessWidth::W1,
                        AlignFact::Element,
                    ),
                    expr::lit_f32(0.0),
                ),
                then_block: vec![Stmt::Assign {
                    var: result,
                    value: expr::lit_f32(1.0),
                }],
                else_block: Vec::new(),
            }],
            else_block: Vec::new(),
        },
    ];
    assert_eq!(
        inline_pure_term_expr(&guarded_nested_cond_load, &Expr::Var(result)).unwrap_err(),
        expected_err
    );

    // Trapping or guard-dependent arithmetic/conversions inside branch arms must be refused.
    let unsafe_branch_exprs = [
        Expr::arith(ArithOp::Div, expr::lit_u32(10), Expr::Var(idx)),
        Expr::arith(ArithOp::Rem, expr::lit_u32(10), Expr::Var(idx)),
        Expr::arith(ArithOp::Shl, expr::lit_u32(1), Expr::Var(idx)),
        Expr::arith(ArithOp::Shr, expr::lit_u32(16), Expr::Var(idx)),
        Expr::arith(ArithOp::WrapShl, expr::lit_u32(1), Expr::Var(idx)),
        Expr::Convert {
            value: Box::new(Expr::Var(idx)),
            to: ScalarType::U8,
            policy: radix_kir::ir::StorePolicy::Plain,
            rounding: radix_kir::ir::Rounding::NearestEven,
        },
        Expr::Convert {
            value: Box::new(Expr::Var(idx)),
            to: ScalarType::U32,
            policy: radix_kir::ir::StorePolicy::Trapping,
            rounding: radix_kir::ir::Rounding::NearestEven,
        },
    ];
    for expr_val in unsafe_branch_exprs {
        let block = vec![
            Stmt::Var {
                var: result,
                ty: Type::Scalar(ScalarType::U32),
            },
            Stmt::If {
                cond: guard.clone(),
                then_block: vec![Stmt::Assign {
                    var: result,
                    value: expr_val,
                }],
                else_block: vec![Stmt::Assign {
                    var: result,
                    value: expr::lit_u32(0),
                }],
            },
        ];
        assert_eq!(
            inline_pure_term_expr(&block, &Expr::Var(result)).unwrap_err(),
            expected_err
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn symbolic_group_fold_fixture(
    types: &mut TypeTable,
    rank: usize,
    op: MirReduceOp,
    coalesce: Option<f32>,
    extent_sources: &[(u32, u32)],
    use_literal_for_second: Option<i64>,
    with_helper: Option<MirFunction>,
) -> (MirFunction, Vec<MirFunction>, MirKernelSignature) {
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));
    let sym = |types: &mut TypeTable, id| {
        types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarParameter {
            parameter: id,
        }))
    };
    let d0 = sym(types, 0);
    let d1 = sym(types, 1);
    let d2 = sym(types, 2);
    let src_shape = if rank == 2 {
        types.intern_index(IndexExpr::Tuple(vec![d0, d1]))
    } else {
        types.intern_index(IndexExpr::Tuple(vec![d0, d1, d2]))
    };
    let dst_shape = d0;
    let src_ty = MirType::semantic(types.tensor_with_shape(f32_ty.semantic_id(), src_shape));
    let dst_ty = MirType::semantic(types.tensor_with_shape(f32_ty.semantic_id(), dst_shape));
    let span = Span::default();

    let mut statements = Vec::new();
    let mut temps = Vec::new();
    let mut fold_args = vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))];
    for (idx, &(tensor_local, axis)) in extent_sources.iter().enumerate() {
        if idx == 1
            && let Some(lit) = use_literal_for_second
        {
            fold_args.push(MirOperand::Constant(MirConstant::Int(lit)));
            continue;
        }
        let temp_id = MirTempId(idx as u32);
        temps.push(MirTemp {
            id: temp_id,
            ty: int_ty,
            span,
        });
        statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(temp_id),
                value: MirValue {
                    id: MirValueId(idx as u32),
                    kind: MirValueKind::TensorExtent {
                        tensor: MirOperand::Place(MirPlace::local(MirLocalId(tensor_local))),
                        axis,
                    },
                    ty: int_ty,
                    span,
                },
            },
            span,
        });
        fold_args.push(MirOperand::Temp(temp_id));
    }
    if let Some(c) = coalesce {
        fold_args.push(MirOperand::Constant(MirConstant::Float(f64::from(c))));
    }
    let mut functions = Vec::new();
    let term_captures = if let Some(helper) = with_helper {
        let helper_id = helper.id;
        functions.push(helper);
        fold_args.push(MirOperand::Constant(MirConstant::Function(helper_id)));
        Some(0)
    } else {
        None
    };

    let coordinates: Vec<_> = (0..extent_sources.len())
        .map(|i| MirFilumCoordinate {
            local: MirLocalId(20 + i as u32),
            name: None,
        })
        .collect();
    let fold = MirFilumReduceOp {
        virtual_domain: None,
        ordered: false,
        op,
        form: MirFilumForm::Nested,
        filum_binder: None,
        term_binder: MirLocalId(19),
        term_binder_name: None,
        coordinates,
        lane_width: crate::kernel_plan::GRID_REDUCE_WORKGROUP,
        term_body: Vec::new(),
        term_captures,
        term_result: MirLocalId(5),
        term_ty: f32_ty,
        group: None,
    };
    statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(5))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ThreadReduce(fold),
                args: fold_args,
                return_ty: f32_ty,
            },
        },
        span,
    });
    statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace {
                base: MirPlaceBase::Local(MirLocalId(1)),
                projections: vec![MirProjection::ProvenIndex(MirOperand::Place(
                    MirPlace::local(MirLocalId(2)),
                ))],
            },
            value: MirValue {
                id: MirValueId(10),
                kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(5)))),
                ty: f32_ty,
                span,
            },
        },
        span,
    });

    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: src_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: dst_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: int_ty,
                mode: MirParamMode::Lane,
                span,
            },
            MirParam {
                local: MirLocalId(3),
                name: None,
                ty: src_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![MirLocal {
            id: MirLocalId(5),
            name: None,
            ty: f32_ty,
            mutable: false,
            span,
        }],
        temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: unit_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource = |binding, local, role, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: f32_ty,
        element_count: RUNTIME_SHAPED_ELEMENT_COUNT,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        extra_inputs: vec![resource(
            2,
            3,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        )],
        output: resource(
            1,
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: vec![MirKernelBuiltinInput {
            local: MirLocalId(2),
            source_name: None,
            builtin: MirKernelBuiltin::GlobalInvocationX,
            ty: int_ty,
        }],
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize {
            x: crate::kernel_plan::GRID_REDUCE_WORKGROUP,
            y: 1,
            z: 1,
        },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    (function, functions, signature)
}

#[test]
fn symbolic_two_axis_group_fold_lowers_and_runs_across_targets() {
    let mut types = TypeTable::new();
    let (function, _, signature) = symbolic_group_fold_fixture(
        &mut types,
        3,
        MirReduceOp::Sum,
        None,
        &[(0, 1), (0, 2)],
        None,
        None,
    );
    let context = radix_mir::MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "symbolic_two_axis_group_fold",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 3,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        let program = lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
            &kernel,
            None,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
            1,
            1,
        )
        .unwrap_or_else(|error| panic!("{}: {error:?}", target.id));
        assert!(program.scratch.is_empty(), "pure fold allocates no scratch");
        radix_kir::validate(&program, &target).expect("valid KIR");
        let stage_kernel = program.stages[0].kernel().expect("kernel stage");
        let fold = stage_kernel
            .body
            .iter()
            .find_map(|stmt| match stmt {
                radix_kir::Stmt::Fold(fold) => Some(fold),
                _ => None,
            })
            .expect("emit Stmt::Fold");
        assert_eq!(
            fold.domain.count,
            Size::Mul(
                Box::new(Size::extent("b0", 1)),
                Box::new(Size::extent("b0", 2)),
            )
        );
        // Verify row-base and extent-product arithmetic: exact on CPU
        // (`ArithOp::Add`/`ArithOp::Mul`), wrapping on GPU (`WrapAdd`/`WrapMul`).
        let Expr::Load {
            from: Place::Buffer { param, index },
            ..
        } = fold.domain.elem.as_ref()
        else {
            panic!(
                "{}: expected buffer load in fold elem: {:?}",
                target.id, fold.domain.elem
            );
        };
        assert_eq!(param, "b0");
        let (expected_add, expected_mul) = if target == Target::cranelift() {
            (ArithOp::Add, ArithOp::Mul)
        } else {
            (ArithOp::WrapAdd, ArithOp::WrapMul)
        };
        match index.as_ref() {
            Expr::Arith(add_op, row_base, _) => {
                assert_eq!(*add_op, expected_add, "{}: row add op", target.id);
                match row_base.as_ref() {
                    Expr::Arith(mul_op, _, total_expr) => {
                        assert_eq!(*mul_op, expected_mul, "{}: row base mul op", target.id);
                        assert!(
                            matches!(total_expr.as_ref(), Expr::Arith(op, _, _) if *op == expected_mul),
                            "{}: expected {expected_mul:?} in fold extent product, got {total_expr:?}",
                            target.id
                        );
                    }
                    other => panic!("{}: expected mul for row base, got {other:?}", target.id),
                }
            }
            other => panic!("{}: expected add for row address, got {other:?}", target.id),
        }
        let input_vals = [
            1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0,
        ];
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&input_vals))
            .with_extent("b0", 0, 2)
            .with_extent("b0", 1, 3)
            .with_extent("b0", 2, 2)
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 2))
            .with_extent("b1", 0, 2)
            .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 12))
            .with_extent("b2", 0, 2)
            .with_extent("b2", 1, 3)
            .with_extent("b2", 2, 2);
        let run =
            radix_kir_oracle::run_legalized(&program, &target, &mut memory).expect("oracle run");
        assert_eq!(run.fault, None);
        assert_eq!(memory.buffer("b1").unwrap().f32s(), vec![21.0, 210.0]);
    }
}

#[test]
fn symbolic_group_fold_preserves_extent_and_coalesce_refusals() {
    let mut types = TypeTable::new();
    // Wrong axis order on symbolic 2-axis suffix: `[2, 1]`.
    let (function, _, signature) = symbolic_group_fold_fixture(
        &mut types,
        3,
        MirReduceOp::Sum,
        None,
        &[(0, 2), (0, 1)],
        None,
        None,
    );
    let context = radix_mir::MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "symbolic_permuted_suffix",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 3,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert_eq!(
        preflight(&kernel, Some(1)).unwrap_err(),
        LowerError::Unsupported {
            form: "a thread group fold whose extents are not its source's".into(),
            class: RefusalClass::NotYet,
        }
    );

    // Extent taken from another tensor (param 3) rather than source (param 0).
    let (function, _, signature) =
        symbolic_group_fold_fixture(&mut types, 2, MirReduceOp::Sum, None, &[(3, 1)], None, None);
    let context = radix_mir::MirValidationContext::new(&types);
    let cross_tensor = LaneKernel {
        name: "symbolic_cross_tensor_extent",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert_eq!(
        preflight(&cross_tensor, Some(1)).unwrap_err(),
        LowerError::Unsupported {
            form: "a thread group fold whose extents are not its source's".into(),
            class: RefusalClass::NotYet,
        }
    );

    // Literal operand for a symbolic suffix axis.
    let (function, _, signature) = symbolic_group_fold_fixture(
        &mut types,
        3,
        MirReduceOp::Sum,
        None,
        &[(0, 1), (0, 2)],
        Some(2),
        None,
    );
    let context = radix_mir::MirValidationContext::new(&types);
    let literal_mismatch = LaneKernel {
        name: "symbolic_literal_mismatch",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 3,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert_eq!(
        preflight(&literal_mismatch, Some(1)).unwrap_err(),
        LowerError::Unsupported {
            form: "a thread group fold whose extents are not its source's".into(),
            class: RefusalClass::NotYet,
        }
    );

    // `max` on symbolic suffix without coalesce stays refused; with coalesce it succeeds.
    let (function, _, signature) =
        symbolic_group_fold_fixture(&mut types, 2, MirReduceOp::Max, None, &[(0, 1)], None, None);
    let context = radix_mir::MirValidationContext::new(&types);
    let max_no_coalesce = LaneKernel {
        name: "symbolic_max_no_coalesce",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert_eq!(
        lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
            &max_no_coalesce,
            None,
            &Target::metal(),
            KernelTier::Default,
            Determinism::Bounded,
            1,
            1,
        )
        .unwrap_err(),
        LowerError::Unsupported {
            form: "a nested max or min with no coalesce value".into(),
            class: RefusalClass::NotYet,
        }
    );

    let (function, _, signature) = symbolic_group_fold_fixture(
        &mut types,
        2,
        MirReduceOp::Max,
        Some(-99.0),
        &[(0, 1)],
        None,
        None,
    );
    let context = radix_mir::MirValidationContext::new(&types);
    let max_with_coalesce = LaneKernel {
        name: "symbolic_max_with_coalesce",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
        &max_with_coalesce,
        None,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
        1,
        1,
    )
    .expect("symbolic max with coalesce lowers");
    radix_kir::validate(&program, &Target::metal()).expect("KIR validates");
    let mut mem = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[-4.0_f32, 9.5, 2.0]))
        .with_extent("b0", 0, 1)
        .with_extent("b0", 1, 3)
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 1))
        .with_extent("b1", 0, 1)
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 3))
        .with_extent("b2", 0, 1)
        .with_extent("b2", 1, 3);
    let run =
        radix_kir_oracle::run_legalized(&program, &Target::metal(), &mut mem).expect("oracle run");
    assert_eq!(run.fault, None);
    assert_eq!(mem.buffer("b1").unwrap().f32s(), vec![9.5]);
}

#[test]
fn symbolic_group_fold_refuses_faulting_helper_term() {
    let mut types = TypeTable::new();
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let span = Span::default();
    // Helper divides `elem / 0.0` (Wait: integer div by zero faults cleanly: `1 / j`).
    let int_helper = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: int_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: f32_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: int_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Div,
                            lhs: MirOperand::Constant(MirConstant::Int(1)),
                            rhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        },
                        ty: int_ty,
                        span,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        return_ty: f32_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let (function, functions, signature) = symbolic_group_fold_fixture(
        &mut types,
        2,
        MirReduceOp::Sum,
        None,
        &[(0, 1)],
        None,
        Some(int_helper),
    );
    let context = radix_mir::MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "faulting_group_fold_term",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &functions,
        recoverable: &[],
        checked_slots: &[],
    };
    assert_eq!(
        lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
            &kernel,
            None,
            &Target::metal(),
            KernelTier::Default,
            Determinism::Bounded,
            1,
            1,
        )
        .unwrap_err(),
        LowerError::Unsupported {
            form: "a thread group fold whose term can fault".into(),
            class: RefusalClass::NotYet,
        }
    );
}

#[test]
fn symbolic_group_fold_with_const_private_lut_helper() {
    let mut types = TypeTable::new();
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let four = types.intern_index(IndexExpr::Literal(4));
    let lut_ty = MirType::semantic(types.intern(radix_types::Type::BoundedArray {
        element: f32_ty.semantic_id(),
        capacity: four,
    }));
    let span = Span::default();
    let lut_weights = [10.0_f64, 20.0, 30.0, 40.0];
    let lut_helper = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: int_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: f32_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: lut_ty,
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: f32_ty,
                span,
            },
            MirTemp {
                id: MirTempId(2),
                ty: f32_ty,
                span,
            },
        ],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::temp(MirTempId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Array,
                            ty: lut_ty,
                            fields: MirAggregateFields::Ordered(
                                lut_weights
                                    .iter()
                                    .map(|&v| {
                                        MirAggregateItem::Operand(MirOperand::Constant(
                                            MirConstant::Float(v),
                                        ))
                                    })
                                    .collect(),
                            ),
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(1)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Temp(MirTempId(0)),
                                projections: vec![MirProjection::ProvenIndex(MirOperand::Place(
                                    MirPlace::local(MirLocalId(0)),
                                ))],
                            })),
                            ty: f32_ty,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(2)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Mul,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                rhs: MirOperand::Temp(MirTempId(1)),
                            },
                            ty: f32_ty,
                            span,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(2)))),
                span,
            },
            span,
        }],
        return_ty: f32_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let (function, functions, signature) = symbolic_group_fold_fixture(
        &mut types,
        2,
        MirReduceOp::Sum,
        None,
        &[(0, 1)],
        None,
        Some(lut_helper),
    );
    let context = radix_mir::MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "const_private_lut_group_fold",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &functions,
        recoverable: &[],
        checked_slots: &[],
    };
    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        let program = lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
            &kernel,
            None,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
            1,
            1,
        )
        .unwrap_or_else(|error| panic!("{}: {error:?}", target.id));
        assert!(
            program.scratch.is_empty(),
            "pure LUT fold allocates no scratch"
        );
        let stage_kernel = program.stages[0].kernel().expect("kernel stage");
        assert_eq!(
            stage_kernel.private.len(),
            1,
            "{}: constant LUT PrivateArray propagated",
            target.id
        );
        radix_kir::validate(&program, &target).expect("KIR validates");

        let mut memory = Memory::new()
            .with_buffer(
                "b0",
                Buffer::from_f32(&[1.0_f32, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]),
            )
            .with_extent("b0", 0, 2)
            .with_extent("b0", 1, 4)
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 2))
            .with_extent("b1", 0, 2)
            .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 8))
            .with_extent("b2", 0, 2)
            .with_extent("b2", 1, 4);
        let run =
            radix_kir_oracle::run_legalized(&program, &target, &mut memory).expect("oracle run");
        assert_eq!(run.fault, None);
        // Row 0: 1*(10+20+30+40) = 100; Row 1: 2*(10+20+30+40) = 200.
        assert_eq!(memory.buffer("b1").unwrap().f32s(), vec![100.0, 200.0]);
    }
}
