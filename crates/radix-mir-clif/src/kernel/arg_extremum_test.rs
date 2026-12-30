//! Native lane arg-extremum regressions against the runner's left-to-right fold.

use super::*;
use crate::kernel::abi::PackedArgRepr;
use crate::kernel::{LaneKernelJit, compile_lane_kernel};
use radix_mir::{
    MirBlock, MirConstant, MirFilumCoordinate, MirFilumForm, MirFilumReduceOp, MirFunction,
    MirFunctionId, MirInterner, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirProgram, MirProjection, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValue,
    MirValueId, MirValueKind, ValidatedMir,
};
use radix_types::{IndexExpr, NumericWidth};

fn span() -> radix_lexer::Span {
    radix_lexer::Span::default()
}

fn local(id: u32) -> MirPlace {
    MirPlace::local(MirLocalId(id))
}

fn param(local: u32, ty: MirType, mode: MirParamMode) -> MirParam {
    MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode,
        span: span(),
    }
}

fn slot(id: u32, ty: MirType, mutable: bool) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span: span(),
    }
}

fn block(statements: Vec<MirStatement>, result: Option<MirOperand>) -> MirBlock {
    MirBlock {
        id: radix_mir::MirBlockId(0),
        statements,
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(result),
            span: span(),
        },
        span: span(),
    }
}

fn tensor_type(types: &mut TypeTable, element: radix_types::TypeId, extent: u64) -> MirType {
    let extent = types.intern_index(IndexExpr::Literal(extent));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    MirType::semantic(types.tensor_with_shape(element, shape))
}

/// A validated rank-one kernel matching `reduce via argmax/argmin ... coalesce 0`.
fn arg_extremum_jit(op: radix_mir::MirReduceOp) -> LaneKernelJit {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let int_ty = types.primitive(Primitive::Int);
    let void_ty = types.primitive(Primitive::Void);
    let source_ty = tensor_type(&mut types, f32_ty, 8);
    let output_ty = tensor_type(&mut types, i32_ty, 1);
    let (float, int, index_ty, void) = (
        MirType::semantic(f32_ty),
        MirType::semantic(int_ty),
        MirType::semantic(i32_ty),
        MirType::semantic(void_ty),
    );
    let term_id = MirFunctionId(1);
    let reduction = MirFilumReduceOp {
        virtual_domain: None,
        ordered: false,
        op,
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
        term_ty: float,
        group: None,
    };
    let tensor_extent = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(0)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::TensorExtent {
                    tensor: MirOperand::Place(local(0)),
                    axis: 0,
                },
                ty: int,
                span: span(),
            },
        },
        span: span(),
    };
    let reduce = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ThreadReduce(reduction),
                args: vec![
                    MirOperand::Place(local(0)),
                    MirOperand::Temp(MirTempId(0)),
                    MirOperand::Constant(MirConstant::Int(0)),
                    MirOperand::Constant(MirConstant::Function(term_id)),
                ],
                return_ty: index_ty,
            },
        },
        span: span(),
    };
    let output_store = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace {
                base: radix_mir::MirPlaceBase::Local(MirLocalId(1)),
                projections: vec![MirProjection::Index(MirOperand::Constant(
                    MirConstant::Int(0),
                ))],
            },
            value: MirValue {
                id: MirValueId(1),
                kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(1))),
                ty: index_ty,
                span: span(),
            },
        },
        span: span(),
    };
    let kernel = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            param(0, source_ty, MirParamMode::Ref),
            param(1, output_ty, MirParamMode::MutRef),
        ],
        locals: vec![slot(0, source_ty, false), slot(1, output_ty, true)],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: int,
                span: span(),
            },
            MirTemp {
                id: MirTempId(1),
                ty: index_ty,
                span: span(),
            },
        ],
        blocks: vec![block(vec![tensor_extent, reduce, output_store], None)],
        return_ty: void,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let term = MirFunction {
        id: term_id,
        source: None,
        name: None,
        params: vec![
            param(0, int, MirParamMode::Owned),
            param(1, float, MirParamMode::Owned),
        ],
        locals: vec![slot(0, int, false), slot(1, float, false)],
        temps: Vec::new(),
        blocks: vec![block(Vec::new(), Some(MirOperand::Place(local(1))))],
        return_ty: float,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let interner = Interner::new();
    let program = MirProgram {
        functions: vec![kernel, term],
    };
    let mut context = radix_mir::MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(program, context)
        .unwrap_or_else(|errors| panic!("arg-extremum MIR fixture rejected: {errors:?}"));
    let request = LaneKernelRequest {
        validated: &validated,
        types: &types,
        interner: &interner,
        function: MirFunctionId(0),
        params: vec![
            ParamSeed::Tensor {
                local: MirLocalId(0),
                binding: 0,
            },
            ParamSeed::Tensor {
                local: MirLocalId(1),
                binding: 1,
            },
        ],
        bindings: vec![
            BindingFact::Tensor {
                codec: CellCodec::F32,
                extent_args: vec![2],
            },
            BindingFact::Tensor {
                codec: CellCodec::I32,
                extent_args: vec![3],
            },
            BindingFact::Scalar {
                codec: CellCodec::U32,
            },
            BindingFact::Scalar {
                codec: CellCodec::U32,
            },
        ],
        recoverable: Vec::new(),
        checked_slots: Vec::new(),
    };
    compile_lane_kernel(&request)
        .unwrap_or_else(|reason| panic!("arg-extremum lane lowering declined: {reason}"))
}

fn run_arg_extremum(jit: &LaneKernelJit, values: &[f32]) -> i32 {
    let mut output = 0_i32;
    let source_extent = u32::try_from(values.len()).expect("fixture extent fits u32");
    let output_extent = 1_u32;
    let args = [
        PackedArgRepr {
            read: values.as_ptr().cast(),
            scratch: std::ptr::null_mut(),
            len: std::mem::size_of_val(values),
            element: 0,
        },
        PackedArgRepr {
            read: (&raw const output).cast(),
            scratch: (&raw mut output).cast(),
            len: std::mem::size_of_val(&output),
            element: CellCodec::I32.width(),
        },
        PackedArgRepr {
            read: (&raw const source_extent).cast(),
            scratch: std::ptr::null_mut(),
            len: std::mem::size_of::<u32>(),
            element: 0,
        },
        PackedArgRepr {
            read: (&raw const output_extent).cast(),
            scratch: std::ptr::null_mut(),
            len: std::mem::size_of::<u32>(),
            element: 0,
        },
    ];
    let mut status = [u32::MAX; 3];
    // SAFETY: descriptors point to live buffers with the declared lengths/codecs,
    // and the output scratch and status record remain writable for the call.
    unsafe { (jit.entry())(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr()) };
    assert_eq!(status[abi::STATUS_KIND], abi::STATUS_OK);
    output
}

/// Reference fold used by `--device interpreter`: first tie wins; a number
/// replaces a NaN score, while a NaN candidate never replaces a number.
fn reference_index(values: &[f32], maximum: bool) -> i32 {
    let mut winner = 0;
    let mut score = values[0];
    for (index, &candidate) in values.iter().enumerate().skip(1) {
        let better = !candidate.is_nan()
            && (score.is_nan()
                || if maximum {
                    candidate > score
                } else {
                    candidate < score
                });
        if better {
            winner = index;
            score = candidate;
        }
    }
    i32::try_from(winner).expect("fixture index fits i32")
}

// Before this lowering, --device cpu refused with ENGINE002:
// refusing to run kernel `amax` on the interpreted lane engine:
// kernel reduce operator ArgMax (the argmin counterpart ended in `ArgMin`).
#[test]
fn argmax_native_lane_matches_reference_for_ties_nan_negative_and_singleton() {
    let jit = arg_extremum_jit(radix_mir::MirReduceOp::ArgMax);
    for values in [
        &[3.0, 1.0, 3.0, -5.0][..],
        &[f32::NAN, 2.0, f32::NAN, 2.0][..],
        &[f32::NAN, f32::NAN, f32::NAN][..],
        &[-9.0, -2.0, -4.0, -2.0][..],
        &[-3.5][..],
    ] {
        assert_eq!(
            run_arg_extremum(&jit, values),
            reference_index(values, true),
            "argmax on {values:?}"
        );
    }
}

#[test]
fn argmin_native_lane_matches_reference_for_ties_nan_negative_and_singleton() {
    let jit = arg_extremum_jit(radix_mir::MirReduceOp::ArgMin);
    for values in [
        &[3.0, -5.0, 1.0, -5.0][..],
        &[f32::NAN, -2.0, f32::NAN, -2.0][..],
        &[f32::NAN, f32::NAN, f32::NAN][..],
        &[-9.0, -2.0, -4.0, -2.0][..],
        &[-3.5][..],
    ] {
        assert_eq!(
            run_arg_extremum(&jit, values),
            reference_index(values, false),
            "argmin on {values:?}"
        );
    }
}

/// A validated rank-two kernel matching `return reduce via argmax/argmin from m at [i, j]
/// thread lane`, whose result is the winner's row-major coordinate tuple.
fn rank_two_arg_extremum_jit(op: radix_mir::MirReduceOp) -> LaneKernelJit {
    rank_two_arg_extremum_jit_with_branch(op, false)
}

fn rank_two_arg_extremum_jit_with_branch(
    op: radix_mir::MirReduceOp,
    branch: bool,
) -> LaneKernelJit {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let int_ty = types.primitive(Primitive::Int);
    let void_ty = types.primitive(Primitive::Void);
    let tuple_ty = types.tuple(vec![i32_ty, i32_ty]);
    let optional_tuple_ty = types.option(tuple_ty);
    let row = types.intern_index(IndexExpr::Literal(2));
    let column = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![row, column]));
    let source_ty = MirType::semantic(types.tensor_with_shape(f32_ty, shape));
    let (float, int, index_ty, void, tuple) = (
        MirType::semantic(f32_ty),
        MirType::semantic(int_ty),
        MirType::semantic(i32_ty),
        MirType::semantic(void_ty),
        MirType::semantic(tuple_ty),
    );
    let optional_tuple = MirType::semantic(optional_tuple_ty);
    let term_id = MirFunctionId(1);
    let reduction = MirFilumReduceOp {
        virtual_domain: None,
        ordered: false,
        op,
        form: MirFilumForm::Grid,
        filum_binder: None,
        term_binder: MirLocalId(2),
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
        ],
        lane_width: 256,
        term_body: Vec::new(),
        term_captures: Some(0),
        term_result: MirLocalId(1),
        term_ty: float,
        group: None,
    };
    let extent = |temp: u32, axis: u32, value_id: u32| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(temp)),
            value: MirValue {
                id: MirValueId(value_id),
                kind: MirValueKind::TensorExtent {
                    tensor: MirOperand::Place(local(0)),
                    axis,
                },
                ty: int,
                span: span(),
            },
        },
        span: span(),
    };
    let reduce = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ThreadReduce(reduction),
                args: vec![
                    MirOperand::Place(local(0)),
                    MirOperand::Temp(MirTempId(0)),
                    MirOperand::Temp(MirTempId(1)),
                    MirOperand::Constant(MirConstant::Function(term_id)),
                ],
                return_ty: tuple,
            },
        },
        span: span(),
    };
    let mut blocks = vec![block(
        vec![extent(0, 0, 0), extent(1, 1, 1), reduce.clone()],
        Some(MirOperand::Temp(MirTempId(2))),
    )];
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    if branch {
        let mut second = reduce;
        if let MirStatementKind::RuntimeCall { call, .. } = &mut second.kind {
            if let MirIntrinsic::ThreadReduce(ref mut reduction) = call.intrinsic {
                reduction.op = radix_mir::MirReduceOp::ArgMin;
            }
        }
        blocks[0].statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(3)),
                value: MirValue {
                    id: MirValueId(2),
                    kind: MirValueKind::Binary {
                        op: radix_mir::MirBinOp::Eq,
                        lhs: MirOperand::Temp(MirTempId(0)),
                        rhs: MirOperand::Constant(MirConstant::Int(2)),
                    },
                    ty: bool_ty,
                    span: span(),
                },
            },
            span: span(),
        });
        blocks[0].terminator.kind = MirTerminatorKind::Branch {
            condition: MirOperand::Temp(MirTempId(3)),
            then_block: radix_mir::MirBlockId(1),
            else_block: radix_mir::MirBlockId(2),
        };
        let mut then_block = block(vec![second], None);
        then_block.id = radix_mir::MirBlockId(1);
        then_block.terminator.kind = MirTerminatorKind::Goto(radix_mir::MirBlockId(2));
        let mut merge = block(Vec::new(), Some(MirOperand::Temp(MirTempId(2))));
        merge.id = radix_mir::MirBlockId(2);
        blocks.extend([then_block, merge]);
    }
    let kernel = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, source_ty, MirParamMode::Ref)],
        locals: vec![slot(0, source_ty, false), slot(2, float, false)],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: int,
                span: span(),
            },
            MirTemp {
                id: MirTempId(1),
                ty: int,
                span: span(),
            },
            MirTemp {
                id: MirTempId(2),
                ty: tuple,
                span: span(),
            },
            MirTemp {
                id: MirTempId(3),
                ty: bool_ty,
                span: span(),
            },
        ],
        blocks,
        return_ty: optional_tuple,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let term = MirFunction {
        id: term_id,
        source: None,
        name: None,
        params: vec![
            param(0, int, MirParamMode::Owned),
            param(1, int, MirParamMode::Owned),
            param(2, float, MirParamMode::Owned),
        ],
        locals: vec![
            slot(0, int, false),
            slot(1, int, false),
            slot(2, float, false),
        ],
        temps: Vec::new(),
        blocks: vec![block(Vec::new(), Some(MirOperand::Place(local(2))))],
        return_ty: float,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let interner = Interner::new();
    let program = MirProgram {
        functions: vec![kernel, term],
    };
    let mut context = radix_mir::MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(program, context)
        .unwrap_or_else(|errors| panic!("rank-two arg-extremum MIR fixture rejected: {errors:?}"));
    let request = LaneKernelRequest {
        validated: &validated,
        types: &types,
        interner: &interner,
        function: MirFunctionId(0),
        params: vec![ParamSeed::Tensor {
            local: MirLocalId(0),
            binding: 0,
        }],
        bindings: vec![
            BindingFact::Tensor {
                codec: CellCodec::F32,
                extent_args: vec![2, 3],
            },
            BindingFact::Output {
                codec: CellCodec::I32,
            },
            BindingFact::Scalar {
                codec: CellCodec::U32,
            },
            BindingFact::Scalar {
                codec: CellCodec::U32,
            },
            BindingFact::Scalar {
                codec: CellCodec::U32,
            },
        ],
        recoverable: Vec::new(),
        checked_slots: Vec::new(),
    };
    let _ = void;
    let _ = index_ty;
    compile_lane_kernel(&request)
        .unwrap_or_else(|reason| panic!("rank-two arg-extremum lane lowering declined: {reason}"))
}

fn run_rank_two_arg_extremum(
    jit: &LaneKernelJit,
    rows: u32,
    columns: u32,
    values: &[f32],
) -> [i32; 2] {
    let mut output = [0_i32; 2];
    let output_extent = 2_u32;
    let args = [
        PackedArgRepr {
            read: values.as_ptr().cast(),
            scratch: std::ptr::null_mut(),
            len: std::mem::size_of_val(values),
            element: 0,
        },
        PackedArgRepr {
            read: output.as_ptr().cast(),
            scratch: output.as_mut_ptr().cast(),
            len: std::mem::size_of_val(&output),
            element: CellCodec::I32.width(),
        },
        PackedArgRepr {
            read: (&raw const rows).cast(),
            scratch: std::ptr::null_mut(),
            len: std::mem::size_of::<u32>(),
            element: 0,
        },
        PackedArgRepr {
            read: (&raw const columns).cast(),
            scratch: std::ptr::null_mut(),
            len: std::mem::size_of::<u32>(),
            element: 0,
        },
        PackedArgRepr {
            read: (&raw const output_extent).cast(),
            scratch: std::ptr::null_mut(),
            len: std::mem::size_of::<u32>(),
            element: 0,
        },
    ];
    let mut status = [u32::MAX; 3];
    // SAFETY: descriptors point to live buffers with the declared lengths/codecs,
    // and the output scratch and status record remain writable for the call.
    unsafe { (jit.entry())(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr()) };
    assert_eq!(status[abi::STATUS_KIND], abi::STATUS_OK);
    output
}

/// Reference fold over a row-major rank-two source: first tie wins, a number beats NaN.
fn reference_coordinate(values: &[f32], columns: usize, maximum: bool) -> [i32; 2] {
    let index = reference_index(values, maximum);
    let index = usize::try_from(index).expect("fixture index fits usize");
    let row = i32::try_from(index / columns).expect("fixture row fits i32");
    let column = i32::try_from(index % columns).expect("fixture column fits i32");
    [row, column]
}

// Before this lowering, --device cpu refused with ENGINE002: `kernel reduce operator
// ArgMax over rank 2` (the argmin counterpart ended in `ArgMin`).
#[test]
fn rank_two_argmax_native_lane_returns_the_lowest_row_major_coordinate() {
    let jit = rank_two_arg_extremum_jit(radix_mir::MirReduceOp::ArgMax);
    // The 5.0 tie resolves to (0, 1); the lone minimum sits at (1, 1).
    assert_eq!(
        run_rank_two_arg_extremum(&jit, 2, 3, &[1.0, 5.0, 2.0, 5.0, 0.0, 1.0]),
        [0, 1]
    );
    assert_eq!(
        run_rank_two_arg_extremum(&jit, 2, 3, &[f32::NAN, 5.0, 5.0, 4.0, 5.0, 5.0]),
        reference_coordinate(&[f32::NAN, 5.0, 5.0, 4.0, 5.0, 5.0], 3, true)
    );
    assert_eq!(
        run_rank_two_arg_extremum(&jit, 2, 3, &[3.0, 1.0, 4.0, 2.0, 3.0, 9.0]),
        reference_coordinate(&[3.0, 1.0, 4.0, 2.0, 3.0, 9.0], 3, true)
    );
}

#[test]
fn rank_two_argmin_native_lane_returns_the_lowest_row_major_coordinate() {
    let jit = rank_two_arg_extremum_jit(radix_mir::MirReduceOp::ArgMin);
    assert_eq!(
        run_rank_two_arg_extremum(&jit, 2, 3, &[4.0, 2.0, 5.0, 2.0, 9.0, 2.0]),
        [0, 1]
    );
    assert_eq!(
        run_rank_two_arg_extremum(&jit, 2, 3, &[f32::NAN, 2.0, 7.0, 2.0, 8.0, 2.0]),
        reference_coordinate(&[f32::NAN, 2.0, 7.0, 2.0, 8.0, 2.0], 3, false)
    );
    assert_eq!(
        run_rank_two_arg_extremum(&jit, 2, 3, &[3.0, 1.0, 4.0, 2.0, 3.0, 9.0]),
        reference_coordinate(&[3.0, 1.0, 4.0, 2.0, 3.0, 9.0], 3, false)
    );
}

#[test]
fn rank_two_arg_coordinates_merge_across_branch() {
    let jit = rank_two_arg_extremum_jit_with_branch(radix_mir::MirReduceOp::ArgMax, true);
    assert_eq!(
        run_rank_two_arg_extremum(&jit, 2, 3, &[1.0, 5.0, 2.0, 5.0, 0.0, 1.0]),
        [1, 1]
    );
    assert_eq!(
        run_rank_two_arg_extremum(&jit, 1, 3, &[1.0, 5.0, 2.0]),
        [0, 1]
    );
}
