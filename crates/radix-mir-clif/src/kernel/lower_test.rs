//! End-to-end lane-kernel coverage for decimal scale handling.

use crate::kernel::{BindingFact, CellCodec, LaneKernelRequest, ParamSeed, abi};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirProjection,
    MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValue, MirValueId, MirValueKind, ValidatedMir,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

fn span() -> Span {
    Span::default()
}

#[derive(Clone, Copy)]
enum ProbeElement {
    I64,
    U64,
    WordU64,
    D64,
    Bf16,
    F64,
    Bool,
}

fn probe_element_type(types: &mut TypeTable, element: ProbeElement) -> MirType {
    let id = match element {
        ProbeElement::I64 => types.sized_numeric(Primitive::Numerus, NumericWidth::I64),
        ProbeElement::U64 => types.sized_numeric(Primitive::Numerus, NumericWidth::U64),
        ProbeElement::WordU64 => types.intern(Type::ModularWord(NumericWidth::U64)),
        ProbeElement::D64 => types.sized_numeric(Primitive::Numerus, NumericWidth::D64),
        ProbeElement::F64 => types.sized_numeric(Primitive::Fractus, NumericWidth::F64),
        ProbeElement::Bf16 => types.sized_numeric(Primitive::Fractus, NumericWidth::BF16),
        ProbeElement::Bool => types.primitive(Primitive::Bivalens),
    };
    MirType::semantic(id)
}

fn probe_codec(element: ProbeElement) -> CellCodec {
    match element {
        ProbeElement::I64 | ProbeElement::D64 => CellCodec::I64,
        ProbeElement::U64 | ProbeElement::WordU64 => CellCodec::U64,
        ProbeElement::F64 => CellCodec::F64,
        ProbeElement::Bf16 => CellCodec::Bf16,
        ProbeElement::Bool => CellCodec::Bool,
    }
}

/// Compile a lane-wise typed operation. A missing right tensor means `rhs` is a literal;
/// `op == None` copies the projected left cell (the d64 tensor-boundary probe).
fn compile_probe_kernel(
    left_element: ProbeElement,
    right_element: Option<ProbeElement>,
    output_element: ProbeElement,
    value_element: ProbeElement,
    op: Option<MirBinOp>,
    rhs_constant: Option<MirConstant>,
) -> crate::kernel::LaneKernelJit {
    compile_probe_kernel_projected(
        left_element,
        right_element,
        output_element,
        value_element,
        op,
        rhs_constant,
        None,
    )
}

fn compile_probe_kernel_projected(
    left_element: ProbeElement,
    right_element: Option<ProbeElement>,
    output_element: ProbeElement,
    value_element: ProbeElement,
    op: Option<MirBinOp>,
    rhs_constant: Option<MirConstant>,
    vector_lane: Option<u8>,
) -> crate::kernel::LaneKernelJit {
    let mut types = TypeTable::new();
    let left_scalar = probe_element_type(&mut types, left_element);
    let right_scalar = right_element.map(|element| probe_element_type(&mut types, element));
    let output_scalar = probe_element_type(&mut types, output_element);
    let value_scalar = probe_element_type(&mut types, value_element);
    let extent = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let left_type = if vector_lane.is_some() {
        MirType::semantic(types.vector_with_width(left_scalar.semantic_id(), extent))
    } else {
        MirType::semantic(types.tensor_with_shape(left_scalar.semantic_id(), shape))
    };
    let right_tensor =
        right_scalar.map(|ty| MirType::semantic(types.tensor_with_shape(ty.semantic_id(), shape)));
    let output_tensor =
        MirType::semantic(types.tensor_with_shape(output_scalar.semantic_id(), shape));
    let lane_type = MirType::semantic(types.primitive(Primitive::Numerus));
    let unit_type = MirType::semantic(types.primitive(Primitive::Vacuum));
    let output_local = if right_tensor.is_some() { 2 } else { 1 };
    let lane_local = output_local + 1;
    let param = |id, ty, mode| MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode,
        span: span(),
    };
    let local = |id, ty, mutable| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span: span(),
    };
    let lane = MirOperand::Place(MirPlace::local(MirLocalId(lane_local)));
    let indexed = |id| {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(id)),
            projections: vec![MirProjection::Index(lane.clone())],
        })
    };
    let left = MirOperand::Place(MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vector_lane.map_or_else(
            || vec![MirProjection::Index(lane.clone())],
            |lane| vec![MirProjection::VectorLane(lane)],
        ),
    });
    let right = if let Some(constant) = rhs_constant {
        MirOperand::Constant(constant)
    } else {
        indexed(1)
    };
    let kind = match op {
        Some(op) => MirValueKind::Binary {
            op,
            lhs: left,
            rhs: right,
        },
        None => MirValueKind::Operand(left),
    };
    let value = MirValue {
        id: MirValueId(0),
        kind,
        ty: value_scalar,
        span: span(),
    };
    let statement = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace {
                base: MirPlaceBase::Local(MirLocalId(output_local)),
                projections: vec![MirProjection::Index(lane)],
            },
            value,
        },
        span: span(),
    };
    let mut params = vec![param(0, left_type, MirParamMode::Ref)];
    let mut locals = vec![local(0, left_type, false)];
    if let Some(right_tensor) = right_tensor {
        params.push(param(1, right_tensor, MirParamMode::Ref));
        locals.push(local(1, right_tensor, false));
    }
    params.push(param(output_local, output_tensor, MirParamMode::MutRef));
    params.push(param(lane_local, lane_type, MirParamMode::Owned));
    locals.push(local(output_local, output_tensor, true));
    locals.push(local(lane_local, lane_type, false));
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![statement],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: unit_type,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![function],
        },
        MirValidationContext::new(&types),
    )
    .expect("probe lane MIR validates");
    let interner = Interner::new();
    let mut params = vec![ParamSeed::Tensor {
        local: MirLocalId(0),
        binding: 0,
    }];
    let mut bindings = vec![BindingFact::Tensor {
        codec: probe_codec(left_element),
        extent_args: Vec::new(),
    }];
    if let Some(right_element) = right_element {
        params.push(ParamSeed::Tensor {
            local: MirLocalId(1),
            binding: 1,
        });
        bindings.push(BindingFact::Tensor {
            codec: probe_codec(right_element),
            extent_args: Vec::new(),
        });
    }
    params.push(ParamSeed::Tensor {
        local: MirLocalId(output_local),
        binding: bindings.len(),
    });
    bindings.push(BindingFact::Tensor {
        codec: probe_codec(output_element),
        extent_args: Vec::new(),
    });
    params.push(ParamSeed::Lane {
        local: MirLocalId(lane_local),
    });
    crate::kernel::compile_lane_kernel(&LaneKernelRequest {
        validated: &validated,
        types: &types,
        interner: &interner,
        function: MirFunctionId(0),
        params,
        bindings,
        recoverable: Vec::new(),
        checked_slots: Vec::new(),
    })
    .expect("compile probe lane kernel")
}

fn invoke_probe(jit: &crate::kernel::LaneKernelJit, args: &mut [abi::PackedArgRepr]) -> [u32; 3] {
    let mut status = [u32::MAX; 3];
    // SAFETY: descriptors refer to four live cells each; writable scratch is exclusive during
    // the call, and the descriptor lengths agree with the typed cell slices.
    unsafe { (jit.entry())(0, 4, args.as_ptr(), args.len(), status.as_mut_ptr()) };
    status
}

fn descriptor<T>(read: &[T], element: u32) -> abi::PackedArgRepr {
    abi::PackedArgRepr {
        read: read.as_ptr().cast(),
        scratch: std::ptr::null_mut(),
        len: std::mem::size_of_val(read),
        element,
    }
}

fn writable_descriptor<T>(values: &mut [T], element: u32) -> abi::PackedArgRepr {
    let pointer = values.as_mut_ptr();
    abi::PackedArgRepr {
        read: pointer.cast(),
        scratch: pointer.cast(),
        len: std::mem::size_of_val(values),
        element,
    }
}

fn compile_read_after_write_kernel(initial_write: bool) -> crate::kernel::LaneKernelJit {
    let mut types = TypeTable::new();
    let scalar = MirType::semantic(types.sized_numeric(Primitive::Numerus, NumericWidth::I32));
    let extent = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.tensor_with_shape(scalar.semantic_id(), shape));
    let lane_ty = MirType::semantic(types.primitive(Primitive::Numerus));
    let unit_ty = MirType::semantic(types.primitive(Primitive::Vacuum));
    let lane = MirOperand::Place(MirPlace::local(MirLocalId(1)));
    let cell = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Index(lane.clone())],
    };
    let statements = [
        MirStatement {
            kind: MirStatementKind::Assign {
                place: cell.clone(),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                    ty: scalar,
                    span: span(),
                },
            },
            span: span(),
        },
        MirStatement {
            kind: MirStatementKind::Assign {
                place: cell,
                value: MirValue {
                    id: MirValueId(1),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![MirProjection::Index(lane)],
                        }),
                        rhs: MirOperand::Constant(MirConstant::Int(10)),
                    },
                    ty: scalar,
                    span: span(),
                },
            },
            span: span(),
        },
    ];
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: tensor,
                mode: MirParamMode::MutRef,
                span: span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: lane_ty,
                mode: MirParamMode::Owned,
                span: span(),
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor,
                mutable: true,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: lane_ty,
                mutable: false,
                span: span(),
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: statements
                .into_iter()
                .skip(usize::from(!initial_write))
                .collect(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: unit_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![function],
        },
        MirValidationContext::new(&types),
    )
    .expect("same-coordinate native probe validates");
    let interner = Interner::new();
    crate::kernel::compile_lane_kernel(&LaneKernelRequest {
        validated: &validated,
        types: &types,
        interner: &interner,
        function: MirFunctionId(0),
        params: vec![
            ParamSeed::Tensor {
                local: MirLocalId(0),
                binding: 0,
            },
            ParamSeed::Lane {
                local: MirLocalId(1),
            },
        ],
        bindings: vec![BindingFact::Tensor {
            codec: CellCodec::I32,
            extent_args: Vec::new(),
        }],
        recoverable: Vec::new(),
        checked_slots: Vec::new(),
    })
    .expect("compile read-after-write lane kernel")
}

/// A lane's second read of its own output cell must see the first store, not the immutable launch
/// snapshot. The distinct read and scratch arrays make stale-snapshot loads visible.
#[test]
fn same_lane_read_after_write_uses_the_private_scratch_cell() {
    let jit = compile_read_after_write_kernel(true);
    let read = [100_i32; 4];
    let mut scratch = [100_i32; 4];
    let args = [abi::PackedArgRepr {
        read: read.as_ptr().cast(),
        scratch: scratch.as_mut_ptr().cast(),
        len: std::mem::size_of_val(&read),
        element: 4,
    }];
    let mut status = [u32::MAX; 3];
    // SAFETY: the descriptor views and status remain live and correctly sized through execution.
    unsafe { (jit.entry())(0, 4, args.as_ptr(), args.len(), status.as_mut_ptr()) };
    assert_eq!(status, [abi::STATUS_OK, abi::LANE_NONE, 0]);
    assert_eq!(scratch, [11; 4]);
}

/// Before its first store a writable cell still contains the launch value, including when the
/// native call covers only a subrange of lanes. Entry-selected pointers must dominate that read.
#[test]
fn read_modify_write_starts_from_the_launch_value_in_a_partial_chunk() {
    let jit = compile_read_after_write_kernel(false);
    let read = [100_i32; 4];
    let mut scratch = read;
    let args = [abi::PackedArgRepr {
        read: read.as_ptr().cast(),
        scratch: scratch.as_mut_ptr().cast(),
        len: std::mem::size_of_val(&read),
        element: 4,
    }];
    let mut status = [u32::MAX; 3];
    // SAFETY: both descriptor views cover all four cells and remain live; scratch is exclusive.
    unsafe { (jit.entry())(1, 3, args.as_ptr(), args.len(), status.as_mut_ptr()) };
    assert_eq!(status, [abi::STATUS_OK, abi::LANE_NONE, 0]);
    assert_eq!(scratch, [100, 110, 110, 100]);
    assert_eq!(read, [100; 4]);
}

fn lane_decimal_kernel(op: MirBinOp, direct_store: bool) -> (TypeTable, Interner, MirProgram) {
    let mut types = TypeTable::new();
    let d64_id = types.sized_numeric(Primitive::Numerus, NumericWidth::D64);
    let d64 = MirType::semantic(d64_id);
    let extent = types.intern_index(IndexExpr::Literal(8));
    let index = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.tensor_with_shape(d64_id, index));
    let lane = MirType::semantic(types.primitive(Primitive::Numerus));
    let vacuum = MirType::semantic(types.primitive(Primitive::Vacuum));
    let param = |id, ty, mode| MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode,
        span: span(),
    };
    let local = |id, ty, mutable| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span: span(),
    };
    let lane_operand = MirOperand::Place(MirPlace::local(MirLocalId(3)));
    let indexed = |id| {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(id)),
            projections: vec![MirProjection::Index(lane_operand.clone())],
        })
    };
    let value = MirValue {
        id: MirValueId(0),
        kind: MirValueKind::Binary {
            op,
            lhs: indexed(0),
            rhs: indexed(1),
        },
        ty: d64,
        span: span(),
    };
    let target = if direct_store {
        MirPlace {
            base: MirPlaceBase::Local(MirLocalId(2)),
            projections: vec![MirProjection::Index(lane_operand.clone())],
        }
    } else {
        MirPlace::local(MirLocalId(4))
    };
    let statement = MirStatement {
        kind: MirStatementKind::Assign {
            place: target,
            value,
        },
        span: span(),
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            param(0, tensor, MirParamMode::Ref),
            param(1, tensor, MirParamMode::Ref),
            param(2, tensor, MirParamMode::MutRef),
            param(3, lane, MirParamMode::Owned),
        ],
        locals: vec![
            local(0, tensor, false),
            local(1, tensor, false),
            local(2, tensor, true),
            local(3, lane, false),
            local(4, d64, false),
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![statement],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };
    (
        types,
        Interner::new(),
        MirProgram {
            functions: vec![function],
        },
    )
}

fn compile_decimal_kernel(
    op: MirBinOp,
    direct_store: bool,
) -> Result<crate::kernel::LaneKernelJit, String> {
    let (types, interner, program) = lane_decimal_kernel(op, direct_store);
    let validated = ValidatedMir::new(program, MirValidationContext::new(&types))
        .expect("decimal lane MIR validates");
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
            ParamSeed::Tensor {
                local: MirLocalId(2),
                binding: 2,
            },
            ParamSeed::Lane {
                local: MirLocalId(3),
            },
        ],
        bindings: vec![
            BindingFact::Tensor {
                codec: CellCodec::I64,
                extent_args: Vec::new(),
            },
            BindingFact::Tensor {
                codec: CellCodec::I64,
                extent_args: Vec::new(),
            },
            BindingFact::Tensor {
                codec: CellCodec::I64,
                extent_args: Vec::new(),
            },
        ],
        recoverable: Vec::new(),
        checked_slots: Vec::new(),
    };
    crate::kernel::compile_lane_kernel(&request)
}

fn execute_decimal_kernel(op: MirBinOp, lhs: &[i64], rhs: &[i64]) -> (Vec<i64>, [u32; 3]) {
    assert_eq!(lhs.len(), rhs.len());
    let jit = compile_decimal_kernel(op, true).expect("compile decimal lane kernel");
    let mut output = vec![0_i64; lhs.len()];
    let args = [
        abi::PackedArgRepr {
            read: lhs.as_ptr().cast(),
            scratch: std::ptr::null_mut(),
            len: std::mem::size_of_val(lhs),
            element: 0,
        },
        abi::PackedArgRepr {
            read: rhs.as_ptr().cast(),
            scratch: std::ptr::null_mut(),
            len: std::mem::size_of_val(rhs),
            element: 0,
        },
        abi::PackedArgRepr {
            read: output.as_ptr().cast(),
            scratch: output.as_mut_ptr().cast(),
            len: std::mem::size_of_val(output.as_slice()),
            element: 8,
        },
    ];
    let mut status = [u32::MAX; 3];
    // SAFETY: the three descriptors point to live, correctly sized i64 slices;
    // the writable output scratch remains exclusively borrowed for this call.
    unsafe {
        (jit.entry())(
            0,
            u32::try_from(lhs.len()).expect("fixture lane count fits u32"),
            args.as_ptr(),
            args.len(),
            status.as_mut_ptr(),
        );
    };
    (output, status)
}

fn run_decimal_kernel(op: MirBinOp, lhs: &[i64], rhs: &[i64]) -> Vec<i64> {
    let (output, status) = execute_decimal_kernel(op, lhs, rhs);
    assert_eq!(status, [abi::STATUS_OK, abi::LANE_NONE, 0]);
    output
}

fn rhe(numerator: i128, denominator: i128) -> i128 {
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    let twice = remainder.abs() * 2;
    let divisor = denominator.abs();
    if twice > divisor || (twice == divisor && quotient % 2 != 0) {
        quotient
            + if (numerator < 0) == (denominator < 0) {
                1
            } else {
                -1
            }
    } else {
        quotient
    }
}

#[test]
fn d64_lane_intermediates_decline_with_a_named_reason() {
    let Err(error) = compile_decimal_kernel(MirBinOp::Mul, false) else {
        panic!("a scale-carrying intermediate must not be rounded early");
    };
    assert_eq!(error, "d64 intermediate scale retention");
}

#[test]
fn d64_lane_products_rescale_fractional_and_negative_carriers() {
    // Scale-eight carriers: 1.5 × 2, 0.42 × 0.1, half-even ties after the
    // scale-16 product, and both signs.
    let lhs = [
        150_000_000,
        42_000_000,
        100_000_001,
        100_000_003,
        -100_000_003,
        -150_000_000,
        i64::MAX,
        i64::MIN,
    ];
    let rhs = [
        200_000_000,
        10_000_000,
        50_000_000,
        50_000_000,
        50_000_000,
        -200_000_000,
        100_000_000,
        100_000_000,
    ];
    let got = run_decimal_kernel(MirBinOp::Mul, &lhs, &rhs);
    for index in 0..lhs.len() {
        assert_eq!(
            got[index],
            i64::try_from(rhe(
                i128::from(lhs[index]) * i128::from(rhs[index]),
                100_000_000
            ))
            .expect("fixture product fits i64"),
            "product lane {index}"
        );
    }
    assert_eq!(got[0], 300_000_000);
    assert_eq!(got[2], 50_000_000);
    assert_eq!(got[3], 50_000_002);
    assert_eq!(got[4], -50_000_002);
    assert_eq!(got[6], i64::MAX);
    assert_eq!(got[7], i64::MIN);
}

#[test]
fn d64_lane_product_overflow_reports_the_arithmetic_fault() {
    let lhs = [i64::MAX; 8];
    let rhs = [i64::MAX; 8];
    let (_, status) = execute_decimal_kernel(MirBinOp::Mul, &lhs, &rhs);
    assert_eq!(status, [abi::STATUS_FATAL, 0, abi::FATAL_ARITHMETIC]);
}

#[test]
fn d64_lane_division_zero_and_overflow_report_arithmetic_faults() {
    let lhs = [i64::MIN; 8];
    let denominator = [1_i64; 8];
    let (_, overflow) = execute_decimal_kernel(MirBinOp::Div, &lhs, &denominator);
    assert_eq!(overflow, [abi::STATUS_FATAL, 0, abi::FATAL_ARITHMETIC]);

    let numerator = [1_i64; 8];
    let zero = [0_i64; 8];
    let (_, division_by_zero) = execute_decimal_kernel(MirBinOp::Div, &numerator, &zero);
    assert_eq!(
        division_by_zero,
        [abi::STATUS_FATAL, 0, abi::FATAL_ARITHMETIC]
    );
}

#[test]
fn d64_lane_quotients_prescale_and_round_half_even() {
    let lhs = [100_000_000, -100_000_000, 3, -3, 5, -5, i64::MAX, i64::MIN];
    let rhs = [
        300_000_000,
        300_000_000,
        200_000_000,
        200_000_000,
        200_000_000,
        200_000_000,
        i64::MAX,
        100_000_000,
    ];
    let got = run_decimal_kernel(MirBinOp::Div, &lhs, &rhs);
    for index in 0..lhs.len() {
        assert_eq!(
            got[index],
            i64::try_from(rhe(
                i128::from(lhs[index]) * 100_000_000,
                i128::from(rhs[index])
            ))
            .expect("fixture quotient fits i64"),
            "quotient lane {index}"
        );
    }
    assert_eq!(got[0], 33_333_333);
    assert_eq!(&got[2..6], &[2, -2, 2, -2]);
    assert_eq!(got[6], 100_000_000);
    assert_eq!(got[7], i64::MIN);
}

#[test]
fn vector_lane_projection_loads_the_selected_packed_cell() {
    let jit = compile_probe_kernel_projected(
        ProbeElement::I64,
        None,
        ProbeElement::I64,
        ProbeElement::I64,
        Some(MirBinOp::Add),
        Some(MirConstant::Int(5)),
        Some(2),
    );
    let input = [10_i64, 20, 30, 40];
    let mut output = [0_i64; 4];
    let mut args = [descriptor(&input, 0), writable_descriptor(&mut output, 8)];
    assert_eq!(
        invoke_probe(&jit, &mut args),
        [abi::STATUS_OK, abi::LANE_NONE, 0]
    );
    assert_eq!(output, [35, 35, 35, 35]);
}

#[test]
fn vector_lane_stores_decline_without_a_writable_vector_binding() {
    let mut types = TypeTable::new();
    let scalar = types.sized_numeric(Primitive::Numerus, NumericWidth::I64);
    let width = types.intern_index(IndexExpr::Literal(4));
    let vector = MirType::semantic(types.vector_with_width(scalar, width));
    let unit = MirType::semantic(types.primitive(Primitive::Vacuum));
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: vector,
            mode: MirParamMode::MutRef,
            span: span(),
        }],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: vector,
            mutable: true,
            span: span(),
        }],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(0)),
                        projections: vec![MirProjection::VectorLane(1)],
                    },
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(7))),
                        ty: MirType::semantic(scalar),
                        span: span(),
                    },
                },
                span: span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: unit,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    };
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![function],
        },
        MirValidationContext::new(&types),
    )
    .expect("vector store MIR validates");
    let interner = Interner::new();
    let result = crate::kernel::compile_lane_kernel(&LaneKernelRequest {
        validated: &validated,
        types: &types,
        interner: &interner,
        function: MirFunctionId(0),
        params: vec![ParamSeed::Tensor {
            local: MirLocalId(0),
            binding: 0,
        }],
        bindings: vec![BindingFact::Tensor {
            codec: CellCodec::I64,
            extent_args: Vec::new(),
        }],
        recoverable: Vec::new(),
        checked_slots: Vec::new(),
    });
    assert_eq!(
        result.err().as_deref(),
        Some("kernel tensor projection"),
        "read-only packed vector support must not emit a store through a null scratch pointer"
    );
}

#[test]
fn kernel_u64_constant_lowers_as_its_full_bit_pattern() {
    let jit = compile_probe_kernel(
        ProbeElement::WordU64,
        None,
        ProbeElement::WordU64,
        ProbeElement::WordU64,
        Some(MirBinOp::BitXor),
        Some(MirConstant::UInt(u64::MAX)),
    );
    let input = [0_u64, 1, 1_u64 << 63, u64::MAX];
    let mut output = [0_u64; 4];
    let mut args = [descriptor(&input, 0), writable_descriptor(&mut output, 8)];
    assert_eq!(
        invoke_probe(&jit, &mut args),
        [abi::STATUS_OK, abi::LANE_NONE, 0]
    );
    assert_eq!(output, [u64::MAX, u64::MAX - 1, (1_u64 << 63) - 1, 0]);
}

#[test]
fn kernel_signed_and_unsigned_shifts_match_runner_edges() {
    let signed_left_shift = compile_probe_kernel(
        ProbeElement::I64,
        Some(ProbeElement::I64),
        ProbeElement::I64,
        ProbeElement::I64,
        Some(MirBinOp::Shl),
        None,
    );
    let left = [-1_i64, 2, 0, -1];
    let counts = [1_i64, 3, 64, 63];
    let mut output = [0_i64; 4];
    let mut args = [
        descriptor(&left, 0),
        descriptor(&counts, 0),
        writable_descriptor(&mut output, 8),
    ];
    assert_eq!(
        invoke_probe(&signed_left_shift, &mut args),
        [abi::STATUS_OK, abi::LANE_NONE, 0]
    );
    assert_eq!(output, [-2, 16, 0, i64::MIN]);

    let left = [1_i64, 0, 0, 0];
    let counts = [63_i64, 0, 0, 0];
    let mut output = [0_i64; 4];
    let mut args = [
        descriptor(&left, 0),
        descriptor(&counts, 0),
        writable_descriptor(&mut output, 8),
    ];
    assert_eq!(
        invoke_probe(&signed_left_shift, &mut args),
        [abi::STATUS_FATAL, 0, abi::FATAL_ARITHMETIC]
    );

    let signed_right_shift = compile_probe_kernel(
        ProbeElement::I64,
        Some(ProbeElement::I64),
        ProbeElement::I64,
        ProbeElement::I64,
        Some(MirBinOp::Shr),
        None,
    );
    let left = [-5_i64, -1, i64::MIN, 9];
    let counts = [1_i64, 64, 63, 64];
    let mut output = [0_i64; 4];
    let mut args = [
        descriptor(&left, 0),
        descriptor(&counts, 0),
        writable_descriptor(&mut output, 8),
    ];
    assert_eq!(
        invoke_probe(&signed_right_shift, &mut args),
        [abi::STATUS_OK, abi::LANE_NONE, 0]
    );
    assert_eq!(output, [-3, -1, -1, 0]);

    let unsigned_left_shift = compile_probe_kernel(
        ProbeElement::U64,
        Some(ProbeElement::I64),
        ProbeElement::U64,
        ProbeElement::U64,
        Some(MirBinOp::Shl),
        None,
    );
    let left = [0_u64, 1, 1, 3];
    let counts = [64_i64, 63, 1, 0];
    let mut output = [0_u64; 4];
    let mut args = [
        descriptor(&left, 0),
        descriptor(&counts, 0),
        writable_descriptor(&mut output, 8),
    ];
    assert_eq!(
        invoke_probe(&unsigned_left_shift, &mut args),
        [abi::STATUS_OK, abi::LANE_NONE, 0]
    );
    assert_eq!(output, [0, 1_u64 << 63, 2, 3]);

    let unsigned_right_shift = compile_probe_kernel(
        ProbeElement::U64,
        Some(ProbeElement::I64),
        ProbeElement::U64,
        ProbeElement::U64,
        Some(MirBinOp::Shr),
        None,
    );
    let left = [1_u64 << 63, u64::MAX, 17, 1];
    let counts = [1_i64, 64, 4, 64];
    let mut output = [0_u64; 4];
    let mut args = [
        descriptor(&left, 0),
        descriptor(&counts, 0),
        writable_descriptor(&mut output, 8),
    ];
    assert_eq!(
        invoke_probe(&unsigned_right_shift, &mut args),
        [abi::STATUS_OK, abi::LANE_NONE, 0]
    );
    assert_eq!(output, [1_u64 << 62, 0, 1, 0]);

    // The word carrier is modular: bits shifted beyond bit 63 are discarded rather than
    // producing the checked-integer overflow status.
    let word_shl = compile_probe_kernel(
        ProbeElement::WordU64,
        Some(ProbeElement::I64),
        ProbeElement::WordU64,
        ProbeElement::WordU64,
        Some(MirBinOp::Shl),
        None,
    );
    let left = [u64::MAX, 1, 3, 9];
    let counts = [1_i64, 63, 64, 0];
    let mut output = [0_u64; 4];
    let mut args = [
        descriptor(&left, 0),
        descriptor(&counts, 0),
        writable_descriptor(&mut output, 8),
    ];
    assert_eq!(
        invoke_probe(&word_shl, &mut args),
        [abi::STATUS_OK, abi::LANE_NONE, 0]
    );
    assert_eq!(output, [u64::MAX - 1, 1_u64 << 63, 0, 9]);

    // Negative counts are runner arithmetic faults, not masked machine shifts.
    let left = [1_i64, 0, 0, 0];
    let counts = [-1_i64, 0, 0, 0];
    let mut output = [0_i64; 4];
    let mut args = [
        descriptor(&left, 0),
        descriptor(&counts, 0),
        writable_descriptor(&mut output, 8),
    ];
    assert_eq!(
        invoke_probe(&signed_left_shift, &mut args),
        [abi::STATUS_FATAL, 0, abi::FATAL_ARITHMETIC]
    );
}

#[test]
fn kernel_mixed_signed_unsigned_compare_uses_mathematical_order() {
    let unsigned_left = compile_probe_kernel(
        ProbeElement::U64,
        Some(ProbeElement::I64),
        ProbeElement::Bool,
        ProbeElement::Bool,
        Some(MirBinOp::Gt),
        None,
    );
    let left = [0_u64, u64::MAX, 1_u64 << 63, 0];
    let right = [-1_i64, -1, i64::MIN, 0];
    let mut output = [0_u32; 4];
    let mut args = [
        descriptor(&left, 0),
        descriptor(&right, 0),
        writable_descriptor(&mut output, 4),
    ];
    assert_eq!(
        invoke_probe(&unsigned_left, &mut args),
        [abi::STATUS_OK, abi::LANE_NONE, 0]
    );
    assert_eq!(output, [1, 1, 1, 0]);

    let signed_left = compile_probe_kernel(
        ProbeElement::I64,
        Some(ProbeElement::U64),
        ProbeElement::Bool,
        ProbeElement::Bool,
        Some(MirBinOp::Lt),
        None,
    );
    let left = [-1_i64, 0, 5, i64::MAX];
    let right = [0_u64, u64::MAX, 4, 1_u64 << 63];
    let mut output = [0_u32; 4];
    let mut args = [
        descriptor(&left, 0),
        descriptor(&right, 0),
        writable_descriptor(&mut output, 4),
    ];
    assert_eq!(
        invoke_probe(&signed_left, &mut args),
        [abi::STATUS_OK, abi::LANE_NONE, 0]
    );
    assert_eq!(output, [1, 1, 0, 1]);
}

#[test]
fn kernel_unsigned_compare_uses_unsigned_order_for_high_bit_values() {
    let jit = compile_probe_kernel(
        ProbeElement::U64,
        None,
        ProbeElement::Bool,
        ProbeElement::Bool,
        Some(MirBinOp::Gt),
        Some(MirConstant::UInt(1)),
    );
    let input = [1_u64 << 63, u64::MAX, 1, 0];
    let mut output = [0_u32; 4];
    let mut args = [descriptor(&input, 0), writable_descriptor(&mut output, 4)];
    assert_eq!(
        invoke_probe(&jit, &mut args),
        [abi::STATUS_OK, abi::LANE_NONE, 0]
    );
    assert_eq!(output, [1, 1, 0, 0]);
}

#[test]
fn kernel_d64_tensor_cell_load_and_store_preserve_scale_eight_bits() {
    let jit = compile_probe_kernel(
        ProbeElement::D64,
        None,
        ProbeElement::D64,
        ProbeElement::D64,
        None,
        None,
    );
    let input = [0_i64, 42_000_000, -123_456_789, i64::MAX];
    let mut output = [0_i64; 4];
    let mut args = [descriptor(&input, 0), writable_descriptor(&mut output, 8)];
    assert_eq!(
        invoke_probe(&jit, &mut args),
        [abi::STATUS_OK, abi::LANE_NONE, 0]
    );
    assert_eq!(output, input);
}

#[path = "arg_extremum_test.rs"]
mod arg_extremum_tests;

#[test]
fn bf16_lane_transport_preserves_two_byte_cells() {
    let jit = compile_probe_kernel(
        ProbeElement::Bf16,
        None,
        ProbeElement::Bf16,
        ProbeElement::Bf16,
        None,
        None,
    );
    for input in [[0_u16, 0x8000, 0x3f80, 0xbf80], [1, 0x7f80, 0xff80, 0x7fc0]] {
        let mut output = [0xdead_u16; 4];
        let status = invoke_probe(
            &jit,
            &mut [descriptor(&input, 2), writable_descriptor(&mut output, 2)],
        );
        assert_eq!(status[0], abi::STATUS_OK);
        assert_eq!(output, input);
    }
}

#[test]
fn bf16_lane_stores_round_ties_even_and_keep_nan() {
    let jit = compile_probe_kernel(
        ProbeElement::F64,
        None,
        ProbeElement::Bf16,
        ProbeElement::Bf16,
        Some(MirBinOp::Mul),
        Some(MirConstant::Float(1.0)),
    );
    let input = [1.003_906_25_f64, 1.011_718_75, f64::NAN, -0.0];
    let mut output = [0xdead_u16; 4];
    let status = invoke_probe(
        &jit,
        &mut [descriptor(&input, 8), writable_descriptor(&mut output, 2)],
    );
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [0x3f80, 0x3f82, 0x7fc0, 0x8000]);
}

/// Isolate native cell access from compiler, dispatcher and process startup costs.
/// Run saved before/after test binaries alternately with `--ignored --nocapture`.
#[test]
#[ignore = "manual native tensor-load timing probe"]
fn native_tensor_load_timings() {
    const LANES: u32 = 65_536;
    const REPEATS: u32 = 2_000;
    let readonly = compile_probe_kernel(
        ProbeElement::I64,
        None,
        ProbeElement::I64,
        ProbeElement::I64,
        None,
        None,
    );
    let read_after_write = compile_read_after_write_kernel(true);
    let lanes = usize::try_from(LANES).expect("probe lane count fits usize");
    let read = vec![100_i64; lanes];
    let mut output = vec![0_i64; lanes];
    let readonly_args = [descriptor(&read, 0), writable_descriptor(&mut output, 8)];
    let snapshot = vec![100_i32; lanes];
    let mut scratch = snapshot.clone();
    let read_after_write_args = [abi::PackedArgRepr {
        read: snapshot.as_ptr().cast(),
        scratch: scratch.as_mut_ptr().cast(),
        len: std::mem::size_of_val(snapshot.as_slice()),
        element: 4,
    }];
    for (name, jit, args) in [
        ("readonly", &readonly, readonly_args.as_slice()),
        (
            "read_after_write",
            &read_after_write,
            read_after_write_args.as_slice(),
        ),
    ] {
        let mut status = [u32::MAX; 3];
        let entry = jit.entry();
        // SAFETY: every descriptor covers LANES live cells; scratch is exclusive and status
        // holds all three words. The JIT images and allocations outlive the timed calls.
        unsafe { entry(0, LANES, args.as_ptr(), args.len(), status.as_mut_ptr()) };
        let started = std::time::Instant::now();
        for _ in 0..REPEATS {
            // SAFETY: the same live, disjoint descriptor views remain valid on every call.
            unsafe {
                entry(0, LANES, args.as_ptr(), args.len(), status.as_mut_ptr());
            }
        }
        let elapsed = started.elapsed();
        assert_eq!(status, [abi::STATUS_OK, abi::LANE_NONE, 0]);
        println!(
            "{name}: {:.3} ns/lane",
            elapsed.as_secs_f64() * 1e9 / f64::from(LANES) / f64::from(REPEATS)
        );
    }
    assert_eq!(output, read);
    println!("read_after_write first cell: {}", scratch[0]);
    std::hint::black_box(scratch);
}
