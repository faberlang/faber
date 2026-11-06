//! End-to-end lane-kernel coverage for decimal scale handling.

use crate::kernel::{BindingFact, CellCodec, LaneKernelRequest, ParamSeed, abi};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirFunction, MirFunctionId, MirLocal, MirLocalId, MirOperand,
    MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirProjection, MirStatement,
    MirStatementKind, MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue,
    MirValueId, MirValueKind, ValidatedMir,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

fn span() -> Span {
    Span::default()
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
            lhs.len() as u32,
            args.as_ptr(),
            args.len(),
            status.as_mut_ptr(),
        )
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
    let error = match compile_decimal_kernel(MirBinOp::Mul, false) {
        Ok(_) => panic!("a scale-carrying intermediate must not be rounded early"),
        Err(error) => error,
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
            rhe(i128::from(lhs[index]) * i128::from(rhs[index]), 100_000_000) as i64,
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
            rhe(i128::from(lhs[index]) * 100_000_000, i128::from(rhs[index])) as i64,
            "quotient lane {index}"
        );
    }
    assert_eq!(got[0], 33_333_333);
    assert_eq!(&got[2..6], &[2, -2, 2, -2]);
    assert_eq!(got[6], 100_000_000);
    assert_eq!(got[7], i64::MIN);
}
