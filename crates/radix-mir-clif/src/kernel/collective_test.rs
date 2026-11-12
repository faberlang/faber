//! Execute the generated entries with poisoned outputs, including cancellation,
//! empty scans, exclusive/reverse traversal, and intermediate binary32 rounding.

// The oracle intentionally rounds the exact binary64 total at a binary32 cell store.
#![allow(clippy::cast_possible_truncation)]

use super::abi;

use super::*;
use radix_lexer::{Interner, Span};
use radix_mir::*;
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

#[derive(Clone, Copy)]
enum Probe {
    Copy,
    Product,
    Lift,
    DeclaredSum,
    Scan { exclusive: bool, reverse: bool },
}

fn compile(probe: Probe) -> LaneKernelJit {
    let span = Span::default();
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Fractus, NumericWidth::F32);
    let float = MirType::semantic(f32_id);
    let integer = MirType::semantic(types.primitive(Primitive::Numerus));
    let extent = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.tensor_with_shape(f32_id, shape));
    let local = |id| MirOperand::Place(MirPlace::local(MirLocalId(id)));
    let param = |id, ty| MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: MirParamMode::Ref,
        span,
    };
    let scalar_result = matches!(probe, Probe::DeclaredSum);
    let result_ty = if scalar_result { float } else { tensor };
    let mut statements = Vec::new();
    let mut functions = Vec::new();
    let intrinsic = match probe {
        Probe::Copy => None,
        Probe::Product => Some(MirIntrinsic::Collection(MirCollectionOp::TensorMul)),
        Probe::Lift => Some(MirIntrinsic::TensorLift(MirLiftOp::Mul)),
        Probe::DeclaredSum => Some(MirIntrinsic::FilumReduce(MirFilumReduceOp {
            op: MirReduceOp::Sum,
            form: MirFilumForm::Declared,
            filum_binder: None,
            term_binder: MirLocalId(1),
            term_binder_name: None,
            coordinates: vec![MirFilumCoordinate {
                local: MirLocalId(2),
                name: None,
            }],
            lane_width: 32,
            term_body: vec![],
            term_captures: None,
            term_result: MirLocalId(1),
            term_ty: float,
            group: None,
        })),
        Probe::Scan { exclusive, reverse } => {
            functions.push(MirFunction {
                id: MirFunctionId(1),
                source: None,
                name: None,
                params: vec![param(0, integer), param(1, float)],
                locals: vec![],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(local(1))),
                        span,
                    },
                    span,
                }],
                return_ty: float,
                error_ty: None,
                is_async: false,
                is_generator: false,
                shader_stage: None,
                span,
            });
            Some(MirIntrinsic::Scan(MirScanOp {
                op: MirReduceOp::Sum,
                total: if exclusive {
                    MirScanTotal::Exclusive
                } else {
                    MirScanTotal::Inclusive
                },
                reverse,
                rank: 1,
                term_ty: float,
                result_element_ty: float,
                term_captures: 0,
                group: None,
            }))
        }
    };
    if let Some(intrinsic) = intrinsic {
        let mut args = vec![local(0)];
        if matches!(probe, Probe::Product | Probe::Lift) {
            args.push(MirOperand::Constant(MirConstant::Float(
                1.0 + 2_f64.powi(-24),
            )));
        }
        if matches!(probe, Probe::Scan { .. }) {
            args.push(MirOperand::Constant(MirConstant::Function(MirFunctionId(
                1,
            ))));
        }
        statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(0))),
                call: MirRuntimeCall {
                    intrinsic,
                    args,
                    return_ty: result_ty,
                },
            },
            span,
        });
    }
    let result = if matches!(probe, Probe::Copy) {
        local(0)
    } else {
        MirOperand::Temp(MirTempId(0))
    };
    functions.insert(
        0,
        MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, tensor)],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: tensor,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: float,
                    mutable: true,
                    span,
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: integer,
                    mutable: true,
                    span,
                },
            ],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: result_ty,
                span,
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(result)),
                    span,
                },
                span,
            }],
            return_ty: result_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        },
    );
    let validated = ValidatedMir::new(MirProgram { functions }, MirValidationContext::new(&types))
        .expect("valid collective probe");
    let interner = Interner::new();
    compile_lane_kernel(&LaneKernelRequest {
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
                extent_args: vec![2],
            },
            BindingFact::Output {
                codec: CellCodec::F32,
            },
            BindingFact::Scalar {
                codec: CellCodec::U32,
            },
        ],
        recoverable: vec![],
        checked_slots: vec![],
    })
    .unwrap_or_else(|reason| panic!("native collective must compile: {reason}"))
}

fn run(probe: Probe, input: &[f32], output_len: usize) -> ([u32; 3], Vec<f32>) {
    let kernel = compile(probe);
    let mut output = vec![-99.0_f32; output_len];
    let extent = u32::try_from(input.len()).expect("small probe");
    let read = |ptr, len| abi::PackedArgRepr {
        read: ptr,
        scratch: std::ptr::null_mut(),
        len,
        element: 0,
    };
    let mut args = [
        read(input.as_ptr().cast(), std::mem::size_of_val(input)),
        read(
            output.as_ptr().cast(),
            std::mem::size_of_val(output.as_slice()),
        ),
        read(std::ptr::from_ref(&extent).cast(), 4),
    ];
    args[1].scratch = output.as_mut_ptr().cast();
    args[1].element = 4;
    let mut status = [99_u32; 3];
    // SAFETY: the descriptors and their read/scratch allocations outlive the native call;
    // only the disjoint output is writable, and status exposes exactly three words.
    unsafe {
        (kernel.entry())(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr());
    }
    (status, output)
}

#[test]
fn native_tensor_copy_publishes_every_cell_and_checks_output_length() {
    let input = [1.0, -0.0, -3.0, 4.0];
    let (status, result) = run(Probe::Copy, &input, 4);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(
        result.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
        input.map(f32::to_bits)
    );
    let (status, result) = run(Probe::Copy, &input, 3);
    assert_eq!(status[0], abi::STATUS_FATAL);
    assert_eq!(result, [-99.0; 3]);
}

#[test]
fn tensor_lift_and_collection_keep_their_distinct_operand_rounding() {
    let input = [1.5, -1.5, 0.0, 3.0];
    let (status, collection) = run(Probe::Product, &input, 4);
    assert_eq!(status[0], abi::STATUS_OK);
    let expected = input.map(|value| (f64::from(value) * (1.0 + 2_f64.powi(-24))) as f32);
    assert_eq!(collection, expected);
    let (status, lifted) = run(Probe::Lift, &input, 4);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(lifted, input);
    assert_ne!(collection, lifted);
}

#[test]
fn declared_float_sum_is_exact_across_cancellation_and_releases_its_state() {
    let (status, output) = run(Probe::DeclaredSum, &[1.0e20, 1.0, -1.0e20, 2.0], 1);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [3.0]);
}

#[test]
fn native_scan_prefixes_are_exact_in_both_directions_and_empty_is_safe() {
    let input = [1.0e20_f32, 1.0, -1.0e20, 2.0];
    for exclusive in [false, true] {
        for reverse in [false, true] {
            let probe = Probe::Scan { exclusive, reverse };
            let (status, output) = run(probe, &input, 4);
            assert_eq!(status[0], abi::STATUS_OK);
            let mut sum = ExactF64Sum::default();
            let mut expected = [0_f32; 4];
            for position in 0..4 {
                let index = if reverse { 3 - position } else { position };
                if exclusive {
                    expected[index] = sum.total().expect("finite sum") as f32;
                }
                sum.add(f64::from(input[index])).expect("finite term");
                if !exclusive {
                    expected[index] = sum.total().expect("finite sum") as f32;
                }
            }
            assert_eq!(output, expected, "exclusive={exclusive}, reverse={reverse}");
            let (status, output) = run(probe, &[], 0);
            assert_eq!(status[0], abi::STATUS_OK);
            assert_eq!(output, Vec::<f32>::new());
        }
    }
}
