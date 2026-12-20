//! Exercise the generated native entry, not just the BLAS bridge. A poisoned
//! output proves publication is not a skipped store; malformed extents and
//! truncated storage must fail before BLAS can read or write anything.

#![cfg(target_os = "macos")]

use super::{BindingFact, CellCodec, LaneKernelRequest, ParamSeed, abi, compile_lane_kernel};
use radix_lexer::{Interner, Span};
use radix_mir::*;
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

fn product_kernel(vector: bool, returned: bool) -> super::LaneKernelJit {
    product_kernel_with_uses(vector, returned, 1, false).expect("native product compiles")
}

fn product_kernel_with_uses(
    vector: bool,
    returned: bool,
    forwards: usize,
    reads_output: bool,
) -> Result<super::LaneKernelJit, String> {
    product_kernel_with_codec(vector, returned, forwards, reads_output, false)
}

#[allow(clippy::fn_params_excessive_bools)]
fn product_kernel_with_codec(
    vector: bool,
    returned: bool,
    forwards: usize,
    reads_output: bool,
    bf16: bool,
) -> Result<super::LaneKernelJit, String> {
    let mut types = TypeTable::new();
    let bf16_ty = types.sized_numeric(Primitive::Float, NumericWidth::BF16);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let mut tensor = |dims: &[u64], element| {
        let axes = dims
            .iter()
            .map(|n| types.intern_index(IndexExpr::Literal(*n)))
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(axes));
        MirType::semantic(types.tensor_with_shape(element, shape))
    };
    let a = tensor(&[2, 3], if bf16 { bf16_ty } else { f32_ty });
    let b = tensor(if vector { &[3] } else { &[3, 2] }, f32_ty);
    let out = tensor(if vector { &[2] } else { &[2, 2] }, f32_ty);
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();
    let temp = MirPlace {
        base: MirPlaceBase::Temp(MirTempId(0)),
        projections: vec![],
    };
    let count = if returned { 2 } else { 3 };
    let params = [a, b, out]
        .into_iter()
        .take(count)
        .enumerate()
        .map(|(i, ty)| MirParam {
            local: MirLocalId(u32::try_from(i).expect("three parameters")),
            name: None,
            ty,
            mode: if i == 2 {
                MirParamMode::MutRef
            } else {
                MirParamMode::Ref
            },
            span,
        })
        .collect::<Vec<_>>();
    let mut locals: Vec<_> = params
        .iter()
        .map(|p| MirLocal {
            id: p.local,
            name: None,
            ty: p.ty,
            mutable: p.local.0 == 2,
            span,
        })
        .collect();
    let mut statements = vec![MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(temp.clone()),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
                args: vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                return_ty: out,
            },
        },
        span,
    }];
    for _ in 0..if returned { 0 } else { forwards } {
        statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(2)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                    ty: out,
                    span,
                },
            },
            span,
        });
    }
    if reads_output {
        let scalar = MirType::semantic(f32_ty);
        locals.push(MirLocal {
            id: MirLocalId(3),
            name: None,
            ty: scalar,
            mutable: false,
            span,
        });
        statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(3)),
                value: MirValue {
                    id: MirValueId(1),
                    ty: scalar,
                    span,
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(2)),
                        projections: vec![MirProjection::Index(MirOperand::Constant(
                            MirConstant::Int(0),
                        ))],
                    })),
                },
            },
            span,
        });
    }
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: out,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(returned.then_some(MirOperand::Temp(MirTempId(0)))),
                span,
            },
            span,
        }],
        return_ty: if returned { out } else { void },
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![function],
        },
        MirValidationContext::new(&types),
    )
    .expect("product MIR");
    let mut bindings = vec![
        BindingFact::Tensor {
            codec: if bf16 {
                CellCodec::Bf16
            } else {
                CellCodec::F32
            },
            extent_args: vec![3, 4],
        },
        BindingFact::Tensor {
            codec: CellCodec::F32,
            extent_args: if vector { vec![5] } else { vec![5, 6] },
        },
        if returned {
            BindingFact::Output {
                codec: CellCodec::F32,
            }
        } else {
            BindingFact::Tensor {
                codec: CellCodec::F32,
                extent_args: if vector { vec![6] } else { vec![7, 8] },
            }
        },
    ];
    let extent_count = if vector {
        if returned { 3 } else { 4 }
    } else if returned {
        4
    } else {
        6
    };
    bindings.extend((0..extent_count).map(|_| BindingFact::Scalar {
        codec: CellCodec::U32,
    }));
    let interner = Interner::new();
    compile_lane_kernel(&LaneKernelRequest {
        validated: &validated,
        types: &types,
        interner: &interner,
        function: MirFunctionId(0),
        params: (0..count)
            .map(|i| ParamSeed::Tensor {
                local: MirLocalId(u32::try_from(i).expect("three parameters")),
                binding: i,
            })
            .collect(),
        bindings,
        recoverable: vec![],
        checked_slots: vec![],
    })
}

fn read<T>(values: &[T]) -> abi::PackedArgRepr {
    abi::PackedArgRepr {
        read: values.as_ptr().cast(),
        scratch: std::ptr::null_mut(),
        len: std::mem::size_of_val(values),
        element: 0,
    }
}

#[derive(Clone, Copy)]
enum BadInput {
    None,
    InnerExtent,
    Truncated,
    OutputRows,
    OutputCols,
    TooLarge,
    ZeroInner,
}

fn run(vector: bool, returned: bool, bad: BadInput) -> ([u32; 3], Vec<f32>) {
    run_with_codec(vector, returned, bad, false)
}

fn run_with_codec(vector: bool, returned: bool, bad: BadInput, bf16: bool) -> ([u32; 3], Vec<f32>) {
    let kernel = if bf16 {
        product_kernel_with_codec(vector, returned, 1, false, true).expect("mixed product compiles")
    } else {
        product_kernel(vector, returned)
    };
    let a = [1.0_f32, -2.0, 3.0, 4.0, 5.0, -6.0];
    let b = [2.0_f32, 3.0, 4.0, 5.0, 6.0, 7.0];
    let mut output = vec![99.0_f32; if vector { 2 } else { 4 }];
    let b = &b[..if vector { 3 } else { 6 }];
    let mut extents: Vec<u32> = if vector {
        vec![
            2,
            3,
            if matches!(bad, BadInput::InnerExtent) {
                4
            } else {
                3
            },
            2,
        ]
    } else {
        vec![
            2,
            3,
            if matches!(bad, BadInput::InnerExtent) {
                4
            } else {
                3
            },
            2,
            2,
            2,
        ]
    };
    match bad {
        BadInput::OutputRows => extents[if vector { 3 } else { 4 }] = 3,
        BadInput::OutputCols => extents[5] = 3,
        BadInput::TooLarge => extents[0] = u32::MAX,
        BadInput::ZeroInner => {
            extents[1] = 0;
            extents[2] = 0;
        }
        _ => {}
    }
    let packed = a.map(|v| u16::try_from(v.to_bits() >> 16).expect("BF16 cell"));
    let mut args = vec![
        if bf16 { read(&packed) } else { read(&a) },
        read(b),
        read(&output),
    ];
    if matches!(bad, BadInput::ZeroInner) {
        args[0].len = 0;
        args[1].len = 0;
    }
    args[2].scratch = output.as_mut_ptr().cast();
    args[2].element = 4;
    if matches!(bad, BadInput::Truncated) {
        args[0].len -= if bf16 { 2 } else { 4 };
    }
    let extent_count = extents.len()
        - if returned {
            if vector { 1 } else { 2 }
        } else {
            0
        };
    args.extend(
        extents[..extent_count]
            .iter()
            .map(std::slice::from_ref)
            .map(read),
    );
    let mut status = [u32::MAX; 3];
    // SAFETY: descriptors borrow live input/extent slices and exclusive output scratch.
    // Deliberately inconsistent metadata must be rejected before any pointer access.
    unsafe { kernel.entry()(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr()) };
    (status, output)
}

#[test]
fn native_gemv_and_gemm_write_nonzero_products_in_copy_and_return_forms() {
    for returned in [false, true] {
        let (status, output) = run(true, returned, BadInput::None);
        assert_eq!(status[0], abi::STATUS_OK);
        assert_eq!(output, [8.0, -1.0]);
        let (status, output) = run(false, returned, BadInput::None);
        assert_eq!(status[0], abi::STATUS_OK);
        assert_eq!(output, [12.0, 14.0, -8.0, -5.0]);
    }
}

#[test]
fn native_products_refuse_bad_shapes_and_truncated_storage_before_writing() {
    for vector in [false, true] {
        let mut bad_inputs = vec![
            BadInput::InnerExtent,
            BadInput::Truncated,
            BadInput::OutputRows,
            BadInput::TooLarge,
        ];
        if !vector {
            bad_inputs.push(BadInput::OutputCols);
        }
        for bad in bad_inputs {
            let (status, output) = run(vector, false, bad);
            assert_eq!(status[0], abi::STATUS_FATAL);
            assert_eq!(status[2], abi::FATAL_BOUNDS);
            assert!(
                output
                    .iter()
                    .all(|value| value.to_bits() == 99.0_f32.to_bits())
            );
        }
    }
}

#[test]
fn a_product_with_multiple_forwards_declines_instead_of_skipping_a_store() {
    let error = product_kernel_with_uses(true, false, 2, false)
        .err()
        .expect("multiple sinks must decline");
    assert!(error.contains("result must be returned or copied into a binding"));
}

#[test]
fn empty_inner_extent_writes_zero_instead_of_leaving_poisoned_scratch() {
    for vector in [false, true] {
        let (status, output) = run(vector, false, BadInput::ZeroInner);
        assert_eq!(status[0], abi::STATUS_OK);
        assert!(output.iter().all(|value| value.to_bits() == 0));
    }
}

#[test]
fn a_product_tail_reading_written_output_declines_instead_of_reading_stale_snapshot() {
    let error = product_kernel_with_uses(true, false, 1, true)
        .err()
        .expect("scratch reads need a proof");
    assert!(error.contains("requires a bare product body"));
}

#[test]
fn mixed_bf16_products_use_two_byte_weights_and_checked_shapes() {
    for vector in [false, true] {
        for returned in [false, true] {
            let (status, output) = run_with_codec(vector, returned, BadInput::None, true);
            assert_eq!(status[0], abi::STATUS_OK);
            assert_eq!(
                output,
                if vector {
                    vec![8.0, -1.0]
                } else {
                    vec![12.0, 14.0, -8.0, -5.0]
                }
            );
            let (status, output) = run_with_codec(vector, returned, BadInput::Truncated, true);
            assert_eq!(status[0], abi::STATUS_FATAL);
            assert!(
                output
                    .iter()
                    .all(|value| value.to_bits() == 99.0_f32.to_bits())
            );
            let (status, output) = run_with_codec(vector, returned, BadInput::ZeroInner, true);
            assert_eq!(status[0], abi::STATUS_OK);
            assert!(output.iter().all(|value| *value == 0.0));
        }
    }
}

#[test]
fn bf16_widening_reuses_one_scratch_across_shapes_and_matches_the_scalar_fold() {
    fn bf16_cells(values: &[f32]) -> Vec<u16> {
        values
            .iter()
            .map(|value| u16::try_from(value.to_bits() >> 16).expect("BF16 cell"))
            .collect()
    }

    // Small dyadic values keep every partial sum exact in f32, so any
    // summation order the BLAS picks folds to the same bits as this reference.
    fn scalar_reference(
        weights: &[u16],
        right: &[f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; rows * cols];
        for row in 0..rows {
            for col in 0..cols {
                let mut total = 0.0_f32;
                for k in 0..inner {
                    let weight = f32::from_bits(u32::from(weights[row * inner + k]) << 16);
                    total += weight * right[k * cols + col];
                }
                out[row * cols + col] = total;
            }
        }
        out
    }

    fn widen_product(
        weights: &[u16],
        right: &[f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Vec<f32> {
        let mut out = vec![f32::NAN; rows * cols];
        let rows = i32::try_from(rows).expect("rows");
        let inner = i32::try_from(inner).expect("inner");
        let cols = i32::try_from(cols).expect("cols");
        // SAFETY: dimensions and buffer lengths satisfy `product_bf16`'s contract;
        // poisoned output cells prove every result cell was written.
        unsafe {
            super::matmul::product_bf16(
                weights.as_ptr(),
                right.as_ptr(),
                out.as_mut_ptr(),
                rows,
                inner,
                cols,
            );
        }
        out
    }

    // Shape A first: the larger gemm primes the reusable widen scratch.
    let weights = bf16_cells(&[
        1.0, -2.0, 3.0, 4.0, -5.0, 6.0, 0.5, -1.5, 2.5, -3.5, 4.5, 5.5,
    ]);
    let right = [2.0, 3.0, -1.0, 4.0, 5.0, -6.0, 0.5, 7.0];
    let out = widen_product(&weights, &right, 3, 4, 2);
    assert_eq!(out, scalar_reference(&weights, &right, 3, 4, 2));

    // Shape B second: smaller and gemv-shaped (cols == 1), reusing the same
    // scratch after the larger shape grew it.
    let weights = bf16_cells(&[2.0, -3.0, 4.0, 1.5, -0.5, 6.0]);
    let right = [1.0, -2.0, 3.0];
    let out = widen_product(&weights, &right, 2, 3, 1);
    assert_eq!(out, scalar_reference(&weights, &right, 2, 3, 1));
}

#[test]
#[ignore = "operator baseline timing on a physical Mac"]
fn bench_accelerate_product_at_512_cubed() {
    let extent = 512usize;
    let left = vec![0.25f32; extent * extent];
    let right = vec![0.5f32; extent * extent];
    let mut output = vec![0.0f32; extent * extent];
    let start = std::time::Instant::now();
    // SAFETY: all three dense row-major buffers cover the declared 512^3 product.
    unsafe {
        super::matmul::product(
            left.as_ptr(),
            right.as_ptr(),
            output.as_mut_ptr(),
            extent as i32,
            extent as i32,
            extent as i32,
        );
    }
    eprintln!("Accelerate matmul::product 512^3: {:?}", start.elapsed());
    assert!(output.iter().all(|value| value.is_finite()));
}
