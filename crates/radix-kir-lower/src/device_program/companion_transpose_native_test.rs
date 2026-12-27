//! Native CPU proof of the resident right-transpose fold on non-square operands.
//!
//! The same companion body runs through Cranelift under `ResidentTransposePolicy::Fold` and
//! `ResidentTransposePolicy::Materialized`. Both must match an independent oracle, and only the
//! materialized plan publishes the transposed view as its own stage's buffer.
use super::constructor_tests::{
    collection_statement, device_function, fixture_metadata, rank2_tensor_ty, validated,
};
use crate::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, ResidentTransposePolicy,
};
use radix_kir::{Determinism, KernelTier, Target};
use radix_kir_clif::abi::{PackedArgRepr, STATUS_KIND, STATUS_OK};
use radix_lexer::Interner;
use radix_mir::device::MirCompanionMap;
use radix_mir::{MirCollectionOp, MirLocalId, MirOperand, MirPlace};
use radix_types::TypeTable;

const M: usize = 3;
const K: usize = 5;
const N: usize = 7;

/// One backward companion body: `y = x @ transpose(source)`, where the source is either the `w`
/// parameter or the pointwise `s = w + w`. Locals: `x=0`, `w=1`, then the computed source (when
/// requested), the view, and the product.
fn transpose_product_function(
    types: &mut TypeTable,
    interner: &mut Interner,
    computed: bool,
) -> radix_mir::MirFunction {
    let x_ty = rank2_tensor_ty(types, [M as u64, K as u64]);
    let w_ty = rank2_tensor_ty(types, [N as u64, K as u64]);
    let view_ty = rank2_tensor_ty(types, [K as u64, N as u64]);
    let y_ty = rank2_tensor_ty(types, [M as u64, N as u64]);
    let (mut named, mut statements) = (Vec::new(), Vec::new());
    named.push((0, "x", x_ty.clone()));
    named.push((1, "w", w_ty.clone()));
    let (_view_local, y_local) = if computed {
        named.push((2, "s", w_ty.clone()));
        named.push((3, "t", view_ty.clone()));
        named.push((4, "y", y_ty.clone()));
        statements.push(collection_statement(
            MirCollectionOp::TensorAdd,
            &[1, 1],
            2,
            w_ty,
        ));
        statements.push(collection_statement(
            MirCollectionOp::TensorTranspose,
            &[2],
            3,
            view_ty,
        ));
        statements.push(collection_statement(
            MirCollectionOp::TensorMatMul,
            &[0, 3],
            4,
            y_ty.clone(),
        ));
        (3, 4)
    } else {
        named.push((2, "t", view_ty));
        named.push((3, "y", y_ty.clone()));
        statements.push(collection_statement(
            MirCollectionOp::TensorTranspose,
            &[1],
            2,
            rank2_tensor_ty(types, [K as u64, N as u64]),
        ));
        statements.push(collection_statement(
            MirCollectionOp::TensorMatMul,
            &[0, 2],
            3,
            y_ty.clone(),
        ));
        (2, 3)
    };
    device_function(
        1,
        interner,
        if computed {
            "computed_transpose_product"
        } else {
            "param_transpose_product"
        },
        &named,
        &[0, 1],
        statements,
        Some(MirOperand::Place(MirPlace::local(MirLocalId(y_local)))),
        Vec::new(),
        y_ty,
        true,
    )
}

fn x_value(row: usize, col: usize) -> f32 {
    ((row * K + col) % 7) as f32 - 3.0
}

fn w_flat(index: usize) -> f32 {
    (index % 5) as f32 - 2.0
}

fn w_value(row: usize, col: usize) -> f32 {
    w_flat(row * K + col)
}

/// `y[row][col] = sum_k x[row][k] * source[col][k]`, summed in `k` order with `f32` products.
fn oracle(source: impl Fn(usize, usize) -> f32) -> Vec<f32> {
    let mut y = Vec::with_capacity(M * N);
    for row in 0..M {
        for col in 0..N {
            let mut sum = 0.0_f32;
            for k in 0..K {
                sum += x_value(row, k) * source(col, k);
            }
            y.push(sum);
        }
    }
    y
}

/// Runs every stage of `program` natively on Cranelift, one chunk over all lanes of each stage.
/// Returns the product buffer and the stage whose published input is the transposed view.
fn run_native(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &Interner,
    policy: ResidentTransposePolicy,
    computed: bool,
    view_local: u32,
    y_local: u32,
) -> (usize, Option<usize>, Vec<f32>) {
    let options = DeviceProgramBuildOptions {
        resident_transposes: policy,
        ..Default::default()
    };
    let (program, _, emissions) = crate::device_program::build_device_program_with_emissions(
        validated,
        interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
        &options,
        None,
    )
    .unwrap();
    let x: Vec<f32> = (0..M * K).map(|i| x_value(i / K, i % K)).collect();
    let w: Vec<f32> = (0..N * K).map(|i| w_value(i / K, i % K)).collect();
    let s: Vec<f32> = w.iter().map(|v| v + v).collect();
    let mut buffers: Vec<Vec<f32>> = vec![x, w];
    if computed {
        buffers.push(s);
    }
    buffers.push(vec![0.0; K * N]);
    buffers.push(vec![0.0; M * N]);
    let shapes: Vec<[u64; 2]> = if computed {
        vec![
            [M as u64, K as u64],
            [N as u64, K as u64],
            [N as u64, K as u64],
            [K as u64, N as u64],
            [M as u64, N as u64],
        ]
    } else {
        vec![
            [M as u64, K as u64],
            [N as u64, K as u64],
            [K as u64, N as u64],
            [M as u64, N as u64],
        ]
    };
    let mut last_out = Vec::new();
    for index in 0..program.kernels.len() {
        let kernel = crate::lane::LaneKernel {
            name: &program.kernels[index].entry,
            function: &emissions[index].function,
            signature: &emissions[index].signature,
            context: validated.validation(),
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let sig = &emissions[index].signature;
        let resources: Vec<_> = std::iter::once(&sig.input)
            .chain(&sig.extra_inputs)
            .chain(std::iter::once(&sig.output))
            .chain(&sig.extra_outputs)
            .collect();
        let (kir_program, lanes) = match &program.kernels[index].plan {
            crate::CollectionKernelPlan::TiledMatMul(_) => {
                let operands = crate::product_recipe::product_operands(
                    &emissions[index],
                    &program.kernels[index].plan,
                )
                .expect("product operands");
                let expected_layout = match policy {
                    ResidentTransposePolicy::Fold => crate::product::RightLayout::OutIn,
                    ResidentTransposePolicy::Materialized => crate::product::RightLayout::RowMajor,
                    ResidentTransposePolicy::PermuteSwapOnly => panic!("not under test"),
                };
                assert_eq!(
                    operands.layout, expected_layout,
                    "right-operand layout under {policy:?}"
                );
                let elems = [operands.left, operands.right, operands.output]
                    .map(|binding| (binding, radix_kir::ScalarType::F32))
                    .into_iter()
                    .collect();
                let classes = crate::product_recipe::lower_product_kernel(
                    &program.kernels[index].entry,
                    &program.kernels[index].plan,
                    operands,
                    None,
                    &elems,
                    &Target::cranelift(),
                    KernelTier::Default,
                    Determinism::Bounded,
                )
                .unwrap();
                let [kir] = classes.as_slice() else {
                    panic!("unexpected product classes: {}", classes.len())
                };
                (kir.clone(), (M * N) as u64)
            }
            _ => {
                let kir = crate::lane::lower_tensor_kernel(
                    &kernel,
                    &program.kernels[index].plan,
                    &Target::cranelift(),
                    KernelTier::Default,
                    Determinism::Bounded,
                )
                .unwrap();
                let lanes = kir
                    .stages
                    .first()
                    .map(|stage| {
                        let mut extents = radix_kir::NamedExtents::new();
                        for resource in resources.iter() {
                            if let Some(local) = resource.source_local {
                                for (axis, dim) in shapes[local.0 as usize].iter().enumerate() {
                                    extents = extents.with(
                                        &crate::recipes::buffer_name(resource.binding),
                                        u8::try_from(axis).unwrap(),
                                        *dim,
                                    );
                                }
                            }
                        }
                        let (workgroup, grid) =
                            stage.launch.eval(&extents).expect("literal launch");
                        workgroup.iter().chain(grid.iter()).product::<u64>().max(1)
                    })
                    .unwrap_or(1);
                (kir, lanes)
            }
        };
        let compiled =
            radix_kir_clif::kir::compile_lane_stage(&kir_program, &Target::cranelift(), 0)
                .expect("Cranelift stage compiles");
        let local_shape = |local: Option<MirLocalId>| -> [u64; 2] {
            shapes[local.expect("every resource names its source local").0 as usize]
        };
        let by_binding = |binding: usize| {
            resources
                .iter()
                .copied()
                .find(|r| r.binding as usize == binding)
                .unwrap_or_else(|| panic!("no resource bound at b{binding}"))
        };
        let mut inline: Vec<Vec<u8>> = compiled
            .stage
            .bindings
            .iter()
            .map(|binding| match &binding.source {
                radix_kir::BindingSource::FaultRecord => vec![0; 16],
                radix_kir::BindingSource::Constants(block) => block
                    .pack(|value| match value {
                        radix_kir::ConstantValue::Window(_) => {
                            Ok::<_, String>([0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat())
                        }
                        radix_kir::ConstantValue::SlabOrigin { .. } => Ok(vec![0; 16]),
                        radix_kir::ConstantValue::Scalar { .. } => Ok(vec![0; 8]),
                        radix_kir::ConstantValue::Extent { buffer, axis } => {
                            let slot: usize = buffer
                                .strip_prefix('b')
                                .and_then(|s| s.parse().ok())
                                .unwrap_or_else(|| panic!("unexpected extent buffer {buffer}"));
                            let shape = local_shape(by_binding(slot).source_local);
                            Ok(u32::try_from(shape[usize::from(*axis)])
                                .unwrap()
                                .to_le_bytes()
                                .to_vec())
                        }
                    })
                    .unwrap(),
                _ => Vec::new(),
            })
            .collect();
        let mut rows = Vec::with_capacity(compiled.stage.bindings.len());
        for (i, binding) in compiled.stage.bindings.iter().enumerate() {
            match &binding.source {
                radix_kir::BindingSource::Param(param) => {
                    let slot: usize = param
                        .name()
                        .strip_prefix('b')
                        .and_then(|s| s.parse().ok())
                        .unwrap_or_else(|| panic!("unexpected param {}", param.name()));
                    let resource = by_binding(slot);
                    let local = resource.source_local.expect("resource local").0 as usize;
                    let is_output = slot >= 1 + sig.extra_inputs.len();
                    let len =
                        shapes[local].iter().product::<u64>() as usize * std::mem::size_of::<f32>();
                    rows.push(PackedArgRepr {
                        read: buffers[local].as_ptr().cast(),
                        scratch: if is_output {
                            buffers[local].as_mut_ptr().cast()
                        } else {
                            std::ptr::null_mut()
                        },
                        len,
                        element: if is_output {
                            std::mem::size_of::<f32>() as u32
                        } else {
                            0
                        },
                    });
                }
                radix_kir::BindingSource::FaultRecord | radix_kir::BindingSource::Constants(_) => {
                    rows.push(PackedArgRepr {
                        read: inline[i].as_ptr().cast(),
                        scratch: inline[i].as_mut_ptr().cast(),
                        len: inline[i].len(),
                        element: 0,
                    });
                }
                other => panic!("unexpected binding {other:?}"),
            }
        }
        let mut status = [0u32; 4];
        unsafe {
            compiled.entry()(0, lanes, rows.as_ptr(), rows.len(), status.as_mut_ptr());
        }
        assert_eq!(
            status[STATUS_KIND],
            STATUS_OK,
            "status={status:?} index={index} kernels={}",
            program.kernels.len()
        );
        last_out = buffers[y_local as usize].clone();
    }
    let view_stage = emissions.iter().position(|emission| {
        std::iter::once(&emission.signature.input)
            .chain(&emission.signature.extra_inputs)
            .any(|resource| resource.source_local == Some(MirLocalId(view_local)))
    });
    (program.kernels.len(), view_stage, last_out)
}

#[test]
fn companion_transpose_native_non_square_parameter_source_matches_oracle_under_both_policies() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let function = transpose_product_function(&mut types, &mut interner, false);
    let validated = validated(&types, vec![function]);
    let expected = oracle(|row, col| w_value(row, col));
    // A row-major misread of the `n x k` source would sum `w_flat[k * N + col]` instead.
    let misread: Vec<f32> = (0..M)
        .flat_map(|row| {
            (0..N).map(move |col| (0..K).map(|k| x_value(row, k) * w_flat(k * N + col)).sum())
        })
        .collect();
    assert_ne!(
        misread, expected,
        "the oracle distinguishes an out-major read from a row-major one"
    );
    let (folded_stages, folded_view, folded_y) = run_native(
        &validated,
        &interner,
        ResidentTransposePolicy::Fold,
        false,
        2,
        3,
    );
    let (mat_stages, mat_view, mat_y) = run_native(
        &validated,
        &interner,
        ResidentTransposePolicy::Materialized,
        false,
        2,
        3,
    );
    assert_eq!(folded_y, expected, "folded product matches the oracle");
    assert_eq!(mat_y, expected, "materialized product matches the oracle");
    assert_eq!(
        folded_view, None,
        "the fold publishes no transposed-view buffer"
    );
    assert_eq!(
        mat_view,
        Some(1),
        "materialized: the product stage reads the view buffer"
    );
    assert_eq!(
        mat_stages,
        folded_stages + 1,
        "only the transpose stage differs"
    );
}

#[test]
fn companion_transpose_native_non_square_computed_source_matches_oracle_under_both_policies() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let function = transpose_product_function(&mut types, &mut interner, true);
    let validated = validated(&types, vec![function]);
    let expected = oracle(|row, col| w_value(row, col) + w_value(row, col));
    let (folded_stages, folded_view, folded_y) = run_native(
        &validated,
        &interner,
        ResidentTransposePolicy::Fold,
        true,
        3,
        4,
    );
    let (mat_stages, mat_view, mat_y) = run_native(
        &validated,
        &interner,
        ResidentTransposePolicy::Materialized,
        true,
        3,
        4,
    );
    assert_eq!(folded_y, expected, "folded product matches the oracle");
    assert_eq!(mat_y, expected, "materialized product matches the oracle");
    assert_eq!(
        folded_view, None,
        "the fold publishes no transposed-view buffer"
    );
    assert_eq!(
        mat_view,
        Some(2),
        "materialized: the product stage reads the view buffer"
    );
    assert_eq!(
        mat_stages,
        folded_stages + 1,
        "the computed-source stage stays; only the transpose differs"
    );
}
