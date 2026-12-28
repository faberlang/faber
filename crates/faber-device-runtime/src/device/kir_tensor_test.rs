//! Tensor-expression kernels (elementwise, transpose, tree reduction) lower to KIR and print for
//! every device target KIR serves: Metal, NVPTX and AMDGCN. The Metal runs of these kernels are
//! the corpus cases named below (see `tests/metal_tensor_kernel_kir_test.rs`); this pins that the
//! same programs validate and print for the targets with no device on this host.

use super::image::{DeviceImageBackend, device_image_for_lowered};
use super::kir_target::print_class;
use radix_kir::{Determinism, KernelTier, Target};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_kir_lower::lane::{LaneKernel, lower_tensor_kernel};
use std::path::{Path, PathBuf};

fn corpus(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(path)
}

/// Lower and print every tensor-expression kernel of `path` for every target; the kernels'
/// count, with a failure naming the kernel, the target and the stage that failed.
fn lower_all(path: &str) -> usize {
    lower_for(
        path,
        &[
            Target::metal(),
            Target::nvptx_sm80(),
            Target::amdgcn_gfx942(),
        ],
    )
}

/// [`lower_all`] for the stated targets.
fn lower_for(path: &str, targets: &[Target]) -> usize {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, &corpus(path), |lowered| {
        let (image, _, _) = device_image_for_lowered(lowered, DeviceImageBackend::Metal, None)
            .map_err(|diagnostics| format!("device image: {diagnostics:?}"))?;
        let context = lowered.validated.validation();
        let mut count = 0;
        for (_, unit) in &image.kernels {
            if !matches!(
                unit.plan,
                CollectionKernelPlan::Elementwise
                    | CollectionKernelPlan::Transpose(_)
                    | CollectionKernelPlan::TreeReduction(_)
            ) {
                continue;
            }
            let emission = image.emissions.get(&unit.entry).expect("an emitted body");
            for target in targets {
                let lane = LaneKernel {
                    name: &unit.entry,
                    function: &emission.function,
                    signature: &emission.signature,
                    context,
                    domain: Some(0),
                    rank: 0,
                    nested_workgroup: None,
                    functions: &[],
                    recoverable: &[],
                    checked_slots: &[],
                };
                let program = lower_tensor_kernel(
                    &lane,
                    &unit.plan,
                    target,
                    KernelTier::Default,
                    Determinism::Bounded,
                )
                .map_err(|error| format!("{path} {} on {}: {error}", unit.entry, target.id))?;
                radix_kir::validate(&program, target).map_err(|errors| {
                    format!("{path} {} on {} invalid: {errors:?}", unit.entry, target.id)
                })?;
                print_class(&program, target).map_err(|error| {
                    format!("{path} {} on {} prints: {error}", unit.entry, target.id)
                })?;
            }
            count += 1;
        }
        Ok::<_, String>(count)
    })
    .expect("the package lowers")
    .unwrap_or_else(|failure| panic!("{failure}"))
}

#[test]
fn scalar_and_vector_kernels_print_for_every_target() {
    assert_eq!(lower_all("device/c4-scalar-return"), 2);
    assert_eq!(lower_all("device/c4-vector-param"), 1);
    // The PTX printer has no 8-bit element type yet, so a byte vector prints for Metal and AMDGCN
    // and a CUDA device keeps it on its old body, named.
    let narrow = [Target::metal(), Target::amdgcn_gfx942()];
    assert_eq!(lower_for("device/c4-byte-vector-param", &narrow), 4);
}

#[test]
fn elementwise_tensor_kernels_print_for_every_target() {
    assert_eq!(lower_all("device/c2-device-scalar"), 2);
    assert_eq!(lower_all("device/c2-device-smoke"), 2);
}

#[test]
fn backward_stage_kernels_print_for_every_target() {
    // Elementwise tuples with a scalar seed, transposes and a mean over one workgroup.
    assert_eq!(lower_all("device/gt13-adjoint-numeric"), 5);
    // A mean over several workgroups of 256.
    assert!(lower_all("product/kernel-fused-mean-extents") >= 12);
    // An elementwise group that broadcasts a scalar into a tensor (the `fill(z, dy / n)` tail),
    // beside the transposes and the mean.
    assert_eq!(lower_all("device/air-lane-vjp"), 4);
}
