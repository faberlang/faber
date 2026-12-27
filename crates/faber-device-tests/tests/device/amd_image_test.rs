//! The AMD device image: a Faber kernel program through AMDGPU LLVM IR to an HSACO code
//! object, and the code object loaded and launched on the fake AMD driver.
//!
//! The IR image needs no external tool. The code-object tests need clang's AMDGPU target and
//! `ld.lld` (they are `#[ignore]`d toolchain tests: `cargo test -p faber --lib amd_image --
//! --ignored`). No test here runs a kernel on hardware; `amd_run_route_hw_test.rs` does.

use super::{DeviceImage, DeviceImageBackend, device_image_for_lowered};
use std::path::{Path, PathBuf};

/// The acceptance package whose `copy` kernel is a `thread lane` loop over a runtime-shaped
/// rank-2 tensor: small, and it takes extent scalars, so the launch ABI is non-trivial.
fn lane_copy_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-lane-copy")
}

fn lane_copy_image(backend: DeviceImageBackend) -> DeviceImage {
    package_image(&lane_copy_package(), backend, None)
}

fn package_image(
    package: &Path,
    backend: DeviceImageBackend,
    gpu_library: Option<&Path>,
) -> DeviceImage {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let (image, omitted, _) =
        crate::package::mir::with_check_lowered_package_mir(&config, package, |lowered| {
            device_image_for_lowered(lowered, backend, gpu_library).expect("the AMD image builds")
        })
        .expect("the package lowers");
    assert!(omitted.is_empty(), "no kernel is omitted: {omitted:?}");
    image
}

#[test]
fn the_amd_image_leaves_every_kernel_to_kir() {
    let image = lane_copy_image(DeviceImageBackend::Amd);
    assert_eq!(image.kernels.len(), 1, "the lane copy is one kernel");
    let (_, unit) = &image.kernels[0];
    assert!(
        image.kir_owned.contains(&unit.entry),
        "{:?}",
        image.kir_owned
    );
    assert_eq!(image.kir_owned.len(), image.kernels.len());
    assert!(image.artifact.is_empty(), "no old-emitter module");
}

#[test]
fn the_amd_image_has_the_kernels_the_cuda_image_has() {
    let amd = lane_copy_image(DeviceImageBackend::Amd);
    let cuda = lane_copy_image(DeviceImageBackend::Cuda);
    let names = |image: &DeviceImage| -> Vec<String> {
        image
            .kernels
            .iter()
            .map(|(function, unit)| format!("{function:?}:{}", unit.resources.len()))
            .collect()
    };
    assert_eq!(names(&amd), names(&cuda), "same functions and resources");
    assert_eq!(
        amd.extents.len(),
        cuda.extents.len(),
        "the same extent scalars are reflected"
    );
}

/// AMD launches only through KIR: the launch image owns every kernel, so it carries no module of
/// its own (the session compiles each printed KIR class itself) and consults no device library.
#[test]
fn the_amd_launch_image_owns_every_kernel_and_carries_no_old_emitter_output() {
    let nowhere = Path::new("/no/such/rocm/amdgcn/bitcode");
    let image = package_image(&lane_copy_package(), DeviceImageBackend::Amd, Some(nowhere));
    assert!(image.artifact.is_empty(), "no old-emitter module");
    assert_eq!(image.kernels.len(), 1, "the lane copy is one kernel");
    let (_, unit) = &image.kernels[0];
    assert!(
        image.kir_owned.contains(&unit.entry),
        "KIR owns {}: {:?}",
        unit.entry,
        image.kir_owned
    );
    assert_eq!(image.kir_owned.len(), image.kernels.len());
}

/// Run the lane-copy package on the fake AMD driver: the image is a real HSACO, so the fake
/// reads the kernel's own signature and validates every launch argument against it.
#[cfg(all(feature = "run", feature = "mir-clif"))]
#[test]
#[ignore = "toolchain test: spawns clang and ld.lld (LLVM lld); run with --ignored"]
fn the_amd_route_loads_the_real_code_object_and_launches_on_the_fake_driver() {
    use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};

    let run = run_package(request(
        &lane_copy_package(),
        ClifTestTarget::FakeAmd,
        &["4", "6"],
    ));
    assert_eq!(
        run.exit_status, 0,
        "AMD run on fake driver failed: {}",
        run.stderr
    );
    let receipt = run
        .runtime_receipt
        .expect("AMD run on fake driver emitted receipt");
    assert!(
        run.receipt.as_deref().is_some_and(|r| r.contains("`amd`")),
        "{:?}",
        run.receipt
    );
    assert!(
        receipt.gpu_launch_count >= 1,
        "the kernel launched: {receipt:?}"
    );
    assert!(receipt.uploads >= 1, "the source tensor was uploaded");
}

/// A lane kernel launches from its KIR program on the fake AMD driver: the module is the
/// KIR printer's code object, and the fake validates every launch argument against the
/// kernel's own kernarg signature; the receipt names a KIR launch on gfx942 and no lane
/// kernel on the old body.
#[cfg(all(feature = "run", feature = "mir-clif"))]
#[test]
#[ignore = "toolchain test: spawns clang and ld.lld (LLVM lld); run with --ignored"]
fn a_lane_kernel_launches_from_its_kir_program_on_the_fake_driver() {
    use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};

    let dir = tempfile::tempdir().unwrap();
    let run = run_package(request(
        &lane_fill_package(dir.path()),
        ClifTestTarget::FakeAmd,
        &[],
    ));
    assert_eq!(
        run.exit_status, 0,
        "AMD run on fake driver failed: {}",
        run.stderr
    );
    let receipt = run
        .runtime_receipt
        .expect("AMD run on fake driver emitted receipt");
    assert_eq!(receipt.kir_not_yet_count, 0, "{receipt:?}");
    assert!(
        receipt
            .kir_launches
            .iter()
            .any(|(_, _, target, calls)| target == "amdgcn-gfx942" && *calls >= 1),
        "no KIR launch on gfx942: {:?}",
        receipt.kir_launches
    );
    assert!(receipt.gpu_launch_count >= 1, "{receipt:?}");
}

/// The capabilities of an MI300-class (gfx942) part.
fn gfx942_caps() -> faber_device_runtime::radix_device_core::discovery::DeviceCapabilities {
    use faber_device_runtime::radix_device_core::discovery::{
        ComputeCapability, DeviceCapabilities, DtypeSurface,
    };
    DeviceCapabilities {
        compute_capability: ComputeCapability { major: 9, minor: 4 },
        sm_count: 0,
        dtype_surface: DtypeSurface::empty(),
        max_threads_per_workgroup: 1024,
        workgroup_shared_memory_min_bytes: 0,
        workgroup_shared_memory_max_bytes: 64 * 1024,
        collective_width: 64,
        unified_memory: false,
    }
}

/// A one-file package whose `fill` kernel is a `thread lane` loop over a literal-shaped
/// tensor: a form the lane lowering admits, as it does the runtime-shaped lane-copy form.
fn lane_fill_package(dir: &Path) -> PathBuf {
    let entry = dir.join("main.fab");
    std::fs::write(
        &entry,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         @ public\n\
         kernel fill(mut tf32[4] out) {\n\
         \x20   for from out at [i] thread lane let ? {\n\
         \x20       out[[i]] ← 2.0\n\
         \x20   }\n}\n\
         main {\n\
         \x20   mut tf32[4] out ← tf32[4] {}\n\
         \x20   fill(mut out)\n\
         \x20   print out\n}\n",
    )
    .unwrap();
    entry
}

/// The fill package's kernel units, bodies and metadata.
fn with_lane_kernels<R>(
    run: impl FnOnce(
        &radix_kir_lower::device_program::DeviceProgram,
        &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
        &radix::module::mir::LoweredMirUnit<'_>,
    ) -> R,
) -> R {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let dir = tempfile::tempdir().unwrap();
    let entry = lane_fill_package(dir.path());
    crate::package::mir::with_lowered_package_mir(&config, &entry, |lowered| {
        let (program, _, _, emissions) = super::super::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("device program")
        .expect("device kernels");
        let emissions = program
            .kernels
            .iter()
            .zip(emissions)
            .map(|(unit, emission)| (unit.entry.clone(), emission))
            .collect();
        run(&program, &emissions, lowered)
    })
    .expect("the package lowers")
}

/// A lane kernel on AMD lowers to KIR and prints through the LLVM KIR printer, and the
/// workgroup the printed kernel declares (`amdgpu-flat-work-group-size`) is the workgroup
/// of the launch the dispatch record carries: the launcher can never exceed the limit.
#[test]
fn a_lane_kernel_prints_through_the_kir_llvm_printer_for_amd() {
    let _emitter = crate::package::device_kernels_amd::replay::enter();
    use radix_kir_lower::CollectionKernelPlan;
    use radix_kir_lower::lane::{LANE_WORKGROUP, LaneKernel, lower_lane_kernel};
    with_lane_kernels(|program, emissions, lowered| {
        let target = radix_kir::Target::amdgcn_gfx942();
        let mut seen = 0;
        for unit in &program.kernels {
            let CollectionKernelPlan::LaneGrid {
                source_resource,
                rank,
                ..
            } = &unit.plan
            else {
                continue;
            };
            let emission = &emissions[&unit.entry];
            let kir = lower_lane_kernel(
                &LaneKernel {
                    name: &unit.entry,
                    function: &emission.function,
                    signature: &emission.signature,
                    context: lowered.validated.validation(),
                    domain: Some(*source_resource),
                    rank: *rank,
                    nested_workgroup: None,
                    functions: &[],
                    recoverable: &[],
                    checked_slots: &[],
                },
                &target,
                radix_kir::KernelTier::Default,
                radix_kir::Determinism::Bounded,
            )
            .expect("the fill lowers to KIR");
            let (record, printed) =
                super::super::kir_target::print_class(&kir, &target).expect("the fill prints");
            let text = printed.artifact.text().expect("AMDGCN IR text");
            assert!(
                text.contains("Generated from KIR by the LLVM printer"),
                "{text}"
            );
            assert!(
                text.contains("target triple = \"amdgcn-amd-amdhsa\""),
                "{text}"
            );
            let launch = &record.stages[0].launch;
            let radix_kir::Size::Literal(width) = launch.workgroup[0] else {
                panic!("a literal workgroup: {launch:?}");
            };
            assert_eq!(width, LANE_WORKGROUP);
            assert!(
                text.contains(&format!("\"amdgpu-flat-work-group-size\"=\"1,{width}\"")),
                "the kernel declares the launch's workgroup {width}:\n{text}"
            );
            seen += 1;
        }
        assert_eq!(seen, 1, "the fill is one lane kernel");
    });
}

/// A lane kernel's AMD module comes from the KIR printer, linked to a gfx942 code object;
/// no lane kernel stays on the old body.
#[test]
#[ignore = "toolchain test: spawns clang and ld.lld (LLVM lld); run with --ignored"]
fn a_lane_kernels_amd_image_is_the_kir_printers_code_object() {
    use faber_device_runtime::radix_device_core::backend::{DeviceBackend, DeviceClass};
    with_lane_kernels(|program, emissions, lowered| {
        let mut sink = super::super::ModuleSink::default();
        let mut out = super::super::kir_lane::kir_lane_units(
            &program.kernels,
            emissions,
            &lowered.validated.program().functions,
            lowered.validated.validation(),
            &lowered.device_function_metadata,
            radix_kir::Determinism::Bounded,
            (DeviceClass::Backend(DeviceBackend::Amd), gfx942_caps()),
            false,
            None,
            &mut sink,
        )
        .expect("lane units");
        (out.modules, out.isolated) = sink.finish().expect("finish module sink");
        assert!(out.not_yet.is_empty(), "{:?}", out.not_yet);
        assert!(out.refused.is_empty(), "{:?}", out.refused);
        let [(entry, printed)] = out.units.iter().collect::<Vec<_>>()[..] else {
            panic!("one lane unit expected, got {:?}", out.units.keys());
        };
        for (record, index) in &printed.classes {
            assert_eq!(record.target.0, "amdgcn-gfx942", "{entry}");
            let module = out.modules[*index].source();
            assert!(
                faber_device_runtime::radix_device_amd::codeobject::is_elf(module),
                "{entry}"
            );
            for stage in &record.stages {
                assert!(
                    String::from_utf8_lossy(module).contains(&stage.entry),
                    "the code object exports {}",
                    stage.entry
                );
            }
        }
        // The spanned image keeps the old body.
        let mut sink = super::super::ModuleSink::default();
        let spanned = super::super::kir_lane::kir_lane_units(
            &program.kernels,
            emissions,
            &lowered.validated.program().functions,
            lowered.validated.validation(),
            &lowered.device_function_metadata,
            radix_kir::Determinism::Bounded,
            (DeviceClass::Backend(DeviceBackend::Amd), gfx942_caps()),
            true,
            None,
            &mut sink,
        )
        .expect("lane units");
        assert!(spanned.units.is_empty());
        assert_eq!(spanned.not_yet.len(), 1, "{:?}", spanned.not_yet);
    });
}
