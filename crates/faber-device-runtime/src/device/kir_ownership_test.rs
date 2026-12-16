//! CUDA and AMD launch images own every kernel: KIR prints each body and the session launches it,
//! so no old-emitter body remains in the image.

use super::image::{DeviceImage, DeviceImageBackend, device_image_for_lowered};
use radix_kir_lower::CollectionKernelPlan;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// The corpus path `relative`, from the repository root.
fn corpus(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(relative)
}

/// Every case directory under the corpus directory `relative`, sorted.
fn cases_under(relative: &str) -> Vec<PathBuf> {
    let mut cases: Vec<PathBuf> = std::fs::read_dir(corpus(relative))
        .expect("the corpus directory reads")
        .map(|entry| entry.expect("a corpus entry").path())
        .filter(|path| path.is_dir())
        .collect();
    cases.sort();
    cases
}

/// The launch image (no toolchain) of the package or file at `entry` for `backend`.
fn image_of(entry: &Path, backend: DeviceImageBackend) -> (DeviceImage, Vec<String>) {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let (image, omitted, _) =
        crate::test_support::with_check_lowered_package_mir(&config, entry, |lowered| {
            device_image_for_lowered(lowered, backend, None)
                .unwrap_or_else(|diagnostics| panic!("{entry:?} {backend:?}: {diagnostics:?}"))
        })
        .unwrap_or_else(|error| panic!("{entry:?} lowers: {error:?}"));
    (
        image,
        omitted.into_iter().map(|(_, reason)| reason).collect(),
    )
}

/// The kinds of kernel the lane lowering takes.
fn is_lane_kind(plan: &CollectionKernelPlan) -> bool {
    matches!(
        plan,
        CollectionKernelPlan::LaneGrid { .. } | CollectionKernelPlan::SingleLane
    )
}

const GPU_IMAGES: [DeviceImageBackend; 2] = [DeviceImageBackend::Cuda, DeviceImageBackend::Amd];

/// A `d64` lane kernel and an `i64` lane kernel are KIR's on CUDA and AMD, so their images
/// carry no old-emitter body.
#[test]
fn d64_and_i64_lane_kernels_are_owned_by_kir_on_cuda_and_amd_images() {
    let mut cases = cases_under("behavior/kernel-d64-metal");
    cases.extend(cases_under("behavior/device-d64"));
    assert!(cases.len() >= 10, "{cases:?}");
    for case in cases {
        for backend in GPU_IMAGES {
            let (image, omitted) = image_of(&case, backend);
            assert!(omitted.is_empty(), "{case:?} {backend:?}: {omitted:?}");
            let lanes: Vec<&str> = image
                .kernels
                .iter()
                .filter(|(_, unit)| is_lane_kind(&unit.plan))
                .map(|(_, unit)| unit.entry.as_str())
                .collect();
            let grid_reductions: Vec<&str> = image
                .kernels
                .iter()
                .filter(|(_, unit)| matches!(unit.plan, CollectionKernelPlan::GridReduce { .. }))
                .map(|(_, unit)| unit.entry.as_str())
                .collect();
            if lanes.is_empty() {
                assert!(
                    !grid_reductions.is_empty(),
                    "{case:?} {backend:?}: no lane or grid-reduce kernel"
                );
                for entry in &grid_reductions {
                    assert!(
                        image.kir_owned.contains(*entry),
                        "{case:?} {backend:?}: grid-reduce kernel `{entry}` is not KIR's ({:?})",
                        image.kir_owned
                    );
                }
            }
            for entry in &lanes {
                assert!(
                    image.kir_owned.contains(*entry),
                    "{case:?} {backend:?}: lane kernel `{entry}` is not KIR's ({:?})",
                    image.kir_owned
                );
            }
            // The image holds no body for a kernel KIR owns, so it names none.
            let text = String::from_utf8(image.artifact.clone()).expect("the image text");
            for entry in &image.kir_owned {
                assert!(
                    !text.contains(&format!("@{entry}(")),
                    "{case:?} {backend:?}: the image holds a body for `{entry}`"
                );
            }
            // Reflection resolves for each owned kernel: the call's arguments bind to its
            // program buffers through the source locals the reflection names.
            for (function, unit) in &image.kernels {
                if image.kir_owned.contains(&unit.entry) {
                    assert!(
                        image
                            .param_buffers
                            .get(function)
                            .is_some_and(|row| row.iter().any(Option::is_some)),
                        "{case:?} {backend:?}: `{}` binds no parameter",
                        unit.entry
                    );
                }
            }
        }
    }
}

/// A `d64` lane kernel's fault record carries its `d64` arithmetic site, as the KIR launch
/// delivers it.
#[test]
fn an_owned_d64_lane_kernel_reflects_its_d64_fault_site() {
    let case = corpus("behavior/device-d64/d64-lane-arithmetic-rounds-half-even-at-the-store");
    for backend in GPU_IMAGES {
        let (image, _) = image_of(&case, backend);
        let entry = image
            .kernels
            .iter()
            .map(|(_, unit)| unit.entry.as_str())
            .find(|entry| image.kir_owned.contains(*entry))
            .expect("an owned lane kernel");
        let sites = image
            .fault_sites
            .get(entry)
            .unwrap_or_else(|| panic!("{backend:?}: `{entry}` reflects no fault site"));
        assert!(
            sites
                .iter()
                .any(|site| site.text == radix_mir::abi::D64_FAULT_TEXT),
            "{backend:?}: {sites:?}"
        );
    }
}

/// A body that returns a tuple and fuses computation around a product builds on CUDA and AMD:
/// every split group KIR lowers is the image's own, and every product is a unit of its own.
#[test]
fn split_recipe_groups_go_through_kir_on_cuda_and_amd_images() {
    let case = corpus("training/rope-backward-ad/main.fab");
    for backend in GPU_IMAGES {
        let (image, omitted) = image_of(&case, backend);
        assert!(omitted.is_empty(), "{backend:?}: {omitted:?}");
        let mut by_function: std::collections::BTreeMap<_, Vec<&radix_kir_lower::KernelUnit>> =
            std::collections::BTreeMap::new();
        for (function, unit) in &image.kernels {
            by_function.entry(*function).or_default().push(unit);
        }
        let split: Vec<_> = by_function
            .values()
            .filter(|units| units.len() > 1)
            .collect();
        assert!(!split.is_empty(), "{backend:?}: no function is split");
        for units in split {
            for unit in units {
                if matches!(unit.plan, CollectionKernelPlan::TiledMatMul(_)) {
                    assert!(
                        image.kir_owned.contains(&unit.entry),
                        "{backend:?}: the product `{}` of a split function is not KIR's",
                        unit.entry
                    );
                }
            }
        }
    }
}

/// A spanned CUDA image owns every kernel and splits its recipes, so the session states each
/// stage's lane window from KIR rather than from an emitter's lane-range parameters.
#[test]
fn a_spanned_cuda_image_owns_every_kernel_and_splits_its_recipes() {
    let case = corpus("training/rope-backward-ad/main.fab");
    let (spanned, omitted) = image_of(&case, DeviceImageBackend::CudaSpanned);
    assert!(omitted.is_empty(), "{omitted:?}");
    let mut by_function: std::collections::BTreeMap<_, Vec<&radix_kir_lower::KernelUnit>> =
        std::collections::BTreeMap::new();
    for (function, unit) in &spanned.kernels {
        by_function.entry(*function).or_default().push(unit);
        assert!(spanned.kir_owned.contains(&unit.entry), "{}", unit.entry);
    }
    assert_eq!(spanned.kir_owned.len(), spanned.kernels.len());
    assert!(
        by_function.values().any(|units| units.len() > 1),
        "a split recipe remains split"
    );
    assert!(spanned.artifact.is_empty());
}

/// A kernel the image left to KIR that the opened device does not launch through KIR is
/// refused by name: the image has no body for it, and nothing falls to another emitter.
#[test]
fn an_owned_kernel_the_opened_device_does_not_take_is_refused_by_name() {
    use radix_device_core::backend::{DeviceBackend, DeviceClass};
    use radix_device_core::discovery::{ComputeCapability, DeviceCapabilities, DtypeSurface};
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("fill.fab");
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
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, &entry, |lowered| {
        let (program, _, _, emissions) = super::program::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("device program")
        .expect("device kernels");
        let emissions: std::collections::BTreeMap<String, radix_kir_lower::KernelEmission> =
            program
                .kernels
                .iter()
                .map(|unit| unit.entry.clone())
                .zip(emissions)
                .collect();
        let kir = super::KirProgram {
            units: &program.kernels,
            emissions: &emissions,
            functions: &lowered.validated.program().functions,
            validation: lowered.validated.validation(),
            metadata: &lowered.device_function_metadata,
        };
        let new_device = (
            DeviceClass::Backend(DeviceBackend::Cuda),
            DeviceCapabilities {
                compute_capability: ComputeCapability { major: 8, minor: 0 },
                sm_count: 0,
                dtype_surface: DtypeSurface::empty(),
                max_threads_per_workgroup: 1024,
                workgroup_shared_memory_min_bytes: 0,
                workgroup_shared_memory_max_bytes: 0,
                collective_width: 0,
                unified_memory: false,
            },
        );
        let mut sink = super::ModuleSink::dry();
        let printed_new = super::kir_session_units(
            kir,
            super::KirSelection {
                providers_none: false,
                determinism: radix_kir::Determinism::Bounded,
                device: new_device,
                spanned: false,
                gpu_library: None,
            },
            &mut sink,
        )
        .expect("the selection runs");
        let owned: BTreeSet<_> = printed_new.units.into_keys().collect();
        assert_eq!(owned.len(), 1, "the fill is KIR's: {owned:?}");
        // A compute capability below 8.0 is no KIR target: the session prints nothing.
        let old_device = (
            DeviceClass::Backend(DeviceBackend::Cuda),
            DeviceCapabilities {
                compute_capability: ComputeCapability { major: 7, minor: 5 },
                ..new_device.1
            },
        );
        let mut sink = super::ModuleSink::default();
        let mut printed = super::kir_session_units(
            kir,
            super::KirSelection {
                providers_none: false,
                determinism: radix_kir::Determinism::Bounded,
                device: old_device,
                spanned: false,
                gpu_library: None,
            },
            &mut sink,
        )
        .expect("the selection runs");
        assert!(printed.units.is_empty());
        super::refuse_unlaunched_kir_owned(&mut printed, &program.kernels, &owned);
        let [(_, reason)] = printed.refused.as_slice() else {
            panic!("one refusal: {:?}", printed.refused);
        };
        assert!(
            reason.contains("cannot launch through KIR") && reason.contains("8.0"),
            "{reason}"
        );
    })
    .expect("the package lowers");
}
