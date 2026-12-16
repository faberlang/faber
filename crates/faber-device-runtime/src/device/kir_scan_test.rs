//! Scan kernels on the opened device: which KIR launches, and the form each
//! of the others is refused under.

use super::kir_scan_units;
use crate::device::KirRowUnits;
use radix_device_core::backend::{DeviceBackend, DeviceClass};
use radix_device_core::discovery::{ComputeCapability, DeviceCapabilities, DtypeSurface};
use std::path::Path;

fn caps(width: u32) -> DeviceCapabilities {
    DeviceCapabilities {
        compute_capability: ComputeCapability { major: 0, minor: 0 },
        sm_count: 0,
        dtype_surface: DtypeSurface::empty(),
        max_threads_per_workgroup: 1024,
        workgroup_shared_memory_min_bytes: 0,
        workgroup_shared_memory_max_bytes: 32 * 1024,
        collective_width: width,
        unified_memory: false,
    }
}

/// The scan units KIR makes of the package at `entry` on `device`.
fn units_of(entry: &Path, device: (DeviceClass, DeviceCapabilities)) -> KirRowUnits {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, entry, |lowered| {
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
        kir_scan_units(
            &program.kernels,
            &emissions,
            &lowered.validated.program().functions,
            lowered.validated.validation(),
            lowered.validated.validation().types.as_table(),
            &lowered.device_function_metadata,
            radix_kir::Determinism::Bounded,
            device,
            &mut super::super::ModuleSink::default(),
        )
        .expect("scan units")
    })
    .expect("the package lowers")
}

fn corpus(path: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(path)
}

fn forms(units: &KirRowUnits) -> Vec<&str> {
    let mut forms: Vec<&str> = units
        .not_yet
        .iter()
        .map(|(_, form, _)| form.as_str())
        .collect();
    forms.sort_unstable();
    forms
}

fn metal() -> (DeviceClass, DeviceCapabilities) {
    (DeviceClass::Backend(DeviceBackend::Metal), caps(32))
}

/// Sum scans, forward and descending, inclusive and exclusive, print as one
/// class each: three stages for a plain scan, in the same program.
#[test]
fn sum_scans_print_for_metal_forward_and_descending() {
    let out = units_of(
        &corpus(
            "behavior/scan/inclusive-exclusive-and-descending-sum-scans-keep-source-order/main.fab",
        ),
        metal(),
    );
    assert!(out.refused.is_empty(), "{:?}", out.refused);
    assert_eq!(out.units.len(), 4);
    for printed in out.units.values() {
        let [(record, _)] = printed.classes.as_slice() else {
            panic!("one class expected");
        };
        assert_eq!(record.stages.len(), 3, "blocks, carries, apply");
        assert_eq!(record.scratch.len(), 1, "summary only");
        assert_eq!(record.selection, radix_kir::ClassPredicate::Always);
    }
    assert!(out.not_yet.is_empty(), "{:?}", out.not_yet);
}

/// Every scan of the C4 fixture is KIR's on Metal: the sum and product forms
/// (inclusive, exclusive, the large one), the grouped and the reverse scan, the
/// extremum scans and the count, all and any scans.
#[test]
fn every_scan_form_of_the_c4_fixture_lowers_on_metal() {
    let out = units_of(&corpus("device/c4-scan-device"), metal());
    assert!(out.refused.is_empty(), "{:?}", out.refused);
    assert!(out.not_yet.is_empty(), "{:?}", out.not_yet);
    assert_eq!(out.units.len(), 13);
}

/// A CUDA device lowers the same scans as Metal; one below compute capability
/// 8.0, and a Metal device no KIR target admits, refuse the scans by name.
#[test]
fn another_device_lowers_the_same_scans_and_a_device_without_a_target_refuses() {
    let package = corpus("device/c4-scan-device");
    let mut cuda_caps = caps(32);
    cuda_caps.compute_capability = ComputeCapability { major: 8, minor: 0 };
    cuda_caps.workgroup_shared_memory_max_bytes = 48 * 1024;
    let cuda = units_of(
        &package,
        (DeviceClass::Backend(DeviceBackend::Cuda), cuda_caps),
    );
    // The PTX printer prints bool buffer elements as bytes, so CUDA lowers every scan,
    // the flag-typed ones (all and any) included.
    assert_eq!(cuda.units.len(), 13);
    assert!(cuda.not_yet.is_empty(), "{:?}", cuda.not_yet);
    assert!(cuda.refused.is_empty(), "{:?}", cuda.refused);
    let old = units_of(
        &package,
        (DeviceClass::Backend(DeviceBackend::Cuda), caps(32)),
    );
    assert!(old.units.is_empty());
    assert_eq!(old.refused.len() + old.not_yet.len(), 13);
    assert!(
        old.refused
            .iter()
            .all(|(_, reason)| reason.contains("compute capability 0.0 is below 8.0")),
        "{:?}",
        old.refused
    );
    let narrow = units_of(
        &package,
        (DeviceClass::Backend(DeviceBackend::Metal), caps(16)),
    );
    assert!(narrow.units.is_empty());
    assert!(!narrow.refused.is_empty());
    assert!(
        narrow
            .refused
            .iter()
            .all(|(_, reason)| reason.contains("subgroup width 16")),
        "{:?}",
        narrow.refused
    );
    assert_eq!(narrow.refused.len() + narrow.not_yet.len(), 13);
}

fn cuda() -> (DeviceClass, DeviceCapabilities) {
    let mut caps = caps(32);
    caps.compute_capability = ComputeCapability { major: 8, minor: 0 };
    caps.workgroup_shared_memory_max_bytes = 48 * 1024;
    (DeviceClass::Backend(DeviceBackend::Cuda), caps)
}

/// The reverse and grouped scan fixtures lower whole on Metal and on CUDA,
/// the recurring key, the offset key and the empty scan included.
#[test]
fn reverse_grouped_and_empty_scan_fixtures_lower_on_metal_and_cuda() {
    for (package, kernels) in [
        ("device/c4-scan-reverse-span", 4),
        ("reference/keyword/scan/grouped-and-descending.fab", 3),
        ("reference/keyword/scan/scan.fab", 2),
        ("device/c4-scan-empty", 1),
    ] {
        for device in [metal(), cuda()] {
            let out = units_of(&corpus(package), device);
            assert!(out.refused.is_empty(), "{package}: {:?}", out.refused);
            assert!(out.not_yet.is_empty(), "{package}: {:?}", out.not_yet);
            assert_eq!(out.units.len(), kernels, "{package}");
        }
    }
}

#[test]
fn integer_identity_sum_scans_admit_on_metal() {
    let out = units_of(
        &corpus("behavior/device-programs/integer-mask-scan/main.fab"),
        metal(),
    );
    assert!(out.refused.is_empty(), "{:?}", out.refused);
    assert!(out.not_yet.is_empty(), "{:?}", out.not_yet);
    assert_eq!(out.units.len(), 8);
    let repro = units_of(
        &corpus("behavior/device-programs/integer-scan-repro/main.fab"),
        metal(),
    );
    assert!(repro.refused.is_empty(), "{:?}", repro.refused);
    assert!(repro.not_yet.is_empty(), "{:?}", repro.not_yet);
    assert_eq!(repro.units.len(), 1);
}
