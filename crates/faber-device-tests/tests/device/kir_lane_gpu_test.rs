//! The lane kernels that carry a record parameter or report a fault site, lowered for Metal.

use faber_device_runtime::radix_device_core::backend::{DeviceBackend, DeviceClass};
use faber_device_runtime::radix_device_core::discovery::{
    ComputeCapability, DeviceCapabilities, DtypeSurface,
};
use radix_kir::{BindingSource, StageRecord};

fn metal_caps() -> DeviceCapabilities {
    DeviceCapabilities {
        compute_capability: ComputeCapability { major: 0, minor: 0 },
        sm_count: 0,
        dtype_surface: DtypeSurface::empty(),
        max_threads_per_workgroup: 1024,
        workgroup_shared_memory_min_bytes: 0,
        workgroup_shared_memory_max_bytes: 32 * 1024,
        collective_width: 32,
        unified_memory: false,
    }
}

/// The lane kernels of the package at `entry` as Metal's KIR lowers them.
fn units_at(entry: &std::path::Path) -> super::KirRowUnits {
    let _metal_emitter = crate::package::device_kernels_metal::replay::enter();
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::package::mir::with_lowered_package_mir(&config, entry, |lowered| {
        let (program, _, _, emissions) = super::device_program_with_emissions(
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
        super::kir_lane_units(
            &program.kernels,
            &emissions,
            &lowered.validated.program().functions,
            lowered.validated.validation(),
            &lowered.device_function_metadata,
            radix_kir::Determinism::Bounded,
            (DeviceClass::Backend(DeviceBackend::Metal), metal_caps()),
            false,
            None,
            &mut super::ModuleSink::default(),
        )
        .expect("lane units")
    })
    .expect("the package lowers")
}

fn corpus(case: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(case)
}

fn binds_fault(stage: &StageRecord) -> bool {
    stage
        .bindings
        .iter()
        .any(|binding| matches!(binding.source, BindingSource::FaultRecord))
}

/// A record parameter reaches the kernel as one packed argument, read by field
/// offset: one binding whatever its field count.
#[test]
fn a_record_parameter_lowers_to_one_packed_argument() {
    let entry =
        corpus("behavior/device-programs/scalar-alias-record-fields-cross-the-kernel-launch");
    let out = units_at(&entry);
    assert!(out.refused.is_empty(), "{:?}", out.refused);
    assert!(out.not_yet.is_empty(), "{:?}", out.not_yet);
    let printed = out.units.values().next().expect("the kernel lowers");
    let stage = &printed.classes[0].0.stages[0];
    let records: Vec<(String, usize)> = stage
        .bindings
        .iter()
        .filter_map(|binding| match &binding.source {
            BindingSource::Param(radix_kir::BoundParam::Scalar { name, record }) => {
                Some((name.clone(), record.fields.len()))
            }
            _ => None,
        })
        .collect();
    // The record is the second parameter (binding 1), with its three fields.
    assert_eq!(records, [("b1".to_owned(), 3)]);
    assert!(
        !stage.bindings.iter().any(|binding| matches!(
            &binding.source,
            BindingSource::Param(radix_kir::BoundParam::Scalar { name, .. }) if name.starts_with("b1f")
        )),
        "no per-field scalar remains"
    );
}

/// Two kernels that declare `⇥ string` and handle none of their checked
/// `get` / `set` calls: the lane form and the single-lane form.
const FAULT_SITES: &str = "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
@ public\nkernel shift<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [H, W]> dst) → void ⇥ string {\n\
\x20   for from src at [i, j] thread lane let v {\n        dst.set([i, j], src.get([i, j + 1]))\n    }\n}\n\n\
@ public\nkernel place(tensor<f32, [3, 4]> src, mut tensor<f32, [3, 4]> dst) → void ⇥ string {\n\
\x20   for range 0 ‥ 3 let r {\n        for range 0 ‥ 4 let c {\n            dst.set([r, c + 1], src.get([r, c]))\n        }\n    }\n}\n\n\
main {\n    let tensor<f32, [2, 4]> a ← tf32[2, 4] {}\n    mut tensor<f32, [2, 4]> b ← tf32[2, 4] {}\n\
\x20   let tensor<f32, [3, 4]> c ← tf32[3, 4] {}\n    mut tensor<f32, [3, 4]> d ← tf32[3, 4] {}\n\
\x20   do all {\n        shift(a, mut b)\n        place(c, mut d)\n    }\n    catch err {\n        print err\n    }\n}\n";

/// A kernel that declares `⇥ text` reports a failed `get` / `set` as a fault
/// site: its stage binds the fault record.
#[test]
fn a_kernel_that_checks_a_site_reports_it_through_the_fault_record() {
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, FAULT_SITES).unwrap();
    let out = units_at(&entry);
    assert!(out.refused.is_empty(), "{:?}", out.refused);
    assert!(out.not_yet.is_empty(), "{:?}", out.not_yet);
    assert_eq!(out.units.len(), 2, "shift and place");
    for printed in out.units.values() {
        assert!(
            printed.classes[0].0.stages.iter().any(binds_fault),
            "{:?}",
            printed.classes[0].0
        );
    }
}

const WRAPPING_COUNTER: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel contacts<size F, size N>(tensor<i32, [N, N]> grid, tensor<f32, [F, N, 3]> x, mut tensor<i32, [N, N]> out_i, mut tensor<f32, [N, N]> out_f) → void {
    for from grid at [i, j] thread lane let g {
        mut wrapping<i32> count ← 0
        for range 0 ‥ F let t {
            let f32 dx ← x[[t, i, 0]] - x[[t, j, 0]]
            let f32 dy ← x[[t, i, 1]] - x[[t, j, 1]]
            let f32 dz ← x[[t, i, 2]] - x[[t, j, 2]]
            if dx * dx + dy * dy + dz * dz ≼ 1.0 {
                count ← count + 1
            }
        }
        out_i[[i, j]] ← count ↦ i32
        out_f[[i, j]] ← count ↦ f32
    }
}

main {
    let tensor<i32, [3, 3]> grid ← ti32[3, 3] {}
    mut tensor<f32, [2, 3, 3]> x ← tf32[2, 3, 3] {}
    x[[0, 1, 0]] ← 0.5
    x[[0, 2, 0]] ← 3.0
    x[[1, 1, 0]] ← 2.0
    x[[1, 2, 0]] ← 0.25
    mut tensor<i32, [3, 3]> out_i ← ti32[3, 3] {}
    mut tensor<f32, [3, 3]> out_f ← tf32[3, 3] {}
    contacts(grid, x, mut out_i, mut out_f)
    for range 0 ‥ 3 let i {
        for range 0 ‥ 3 let j {
            print out_i[[i, j]]
            print out_f[[i, j]]
        }
    }
}
"#;

/// A lane-local wrapping counter stores as both an integer and a converted float on Metal.
#[cfg(all(feature = "run", feature = "device-runtime", feature = "mir-clif"))]
#[test]
fn wrapping_lane_counter_matches_the_runner_on_metal() {
    use crate::package::clif_device::test_support::{
        ClifTestTarget, request, run_cpu_oracle, run_package,
    };

    let temp = tempfile::tempdir().unwrap();
    let entry = temp.path().join("main.fab");
    std::fs::write(&entry, WRAPPING_COUNTER).unwrap();

    let cpu = run_cpu_oracle(&entry, &[]);
    assert_eq!(
        cpu,
        [
            "2", "2.0", "1", "1.0", "1", "1.0", "1", "1.0", "2", "2.0", "0", "0.0", "1", "1.0",
            "0", "0.0", "2", "2.0"
        ],
        "contact counts as i32 and f32"
    );

    #[cfg(target_os = "macos")]
    {
        let metal = run_package(request(&entry, ClifTestTarget::Metal, &[]));
        if metal.is_no_device() {
            eprintln!("no Metal device: skipped");
            return;
        }
        let lines = metal
            .into_stdout_or_err()
            .unwrap_or_else(|err| panic!("Metal execution failed: {err}"));
        assert_eq!(lines, cpu, "Metal contact counts");
    }
}

#[test]
fn device_const_lut_runs_on_cpu_and_emits_metal_text() {
    use radix_kir::{Determinism, KernelTier, Target};
    use radix_kir_clif::kir::compile_lane_stage;
    use radix_kir_lower::kernel_plan::CollectionKernelPlan;
    use radix_kir_lower::lane::{LaneKernel, lower_lane_kernel};
    use radix_mir_clif::kernel::abi::{PackedArgRepr, STATUS_OK};

    let entry =
        corpus("behavior/device-const-lut/e2m1-fp4-magnitude-table-in-lane-kernel/main.fab");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let _metal_emitter = crate::package::device_kernels_metal::replay::enter();
    let (out, isolated, cpu_outputs) =
        crate::package::mir::with_lowered_package_mir(&config, &entry, |lowered| {
            let (program, _, _, emissions) = super::device_program_with_emissions(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                &lowered.device_function_metadata,
                &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
                None,
            )
            .expect("device program")
            .expect("device kernels");
            let emission_map: std::collections::BTreeMap<_, _> = program
                .kernels
                .iter()
                .zip(emissions)
                .map(|(unit, emission)| (unit.entry.clone(), emission))
                .collect();
            let mut sink = super::ModuleSink::default();
            let out = super::kir_lane_units(
                &program.kernels,
                &emission_map,
                &lowered.validated.program().functions,
                lowered.validated.validation(),
                &lowered.device_function_metadata,
                radix_kir::Determinism::Bounded,
                (DeviceClass::Backend(DeviceBackend::Metal), metal_caps()),
                false,
                None,
                &mut sink,
            )
            .expect("lane units");
            let (_, isolated) = sink.finish().expect("finish module sink");

            let context = lowered.validated.validation();
            let mut cpu_outputs = Vec::new();
            for unit in &program.kernels {
                let CollectionKernelPlan::LaneGrid {
                    source_resource,
                    rank,
                    ..
                } = unit.plan
                else {
                    continue;
                };
                let emission = emission_map.get(&unit.entry).expect("emitted body");
                let lane = LaneKernel {
                    name: &unit.entry,
                    function: &emission.function,
                    signature: &emission.signature,
                    context,
                    domain: Some(source_resource),
                    rank,
                    nested_workgroup: None,
                    functions: &[],
                    recoverable: &[],
                    checked_slots: &[],
                };
                let kir = lower_lane_kernel(
                    &lane,
                    &Target::cranelift(),
                    KernelTier::Default,
                    Determinism::Bounded,
                )
                .expect("CPU KIR lowers");
                let compiled =
                    compile_lane_stage(&kir, &Target::cranelift(), 0).expect("CLIF compiles");
                let codes = if cpu_outputs.is_empty() {
                    [0u32, 3, 5, 7]
                } else {
                    [1u32, 2, 4, 6]
                };
                let in_bytes: Vec<u8> = codes.iter().flat_map(|c| c.to_le_bytes()).collect();
                let mut out_bytes = vec![0u8; 16];
                let mut status = [0u32; 4];
                let rows = [
                    PackedArgRepr {
                        read: in_bytes.as_ptr(),
                        scratch: std::ptr::null_mut(),
                        len: in_bytes.len(),
                        element: 0,
                    },
                    PackedArgRepr {
                        read: out_bytes.as_ptr(),
                        scratch: out_bytes.as_mut_ptr(),
                        len: out_bytes.len(),
                        element: 4,
                    },
                ];
                let kernel_fn = compiled.entry();
                unsafe {
                    kernel_fn(0, 4, rows.as_ptr(), rows.len(), status.as_mut_ptr());
                }
                assert_eq!(status[0], STATUS_OK);
                let floats: Vec<f32> = out_bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
                    .collect();
                cpu_outputs.push(floats);
            }
            (out, isolated, cpu_outputs)
        })
        .expect("the package lowers");

    assert!(out.refused.is_empty(), "refused: {:?}", out.refused);
    assert!(out.not_yet.is_empty(), "not_yet: {:?}", out.not_yet);
    assert_eq!(out.units.len(), 2, "expected both decode kernels");
    assert_eq!(isolated.len(), 2, "expected both isolated MSL modules");
    for (name, module) in &isolated {
        let msl = std::str::from_utf8(module.source()).expect("valid UTF-8 MSL");
        assert!(
            msl.contains("constant float "),
            "missing constant table in MSL for {name}:\n{msl}"
        );
    }
    assert_eq!(
        cpu_outputs,
        vec![vec![0.0f32, 1.5, 3.0, 6.0], vec![0.5f32, -1.0, -2.0, -4.0]]
    );
}

#[test]
fn device_2d_const_lut_runs_on_cpu_and_emits_metal_text() {
    use radix_kir::{Determinism, KernelTier, Target};
    use radix_kir_clif::kir::compile_lane_stage;
    use radix_kir_lower::kernel_plan::CollectionKernelPlan;
    use radix_kir_lower::lane::{LaneKernel, lower_lane_kernel};
    use radix_mir_clif::kernel::abi::{PackedArgRepr, STATUS_OK};

    let entry = corpus("behavior/device-const-lut/const-2d-tensor-lookup-in-lane-kernel/main.fab");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let _metal_emitter = crate::package::device_kernels_metal::replay::enter();
    let (out, isolated, cpu_outputs) =
        crate::package::mir::with_lowered_package_mir(&config, &entry, |lowered| {
            let (program, _, _, emissions) = super::device_program_with_emissions(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                &lowered.device_function_metadata,
                &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
                None,
            )
            .expect("device program")
            .expect("device kernels");
            let emission_map: std::collections::BTreeMap<_, _> = program
                .kernels
                .iter()
                .zip(emissions)
                .map(|(unit, emission)| (unit.entry.clone(), emission))
                .collect();
            let mut sink = super::ModuleSink::default();
            let out = super::kir_lane_units(
                &program.kernels,
                &emission_map,
                &lowered.validated.program().functions,
                lowered.validated.validation(),
                &lowered.device_function_metadata,
                radix_kir::Determinism::Bounded,
                (DeviceClass::Backend(DeviceBackend::Metal), metal_caps()),
                false,
                None,
                &mut sink,
            )
            .expect("lane units");
            let (_, isolated) = sink.finish().expect("finish module sink");

            let context = lowered.validated.validation();
            let mut cpu_outputs = Vec::new();
            for unit in &program.kernels {
                let CollectionKernelPlan::LaneGrid {
                    source_resource,
                    rank,
                    ..
                } = unit.plan
                else {
                    continue;
                };
                let emission = emission_map.get(&unit.entry).expect("emitted body");
                let lane = LaneKernel {
                    name: &unit.entry,
                    function: &emission.function,
                    signature: &emission.signature,
                    context,
                    domain: Some(source_resource),
                    rank,
                    nested_workgroup: None,
                    functions: &[],
                    recoverable: &[],
                    checked_slots: &[],
                };
                let kir = lower_lane_kernel(
                    &lane,
                    &Target::cranelift(),
                    KernelTier::Default,
                    Determinism::Bounded,
                )
                .expect("CPU KIR lowers");
                let compiled =
                    compile_lane_stage(&kir, &Target::cranelift(), 0).expect("CLIF compiles");
                let codes = [0u32, 1, 2, 3];
                let in_bytes: Vec<u8> = codes.iter().flat_map(|c| c.to_le_bytes()).collect();
                let mut out_bytes = vec![0u8; 16];
                let mut status = [0u32; 4];
                let rows = [
                    PackedArgRepr {
                        read: in_bytes.as_ptr(),
                        scratch: std::ptr::null_mut(),
                        len: in_bytes.len(),
                        element: 0,
                    },
                    PackedArgRepr {
                        read: out_bytes.as_ptr(),
                        scratch: out_bytes.as_mut_ptr(),
                        len: out_bytes.len(),
                        element: 4,
                    },
                ];
                let kernel_fn = compiled.entry();
                unsafe {
                    kernel_fn(0, 4, rows.as_ptr(), rows.len(), status.as_mut_ptr());
                }
                assert_eq!(status[0], STATUS_OK);
                let floats: Vec<f32> = out_bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
                    .collect();
                cpu_outputs.push(floats);
            }
            (out, isolated, cpu_outputs)
        })
        .expect("the package lowers");

    assert!(out.refused.is_empty(), "refused: {:?}", out.refused);
    assert!(out.not_yet.is_empty(), "not_yet: {:?}", out.not_yet);
    assert_eq!(out.units.len(), 1, "expected 2D LUT kernel");
    assert_eq!(isolated.len(), 1, "expected isolated MSL module");
    for (name, module) in &isolated {
        let msl = std::str::from_utf8(module.source()).expect("valid UTF-8 MSL");
        assert!(
            msl.contains("constant float "),
            "missing constant table in MSL for {name}:\n{msl}"
        );
    }
    assert_eq!(cpu_outputs, vec![vec![100.0f32, 101.0, 102.0, 103.0]]);
}

/// A real aligned head must reach Metal as a split KIR stage, not a refusal or fallback.
#[test]
fn lockstep_whole_heads_select_split_metal_stages() {
    let _metal_emitter = crate::package::device_kernels_metal::replay::enter();
    let entry = corpus("behavior/device-programs/lockstep-spanned-lanes/main.fab");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::package::mir::with_lowered_package_mir(&config, &entry, |lowered| {
        let (program, _, _, emissions) = super::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("device program")
        .expect("device kernels");
        assert_eq!(program.kernels.len(), 2);
        let emissions = program
            .kernels
            .iter()
            .zip(emissions)
            .map(|(unit, emission)| (unit.entry.clone(), emission))
            .collect();
        for spanned in [false, true] {
            let out = super::kir_lane_units(
                &program.kernels,
                &emissions,
                &lowered.validated.program().functions,
                lowered.validated.validation(),
                &lowered.device_function_metadata,
                radix_kir::Determinism::Bounded,
                (DeviceClass::Backend(DeviceBackend::Metal), metal_caps()),
                spanned,
                None,
                &mut super::ModuleSink::default(),
            )
            .expect("Metal lane units");
            assert!(out.not_yet.is_empty(), "{:?}", out.not_yet);
            assert!(out.refused.is_empty(), "{:?}", out.refused);
            assert_eq!(out.units.len(), 2);
            if spanned {
                for printed in out.units.values() {
                    for (record, _) in &printed.classes {
                        assert!(record.stages.iter().all(|stage| matches!(
                            stage.span,
                            radix_kir::StageSpan::SplitLanes { .. }
                        )));
                    }
                }
            }
        }
    })
    .expect("fixture lowers");
}
