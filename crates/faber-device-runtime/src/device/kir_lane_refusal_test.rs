//! Lane failures keep their existing body; their class only controls a KIR-only refusal.

use super::kir_lane_units;
use crate::device::kir_target::{ModuleSink, nominal_device, print_programs_classified};
use radix_kir::{Determinism, KernelTier, Target};
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::RefusalClass;
use std::collections::{BTreeMap, BTreeSet};

const EXACT_SHIFT: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel shift(tensor<i32, [4]> x, mut tensor<i32, [4]> out) → void {
    for from x at [i] thread lane let v {
        out[[i]] ← v ⇐ 1
    }
}

main {
    let tensor<i32, [4]> x ← ti32[4] {}
    mut tensor<i32, [4]> out ← ti32[4] {}
    shift(x, mut out)
}
"#;

fn failed_lane_keeps_body(nested_workgroup: Option<u32>, expected_class: RefusalClass) {
    let _metal_emitter = crate::device_kernels_metal::replay::enter();
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, EXACT_SHIFT).unwrap();
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, &entry, |lowered| {
        let (mut program, _, _, emissions) = crate::device::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("device program")
        .expect("device kernels");
        assert_eq!(program.kernels.len(), 1);
        let unit = &mut program.kernels[0];
        let (domain, rank) = match &mut unit.plan {
            CollectionKernelPlan::LaneGrid {
                source_resource,
                rank,
                nested_workgroup: width,
                ..
            } => {
                *width = nested_workgroup;
                (*source_resource, *rank)
            }
            _ => panic!("a lane-grid kernel is required"),
        };
        let target = Target::metal();
        let emission = &emissions[0];
        let (recoverable, checked_slots) =
            super::fault_slots(unit, emission, lowered.validated.validation());
        let lane = radix_kir_lower::lane::LaneKernel {
            name: &unit.entry,
            function: &emission.function,
            signature: &emission.signature,
            context: lowered.validated.validation(),
            domain,
            rank,
            nested_workgroup,
            functions: &lowered.validated.program().functions,
            recoverable: &recoverable,
            checked_slots: &checked_slots,
        };
        let kir = radix_kir_lower::lane::lower_lane_kernel(
            &lane,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        );
        if nested_workgroup.is_some() {
            // A malformed plan is a lowering invariant failure, not a printer gap.
            assert_eq!(
                kir.expect_err("invalid workgroup width").class(),
                expected_class
            );
        } else {
            let kir = kir.expect("the exact shift reaches the printer");
            let error = print_programs_classified(&[kir], &target, &mut ModuleSink::dry(), None)
                .expect_err("Metal cannot print an exact left shift yet");
            assert_eq!(error.class, expected_class);
        }
        let emissions: BTreeMap<_, _> = program
            .kernels
            .iter()
            .zip(emissions)
            .map(|(unit, emission)| (unit.entry.clone(), emission))
            .collect();
        let mut out = kir_lane_units(
            &program.kernels,
            &emissions,
            &lowered.validated.program().functions,
            lowered.validated.validation(),
            &lowered.device_function_metadata,
            Determinism::Bounded,
            nominal_device(&target).expect("Metal has a nominal device"),
            false,
            None,
            &mut ModuleSink::default(),
        )
        .expect("lane selection");
        let unit = &program.kernels[0];
        assert!(out.units.is_empty());
        assert!(
            out.refused.is_empty(),
            "the existing body stays dispatchable"
        );
        assert_eq!(out.not_yet.len(), 1);
        assert_eq!(out.not_yet[0].0, unit.entry);
        assert_eq!(
            out.refusal_classes.get(&unit.function),
            Some(&expected_class)
        );

        // A target admission failure must not make a nonthrowing kernel a
        // publication refusal.
        let mut unavailable = nominal_device(&target).unwrap();
        unavailable.1.collective_width = 1;
        assert!(super::kir_target_for(unavailable.0, &unavailable.1).is_err());
        let unavailable_out = kir_lane_units(
            &program.kernels,
            &emissions,
            &lowered.validated.program().functions,
            lowered.validated.validation(),
            &lowered.device_function_metadata,
            Determinism::Bounded,
            unavailable,
            false,
            None,
            &mut ModuleSink::dry(),
        )
        .expect("lane selection");
        assert!(unavailable_out.refused.is_empty());
        assert_eq!(unavailable_out.not_yet.len(), 1);

        // Only an image without the existing body turns the failure into a refusal.
        crate::device::refuse_unlaunched_kir_owned(
            &mut out,
            &program.kernels,
            &BTreeSet::from([unit.entry.clone()]),
        );
        assert_eq!(out.refused.len(), 1);
        assert_eq!(out.refused[0].0, unit.function);
        assert_eq!(
            out.refusal_classes.get(&unit.function),
            Some(&expected_class)
        );
    })
    .expect("the fixture lowers");
}

#[test]
fn lane_printer_not_yet_keeps_the_existing_body_and_class() {
    failed_lane_keeps_body(None, RefusalClass::NotYet);
}

#[test]
fn lane_lowering_internal_keeps_the_existing_body_and_class() {
    failed_lane_keeps_body(Some(3), RefusalClass::Internal);
}

#[test]
fn recoverable_cooperative_gpu_stage_cannot_fall_back_to_the_old_emitter() {
    const SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel nested_throw(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → void ⇥ string {
    for from src at [i] thread lane let v {
        out[[i]] ← reduce via sum from src at [k] thread lane let s { return s }
        if i ≡ 1 { throw "fault" }
    }
}
main {
    let tensor<f32, [4]> src ← tf32[4] {}
    mut tensor<f32, [4]> out ← tf32[4] {}
    do all { nested_throw(src, mut out) } catch err { }
}
"#;
    let _metal_emitter = crate::device_kernels_metal::replay::enter();
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, SOURCE).unwrap();
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, &entry, |lowered| {
        let (program, _, _, emissions) = crate::device::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("device program")
        .expect("device kernels");
        let unit = &program.kernels[0];
        assert!(matches!(
            unit.plan,
            CollectionKernelPlan::LaneGrid {
                nested_workgroup: Some(_),
                ..
            }
        ));
        let (recoverable, _) =
            super::fault_slots(unit, &emissions[0], lowered.validated.validation());
        assert!(!recoverable.is_empty(), "the throw must be reflected");
        let emissions: BTreeMap<_, _> = program
            .kernels
            .iter()
            .zip(emissions)
            .map(|(unit, emission)| (unit.entry.clone(), emission))
            .collect();
        for target in [
            Target::metal(),
            Target::nvptx_sm80(),
            Target::amdgcn_gfx942(),
        ] {
            for spanned in [false, true] {
                let out = kir_lane_units(
                    &program.kernels,
                    &emissions,
                    &lowered.validated.program().functions,
                    lowered.validated.validation(),
                    &lowered.device_function_metadata,
                    Determinism::Bounded,
                    nominal_device(&target).unwrap(),
                    spanned,
                    None,
                    &mut ModuleSink::dry(),
                )
                .expect("lane selection");
                assert!(out.units.is_empty());
                assert_eq!(out.refused.len(), 1);
                assert_eq!(out.refused[0].0, unit.function);
                assert!(
                    out.refused[0]
                        .1
                        .contains(radix_kir_lower::lane::RECOVERABLE_COOPERATIVE_RECIPE)
                );
            }
        }
    })
    .expect("the fixture lowers");
}

#[test]
fn recoverable_spanned_gpu_stage_cannot_fall_back_to_the_old_emitter() {
    const SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel thrower(tensor<i32, [64]> src, mut tensor<i32, [64]> out) → void ⇥ string {
    for from src at [i] thread lane let v {
        out[[i]] ← v
        if i ≡ 37 { throw "fault" }
    }
}
main {
    let tensor<i32, [64]> src ← ti32[64] {}
    mut tensor<i32, [64]> out ← ti32[64] {}
    do all { thrower(src, mut out) } catch err { }
}
"#;
    let _cuda_emitter = crate::device_kernels_cuda::replay::enter();
    let _amd_emitter = crate::device_kernels_amd::replay::enter();
    let _metal_emitter = crate::device_kernels_metal::replay::enter();
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, SOURCE).unwrap();
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, &entry, |lowered| {
        let (program, _, _, emissions) = crate::device::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("device program")
        .expect("device kernels");
        let unit = &program.kernels[0];
        assert!(matches!(
            unit.plan,
            CollectionKernelPlan::LaneGrid {
                nested_workgroup: None,
                ..
            }
        ));
        let (recoverable, _) =
            super::fault_slots(unit, &emissions[0], lowered.validated.validation());
        assert_eq!(recoverable.len(), 1);
        let emissions: BTreeMap<_, _> = program
            .kernels
            .iter()
            .zip(emissions)
            .map(|(unit, emission)| (unit.entry.clone(), emission))
            .collect();
        for target in [
            Target::metal(),
            Target::nvptx_sm80(),
            Target::amdgcn_gfx942(),
        ] {
            for spanned in [false, true] {
                for unavailable in [false, true] {
                    let mut device = nominal_device(&target).unwrap();
                    if unavailable {
                        device.1.collective_width = 1;
                        assert!(super::kir_target_for(device.0, &device.1).is_err());
                    }
                    let out = kir_lane_units(
                        &program.kernels,
                        &emissions,
                        &lowered.validated.program().functions,
                        lowered.validated.validation(),
                        &lowered.device_function_metadata,
                        Determinism::Bounded,
                        device,
                        spanned,
                        None,
                        &mut ModuleSink::dry(),
                    )
                    .expect("lane selection");
                    if !spanned && !unavailable {
                        assert!(out.refused.is_empty());
                        assert!(out.units.contains_key(&unit.entry));
                        continue;
                    }
                    assert!(out.units.is_empty());
                    assert_eq!(out.refused.len(), 1);
                    assert_eq!(out.refused[0].0, unit.function);
                    let recipe = if spanned {
                        radix_kir_lower::lane::RECOVERABLE_SPANNED_RECIPE
                    } else {
                        radix_kir_lower::lane::RECOVERABLE_LANE_RECIPE
                    };
                    assert!(out.refused[0].1.contains(recipe));
                }
            }
        }
    })
    .expect("the fixture lowers");
}

#[test]
fn recoverable_tensor_gpu_stage_cannot_fall_back_to_the_old_emitter() {
    const SOURCE: &str = r#"+++ toml
locale = "en"
+++ faber
@ public
kernel transform(tensor<f32, [4]> x, mut tensor<f32, [4]> out) → void ⇥ string {
    out ⇇ x + x
    if x[[0]] ≻ 1.0 { throw "fault" }
}
main {
    let tensor<f32, [4]> x ← tf32[4] {}
    mut tensor<f32, [4]> out ← tf32[4] {}
    do all { transform(x, mut out) } catch err { }
}
"#;
    let _metal_emitter = crate::device_kernels_metal::replay::enter();
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, SOURCE).unwrap();
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, &entry, |lowered| {
        let (program, _, _, emissions) = crate::device::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("device program")
        .expect("device kernels");
        let unit = &program.kernels[0];
        assert!(matches!(unit.plan, CollectionKernelPlan::Elementwise));
        let (recoverable, _) =
            super::fault_slots(unit, &emissions[0], lowered.validated.validation());
        assert!(!recoverable.is_empty());
        let emissions: BTreeMap<_, _> = program
            .kernels
            .iter()
            .zip(emissions)
            .map(|(unit, emission)| (unit.entry.clone(), emission))
            .collect();
        for target in [
            Target::metal(),
            Target::nvptx_sm80(),
            Target::amdgcn_gfx942(),
        ] {
            for spanned in [false, true] {
                for unavailable in [false, true] {
                    let mut device = nominal_device(&target).unwrap();
                    if unavailable {
                        device.1.collective_width = 1;
                        assert!(super::kir_target_for(device.0, &device.1).is_err());
                    }
                    let out = kir_lane_units(
                        &program.kernels,
                        &emissions,
                        &lowered.validated.program().functions,
                        lowered.validated.validation(),
                        &lowered.device_function_metadata,
                        Determinism::Bounded,
                        device,
                        spanned,
                        None,
                        &mut ModuleSink::dry(),
                    )
                    .expect("lane selection");
                    assert!(out.units.is_empty());
                    assert_eq!(out.refused.len(), 1);
                    assert_eq!(out.refused[0].0, unit.function);
                    assert!(
                        out.refused[0]
                            .1
                            .contains(radix_kir_lower::lane::RECOVERABLE_COOPERATIVE_RECIPE)
                    );
                }
            }
        }
    })
    .expect("the fixture lowers");
}
