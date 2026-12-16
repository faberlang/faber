use radix_device_core::backend::DeviceClass;
use radix_device_core::discovery::{ComputeCapability, DeviceCapabilities, DtypeSurface};
use std::collections::BTreeSet;

const ARGMAX_TOKEN: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn argmax_token<size V>(tensor<f32, [V]> atx, mut tensor<i32, [1]> atid) → void {
    atid[0] ← reduce via argmax from atx at [i] thread lane let v {
        return v
    } coalesce 0
}
main {
    let tensor<f32, [3]> scores ← [1.0, 3.0, 2.0] ↦ tensor<f32, [3]>
    mut tensor<i32, [1]> token ← ti32[1] {}
    argmax_token(scores, mut token)
}
"#;

fn cpu_caps() -> DeviceCapabilities {
    DeviceCapabilities {
        compute_capability: ComputeCapability { major: 0, minor: 0 },
        sm_count: 0,
        dtype_surface: DtypeSurface::empty(),
        max_threads_per_workgroup: 1,
        workgroup_shared_memory_min_bytes: 0,
        workgroup_shared_memory_max_bytes: 0,
        collective_width: 1,
        unified_memory: false,
    }
}

#[cfg(feature = "mir-clif")]
fn admitted_grid_entries(entry: &std::path::Path) -> (super::KirRowUnits, BTreeSet<String>) {
    admitted_grid_entries_with(entry, super::ModuleSink::cpu(Vec::new()))
}

fn admitted_grid_entries_with(
    entry: &std::path::Path,
    sink: super::ModuleSink,
) -> (super::KirRowUnits, BTreeSet<String>) {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, entry, |lowered| {
        let mut sink = sink;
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
        let units = super::kir_grid_units(
            &program.kernels,
            &emissions,
            &lowered.validated.program().functions,
            lowered.validated.validation(),
            lowered.validated.validation().types.as_table(),
            &lowered.device_function_metadata,
            radix_kir::Determinism::Bounded,
            (DeviceClass::Cpu, cpu_caps()),
            None,
            &mut sink,
        )
        .expect("CPU grid units");
        let names = units
            .units
            .values()
            .map(|printed| {
                let function = lowered
                    .validated
                    .program()
                    .functions
                    .iter()
                    .find(|function| function.id == printed.function)
                    .expect("printed kernel has a MIR function");
                radix_mir::kernel_entry_name(function, &lowered.interner)
            })
            .collect();
        (units, names)
    })
    .expect("the package lowers")
}

fn assert_admitted(entries: BTreeSet<String>, expected: &[&str]) {
    assert_eq!(
        entries,
        expected.iter().map(|entry| (*entry).to_owned()).collect()
    );
}

#[test]
#[cfg(feature = "mir-clif")]
fn corpus_i32_arg_reductions_are_admitted_on_cpu_class() {
    let entry = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/reduction-thread/argmax-and-argmin-ties-go-to-the-lowest-coordinate/main.fab");
    let (out, names) = admitted_grid_entries(&entry);
    assert!(out.refused.is_empty(), "{:?}", out.refused);
    assert!(out.not_yet.is_empty(), "{:?}", out.not_yet);
    assert_admitted(
        names,
        &["t_argmax", "t_argmin", "t_argmax_store", "t_argmin_store"],
    );
}

#[test]
#[cfg(feature = "mir-clif")]
fn corpus_optional_grid_results_are_admitted_on_cpu_class() {
    let entry = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../corpus/behavior/reduction-thread/a-returned-argmax-is-an-optional-kernel-result/main.fab",
    );
    let (out, names) = admitted_grid_entries_with(&entry, super::ModuleSink::cpu(Vec::new()));
    assert!(out.refused.is_empty(), "{:?}", out.refused);
    assert!(out.not_yet.is_empty(), "{:?}", out.not_yet);
    assert_admitted(names, &["t_argmax", "t_argmin", "t_max", "t_min"]);
}

#[test]
#[cfg(feature = "mir-clif")]
fn argmax_token_i32_cell_is_admitted_on_cpu_class() {
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, ARGMAX_TOKEN).unwrap();
    let (out, names) = admitted_grid_entries(&entry);
    assert!(out.refused.is_empty(), "{:?}", out.refused);
    assert!(out.not_yet.is_empty(), "{:?}", out.not_yet);
    assert_admitted(names, &["argmax_token"]);
}

#[test]
#[cfg(feature = "mir-clif")]
fn nan_arg_reductions_are_admitted_on_cpu_class() {
    let entry = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/reduction-thread/thread-argmin-and-argmax-skip-nan-while-a-number-participates/main.fab");
    let (out, names) = admitted_grid_entries(&entry);
    assert!(out.refused.is_empty(), "{:?}", out.refused);
    assert!(out.not_yet.is_empty(), "{:?}", out.not_yet);
    assert_admitted(names, &["t_argmax", "t_argmin", "t_argmin_store"]);
}
