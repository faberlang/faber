//! Physical-Metal evidence for the forward and generated backward unit sequences.
//!
//! The small acceptance package has a multi-unit forward and generated
//! companion. Both are compared with the sequential reference route; the
//! test skips only when the host has no Metal device.

use crate::package::clif_device::test_support::{
    ClifTestTarget, request, run_cpu_oracle, run_package,
};
use crate::package::device::{DeviceImageBackend, device_image_for_lowered};
use crate::package::mir::{faber_mir_seams, system_device_registry};
use faber_device_runtime::radix_device_core::error::E_DEVICE_NONE_ADMITTED;
use faber_device_runtime::radix_device_core::partition::MemoryBudget;
use faber_device_runtime::radix_device_core::registry::DeviceSelection;
use faber_device_runtime::radix_device_core::session::DeviceSession;
use radix::module::codegen::Target;
use radix::module::driver::Config;
use radix_mir_values::BufferHost;
use std::path::{Path, PathBuf};

fn package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/training-adjoint")
}

fn run_on_reference(input: &Path) -> Vec<String> {
    run_cpu_oracle(input, &[])
}

fn assert_forward_and_backward_unit_sequences(input: &Path) {
    let config = Config::default().with_target(Target::MirClif);
    let mut host = BufferHost::with_argumenta(Vec::new());
    radix::program::mir::with_interpreted_bound_package_mir(
        &config,
        input,
        &mut host,
        &faber_mir_seams(),
        |lowered, validated, _exit_code, _host| {
            let (image, omitted, _timing) =
                device_image_for_lowered(lowered, DeviceImageBackend::Metal, None)?;
            assert!(omitted.is_empty(), "omitted device kernels: {omitted:?}");

            let forward = validated
                .program()
                .functions
                .iter()
                .find(|function| {
                    function
                        .name
                        .is_some_and(|name| lowered.interner.resolve(name) == "loss")
                })
                .expect("loss forward function");
            let forward_units = image
                .kernels
                .iter()
                .filter(|(function, _)| *function == forward.id)
                .count();
            assert!(
                forward_units > 1,
                "forward should be an ordered multi-unit sequence, got {forward_units}"
            );

            assert_eq!(image.backward.len(), 1, "one generated backward companion");
            let backward = *image.backward.iter().next().expect("backward companion");
            let backward_units = image
                .kernels
                .iter()
                .filter(|(function, _)| *function == backward)
                .count();
            assert!(
                backward_units > 1,
                "generated backward should be an ordered multi-unit sequence, got {backward_units}"
            );
            Ok(())
        },
    )
    .unwrap_or_else(|diagnostics| panic!("device image construction failed: {diagnostics:?}"));
}

fn metal_available() -> bool {
    let mut registry = system_device_registry();
    match DeviceSession::open(
        &mut registry,
        DeviceSelection::from_spelling("metal").expect("Metal selection spelling"),
        MemoryBudget::new(1 << 30),
    ) {
        Ok(session) => {
            drop(session);
            true
        }
        Err(error) if error.code == E_DEVICE_NONE_ADMITTED => {
            eprintln!("no Metal device: skipped ({error})");
            false
        }
        Err(error) => panic!("failed to open Metal device session: {error}"),
    }
}

fn run_on_metal(input: &Path) -> Vec<String> {
    run_package(request(input, ClifTestTarget::Metal, &[]))
        .into_stdout_or_err()
        .unwrap_or_else(|err| panic!("Metal run failed: {err}"))
}

fn assert_close(got: &[String], expected: &[String], source: &str) {
    assert_eq!(got.len(), expected.len(), "{source}: output line count");
    for (index, (got, expected)) in got.iter().zip(expected).enumerate() {
        let got: f64 = got
            .parse()
            .unwrap_or_else(|_| panic!("{source}: line {index} is not numeric: {got:?}"));
        let expected: f64 = expected
            .parse()
            .unwrap_or_else(|_| panic!("{source}: line {index} is not numeric: {expected:?}"));
        assert!(
            (got - expected).abs()
                <= radix_kir::KERNEL_ATOL + radix_kir::KERNEL_RTOL * expected.abs(),
            "{source}: line {index}: {got} differs from reference {expected}"
        );
    }
}

#[test]
fn forward_and_generated_backward_sequences_match_reference_on_metal() {
    let input = package();
    let reference = run_on_reference(&input);
    assert_eq!(reference, ["27.5", "0.625", "0.5", "0.0625"]);
    assert_forward_and_backward_unit_sequences(&input);

    if !metal_available() {
        return;
    }
    let metal = run_on_metal(&input);
    assert_close(&metal, &reference, "Metal training adjoint");
}

#[test]
fn fused_local_softmax_and_unused_tensor_parameter_match_reference_on_metal() {
    if !metal_available() {
        return;
    }
    let input =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/kernel-fused-softmax");
    let reference = run_on_reference(&input);
    assert_eq!(reference, ["0.00073752046", "0.00053968834", "768.0"]);
    assert_close(&run_on_metal(&input), &reference, "fused local softmax");

    // Keep m in the source ABI, but remove it from the recipe's resource row.
    let source = include_str!("../../../../corpus/product/kernel-fused-softmax/src/main.fab")
        .replace(
            "let _ w ← s * 0.125 + m\n    p ⇇ w.softmax()",
            "p ⇇ s.softmax()",
        );
    let root = tempfile::tempdir().expect("unused parameter fixture");
    let entry = root.path().join("main.fab");
    std::fs::write(&entry, source).expect("write unused parameter fixture");
    let reference = run_on_reference(&entry);
    assert_eq!(reference[2], "768.0");
    assert_close(&run_on_metal(&entry), &reference, "unused tensor parameter");
}
