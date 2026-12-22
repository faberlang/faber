//! Device-form tensor views and conversions are not KIR operations. These source-level probes
//! keep the refusal at the CPU device boundary, distinct from host typechecking/runtime support.
//! Their failures precede KIR dispatch, so they do not assert the separate `refusal=kir_only`
//! identity: no such dispatch refusal exists until the source/decomposition boundary changes.

use super::*;
use radix::module::codegen::Target;
use radix::module::driver::Config;
use std::path::PathBuf;

struct Probe {
    _dir: crate::package::test_support::TestDir,
    entry: PathBuf,
}

fn probe(name: &str, source: &str) -> Probe {
    let dir = crate::package::test_support::test_temp_dir(name);
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, source).expect("write source");
    Probe { _dir: dir, entry }
}

#[derive(Debug)]
enum CpuProbeOutcome {
    Compile(radix::module::diagnostics::Diagnostic),
    Admission(radix::module::diagnostics::Diagnostic),
    Dispatch(RunnerError),
}

fn cpu_probe_outcome(name: &str, source: &str) -> CpuProbeOutcome {
    use crate::package::mir::{cpu_proba, with_lowered_package_mir};
    use std::num::NonZeroU32;

    let probe = probe(name, source);
    let config = Config::default().with_target(Target::MirClif);
    match with_lowered_package_mir(&config, &probe.entry, |lowered| {
        let hook = match cpu_proba::open_case_dispatcher(&probe.entry, lowered, NonZeroU32::new(1))
        {
            Ok(hook) => hook,
            Err(mut diagnostics) => return Err(diagnostics.remove(0)),
        };
        let function = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| {
                function
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "probe")
            })
            .expect("probe kernel")
            .id;
        let values = [1.0, 2.0, 3.0, 4.0].into_iter().map(Value::Float).collect();
        let tensor = TensorValue::try_contiguous(values, vec![4]).expect("tensor");
        let mut args = [Value::Tensor(Rc::new(RefCell::new(tensor)))];
        Ok(hook
            .borrow_mut()
            .dispatch(function, &mut args, Span::default())
            .expect_err("CPU dispatcher refuses the unsupported kernel"))
    }) {
        Err(mut diagnostics) => CpuProbeOutcome::Compile(diagnostics.remove(0)),
        Ok(Err(diagnostic)) => CpuProbeOutcome::Admission(diagnostic),
        Ok(Ok(error)) => CpuProbeOutcome::Dispatch(error),
    }
}

fn assert_plan_refusal(outcome: CpuProbeOutcome, reason: &str) {
    let CpuProbeOutcome::Admission(diagnostic) = outcome else {
        match outcome {
            CpuProbeOutcome::Compile(diagnostic) => {
                panic!("expected device-plan refusal, got compile refusal: {diagnostic:?}")
            }
            CpuProbeOutcome::Dispatch(error) => {
                panic!("expected device-plan refusal, got dispatch result: {error:?}")
            }
            CpuProbeOutcome::Admission(_) => unreachable!(),
        }
    };
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(radix::module::diagnostics::DiagnosticId::DeviceUnsupported)
    );
    let arg = |name: &str| {
        diagnostic
            .args
            .iter()
            .find(|arg| arg.name == name)
            .map(|arg| arg.value.as_str())
    };
    assert_eq!(arg("code"), Some("E_DEVICE_UNSUPPORTED"));
    assert_eq!(arg("kernel"), Some("probe"));
    assert!(
        arg("detail").is_some_and(|detail| detail.contains(reason)),
        "device refusal should retain the named lowering reason: {diagnostic:?}"
    );
}

fn assert_kernel_compile_refusal(
    outcome: CpuProbeOutcome,
    expected: radix::module::diagnostics::DiagnosticId,
) {
    let CpuProbeOutcome::Compile(diagnostic) = outcome else {
        match outcome {
            CpuProbeOutcome::Admission(diagnostic) => {
                panic!("expected kernel compile refusal, got device refusal: {diagnostic:?}")
            }
            CpuProbeOutcome::Dispatch(error) => {
                panic!("expected kernel compile refusal, got dispatch result: {error:?}")
            }
            CpuProbeOutcome::Compile(_) => unreachable!(),
        }
    };
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(expected),
        "source-phase refusal must carry its typed diagnostic identity: {diagnostic:?}"
    );
}

fn kernel_source(body: &str, output_type: &str) -> String {
    format!(
        r#"@ kernel
@ public
fn probe(tf32[4] x) → {output_type} {{
{body}
}}

main {{
    let tf32[4] x ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    let {output_type} y ← probe(x)
    print y
}}
"#
    )
}

#[test]
fn tensor_slice_method_view_is_refused_at_device_planning() {
    assert_plan_refusal(
        cpu_probe_outcome(
            "tensor-sectio-device-refusal",
            &kernel_source("    return x.slice(1, 3)", "tf32[2]"),
        ),
        "device program constructor: kernel 0 decomposition failed: collection op TensorSlice has no kernel plan (no recipe and not an elementwise transform)",
    );
}

#[test]
fn tensor_bracket_slice_view_is_refused_before_device_lowering() {
    assert_kernel_compile_refusal(
        cpu_probe_outcome(
            "tensor-bracket-slice-device-refusal",
            &kernel_source("    return x[1 ‥ 3]", "tf32[2]"),
        ),
        radix::module::diagnostics::DiagnosticId::UnsupportedMirLoweringKernelTensorSliceValue,
    );
}

#[test]
fn tensor_reshape_is_refused_at_device_planning() {
    assert_plan_refusal(
        cpu_probe_outcome(
            "tensor-forma-device-refusal",
            &kernel_source("    return x.reshape([2, 2])", "tf32[2, 2]"),
        ),
        "device program constructor: kernel 0 decomposition failed: collection op TensorReshape has no kernel plan (no recipe and not an elementwise transform)",
    );
}

#[test]
fn tensor_flatten_is_refused_at_device_planning() {
    assert_plan_refusal(
        cpu_probe_outcome(
            "tensor-planata-device-refusal",
            &kernel_source("    return x.flatten()[0]", "f32"),
        ),
        "device program constructor: kernel 0 decomposition failed: collection op TensorFlatten has no kernel plan (no recipe and not an elementwise transform)",
    );
}

#[test]
fn tensor_materialize_is_refused_at_device_planning() {
    assert_plan_refusal(
        cpu_probe_outcome(
            "tensor-materialize-device-refusal",
            &kernel_source("    return x.materialize()", "tf32[4]"),
        ),
        "device program constructor: kernel 0 decomposition failed: collection op TensorMaterialize has no kernel plan (no recipe and not an elementwise transform)",
    );
}

#[test]
fn tensor_construction_cannot_be_named_inside_a_kernel() {
    assert_kernel_compile_refusal(
        cpu_probe_outcome(
            "tensor-creata-device-refusal",
            r#"@ kernel
@ public
fn probe(tf32[4] x) → tf32[4] {
    return tensor.creata<tf32[4]>(0.0)
}

main {
    let tf32[4] x ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    let tf32[4] y ← probe(x)
    print y
}
"#,
        ),
        radix::module::diagnostics::DiagnosticId::NameNotValue,
    );
}

const BYTE_TO_DEVICE: &str = r#"@ public
kernel add<size N>(tensor<f32, [N]> a, tensor<f32, [N]> b, mut tensor<f32, [N]> o) → void {
    o ⇇ a + b
}

@ cli { name = "octeti-device" }
@ operand { type = int, binding = n }
main args args {
    let signed n ← args.n
    let size N ← n
    let list<b8> raw ← |00 00 80 3f 00 00 00 40 00 00 40 40 00 00 80 40 00 00 a0 40 00 00 c0 40|
    let tensor<f32, [size N]> decoded ← raw ↦ tensor<f32, [size N]> via le
    let tensor<f32, [size N]> zeros ← tf32[size N] {}
    mut tensor<f32, [size N]> output ← tf32[size N] {}
    add(decoded, zeros, mut output)
    for range 0 ‥ n let i {
        print output[[i]]
    }
}
"#;

const BYTE_ORACLE: [&str; 6] = ["1.0", "2.0", "3.0", "4.0", "5.0", "6.0"];

#[test]
fn runtime_byte_data_to_tensor_feeds_the_runtime_elementwise_cpu_kernel() {
    use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};

    let probe = probe("octeti-runtime-device-cpu", BYTE_TO_DEVICE);
    let run = run_package(request(&probe.entry, ClifTestTarget::Cpu, &["6"]));
    assert!(
        run.receipt
            .as_deref()
            .is_some_and(|r| r.starts_with("device: selected backend `cpu`")),
        "{:?}",
        run.receipt
    );
    let stdout = run
        .into_stdout_or_err()
        .unwrap_or_else(|err| panic!("CPU device run failed: {err}"));
    assert_eq!(stdout, BYTE_ORACLE);
}

#[cfg(target_os = "macos")]
#[test]
fn runtime_byte_data_to_tensor_feeds_the_runtime_elementwise_metal_kernel() {
    use super::lane_copy_hw_test::run_on_metal;

    let probe = probe("octeti-runtime-device-metal", BYTE_TO_DEVICE);
    let Some((stdout, _)) = run_on_metal(&probe.entry, &["6"]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(stdout, BYTE_ORACLE);
}
