//! The flattened class-parameter device ABI on the production device route.
//!
//! A kernel parameter of record class binds each tensor field as its own
//! buffer (read-only for `let`, read-write for a `mut` field under a `mut`
//! parameter), packs scalar and vector fields into uniform bytes, and leaves
//! dead fields unbound at launch. The three corpus bundle cases under
//! `corpus/behavior/device-programs/` — the read-only `QkvWeights` bundle, the
//! `mut` `SlotView` bundle written back through its tensor fields, and the
//! vector-bearing config whose dead fields must not be bound — run here on the
//! CPU device route (the reference) and on physical Metal and CUDA when the
//! hardware is present. Every route must print the case's `+++ text stdout`
//! golden exactly; the goldens are exact f32 arithmetic, so a divergence is a
//! finding, not noise.
//!
//! A device arm without its hardware skips; `FABER_REQUIRE_METAL` /
//! `FABER_REQUIRE_CUDA` turn a missing device into a failure, so a missing
//! device cannot pass for a run.
//!
//! Each case also runs on the fake CUDA driver (`FakeCudaDriver`, no GPU):
//! the CUDA route compiles the case's kernels to PTX and the fake driver reads
//! the real entry signatures back out of that PTX to validate every launch's
//! arguments, and a kernel KIR does not take errors the run — so an `Ok` run
//! there is the whole CUDA compile and dispatch path for the flattened bundle.
//! Only numerics on hardware stays with the physical CUDA arm.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use crate::package::mir::system_device_registry;
use faber_device_runtime::radix_device_core::partition::MemoryBudget;
use faber_device_runtime::radix_device_core::registry::DeviceSelection;
use faber_device_runtime::radix_device_core::session::DeviceSession;
use std::path::{Path, PathBuf};

fn bundle_case(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/device-programs")
        .join(name)
        .join("main.fab")
}

/// Whether the named device opens; with `FABER_REQUIRE_<DEVICE>` set, a
/// missing device is a failure instead of a skip.
fn have_device(spelling: &str) -> bool {
    let mut registry = system_device_registry();
    let open = DeviceSession::open(
        &mut registry,
        DeviceSelection::from_spelling(spelling).expect("device spelling"),
        MemoryBudget::new(1 << 30),
    )
    .is_ok();
    let requirement = format!("FABER_REQUIRE_{}", spelling.to_uppercase());
    assert!(
        open || std::env::var_os(&requirement).is_none(),
        "{requirement} is set but no {spelling} device was enumerated"
    );
    open
}

#[test]
fn monolithic_decoder_backward_cpu() {
    let case = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/radix-module/src/mir/monolithic_decoder_backward.fab");
    let run = run_package(request(&case, ClifTestTarget::Cpu, &[]));
    assert_ne!(
        run.exit_status, 0,
        "the original product glyph should be rejected"
    );
    let diagnostics = &run.pre_exec_diagnostics;
    let retired = diagnostics
        .iter()
        .filter(|d| {
            d.code.as_deref() == Some("E0396")
                && d.diagnostic_id
                    == Some(radix::module::diagnostics::DiagnosticId::DotGlyphRetired)
                && d.args
                    .iter()
                    .any(|(name, value)| name == "glyph" && value == "·")
                && d.args
                    .iter()
                    .any(|(name, value)| name == "replacement" && value == "⋅")
        })
        .count();
    eprintln!("CPU device route: E0396:dot_glyph_retired glyph=· replacement=⋅ count={retired}");
    assert_eq!(retired, 15, "diagnostics: {diagnostics:?}");
}

/// Preserve the historical fixture while exercising current product and RMS spellings.
fn monolithic_decoder_backward_current_case() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/radix-module/src/mir/monolithic_decoder_backward_current.fab")
}

/// The CPU device route refuses the current-syntax fixture at CPU KIR emission
/// (the windowed-output matmul kernels are refused with typed `E0478`
/// `DeviceUnsupported` / `kir_only` diagnostics).
///
/// Rule 4: assert the diagnostic identity (code, diagnostic_id, phase,
/// structured args), never message text.
#[test]
fn monolithic_decoder_backward_cpu_current_syntax() {
    let case = monolithic_decoder_backward_current_case();
    let run = run_package(request(&case, ClifTestTarget::Cpu, &[]));
    assert_ne!(
        run.exit_status, 0,
        "the current-syntax monolithic backward kernel is not expected to run yet: {:?}",
        run.stdout_lines
    );
    let diagnostics = &run.pre_exec_diagnostics;
    assert_eq!(diagnostics.len(), 2, "diagnostics: {diagnostics:#?}");
    for (diagnostic, kernel) in diagnostics
        .iter()
        .zip(["mini_layer", "mini_layer_backward"])
    {
        assert_eq!(diagnostic.code.as_deref(), Some("E0478"));
        assert_eq!(
            diagnostic.diagnostic_id,
            Some(radix::module::diagnostics::DiagnosticId::DeviceUnsupported)
        );
        assert_eq!(
            diagnostic.phase,
            radix::module::diagnostics::DiagnosticPhase::Tool
        );
        assert!(
            diagnostic
                .args
                .iter()
                .any(|(name, value)| name == "code" && value == "E_DEVICE_UNSUPPORTED"),
            "diagnostic: {diagnostic:#?}"
        );
        assert!(
            diagnostic
                .args
                .iter()
                .any(|(name, value)| name == "refusal" && value == "kir_only"),
            "diagnostic: {diagnostic:#?}"
        );
        assert!(
            diagnostic
                .args
                .iter()
                .any(|(name, value)| name == "kernel" && value == kernel),
            "diagnostic: {diagnostic:#?}"
        );
    }
    eprintln!(
        "CPU device route current-syntax outcome: {}",
        diagnostics
            .iter()
            .map(|d| d.rendered.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// `Ok(stdout)` or the rendered diagnostics of a failed run. Every route goes
/// through the production CLIF JIT device session (`faber run --device ...`).
fn run_on(device: &str, case: &Path) -> Result<Vec<String>, String> {
    let target = match device {
        "cpu" => ClifTestTarget::Cpu,
        "metal" => ClifTestTarget::Metal,
        "cuda" => ClifTestTarget::Cuda,
        other => panic!("unexpected device spelling: {other}"),
    };
    run_package(request(case, target, &[])).into_stdout_or_err()
}

/// The case on the fake-CUDA route: the run must complete, which on CUDA
/// means every kernel was admitted by KIR (a kernel KIR does not take errors
/// the run), its PTX compiled, and every launch's arguments validated against
/// the entry signatures the fake driver read from that PTX.
fn run_on_fake_cuda(case: &Path) -> Result<Vec<String>, String> {
    run_package(request(case, ClifTestTarget::FakeCuda, &[])).into_stdout_or_err()
}

/// The case's `+++ text stdout` golden, as the runner should print it (a later
/// section ends it; trailing blank lines are dropped).
fn golden(case: &Path) -> Vec<String> {
    let source = std::fs::read_to_string(case).expect("case source");
    let (_, expected) = source
        .split_once("+++ text stdout\n")
        .expect("the case carries a +++ text stdout golden");
    let mut lines: Vec<String> = Vec::new();
    for line in expected.lines() {
        if line.starts_with("+++") {
            break;
        }
        lines.push(line.to_owned());
    }
    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines
}

/// One bundle case on every route: the CPU device route must print the case's
/// golden, and Metal and CUDA, when the hardware is present, must print
/// exactly what the CPU route printed.
fn assert_bundle_case(name: &str) {
    let case = bundle_case(name);
    let expected = golden(&case);
    let cpu = run_on("cpu", &case).unwrap_or_else(|e| panic!("{name} on cpu: {e}"));
    assert_eq!(cpu, expected, "{name}: cpu device route vs the case golden");
    for device in ["metal", "cuda"] {
        if !have_device(device) {
            eprintln!("no {device} device: {name} skipped on {device}");
            continue;
        }
        let stdout = run_on(device, &case).unwrap_or_else(|e| panic!("{name} on {device}: {e}"));
        assert_eq!(stdout, cpu, "{name}: {device} vs the cpu device route");
    }
}

#[test]
fn qkv_weights_read_only_tensor_bundle_flattens_on_every_route() {
    assert_bundle_case("class-qkv-weights-tensor-bundle-flattens-across-launch");
}

#[test]
fn mut_slot_view_write_back_bundle_flattens_on_every_route() {
    assert_bundle_case("mut-class-slot-view-writes-back-tensor-fields");
}

#[test]
fn vector_config_bundle_packs_and_strips_dead_fields_on_every_route() {
    assert_bundle_case("class-vector-config-packs-and-strips-dead-fields");
}

/// The CUDA compile and dispatch path, no hardware: the fake driver's run
/// must complete (`Ok`), whatever the uncomputed copied-back bytes print.
#[test]
fn qkv_weights_read_only_tensor_bundle_admits_on_the_fake_cuda_route() {
    let case = bundle_case("class-qkv-weights-tensor-bundle-flattens-across-launch");
    run_on_fake_cuda(&case).unwrap_or_else(|e| panic!("qkv bundle on fake cuda: {e}"));
}

#[test]
fn mut_slot_view_write_back_bundle_admits_on_the_fake_cuda_route() {
    let case = bundle_case("mut-class-slot-view-writes-back-tensor-fields");
    run_on_fake_cuda(&case).unwrap_or_else(|e| panic!("slot view bundle on fake cuda: {e}"));
}

#[test]
fn vector_config_bundle_admits_on_the_fake_cuda_route() {
    let case = bundle_case("class-vector-config-packs-and-strips-dead-fields");
    run_on_fake_cuda(&case).unwrap_or_else(|e| panic!("vector config bundle on fake cuda: {e}"));
}
