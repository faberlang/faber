//! The default engine's kernel route prepares a package once, even when the JIT refuses the host
//! half and the interpreter takes the run over.
//!
//! Preparation is counted through the product's library-cache seam, the same one the device-route
//! tests use. The JIT refusal is forced through the emission seam, so this test pins the route's
//! handling of a declined host half and not which programs the JIT currently declines.

use std::cell::Cell;

use radix::module::driver::Config;
use radix_mir_runner::BufferHost;

use super::*;
use crate::package::LIBRARY_CACHE_BUILDS;
use crate::package::mir::run_package_on_cpu_device_session;

/// A kernel program that checks its own result: it completes only if the kernel ran and the host
/// half read its output, and it aborts on a wrong value, so no output needs capturing.
const PROGRAM: &str = r#"@ public
kernel scale_into(tf32[4] input, f32 factor, mut tf32[4] output) → void {
    output ⇇ input * factor
}

fn checksum(tf32[4] values) → f32 {
    let f32 zero ← 0.0
    mut f32 total ← 0.0
    for range 0 ‥ 4 let i {
        total ← total + values[[i]] coalesce zero * ((i + 1) ↦ f32)
    }
    return total
}

main {
    let list<f32> data ← [1.0, 2.0, 4.0, 8.0]
    let tf32[4] input ← data ↦ tensor<f32, [4]>
    mut tf32[4] output ← tf32[4] {}
    scale_into(input, 2.0, mut output)
    assert checksum(output) ≅ 98.0
}
"#;

/// Before the extent lowering, strict device runs reported:
/// `error[ENGINE001:refused]: refusing to run on the MIR interpreter (strict engine mode): clif-jit declined the host half of this kernel program: runtime call TensorShapeSize(TensorAxis; gaps: runtime call TensorShapeSize(TensorAxis`
const ALLOCATING_GENERIC: &str = r#"@ kernel
@ public
fn fill<size N>(tensor<f32, [N]> dom, mut tensor<f32, [N]> out) → void {
    for from dom at [i] thread lane let e {
        out[[i]] ← 1.0
    }
}

fn scratch<size N>(tensor<f32, [N]> like) → tensor<f32, [N]> {
    let tensor<f32, [N]> t ← tf32[N] {}
    return t
}

main {
    let tensor<f32, [4]> a ← tf32[4] {}
    mut tensor<f32, [4]> b ← scratch(a)
    fill(a, mut b)
    print b[[0]]
}
"#;

/// Before projected mutable write-back, strict device runs reported:
/// `error[ENGINE001:refused]: refusing to run on the MIR interpreter (strict engine mode): clif-jit declined the host half of this kernel program: place projection Some(Field(Symbol(23))) in a slot; gaps: place projection Some(Field(Symbol(23))) in a slot`
const MUTABLE_FIELD_ARGUMENT: &str = r#"@ kernel
@ public
fn fill<size N>(tensor<f32, [N]> dom, mut tensor<f32, [N]> out) → void {
    for from dom at [i] thread lane let e {
        out[[i]] ← 1.0
    }
}

class Scratch {
    mut tensor<f32, [4]> a
}

fn run<size N>(Scratch s, tensor<f32, [N]> dom) → f32 {
    return s.a[[0]]
}

main {
    let tensor<f32, [4]> d ← tf32[4] {}
    mut tensor<f32, [4]> own ← tf32[4] {}
    mut Scratch s ← Scratch { a = own }
    fill(d, mut s.a)
    print run(s, d)
}
"#;

fn emit_then_intercept(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    runtime: &[(&str, *const u8)],
    device: &radix_mir_clif::capability::DeviceRoute,
) -> Result<radix_mir_clif::JitProgram, radix_mir_clif::ClifError> {
    radix_mir_clif::emit_jit_with_device(validated, interner, runtime, device)?;
    Err(radix_mir_clif::ClifError {
        message: "test intercepted the successfully emitted image".to_owned(),
        category: "test".to_owned(),
        shape: "test interception".to_owned(),
        detail: "test interception".to_owned(),
    })
}

fn assert_host_image_emits(source: &str) {
    let (_dir, entry) = entry_for(source);
    let outcome = run_clif_jit_on_device_with(
        &config(),
        &entry,
        &[],
        DeviceSelection::Cpu,
        CpuDeviceShape::default(),
        Route::Explicit,
        emit_then_intercept,
    );
    let DeviceJitOutcome::Refused(diagnostics) = outcome else {
        panic!("successful emission is intercepted before the entry runs");
    };
    assert!(
        diagnostics
            .iter()
            .any(|diagnostic| diagnostic.message.contains("test intercepted")),
        "the emitter accepted the program before the deliberate interception: {diagnostics:?}"
    );
}

#[test]
fn a_size_generic_allocating_host_helper_emits_with_runtime_extent() {
    assert_host_image_emits(ALLOCATING_GENERIC);
}

#[test]
fn a_mutable_field_place_is_accepted_as_a_kernel_call_argument() {
    assert_host_image_emits(MUTABLE_FIELD_ARGUMENT);
}

fn config() -> Config {
    Config::default().with_target(radix::module::codegen::Target::MirFmirBinary)
}

fn entry_for(source: &str) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().expect("temp dir");
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, source).expect("write entry");
    (dir, entry)
}

/// Library-cache builds made by `work` on this thread: one per package preparation.
fn preparations<R>(work: impl FnOnce() -> R) -> (R, usize) {
    LIBRARY_CACHE_BUILDS.with(|builds| builds.set(0));
    let result = work();
    (result, LIBRARY_CACHE_BUILDS.with(Cell::get))
}

/// A host-half emission that refuses, as a JIT that declines the program would.
fn refuse_host(
    _validated: &radix_mir::ValidatedMir<'_>,
    _interner: &radix::module::lexer::Interner,
    _runtime: &[(&str, *const u8)],
    _device: &radix_mir_clif::capability::DeviceRoute,
) -> Result<radix_mir_clif::JitProgram, radix_mir_clif::ClifError> {
    Err(radix_mir_clif::ClifError {
        message: "forced refusal".to_owned(),
        category: "test".to_owned(),
        shape: "forced refusal".to_owned(),
        detail: "forced refusal".to_owned(),
    })
}

#[test]
fn a_host_declined_kernel_package_is_prepared_exactly_once() {
    let (_dir, entry) = entry_for(PROGRAM);

    // The interpreted device route prepares once: that is the cost floor.
    let (interpreted, floor) = preparations(|| {
        run_package_on_cpu_device_session(
            &config(),
            &entry,
            CpuDeviceShape::default(),
            &mut BufferHost::default(),
            false,
        )
    });
    assert!(
        matches!(interpreted, Ok(Some(_))),
        "the program completes on the interpreter: {interpreted:?}"
    );
    assert!(floor > 0, "the seam must observe a preparation");

    // The default route's JIT refuses the host half, so the interpreter takes the run over.
    let hook_runs = Cell::new(0);
    let before_interpreter = || hook_runs.set(hook_runs.get() + 1);
    let (outcome, prepared) = preparations(|| {
        run_clif_jit_on_device_with(
            &config(),
            &entry,
            &[],
            DeviceSelection::Cpu,
            CpuDeviceShape::default(),
            Route::Default {
                debug_note: false,
                before_interpreter: &before_interpreter,
            },
            refuse_host,
        )
    });
    assert!(
        matches!(outcome, DeviceJitOutcome::Interpreted(Ok(()))),
        "the refused host half runs to completion on the interpreter"
    );
    assert_eq!(
        prepared, floor,
        "the package is prepared once, not once for the JIT attempt and again to interpret it"
    );
    assert_eq!(
        hook_runs.get(),
        1,
        "the interpreter's setup runs once, when it takes over"
    );
}
