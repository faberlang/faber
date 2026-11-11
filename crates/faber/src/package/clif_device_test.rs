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

fn config() -> Config {
    Config::default().with_target(radix::module::codegen::Target::MirFmirBinary)
}

fn entry_for(source: &str) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().expect("temp dir");
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, source).expect("write entry");
    (dir, entry)
}

#[test]
fn reference_kernel_device_unavailability_has_structured_diagnostic_identity() {
    let diagnostic = clif_jit_reference_kernel_device_unavailable();

    assert_eq!(diagnostic.code, Some("PKG001"));
    assert_eq!(
        diagnostic.issue(),
        Some("clif_jit_reference_kernel_device_unavailable")
    );
    for (name, value) in [
        (crate::exit_status::DEVICE_ARG, "reference"),
        ("target", "clif-jit"),
        ("exit_class", "usage"),
    ] {
        assert!(
            diagnostic
                .args
                .contains(&radix::module::diagnostics::DiagnosticArg::new(name, value)),
            "missing diagnostic argument {name}={value}: {diagnostic:?}"
        );
    }
    assert_eq!(
        crate::exit_status::status_for_diagnostic(&diagnostic),
        crate::exit_status::USAGE
    );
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

    // The default route's JIT refuses the host half, and the documented ENGINE001 policy refuses
    // the run before interpreter setup or program effects.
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
                rendering: &FailureRendering {
                    mode: radix::services::DiagnosticMode::Normal,
                    pack: None,
                },
                before_interpreter: &before_interpreter,
                stats_reporter: None,
            },
            false,
            refuse_host,
        )
    });
    let DeviceJitOutcome::Interpreted(Err(diagnostics)) = outcome else {
        panic!("the default route must return the ENGINE001 refusal");
    };
    assert_eq!(diagnostics[0].code.as_deref(), Some("ENGINE001"));
    assert_eq!(diagnostics[0].issue(), Some("refused"));
    assert_eq!(
        prepared, floor,
        "the package is prepared once before refusal, not prepared again by an interpreter retry"
    );
    assert_eq!(
        hook_runs.get(),
        0,
        "interpreter setup must not run when ENGINE001 refuses the host decline"
    );
}
