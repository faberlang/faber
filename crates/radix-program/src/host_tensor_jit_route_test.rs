//! Host-tensor JIT routes carry the empty device route.
//!
//! The package `ClifEngine::Jit` arms (untimed, timed, and the single-file
//! route in `emit_deprecated_io`) must admit dense host tensors against the
//! runtime symbols exactly like their `ClifEngine::Object` siblings and the
//! single-module driver, while kernel dispatch without a device session
//! stays refused by name (`E1765`, `clif-policy`).

use radix_module::codegen::Target;
use radix_module::diagnostics::DiagnosticPhase;
use radix_module::driver::Config;

const HOST_TENSOR_SOURCE: &str = r#"
fn sum_grid(tf32[2, 3] grid) → f32 {
    mut f32 sum ← 0.0
    for from grid at [r, c] let v {
        sum ← sum + v
    }
    return sum
}

main {
    let tf32[2, 3] grid ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] ↦ tf32[2, 3]
    let f32 total ← sum_grid(grid)
    assert total ≡ 21.0 ∷ f32
}
"#;

const KERNEL_SOURCE: &str = r#"
@ public
kernel probe(tf32[3] src, mut tf32[3] dst) → void {
    for from src at [i] thread lane let v { dst[[i]] ← v.exp2() }
}
main {
    let tf32[3] src ← tf32[3] {}
    mut tf32[3] dst ← tf32[3] {}
    probe(src, mut dst)
}
"#;

fn jit_config() -> Config {
    faber_cli::package::register_clif_runtime();
    Config::default()
        .with_target(Target::MirClif)
        .with_clif_engine(radix_module::ClifEngine::Jit(
            radix_module::installed_clif_runtime()
                .expect("linked CLIF runtime must be installed")
                .clone(),
        ))
}

fn assert_kernel_refused(diagnostics: &[radix_module::Diagnostic], route: &str) {
    assert!(
        diagnostics.iter().any(|d| {
            d.phase == DiagnosticPhase::Codegen
                && d.code == Some("E1765")
                && d.args
                    .iter()
                    .any(|a| a.name == "issue" && a.value == "clif-policy")
                && d.args
                    .iter()
                    .any(|a| a.value.contains("shader function `probe`"))
        }),
        "{route}: kernel dispatch without a device session must be refused by name: {diagnostics:?}"
    );
}

#[test]
fn host_tensor_jit_route_admits_host_tensors_and_refuses_kernels() {
    let dir = crate::test_support::test_temp_dir("host-tensor-jit-route");
    let seams = crate::test_support::test_mir_seams();
    let config = jit_config();

    // Host tensors compile on every ClifEngine::Jit route that previously
    // omitted DeviceRoute::default() and declined with
    // `device value (tensor): conversion requires the device bridge`.
    let host_path = dir.join("main.fab");
    std::fs::write(&host_path, HOST_TENSOR_SOURCE).unwrap();

    let untimed =
        super::compile_package_clif(&config, &host_path, &seams);
    assert!(
        matches!(untimed.output, Some(radix_module::Output::ClifJit(_))),
        "untimed package Jit must admit host tensors: {:?}",
        untimed.diagnostics
    );

    let timed = super::compile_package_clif_with_timing(&config, &host_path, &seams, &[])
        .unwrap_or_else(|diagnostics| {
            panic!("timed package Jit must admit host tensors: {diagnostics:?}")
        });
    assert!(
        matches!(timed.output, radix_module::Output::ClifJit(_)),
        "timed package Jit must admit host tensors: {:?}",
        timed.diagnostics
    );

    let single_file =
        super::compile_file_clif(&config, &host_path, &seams, Some(&[]));
    assert!(
        matches!(
            single_file.output,
            Some(radix_module::Output::ClifJit(_))
        ),
        "single-file Jit must admit host tensors: {:?}",
        single_file.diagnostics
    );

    // The empty route admits no kernel dispatch: the shader is still
    // refused by name on both package Jit routes.
    let kernel_path = dir.join("kernel.fab");
    std::fs::write(&kernel_path, KERNEL_SOURCE).unwrap();

    let untimed_kernel =
        super::compile_package_clif(&config, &kernel_path, &seams);
    assert!(
        untimed_kernel.output.is_none(),
        "untimed package Jit must not emit a kernel dispatch"
    );
    assert_kernel_refused(&untimed_kernel.diagnostics, "untimed");

    let timed_kernel =
        super::compile_package_clif_with_timing(&config, &kernel_path, &seams, &[]);
    let timed_kernel_diagnostics = match timed_kernel {
        Ok(_) => panic!("timed package Jit must not emit a kernel dispatch"),
        Err(diagnostics) => diagnostics,
    };
    assert_kernel_refused(&timed_kernel_diagnostics, "timed");
}
