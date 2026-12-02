//! The CLIF package JIT route plans the run's CLI values for a required `@ operand`.

use super::config_with_locale;
use super::mir::faber_mir_seams;
use crate::package::test_support::diagnostic_has_id;
use radix::module::codegen::Target;
use radix::module::diagnostics::DiagnosticId;
use radix::module::{ClifEngine, ClifRuntimeTable, Output};
use radix::program::emit::{compile_package_clif, compile_package_clif_with_arguments};

const CLI_OPERAND_PROGRAM: &str = r#"@ cli { name = "octeti-device" }
@ operand { type = int, binding = n }
main args args {
    let int n ← args.n
    print n
}
"#;

fn package(label: &str) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::Builder::new()
        .prefix(&format!("faber-{label}-"))
        .tempdir()
        .expect("create temp dir");
    std::fs::create_dir_all(dir.path().join("src")).expect("src");
    std::fs::write(dir.path().join("src/main.fab"), CLI_OPERAND_PROGRAM).expect("entry");
    std::fs::write(
        dir.path().join("faber.toml"),
        format!(
            r#"
[package]
name = "{label}"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#
        ),
    )
    .expect("manifest");
    let entry = dir.path().join("src/main.fab");
    (dir, entry)
}

/// A run route supplies the values a required `@ operand` binds. Planning them for the
/// CLIF JIT emitter must produce the executable image instead of the CLI-surface refusal;
/// an empty vector keeps the build/emission refusal.
#[test]
fn clif_package_jit_plans_cli_operands_from_run_arguments() {
    let (_dir, entry) = package("clif-package-cli-operand");
    let (config, _) = config_with_locale(Target::MirClif, &entry, None, None).expect("config");
    let config = config.with_clif_engine(ClifEngine::Jit(ClifRuntimeTable::new(
        faber_rt_clif::runtime_symbols(),
    )));
    let seams = faber_mir_seams();

    let accepted = compile_package_clif_with_arguments(&config, &entry, &seams, &["6".to_owned()]);
    assert!(
        accepted
            .diagnostics
            .iter()
            .all(|diagnostic| !diagnostic.is_error()),
        "unexpected diagnostics: {:?}",
        accepted.diagnostics
    );
    let Some(Output::ClifJit(image)) = accepted.output else {
        panic!("expected a clif JIT image");
    };
    assert!(image.program.has_entry(), "expected an executable entry");

    let refused = compile_package_clif(&config, &entry, &seams);
    assert!(
        refused.output.is_none(),
        "expected no output without arguments"
    );
    assert!(
        refused.diagnostics.iter().any(|diagnostic| {
            diagnostic_has_id(diagnostic, DiagnosticId::PackageMirCliSurfaceUnsupported)
        }),
        "expected the CLI-surface refusal without arguments: {:?}",
        refused.diagnostics
    );
}

/// Exercise the process-owning public JIT route in a child test process so its exit
/// and runtime output are observable without terminating the test harness.
#[cfg(feature = "run")]
#[test]
fn clif_package_jit_runs_cli_operands_on_normal_and_timed_routes() {
    const CHILD: &str = "FABER_CLI_OPERAND_CHILD";
    if let Ok(mode) = std::env::var(CHILD) {
        let entry = std::env::var_os("FABER_CLI_OPERAND_ENTRY").expect("entry");
        let args = if mode == "missing" {
            vec![]
        } else {
            vec!["6".to_owned()]
        };
        let reporter: Option<Box<dyn FnOnce((u64, u64, u64, u64, u64, i32))>> =
            (mode == "timed").then(|| Box::new(|_| eprintln!("timing reported")) as _);
        let analysis = config_with_locale(
            Target::HirTypeScript,
            std::path::Path::new(&entry),
            None,
            None,
        )
        .expect("analysis config");
        super::cmd_run_clif_jit(
            std::path::Path::new(&entry),
            None,
            None,
            super::KernelPolicy::default(),
            Some(analysis),
            radix::program::mir::DeviceSelection::Cpu,
            super::mir::CpuDeviceShape::default(),
            mode == "prepared",
            super::HostRunRouting {
                package: true,
                no_package: false,
            },
            &args,
            reporter,
            radix::services::DiagnosticMode::Normal,
        );
        panic!("JIT command returned without exiting");
    }
    let (_dir, entry) = package("clif-package-cli-run");
    for mode in ["normal", "prepared", "timed", "missing"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "package::package_clif_cli_test::clif_package_jit_runs_cli_operands_on_normal_and_timed_routes", "--nocapture", "--quiet"])
            .env(CHILD, mode)
            .env("FABER_CLI_OPERAND_ENTRY", &entry)
            .output()
            .expect("run child test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        if mode == "missing" {
            assert!(
                !output.status.success(),
                "missing operand was accepted: {stdout} {stderr}"
            );
            // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
            assert!(
                stderr.contains(&format!(
                    "error[{}]",
                    DiagnosticId::PackageMirCliSurfaceUnsupported.code()
                )),
                "unexpected refusal: {stderr}"
            );
        } else {
            assert!(output.status.success(), "{mode}: {stdout} {stderr}");
            assert!(
                stdout.lines().any(|line| line == "6"),
                "{mode}: {stdout} {stderr}"
            );
            if mode == "timed" {
                assert!(stderr.contains("timing reported"), "{stderr}");
            }
        }
    }
}
