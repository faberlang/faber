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
    let signed n ← args.n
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
/// an empty vector reports a CLI argument error.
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
            diagnostic_has_id(diagnostic, DiagnosticId::PackageBuildFailed)
                && diagnostic.issue() == Some("cli_argument_error")
        }),
        "expected a CLI argument error without arguments: {:?}",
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
            assert_eq!(output.status.code(), Some(64), "{stdout} {stderr}");
            // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
            assert!(stderr.contains("missing operand 'n'"), "{stderr}");
            assert!(stderr.contains("Usage: octeti-device"), "{stderr}");
            // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
            assert!(!stderr.contains("error["), "{stderr}");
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

/// A lone `.fab` file that imports a `norma:` library must reach its trap on the default
/// clif JIT routing: `HostRunRouting::default()` sends it through the package lane, whose
/// emitter links the library's console body, so the `console.out ⇇` sink write executes and
/// the program exits at its pinned trap status instead of refusing `missing-abi-fact` on the
/// single-file route. The two fixtures mirror the migrated corpus pins: the map-missing-key
/// trap exits 70 (`error[ERR025]`) and the uncaught text→int conversion exits 65
/// (`error[ERR016]`). Each run also writes `before` before the trap, so the assertion covers
/// the runtime link, not only compile acceptance. The `single` mode pins the neighbouring
/// refusal: forced onto the single-file route the same map fixture stays a compile refusal
/// (exit 65, nothing written) instead of reaching the trap.
#[cfg(feature = "run")]
#[test]
fn clif_package_jit_links_norma_console_trap_exits_from_default_routing() {
    const CHILD: &str = "FABER_NORMA_CONSOLE_TRAP_CHILD";
    const MAP_PROGRAM: &str = r#"import from "norma:console"

main {
    mut map<string, int> m ← empty
    console.out ⇇ "§\n"("before")
    console.out ⇇ "§\n"(m["missing"])
}
"#;
    const CONVERSION_PROGRAM: &str = r#"import from "norma:console"

main {
    let string text ← "abc"
    console.out ⇇ "§\n"("before")
    let signed n ← text ↦ signed
    console.out ⇇ "§\n"(n)
}
"#;
    if let Ok(mode) = std::env::var(CHILD) {
        let source = if mode == "conversion" {
            CONVERSION_PROGRAM
        } else {
            MAP_PROGRAM
        };
        let dir = tempfile::Builder::new()
            .prefix("faber-norma-console-trap-")
            .tempdir()
            .expect("temp dir");
        let entry = dir.path().join("main.fab");
        std::fs::write(&entry, source).expect("write fixture");
        let analysis =
            config_with_locale(Target::HirTypeScript, &entry, None, None).expect("analysis config");
        super::cmd_run_clif_jit(
            &entry,
            None,
            None,
            super::KernelPolicy::default(),
            Some(analysis),
            radix::program::mir::DeviceSelection::Cpu,
            super::mir::CpuDeviceShape::default(),
            false,
            // The default routing (both false) is what exercises the widening; the
            // `single` mode pins the route the widening replaced.
            if mode == "single" {
                super::HostRunRouting {
                    package: false,
                    no_package: true,
                }
            } else {
                super::HostRunRouting::default()
            },
            &[],
            None,
            radix::services::DiagnosticMode::Normal,
        );
        panic!("JIT command returned without trapping");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "package::package_clif_cli_test::clif_package_jit_links_norma_console_trap_exits_from_default_routing", "--nocapture", "--quiet"])
        .env(CHILD, "single")
        .output()
        .expect("run child test");
    let single = String::from_utf8_lossy(&output.stderr).into_owned();
    // Forced onto the single-file route the same fixture stays a compile refusal (exit 65,
    // no trap, no output), so the trap exits below come from the package lane's link.
    assert_eq!(output.status.code(), Some(65), "single: {single}");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
    assert!(single.contains("error["), "single: {single}");
    assert!(!single.contains("error[ERR025]"), "single: {single}");
    assert!(
        !String::from_utf8_lossy(&output.stdout)
            .lines()
            .any(|line| line == "before"),
        "single: {single}"
    );
    for (mode, exit, trap_line) in [
        ("map", Some(70), "error[ERR025]: map missing key"),
        (
            "conversion",
            Some(65),
            "error[ERR016]: text to integer conversion failed",
        ),
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "package::package_clif_cli_test::clif_package_jit_links_norma_console_trap_exits_from_default_routing", "--nocapture", "--quiet"])
            .env(CHILD, mode)
            .output()
            .expect("run child test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), exit, "{mode}: {stdout} {stderr}");
        assert!(
            stdout.lines().any(|line| line == "before"),
            "{mode}: runtime-linked console write missing: {stdout} {stderr}"
        );
        assert!(stderr.contains(trap_line), "{mode}: {stdout} {stderr}");
    }
}

/// The default clif JIT routing renders the package lane's retained analysis warnings after a
/// clean exit: `console.out "hi"` is a sink value and a bare string, two statements that
/// write nothing, so the accepted compile must still print W0066 on stderr while the sink and
/// `console.print` writes produce the program's stdout. Mirrors the corpus pin
/// `behavior/deprecated-io/console-out-discarded` through the process-owning run command.
#[cfg(feature = "run")]
#[test]
fn clif_package_jit_renders_discarded_console_out_warning_on_default_routing() {
    const CHILD: &str = "FABER_DISCARDED_CONSOLE_OUT_CHILD";
    const PROGRAM: &str = r#"+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    console.out "hi"
    console.out ⇇ "sink\n"
    console.print("print")
}
"#;
    if let Ok(_mode) = std::env::var(CHILD) {
        let dir = tempfile::Builder::new()
            .prefix("faber-discarded-console-out-")
            .tempdir()
            .expect("temp dir");
        let entry = dir.path().join("main.fab");
        std::fs::write(&entry, PROGRAM).expect("write fixture");
        let analysis =
            config_with_locale(Target::HirTypeScript, &entry, None, None).expect("analysis config");
        super::cmd_run_clif_jit(
            &entry,
            None,
            None,
            super::KernelPolicy::default(),
            Some(analysis),
            radix::program::mir::DeviceSelection::Cpu,
            super::mir::CpuDeviceShape::default(),
            false,
            super::HostRunRouting::default(),
            &[],
            None,
            radix::services::DiagnosticMode::Normal,
        );
        panic!("JIT command returned without exiting");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "package::package_clif_cli_test::clif_package_jit_renders_discarded_console_out_warning_on_default_routing", "--nocapture", "--quiet"])
        .env(CHILD, "run")
        .output()
        .expect("run child test");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "run: {stdout} {stderr}");
    // The child test harness prints its own `running 1 test` banner before the program's
    // writes; the program's stdout is exactly the sink and print lines.
    assert!(
        stdout.lines().any(|line| line == "sink"),
        "run: sink write missing: {stdout} {stderr}"
    );
    assert!(
        stdout.lines().any(|line| line == "print"),
        "run: print write missing: {stdout} {stderr}"
    );
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
    assert!(
        stderr.contains(&format!(
            "warning[{}]",
            DiagnosticId::DiscardedPureExpression.code()
        )),
        "discarded `console.out` must warn W0066 on the run route: {stderr}"
    );
}

/// Enabling cold-start statistics must not drop the run's accepted compile warnings: the timed
/// package emitter returns the diagnostics package analysis retained, so a `--stats` run of the
/// same discarded-`console.out` fixture still renders W0066 while the sink and `console.print`
/// writes reach stdout. Without the retained diagnostics the timed route renders none.
#[cfg(feature = "run")]
#[test]
fn clif_jit_timed_route_renders_discarded_console_out_warning() {
    const CHILD: &str = "FABER_TIMED_DISCARDED_CONSOLE_OUT_CHILD";
    const PROGRAM: &str = r#"+++ toml
locale = "en"

+++ faber
import from "norma:console"

main {
    console.out "hi"
    console.out ⇇ "sink\n"
    console.print("print")
}
"#;
    if std::env::var_os(CHILD).is_some() {
        let dir = tempfile::Builder::new()
            .prefix("faber-timed-discarded-console-out-")
            .tempdir()
            .expect("temp dir");
        let entry = dir.path().join("main.fab");
        std::fs::write(&entry, PROGRAM).expect("write fixture");
        let analysis =
            config_with_locale(Target::HirTypeScript, &entry, None, None).expect("analysis config");
        let reporter: Box<dyn FnOnce((u64, u64, u64, u64, u64, i32))> =
            Box::new(|_| eprintln!("timing reported"));
        super::cmd_run_clif_jit(
            &entry,
            None,
            None,
            super::KernelPolicy::default(),
            Some(analysis),
            radix::program::mir::DeviceSelection::Cpu,
            super::mir::CpuDeviceShape::default(),
            false,
            super::HostRunRouting::default(),
            &[],
            Some(reporter),
            radix::services::DiagnosticMode::Normal,
        );
        panic!("JIT command returned without exiting");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "package::package_clif_cli_test::clif_jit_timed_route_renders_discarded_console_out_warning", "--nocapture", "--quiet"])
        .env(CHILD, "run")
        .output()
        .expect("run child test");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "stats: {stdout} {stderr}");
    assert!(stderr.contains("timing reported"), "stats: {stderr}");
    assert!(
        stdout.lines().any(|line| line == "sink"),
        "stats: sink write missing: {stdout} {stderr}"
    );
    assert!(
        stdout.lines().any(|line| line == "print"),
        "stats: print write missing: {stdout} {stderr}"
    );
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
    assert!(
        stderr.contains(&format!(
            "warning[{}]",
            DiagnosticId::DiscardedPureExpression.code()
        )),
        "discarded `console.out` must warn W0066 on the timed run route: {stderr}"
    );
}
