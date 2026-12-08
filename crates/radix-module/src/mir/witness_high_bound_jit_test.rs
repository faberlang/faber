#![cfg(feature = "mir-clif")]

use crate::driver::{Config, ModuleCompileRequest, Session, compile};
use crate::{ClifEngine, Output, Target};

const CORPUS_CASE: &str =
    include_str!("../../../../corpus/behavior/size-witness/high-int-witness-ranged-bounds/main.fab");

fn corpus_body_and_stdout() -> (&'static str, &'static str) {
    let (_, after_faber) = CORPUS_CASE
        .split_once("+++ faber\n")
        .expect("corpus case declares a faber section");
    let (body, stdout) = after_faber
        .split_once("\n+++ text stdout\n")
        .expect("corpus case declares a stdout section");
    (body, stdout)
}

#[test]
fn high_int_witness_ranged_bounds_execute_on_clif_jit() {
    const CHILD: &str = "RADIX_HIGH_WITNESS_RANGED_JIT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let dir = tempfile::tempdir().unwrap();
        let entry = dir.path().join("main.fab");
        let (body, _) = corpus_body_and_stdout();
        std::fs::write(&entry, body).unwrap();
        let analysis =
            faber_cli::package::config_with_locale(crate::codegen::Target::HirTypeScript, &entry, Some("en"), None)
                .unwrap();
        faber_cli::package::cmd_run_clif_jit(
            &entry,
            Some("en"),
            None,
            Default::default(),
            Some(analysis),
            radix_program::mir::DeviceSelection::Cpu,
            Default::default(),
            false,
            Default::default(),
            &[],
            None,
            Default::default(),
        );
        panic!("JIT command returned");
    }
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::witness_high_bound_jit_test::high_int_witness_ranged_bounds_execute_on_clif_jit",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(child.status.success(), "rc={:?}\n{stderr}", child.status.code());
    let stdout = String::from_utf8_lossy(&child.stdout);
    let actual = stdout.split_once("running 1 test\n").unwrap().1;
    let (_, expected) = corpus_body_and_stdout();
    assert_eq!(actual, expected, "CLIF JIT stdout mismatch");
}

#[cfg(feature = "interpreter")]
#[test]
fn high_int_witness_ranged_bounds_execute_on_interpreter() {
    let (body, expected) = corpus_body_and_stdout();
    // Single-file `run_source` does not load `norma:console`; replace the console sink with `print`
    // while keeping every witness binding, ranged store, and conversion identical.
    let single_file = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n{}",
        body.replace("import from \"norma:console\"\n\n", "")
            .replace(
                "console.out ⇇ \"§ § § § § § § § § § § § § § §\\n\"(",
                "print \"§ § § § § § § § § § § § § § §\"("
            )
    );
    let mut host = radix_mir_values::BufferHost::default();
    let session = Session::new(Config::default().with_dev_locale_root());
    crate::mir::run_source(&session, "witness_bounds.fab", &single_file, &mut host)
        .expect("MIR interpreter executes high witness bounds cleanly");
    assert_eq!(host.stdout_lines.join("\n"), expected.trim_end_matches('\n'));
}

#[test]
fn high_int_witness_trapping_out_of_range_traps_on_clif_jit() {
    const CHILD: &str = "RADIX_HIGH_WITNESS_TRAP_JIT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let source = r#"+++ toml
locale = "en"

+++ faber
fn fail_at_top(int n) → i64 {
    let size N ← n
    let trapping<i64, 0 ‥ N> x ← n
    return x ↦ i64
}

main {
    let _ ? ← fail_at_top(9223372036854775296)
}
"#;
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_latin_locale()
                .with_dev_locale_root()
                .with_clif_engine(ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
        );
        let result = compile(&session, "witness_trap.fab", source, ModuleCompileRequest::default());
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("JIT compilation failed: {:?}", result.diagnostics);
        };
        #[allow(unreachable_code)]
        match faber_cli::package::run_image_or_refuse(|| Ok(output.program)) {}
    }
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::witness_high_bound_jit_test::high_int_witness_trapping_out_of_range_traps_on_clif_jit",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert_eq!(child.status.code(), Some(70), "{stderr}");
    assert!(!stderr.contains("ERR017"), "must trap as store range, not ERR017: {stderr}");
}
