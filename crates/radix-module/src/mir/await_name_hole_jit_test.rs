#![cfg(feature = "private-tests")]
#![cfg(feature = "mir-clif")]

use crate::driver::{Config, ModuleCompileRequest, Session, compile};
use crate::{ClifEngine, Output, Target};

#[test]
fn name_hole_failable_await_executes_on_clif_jit() {
    const CORPUS_CASE: &str = include_str!("../../../../corpus/behavior/async-await/name-hole-failable-await/main.fab");
    const CHILD: &str = "RADIX_AWAIT_NAME_HOLE_JIT_CHILD";

    let (_, after_faber) = CORPUS_CASE
        .split_once("+++ faber\n")
        .expect("corpus case declares a faber section");
    let (body, expected_stdout) = after_faber
        .split_once("\n+++ text stdout\n")
        .expect("corpus case declares a stdout section");

    if std::env::var_os(CHILD).is_some() {
        let dir = tempfile::tempdir().unwrap();
        let entry = dir.path().join("main.fab");
        std::fs::write(&entry, body).unwrap();
        let analysis = faber_cli::package::config_with_locale(Target::MirClif, &entry, Some("en"), None).unwrap();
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
            "mir::await_name_hole_jit_test::name_hole_failable_await_executes_on_clif_jit",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(child.status.success(), "{stderr}");
    let stdout = String::from_utf8_lossy(&child.stdout);
    let actual = stdout.split_once("running 1 test\n").unwrap().1;
    assert_eq!(actual, expected_stdout, "CLIF JIT corpus stdout mismatch");
}

#[test]
fn uncaught_name_hole_failable_await_traps_on_clif_jit() {
    const CHILD: &str = "RADIX_AWAIT_NAME_HOLE_UNCAUGHT_JIT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let source = "\
fn load(signed x) async → signed ⇥ string {
    if x ≺ 0 { throw \"neg\" }
    return x
}

main async {
    let signed ? ↢ load(-2)
}
";
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_dev_locale_root()
                .with_clif_engine(ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
        );
        let result = compile(&session, "uncaught.fab", source, ModuleCompileRequest::default());
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("JIT compilation failed: {:?}", result.diagnostics);
        };
        match faber_cli::package::run_image_or_refuse(|| Ok(output.program)) {}
    }
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::await_name_hole_jit_test::uncaught_name_hole_failable_await_traps_on_clif_jit",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(!child.status.success(), "uncaught error must fail execution: {stderr}");
    assert!(stderr.contains("neg"), "expected raised error in stderr: {stderr}");
}
