#![cfg(feature = "private-tests")]
//! Executes the bounded byte acquisition fixture on the linked CLIF JIT.
//!
//! `copy` must leave an independent `list<b8, size 4>`, `own` must move it, and
//! the capacity bookkeeping must hold, so the case prints its seven-line oracle
//! on the default JIT runtime (need 6832). The child-process pattern keeps the
//! JIT image out of the test binary's own stdout.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session};

#[test]
fn bounded_octets_copy_own_execute_clif_jit() {
    const CHILD: &str = "RADIX_BOUNDED_OCTETS_CHILD";
    const FIXTURE: &str =
        include_str!("../../../../../corpus/behavior/bounded-acquisition/copy-then-own-octets/main.fab");
    let (source, expected) = FIXTURE.split_once("\n+++ text stdout\n").unwrap();
    if std::env::var_os(CHILD).is_some() {
        use std::io::Write;
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_dev_locale_root()
                .with_clif_engine(crate::ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
        );
        let result = crate::driver::compile(&session, "test.fab", source, ModuleCompileRequest::default());
        assert!(result.success(), "{:?}", result.diagnostics);
        let Some(crate::Output::ClifJit(output)) = result.output else {
            panic!("no JIT image")
        };
        print!("PROGRAM_OUTPUT_START\n");
        std::io::stdout().flush().unwrap();
        match faber_cli::package::run_image_or_refuse(|| Ok(output.program)) {}
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::lower::bounded_acquisition_execute_tests::bounded_octets_copy_own_execute_clif_jit",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty(), "{:?}", output.stderr);
    let stdout = std::str::from_utf8(&output.stdout).unwrap();
    let (_, program_stdout) = stdout.split_once("PROGRAM_OUTPUT_START\n").unwrap();
    assert_eq!(program_stdout, expected);
}

#[test]
fn copied_list_variable_index_execute_clif_jit() {
    const CHILD: &str = "RADIX_COPIED_LIST_INDEX_CHILD";
    const FIXTURE: &str = include_str!(
        "../../../../../corpus/behavior/copy-index/copied-decimal-and-integer-list-variable-indices/main.fab"
    );
    let (source, expected) = FIXTURE.split_once("\n+++ text stdout\n").unwrap();
    if std::env::var_os(CHILD).is_some() {
        use std::io::Write;
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_dev_locale_root()
                .with_clif_engine(crate::ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
        );
        let result = crate::driver::compile(&session, "test.fab", source, ModuleCompileRequest::default());
        assert!(result.success(), "{:?}", result.diagnostics);
        let Some(crate::Output::ClifJit(output)) = result.output else {
            panic!("no JIT image")
        };
        print!("PROGRAM_OUTPUT_START\n");
        std::io::stdout().flush().unwrap();
        match faber_cli::package::run_image_or_refuse(|| Ok(output.program)) {}
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::lower::bounded_acquisition_execute_tests::copied_list_variable_index_execute_clif_jit",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty(), "{:?}", output.stderr);
    let stdout = std::str::from_utf8(&output.stdout).unwrap();
    let (_, program_stdout) = stdout.split_once("PROGRAM_OUTPUT_START\n").unwrap();
    assert_eq!(program_stdout, expected);
}

/// Runs `fixture` through the linked CLIF JIT in a child process and returns
/// the program's stdout, keeping the JIT image out of the test binary's own
/// stdout.
pub(super) fn fixture_execute_clif_jit(child_env: &str, test_name: &str, fixture: &str) -> String {
    let (source, _) = fixture.split_once("\n+++ text stdout\n").unwrap();
    if std::env::var_os(child_env).is_some() {
        use std::io::Write;
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_dev_locale_root()
                .with_clif_engine(crate::ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
        );
        let result = crate::driver::compile(&session, "test.fab", source, ModuleCompileRequest::default());
        assert!(result.success(), "{:?}", result.diagnostics);
        let Some(crate::Output::ClifJit(output)) = result.output else {
            panic!("no JIT image")
        };
        print!("PROGRAM_OUTPUT_START\n");
        std::io::stdout().flush().unwrap();
        match faber_cli::package::run_image_or_refuse(|| Ok(output.program)) {}
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test_name, "--nocapture"])
        .env(child_env, "1")
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty(), "{:?}", output.stderr);
    let stdout = std::str::from_utf8(&output.stdout).unwrap();
    let (_, program_stdout) = stdout.split_once("PROGRAM_OUTPUT_START\n").unwrap();
    program_stdout.to_owned()
}

#[test]
fn copied_decimal_list_variable_index_prints_whole_elements_execute_clif_jit() {
    const FIXTURE: &str = include_str!(
        "../../../../../corpus/behavior/copy-index/indexing-a-copy-of-a-list-with-an-int-variable/main.fab"
    );
    let (_, expected) = FIXTURE.split_once("\n+++ text stdout\n").unwrap();
    let program_stdout = fixture_execute_clif_jit(
        "RADIX_COPIED_LIST_PRINT_CHILD",
        "mir::lower::bounded_acquisition_execute_tests::copied_decimal_list_variable_index_prints_whole_elements_execute_clif_jit",
        FIXTURE,
    );
    assert_eq!(program_stdout, expected);
}
