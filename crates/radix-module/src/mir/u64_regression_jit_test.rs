#![cfg(feature = "mir-clif")]

use crate::driver::{Config, ModuleCompileRequest, Session, compile};
use crate::{ClifEngine, Output, Target};

#[test]
fn u64_text_index_reports_bounds_on_clif_jit() {
    const CHILD: &str = "RADIX_TEXT_U64_INDEX_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let source = include_str!("../../../../corpus/behavior/text-get/u64-index-at-i64-boundary-traps/main.fab");
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_latin_locale()
                .with_dev_locale_root()
                .with_clif_engine(ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
        );
        let result = compile(&session, "index.fab", source, ModuleCompileRequest::default());
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("JIT compilation failed: {:?}", result.diagnostics);
        };
        match faber_cli::package::run_image_or_refuse(|| Ok(output.program)) {}
    }
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::u64_regression_jit_test::u64_text_index_reports_bounds_on_clif_jit",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert_eq!(child.status.code(), Some(70), "{stderr}");
    assert!(stderr.contains("ERR021"), "{stderr}");
}

#[test]
fn u64_high_conversion_executes_on_clif_jit() {
    const CHILD: &str = "RADIX_HIGH_U64_CONVERSION_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let source = include_str!("../../../../corpus/behavior/exact-integer/u64-explicit-high-conversion/main.fab");
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_latin_locale()
                .with_dev_locale_root()
                .with_clif_engine(ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
        );
        let result = compile(&session, "conversion.fab", source, ModuleCompileRequest::default());
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("JIT compilation failed: {:?}", result.diagnostics);
        };
        match faber_cli::package::run_image_or_refuse(|| Ok(output.program)) {}
    }
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::u64_regression_jit_test::u64_high_conversion_executes_on_clif_jit",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(child.status.success(), "{stderr}");
    let stdout = String::from_utf8_lossy(&child.stdout);
    assert!(stdout.contains("true\ntrue\ntrue\ntrue\ntrue\n"), "{stdout}");
}
