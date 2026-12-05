#![cfg(feature = "mir-clif")]

use radix_module::driver::{Config, ModuleCompileRequest, Session, compile};
use radix_module::{ClifEngine, Output, Target};
use std::io::Write;

#[test]
fn wide_signed_promotion_cases_execute_clif_jit() {
    const CHILD: &str = "RADIX_WIDE_PROMOTION_CHILD";
    let cases = [
        (
            "raw-bits",
            include_str!("../../../corpus/behavior/wide-signed-promotion/raw-bits/main.fab"),
        ),
        (
            "values",
            include_str!("../../../corpus/behavior/wide-signed-promotion/values/main.fab"),
        ),
        (
            "shift-left",
            include_str!("../../../corpus/behavior/wide-signed-promotion/shift-left/main.fab"),
        ),
        (
            "shift-right",
            include_str!("../../../corpus/behavior/wide-signed-promotion/shift-right/main.fab"),
        ),
        (
            "trap-store",
            include_str!("../../../corpus/behavior/wide-signed-promotion/trap-store/main.fab"),
        ),
        (
            "switch-negative-wide",
            include_str!("../../../corpus/behavior/wide-signed-promotion/switch-negative-wide/main.fab"),
        ),
    ];
    if let Ok(selected) = std::env::var(CHILD) {
        let (_, fixture) = cases.iter().find(|(name, _)| *name == selected).unwrap();
        let source = fixture
            .split_once("\n+++ text stdout\n")
            .map_or(*fixture, |(source, _)| source);
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_dev_locale_root()
                .with_clif_engine(ClifEngine::Jit(radix_module::installed_clif_runtime().unwrap().clone())),
        );
        let result = compile(&session, "wide.fab", source, ModuleCompileRequest::default());
        assert!(result.success(), "{selected}: {:?}", result.diagnostics);
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("no JIT image")
        };
        print!("PROGRAM_OUTPUT_START\n");
        std::io::stdout().flush().unwrap();
        match faber_cli::package::run_image_or_refuse(|| Ok(output.program)) {}
    }
    for (name, fixture) in cases {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "wide_signed_promotion_test::wide_signed_promotion_cases_execute_clif_jit",
                "--nocapture",
            ])
            .env(CHILD, name)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let (_, program) = stdout
            .split_once("PROGRAM_OUTPUT_START\n")
            .unwrap_or_else(|| panic!("{name}: {output:?}"));
        if let Some((_, expected)) = fixture.split_once("\n+++ text stdout\n") {
            assert!(output.status.success(), "{name}: {output:?}");
            assert_eq!(program, expected, "{name}");
        } else {
            assert!(!output.status.success(), "{name} must trap");
            let expected = if name == "trap-store" {
                "integer overflow"
            } else {
                "negative shift count"
            };
            assert!(String::from_utf8_lossy(&output.stderr).contains(expected), "{name}: {output:?}");
        }
    }
}

#[test]
fn wide_match_overflow_still_refuses() {
    use radix_module::diagnostics::DiagnosticId;
    let source = include_str!("../../../corpus/behavior/wide-signed-promotion/match-overflow/main.fab");
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root(),
    );
    let result = compile(&session, "match-overflow.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::MatchLiteralArmNotInClosedSet)),
        "{:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn wide_switch_patterns_refuse_rust_emission() {
    use radix_module::diagnostics::DiagnosticId;
    let fixture = include_str!("../../../corpus/behavior/wide-signed-promotion/switch-negative-wide/main.fab");
    let (source, _) = fixture.split_once("\n+++ text stdout\n").unwrap();
    let session = Session::new(
        Config::default()
            .with_target(Target::HirRust)
            .with_dev_locale_root(),
    );
    let result = compile(&session, "switch-negative-wide.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet)),
        "{:?}",
        result.diagnostics
    );
}
