#![cfg(feature = "mir-clif")]

//! Exercise the reference case through the source-to-CLIF JIT pipeline.

use radix_module::driver::{Config, ModuleCompileRequest, Session, compile};
use radix_module::{ClifEngine, Output, Target};
use std::io::Write;

#[test]
fn optional_nested_shared_record_clif_jit() {
    const CHILD: &str = "RADIX_OPTIONAL_NESTED_SHARED_CHILD";
    let fixture =
        include_str!("../../../corpus/reference/concept/range-head-sugar-en/optional-nested-shared-record.fab");
    let (source, expected) = fixture
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout\n")
        .unwrap();
    if std::env::var_os(CHILD).is_some() {
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_dev_locale_root()
                .with_clif_engine(ClifEngine::Jit(radix_module::installed_clif_runtime().unwrap().clone())),
        );
        let result = compile(
            &session,
            "optional-nested-shared-record.fab",
            source,
            ModuleCompileRequest::default(),
        );
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("JIT compilation failed: {:?}", result.diagnostics);
        };
        println!("PROGRAM_START");
        std::io::stdout().flush().unwrap();
        faber_cli::package::run_image_or_refuse(|| Ok(output.program));
    }
    for _ in 0..3 {
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "optional_nested_shared_clif_test::optional_nested_shared_record_clif_jit",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&child.stdout);
        let stderr = String::from_utf8_lossy(&child.stderr);
        assert!(child.status.success(), "stdout: {stdout}\nstderr: {stderr}");
        let actual = stdout.split_once("PROGRAM_START\n").unwrap().1;
        assert_eq!(actual, expected);
    }
}
