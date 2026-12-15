#![cfg(feature = "private-tests")]
#![cfg(feature = "mir-clif")]

//! Run the value-to-ascii corpus cases through the source-to-CLIF pipeline.

use radix_module::driver::{Config, ModuleCompileRequest, Session, compile};
use radix_module::{ClifEngine, Output, Target};
use std::io::Write;

#[test]
fn value_ascii_corpus_executes_clif_jit() {
    const CHILD: &str = "RADIX_VALUE_ASCII_CLIF_CHILD";
    let cases = [
        (
            "invalid",
            include_str!("../../../corpus/behavior/conversio-error-sites/value-ascii-invalid/main.fab"),
        ),
        (
            "wrong-kind",
            include_str!("../../../corpus/behavior/conversio-error-sites/value-ascii-wrong-kind/main.fab"),
        ),
        (
            "recovery",
            include_str!("../../../corpus/behavior/conversio-error-sites/value-ascii-recovery/main.fab"),
        ),
    ];
    if let Ok(selected) = std::env::var(CHILD) {
        let (_, source) = cases.iter().find(|(name, _)| *name == selected).unwrap();
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_latin_locale()
                .with_dev_locale_root()
                .with_clif_engine(ClifEngine::Jit(radix_module::installed_clif_runtime().unwrap().clone())),
        );
        let result = compile(&session, "value-ascii.fab", source, ModuleCompileRequest::default());
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("JIT compilation failed: {:?}", result.diagnostics);
        };
        println!("PROGRAM_START");
        std::io::stdout().flush().unwrap();
        match faber_cli::package::run_image_or_refuse(|| Ok(output.program)) {}
    }
    for (name, _) in cases {
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "value_ascii_clif_test::value_ascii_corpus_executes_clif_jit",
                "--nocapture",
            ])
            .env(CHILD, name)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&child.stdout);
        let stderr = String::from_utf8_lossy(&child.stderr);
        let (_, actual) = stdout
            .split_once("PROGRAM_START\n")
            .expect("child ran the program");
        if name == "recovery" {
            assert!(child.status.success(), "{name}: {stderr}");
            assert_eq!(actual, "recover\nfallback\nabc\nfallback\n\nfallback\nabc\n");
        } else {
            assert!(!child.status.success(), "{name}: {actual}");
            assert!(stderr.contains("value to ascii conversion failed"), "{name}: {stderr}");
        }
    }
}
