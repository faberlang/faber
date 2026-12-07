#![cfg(feature = "mir-clif")]

use radix_module::driver::{Config, ModuleCompileRequest, Session, compile};
use radix_module::{ClifEngine, Output, Target};

#[test]
fn family_record_variant_clif_jit() {
    const CHILD: &str = "RADIX_FAMILY_RECORD_VARIANT_CHILD";
    let fixture = include_str!("../../../corpus/reference/keyword/discerne/family-record-variant.fab");
    let source = fixture
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout\n")
        .unwrap()
        .0;
    let source = source
        .replace("import from \"norma:console\"", "")
        .replace("console.out ⇇ \"§\\n\"(read_member(anon))", "assert read_member(anon) ≡ 7")
        .replace("console.out ⇇ \"§\\n\"(read_member(number))", "assert read_member(number) ≡ 3")
        .replace("console.out ⇇ \"§\\n\"(read_member(empty))", "assert read_member(empty) ≡ 0");
    assert!(!source.contains("console.out"), "fixture output assertions must be substituted");
    if std::env::var_os(CHILD).is_some() {
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_dev_locale_root()
                .with_clif_engine(ClifEngine::Jit(radix_module::installed_clif_runtime().unwrap().clone())),
        );
        let result = compile(&session, "family-record-variant.fab", &source, ModuleCompileRequest::default());
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("JIT compilation failed: {:?}", result.diagnostics);
        };
        faber_cli::package::run_image_or_refuse(|| Ok(output.program));
    }
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "family_record_variant_clif_test::family_record_variant_clif_jit",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert!(
        child.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&child.stdout),
        String::from_utf8_lossy(&child.stderr)
    );
}
