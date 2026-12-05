#![cfg(feature = "hir-c")]

//! Corpus loop-binder conversions through the C driver and native compiler.

use radix_module::Output;
use radix_module::codegen::Target;
use radix_module::driver::{Config, ModuleCompileRequest, Session, compile};
use std::path::Path;
use std::process::Command;

fn run_reference_case(name: &str, locale: &str) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("corpus/reference/keyword/itera").join(name);
    let case = std::fs::read_to_string(path).expect("read corpus case");
    let (_, body_and_oracle) = case.split_once("+++ faber\n").expect("source section");
    let (body, oracle) = body_and_oracle
        .split_once("\n+++ text stdout\n")
        .expect("stdout section");
    let source = format!("+++ toml\nlocale = \"{locale}\"\n+++ faber\n{body}\n");
    let session = Session::new(
        Config::default()
            .with_target(Target::HirC)
            .with_dev_locale_root(),
    );
    let result = compile(&session, name, &source, ModuleCompileRequest::default());
    let Some(Output::C(output)) = result.output else {
        panic!("expected C output: {:?}", result.diagnostics);
    };
    let dir = tempfile::tempdir().expect("temporary directory");
    let c_file = dir.path().join("main.c");
    let executable = dir.path().join("main");
    std::fs::write(&c_file, output.code).expect("write C source");
    let build = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args(["-std=gnu11", "-pthread", "-I"])
        .arg(root.join("runtime/c"))
        .arg(&c_file)
        .args(["-lm", "-o"])
        .arg(&executable)
        .output()
        .expect("run C compiler");
    assert!(build.status.success(), "C compiler: {}", String::from_utf8_lossy(&build.stderr));
    let run = Command::new(executable)
        .output()
        .expect("run generated program");
    assert!(run.status.success(), "program: {}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(String::from_utf8(run.stdout).expect("UTF-8 stdout"), oracle);
}

#[test]
fn binder_conversio_f32_reference_case_prints_its_declared_stdout_on_c() {
    run_reference_case("binder-conversio-f32.fab", "en");
}

#[test]
fn binder_conversio_latin_reference_case_prints_its_declared_stdout_on_c() {
    run_reference_case("binder-conversio-la.fab", "la");
}
