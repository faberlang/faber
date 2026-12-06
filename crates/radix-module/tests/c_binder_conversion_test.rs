#![cfg(feature = "hir-c")]

//! Corpus loop-binder conversions through the C driver and native compiler.

use radix_module::Output;
use radix_module::codegen::Target;
use radix_module::driver::{Config, ModuleCompileRequest, Session, compile};
use std::path::Path;
use std::process::Command;

fn run_case(path: &str, locale: &str) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let name = path;
    let path = root.join(path);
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
    run_case("corpus/reference/keyword/itera/binder-conversio-f32.fab", "en");
}

#[test]
fn binder_conversio_latin_reference_case_prints_its_declared_stdout_on_c() {
    run_case("corpus/reference/keyword/itera/binder-conversio-la.fab", "la");
}

#[test]
fn range_lockstep_conversions_execute_through_the_c_driver() {
    run_case("corpus/behavior/reduction/range-lockstep-conversion-c/main.fab", "en");
}

#[test]
fn range_lockstep_latin_conversion_executes_through_the_c_driver() {
    run_case("corpus/behavior/reduction/range-lockstep-conversion-la-c/main.fab", "la");
}

#[cfg(feature = "hir-faber")]
#[test]
fn range_lockstep_conversion_heads_round_trip_through_faber() {
    let body = "incipit { nota reducta via summa ante 4 cum ante 4 sit i ↦ f32 cum j ↦ f32 ∴ i + j }";
    let emit = |source: &str| {
        let source = format!("+++ toml\nlocale = \"la\"\n+++ faber\n{source}\n");
        let session = Session::new(
            Config::default()
                .with_target(Target::HirFaber)
                .with_dev_locale_root(),
        );
        let result = compile(&session, "roundtrip.fab", &source, ModuleCompileRequest::default());
        match result.output {
            Some(Output::Faber(output)) => output.code,
            _ => panic!("expected Faber output: {:?}", result.diagnostics),
        }
    };
    let once = emit(body);
    let twice = emit(&once);
    assert_eq!(once, twice);
    assert!(once.contains("i ↦ f32"), "{once}");
    assert!(once.contains("j ↦ f32"), "{once}");
}
