#![cfg(feature = "hir-swift")]

fn emitted_cases() -> Vec<(String, &'static str)> {
    use radix_module::codegen::Target;

    let mut cases = Vec::new();
    for case in [
        include_str!("../../../corpus/reference/operator-group/conversion/conversio-lista-bits-signed.fab"),
        include_str!("../../../corpus/reference/operator-group/conversion/conversio-lista-signed-bits-bounded.fab"),
    ] {
        let source = case
            .split("+++ faber\n")
            .nth(1)
            .unwrap()
            .split("+++ text stdout")
            .next()
            .unwrap();
        let expected = case.split("+++ text stdout\n").nth(1).unwrap();
        let program = format!("+++\nlocale = \"en\"\n+++\n{source}");
        let result = radix_module::program::compile_cli_source("bits-signed.fab", &program, Target::HirSwift);
        assert!(
            !result
                .diagnostics
                .iter()
                .any(radix_diagnostics::Diagnostic::is_error),
            "{:?}",
            result.diagnostics
        );
        let Some(radix_module::Output::Swift(output)) = result.output else {
            panic!("{:?}", result.diagnostics)
        };
        if case.contains("list<b32>") {
            assert!(output.code.contains(".map { Int8(bitPattern: $0) }"), "{}", output.code);
            assert!(output.code.contains(".map { Float(bitPattern: $0) }"), "{}", output.code);
            assert!(output.code.contains(".map { $0.bitPattern }"), "{}", output.code);
        } else {
            assert!(output.code.contains(".map { UInt16(bitPattern: $0) }"), "{}", output.code);
        }
        cases.push((output.code, expected));
    }
    cases
}

#[test]
fn bounded_list_reinterpretation_corpus_emits() {
    emitted_cases();
}

#[test]
#[ignore = "toolchain test: spawns swiftc; run with scripta/toolchain-tests"]
fn bounded_list_reinterpretation_corpus_runs() {
    use std::process::Command;
    if !Command::new("swiftc")
        .arg("--version")
        .output()
        .is_ok_and(|output| output.status.success())
    {
        eprintln!("swiftc not available; skipping Swift bounded-bits corpus execution");
        return;
    }
    for (code, expected) in emitted_cases() {
        let dir = tempfile::tempdir().unwrap();
        let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runtime/swift/Sources/FaberRuntime");
        let mut sources = std::fs::read_dir(runtime)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "swift"))
            .collect::<Vec<_>>();
        sources.sort();
        let built = Command::new("swiftc")
            .args([
                "-parse-as-library",
                "-module-name",
                "FaberRuntime",
                "-emit-module",
                "-emit-module-path",
            ])
            .arg(dir.path().join("FaberRuntime.swiftmodule"))
            .args(["-static", "-emit-library", "-o"])
            .arg(dir.path().join("libFaberRuntime.a"))
            .args(sources)
            .output()
            .unwrap();
        assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
        let swift = dir.path().join("main.swift");
        let binary = dir.path().join("program");
        std::fs::write(&swift, &code).unwrap();
        let compiled = Command::new("swiftc")
            .arg(&swift)
            .arg("-I")
            .arg(dir.path())
            .arg("-L")
            .arg(dir.path())
            .arg("-lFaberRuntime")
            .arg("-o")
            .arg(&binary)
            .output()
            .unwrap();
        assert!(
            compiled.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&compiled.stderr),
            code
        );
        let run = Command::new(binary).output().unwrap();
        assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
        assert_eq!(String::from_utf8_lossy(&run.stdout), expected);
    }
}

#[test]
fn discard_binding_ids_preserve_neighboring_expression_statements() {
    let source = r#"+++
locale = "en"
+++
fn value() → int {
    return 7
}
main {
    let int ? ← value()
    value()
}
"#;
    let result = radix_module::program::compile_cli_source(
        "discard-binding.fab",
        source,
        radix_module::codegen::Target::HirSwift,
    );
    assert!(result.success(), "{:?}", result.diagnostics);
    let Some(radix_module::Output::Swift(output)) = result.output else {
        panic!("no Swift output");
    };
    assert_eq!(output.code.matches("_ = value()").count(), 1, "{}", output.code);
    assert_eq!(output.code.matches("value()\n").count(), 2, "{}", output.code);
}
