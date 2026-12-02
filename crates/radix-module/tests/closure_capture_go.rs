const CAPTURE_MUT_BINDER: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../corpus/reference/keyword/clausura/capture-mut-binder.fab"
));

#[test]
#[ignore = "toolchain test: spawns go; run with scripta/toolchain-tests"]
fn capture_mut_binder_closure_keeps_creation_value_on_go() {
    let result = radix_module::program::compile_cli_source(
        "capture-mut-binder.fab",
        CAPTURE_MUT_BINDER,
        radix_module::codegen::Target::HirGo,
    );
    assert!(result.success(), "{:?}", result.diagnostics);
    let code = match result.output {
        Some(radix_module::Output::Go(output)) => output.code,
        _ => panic!("expected Go output"),
    };
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../runtime/go")
        .canonicalize()
        .unwrap();
    std::fs::write(dir.join("main.go"), &code).unwrap();
    std::fs::write(
        dir.join("go.mod"),
        format!(
            "module capturebindertest\n\ngo 1.22\n\nrequire faber/rt v0.0.0\nreplace faber/rt => {}\n",
            runtime.display()
        ),
    )
    .unwrap();
    let output = std::process::Command::new("go")
        .args(["run", "."])
        .current_dir(&dir)
        .output()
        .expect("run go");
    assert!(output.status.success(), "{}\n{code}", String::from_utf8_lossy(&output.stderr));
    assert_eq!(String::from_utf8(output.stdout).unwrap(), "11\n12\n13\n");
}
