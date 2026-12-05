/// The checked-in behavior case must reach the TypeScript emitter without a
/// refusal and keep the bare block plain, so the nightly target run exercises
/// the same source this test compiles.
#[test]
fn bare_block_corpus_case_compiles_on_the_typescript_target() {
    let source = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../corpus/behavior/bare-block/bare-block-preserves-control-flow/main.fab"
    ));
    let compiled = radix_module::program::compile_cli_source(
        "bare-block.fab",
        source,
        radix_module::codegen::Target::HirTypeScript,
    );
    assert!(
        compiled.success(),
        "{:?}",
        compiled
            .diagnostics
            .iter()
            .map(|diagnostic| (diagnostic.code, diagnostic.issue()))
            .collect::<Vec<_>>()
    );
    let Some(radix_module::Output::TypeScript(output)) = compiled.output else {
        panic!("bare-block case must emit TypeScript");
    };
    assert!(
        output.code.contains("return \"negative\";"),
        "the return inside the bare block reaches the function: {}",
        output.code
    );
}
