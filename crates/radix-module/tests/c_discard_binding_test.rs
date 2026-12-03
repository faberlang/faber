#![cfg(feature = "hir-c")]

//! Discard-binding facts reach the C CLI emitter from the semantic analysis
//! view, never from the presentation sidecar.

#[test]
fn discard_binding_facts_admit_literal_initializers_in_c() {
    let source = r#"+++
locale = "en"
+++
fn value() → int {
    return 7
}
main {
    let int ? ← 7
    let int ? ← value()
    value()
}
"#;
    let result =
        radix_module::program::compile_cli_source("discard-binding.fab", source, radix_module::codegen::Target::HirC);
    // Without the discard facts the literal initializer is a bare expression
    // statement, which the C leaf rejects as not yet constructible.
    assert!(result.success(), "{:?}", result.diagnostics);
    let Some(radix_module::Output::C(output)) = result.output else {
        panic!("no C output");
    };
    assert!(output.code.contains("(void)INT64_C(7);"), "{}", output.code);
    // Both the discarded call and the ordinary statement evaluate and drop the
    // value with the same C shape; only the discard fact admits the literal.
    assert_eq!(output.code.matches("(void)f_value();").count(), 2, "{}", output.code);
}
