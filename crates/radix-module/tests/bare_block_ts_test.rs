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

#[test]
fn source_trap_refuses_enclosing_return_in_its_body() {
    let source = r#"
fn risky() → int ⇥ string { return 1 }
fn outer(bool flag) → int {
    let _ value ← trap {
        if flag { return 7 }
        risky()
    }
    return 2
}
main { print outer(true) }
"#;
    let result = radix_module::program::compile_cli_source(
        "trap-return.fab",
        source,
        radix_module::codegen::Target::HirTypeScript,
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.issue() == Some("ts_block_value_control_flow_unsupported_not_yet")),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn source_handled_loop_refuses_escaping_continue() {
    let source = r#"
fn risky() → int ⇥ string { return 1 }
main {
    while true {
        do {
            risky()
            continue
        } catch err { print err }
    }
}
"#;
    let result = radix_module::program::compile_cli_source(
        "handled-continue.fab",
        source,
        radix_module::codegen::Target::HirTypeScript,
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.issue() == Some("ts_block_value_control_flow_unsupported_not_yet")),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn source_bare_block_corpus_encloses_local_binding() {
    let source = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../corpus/behavior/bare-block/bare-block-preserves-control-flow/main.fab"
    ));
    let result = radix_module::program::compile_cli_source(
        "bare-block.fab",
        source,
        radix_module::codegen::Target::HirTypeScript,
    );
    let Some(radix_module::Output::TypeScript(output)) = result.output else {
        panic!("{:?}", result.diagnostics);
    };
    assert!(
        output
            .code
            .contains("\n    {\n        const l_inner: number | bigint = 5;"),
        "the corpus local must be enclosed by a plain block: {}",
        output.code
    );
    assert!(
        output.code.contains("const l_inner: number | bigint = 13;"),
        "a later declaration can reuse the block-local name: {}",
        output.code
    );
    assert!(
        output
            .code
            .contains("\n    }\n    (globalThis as any).console.log(display.value(l_total,"),
        "the outer binding is read after the closing brace: {}",
        output.code
    );
}

#[test]
fn source_statement_handler_preserves_function_returns() {
    let source = r#"
fn risky() → int ⇥ string { return 1 }
fn outer(bool flag) → int {
    do {
        risky()
        if flag { return 7 }
    } catch err { return 8 }
    return 2
}
main { print outer(true) }
"#;
    let result = radix_module::program::compile_cli_source(
        "handled-return.fab",
        source,
        radix_module::codegen::Target::HirTypeScript,
    );
    let Some(radix_module::Output::TypeScript(output)) = result.output else {
        panic!("{:?}", result.diagnostics);
    };
    assert!(
        output.code.contains(".value !==") && output.code.contains("return 8;"),
        "{}",
        output.code
    );
}

#[test]
fn source_catching_conditional_refuses_escaping_break() {
    let source = r#"
fn risky() → int ⇥ string { return 1 }
main {
    for ∞ while true {
        if true {
            risky()
            { break }
        } catch err { print err }
    }
}
"#;
    let result = radix_module::program::compile_cli_source(
        "catching-break.fab",
        source,
        radix_module::codegen::Target::HirTypeScript,
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.issue() == Some("ts_block_value_control_flow_unsupported_not_yet")),
        "{:?}",
        result.diagnostics
    );
}
