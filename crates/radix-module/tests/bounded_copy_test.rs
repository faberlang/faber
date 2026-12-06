//! Bounded explicit values copy deep on TypeScript (operator ruling,
//! 2026-10-29 R1 / issue 3566): the ruled bounded-buffer family no longer
//! classifies as an aliasing container, yet a copy-with-changes that inherits
//! a bounded field still rebuilds it through `dup.duplicate` instead of
//! sharing the source's TS carrier; a scalar field stays a plain assignment.

fn corpus_file(path: impl AsRef<std::path::Path>) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(path)
}

#[test]
fn copy_with_changes_deep_copies_inherited_bounded_list_field() {
    let source = r#"
class Holder {
    mut list<int, size 4> values
    mut int tag
}
main {
    let Holder base ← Holder { values = [1], tag = 1 }
    let Holder updated ← Holder { tag = 2 } from base
    print updated.values[0]
}
"#;
    let result = radix_module::program::compile_cli_source(
        "bounded-update.fab",
        source,
        radix_module::codegen::Target::HirTypeScript,
    );
    let Some(radix_module::Output::TypeScript(output)) = result.output else {
        panic!("TypeScript compilation failed: {:?}", result.diagnostics);
    };
    assert!(
        output.code.contains("values: dup.duplicate("),
        "the inherited bounded list field must be deep-copied, got: {}",
        output.code
    );
    assert!(
        !output.code.contains("tag: dup.duplicate("),
        "a scalar field is assigned directly, got: {}",
        output.code
    );
}

#[test]
fn copy_with_changes_deep_copies_inherited_bounded_bytes_field() {
    let source = r#"
class Holder {
    mut list<b8, size 4> bytes
    mut int tag
}
main {
    let Holder base ← Holder { bytes = |01| ↦ list<b8, size 4>, tag = 1 }
    let Holder updated ← Holder { tag = 2 } from base
    print updated.bytes[0]
}
"#;
    let result = radix_module::program::compile_cli_source(
        "bounded-byte-update.fab",
        source,
        radix_module::codegen::Target::HirTypeScript,
    );
    let Some(radix_module::Output::TypeScript(output)) = result.output else {
        panic!("TypeScript compilation failed: {:?}", result.diagnostics);
    };
    assert!(
        output.code.contains("bytes: dup.duplicate("),
        "the inherited bounded byte-list field must be deep-copied, got: {}",
        output.code
    );
}

#[test]
fn record_genus_conversion_behavior_fixture_compiles_to_typescript() {
    let fixture = include_str!("../../../corpus/behavior/bounded-value/record-genus-conversion-independence/main.fab");
    let source = fixture
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    let result = radix_module::program::compile_cli_source(
        "bounded-conversion-behavior.fab",
        source,
        radix_module::codegen::Target::HirTypeScript,
    );
    let Some(radix_module::Output::TypeScript(output)) = result.output else {
        panic!("TypeScript compilation failed: {:?}", result.diagnostics);
    };
    assert_eq!(
        output
            .code
            .matches("values: dup.duplicate(__source.values)")
            .count(),
        2,
        "{}",
        output.code
    );
    assert_eq!(output.code.matches("tag: __source.tag").count(), 2, "{}", output.code);
}

#[test]
fn record_to_genus_conversion_calls_creo_after_copying_fields() {
    let source = r#"
class Holder {
    mut list<int, size 4> values
    fn creo() → void {
        self.values[0] ← 9
    }
}
main {
    let record<values: list<int, size 4>> original ← { values = [1] }
    let Holder converted ← original ↦ Holder
    print converted.values[0]
}
"#;
    let result = radix_module::program::compile_cli_source(
        "bounded-conversion-creo.fab",
        source,
        radix_module::codegen::Target::HirTypeScript,
    );
    let Some(radix_module::Output::TypeScript(output)) = result.output else {
        panic!("TypeScript compilation failed: {:?}", result.diagnostics);
    };
    assert!(
        output.code.contains(
            "created.creo(); return created; })(Object.assign(new Holder(), { values: dup.duplicate(__source.values) })"
        ),
        "{}",
        output.code
    );
}

#[test]
fn byte_decode_failures_use_contract_text() {
    for (file, message) in [
        ("bytes-to-text-invalid", "list<b8> to text conversion failed"),
        ("bytes-to-ascii-invalid", "list<b8> to ascii conversion failed"),
        ("text-to-ascii-invalid", "text to ascii conversion failed"),
    ] {
        let path = corpus_file(&format!("behavior/conversio-error-sites/{file}/main.fab"));
        let source = std::fs::read_to_string(path).unwrap();
        let result =
            radix_module::program::compile_cli_source(file, &source, radix_module::codegen::Target::HirTypeScript);
        let Some(radix_module::Output::TypeScript(output)) = result.output else {
            panic!("TypeScript compilation failed: {:?}", result.diagnostics);
        };
        assert!(output.code.contains(message), "{}", output.code);
        assert!(output.code.contains(",65,false)"), "{}", output.code);
    }
}

#[test]
fn byte_decode_recovery_remains_in_the_generated_program() {
    let path = corpus_file("reference/operator-group/conversion/octeti.fab");
    let source = std::fs::read_to_string(path).unwrap();
    let result = radix_module::program::compile_cli_source(
        "byte-recovery.fab",
        &source,
        radix_module::codegen::Target::HirTypeScript,
    );
    let Some(radix_module::Output::TypeScript(output)) = result.output else {
        panic!("TypeScript compilation failed: {:?}", result.diagnostics);
    };
    assert!(output.code.contains("catch { return"), "{}", output.code);
    assert!(output.code.contains("n/a"), "{}", output.code);
}

#[test]
fn channel_instant_conversion_uses_reply_source_failure_text() {
    let source = r#"
main {
    let instant result ← call 'runtime:echo' ("not-a-time") ↦ instant
    print result ↦ string
}
"#;
    let result = radix_module::program::compile_cli_source(
        "channel-instant.fab",
        source,
        radix_module::codegen::Target::HirTypeScript,
    );
    let Some(radix_module::Output::TypeScript(output)) = result.output else {
        panic!("TypeScript compilation failed: {:?}", result.diagnostics);
    };
    assert!(output.code.contains("typeof value === \"string\" ? \"text to instant conversion failed\" : \"value to instant conversion failed\""), "{}", output.code);
}

#[test]
fn record_instant_failure_preserves_record_conversion_text() {
    for file in ["record-instant-invalid", "record-instant-recovery"] {
        let path = corpus_file(&format!("behavior/conversio-error-sites/{file}/main.fab"));
        let source = std::fs::read_to_string(path).unwrap();
        let result =
            radix_module::program::compile_cli_source(file, &source, radix_module::codegen::Target::HirTypeScript);
        let Some(radix_module::Output::TypeScript(output)) = result.output else {
            panic!("TypeScript compilation failed: {:?}", result.diagnostics);
        };
        assert!(
            output.code.contains("try { return instans.Instans.parse(")
                && output.code.contains(
                    "__faberDefaultInitializerTrap === true) { throw __e; } throw __faberRaise(\"value to record conversion failed\",65,false); }"
                ),
            "{}",
            output.code
        );
        if file.ends_with("recovery") {
            assert!(output.code.contains("catch { return"), "{}", output.code);
        }
    }
}

#[test]
fn record_missing_fields_emit_conversion_exit_class() {
    let path = corpus_file("behavior/json-genus/json-to-genus-rejects-missing-required-primitive-fields/main.fab");
    let source = std::fs::read_to_string(path).unwrap();
    let result = radix_module::program::compile_cli_source(
        "missing-record-field.fab",
        &source,
        radix_module::codegen::Target::HirTypeScript,
    );
    let Some(radix_module::Output::TypeScript(output)) = result.output else {
        panic!("TypeScript compilation failed: {:?}", result.diagnostics);
    };
    assert!(
        output
            .code
            .contains("__faberRaise(\"value to record conversion failed\",65,false)"),
        "{}",
        output.code
    );
    assert!(
        !output
            .code
            .contains("__faberRaise(\"value to record conversion failed\",70,false)"),
        "{}",
        output.code
    );
}

#[test]
fn record_numeric_field_failure_is_wrapped_as_record_conversion() {
    let path = corpus_file("behavior/conversio-error-sites/record-number-invalid/main.fab");
    let source = std::fs::read_to_string(path).unwrap();
    let result = radix_module::program::compile_cli_source(
        "record-number-invalid.fab",
        &source,
        radix_module::codegen::Target::HirTypeScript,
    );
    let Some(radix_module::Output::TypeScript(output)) = result.output else {
        panic!("TypeScript compilation failed: {:?}", result.diagnostics);
    };
    assert!(output.code.contains("try { return exact.store("), "{}", output.code);
    assert!(
        output.code.contains(
            "__faberDefaultInitializerTrap === true) { throw __e; } throw __faberRaise(\"value to record conversion failed\",65,false); }"
        ),
        "{}",
        output.code
    );
}

#[test]
fn nested_record_default_initializer_trap_escapes_the_field_wrapper() {
    let source = r#"
fn divide(int n) → int {
    return 1 / n
}

class Inner {
    mut int value = divide(0)
}

class Middle {
    mut Inner inner
}

class Outer {
    mut Middle middle
}

main {
    let value input ← { "middle": { "inner": {} } } ↦ value
    let Outer result ← input ↦ Outer
    print result.middle.inner.value
}
"#;
    let result = radix_module::program::compile_cli_source(
        "nested-default-trap.fab",
        source,
        radix_module::codegen::Target::HirTypeScript,
    );
    let Some(radix_module::Output::TypeScript(output)) = result.output else {
        panic!("TypeScript compilation failed: {:?}", result.diagnostics);
    };
    assert!(output.code.contains("divide(0)"), "{}", output.code);
    assert!(output.code.contains("__faberDefaultInitializerTrap = true"), "{}", output.code);
    assert!(
        output.code.contains(
            "__faberDefaultInitializerTrap === true) { throw __e; } throw __faberRaise(\"value to record conversion failed\",65,false); }"
        ),
        "{}",
        output.code
    );
}
