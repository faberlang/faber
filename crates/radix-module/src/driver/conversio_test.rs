//! Type-conversion (conversion) codegen tests. Each compiles a small Faber program
//! to Rust and asserts the emitted conversion pattern.

use super::compile;
use crate::codegen::Target;
use crate::driver::ModuleCompileRequest;
use crate::test_support::test_session_la;

// ── conversion glyph form ──

#[cfg(feature = "hir-rust")]
#[test]
fn conversion_glyph_form_compiles_to_parse() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit textus raw ← "22"
  sit _ n ← raw ↦ numerus
  nota n
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(output.code.contains(".parse::<i64>().ok()"));
    assert!(
        output
            .code
            .contains(r#"faber::Trap::Conversion("text", "integer")"#)
    );
    assert!(!output.code.contains(".parse::<i64>().unwrap()"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn conversion_of_a_literal_emits_its_value() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit _ n ← "22" ↦ numerus
  nota n
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(output.code.contains("let l_n: i64 = 22_i64;"));
    assert!(!output.code.contains(".parse::<i64>()"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn conversion_emits_parse_not_as_cast() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit textus raw ← "22"
  sit _ n ← raw ↦ numerus
  nota n
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(output.code.contains(".parse::<i64>().ok()"));
    assert!(
        output
            .code
            .contains(r#"faber::Trap::Conversion("text", "integer")"#)
    );
    assert!(!output.code.contains(" as i64"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn conversion_with_recovery_emits_unwrap_or() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit _ n ← "bad" ↦ numerus ⊥ 0
  nota n
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(output.code.contains(".parse::<i64>().unwrap_or(0)"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn conversion_to_text_emits_to_string() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ n ← 42
  sit _ s ← n ↦ textus
  nota s
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(output.code.contains(".to_string()"));
}

// ── text / bytes conversion ──

#[cfg(feature = "hir-rust")]
#[test]
fn text_to_bytes_conversion_emits_into_bytes() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit _ s ← "hi"
  sit _ b ← s ↦ lista<b8>
  nota b
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(code.contains(".into_bytes()"), "expected into_bytes, got:\n{code}");
}

#[cfg(feature = "hir-rust")]
#[test]
fn bytes_to_text_conversion_emits_from_utf8_with_expect() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ b ← |68 69|
  sit _ s ← b ↦ textus
  nota s
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(code.contains("std::str::from_utf8("), "expected from_utf8, got:\n{code}");
    assert!(
        code.contains("faber::trap::some(std::str::from_utf8(")
            && code.contains("faber::Trap::Conversion(\"list<b8>\", \"text\")"),
        "expected expect, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn bytes_to_text_conversion_with_recovery_emits_unwrap_or() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit _ b ← |ff|
  sit _ s ← b ↦ textus ⊥ "?"
  nota s
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains(".map(|s| s.to_owned()).unwrap_or("),
        "expected unwrap_or, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn ascii_bytes_conversion_emits_correct_lowering() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit _ a ← 'hi'
  sit _ b ← a ↦ lista<b8>
  sit _ back ← b ↦ ascii
  nota back
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains(".to_textus().into_bytes()"),
        "expected ascii→octeti lowering, got:\n{code}"
    );
    assert!(
        code.contains("faber::Ascii::try_from_bytes("),
        "expected octeti→ascii lowering, got:\n{code}"
    );
}

// ── scalar conversion ──

#[cfg(feature = "hir-rust")]
#[test]
fn float_to_integer_conversion_emits_checked_truncation() {
    // D1.11: float → integer `↦ via trunc` truncates toward zero and fails when the value is
    // NaN, ±Inf, or out of the target range — never a saturating `as` cast.
    let session = test_session_la(Target::HirRust);
    let source = "incipit { sit _ n ← 3.7 ↦ numerus via trunc }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(code.contains(".trunc()"), "expected truncation, got:\n{code}");
    assert!(code.contains("is_finite()"), "expected NaN/Inf check, got:\n{code}");
    assert!(
        code.contains("TryFrom<i128>"),
        "expected checked range conversion, got:\n{code}"
    );
    assert!(
        code.contains("faber::Trap::OutOfRange(\"float\", \"integer\")"),
        "expected the runner's failure text, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn float_to_boolean_conversion_emits_nonzero_check() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit { sit _ b ← 1.5 ↦ bivalens }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(code.contains(" != 0.0"), "expected nonzero check, got:\n{code}");
}

#[cfg(feature = "hir-rust")]
#[test]
fn boolean_to_integer_conversion_emits_bool_cast() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit { sit _ n ← verum ↦ numerus }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(code.contains(" as i64"), "expected bool cast, got:\n{code}");
}

#[cfg(feature = "hir-rust")]
#[test]
fn boolean_to_float_conversion_emits_conditional_literals() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit { sit _ f ← verum ↦ fractus }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains("if ") && code.contains("{ 1.0 as f64 } else { 0.0 as f64 }"),
        "expected conditional fractus lowering, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn ascii_to_boolean_conversion_parses_the_locale_words() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit { sit _ b ← 'hi' ↦ bivalens }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains("\"verum\" => true")
            && code.contains("\"falsum\" => false")
            && code.contains("::Conversion(\"text\", \"bivalens\")"),
        "expected the code locale's true/false words and failure arm, got:\n{code}"
    );
    assert!(!code.contains(".is_empty()"), "text truthiness is retired, got:\n{code}");
}

#[cfg(feature = "hir-rust")]
#[test]
fn instant_narrow_conversion_emits_precision_conversion() {
    let session = test_session_la(Target::HirRust);
    let source = "functio narrow(instans<ns> t) → instans { redde t ↦ instans }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains(".ad_praecisionem(faber::InstansPraecisio::Secunda)"),
        "expected instans narrowing via ad_praecisionem, got:\n{code}"
    );
}

// ── value conversion codegen ──

#[cfg(feature = "hir-rust")]
#[test]
fn value_to_list_conversion_emits_from_value() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit valor v ← [1, 2, 3]
  sit lista<numerus> xs ← v ↦ lista<numerus>
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains("<Vec<i64> as faber::FromValor>::from_valor"),
        "expected valor lista extraction, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn value_to_map_conversion_emits_from_value() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit valor v ← { "a": 1 } ↦ valor
  sit tabula<textus, numerus> m ← v ↦ tabula<textus, numerus>
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains("<std::collections::HashMap<String, i64> as faber::FromValor>::from_valor"),
        "expected valor tabula extraction, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn class_to_value_conversion_emits_map_boxing() {
    let session = test_session_la(Target::HirRust);
    let source = r"genus Point { varia numerus x varia numerus y }
incipit {
  sit Point pt ← Point { x = 1, y = 2 }
  sit valor v ← pt ↦ valor
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains("faber::Valor::Tabula") && code.contains("faber::Valor::from(__s.x"),
        "expected genus tabula boxing, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn list_to_value_conversion_emits_from() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit lista<numerus> xs ← [1, 2]
  sit valor v ← xs ↦ valor
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains("faber::Valor::from("),
        "expected lista valor boxing, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn bytes_to_value_conversion_emits_byte_list_boxing() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit lista<b8> bytes ← |de ad|
  sit valor v ← bytes ↦ valor
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains("into_iter().map(|__b| __b as i64).collect::<Vec<i64>>()"),
        "expected octeti valor byte-list boxing, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn value_to_integer_conversion_emits_from_value() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit valor v ← 42
  sit numerus n ← v ↦ numerus
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains("<i64 as faber::FromValor>::from_valor")
            && code.contains("faber::Trap::Conversion(\"value\", \"integer\")"),
        "expected valor numerus extraction, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn value_to_float_conversion_emits_from_value_with_widen() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit valor v ← 7
  sit fractus f ← v ↦ fractus
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains("<f64 as faber::FromValor>::from_valor"),
        "expected valor fractus extraction, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn value_to_bytes_conversion_emits_bytes_match() {
    let session = test_session_la(Target::HirRust);
    let source = r#"
incipit {
    # Ruling 2026-10-10 (222376cb-4): a bare empty `{}` at an infer slot is
    # the double hole, so the valor source carries a typed cell.
    sit valor body ← { "k": 1 } ↦ valor
    sit lista<b8> bytes ← body ↦ lista<b8>
    nota bytes.longitudo()
}
"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains("faber::Valor::Octeti(__bytes)")
            && code.contains("faber::Trap::Other(\"value to list<b8> conversion failed\")"),
        "expected valor octeti extraction, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn value_to_text_conversion_emits_from_value() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit valor v ← "1979-05-27T07:32:00Z"
  sit textus s ← v ↦ textus
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains("<String as faber::FromValor>::from_valor"),
        "expected valor textus extraction, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn value_to_integer_conversion_with_recovery_emits_unwrap_or() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit valor v ← "bad"
  sit numerus n ← v ↦ numerus ⊥ 0
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains("<i64 as faber::FromValor>::from_valor") && code.contains(".unwrap_or("),
        "expected valor extraction with ⊥ recovery, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn value_to_instant_conversion_emits_try_from_value() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit valor v ← "1979-05-27T07:32:00Z"
  sit instans<ms> t ← v ↦ instans<ms>
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains("faber::Instans::try_from_valor") && code.contains("faber::InstansPraecisio::Millisecunda"),
        "expected valor extraction with target precision, got:\n{code}"
    );
}

#[test]
fn instant_fine_to_coarse_assignment_rejects_without_conversion() {
    let session = test_session_la(Target::HirRust);
    crate::test_support::assert_compile_fails_with_id(
        &session,
        "test.fab",
        "functio borrow(instans<ns> fine) → vacuum {\n  sit instans coarse ← fine\n}",
        crate::diagnostics::DiagnosticId::ExpressionTypeMismatch,
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn scalar_text_order_emits_str_compare() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit { si 'a' ≼ 'z' { nota \"ok\" } }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains("AsRef::<str>::as_ref("),
        "expected str text compare emit, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn whole_string_text_order_emits_str_compare() {
    // D1.6: UTF-8 byte order is code-point order, so `&str` compare is exact.
    let session = test_session_la(Target::HirRust);
    let source = "functio prior(textus a, textus b) → bivalens { redde a ≺ b }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains("AsRef::<str>::as_ref(") && !code.contains("unicode_scalar_value"),
        "expected str text compare emit, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn instant_cross_precision_compare_emits_partial_cmp_at_coarser() {
    let session = test_session_la(Target::HirRust);
    let source = "functio before(instans<ns> fine, instans<ms> coarse) → bivalens { redde fine ≺ coarse }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains(".partial_cmp_at_coarser("),
        "expected coarser-precision instans compare, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn instant_cross_precision_approx_eq_emits_partial_cmp_at_coarser() {
    let session = test_session_la(Target::HirRust);
    let source = "functio same(instans<ns> fine, instans<ms> coarse) → bivalens { redde fine ≅ coarse }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains(".partial_cmp_at_coarser(") && code.contains("std::cmp::Ordering::Equal"),
        "expected coarser-precision instans approx-eq compare, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn instant_cross_precision_approx_not_eq_emits_partial_cmp_at_coarser() {
    let session = test_session_la(Target::HirRust);
    let source = "functio differ(instans<ns> fine, instans<ms> coarse) → bivalens { redde fine ≇ coarse }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains(".partial_cmp_at_coarser(") && code.contains("!= Some(std::cmp::Ordering::Equal)"),
        "expected coarser-precision instans approx-not-eq compare, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn instant_to_text_conversion_emits_to_rfc3339() {
    let session = test_session_la(Target::HirRust);
    let source = "functio wire(instans t) → textus { redde t ↦ textus }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains(".to_rfc3339()"),
        "expected precision-honoring instans wire emit, got:\n{code}"
    );
}

// ── collection conversion ──

#[cfg(feature = "hir-rust")]
#[test]
fn list_to_set_conversion_emits_hashset_collect() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit { sit _ s ← [1, 2, 2] ↦ copia<numerus> }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains(".into_iter().collect::<HashSet<_>>()"),
        "expected HashSet collect, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn set_to_list_conversion_emits_vec_collect() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  varia copia<numerus> s ← vacua\n  s.adde(1)\n  sit _ xs ← s ↦ lista<numerus>\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains(".iter().cloned().collect::<Vec<_>>()"),
        "expected Vec collect, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn named_list_to_set_conversion_clones_source_before_consuming() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  sit lista<numerus> xs ← [1, 2, 2]\n  sit _ s ← xs ↦ copia<numerus>\n  sit _ n ← xs.longitudo()\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains("xs.clone().into_iter().collect::<HashSet<_>>()"),
        "a named lista source must be read, not moved, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn named_set_to_list_conversion_clones_source_before_consuming() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  varia copia<numerus> s ← vacua\n  s.adde(1)\n  sit _ xs ← s ↦ lista<numerus>\n  sit _ ys ← s ↦ lista<numerus>\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert_eq!(
        code.matches("s.iter().cloned().collect::<Vec<_>>()")
            .count(),
        2,
        "a named copia source must be read, not moved, got:\n{code}"
    );
}

#[cfg(feature = "hir-swift")]
#[test]
fn list_set_conversion_emits_swift_set_and_array_initializers() {
    let session = test_session_la(Target::HirSwift);
    let source = "incipit {\n  sit lista<numerus> xs ← [1, 2, 2]\n  sit copia<numerus> s ← xs ↦ copia<numerus>\n  sit lista<numerus> ys ← s ↦ lista<numerus>\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let Some(crate::Output::Swift(output)) = result.output else {
        panic!("expected Swift output");
    };
    let code = output.code;
    assert!(code.contains("= Set(l_xs)"), "expected Set(l_xs), got:\n{code}");
    assert!(code.contains("= Array(l_s)"), "expected Array(l_s), got:\n{code}");
    assert!(!code.contains("as!"), "no trapping cast, got:\n{code}");
}

#[cfg(feature = "hir-rust")]
#[test]
fn rvalue_list_to_set_conversion_moves_without_clone() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit { sit _ s ← [1, 2, 2] ↦ copia<numerus> }";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        !code.contains(".clone().into_iter()"),
        "an rvalue source needs no duplicate, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn tensor_to_list_conversion_emits_flatten() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  sit tensor<numerus, []> t ← vacua\n  sit _ xs ← t ↦ lista<numerus>\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(code.contains(".planata()"), "expected planata flatten, got:\n{code}");
}

fn assert_list_to_tensor_conversion_rust_emit(source: &str, must_contain: &[&str], must_not_contain: &[&str]) {
    let session = test_session_la(Target::HirRust);
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    for needle in must_contain {
        assert!(code.contains(needle), "expected `{needle}` in:\n{code}");
    }
    for needle in must_not_contain {
        assert!(!code.contains(needle), "did not expect `{needle}` in:\n{code}");
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn list_to_tensor_conversion_emits_structure() {
    assert_list_to_tensor_conversion_rust_emit(
        "incipit { sit _ t ← [1, 2, 3] ↦ tensor<numerus, [3]> }",
        &["::structa(", "&[3]"],
        &[".len() as i64"],
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn shaped_list_to_tensor_conversion_emits_literal_shape() {
    assert_list_to_tensor_conversion_rust_emit(
        "incipit { sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0]\n  sit tf32[2, 2] t ← flat ↦ tf32[2, 2] }",
        &["::structa(", "&[2, 2]"],
        &[".len() as i64"],
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn rectangular_list_literal_to_tensor_conversion_emits_flat_structure() {
    assert_list_to_tensor_conversion_rust_emit(
        "incipit { sit tf32[2, 2] t ← [[1.0, 2.0], [3.0, 4.0]] ↦ tf32[2, 2] }",
        &["let f0 = vec![1.0, 2.0, 3.0, 4.0]", "::structa(f0, &[2, 2])"],
        &[],
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn map_to_list_keys_conversion_emits_keys_cloned() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit tabula<textus, numerus> m ← { "a": 1, "b": 2 }
  sit _ ks ← m ↦ lista<textus>
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains(".keys().cloned().collect::<Vec<_>>()"),
        "expected keys projection, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn map_to_list_values_conversion_emits_values_cloned() {
    let session = test_session_la(Target::HirRust);
    let source = r#"incipit {
  sit tabula<textus, numerus> m ← { "a": 1, "b": 2 }
  sit _ vs ← m ↦ lista<numerus>
}"#;
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains(".values().cloned().collect::<Vec<_>>()"),
        "expected values projection, got:\n{code}"
    );
}

// ── tensor element width lattice ──

#[cfg(feature = "hir-rust")]
#[test]
fn tensor_integer_to_float_conversion_emits_convert_elements() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  sit tensor<numerus, []> a ← vacua\n  sit _ b ← a ↠ fractus\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains(".convert_elements(|v: i64| v as f64)"),
        "expected element-wise tensor widen, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn tensor_float_to_integer_conversion_emits_convert_elements() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  sit tensor<fractus, []> b ← vacua\n  sit _ a ← b ↠ numerus via trunc\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains(".try_convert_elements(|v: f64|") && code.contains("i64::try_from(n as i128)"),
        "expected element-wise tensor narrow, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn tensor_integer_i32_to_i64_conversion_emits_convert_elements() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  sit tensor<i32, []> a ← vacua\n  sit _ b ← a ↠ i64\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    assert!(
        code.contains(".convert_elements(|v: i32| v as i64)"),
        "expected sized element-wise tensor widen, got:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn tensor_element_width_lattice_codegen_matrix() {
    let session = test_session_la(Target::HirRust);
    for from in crate::semantic::tensor_element_lattice::SPECS {
        for to in crate::semantic::tensor_element_lattice::SPECS {
            if !crate::semantic::tensor_element_lattice::needs_convert_elements(
                &mut crate::semantic::TypeTable::new(),
                from,
                to,
            ) {
                continue;
            }
            let case = format!("{}_to_{}", from.label, to.label);
            let source = crate::semantic::tensor_element_lattice::shaped_conversion_source(from, to);
            let result = compile(&session, "test.fab", &source, ModuleCompileRequest::default());
            assert!(result.success(), "{case}: {:?}", result.diagnostics);
            let code = super::rust_output(result).code;
            let widen = format!(".convert_elements(|v: {}| v as {})", from.rust, to.rust);
            let store = format!(
                ".convert_elements(|v: {}| faber::exact::store::<{}>(i128::from(v), ",
                from.rust, to.rust
            );
            assert!(
                code.contains(&widen)
                    || code.contains(&store)
                    || (from.rust.starts_with('f') && code.contains(&format!("{}::try_from(n as i128)", to.rust))),
                "{case}: expected {widen:?} or {store:?} in:\n{code}"
            );
        }
    }
}

// ── static ascription ──

#[cfg(feature = "hir-rust")]
#[test]
fn rename_static_ascription_emits_as_cast() {
    let session = test_session_la(Target::HirRust);
    let source = r"incipit {
  sit f32 n ← 1.5
  sit _ f ← n ∷ fractus
  nota f
}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success(), "{:?}", result.diagnostics);
    let output = super::rust_output(result);
    assert!(output.code.contains(" as f64"));
}

// ── roundtrip through faber codegen ──

#[test]
#[cfg(feature = "hir-faber")]
fn conversion_glyph_form_roundtrips_through_faber_codegen() {
    let source = r#"incipit {
  sit _ n ← "22" ↦ numerus
  nota n
}"#;
    let result = super::faber_emit("test.fab", source);

    assert!(result.success());
    let Some(output) = result.output else {
        panic!("expected faber output");
    };
    assert!(output.code.contains("↦ numerus"));
}

#[test]
#[cfg(feature = "hir-faber")]
fn conversion_with_recovery_roundtrips_through_faber_codegen() {
    let source = r#"incipit {
  sit _ n ← "bad" ↦ numerus ⊥ 0
  nota n
}"#;
    let result = super::faber_emit("test.fab", source);

    assert!(result.success());
    let Some(output) = result.output else {
        panic!("expected faber output");
    };
    assert!(output.code.contains("↦ numerus ⊥ 0"));
}
