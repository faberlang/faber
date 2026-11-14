//! The C carrier for dynamic JSON-shaped values, and its strict conversion routes.

use crate::test_support::program;

fn emitted_latin_source(body: &str) -> String {
    let source = format!("+++ toml\nlocale = \"la\"\n+++ faber\n{body}\n");
    program("valor_test.fab", &source)
}

#[test]
fn dynamic_literals_use_arena_tagged_nodes_and_runner_display() {
    let code = emitted_latin_source(
        "incipit {\n    sit tabula<textus, valor> tree ← {\"truth\": true, \"items\": [1, \"text\", null, 1.5]}\n    nota tree\n}",
    );
    for fragment in [
        "faber_valor_tabula_new(faber_a",
        "faber_valor_bivalens(faber_a, true)",
        "faber_valor_lista_new(faber_a",
        "faber_valor_numerus(faber_a, INT64_C(1))",
        "faber_valor_textus(faber_a",
        "faber_valor_nihil(faber_a)",
        "faber_valor_fractus(faber_a",
        "faber_valor_show(faber_a",
    ] {
        assert!(code.contains(fragment), "missing {fragment:?}:\n{code}");
    }
}

#[test]
fn a_byte_list_boxes_each_unsigned_byte_as_dynamic_integer() {
    let code = emitted_latin_source(
        "incipit {\n    sit lista<b8> bytes ← |de ad|\n    sit valor boxed ← bytes ↦ valor\n    nota boxed\n}",
    );
    assert!(
        code.contains("faber_valor_lista_new(faber_a, (l_bytes)->len)"),
        "{code}"
    );
    assert!(code.contains("faber_valor_numerus(faber_a"), "{code}");
    assert!(code.contains("(l_bytes)->items[faber_valor_i]"), "{code}");
}

#[test]
fn genus_decode_uses_only_json_nomen_for_wire_keys() {
    let code = emitted_latin_source(
        r#"@ json
genus Payload {
    @ meta { nomen = "wrong" }
    @ json { nomen = "right" }
    varia textus value
}

incipit {
    sit json doc ← { "right": "ok" }
    sit Payload decoded ← doc ↦ Payload
    nota decoded.value
}"#,
    );
    assert!(code.contains("faber_valor_tabula_get"), "{code}");
    assert!(code.contains("\"right\""), "{code}");
    assert!(!code.contains("\"wrong\""), "{code}");
    assert!(code.contains("faber_valor_textus_text"), "{code}");
    assert_eq!(crate::test_support::run_c_code(&code), "ok\n");
}

#[test]
fn valor_to_genus_fills_missing_primitive_fields_with_natural_defaults() {
    let code = emitted_latin_source(
        r#"@ json
genus Payload {
    varia textus id
    varia numerus count
    varia bivalens ok
}

incipit {
    sit valor wide ← { "id": "p1" } ↦ valor
    sit Payload decoded ← wide ↦ Payload
    nota decoded.count
    nota decoded.ok
}"#,
    );
    assert!(code.contains("faber_valor_tabula_get"), "{code}");
    assert!(code.contains("faber_valor_numerus_i64"), "{code}");
    assert!(code.contains("faber_valor_bivalens_bool"), "{code}");
    assert!(code.contains("m_count = INT64_C(0)"), "{code}");
    assert!(code.contains("m_ok = false"), "{code}");
    assert_eq!(crate::test_support::run_c_code(&code), "0\nfalsum\n");
}

#[test]
fn valor_to_instans_uses_recoverable_parser_and_error_channel() {
    let recovery = emitted_latin_source(
        r#"functio parse(valor v, instans epoch) → instans {
    redde v ↦ instans ⊥ epoch
}
incipit {
    sit instans epoch ← "1970-01-01T00:00:00Z" ↦ instans
    sit valor bad ← "not-a-datetime"
    parse(bad, epoch)
}"#,
    );
    assert!(
        recovery.contains("faber_instans_try_from_valor("),
        "{recovery}"
    );
    assert!(
        recovery.contains("if (!faber_instans_try_from_valor"),
        "{recovery}"
    );
    assert!(recovery.contains("= p_epoch;"), "{recovery}");

    let failable = emitted_latin_source(
        r#"functio parse(valor v) → instans ⇥ textus {
    redde v ↦ instans
}"#,
    );
    assert!(
        failable.contains("faber_instans_try_from_valor("),
        "{failable}"
    );
    assert!(failable.contains("faber_fail"), "{failable}");
}

#[test]
fn scalar_dynamic_extraction_checks_the_tag_instead_of_parsing_text() {
    let code = emitted_latin_source(
        "incipit {\n    sit valor dynamicText ← \"5\"\n    nota dynamicText ↦ numerus ⊥ 0\n}",
    );
    assert!(code.contains("faber_valor_numerus_i64"), "{code}");
    assert!(!code.contains("faber_try_text_int"), "{code}");
}

#[test]
fn dynamic_list_and_table_conversions_use_atomic_numeric_extraction() {
    let list = emitted_latin_source(
        "incipit {\n    sit lista<valor> raw ← [\"5\"]\n    sit lista<numerus> parsed ← raw ↦ lista<numerus> ⊥ [0]\n    nota parsed\n}",
    );
    assert!(list.contains("faber_valor_lista_numerus(faber_a"), "{list}");
    assert!(list.contains("faber_list_i64_of"), "{list}");

    let table = emitted_latin_source(
        "incipit {\n    sit tabula<textus, valor> raw ← {\"count\": \"5\"}\n    sit tabula<textus, numerus> fallback ← {\"count\": 0}\n    sit tabula<textus, numerus> parsed ← raw ↦ tabula<textus, numerus> ⊥ fallback\n    nota parsed ↦ lista<numerus>\n}",
    );
    assert!(
        table.contains("faber_valor_tabula_numerus(faber_a"),
        "{table}"
    );
    assert!(table.contains("faber_map_text_i64"), "{table}");
}
