//! MU-1 marker parse, type identity, mixed-spelling, and scalar rejection.

use crate::test_support::{
    analyze_ok_la, analyze_source_with_config, assert_rejects_with_id_la, entry_local_tys,
};
use crate::{PassConfig, SemanticMutability, Type, locale::LocalePack};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn english_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("load English locale pack")
}

#[test]
fn own_and_copy_markers_carry_type_table_facts() {
    let result = analyze_ok_la(
        r"
incipit {
    sit lista<numerus> owned ← own [1]
    sit lista<numerus> copied ← copy [2]
    sit de lista<numerus> shared
    varia in lista<numerus> exclusive
}
",
    );
    let tys = entry_local_tys(&result);
    assert_eq!(tys.len(), 4);
    assert!(matches!(
        result.types.get(tys[0]),
        Type::Ref(SemanticMutability::Own, _)
    ));
    assert!(matches!(
        result.types.get(tys[1]),
        Type::Ref(SemanticMutability::Copy, _)
    ));
    assert!(matches!(
        result.types.get(tys[2]),
        Type::Ref(SemanticMutability::Immutable, _)
    ));
    assert!(matches!(
        result.types.get(tys[3]),
        Type::Ref(SemanticMutability::Mutable, _)
    ));
}

#[test]
fn own_and_copy_remain_identifier_bindings() {
    let _ = analyze_ok_la(
        r"
incipit {
    sit numerus own ← 1
    sit numerus copy ← 2
    nota own
    nota copy
}
",
    );
}

#[test]
fn mut_list_locals_still_parse() {
    // OQ-3: grammar allows mut locals. MU-4's WARN019 is non-fatal.
    let _ = analyze_ok_la(
        r"
incipit {
    varia in lista<numerus> xs
}
",
    );
}

#[test]
fn scalar_access_marker_rejects_at_the_marker() {
    assert_rejects_with_id_la(
        "incipit { sit de numerus x ← 5 }",
        DiagnosticId::ScalarAccessMarker,
    );
    assert_rejects_with_id_la(
        "incipit { varia in numerus x ← 5 }",
        DiagnosticId::ScalarAccessMarker,
    );
    assert_rejects_with_id_la(
        "incipit { sit numerus x ← own 5 }",
        DiagnosticId::ScalarAccessMarker,
    );
    assert_rejects_with_id_la(
        "incipit { sit bivalens flag ← copy verum }",
        DiagnosticId::ScalarAccessMarker,
    );
}

fn assert_rejects_with_id_en(source: &str, expected: DiagnosticId) {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(english_pack());
    let result = analyze_source_with_config(source, config);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.is_error() && diag.diagnostic_id == Some(expected)),
        "expected {expected:?} for:\n{source}\ngot {:?}",
        result.diagnostics
    );
}

#[test]
fn char_rejects_access_markers_across_locals_returns_and_fields() {
    // Locals (English): binding-side ref/mut, value-side copy/own,
    // assignment copy, optional union, and alias to char.
    for source in [
        "main { let char c ← 'a'\n ref char r ← c }",
        "main { let char c ← 'a'\n let ref char r ← c }",
        "main { mut char c ← 'a'\n mut mut char r ← c }",
        "main { let char c ← 'a'\n let char r ← copy c }",
        "main { let char c ← 'a'\n let char r ← own c }",
        "main { let char c ← 'a'\n mut char r ← 'b'\n r ← copy c }",
        "main { let char c ← 'a'\n let ref char ∪ none r ← c }",
        "type Letter = char\nmain { let Letter c ← 'a'\n ref Letter r ← c }",
        "type Letter = char\nmain { let Letter c ← 'a'\n let Letter r ← copy c }",
        "type Letter = char\nmain { let Letter c ← 'a'\n let Letter r ← own c }",
        "type BadRef = ref char",
        "type BadCopy = copy char",
        "type BadOwn = own char",
        // Returns
        "fn f(char c) → ref char { return c }",
        "fn f(char c) → copy char { return c }",
        "fn f(char c) → own char { return c }",
        "fn f(char c) → mut char { return c }",
        // Fields (class and union variant)
        "class Holder { let ref char c }",
        "class Holder { let copy char c }",
        "class Holder { let own char c }",
        "union Tag { One { ref char c } }",
        "union Tag { One { copy char c } }",
        "union Tag { One { own char c } }",
    ] {
        assert_rejects_with_id_en(source, DiagnosticId::ScalarAccessMarker);
    }

    // Latin (`littera`) parity across locals, returns, and fields.
    for source in [
        "incipit { sit littera c ← 'a'\n sit de littera r ← c }",
        "incipit { sit littera c ← 'a'\n varia in littera r ← c }",
        "incipit { sit littera c ← 'a'\n sit littera r ← own c }",
        "incipit { sit littera c ← 'a'\n sit littera r ← copy c }",
        "functio f(littera c) → de littera { redde c }",
        "functio f(littera c) → copy littera { redde c }",
        "functio f(littera c) → own littera { redde c }",
        "genus Capsa { sit de littera c }",
        "genus Capsa { sit copy littera c }",
        "genus Capsa { sit own littera c }",
    ] {
        assert_rejects_with_id_la(source, DiagnosticId::ScalarAccessMarker);
    }
}

#[test]
fn char_parameter_marker_rules_match_int() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(english_pack());
    let accepted = analyze_source_with_config(
        r"
fn overwrite(mut char c) → void {
    c ← 'z'
}
type CharMutFn = (mut char) → void
main {
    mut char c ← 'a'
    overwrite(mut c)
    print c
}
",
        config,
    );
    assert!(
        accepted.is_ok(),
        "mut char parameters must be admitted like int, got {:?}",
        accepted.diagnostics
    );

    // Parameter `ref`, `own` and `copy` markers are rejected on `char`.
    for source in [
        "fn reject(ref char c) → void { return }",
        "type BadRef = (ref char) → char",
        "fn reject(own char c) → void { return }",
        "fn reject(copy char c) → void { return }",
        "type BadOwn = (own char) → void",
        "type BadCopy = (copy char) → void",
    ] {
        assert_rejects_with_id_en(source, DiagnosticId::ScalarAccessMarker);
    }
}

#[test]
fn mixed_spelling_constant_ref_integer_must_reject() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(english_pack());
    let result = analyze_source_with_config("fixum ref numerus a", config);
    assert!(
        !result.is_ok(),
        "mixed-spelling pack discipline must reject, got {:?}",
        result.diagnostics
    );
    assert!(
        result.diagnostics.iter().any(|diag| {
            crate::semantic_spec(diag.kind).code == "SEM008"
                || diag.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UndefinedName)
        }),
        "expected emergent SEM008, got {:?}",
        result.diagnostics
    );
}

#[test]
fn scalar_ref_parameters_reject_across_signature_forms() {
    for source in [
        "fn peek(ref int x) → void {} main {}",
        "fn peek(ref vf32[3] x) → void {} main {}",
        "fn peek(ref mf32[2, 2] x) → void {} main {}",
        "fn peek(ref int ∪ none x) → void {} main {}",
        "fn peek(ref vf32[3] ∪ none x) → void {} main {}",
        "fn peek(ref mf32[2, 2] ∪ none x) → void {} main {}",
        "type Handler = (ref int) → void",
        "main { let _ f ← fn (ref int x) → int ∴ x }",
        "type Number = int\nfn peek(ref Number x) → void {} main {}",
    ] {
        assert_rejects_with_id_en(source, DiagnosticId::ScalarAccessMarker);
    }
}
