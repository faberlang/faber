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
