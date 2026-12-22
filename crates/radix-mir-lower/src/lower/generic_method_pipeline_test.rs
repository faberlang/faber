#![cfg(feature = "private-tests")]

use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;

#[test]
fn generic_method_on_generic_class_dual_witness_validates() {
    let case = include_str!(
        "../../../../corpus/behavior/generic-params/generic-method-on-generic-class-dual-witness-call-accepts/main.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .replace("importa ex \"norma:console\"\n\n", "")
        .replace("console.out ⇇ ", "scribe ");
    with_lowered_case_mode_and_interner(&source, "la", false, false, |validated, interner| {
        let object = radix_mir_clif::emit_object(validated, interner).expect("CLIF object emission");
        assert!(!object.bytes.is_empty());
    });
}

#[test]
fn generic_method_witnesses_cover_inference_and_zero_arguments() {
    let source = r#"
genus Pair<A, B> {
    functio first<C>(A a, B b, C c) → C { redde c }
    functio zero<C>() → signatus { redde 1 }
    functio forward<C>(A a, B b, C c) → C { redde ego.first<C>(a, b, c) }
}
functio make() → Pair<signatus, textus> { redde Pair {} }
incipit {
    sit Pair<signatus, textus> p ← make()
    sit textus a ← p.first(1, "y", "x")
    sit signatus b ← p.zero<textus>()
    sit textus d ← p.forward<textus>(1, "y", "z")
    nota a
    nota b
    nota d
}
"#;
    with_lowered_case_mode_and_interner(source, "la", false, false, |validated, interner| {
        assert!(
            !radix_mir_clif::emit_object(validated, interner)
                .expect("CLIF emission")
                .bytes
                .is_empty()
        );
    });
}
