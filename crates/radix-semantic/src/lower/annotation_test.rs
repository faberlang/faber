//! `@ radix typus` allowed-domain validation: a member must be a concrete
//! type. A compound member that holds `ignotum` is no more concrete than a
//! bare `ignotum`, whichever collection wraps it.

use crate::test_support::{analyze_source_la, assert_rejects_with_id_la};

/// One generic loader whose `T` domain is `textus` plus `MEMBER`.
fn domain_source(member: &str) -> String {
    let template = "\
@ radix typus T in textus MEMBER
functio load<T>(T value) → T {
    redde value
}
";
    template.replace("MEMBER", member)
}

fn assert_member_is_not_concrete(member: &str) {
    assert_rejects_with_id_la(
        &domain_source(member),
        radix_diagnostics::DiagnosticId::RadixTypeAllowedTypeNotConcrete,
    );
}

fn assert_member_is_concrete(member: &str) {
    let fixture = analyze_source_la(&domain_source(member));
    assert!(
        fixture
            .diagnostics
            .iter()
            .all(|diagnostic| diagnostic.diagnostic_id
                != Some(radix_diagnostics::DiagnosticId::RadixTypeAllowedTypeNotConcrete)),
        "{member} is concrete: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn list_holding_unknown_is_not_concrete() {
    assert_member_is_not_concrete("lista<ignotum>");
}

#[test]
fn queue_holding_unknown_is_not_concrete() {
    assert_member_is_not_concrete("queue<ignotum>");
}

#[test]
fn stack_holding_unknown_is_not_concrete() {
    assert_member_is_not_concrete("stack<ignotum>");
}

#[test]
fn bounded_queue_holding_unknown_is_not_concrete() {
    assert_member_is_not_concrete("queue<ignotum, magnitudo 8>");
}

#[test]
fn bounded_stack_holding_unknown_is_not_concrete() {
    assert_member_is_not_concrete("stack<ignotum, magnitudo 8>");
}

#[test]
fn ledger_holding_unknown_is_not_concrete() {
    assert_member_is_not_concrete("tabulae<textus, ignotum>");
}

#[test]
fn concrete_collections_stay_admitted() {
    for member in [
        "queue<textus>",
        "stack<textus>",
        "queue<textus, magnitudo 8>",
        "stack<textus, magnitudo 8>",
        "tabulae<textus, signatus>",
    ] {
        assert_member_is_concrete(member);
    }
}

#[test]
fn shader_contract_annotation_promotes_only_single_string() {
    let fixture = analyze_source_la(
        r#"
@ shader_contract "vertex_layout"
functio good() → bivalens { redde verum }
@ shader_contract "vertex_layout" "extra"
functio multiple() → bivalens { redde verum }
@ shader_contract
functio empty() → bivalens { redde verum }
@ shader_contract { role = "vertex_layout" }
functio braced() → bivalens { redde verum }
@ shader_contract vertex_layout
functio other() → bivalens { redde verum }
"#,
    );
    let hir = fixture.hir.as_ref().expect("lowered HIR");
    let annotations: Vec<_> = hir.items.iter().map(|item| &item.annotations[0]).collect();
    assert_eq!(annotations.len(), 5);
    let good = annotations[0];
    assert_eq!(
        fixture
            .interner
            .resolve(good.shader_contract_role(&fixture.interner).unwrap()),
        "vertex_layout"
    );
    assert_eq!(good.fields.len(), 1);
    assert!(good.raw_args.is_empty());
    assert!(!good.has_unpromoted_args);
    assert!(
        annotations[1]
            .shader_contract_role(&fixture.interner)
            .is_none()
    );
    assert_eq!(annotations[1].raw_args.len(), 2);
    assert!(annotations[1].has_unpromoted_args);
    assert!(annotations[2].raw_args.is_empty());
    assert!(!annotations[2].has_unpromoted_args);
    assert!(
        annotations[3]
            .shader_contract_role(&fixture.interner)
            .is_none()
    );
    assert!(!annotations[3].has_unpromoted_args);
    assert!(
        annotations[4]
            .shader_contract_role(&fixture.interner)
            .is_none()
    );
    assert_eq!(annotations[4].raw_args.len(), 1);
    assert!(annotations[4].has_unpromoted_args);
}
