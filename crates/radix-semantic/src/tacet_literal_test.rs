//! Semantic coverage for `pass` (`tacet`) as the value literal of type `void` (`vacuum`).

use crate::function_facts::analyze_function_facts;
use crate::test_support::analyze_source_la;
use radix_diagnostics::DiagnosticId;
use radix_hir::{HirItemKind, HirStatementKind};
use radix_types::{Primitive, Type};

#[test]
fn unit_pass_literal_has_void_type_and_discharges_void_fault_recovery() {
    let source = "functio risky(bivalens fail) → vacuum ⇥ textus {\n\
            si fail { iace \"boom\" }\n\
        }\n\
        functio safe_wrapper(bivalens fail) → vacuum {\n\
            sit vacuum unit ← tacet\n\
            risky(fail) ⊥ tacet\n\
            ubi ¬fail ergo risky(falsum) ⊥ tacet secus tacet\n\
        }\n\
        incipit {\n\
            tacet\n\
            safe_wrapper(verum)\n\
        }";
    let fixture = analyze_source_la(source);
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    assert!(
        !fixture
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::DiscardedPureExpression)),
        "unexpected W0066 diagnostic: {:?}",
        fixture.diagnostics
    );

    let hir = fixture.hir.as_ref().expect("hir");
    let facts = analyze_function_facts(hir, &fixture.types);
    let (wrapper_def, wrapper) = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(func)
                if fixture.interner.resolve(func.name) == "safe_wrapper" =>
            {
                Some((item.def_id, func))
            }
            _ => None,
        })
        .expect("safe_wrapper");
    let fact = facts.get(wrapper_def).expect("safe_wrapper fact");
    assert!(
        !fact.may_fail,
        "locally recovered void call must not leave wrapper transitively failable: {fact:?}"
    );

    let body = wrapper.body.as_ref().expect("wrapper body");
    let HirStatementKind::Local(local) = &body.statements[0].kind else {
        panic!("expected local binding");
    };
    let init_ty = local
        .init
        .as_ref()
        .and_then(|expr| expr.ty)
        .expect("initializer type");
    assert_eq!(
        fixture.types.get(init_ty),
        &Type::Primitive(Primitive::Void)
    );
}

#[test]
fn unit_pass_literal_in_non_void_slot_reports_type_mismatch() {
    let source = "incipit {\n    sit signatus x ← tacet\n}";
    let fixture = analyze_source_la(source);
    assert!(
        fixture
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::InitializerAnnotationMismatch)),
        "{:?}",
        fixture.diagnostics
    );
}
