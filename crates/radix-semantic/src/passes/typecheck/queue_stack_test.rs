#![cfg(feature = "private-tests")]
//! C1 pins for queue and stack declaration surfaces.
//!
//! Runtime receiver behavior, including the settled bounded-push `⇥` exit and
//! empty-pop `T ∪ nihil` result, belongs to C2/C4. These tests only prove that
//! the type declarations lower to distinct unbounded/bounded semantic kinds.

use crate::test_support::{analyze_ok_la, assert_rejects_with_id_la};
use crate::{IndexExpr, Type};
use radix_diagnostics::DiagnosticId;
use radix_hir::HirItemKind;

#[test]
fn queue_and_stack_declarations_lower_to_distinct_kinds() {
    let unit =
        analyze_ok_la("functio f(queue<signatus> q, stack<textus, magnitudo 4> s) → vacuum {}");
    let hir = unit.hir.as_ref().expect("HIR");
    let item = hir.items.first().expect("function item");
    let HirItemKind::Function(function) = &item.kind else {
        panic!("expected function item, got {:?}", item.kind);
    };
    assert_eq!(function.params.len(), 2);

    assert!(matches!(
        unit.types.get(function.params[0].ty),
        Type::Queue(element)
            if unit.types.equals(*element, unit.types.primitive(crate::Primitive::Int))
    ));
    assert!(matches!(
        unit.types.get(function.params[1].ty),
        Type::BoundedStack { element, capacity }
            if unit.types.equals(*element, unit.types.primitive(crate::Primitive::String))
                && matches!(unit.types.get_index(*capacity), IndexExpr::Literal(4))
    ));
}

#[test]
fn bounded_queue_and_stack_push_use_alternate_exit_but_pop_stays_nullable() {
    for source in [
        r"functio queue_push(varia queue<signatus, magnitudo 2> q) → vacuum {
    varia queue<signatus, magnitudo 2> values ← exemplum q
    values.appende(1)
}",
        r#"functio stack_push(varia stack<textus, magnitudo 2> s) → vacuum {
    varia stack<textus, magnitudo 2> values ← exemplum s
    values.appende("top")
}"#,
    ] {
        assert_rejects_with_id_la(
            source,
            radix_diagnostics::DiagnosticId::FailableCallRequiresHandler,
        );
    }
    crate::test_support::assert_accepts_la(
        r"functio queue_pop(varia queue<signatus, magnitudo 2> q) → signatus ∪ nihil {
    varia queue<signatus, magnitudo 2> values ← exemplum q
    redde values.decapita()
}

functio stack_pop(varia stack<textus, magnitudo 2> s) → textus ∪ nihil {
    varia stack<textus, magnitudo 2> values ← exemplum s
    redde values.detrahe()
}",
    );
}

#[test]
fn queue_stack_pair_multiply_and_divide_require_the_glyphs() {
    for (source, expected) in [
        (
            "functio f(queue<signatus> a, queue<signatus> b) → queue<signatus> { redde a * b }",
            DiagnosticId::QueueStackMultiplyRequiresGlyph,
        ),
        (
            "functio f(queue<signatus> a, queue<signatus> b) → queue<signatus> { redde a / b }",
            DiagnosticId::QueueStackDivideRequiresGlyph,
        ),
        (
            "functio f(stack<signatus> a, stack<signatus> b) → stack<signatus> { redde a * b }",
            DiagnosticId::QueueStackMultiplyRequiresGlyph,
        ),
        (
            "functio f(stack<signatus> a, stack<signatus> b) → stack<signatus> { redde a / b }",
            DiagnosticId::QueueStackDivideRequiresGlyph,
        ),
        (
            "functio f(queue<signatus, magnitudo 4> a, queue<signatus, magnitudo 2> b) → queue<signatus, magnitudo 2> { redde a * b }",
            DiagnosticId::QueueStackMultiplyRequiresGlyph,
        ),
        (
            "functio f(stack<signatus, magnitudo 4> a, stack<signatus, magnitudo 4> b) → stack<signatus, magnitudo 4> { redde a / b }",
            DiagnosticId::QueueStackDivideRequiresGlyph,
        ),
    ] {
        assert_rejects_with_id_la(source, expected);
    }
}

#[test]
fn queue_stack_hadamard_keeps_kind_and_minimizes_bounded_capacity() {
    let unit = crate::test_support::analyze_ok_la(
        r"functio queue_bounded(queue<signatus, magnitudo 8> a, queue<signatus, magnitudo 3> b) → queue<signatus, magnitudo 3> {
    redde a ⊙ b
}

functio stack_bounded(stack<signatus, magnitudo 2> a, stack<signatus, magnitudo 7> b) → stack<signatus, magnitudo 2> {
    redde a ⊘ b
}",
    );
    let hir = unit.hir.as_ref().expect("HIR");
    let bounded_queue = match &hir.items[0].kind {
        radix_hir::HirItemKind::Function(function) => function.ret_ty.expect("queue return type"),
        other => panic!("expected queue function, got {other:?}"),
    };
    let bounded_stack = match &hir.items[1].kind {
        radix_hir::HirItemKind::Function(function) => function.ret_ty.expect("stack return type"),
        other => panic!("expected stack function, got {other:?}"),
    };
    assert!(matches!(
        unit.types.get(bounded_queue),
        Type::BoundedQueue { .. }
    ));
    assert!(matches!(
        unit.types.get(bounded_stack),
        Type::BoundedStack { .. }
    ));
}

#[test]
fn queue_stack_hadamard_rejects_mixed_kinds_scalars_and_non_numeric_elements() {
    for (source, expected) in [
        (
            "functio f(queue<signatus> q, stack<signatus> s) → queue<signatus> { redde q ⊙ s }",
            DiagnosticId::GlyphOperandsUnsupported,
        ),
        (
            "functio f(queue<signatus> q) → queue<signatus> { redde q ⊙ 2 }",
            DiagnosticId::GlyphOperandsUnsupported,
        ),
        (
            "functio f(queue<textus> q, queue<textus> r) → queue<textus> { redde q ⊙ r }",
            DiagnosticId::GlyphOpNumericElementRequired,
        ),
    ] {
        assert_rejects_with_id_la(source, expected);
    }
}

#[test]
fn queue_stack_arithmetic_preserves_kind_and_minimizes_bounded_capacity() {
    let unit = crate::test_support::analyze_ok_la(
        r"functio queue_bounded(queue<signatus, magnitudo 8> a, queue<signatus, magnitudo 3> b) → queue<signatus, magnitudo 3> {
    redde a + b
}

functio stack_bounded(stack<signatus, magnitudo 2> a, stack<signatus, magnitudo 7> b) → stack<signatus, magnitudo 2> {
    redde a ⊙ b
}",
    );
    let hir = unit.hir.as_ref().expect("HIR");
    let bounded_queue = match &hir.items[0].kind {
        radix_hir::HirItemKind::Function(function) => function.ret_ty.expect("queue return type"),
        other => panic!("expected queue function, got {other:?}"),
    };
    let bounded_stack = match &hir.items[1].kind {
        radix_hir::HirItemKind::Function(function) => function.ret_ty.expect("stack return type"),
        other => panic!("expected stack function, got {other:?}"),
    };
    assert!(matches!(
        unit.types.get(bounded_queue),
        Type::BoundedQueue { capacity, .. }
            if matches!(unit.types.get_index(*capacity), IndexExpr::Literal(3))
    ));
    assert!(matches!(
        unit.types.get(bounded_stack),
        Type::BoundedStack { capacity, .. }
            if matches!(unit.types.get_index(*capacity), IndexExpr::Literal(2))
    ));
}

#[test]
fn queue_stack_arithmetic_rejects_mixed_kinds_and_non_numeric_elements() {
    for source in [
        "functio mixed(queue<signatus> q, stack<signatus> s) → queue<signatus> { redde q + s }",
        "functio text_queue(queue<textus> q, queue<textus> r) → queue<textus> { redde q + r }",
    ] {
        crate::test_support::assert_rejects_with_id_la(
            source,
            radix_diagnostics::DiagnosticId::NumericQueueStackOperatorLaw,
        );
    }
}

#[test]
fn queue_stack_arithmetic_diagnostic_is_localized_in_en_and_la() {
    let diagnostic =
        radix_diagnostics::Diagnostic::from_id_bridged(DiagnosticId::NumericQueueStackOperatorLaw)
            .with_arg("collection", "queue")
            .with_arg("operator", "+");
    for (locale, expected) in [
        (
            "en",
            "numeric queue operator + is elementwise; scalars broadcast on either side, queues must have equal length; mixed queue/stack operands are invalid; use ↦ for explicit width conversion",
        ),
        (
            "la",
            "operator queue numerica + per elementa agit; scalaria utrimque propagantur, queue parem longitudinem requirit; operanda queue/stack mixta invalida sunt; utere ↦ ad latitudinem convertendam",
        ),
    ] {
        let path = crate::locale::workspace_locale_pack_path(locale);
        let pack = crate::locale::LocalePack::from_toml_path(path).expect("locale pack");
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .expect("diagnostic template")
            .expect("SEM011 row");
        assert_eq!(rendered.message, expected, "locale {locale}");
    }
}

#[test]
fn heap_requires_element_before_size_and_direction() {
    for source in [
        "functio f(heap<magnitudo 4, signatus> h) → vacuum {}",
        "functio f(heap<via descendens, signatus> h) → vacuum {}",
        "functio f(heap<signatus, via descendens, magnitudo 4> h) → vacuum {}",
    ] {
        assert_rejects_with_id_la(source, DiagnosticId::HeapGenericOrder);
    }
    crate::test_support::assert_accepts_la(
        "functio f(heap<signatus> a, heap<signatus, via descendens> b, heap<signatus, magnitudo 4> c, heap<signatus, magnitudo 4, via descendens> d) → vacuum {}",
    );
}

#[test]
fn heap_reordered_element_corpus_reports_order_error() {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap();
    for fixture in [
        include_str!("../../../../../corpus/behavior/heap/rejects-element-after-size/main.fab"),
        include_str!(
            "../../../../../corpus/behavior/heap/rejects-element-after-direction/main.fab"
        ),
    ] {
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
        assert!(parsed.success(), "{:?}", parsed.errors);
        let mut config = crate::PassConfig::base();
        config.locale_pack = Some(pack.clone());
        let result = crate::analyze(
            parsed.program.as_ref().unwrap(),
            &config,
            &mut parsed.interner,
        );
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::HeapGenericOrder)),
            "{:?}",
            result.diagnostics
        );
    }
}
