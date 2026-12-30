//! design note closing: `sermo.close()`, the `@ radix contract "closing"` mark,
//! `sermo`'s built-in conformance, and the `closable_in_cycle` warning.
//!
//! Fixtures declare the marked contract locally (the shape norma ships).

use crate::test_support;
use crate::{SemanticErrorKind, WarningKind};

const CLOSABLE: &str = "\
@ radix contract \"closing\"
implendum Closable {
    functio close() → bivalens ⇥ textus
}

functio claude<T implet Closable>(T res) → bivalens ⇥ textus {
    redde res.close()
}

";

fn with_closable(body: &str) -> String {
    format!("{CLOSABLE}{body}")
}

fn cycle_warnings(source: &str) -> Vec<(String, String)> {
    test_support::analyze_source_la(source)
        .diagnostics
        .iter()
        .filter(|diag| diag.kind == SemanticErrorKind::Warning(WarningKind::ClosableInCycle))
        .map(|diag| {
            assert_eq!(
                diag.diagnostic_id,
                Some(radix_diagnostics::DiagnosticId::ClosableInCycle)
            );
            let arg = |name: &str| {
                diag.args
                    .iter()
                    .find(|arg| arg.name == name)
                    .map(|arg| arg.value.clone())
                    .unwrap_or_default()
            };
            (arg("type"), arg("field"))
        })
        .collect()
}

#[test]
fn stream_satisfies_the_closing_contract() {
    test_support::assert_accepts_la(&with_closable(
        "incipit {\n\
         sit sermo s ← ad 'runtime:echo' (\"x\")\n\
         nota claude(s) ⊥ falsum\n\
         }\n",
    ));
}

#[test]
fn record_without_implements_does_not_satisfy_closing() {
    test_support::assert_rejects_with_id_la(
        &with_closable(
            "genus Lapis {\n    varia signatus massa\n}\n\
             incipit {\n\
             nota claude(Lapis { massa = 1 }) ⊥ falsum\n\
             }\n",
        ),
        radix_diagnostics::DiagnosticId::GenericTypeArgBound,
    );
}

#[test]
fn stream_field_on_a_cycle_warns() {
    let warnings = cycle_warnings(
        "genus Nodus {\n    varia Nodus ∪ nihil sequens\n    varia sermo canalis\n}\nincipit {\n    sit sermo s ← ad 'runtime:echo' (1)\n}\n",
    );
    assert_eq!(warnings, vec![("Nodus".to_owned(), "canalis".to_owned())]);
}

#[test]
fn stream_list_on_a_mutual_cycle_warns() {
    let warnings = cycle_warnings(
        "genus A {\n    varia B ∪ nihil b\n    varia lista<sermo> canales\n}\n\
         genus B {\n    varia lista<A> filii\n}\nincipit {\n    sit sermo s ← ad 'runtime:echo' (1)\n}\n",
    );
    assert_eq!(warnings, vec![("A".to_owned(), "canales".to_owned())]);
}

#[test]
fn stream_field_off_a_cycle_does_not_warn() {
    let warnings = cycle_warnings(
        "genus Piscina {\n    varia tabula<textus, sermo> canales\n}\nincipit {\n    sit sermo s ← ad 'runtime:echo' (1)\n}\n",
    );
    assert!(warnings.is_empty(), "{warnings:?}");
}

#[test]
fn closable_record_on_a_cycle_warns() {
    let warnings = cycle_warnings(&with_closable(
        "genus Fasciculus implet Closable {\n    varia Fasciculus ∪ nihil proximus\n\n    \
         functio close() → bivalens ⇥ textus { redde verum }\n}\nincipit {}\n",
    ));
    assert_eq!(
        warnings,
        vec![("Fasciculus".to_owned(), "proximus".to_owned())]
    );
}

#[test]
fn closable_held_through_a_plain_record_on_a_cycle_warns() {
    // A-194: `Tenens` is off the cycle, so its own `canalis` never warns; the
    // owner's field that holds a `Tenens` is the one that must.
    let warnings = cycle_warnings(
        "genus Tenens {\n    varia sermo canalis\n}\n\
         genus Nodus {\n    varia Nodus ∪ nihil sequens\n    varia Tenens t\n}\n\
         incipit {\n    sit sermo s ← ad 'runtime:echo' (1)\n}\n",
    );
    assert_eq!(warnings, vec![("Nodus".to_owned(), "t".to_owned())]);
}

#[test]
fn closable_held_through_a_struct_that_is_itself_cyclic_warns_once() {
    // The cyclic holder reports its own field; the field that merely points
    // at it does not repeat the warning.
    let warnings = cycle_warnings(
        "genus A {\n    varia B ∪ nihil b\n}\n\
         genus B {\n    varia A ∪ nihil a\n    varia sermo canalis\n}\n\
         incipit {\n    sit sermo s ← ad 'runtime:echo' (1)\n}\n",
    );
    assert_eq!(warnings, vec![("B".to_owned(), "canalis".to_owned())]);
}

#[test]
fn failable_promise_of_a_stream_on_a_cycle_warns() {
    // A-195: `fiet<T ⇥ E>` is `PromissumFailable`, not `Promissum`.
    let warnings = cycle_warnings(
        "genus Nodus {\n    varia Nodus ∪ nihil sequens\n    varia fiet<sermo ⇥ textus> f\n}\n\
         incipit {\n    sit sermo s ← ad 'runtime:echo' (1)\n}\n",
    );
    assert_eq!(warnings, vec![("Nodus".to_owned(), "f".to_owned())]);
}

#[test]
fn infallible_promise_of_a_stream_on_a_cycle_warns() {
    let warnings = cycle_warnings(
        "genus Nodus {\n    varia Nodus ∪ nihil sequens\n    varia fiet<sermo> f\n}\n\
         incipit {\n    sit sermo s ← ad 'runtime:echo' (1)\n}\n",
    );
    assert_eq!(warnings, vec![("Nodus".to_owned(), "f".to_owned())]);
}

#[test]
fn intersection_with_the_closing_contract_on_a_cycle_warns() {
    let warnings = cycle_warnings(&with_closable(
        "implendum Aliud {\n    functio aliud() → textus\n}\n\
         genus Nodus {\n    varia Nodus ∪ nihil sequens\n    varia Closable ∩ Aliud x\n}\n\
         incipit {}\n",
    ));
    assert_eq!(warnings, vec![("Nodus".to_owned(), "x".to_owned())]);
}

fn synthetic_field(
    def_id: u32,
    name: radix_lexer::Symbol,
    ty: radix_types::TypeId,
    span: radix_lexer::Span,
) -> radix_hir::HirField {
    radix_hir::HirField {
        def_id: radix_types::DefId(def_id),
        name,
        ty,
        modifier: Some(radix_syntax::FieldModifier::Mut),
        sponte: false,
        annotations: Vec::new(),
        init: None,
        span,
    }
}

fn synthetic_struct_item(
    hir_id: u32,
    def_id: u32,
    name: radix_lexer::Symbol,
    fields: Vec<radix_hir::HirField>,
) -> radix_hir::HirItem {
    radix_hir::HirItem {
        id: radix_types::HirId(hir_id),
        def_id: radix_types::DefId(def_id),
        annotations: Vec::new(),
        kind: radix_hir::HirItemKind::Struct(radix_hir::HirStruct {
            name,
            type_params: Vec::new(),
            fields,
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: radix_lexer::Span::default(),
    }
}

fn collect_cycle_warning_details(
    checker: &super::TypeChecker<'_>,
) -> Vec<(String, String, radix_lexer::Span)> {
    checker
        .errors
        .iter()
        .filter(|diag| diag.kind == SemanticErrorKind::Warning(WarningKind::ClosableInCycle))
        .map(|diag| {
            assert_eq!(
                diag.diagnostic_id,
                Some(radix_diagnostics::DiagnosticId::ClosableInCycle)
            );
            let arg = |name: &str| {
                diag.args
                    .iter()
                    .find(|arg| arg.name == name)
                    .map(|arg| arg.value.clone())
                    .unwrap_or_default()
            };
            (arg("type"), arg("field"), diag.span)
        })
        .collect()
}

#[test]
fn warn_closable_cycles_indexes_first_owner_and_preserves_fallback() {
    use radix_hir::{HirItem, HirItemKind, HirModule, HirTypeAlias};
    use radix_lexer::{Interner, Span};
    use radix_target::Target;
    use radix_types::{DefId, HirId, Type, TypeTable};

    let mut interner = Interner::new();
    let sym_first = interner.intern("First");
    let sym_second = interner.intern("Second");
    let sym_alias = interner.intern("Alias");
    let sym_hidden = interner.intern("Hidden");
    let sym_acyclic = interner.intern("Acyclic");
    let sym_self_edge = interner.intern("next");
    let sym_res_a = interner.intern("res_a");
    let sym_res_b = interner.intern("res_b");
    let sym_res_c = interner.intern("res_c");
    let sym_other = interner.intern("other");

    let mut types = TypeTable::new();
    let closable_def = DefId(1);
    types.closing_contract = Some(closable_def);
    let closable_ty = types.intern(Type::Interface(closable_def));
    let first_ty = types.intern(Type::Struct(DefId(10)));
    let hidden_ty = types.intern(Type::Struct(DefId(20)));

    let span_a = Span::new(10, 15);
    let span_b = Span::new(20, 25);
    let span_c = Span::new(30, 35);

    let hir = HirModule {
        items: vec![
            // First item for DefId(10) wins over the duplicate struct below.
            synthetic_struct_item(
                1,
                10,
                sym_first,
                vec![
                    synthetic_field(101, sym_self_edge, first_ty, Span::new(1, 5)),
                    synthetic_field(102, sym_res_a, closable_ty, span_a),
                    synthetic_field(103, sym_res_b, closable_ty, span_b),
                ],
            ),
            synthetic_struct_item(2, 10, sym_second, Vec::new()),
            // Non-aggregate first item for DefId(20) yields an empty owner name,
            // matching the original `hir.items.iter().find(...).and_then(...)`.
            HirItem {
                id: HirId(3),
                def_id: DefId(20),
                annotations: Vec::new(),
                kind: HirItemKind::TypeAlias(HirTypeAlias {
                    name: sym_alias,
                    type_params: Vec::new(),
                    ty: closable_ty,
                }),
                span: Span::default(),
            },
            synthetic_struct_item(
                4,
                20,
                sym_hidden,
                vec![
                    synthetic_field(201, sym_self_edge, hidden_ty, Span::new(6, 9)),
                    synthetic_field(202, sym_res_c, closable_ty, span_c),
                ],
            ),
            // Acyclic struct holding a closable field must not warn.
            synthetic_struct_item(
                5,
                30,
                sym_acyclic,
                vec![synthetic_field(
                    301,
                    sym_other,
                    closable_ty,
                    Span::new(40, 45),
                )],
            ),
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let resolver = super::Resolver::new();
    let mut checker =
        super::TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker.warn_closable_cycles(&hir);
    assert_eq!(
        collect_cycle_warning_details(&checker),
        vec![
            ("First".to_owned(), "res_a".to_owned(), span_a),
            ("First".to_owned(), "res_b".to_owned(), span_b),
            (String::new(), "res_c".to_owned(), span_c),
        ]
    );

    let mut no_interner = super::TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    no_interner.warn_closable_cycles(&hir);
    assert_eq!(
        collect_cycle_warning_details(&no_interner),
        vec![
            (String::new(), String::new(), span_a),
            (String::new(), String::new(), span_b),
            (String::new(), String::new(), span_c),
        ]
    );
}
