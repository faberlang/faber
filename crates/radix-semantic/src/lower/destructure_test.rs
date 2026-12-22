//! design note / design note: destructuring evaluates its initializer once and binds the
//! rest name to the tail, never the whole value. Also pins the `ex` extraction
//! run and the `requirit` / `reice` guard desugar shapes.

use crate::test_support;
use radix_hir::{
    HirDestructurePattern, HirExpression, HirExpressionKind, HirItemKind, HirLiteral, HirLocal,
    HirStatementKind, HirUnOp, visit::HirVisitor,
};

const PAR: &str = "functio par() → lista<signatus> {\n    redde [7, 8, 9]\n}\n";

fn entry_locals(unit: &test_support::AnalyzedFixture) -> Vec<&HirLocal> {
    let hir = unit.hir.as_ref().expect("hir");
    let entry = hir.entry.as_ref().expect("entry");
    entry
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) => Some(local),
            _ => None,
        })
        .collect()
}

fn local<'u>(
    unit: &'u test_support::AnalyzedFixture,
    locals: &[&'u HirLocal],
    name: &str,
) -> &'u HirLocal {
    locals
        .iter()
        .copied()
        .find(|local| unit.interner.resolve(local.name) == name)
        .unwrap_or_else(|| panic!("local `{name}` missing"))
}

/// Count free-function calls in the entry block.
fn entry_call_count(unit: &test_support::AnalyzedFixture) -> usize {
    struct Calls(usize);
    impl HirVisitor for Calls {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Call(..)) {
                self.0 += 1;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let entry = unit
        .hir
        .as_ref()
        .expect("hir")
        .entry
        .as_ref()
        .expect("entry");
    let mut calls = Calls(0);
    for stmt in &entry.statements {
        calls.visit_stmt(stmt);
    }
    calls.0
}

#[test]
fn array_destructuring_calls_initializer_once() {
    let unit = test_support::analyze_ok_la(&format!(
        "{PAR}incipit {{\n    sit [a, b, ceteri r] ← par()\n    nota a + b\n    nota r\n}}\n"
    ));
    assert_eq!(entry_call_count(&unit), 1);
}

#[test]
fn object_destructuring_calls_initializer_once() {
    let unit = test_support::analyze_ok_la(
        "genus Punctum {\n    varia signatus x\n    varia signatus y\n}\nfunctio fac() → Punctum {\n    redde Punctum { x = 1, y = 2 }\n}\nincipit {\n    sit {x, y} ← fac()\n    nota x + y\n}\n",
    );
    assert_eq!(entry_call_count(&unit), 1);
}

#[test]
fn array_rest_binds_the_tail() {
    let unit = test_support::analyze_ok_la(
        "incipit {\n    sit [caput, ceteri cauda] ← [1, 2, 3, 4, 5]\n    nota caput\n    nota cauda\n}\n",
    );
    let locals = entry_locals(&unit);
    let cauda = local(&unit, &locals, "cauda");
    let call = discharged_tail_call(cauda.init.as_ref().expect("rest init"), "cauda");
    let HirExpressionKind::MethodCall(_, method, _, args, _) = &call.kind else {
        panic!("rest must read a tail, got {:?}", call.kind);
    };
    assert_eq!(unit.interner.resolve(*method), "omissa");
    assert!(matches!(
        args.as_slice(),
        [arg] if matches!(arg.expr.kind, HirExpressionKind::Literal(HirLiteral::Int(1)))
    ));
}

#[test]
fn rest_after_holes_skips_every_authored_position() {
    let unit = test_support::analyze_ok_la(
        "incipit {\n    sit _ xs ← [1, 2, 3, 4]\n    sit [?, b, ceteri r] ← xs\n    nota b\n    nota r\n}\n",
    );
    let locals = entry_locals(&unit);
    let r = local(&unit, &locals, "r");
    let call = discharged_tail_call(r.init.as_ref().expect("rest init"), "r");
    let HirExpressionKind::MethodCall(_, _, _, args, _) = &call.kind else {
        panic!("rest must read a tail, got {:?}", call.kind);
    };
    assert!(matches!(
        args[0].expr.kind,
        HirExpressionKind::Literal(HirLiteral::Int(2))
    ));
}

/// Look through the generated `⊥` empty-tail discharge to the `omissa` read.
fn discharged_tail_call<'u>(init: &'u HirExpression, name: &str) -> &'u HirExpression {
    let HirExpressionKind::CallDefault { body, default, .. } = &init.kind else {
        panic!(
            "rest `{name}` must carry its own default, got {:?}",
            init.kind
        );
    };
    assert!(
        matches!(default.kind, HirExpressionKind::Array(ref elements) if elements.is_empty()),
        "rest `{name}` defaults to the empty tail"
    );
    body.expr.as_deref().expect("discharged tail read")
}

#[test]
fn function_scope_rest_carries_its_own_discharge() {
    // Outside the module-entry frame the failable `omissa` row admits no
    // handler-free call; the generated rest read discharges its own alternate
    // exit, so a plain function destructures without authored recovery.
    let unit = test_support::analyze_ok_la(
        "functio finis(lista<signatus> xs) → lista<signatus> {\n    sit [?, ceteri cauda] ← xs\n    redde cauda\n}\n",
    );
    let body = unit
        .hir
        .as_ref()
        .expect("hir")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(function) => function.body.as_ref(),
            _ => None,
        })
        .expect("function body");
    let cauda = body
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) => Some(local),
            _ => None,
        })
        .find(|local| unit.interner.resolve(local.name) == "cauda")
        .expect("rest local");
    let call = discharged_tail_call(cauda.init.as_ref().expect("rest init"), "cauda");
    let HirExpressionKind::MethodCall(_, method, _, args, _) = &call.kind else {
        panic!("rest must read a tail, got {:?}", call.kind);
    };
    assert_eq!(unit.interner.resolve(*method), "omissa");
    assert!(matches!(
        args.as_slice(),
        [arg] if matches!(arg.expr.kind, HirExpressionKind::Literal(HirLiteral::Int(1)))
    ));
}

#[test]
fn place_subject_is_not_hoisted_and_call_subject_is() {
    let unit = test_support::analyze_ok_la(&format!(
        "{PAR}incipit {{\n    sit _ xs ← [1, 2]\n    sit [a, b] ← xs\n    sit [c, d] ← par()\n    nota a + b + c + d\n}}\n"
    ));
    let facts = &unit.presentation.bindings.destructures;
    assert_eq!(facts.len(), 2);
    assert!(!facts[0].hoisted);
    assert_eq!(facts[0].stmt_ids.len(), 2);
    assert!(facts[1].hoisted);
    assert_eq!(facts[1].stmt_ids.len(), 3);
    assert!(matches!(
        &facts[1].pattern,
        HirDestructurePattern::Array { elements, rest: None } if elements.len() == 2
    ));
}

#[test]
fn from_extraction_binds_each_field_and_the_rest_as_a_record() {
    let unit = test_support::analyze_ok_la(
        "genus Punctum {\n    varia signatus x\n    varia signatus y\n}\nincipit {\n    sit Punctum p ← Punctum { x = 1, y = 2 }\n    ex p sit x, ceteri r\n}\n",
    );
    let locals = entry_locals(&unit);
    let x = local(&unit, &locals, "x");
    assert!(matches!(
        &x.init,
        Some(HirExpression {
            kind: HirExpressionKind::Field(_, _),
            ..
        })
    ));
    let r = local(&unit, &locals, "r");
    let Some(HirExpression {
        kind: HirExpressionKind::Ascribe { target, .. },
        ..
    }) = &r.init
    else {
        panic!("class rest must construct a record, got {:?}", r.init);
    };
    let radix_types::Type::Record(fields) = unit.result.types.get(*target) else {
        panic!("class rest target must be a record");
    };
    assert_eq!(fields.len(), 1);
    assert!(
        fields
            .keys()
            .any(|field| unit.interner.resolve(*field) == "y")
    );
}

#[test]
fn object_pattern_binds_class_rest_as_a_record() {
    let unit = test_support::analyze_ok_la(
        "genus Punctum {\n    varia signatus x\n    varia signatus y\n}\nincipit {\n    sit Punctum p ← Punctum { x = 1, y = 2 }\n    sit {x, ceteri r} ← p\n    nota x + r.y\n}\n",
    );
    let locals = entry_locals(&unit);
    let r = local(&unit, &locals, "r");
    let Some(HirExpression {
        kind: HirExpressionKind::Ascribe { target, .. },
        ..
    }) = &r.init
    else {
        panic!(
            "object-pattern class rest must construct a record, got {:?}",
            r.init
        );
    };
    let radix_types::Type::Record(fields) = unit.result.types.get(*target) else {
        panic!("object-pattern class rest target must be a record");
    };
    assert_eq!(fields.len(), 1);
    assert!(
        fields
            .keys()
            .any(|field| unit.interner.resolve(*field) == "y")
    );
}

#[test]
fn unannotated_subject_rest_binds_the_whole_subject() {
    let unit = test_support::analyze_ok_la(
        "genus Punctum {\n    varia signatus x\n    varia signatus y\n}\nincipit {\n    sit _ p ← Punctum { x = 1, y = 2 }\n    ex p sit x, ceteri r\n}\n",
    );
    let locals = entry_locals(&unit);
    let r = local(&unit, &locals, "r");
    let Some(HirExpression {
        kind: HirExpressionKind::Path(_),
        ..
    }) = &r.init
    else {
        panic!(
            "rest without a known subject type must read the whole subject, got {:?}",
            r.init
        );
    };
}

#[test]
fn applied_generic_class_rest_uses_substituted_field_types() {
    let unit = test_support::analyze_ok_la(
        "genus Capsa<T> {\n    varia signatus x\n    varia T value\n}\ntypus AliaCapsa<T> = Capsa<T>\nincipit {\n    sit AliaCapsa<textus> c ← Capsa<textus> { x = 1, value = \"hello\" }\n    ex c sit x, ceteri r\n    nota r.value\n}\n",
    );
    let locals = entry_locals(&unit);
    let r = local(&unit, &locals, "r");
    let Some(HirExpression {
        kind: HirExpressionKind::Ascribe { target, .. },
        ..
    }) = &r.init
    else {
        panic!(
            "applied class rest must construct a record, got {:?}",
            r.init
        );
    };
    let radix_types::Type::Record(fields) = unit.result.types.get(*target) else {
        panic!("applied class rest target must be a record");
    };
    let value = fields
        .iter()
        .find_map(|(name, ty)| (unit.interner.resolve(*name) == "value").then_some(*ty))
        .expect("remaining generic field");
    assert!(matches!(
        unit.result.types.get(value),
        radix_types::Type::Primitive(radix_types::Primitive::String)
    ));
}

#[test]
fn from_extraction_calls_its_source_once() {
    let unit = test_support::analyze_ok_la(
        "genus Punctum {\n    varia signatus x\n    varia signatus y\n}\nfunctio fac() → Punctum {\n    redde Punctum { x = 1, y = 2 }\n}\nincipit {\n    ex fac() sit x, y\n    nota x + y\n}\n",
    );
    assert_eq!(entry_call_count(&unit), 1);
}

#[test]
fn from_extraction_with_rest_calls_its_source_once() {
    let unit = test_support::analyze_ok_la(
        "genus Punctum {\n    varia signatus x\n    varia signatus y\n}\nfunctio fac() → Punctum {\n    redde Punctum { x = 1, y = 2 }\n}\nincipit {\n    ex fac() sit x, ceteri r\n    nota x\n    nota r\n}\n",
    );
    assert_eq!(entry_call_count(&unit), 1);
    let locals = entry_locals(&unit);
    let r = local(&unit, &locals, "r");
    let Some(HirExpression {
        kind: HirExpressionKind::Ascribe { target, .. },
        ..
    }) = &r.init
    else {
        panic!("call-source rest must construct a record, got {:?}", r.init);
    };
    let radix_types::Type::Record(fields) = unit.result.types.get(*target) else {
        panic!("call-source rest target must be a record");
    };
    assert_eq!(fields.len(), 1);
    assert!(
        fields
            .keys()
            .any(|field| unit.interner.resolve(*field) == "y")
    );
}

#[test]
fn guard_desugars_requirit_and_reice_to_opposite_if_conditions() {
    let unit = test_support::analyze_ok_la(
        "functio guardia() → signatus ⇥ textus {\n    requirit verum iace \"opus\"\n    reice falsum iace \"vitium\"\n    redde 1\n}\n",
    );
    let hir = unit.hir.as_ref().expect("hir");
    let function = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some(function),
            _ => None,
        })
        .expect("function");
    let si_exprs: Vec<&HirExpression> = function
        .body
        .as_ref()
        .expect("body")
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            HirStatementKind::Expr(expr) if matches!(expr.kind, HirExpressionKind::If { .. }) => {
                Some(expr)
            }
            _ => None,
        })
        .collect();
    assert_eq!(si_exprs.len(), 2);
    assert_eq!(
        unit.presentation
            .exprs
            .ids_with_mark(radix_hir::HirExprMarkKind::GuardIf)
            .count(),
        2
    );
    assert!(si_exprs.iter().all(|expr| {
        unit.presentation
            .exprs
            .has_mark(expr.id, radix_hir::HirExprMarkKind::GuardIf)
    }));
    let not_count = si_exprs
        .iter()
        .filter(|expr| {
            matches!(
                &expr.kind,
                HirExpressionKind::If { cond, .. }
                    if matches!(cond.kind, HirExpressionKind::Unary(HirUnOp::Not, _))
            )
        })
        .count();
    assert_eq!(not_count, 1, "exactly `requirit` negates its condition");
}

#[test]
fn awaited_destructuring_hoists_once_even_for_holes() {
    let unit = test_support::analyze_ok_la(
        "functio par() fiet → lista<signatus> { redde [7, 8] }
incipit fiet { sit [a, b] ← exspecta par()
 sit [?, ?] ← exspecta par()
 nota a + b }",
    );
    let locals = entry_locals(&unit);
    assert_eq!(locals.iter().filter(|local| local.is_await).count(), 2);
    assert_eq!(entry_call_count(&unit), 2);
}

#[test]
fn awaited_object_destructuring_hoists_once() {
    let unit = test_support::analyze_ok_la(
        "genus Punctum { varia signatus x
 varia signatus y }
functio fac() fiet → Punctum { redde Punctum { x = 1, y = 2 } }
incipit fiet { sit {x, y} ← exspecta fac()
 nota x + y }",
    );
    assert_eq!(
        entry_locals(&unit)
            .iter()
            .filter(|local| local.is_await)
            .count(),
        1
    );
    assert_eq!(entry_call_count(&unit), 1);
}

#[test]
fn awaited_holes_keep_await_checks() {
    for (source, id) in [
        (
            "incipit fiet { sit [?, ?] ← exspecta 1 }",
            radix_diagnostics::DiagnosticId::AwaitBindRequiresPromise,
        ),
        (
            "functio par() fiet → lista<signatus> { redde [1, 2] }\nincipit { sit [?, ?] ← exspecta par() }",
            radix_diagnostics::DiagnosticId::AwaitBindRequiresAsyncContext,
        ),
        (
            "functio par() fiet → lista<signatus> ⇥ textus { iace \"bad\" }\nfunctio caller() fiet → vacuum { sit [?, ?] ← exspecta par() }",
            radix_diagnostics::DiagnosticId::AwaitFailableRequiresAlternateExit,
        ),
    ] {
        let errors = test_support::analyze_and_get_diagnostics_la(source);
        assert!(
            errors.iter().any(|error| error.diagnostic_id == Some(id)),
            "{source}: {errors:?}"
        );
    }
}

#[test]
fn genus_rest_keeps_declaration_order_not_interning_order() {
    let unit = test_support::analyze_ok_la(
        "genus Aliud { varia signatus ultimum\n varia signatus medium }\ngenus Plenum { varia signatus primum\n varia signatus medium\n varia signatus ultimum\n varia signatus remotum }\nincipit { sit Plenum p ← Plenum { primum = 1, medium = 2, ultimum = 3, remotum = 4 }\n sit {medium, ceteri r} ← p\n nota r }\n",
    );
    let locals = entry_locals(&unit);
    let rest = local(&unit, &locals, "r");
    let Some(HirExpression {
        kind:
            HirExpressionKind::Ascribe {
                entries: Some(entries),
                ..
            },
        ..
    }) = &rest.init
    else {
        panic!("expected record constructor: {:?}", rest.init);
    };
    let names: Vec<_> = entries
        .iter()
        .map(|entry| match entry.key {
            radix_hir::HirObjectKey::Ident(name) => unit.interner.resolve(name),
            _ => panic!("expected field name"),
        })
        .collect();
    assert_eq!(names, ["primum", "ultimum", "remotum"]);
}

#[test]
fn returned_aliased_genus_rest_keeps_declaration_order() {
    let unit = test_support::analyze_ok_la(
        "genus Aliud { varia signatus ultimum\n varia signatus medium }\ngenus Plenum { varia signatus primum\n varia signatus medium\n varia signatus ultimum }\ntypus Alia = Plenum\nfunctio fac() → Alia { redde Plenum { primum = 1, medium = 2, ultimum = 3 } }\nincipit { ex fac() sit medium, ceteri r\n nota r }\n",
    );
    assert_eq!(entry_call_count(&unit), 1);
    let locals = entry_locals(&unit);
    let rest = local(&unit, &locals, "r");
    let Some(HirExpression {
        kind:
            HirExpressionKind::Ascribe {
                entries: Some(entries),
                ..
            },
        ..
    }) = &rest.init
    else {
        panic!("expected record constructor: {:?}", rest.init)
    };
    let names: Vec<_> = entries
        .iter()
        .map(|entry| match entry.key {
            radix_hir::HirObjectKey::Ident(name) => unit.interner.resolve(name),
            _ => panic!("expected field name"),
        })
        .collect();
    assert_eq!(names, ["primum", "ultimum"]);
}
