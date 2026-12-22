#![cfg(feature = "private-tests")]
//! Tests for the typecheck pass.
//!
//! Tests are grouped into three categories:
//! - **Source-based** — tests that compile Faber source via the unified harness
//!   (`test_support`) and assert success, failure, or specific diagnostic issues.
//! - **HIR-inspection** — tests that run the full analysis pipeline and then
//!   inspect the typed HIR for post-typecheck properties (e.g., inferred return
//!   types).
//! - **Internal-checker** — tests that call `TypeChecker` methods directly
//!   because the HIR state under test is unreachable from valid source or the
//!   test exercises a narrow internal code path.

use crate::test_support;
use radix_target::Target;

use radix_hir::{DefId, HirItemKind, HirModule, HirStatementKind};

use super::typecheck::{TypeChecker, typecheck};
use crate::SemanticErrorKind;
use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceParam,
    InterfaceStructExport, InterfaceTypeSnapshot,
};
use crate::passes::visibility_annotation::VisibilityTier;
use crate::test_support::args_have_no_legacy_message;
use crate::test_support::test_span;
use crate::{Primitive, Resolver, Type, TypeId, TypeTable};
use radix_hir::{HirCallArg, HirExpression, HirExpressionKind, HirLiteral, HirPattern};
use radix_lexer::Span;
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// Helper: compile source and get diagnostics (fallback for non-harness assertions)
// ---------------------------------------------------------------------------

fn compile_and_diagnostics(source: &str) -> Vec<crate::SemanticError> {
    test_support::compile_and_get_diagnostics_la(source)
}

// ---------------------------------------------------------------------------
// Helper: analyze source and return the analyzed unit
// ---------------------------------------------------------------------------

fn analyze(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_source_la(source)
}

#[test]
fn awaited_name_hole_lowers_to_one_awaited_discard_and_keeps_arrow_form() {
    let result = analyze(
        "functio fetch() fiet → signatus { redde 7 }\n\
         functio caller() fiet → vacuum { sit signatus ? ↢ fetch() }",
    );
    assert!(
        result.success(),
        "analysis failed: {:?}",
        result.diagnostics
    );
    let discard = result
        .presentation
        .bindings
        .discards
        .iter()
        .find(|discard| discard.is_await())
        .expect("awaited discard presentation");
    assert!(discard.is_await_assignment());
    let hir = result.hir.as_ref().expect("analyzed HIR");
    let radix_hir::HirItemKind::Function(caller) = &hir.items[1].kind else {
        panic!("expected caller function");
    };
    let body = caller.body.as_ref().expect("caller body");
    assert_eq!(body.statements.len(), 1);
    let HirStatementKind::Expr(expr) = &body.statements[0].kind else {
        panic!("the name hole must lower to one expression statement");
    };
    assert_eq!(expr.id, discard.expr_id);
    assert!(
        matches!(expr.kind, radix_hir::HirExpressionKind::Await(_)),
        "awaited name hole must keep an explicit Await node in HIR: {:?}",
        expr.kind
    );
    assert_eq!(
        expr.ty,
        Some(result.types.primitive(radix_types::Primitive::Void))
    );
}

#[test]
fn failable_awaited_name_hole_lowers_to_await_expr_for_both_spellings() {
    let result = analyze(
        "functio load(signatus x) fiet → signatus ⇥ textus {\n\
             si x ≺ 0 { iace \"neg\" }\n\
             redde x\n\
         }\n\
         functio caller() fiet → vacuum ⇥ textus {\n\
             sit signatus ? ↢ load(-2)\n\
             sit signatus ? ← exspecta load(-3)\n\
         }",
    );
    assert!(
        result.success(),
        "analysis failed: {:?}",
        result.diagnostics
    );
    let hir = result.hir.as_ref().expect("analyzed HIR");
    let radix_hir::HirItemKind::Function(caller) = &hir.items[1].kind else {
        panic!("expected caller function");
    };
    let body = caller.body.as_ref().expect("caller body");
    assert_eq!(body.statements.len(), 2);
    for (stmt, expected_form) in body.statements.iter().zip([
        radix_hir::HirDiscardAwait::Assignment,
        radix_hir::HirDiscardAwait::Arrow,
    ]) {
        let HirStatementKind::Expr(expr) = &stmt.kind else {
            panic!("expected expression statement for awaited discard");
        };
        let radix_hir::HirExpressionKind::Await(inner) = &expr.kind else {
            panic!("expected HirExpressionKind::Await, got {:?}", expr.kind);
        };
        assert_eq!(
            expr.ty,
            Some(result.types.primitive(radix_types::Primitive::Void))
        );
        assert!(
            matches!(
                inner.ty.map(|ty| result.types.get(ty)),
                Some(radix_types::Type::PromiseFailable(..))
            ),
            "inner call must retain its PromiseFailable type: {:?}",
            inner.ty
        );
        let discard = result
            .presentation
            .bindings
            .discards
            .iter()
            .find(|discard| discard.expr_id == expr.id)
            .expect("matching discard presentation");
        assert_eq!(discard.await_form, expected_form);
    }
}

#[test]
fn wrapped_discard_binding_keeps_expr_id_and_authored_type_site_aligned() {
    let source = "\
incipit {
    sit signatus foo ← 7
    sit u8 b ← 1
    sit d64 da ← 1.5
    sit d64 db ← 2.5
    sit f64 frac ← 3.2
    sit signatus ? ← foo + 1
    sit u8 ? ← b + 1
    sit d64 ? ← da + db
    sit _ ? ← da + db
    sit inf ? ← foo + 1
    sit inf ? ← foo ∷ signatus
    sit signatus ? ← ⌊frac⌋
}
";
    let result = analyze(source);
    assert!(
        result.success(),
        "analysis failed: {:?}",
        result.diagnostics
    );
    let hir = result.hir.as_ref().expect("analyzed HIR");
    let entry = hir.entry.as_ref().expect("entry block");
    let discard_exprs: Vec<&HirExpression> = entry
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            HirStatementKind::Expr(expr) => Some(expr),
            _ => None,
        })
        .collect();
    assert_eq!(discard_exprs.len(), 7);
    assert_eq!(result.presentation.bindings.discards.len(), 7);

    for (expr, discard) in discard_exprs
        .iter()
        .zip(&result.presentation.bindings.discards)
    {
        assert_eq!(
            discard.expr_id, expr.id,
            "discard presentation must track the outermost wrapped expression id"
        );
        let expected_site = radix_hir::HirTypeSite {
            owner: radix_hir::HirOwnerRef::Hir(expr.id),
            slot: radix_hir::HirTypeSlot::DiscardBinding,
        };
        assert!(
            result
                .presentation
                .authored_types
                .iter()
                .any(|authored| authored.site == expected_site),
            "missing DiscardBinding authored type site for {:?}",
            expr.id
        );
    }

    // `sit inf ? ← foo ∷ numerus`: outer `Widen` owns `DiscardBinding`, while
    // the inner authored ascription keeps its own `AscriptionTarget` site.
    let widened_ascription = discard_exprs[5];
    let radix_hir::HirExpressionKind::Widen { operand, .. } = &widened_ascription.kind else {
        panic!("expected Widen wrapper around `foo ∷ signatus`");
    };
    assert_ne!(widened_ascription.id, operand.id);
    assert!(result.presentation.authored_types.iter().any(|authored| {
        authored.site
            == radix_hir::HirTypeSite {
                owner: radix_hir::HirOwnerRef::Hir(operand.id),
                slot: radix_hir::HirTypeSlot::AscriptionTarget,
            }
    }));
}

// ====================================================================// Source-based tests — accept
// ====================================================================
#[test]
fn main_exit_expression_must_be_integer_and_posix_range() {
    for expression in ["\"x\"", "3.5"] {
        let source = format!("incipit exitus {expression} {{ }}");
        let diagnostics = compile_and_diagnostics(&source);
        assert!(
            diagnostics.iter().any(|diagnostic| {
                diagnostic.is_error()
                    && diagnostic.kind == SemanticErrorKind::TypeMismatch
                    && (diagnostic).diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::MainExitRequiresInteger)
            }),
            "expected SEM010:main_exit_requires_integer for {source:?}, got: {diagnostics:?}"
        );
    }

    for expression in ["256", "-1", "200 + 56"] {
        let source = format!("incipit exitus {expression} {{ }}");
        let diagnostics = compile_and_diagnostics(&source);
        assert!(
            diagnostics.iter().any(|diagnostic| {
                diagnostic.is_error()
                    && diagnostic.kind == SemanticErrorKind::TypeMismatch
                    && (diagnostic).diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::MainExitOutOfRange)
            }),
            "expected SEM010:main_exit_out_of_range for {source:?}, got: {diagnostics:?}"
        );
    }

    for source in [
        "incipit exitus 0 { }",
        "incipit exitus 3 { }",
        "incipit exitus 255 { }",
        "functio status() → signatus { redde 256 }\nincipit exitus status() { }",
    ] {
        test_support::assert_accepts_la(source);
    }
}

#[test]
fn main_exit_out_of_range_diagnostic_is_localized_in_latin() {
    let diagnostics = compile_and_diagnostics("incipit exitus 256 { }");
    assert!(
        diagnostics.iter().any(|diagnostic| {
            diagnostic.is_error()
                && (diagnostic).diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::MainExitOutOfRange)
        }),
        "expected localized SEM010:main_exit_out_of_range, got: {diagnostics:?}"
    );
}

#[test]
fn omitted_return_effect_function_finalizes_to_unit() {
    // HIR version: effect-only function (⇥ text, no → ret) whose body
    // throws — the return type should be inferred as vacuum.
    let unit = analyze("functio f() ⇥ textus { iace \"bad\" }");
    let item = &unit.hir.as_ref().expect("hir").items[0];
    let HirItemKind::Function(func) = &item.kind else {
        panic!("expected function item");
    };
    assert_eq!(func.ret_ty, Some(unit.types.primitive(Primitive::Void)));
}

#[test]
fn boolean_operator_constrains_inferred_operand() {
    // HIR reached an unreachable state: local with no type annotation and no
    // initializer, then used as && operand so the bool operator constrains the
    // inferred type to bivalens. Valid Faber requires either a type or an
    // initializer for fixum, so this test is kept in HIR form.
    let mut types = TypeTable::new();
    let local_def = DefId(0);
    let mut program = HirModule {
        items: Vec::new(),
        entry: Some(radix_hir::HirBlock {
            statements: vec![
                radix_hir::HirStatement {
                    id: radix_hir::HirId(0),
                    kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
                        def_id: local_def,
                        name: radix_lexer::Symbol(1),
                        ty: None,
                        init: None,
                        mutable: false,
                        is_await: false,
                        runtime_provided: false,
                        await_store: None,
                        size: radix_hir::HirLocalSize::None,
                    }),
                    span: test_span(),
                },
                radix_hir::HirStatement {
                    id: radix_hir::HirId(4),
                    kind: radix_hir::HirStatementKind::Expr(HirExpression {
                        id: radix_hir::HirId(1),
                        kind: HirExpressionKind::Binary(
                            radix_hir::HirBinOp::And,
                            Box::new(HirExpression {
                                id: radix_hir::HirId(2),
                                kind: HirExpressionKind::Path(local_def),
                                ty: None,
                                span: test_span(),
                            }),
                            Box::new(HirExpression {
                                id: radix_hir::HirId(3),
                                kind: HirExpressionKind::Literal(HirLiteral::Bool(true)),
                                ty: None,
                                span: test_span(),
                            }),
                        ),
                        ty: None,
                        span: test_span(),
                    }),
                    span: test_span(),
                },
            ],
            expr: None,
            span: test_span(),
            ..Default::default()
        }),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let result = typecheck(&mut program, &Resolver::new(), &mut types);
    assert!(result.is_ok());
}

#[test]
fn bit_operator_constrains_inferred_operand() {
    // Same unreachable-HIR pattern as boolean_operator_constrains_inferred_operand
    // but with BitAnd. Kept as HIR construction — cannot write valid Faber
    // source that produces a typeless, initless local.
    let mut types = TypeTable::new();
    let local_def = DefId(0);
    let mut program = HirModule {
        items: Vec::new(),
        entry: Some(radix_hir::HirBlock {
            statements: vec![radix_hir::HirStatement {
                id: radix_hir::HirId(0),
                kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
                    def_id: local_def,
                    name: radix_lexer::Symbol(1),
                    ty: None,
                    init: None,
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                }),
                span: test_span(),
            }],
            expr: Some(Box::new(radix_hir::HirExpression {
                id: radix_hir::HirId(1),
                kind: HirExpressionKind::Binary(
                    radix_hir::HirBinOp::BitAnd,
                    Box::new(radix_hir::HirExpression {
                        id: radix_hir::HirId(2),
                        kind: HirExpressionKind::Path(local_def),
                        ty: None,
                        span: test_span(),
                    }),
                    Box::new(radix_hir::HirExpression {
                        id: radix_hir::HirId(3),
                        kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                        ty: None,
                        span: test_span(),
                    }),
                ),
                ty: None,
                span: test_span(),
            })),
            span: test_span(),
            ..Default::default()
        }),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let result = typecheck(&mut program, &Resolver::new(), &mut types);
    assert!(result.is_ok());
}

#[test]
fn same_named_en_empty_fn_does_not_shadow_bare_marker() {
    // em1: the English reader pack claims `empty` as the marker; a live
    // `fn empty() → Headers` does not shadow it, so collection positions use
    // the marker and `empty()` still calls the function.
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    let pack = crate::locale::LocalePack::from_toml_path(&pack_path)
        .expect("installed en pack should load");
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(pack);
    let result = crate::test_support::analyze_source_with_config(
        r#"
class Header {
    mut string name = ""
}
class Headers {
    mut list<Header> entries = empty
}
fn empty() → Headers {
    return Headers { }
}
fn probe() → list<Header> {
    mut list<Header> out ← empty
    return out
}
fn use_call() → Headers {
    return empty()
}
"#,
        config,
    );
    assert!(
        result.is_ok(),
        "a function named like the marker must not shadow it: {:?}",
        result.diagnostics
    );
}

#[test]
fn yield_await_lowers_to_hidden_await_local_then_yield() {
    let unit = analyze(
        r#"functio fetch() fiet → signatus {
  redde 7
}

functio stream() flumen → signatus {
  cede exspecta fetch()
}"#,
    );
    assert!(unit.success(), "diagnostics: {:?}", unit.diagnostics);
    let HirItemKind::Function(function) = &unit.hir.as_ref().expect("hir").items[1].kind else {
        panic!("expected stream function");
    };
    let statements = &function.body.as_ref().expect("stream body").statements;
    assert_eq!(statements.len(), 2, "expected the two-statement await run");
    let HirStatementKind::Local(local) = &statements[0].kind else {
        panic!("expected the hidden await local");
    };
    assert!(local.is_await);
    assert!(!local.mutable);
    assert!(
        local.ty.is_some(),
        "typecheck installs the awaited payload type"
    );
    let HirStatementKind::Expr(expr) = &statements[1].kind else {
        panic!("expected the yield statement");
    };
    let HirExpressionKind::Yield(yielded) = &expr.kind else {
        panic!("expected a yield of the awaited payload");
    };
    assert!(
        matches!(yielded.kind, HirExpressionKind::Path(_)),
        "the yielded operand is the hidden await local's path"
    );
}

#[test]
fn yield_await_synthetic_name_avoids_authored_identifiers() {
    // Intern every likely generated name before lowering, including names used
    // after the yield. The emitted local must not shadow an authored name.
    let names = (1_000_000..1_000_128)
        .map(|n| format!("\"__yield_await_{n}\""))
        .collect::<Vec<_>>()
        .join(", ");
    let source = format!(
        "functio fetch() fiet → signatus {{ redde 7 }}\n\
         functio stream() flumen → signatus {{\n\
         cede exspecta fetch()\n\
         sit _ ? ← [{names}]\n\
         }}"
    );
    let unit = analyze(&source);
    assert!(unit.success(), "diagnostics: {:?}", unit.diagnostics);
    let HirItemKind::Function(function) = &unit.hir.as_ref().unwrap().items[1].kind else {
        panic!("expected stream function");
    };
    let HirStatementKind::Local(local) = &function.body.as_ref().unwrap().statements[0].kind else {
        panic!("expected hidden local");
    };
    let name = unit.interner.resolve(local.name);
    assert!(name.ends_with('_'), "collision was not avoided: {name}");
}

#[test]
fn cede_exspecta_is_refused_outside_async_and_outside_generators() {
    // A synchronous generator cannot await: the hidden await binding keeps
    // the async-context refusal (E0833, `await_bind_requires_async_context`).
    let unit = analyze(
        "functio stream() fiunt → signatus { cede exspecta unum() }
functio unum() → signatus { redde 1 }",
    );
    assert!(unit.is_err());
    assert!(unit.err().unwrap().iter().any(|error| error.diagnostic_id
        == Some(radix_diagnostics::DiagnosticId::AwaitBindRequiresAsyncContext)));

    // A plain async function can await but cannot yield: the yield keeps the
    // generator refusal (E0850, `yield_requires_generator`).
    let unit = analyze(
        "functio fetch() fiet → signatus { redde 1 }
functio caller() fiet → vacuum { cede exspecta fetch() }",
    );
    assert!(unit.is_err());
    assert!(unit.err().unwrap().iter().any(|error| error.diagnostic_id
        == Some(radix_diagnostics::DiagnosticId::YieldRequiresGenerator)));

    // The implicit entry is also synchronous; expansion must still reach the
    // ordinary await context check rather than the single-statement fallback.
    let unit = analyze("cede exspecta 1");
    assert!(unit.is_err());
    assert!(unit.err().unwrap().iter().any(|error| error.diagnostic_id
        == Some(radix_diagnostics::DiagnosticId::AwaitBindRequiresAsyncContext)));

    // A non-promise operand keeps the await promise-type refusal.
    let unit = analyze("functio stream() flumen → signatus { cede exspecta 1 }");
    assert!(unit.is_err());
    assert!(unit.err().unwrap().iter().any(|error| error.diagnostic_id
        == Some(radix_diagnostics::DiagnosticId::AwaitBindRequiresPromise)));

    // A failable promise with no alternate exit keeps the failable refusal.
    let unit = analyze(
        "functio pete() fiet → signatus ⇥ textus { iace \"malum\" }
functio flumen() flumen → signatus { cede exspecta pete() }",
    );
    assert!(unit.is_err());
    assert!(unit.err().unwrap().iter().any(|error| error.diagnostic_id
        == Some(radix_diagnostics::DiagnosticId::AwaitFailableRequiresAlternateExit)));
}

#[test]
fn accepts_await_directed_binding_of_a_stored_promise() {
    let unit = analyze(
        r#"functio fetch() fiet → textus {
  redde "data"
}

functio caller() fiet → textus {
  sit fiet<textus> pending ← fetch()
  sit textus value ↢ pending
  redde value
}"#,
    );
    assert!(unit.success(), "diagnostics: {:?}", unit.diagnostics);

    let HirItemKind::Function(function) = &unit.hir.as_ref().expect("hir").items[1].kind else {
        panic!("expected caller function");
    };
    let HirStatementKind::Local(local) =
        &function.body.as_ref().expect("caller body").statements[1].kind
    else {
        panic!("expected awaited local");
    };
    assert!(local.is_await);
    assert!(
        unit.presentation
            .decls
            .has_mark(local.def_id, radix_hir::HirDefMarkKind::AwaitAssignment)
    );
}

// ====================================================================// Source-based tests — reject with specific issue or kind
// ====================================================================
#[test]
fn rejects_return_in_async_stream_function() {
    test_support::assert_rejects_with_id_for_target_la(
        r#"functio fetch() fiet → textus {
  redde "data"
}

functio stream() flumen → textus {
  redde exspecta fetch()
}"#,
        Target::HirFaber,
        radix_diagnostics::DiagnosticId::ReddetRequiresAsyncFunction,
    );
}

#[test]
fn future_call_has_async_cursor_type_boundary() {
    let unit = crate::test_support::analyze_source_la(
        r"functio stream() flumen → signatus ⇥ textus {
  cede 1
}

incipit {
  sit _ handle ← stream()
}",
    );
    let entry = unit
        .hir
        .as_ref()
        .expect("hir")
        .entry
        .as_ref()
        .expect("entry");
    let HirStatementKind::Local(local) = &entry.statements[0].kind else {
        panic!("expected local statement");
    };
    let init_ty = local
        .init
        .as_ref()
        .and_then(|init| init.ty)
        .expect("typed stream call");
    let Type::AsyncCursor(item, alternate) = unit.types.get(init_ty) else {
        panic!(
            "expected fient call to produce async cursor, got {:?}",
            unit.types.get(init_ty)
        );
    };
    assert_eq!(*item, unit.types.primitive(Primitive::Int));
    assert_eq!(*alternate, unit.types.primitive(Primitive::String));
}

#[test]
fn reports_initializer_type_mismatch() {
    let diags = compile_and_diagnostics("incipit { sit textus x ← 7 }");
    assert!(diags.iter().any(crate::SemanticError::is_error));
}

#[test]
fn condition_type_mismatch_does_not_emit_follow_on_condition_error() {
    // si with a number condition → TypeMismatch, but NOT condition_must_be_bivalens
    let diags = compile_and_diagnostics("incipit { si 1 { } }");
    assert!(diags.iter().any(crate::SemanticError::is_error));
    assert!(
        !diags
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ConditionMustBeBool))
    );
}

#[test]
fn object_field_without_value_uses_structured_issue_arg() {
    // This HIR state (Ident key with value=None) is unreachable from valid
    // Faber source — the parser auto-fills shorthand idents and requires values
    // for string/computed keys. Kept as HIR construction.
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let map_ty = types.intern(Type::Map(text, number));
    let expr_span = Span::new(20, 35);
    let field_name = radix_lexer::Symbol(2);
    let mut program = HirModule {
        items: Vec::new(),
        entry: Some(radix_hir::HirBlock {
            statements: Vec::new(),
            expr: Some(Box::new(HirExpression {
                id: radix_hir::HirId(10),
                kind: HirExpressionKind::Ascribe {
                    source: Box::new(HirExpression {
                        id: radix_hir::HirId(11),
                        kind: HirExpressionKind::Tuple(Vec::new(), None),
                        ty: None,
                        span: test_span(),
                    }),
                    target: map_ty,
                    entries: Some(vec![radix_hir::HirObjectField {
                        key: radix_hir::HirObjectKey::Ident(field_name),
                        value: None,
                    }]),
                },
                ty: None,
                span: expr_span,
            })),
            span: test_span(),
            ..Default::default()
        }),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let errors = typecheck(&mut program, &Resolver::new(), &mut types).unwrap_err();
    assert!(errors.iter().any(|err| {
        err.kind == SemanticErrorKind::OperandTypesInvalid
            && err.span == expr_span
            && args_have_no_legacy_message(&err.args)
            && err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ObjectFieldRequiresValue)
    }));
}

#[test]
fn struct_computed_key_uses_structured_issue_arg() {
    // Computed key in struct verte with value=None — the parser requires a
    // value expression after computed keys, so this HIR state is unreachable
    // from valid source. Kept as HIR construction.
    let mut types = TypeTable::new();
    let key_span = Span::new(20, 25);
    let number = types.primitive(Primitive::Int);
    let struct_def = DefId(0);
    let field_name = radix_lexer::Symbol(2);
    let struct_ty = types.intern(Type::Struct(struct_def));
    let key_expr = HirExpression {
        id: radix_hir::HirId(11),
        kind: HirExpressionKind::Literal(HirLiteral::String(radix_lexer::Symbol(99))),
        ty: None,
        span: key_span,
    };
    let mut program = HirModule {
        items: vec![radix_hir::HirItem {
            annotations: Vec::new(),
            id: radix_hir::HirId(0),
            def_id: struct_def,
            kind: HirItemKind::Struct(radix_hir::HirStruct {
                name: radix_lexer::Symbol(1),
                type_params: Vec::new(),
                fields: vec![radix_hir::HirField {
                    def_id: DefId(1),
                    name: field_name,
                    ty: number,
                    modifier: None,
                    sponte: false,
                    annotations: Vec::new(),
                    init: None,
                    span: test_span(),
                }],
                methods: Vec::new(),
                implements: Vec::new(),
            }),
            span: test_span(),
        }],
        entry: Some(radix_hir::HirBlock {
            statements: Vec::new(),
            expr: Some(Box::new(HirExpression {
                id: radix_hir::HirId(10),
                kind: HirExpressionKind::Ascribe {
                    source: Box::new(HirExpression {
                        id: radix_hir::HirId(11),
                        kind: HirExpressionKind::Tuple(Vec::new(), None),
                        ty: None,
                        span: test_span(),
                    }),
                    target: struct_ty,
                    entries: Some(vec![radix_hir::HirObjectField {
                        key: radix_hir::HirObjectKey::Computed(key_expr),
                        value: None,
                    }]),
                },
                ty: None,
                span: key_span,
            })),
            span: test_span(),
            ..Default::default()
        }),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let errors = typecheck(&mut program, &Resolver::new(), &mut types).unwrap_err();
    assert!(errors.iter().any(|err| {
        err.kind == SemanticErrorKind::OperandTypesInvalid
            && err.span == key_span
            && test_support::semantic_error_has_id(
                err,
                radix_diagnostics::DiagnosticId::StructComputedKeyForbidden,
            )
    }));
}

#[test]
fn item_expected_type_mismatches_use_structured_issue_args() {
    // Top-level constant mismatch, param default mismatch, field default mismatch.
    // Use ← for top-level fixum; vel for function param defaults; = for struct field defaults.
    let diags = compile_and_diagnostics(
        "sit signatus C ← \"bad\"\n\
         functio f(signatus p vel \"bad\") → textus { redde \"ok\" }\n\
         genus S { varia signatus f = \"bad\" }",
    );
    for id in [
        radix_diagnostics::DiagnosticId::ConstantAnnotationMismatch,
        radix_diagnostics::DiagnosticId::ParameterDefaultTypeMismatch,
        radix_diagnostics::DiagnosticId::FieldDefaultTypeMismatch,
        radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
    ] {
        assert!(
            diags
                .iter()
                .any(|d| d.is_error() && d.diagnostic_id == Some(id)),
            "expected diagnostic {id:?}, got: {diags:?}"
        );
    }
}

#[test]
fn unresolved_local_type_uses_declaration_span() {
    // local without type annotation or initializer → cannot infer type
    // However, Faber requires at least one of type or initializer for fixum.
    // This test HIR state is not reachable from valid source, so we keep it
    // as HIR construction.
    let mut types = TypeTable::new();
    let decl_span = Span::new(10, 20);
    let mut program = HirModule {
        items: Vec::new(),
        entry: Some(radix_hir::HirBlock {
            statements: vec![radix_hir::HirStatement {
                id: radix_hir::HirId(0),
                kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
                    def_id: DefId(0),
                    name: radix_lexer::Symbol(1),
                    ty: None,
                    init: None,
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                }),
                span: decl_span,
            }],
            expr: None,
            span: test_span(),
            ..Default::default()
        }),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let errors = typecheck(&mut program, &Resolver::new(), &mut types).unwrap_err();
    assert!(errors.iter().any(|err| {
        err.kind == SemanticErrorKind::TypeAnnotationAbsent
            && err.span == decl_span
            && args_have_no_legacy_message(&err.args)
            && err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::CannotInferVariableType)
    }));
}

#[test]
fn inferred_callee_nested_argument_emits_one_argument_mismatch_diagnostic() {
    // This test verifies that when a nested call argument is passed to an
    // inferred outer callee (one whose type is not yet known), the typechecker
    // does NOT re-typecheck the inner call's arguments when inference resolves
    // the outer callee. The HIR state cannot be expressed in valid Faber source
    // because it requires a typeless, initless local used as a callee with
    // nested malformed calls. Kept as HIR construction.
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let bad_def = DefId(1);
    let outer_def = DefId(10);
    let bad_call = HirExpression {
        id: radix_hir::HirId(20),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: radix_hir::HirId(21),
                kind: HirExpressionKind::Path(bad_def),
                ty: None,
                span: test_span(),
            }),
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: HirExpression {
                    id: radix_hir::HirId(22),
                    kind: HirExpressionKind::Literal(HirLiteral::String(radix_lexer::Symbol(99))),
                    ty: None,
                    span: test_span(),
                },
                span: test_span(),
            }],
            None,
        ),
        ty: None,
        span: test_span(),
    };
    let mut program = HirModule {
        items: vec![radix_hir::HirItem {
            annotations: Vec::new(),
            id: radix_hir::HirId(0),
            def_id: bad_def,
            kind: HirItemKind::Function(Box::new(radix_hir::HirFunction {
                cli_args: None,
                name: radix_lexer::Symbol(1),
                type_params: Vec::new(),
                params: vec![radix_hir::HirParam {
                    def_id: DefId(2),
                    name: radix_lexer::Symbol(3),
                    ty: number,
                    mode: radix_hir::HirParamMode::Owned,
                    optional: false,
                    sponte: false,
                    default: None,
                    span: test_span(),
                }],
                ret_ty: Some(number),
                err_ty: None,
                body: None,
                posture: radix_syntax::CallablePosture::SyncFinite,
                is_async: false,
                is_generator: false,
                is_kernel: false,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
            })),
            span: test_span(),
        }],
        entry: Some(radix_hir::HirBlock {
            statements: vec![radix_hir::HirStatement {
                id: radix_hir::HirId(30),
                kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
                    def_id: outer_def,
                    name: radix_lexer::Symbol(4),
                    ty: None,
                    init: None,
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                }),
                span: test_span(),
            }],
            expr: Some(Box::new(HirExpression {
                id: radix_hir::HirId(31),
                kind: HirExpressionKind::Call(
                    Box::new(HirExpression {
                        id: radix_hir::HirId(32),
                        kind: HirExpressionKind::Path(outer_def),
                        ty: None,
                        span: test_span(),
                    }),
                    Vec::new(),
                    vec![HirCallArg {
                        name: None,
                        spread: false,
                        marker: None,
                        expr: bad_call,
                        span: test_span(),
                    }],
                    None,
                ),
                ty: None,
                span: test_span(),
            })),
            span: test_span(),
            ..Default::default()
        }),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let errors = typecheck(&mut program, &Resolver::new(), &mut types).unwrap_err();
    let mismatches: Vec<_> = errors
        .iter()
        .filter(|err| {
            err.kind == SemanticErrorKind::TypeMismatch
                && test_support::semantic_error_has_id(
                    err,
                    radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch,
                )
        })
        .collect();
    assert_eq!(
        mismatches.len(),
        1,
        "inferred callee must not re-typecheck nested call arguments: {errors:?}"
    );
}

/// A file interface exporting one `duplico: int -> int` function, plus the
/// visibility tiers the importing side's namespace surface validates against.
fn duplico_import_contract() -> (
    BTreeMap<String, BTreeMap<String, VisibilityTier>>,
    BTreeMap<String, FileInterface>,
) {
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "duplico".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            params: vec![InterfaceParam {
                ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
                mode: crate::SemanticParamMode::Owned,
                optional: false,
                sponte: false,
                axis: false,
                has_default: false,
            }],
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
            err: None,
            eligibility: None,
            is_async: false,
            is_generator: false,
            device: None,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        }),
    });
    let tiers = BTreeMap::from([("duplico".to_owned(), VisibilityTier::Public)]);
    (
        BTreeMap::from([("util".to_owned(), tiers)]),
        BTreeMap::from([("util".to_owned(), interface)]),
    )
}

#[test]
fn named_import_module_binding_called_bare_is_refused() {
    // A named import binds the module (the namespace), never a member, so a
    // bare call of the binding is a namespace call. It used to slip through
    // the ignotum call hatch and lower to a package-provider fetch every
    // backend refuses (runner PKG001, Rust missing symbol, Go redeclaration);
    // check must refuse it first so check and run agree.
    let (exports, interfaces) = duplico_import_contract();
    let result = test_support::analyze_source_with_import_contract_la(
        r#"importa ex "./util" duplico

incipit {
    duplico(21)
}
"#,
        exports.clone(),
        interfaces.clone(),
    );
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|diagnostic| {
            diagnostic.kind == SemanticErrorKind::NonCallable
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::NamespaceNotCallable)
        })
        .unwrap_or_else(|| {
            panic!(
                "expected namespace_not_callable for a bare call of the import binding, got {:?}",
                result.diagnostics
            )
        });
    assert!(
        args_have_no_legacy_message(&diagnostic.args),
        "namespace_not_callable must remain a structured diagnostic: {diagnostic:?}"
    );
}

#[test]
fn aliased_module_binding_called_bare_is_refused_too() {
    // The refusal keys on the callee being a module binding, not on the
    // binding's spelling: `util as u` called bare is the same namespace call.
    let (exports, interfaces) = duplico_import_contract();
    let result = test_support::analyze_source_with_import_contract_la(
        r#"importa ex "./util" util ut u

incipit {
    u(21)
}
"#,
        exports,
        interfaces,
    );
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == SemanticErrorKind::NonCallable
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::NamespaceNotCallable)
        }),
        "expected namespace_not_callable for `u(21)`, got {:?}",
        result.diagnostics
    );
}

#[test]
fn local_alias_of_module_binding_called_bare_is_refused() {
    let (exports, interfaces) = duplico_import_contract();
    let result = test_support::analyze_source_with_import_contract_la(
        r#"importa ex "./util" util ut u

incipit {
    sit _ u2 ← u
    u2(21)
}
"#,
        exports,
        interfaces,
    );
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.kind == SemanticErrorKind::NonCallable
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::NamespaceNotCallable)
        }),
        "expected namespace_not_callable for the local alias `u2(21)`, got {:?}",
        result.diagnostics
    );
}

#[test]
fn member_call_through_import_binding_still_checks() {
    // The legal spellings stay green: members are reached through the binding
    // (`u.duplico(21)`), or imported selectively (`const duplico`).
    let (exports, interfaces) = duplico_import_contract();
    let result = test_support::analyze_source_with_import_contract_la(
        r#"importa ex "./util" util ut u

incipit {
    u.duplico(21)
}
"#,
        exports,
        interfaces,
    );
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(
        errors.is_empty(),
        "member call through the import binding must check green, got {:?}",
        result.diagnostics
    );
}

#[test]
fn rejects_unknown_method_on_imported_struct_receiver() {
    // DX receipt a35e77d5: the tensor receiver was accidentally replaced by
    // `train.Seed` in four `from_flat` calls. Keep the imported nominal shape
    // here so typecheck cannot recover through an inferred method result.
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Seed".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: "Seed".to_owned(),
            fields: Vec::new(),
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });
    let result = test_support::analyze_source_with_import_contract_la(
        r#"importa ex "./train" train

functio probe(train.Seed seed) → tensor<f32, [2]> {
    redde seed.from_flat([1.0, 2.0], [2])
}
"#,
        BTreeMap::from([(
            "train".to_owned(),
            BTreeMap::from([("Seed".to_owned(), VisibilityTier::Public)]),
        )]),
        BTreeMap::from([("train".to_owned(), interface)]),
    );
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|diagnostic| {
            diagnostic.kind == SemanticErrorKind::MemberUndefined
                && diagnostic.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnknownMethod)
        })
        .unwrap_or_else(|| {
            panic!(
                "expected unknown_method for imported Seed receiver, got {:?}",
                result.diagnostics
            )
        });
    assert!(
        args_have_no_legacy_message(&diagnostic.args),
        "unknown_method must remain a structured diagnostic: {diagnostic:?}"
    );
}

// ====================================================================// Tests that remain as HIR construction
// ====================================================================// Three categories are preserved as HIR:
//
// 1. Internal checker methods (check_call, check_pattern) – these exercise
//    narrow code paths that cannot be reached through the normal analysis
//    pipeline.
// 2. Unreachable-from-source HIR states – typeless/initless locals, edge-case
//    inference paths that the parser rejects.
// 3. Tests that directly inspect the program state after typecheck for
//    properties the harness API doesn't expose.

// ---------------------------------------------------------------------------
// Internal-checker tests
// ---------------------------------------------------------------------------

/// Creates a minimal HIR expression for use in internal-checker tests.
fn literal_int(id: u32, value: u64) -> HirExpression {
    HirExpression {
        id: radix_hir::HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: None,
        span: test_span(),
    }
}

#[test]
fn variant_call_reports_missing_field_metadata() {
    // Directly calls checker.check_call() to test a narrow error path where
    // variant field metadata is absent. Cannot be reached via normal analysis.
    // The argument is named: a positional one is refused as retired construction.
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let variant_def = DefId(1);
    checker
        .variants
        .variant_parent
        .insert(variant_def, DefId(0));

    let mut callee = HirExpression {
        id: radix_hir::HirId(0),
        kind: HirExpressionKind::Path(variant_def),
        ty: None,
        span: test_span(),
    };
    let mut args = vec![HirCallArg {
        name: Some(radix_lexer::Symbol(0)),
        spread: false,
        marker: None,
        expr: literal_int(1, 1),
        span: test_span(),
    }];

    let result = checker.check_call(&mut callee, &[], &mut args, None);

    assert_eq!(result, checker.error_type);
    assert!(checker.errors.iter().any(|err| {
        err.kind == SemanticErrorKind::VariableUndefined
            && err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnknownVariantFields)
            && args_have_no_legacy_message(&err.args)
    }));
}

#[test]
fn reports_unknown_variant_pattern_with_structured_event() {
    // Calls checker.check_pattern() directly with a fake DefId to test
    // the unknown-variant diagnostic path.
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let expected = checker.number_type();
    let pattern = HirPattern::Variant(DefId(404), Vec::new());

    checker.check_pattern(&pattern, expected, test_span());

    assert!(checker.errors.iter().any(|err| {
        err.kind == SemanticErrorKind::VariableUndefined
            && err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnknownVariant)
            && args_have_no_legacy_message(&err.args)
    }));
}

#[test]
fn literal_pattern_type_mismatch_uses_structured_issue_arg() {
    // Calls checker.check_pattern() directly to test pattern-vs-expected-type matching.
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let expected = checker.number_type();
    let pattern = HirPattern::Literal(HirLiteral::Bool(true));

    checker.check_pattern(&pattern, expected, test_span());

    assert!(checker.errors.iter().any(|err| {
        err.kind == SemanticErrorKind::TypeMismatch
            && test_support::semantic_error_has_id(
                err,
                radix_diagnostics::DiagnosticId::PatternTypeMismatch,
            )
    }));
}

// ====================================================================// Tests already using source strings (unchanged from original)
// ====================================================================
#[test]
fn structured_catch_consumes_local_raise_without_function_alternate_exit() {
    let result = crate::test_support::analyze_source_la(
        r#"functio handled() → signatus { fac { iace "bad" } cape err { redde 0 } redde 1 }"#,
    );

    if result.is_err() {
        let errors = result.diagnostics.clone();
        panic!("expected local cape to consume iace: {errors:?}");
    }
}

#[test]
fn gpu_builtin_call_rejects_non_device_function() {
    let result = crate::test_support::analyze_source_la(
        r"functio host() → u32 { redde global_invocation_x() }",
    );
    assert!(!result.is_ok(), "host builtin call should reject");
    let errors = &result.diagnostics;

    assert!(
        errors.iter().any(|err| err.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::GpuBuiltinDeviceFunctionRequired)),
        "{errors:?}"
    );
}

#[test]
fn gpu_builtin_call_typechecks_inside_device_function_but_is_a_raw_lane_id() {
    let result = crate::test_support::analyze_source_la(
        r"
@ nucleum
functio helper() → u32 {
    redde workgroup_size_y()
}
",
    );

    // The call is well typed; kernel legality (gpu-reset rule 12.5) is the
    // only pass that rejects it.
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|err| err.is_error())
        .collect();
    assert!(
        !errors.is_empty()
            && errors
                .iter()
                .all(|err| err.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::KernelRawLaneId)),
        "expected only nucleum_raw_lane_id: {errors:?}"
    );
}

#[test]
fn structured_catch_consumes_failable_direct_call() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio fail() → signatus ⇥ textus { iace "bad" }
functio handled() → signatus { fac { redde fail() } cape err { redde 0 } }
"#,
    );

    if result.is_err() {
        let errors = result.diagnostics.clone();
        panic!("expected local cape to consume failable call: {errors:?}");
    }
}

#[test]
fn structured_catch_accumulates_mixed_handler_error_types() {
    // A lexical catch collects every escaping error type of its protected
    // body: distinct members bind the canonical union, so no handler mismatch
    // is reported for the second producer.
    let result = crate::test_support::analyze_source_la(
        r#"
functio fail_text() → signatus ⇥ textus { iace "bad" }
functio fail_num() → signatus ⇥ signatus { iace 1 }
functio handled() → signatus {
    fac {
        fail_text()
        fail_num()
        redde 1
    } cape err {
        redde 0
    }
}
"#,
    );

    assert!(
        result.is_ok(),
        "expected mixed handled error types to accumulate: {:?}",
        result.diagnostics
    );
    let text = result.types.primitive(Primitive::String);
    let number = result.types.primitive(Primitive::Int);
    let mut members = Vec::new();
    let mut walker = UnionCape {
        members: &mut members,
    };
    radix_hir::visit::walk_program(&mut walker, result.hir.as_ref().expect("hir"));
    assert!(
        members.iter().any(|ty| match result.types.get(*ty) {
            Type::Union(union) => {
                union.len() == 2
                    && union.iter().any(|m| result.types.equals(*m, text))
                    && union.iter().any(|m| result.types.equals(*m, number))
            }
            _ => false,
        }),
        "the catch binds textus ∪ signatus: {members:?}"
    );
}

struct UnionCape<'a> {
    members: &'a mut Vec<TypeId>,
}

impl radix_hir::visit::HirVisitor for UnionCape<'_> {
    fn visit_cape(&mut self, cape: &radix_hir::HirCatch) {
        if let Some(ty) = cape.binding_ty {
            self.members.push(ty);
        }
        radix_hir::visit::walk_cape(self, cape);
    }
}

#[test]
fn failable_call_rejects_enclosing_error_type_mismatch() {
    // The declared-error-conversion law (error-conversion-declarations,
    // archived 47ecd455b) names the rejection after the missing conversion
    // arm and carries the error-type pair it could not convert.
    crate::test_support::assert_rejects_with_id_and_args_la(
        r#"
functio fail() → signatus ⇥ textus { iace "bad" }
functio caller() → signatus ⇥ signatus {
    redde fail()
}
"#,
        radix_diagnostics::DiagnosticId::FailableCallConversionAbsent,
        &[
            radix_diagnostics::DiagnosticArg::new("source", "textus"),
            radix_diagnostics::DiagnosticArg::new("destination", "signatus"),
        ],
    );
}

#[test]
fn rejects_sum_on_non_numeric_list_elements() {
    let result = crate::test_support::analyze_source_la(
        r#"
incipit {
    sit _ names ← ["Aulus", "Balbus"] ∷ lista<textus>
    nota names.summa()
}
"#,
    );

    assert!(
        !result.is_ok(),
        "summa should require numeric lista elements"
    );
    let errors = &result.diagnostics;
    assert!(errors.iter().any(|err| {
        err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::NumericListElementsRequired)
    }));
}

#[test]
fn literal_patterns_use_scrutinee_integer_width() {
    let result = crate::test_support::analyze_source_la(
        r"
functio choose(u32 id) → u32 {
    elige id {
        casu 0 {
            redde id
        }
        ceterum {
            redde id
        }
    }
}
",
    );

    if result.is_err() {
        let diagnostics = result.diagnostics.clone();
        panic!("expected literal pattern to inherit u32 scrutinee type: {diagnostics:?}");
    }
}

#[test]
fn failable_call_propagates_via_return_in_failable_function() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio fail() → signatus ⇥ textus { iace "bad" }
functio caller() → signatus ⇥ textus { redde fail() }
"#,
    );

    if result.is_err() {
        let errors = result.diagnostics.clone();
        panic!("expected `redde fail()` to propagate in a ⇥ function: {errors:?}");
    }
}

#[test]
fn failable_call_propagates_when_binding_in_failable_function() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio fail() → signatus ⇥ textus { iace "bad" }
functio caller() → signatus ⇥ textus {
    sit signatus x ← fail()
    redde x
}
"#,
    );

    if result.is_err() {
        let errors = result.diagnostics.clone();
        panic!("expected failable call binding to propagate in a ⇥ function: {errors:?}");
    }
}

#[test]
fn failable_call_propagates_as_operand_in_failable_function() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio fail() → signatus ⇥ textus { iace "bad" }
functio caller() → signatus ⇥ textus { redde fail() + 1 }
"#,
    );

    if result.is_err() {
        let errors = result.diagnostics.clone();
        panic!("expected failable call operand to propagate in a ⇥ function: {errors:?}");
    }
}

#[test]
fn failable_call_propagates_as_statement_in_failable_function() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio fail() → vacuum ⇥ textus { iace "bad" }
functio caller() → vacuum ⇥ textus {
    fail()
}
"#,
    );

    if result.is_err() {
        let errors = result.diagnostics.clone();
        panic!("expected failable call statement to propagate in a ⇥ function: {errors:?}");
    }
}

#[test]
fn failable_call_still_rejected_in_closure_without_alternate_exit() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio fail() → signatus ⇥ textus { iace "bad" }
functio caller() → signatus ⇥ textus {
    sit _ thunk ← functio () → signatus ∴ fail()
    redde thunk()
}
"#,
    );

    assert!(
        !result.is_ok(),
        "expected failable call in infallible closure to be rejected"
    );
    let errors = &result.diagnostics;
    assert!(errors.iter().any(|err| err.diagnostic_id
        == Some(radix_diagnostics::DiagnosticId::FailableCallRequiresHandler)));
}

// ====================================================================// validation step 1G: iuncta tuple type-checking
// ====================================================================
#[test]
fn tuple_construction_typechecks() {
    let source = r"
functio make_pair(f32 a, f32 b) → iuncta<f32, f32> {
    redde iuncta<f32, f32> [a, b]
}
";
    let _result = analyze(source);
}

#[test]
fn tuple_index_access_typechecks() {
    let source = r"
functio first(f32 a, f32 b) → f32 {
    sit iuncta<f32, f32> pair ← iuncta<f32, f32> [a, b]
    redde pair[0]
}
";
    let _result = analyze(source);
}

// F1 regression: explicit iuncta type args work in position without contextual expected.
#[test]
fn tuple_explicit_type_args_accepted_with_unknown_return() {
    // Explicit type args match element types — should typecheck cleanly.
    let source = r"
functio make() → ignotum {
    redde iuncta<signatus, signatus> [1, 2]
}
";
    let _result = analyze(source);
}

// F2 regression: Option<iuncta<...>> is assignable to ignotum sink.
#[test]
fn option_tuple_assignable_to_unknown() {
    // Before the F2 fix, the Option→Tuple rejection fired before the ignotum
    // catch-all, so `Option<iuncta<f32, f32>>` → `ignotum` was incorrectly
    // rejected. `make_opt_pair` returns `iuncta<f32, f32> ∪ nihil` which
    // lowers to `Option<iuncta<f32, f32>>`. Assigning that to ignotum must
    // succeed.
    let source = r"
functio make_opt_pair() → iuncta<f32, f32> ∪ nihil {
    redde iuncta<f32, f32> [1.0, 2.0]
}

functio sink() → ignotum {
    redde make_opt_pair()
}
";
    let _result = analyze(source);
}

// ---------------------------------------------------------------------------
// PRP-015: occurs_in must check every TypeId-bearing composite variant.
// Before the fix, 9 variants fell through to `_ => false`, allowing recursive
// inference substitutions to go undetected.
// ---------------------------------------------------------------------------

#[test]
fn occurs_in_catches_all_composite_variants() {
    use crate::InferVar;
    use handroll::FxHashMap;
    use radix_lexer::Symbol;
    use radix_types::IndexExpr;

    let mut types = TypeTable::new();
    let resolver = Resolver::new();

    // Pre-allocate shape indices that don't need the inference variable.
    let number = types.primitive(Primitive::Int);
    let shape = types.intern_index(IndexExpr::Literal(1));

    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);

    // Allocate one inference variable: InferVar(0) → Type::Infer(InferVar(0)).
    let infer_ty = checker.fresh_infer();
    let var = InferVar(0);

    // Negative control: occurs_in on a type WITHOUT the InferVar returns false.
    assert!(
        !checker.occurs_in(var, number),
        "primitive must not contain infer var"
    );

    // Each TypeId-bearing composite variant that was previously skipped by
    // `_ => false` must now recurse into its children. Allocate through
    // checker.types because the checker holds the mutable TypeTable borrow.
    let tuple_ty = checker.types.tuple(vec![infer_ty]);
    assert!(checker.occurs_in(var, tuple_ty), "Tuple must check occurs");

    let mut fields = FxHashMap::default();
    fields.insert(Symbol(0), infer_ty);
    let record_ty = checker.types.record(fields);
    assert!(
        checker.occurs_in(var, record_ty),
        "Record must check occurs"
    );

    let tensor_ty = checker.types.tensor_with_shape(infer_ty, shape);
    assert!(
        checker.occurs_in(var, tensor_ty),
        "Tensor must check occurs"
    );

    let vector_ty = checker.types.vector_with_width(infer_ty, shape);
    assert!(
        checker.occurs_in(var, vector_ty),
        "Vector must check occurs"
    );

    let matrix_ty = checker.types.matrix_with_shape(infer_ty, shape);
    assert!(
        checker.occurs_in(var, matrix_ty),
        "Matrix must check occurs"
    );

    let sparsa_ty = checker.types.sparsa_with_shape(infer_ty, shape);
    assert!(
        checker.occurs_in(var, sparsa_ty),
        "Sparsa must check occurs"
    );

    let atomic_ty = checker.types.atomic(infer_ty);
    assert!(
        checker.occurs_in(var, atomic_ty),
        "Atomic must check occurs"
    );

    let intervallum_ty = checker.types.intervallum(infer_ty);
    assert!(
        checker.occurs_in(var, intervallum_ty),
        "Intervallum must check occurs"
    );

    // Alias(DefId, TypeId) — the most dangerous omission: T = Alias(d, T)
    let alias_ty = checker.types.intern(Type::Alias(DefId(1), infer_ty));
    assert!(checker.occurs_in(var, alias_ty), "Alias must check occurs");
}

// ---------------------------------------------------------------------------
// em-u4: errored_exprs dedup regression (error-masking final unit).
//
// The typechecker's `errored_exprs: FxHashSet<HirId>` guard (typecheck/mod.rs)
// makes the `HirExpressionKind::Error` placeholder branch report
// `invalid_lowered_expression` exactly once per error node id (expr.rs). These
// tests lock that invariant against cascade/double-report: the same lowered
// error placeholder reached from two parent positions must fire once, and two
// distinct root causes must each fire once (dedup by node id, not by kind).
// ---------------------------------------------------------------------------

/// Count `invalid_lowered_expression` errors the checker reported.
fn count_invalid_lowered_expression(checker: &TypeChecker) -> usize {
    checker
        .errors
        .iter()
        .filter(|err| {
            err.kind == SemanticErrorKind::LoweringError
                && test_support::semantic_error_has_id(
                    err,
                    radix_diagnostics::DiagnosticId::InvalidLoweredExpression,
                )
        })
        .count()
}

#[test]
fn error_placeholder_reports_once_per_node_id() {
    // A lowering error placeholder (`HirExpressionKind::Error`) reached twice —
    // the same node id referenced from two parent positions, the shared-node
    // shape a record-and-continue lowerer can produce — must report
    // `invalid_lowered_expression` exactly once. Without the `errored_exprs`
    // guard this fires once per visit and cascades duplicate diagnostics.
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);

    let shared_error = HirExpression {
        id: radix_hir::HirId(7),
        kind: HirExpressionKind::Error,
        ty: None,
        span: test_span(),
    };
    let mut parent_a = shared_error.clone();
    let mut parent_b = shared_error.clone();

    checker.check_expr(&mut parent_a);
    checker.check_expr(&mut parent_b);

    assert_eq!(
        count_invalid_lowered_expression(&checker),
        1,
        "the same error node visited twice must report exactly once, got: {:?}",
        checker.errors
    );
}

#[test]
fn distinct_error_placeholders_each_report_once() {
    // Per-root-cause granularity: two DISTINCT error placeholder nodes (two
    // independent lowered errors) each report exactly once — the guard dedups
    // by node id and must not swallow independent root causes.
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);

    let mut err_a = HirExpression {
        id: radix_hir::HirId(1),
        kind: HirExpressionKind::Error,
        ty: None,
        span: test_span(),
    };
    let mut err_b = HirExpression {
        id: radix_hir::HirId(2),
        kind: HirExpressionKind::Error,
        ty: None,
        span: test_span(),
    };

    checker.check_expr(&mut err_a);
    checker.check_expr(&mut err_b);

    assert_eq!(
        count_invalid_lowered_expression(&checker),
        2,
        "two independent error nodes must report exactly once each, got: {:?}",
        checker.errors
    );
}

// ======================================================================// EOT-1 — typecheck red drivers and unchanged legacy forms
// ======================================================================
#[test]
fn eot_selective_imported_callable_alias_typechecks_red_driver() {
    let result = analyze(
        r#"importa ex "norma:consolum" fixum dic ut output, funde ut output_bytes,
incipit { output("salve") }"#,
    );
    assert!(
        result.is_ok(),
        "EOT-2M red driver: imported callable aliases must typecheck as ordinary values; current diagnostics={:?}; expected later issues include `selective_import_missing_member`, and `selective_import_duplicate_alias`",
        result.diagnostics
    );
}

// ======================================================================// EOT-2M — selective member resolution through the imported file interface
// ======================================================================
fn eot_selective_test_interface() -> crate::file_interface::FileInterface {
    use crate::file_interface::{
        FileExport, FileExportKind, InterfaceCallable, InterfaceParam, InterfaceStructExport,
        InterfaceTypeSnapshot,
    };
    use crate::{Primitive, SemanticParamMode};

    let callable = || InterfaceCallable {
        mutates_receiver: Some(false),
        type_params: Vec::new(),
        params: vec![InterfaceParam {
            ty: InterfaceTypeSnapshot::Primitive(Primitive::String),
            mode: SemanticParamMode::Ref,
            optional: false,
            sponte: false,
            axis: false,
            has_default: false,
        }],
        ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
        err: None,
        is_async: false,
        is_generator: false,
        tensor_edge_policy_requirements: Vec::new(),
        eligibility: None,
        device: None,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let mut interface = crate::file_interface::FileInterface::new();
    interface.insert(FileExport {
        name: "dic".to_owned(),
        kind: FileExportKind::Function(callable()),
    });
    interface.insert(FileExport {
        name: "PI".to_owned(),
        kind: FileExportKind::Const(InterfaceTypeSnapshot::Primitive(Primitive::Float), None),
    });
    interface.insert(FileExport {
        name: "Vector".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: "Vector".to_owned(),
            fields: Vec::new(),
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });
    interface
}

fn eot_analyze_with_selective_interface(source: &str) -> test_support::AnalyzedFixture {
    test_support::analyze_source_with_import_contract_la(
        source,
        std::collections::BTreeMap::new(),
        std::collections::BTreeMap::from([(
            "norma:consolum".to_owned(),
            eot_selective_test_interface(),
        )]),
    )
}

#[test]
fn selective_import_missing_member_reports_named_issue() {
    let result = eot_analyze_with_selective_interface(
        r#"importa ex "norma:consolum" fixum absens,
incipit { tacet }"#,
    );
    assert!(result.is_err());
    assert!(
        result.diagnostics.iter().any(|err| (err).diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::SelectiveImportMissingMember)),
        "expected selective_import_missing_member, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn selective_import_type_export_binds_a_type() {
    // design note: selective imports accept types as well as values.
    let result = eot_analyze_with_selective_interface(
        r#"importa ex "norma:consolum" fixum Vector
functio f(Vector v) → Vector { redde v }
incipit { tacet }"#,
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "selective type import must bind the type: {:?}",
        result.diagnostics
    );
}

/// prior work: the imported snapshot carries `sponte` apart from `optional`.
fn imported_omittable_param_interface(sponte: bool) -> crate::file_interface::FileInterface {
    use crate::file_interface::{
        FileExport, FileExportKind, InterfaceCallable, InterfaceParam, InterfaceTypeSnapshot,
    };
    use crate::{Primitive, SemanticParamMode};

    let mut interface = crate::file_interface::FileInterface::new();
    interface.insert(FileExport {
        name: "prende".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: Vec::new(),
            params: vec![InterfaceParam {
                ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
                mode: SemanticParamMode::Owned,
                optional: true,
                sponte,
                axis: false,
                has_default: false,
            }],
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
            err: None,
            is_async: false,
            is_generator: false,
            tensor_edge_policy_requirements: Vec::new(),
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        }),
    });
    interface
}

fn analyze_optional_argument_into_imported_param(sponte: bool) -> test_support::AnalyzedFixture {
    test_support::analyze_source_with_import_contract_la(
        r#"importa ex "norma:consolum" fixum prende
functio g(signatus ∪ nihil x) { prende(x) }
incipit { tacet }"#,
        std::collections::BTreeMap::new(),
        std::collections::BTreeMap::from([(
            "norma:consolum".to_owned(),
            imported_omittable_param_interface(sponte),
        )]),
    )
}

#[test]
fn optional_argument_into_imported_defaulted_non_sponte_param_is_sem010() {
    let result = analyze_optional_argument_into_imported_param(false);
    assert!(
        result.diagnostics.iter().any(|err| err.is_error()
            && (err).diagnostic_id == Some(radix_diagnostics::DiagnosticId::OptionalIntoPlainCell)),
        "expected optional_into_plain_cell, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn optional_argument_into_imported_sponte_param_is_accepted() {
    let result = analyze_optional_argument_into_imported_param(true);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn selective_import_function_member_types_call_through_alias() {
    let ok = eot_analyze_with_selective_interface(
        r#"importa ex "norma:consolum" fixum dic ut output,
incipit { output("salve") }"#,
    );
    assert!(
        ok.is_ok(),
        "interface-supplied signature must typecheck the aliased call: {:?}",
        ok.diagnostics
    );

    // The installed signature governs the call site: wrong arity fails.
    let bad = eot_analyze_with_selective_interface(
        r#"importa ex "norma:consolum" fixum dic ut output,
incipit { output() }"#,
    );
    assert!(
        bad.is_err(),
        "wrong-arity call through the alias must fail against the installed signature"
    );

    // The complete function value type sits on the caller-owned local DefId.
    let mut ok = ok;
    let output_name = ok.interner.intern("output");
    let def_id = ok
        .resolver
        .lookup(output_name)
        .expect("alias binding DefId");
    let symbol = ok.resolver.get_symbol(def_id).expect("alias symbol");
    let ty = symbol.ty.expect("alias must carry the function value type");
    assert!(
        matches!(ok.types.get(ty), crate::Type::Func(_)),
        "alias type must be the complete function value type"
    );
}

#[test]
fn selective_import_const_member_carries_interface_type() {
    let mut result = eot_analyze_with_selective_interface(
        r#"importa ex "norma:consolum" fixum PI ut pi,
incipit { tacet }"#,
    );
    assert!(
        result.is_ok(),
        "const member must bind with its interface type: {:?}",
        result.diagnostics
    );
    let pi_name = result.interner.intern("pi");
    let def_id = result
        .resolver
        .lookup(pi_name)
        .expect("const alias binding DefId");
    let symbol = result
        .resolver
        .get_symbol(def_id)
        .expect("const alias symbol");
    assert_eq!(
        symbol.ty,
        Some(result.types.primitive(crate::Primitive::Float)),
        "const alias must carry the interface-supplied value type"
    );
}

#[test]
fn selective_import_hir_carries_ordered_members_and_marker() {
    use radix_hir::{HirItemKind, HirModule};

    let mut result = eot_analyze_with_selective_interface(
        r#"importa ex "norma:consolum" fixum dic ut output, PI,
incipit { tacet }"#,
    );
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    let (dic, output, pi) = {
        let interner = &mut result.interner;
        (
            interner.intern("dic"),
            interner.intern("output"),
            interner.intern("PI"),
        )
    };
    let hir: &HirModule = result.hir.as_ref().expect("hir");
    let imports: Vec<_> = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Import(import) => Some(import),
            _ => None,
        })
        .collect();
    assert_eq!(imports.len(), 1, "one selective import item");
    let import = imports[0];
    assert!(import.selective, "selective marker must be set");
    let names: Vec<_> = import
        .items
        .iter()
        .map(|item| (item.name, item.alias))
        .collect();
    assert_eq!(
        names,
        vec![(dic, Some(output)), (pi, None)],
        "ordered exported spellings with caller-owned aliases"
    );

    // Legacy namespace imports keep the unmarked shape.
    let legacy = test_support::analyze_source_la(
        r#"importa ex "norma:consolum" consolum
incipit { tacet }"#,
    );
    assert!(legacy.is_ok(), "diagnostics: {:?}", legacy.diagnostics);
    let legacy_hir = legacy.hir.as_ref().expect("hir");
    let legacy_import = legacy_hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Import(import) => Some(import),
            _ => None,
        })
        .expect("legacy import item");
    assert!(!legacy_import.selective, "namespace import stays unmarked");
}

// ====================================================================// Typed zero `Type {}`: every annotation spelling is accepted before `{}`
// ====================================================================
#[test]
fn typed_zero_accepts_every_register_and_tensor_spelling() {
    let result = crate::test_support::analyze_source_la(
        r"
incipit {
    sit vf32[4] short_vector ← vf32[4] {}
    sit vector<f32, magnitudo 4> long_vector ← vector<f32, magnitudo 4> {}
    sit mf32[2, 2] short_matrix ← mf32[2, 2] {}
    sit matrix<f32, [2, 2]> long_matrix ← matrix<f32, [2, 2]> {}
    sit tf32[2, 3] short_tensor ← tf32[2, 3] {}
    sit tensor<f32, [2, 3]> long_tensor ← tensor<f32, [2, 3]> {}
}
",
    );
    assert!(
        result.is_ok(),
        "every typed-zero spelling must check: {:?}",
        result.diagnostics
    );
    let spelled = result
        .result
        .presentation
        .authored_types
        .iter()
        .filter(|authored| authored.site.slot == radix_hir::HirTypeSlot::TypedZero)
        .count();
    assert_eq!(spelled, 6, "each typed zero records its authored type");
}

#[test]
fn discarded_failable_promise_statements_are_errors() {
    for case in [
        include_str!(
            "../../../../corpus/behavior/typecheck/rejects-discarded-failable-promise/main.fab"
        ),
        include_str!(
            "../../../../corpus/behavior/typecheck/rejects-hole-failable-promise/main.fab"
        ),
    ] {
        let source = case.split_once("+++ faber\n").unwrap().1;
        let diagnostics = compile_and_diagnostics(source);
        let errors: Vec<_> = diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{diagnostics:?}");
        assert_eq!(
            errors[0].diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::FailablePromiseDropped)
        );
    }
}

#[test]
fn unused_failable_promise_is_error_without_lint() {
    let case = include_str!(
        "../../../../corpus/behavior/typecheck/rejects-unused-failable-promise/main.fab"
    );
    let source = case.split_once("+++ faber\n").unwrap().1;
    for lint in [false, true] {
        let mut config = crate::PassConfig::for_target(Target::HirRust);
        config.lint = lint;
        let result = test_support::analyze_source_with_config_la(source, config);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
        assert_eq!(
            errors[0].diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::FailablePromiseDropped)
        );
    }
}

#[test]
fn returned_failable_promise_is_not_an_unused_binding() {
    let source = r#"
functio fetch() fiet → signatus ⇥ textus { iace "bad" }
functio store() → fiet<signatus ⇥ textus> {
    sit fiet<signatus ⇥ textus> pending ← fetch()
    redde pending
}
"#;
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.lint = false;
    let result = test_support::analyze_source_with_config_la(source, config);
    assert!(
        !result.diagnostics.iter().any(|d| d.is_error()),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn unused_inferred_failable_promise_is_error_without_lint() {
    let source = r#"
functio fetch() fiet → signatus ⇥ textus { iace "bad" }
functio discard() { sit _ pending ← fetch() }
"#;
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.lint = false;
    let result = test_support::analyze_source_with_config_la(source, config);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
    assert_eq!(
        errors[0].diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::FailablePromiseDropped)
    );
}

#[test]
fn unused_failable_promise_parameter_is_error_without_lint() {
    let case = include_str!(
        "../../../../corpus/behavior/typecheck/rejects-unused-failable-promise-parameter/main.fab"
    );
    let source = case.split_once("+++ faber\n").unwrap().1;
    for lint in [false, true] {
        let mut config = crate::PassConfig::for_target(Target::HirRust);
        config.lint = lint;
        let result = test_support::analyze_source_with_config_la(source, config);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
        assert_eq!(
            errors[0].diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::FailablePromiseDropped)
        );
    }
}

#[test]
fn hole_failable_promise_parameter_is_error_without_lint() {
    let case = include_str!(
        "../../../../corpus/behavior/typecheck/rejects-hole-failable-promise-parameter/main.fab"
    );
    let source = case.split_once("+++ faber\n").unwrap().1;
    for lint in [false, true] {
        let mut config = crate::PassConfig::for_target(Target::HirRust);
        config.lint = lint;
        let result = test_support::analyze_source_with_config_la(source, config);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
        assert_eq!(
            errors[0].diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::FailablePromiseDropped)
        );
    }
}

#[test]
fn borrowed_failable_promise_parameter_is_not_dropped() {
    let source = "functio inspect(de fiet<signatus ⇥ textus> pending) {}";
    for lint in [false, true] {
        let mut config = crate::PassConfig::for_target(Target::HirRust);
        config.lint = lint;
        let result = test_support::analyze_source_with_config_la(source, config);
        assert!(
            !result.diagnostics.iter().any(|d| d.is_error()),
            "{:?}",
            result.diagnostics
        );
    }
}

#[test]
fn returned_failable_promise_parameter_is_not_dropped() {
    let source = r#"
functio forward(fiet<signatus ⇥ textus> pending) → fiet<signatus ⇥ textus> {
    redde pending
}
"#;
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.lint = false;
    let result = test_support::analyze_source_with_config_la(source, config);
    assert!(
        !result.diagnostics.iter().any(|d| d.is_error()),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn deferred_failable_promise_assignment_requires_use() {
    let case = include_str!(
        "../../../../corpus/behavior/typecheck/rejects-unused-deferred-failable-promise/main.fab"
    );
    let source = case.split_once("+++ faber\n").unwrap().1;
    for lint in [false, true] {
        let mut config = crate::PassConfig::for_target(Target::HirRust);
        config.lint = lint;
        let result = test_support::analyze_source_with_config_la(source, config);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 2, "{:?}", result.diagnostics);
        assert!(errors.iter().all(|error| error.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::FailablePromiseDropped)));
        assert!(errors.iter().any(|error| {
            source[error.span.start as usize..error.span.end as usize].contains("varia fiet")
        }));
        assert!(errors.iter().any(|error| {
            source[error.span.start as usize..error.span.end as usize].trim() == "pending ← fetch()"
        }));
    }
}

#[test]
fn uninitialized_failable_promise_is_not_dropped() {
    let source = r#"
functio fetch() fiet → signatus ⇥ textus { iace "bad" }
functio store() {
    varia fiet<signatus ⇥ textus> pending
}
"#;
    for lint in [false, true] {
        let mut config = crate::PassConfig::for_target(Target::HirRust);
        config.lint = lint;
        let result = test_support::analyze_source_with_config_la(source, config);
        assert!(
            !result.diagnostics.iter().any(|d| d.is_error()),
            "{:?}",
            result.diagnostics
        );
    }
}

#[test]
fn conditionally_consumed_failable_promise_is_error_without_lint() {
    let case = include_str!(
        "../../../../corpus/behavior/typecheck/rejects-conditionally-consumed-failable-promise/main.fab"
    );
    let source = case.split_once("+++ faber\n").unwrap().1;
    for lint in [false, true] {
        let mut config = crate::PassConfig::for_target(Target::HirRust);
        config.lint = lint;
        let result = test_support::analyze_source_with_config_la(source, config);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{:?}", result.diagnostics);
        assert_eq!(
            errors[0].diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::FailablePromiseDropped)
        );
    }
}

#[test]
fn failable_promise_consumed_in_both_branches_is_not_dropped() {
    let source = r#"
functio fetch() fiet → signatus ⇥ textus { iace "bad" }
functio consume(bivalens flag) fiet → vacuum ⇥ textus {
    sit fiet<signatus ⇥ textus> pending ← fetch()
    si flag { sit _ a ↢ pending } secus { sit _ b ↢ pending }
}
"#;
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.lint = false;
    let result = test_support::analyze_source_with_config_la(source, config);
    assert!(
        !result.diagnostics.iter().any(|d| d.is_error()),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn yield_await_checks_failable_alternate_exit() {
    let source = "functio pete() fiet → signatus ⇥ textus { redde 1 }\nfunctio flumen() flumen → signatus ⇥ textus { cede exspecta pete() }";
    let unit = analyze(source);
    assert!(unit.success(), "{:?}", unit.diagnostics);
    let mismatch = analyze(
        "functio pete() fiet → signatus ⇥ textus { redde 1 }\nfunctio flumen() flumen → signatus ⇥ signatus { cede exspecta pete() }",
    );
    assert!(mismatch.is_err());
    assert!(
        mismatch
            .err()
            .unwrap()
            .iter()
            .any(|error| error.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::AwaitFailableAlternateTypeMismatch))
    );
    let case = include_str!(
        "../../../../corpus/behavior/async-await/yield-await-failable-matching/main.fab"
    );
    let source = case
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    let case_unit = analyze(source);
    assert!(case_unit.success(), "{:?}", case_unit.diagnostics);
}

#[test]
fn selective_import_type_as_generic_argument_and_function_refusal() {
    let ok = eot_analyze_with_selective_interface(
        r#"importa ex "norma:consolum" fixum Vector ut Alias
functio f(lista<lista<Alias>> xs) → lista<lista<Alias>> { redde xs }
incipit { tacet }"#,
    );
    assert!(ok.is_ok(), "diagnostics: {:?}", ok.diagnostics);
    assert!(
        !ok.diagnostics
            .iter()
            .any(|err| err.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::WarnUnusedImport002)),
        "generic type use must count as an import use: {:?}",
        ok.diagnostics
    );
    let bad = eot_analyze_with_selective_interface(
        r#"importa ex "norma:consolum" fixum dic
functio f(lista<dic> xs) { tacet }
incipit { tacet }"#,
    );
    assert!(
        bad.diagnostics
            .iter()
            .any(|err| err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::NameNotType)),
        "diagnostics: {:?}",
        bad.diagnostics
    );
    let constant = eot_analyze_with_selective_interface(
        r#"importa ex "norma:consolum" fixum PI
functio f(lista<PI> xs) { tacet }
incipit { tacet }"#,
    );
    assert!(
        constant
            .diagnostics
            .iter()
            .any(|err| err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::NameNotType)),
        "diagnostics: {:?}",
        constant.diagnostics
    );
}

#[test]
fn keyword_carrier_annotations_follow_the_real_type_pipeline() {
    let unit = analyze(
        "functio a(fiet<fiunt<signatus>> x) → fiet<fiunt<signatus>> { redde x }\n\
         functio b(fiunt<fiet<signatus>> x) → fiunt<fiet<signatus>> { redde x }\n\
         functio c(flumen<signatus> x) → flumen<signatus> { redde x }\n\
         functio d(fiet<signatus ⇥ textus> x) → fiet<signatus ⇥ textus> { redde x }",
    );
    assert!(unit.success(), "diagnostics: {:?}", unit.diagnostics);
}
