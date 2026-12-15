//! Unit tests for the unbounded range loop target admission gate.

use super::reject_unbounded_range_loop;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirForMode, HirId, HirLiteral, HirModule,
    HirRangeKind, HirStatement, HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_target::Target;

fn module_with_unbounded_loop() -> HirModule {
    let start = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: None,
        span: Span::new(0, 0),
    };
    let end = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Literal(HirLiteral::Infinity),
        ty: None,
        span: Span::new(0, 1),
    };
    let iter = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Range {
            start: Box::new(start),
            end: Box::new(end),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            implied_start: true,
            descending: false,
            kind: HirRangeKind::Exclusive,
        },
        ty: None,
        span: Span::new(0, 1),
    };
    let loop_expr = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::For {
            mode: HirForMode::Range,
            coordinates: Vec::new(),
            filum: None,
            binding: DefId(1),
            binding_name: Symbol(1),
            binding_ty: None,
            iter: Box::new(iter),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(Vec::new(), None, Span::new(0, 1)),
            mutable: false,
        },
        ty: None,
        span: Span::new(0, 1),
    };
    HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(6),
                kind: HirStatementKind::Expr(loop_expr),
                span: Span::new(0, 1),
            }],
            None,
            Span::new(0, 1),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn gate_admits_fhir_faber_rust_c_python_typescript_and_mir_targets() {
    let hir = module_with_unbounded_loop();
    for target in [
        Target::HirFhir,
        Target::HirFaber,
        Target::HirRust,
        Target::HirC,
        Target::HirGo,
        Target::HirPython,
        Target::HirTypeScript,
        Target::MirClif,
        Target::MirWasm,
    ] {
        assert!(
            reject_unbounded_range_loop(&hir, target).is_ok(),
            "expected {target:?} to admit unbounded range loop"
        );
    }
}

#[test]
fn gate_admits_unused_implied_swift_loop() {
    assert!(reject_unbounded_range_loop(&module_with_unbounded_loop(), Target::HirSwift).is_ok());
}

#[test]
fn gate_refuses_secondary_source_emitters() {
    let mut hir = module_with_unbounded_loop();
    let HirStatementKind::Expr(loop_expr) = &mut hir.entry.as_mut().unwrap().statements[0].kind
    else {
        panic!()
    };
    let HirExpressionKind::For { iter, .. } = &mut loop_expr.kind else {
        panic!()
    };
    let HirExpressionKind::Range { implied_start, .. } = &mut iter.kind else {
        panic!()
    };
    *implied_start = false;
    for target in [Target::HirSwift] {
        let err = reject_unbounded_range_loop(&hir, target)
            .expect_err("secondary source emitter must refuse unbounded range loop by name");
        assert!(
            err.args.iter().any(|arg| arg.name == "issue"
                && arg.value == "unbounded_range_loop_target_unsupported_not_yet"),
            "unexpected args for {target:?}: {:?}",
            err.args
        );
    }
}
