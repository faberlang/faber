//! Unit tests for the carried-state reduction target admission gate.

use super::reject_carried_reduce;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_target::Target;

fn module_with_carried_reduce() -> HirModule {
    let init = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: None,
        span: Span::default(),
    };
    let nest = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Block(HirBlock::simple(
            vec![HirStatement {
                id: HirId(4),
                kind: HirStatementKind::ReduceStop,
                span: Span::default(),
            }],
            None,
            Span::default(),
        )),
        ty: None,
        span: Span::default(),
    };
    let expr = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::CarriedReduce {
            init: Box::new(init),
            carry: (DefId(1), Symbol(0)),
            state_ty: None,
            levels: 1,
            nest: Box::new(nest),
        },
        ty: None,
        span: Span::default(),
    };
    HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(5),
                kind: HirStatementKind::Expr(expr),
                span: Span::default(),
            }],
            None,
            Span::default(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn gate_admits_fhir_faber_and_mir_targets() {
    let hir = module_with_carried_reduce();
    assert!(reject_carried_reduce(&hir, Target::HirFhir).is_ok());
    assert!(reject_carried_reduce(&hir, Target::HirFaber).is_ok());
    assert!(reject_carried_reduce(&hir, Target::MirClif).is_ok());
    assert!(reject_carried_reduce(&hir, Target::MirWasm).is_ok());
    assert!(reject_carried_reduce(&hir, Target::HirPython).is_ok());
    assert!(reject_carried_reduce(&hir, Target::HirRust).is_ok());
    assert!(reject_carried_reduce(&hir, Target::HirTypeScript).is_ok());
    assert!(reject_carried_reduce(&hir, Target::HirSwift).is_ok());
    assert!(reject_carried_reduce(&hir, Target::HirGo).is_ok());
}

#[test]
fn gate_refuses_source_emitters() {
    let hir = module_with_carried_reduce();
    for target in [Target::HirC] {
        let err = reject_carried_reduce(&hir, target)
            .expect_err("source emitter must refuse carried reduce by name");
        assert!(
            err.args.iter().any(|arg| arg.name == "issue"
                && arg.value == "reducta_carry_target_unsupported_not_yet"),
            "unexpected args for {target:?}: {:?}",
            err.args
        );
    }
}
