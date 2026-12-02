//! Unit tests for the reduction binder-conversion target admission gate.

use super::reject_reduction_binder_conversion;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule,
    HirReductionLockstep, HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_target::Target;

#[derive(Clone, Copy, Debug)]
enum Carried {
    Prelude,
    RawBinding,
    LockstepRawBinding,
    PreludeWithFilter,
}

fn literal(id: u32, value: u64) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: None,
        span: Span::default(),
    }
}

fn reduction(carried: Option<Carried>) -> HirExpression {
    let carried_prelude = matches!(carried, Some(Carried::Prelude | Carried::PreludeWithFilter));
    let carried_raw = matches!(carried, Some(Carried::RawBinding));
    let carried_lockstep_raw = matches!(carried, Some(Carried::LockstepRawBinding));
    HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(literal(2, 4)),
            lockstep: carried_lockstep_raw
                .then(|| HirReductionLockstep {
                    source: literal(3, 4),
                    binding: (DefId(12), Symbol(12)),
                    raw_binding: Some((DefId(13), Symbol(13))),
                })
                .into_iter()
                .collect(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: false,
            binding: Some((DefId(10), Symbol(10))),
            filter: matches!(carried, Some(Carried::PreludeWithFilter))
                .then(|| Box::new(literal(4, 1))),
            body: Some(HirBlock::simple(Vec::new(), None, Span::default())),
            identity: None,
            mutable: false,
            prelude: carried_prelude
                .then(|| HirStatement {
                    id: HirId(5),
                    kind: HirStatementKind::Pass,
                    span: Span::default(),
                })
                .into_iter()
                .collect(),
            raw_binding: (carried_raw || matches!(carried, Some(Carried::PreludeWithFilter)))
                .then_some((DefId(11), Symbol(11))),
        },
        ty: None,
        span: Span::default(),
    }
}

fn module_with_reduction(carried: Option<Carried>) -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(6),
                kind: HirStatementKind::Expr(reduction(carried)),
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

fn assert_refused(target: Target, carried: Carried) {
    let hir = module_with_reduction(Some(carried));
    let err = reject_reduction_binder_conversion(&hir, target)
        .expect_err("source emitter must refuse reduction binder conversion by name");
    assert!(
        err.args.iter().any(|arg| arg.name == "issue"
            && arg.value == "reduction_binder_conversion_target_unsupported_not_yet"),
        "unexpected args for {target:?} with {carried:?}: {:?}",
        err.args
    );
}

#[test]
fn gate_refuses_six_source_emitters_for_every_conversion_shape() {
    for target in [
        Target::HirHaskell,
        Target::HirCobol,
        Target::HirSwift,
        Target::HirTypeScript,
        Target::HirPython,
        Target::HirOdin,
    ] {
        for carried in [
            Carried::Prelude,
            Carried::RawBinding,
            Carried::LockstepRawBinding,
            Carried::PreludeWithFilter,
        ] {
            assert_refused(target, carried);
        }
        assert!(
            reject_reduction_binder_conversion(&module_with_reduction(None), target).is_ok(),
            "plain reduction must pass the gate for {target:?}"
        );
    }
}

#[test]
fn gate_admits_executing_and_non_source_targets() {
    for target in [
        Target::HirRust,
        Target::HirGo,
        Target::HirC,
        Target::HirFortran,
        Target::HirPascal,
        Target::HirFhir,
        Target::HirFaber,
        Target::MirClif,
    ] {
        for carried in [
            Carried::Prelude,
            Carried::RawBinding,
            Carried::LockstepRawBinding,
            Carried::PreludeWithFilter,
        ] {
            assert!(
                reject_reduction_binder_conversion(&module_with_reduction(Some(carried)), target)
                    .is_ok(),
                "{target:?} must bypass the source-emitter refusal for {carried:?}"
            );
        }
    }
}
