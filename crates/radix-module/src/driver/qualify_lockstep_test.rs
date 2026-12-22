#![cfg(feature = "private-tests")]
//! Target qualification desugars lockstep heads only on compiling routes.

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{AnalyzeRequest, AnalyzedModule, Config, Session, analyze_source, qualify_for_target};
use crate::hir::visit::HirVisitor;
use crate::hir::{HirBlock, HirExpression, HirExpressionKind, HirId, HirStatement, HirStatementKind};
use radix_hir::HirReductionLockstep;
use radix_lexer::{Span, Symbol};
use radix_types::{DefId, IndexExpr, Primitive, Type};

const FIRST: DefId = DefId(301);
const SECOND: DefId = DefId(302);
const EXTRA: DefId = DefId(303);

/// The Faber source section of a corpus case, stopping at the next `+++ ` header.
fn faber_section(case: &'static str) -> &'static str {
    let (_, body) = case.split_once("+++ faber\n").expect("faber section");
    body.split_once("\n+++ ").map_or(body, |(source, _)| source)
}

fn config(target: Target) -> Config {
    Config::default()
        .with_latin_locale()
        .with_dev_locale_root()
        .with_target(target)
}

fn analyzed(target: Target) -> AnalyzedModule {
    let mut unit = analyze_source(
        &Session::new(config(target)),
        "qualify_lockstep.fab",
        "incipit {\n    nota 1\n}\n",
        AnalyzeRequest::default(),
    )
    .expect("the plain module analyzes");
    let integer = unit.types.primitive(Primitive::Int);
    let dim = unit.types.intern_index(IndexExpr::Literal(4));
    let shape = unit.types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor = unit.types.intern(Type::Tensor(integer, shape));
    let path = |def: DefId, id: u32, ty| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(def),
        ty: Some(ty),
        span: Span::default(),
    };
    let reduction = HirExpression {
        id: HirId(20),
        kind: HirExpressionKind::Reduction {
            op: radix_hir::HirReductionOp::Sum,
            source: Box::new(path(FIRST, 21, tensor)),
            lockstep: vec![HirReductionLockstep {
                source: path(SECOND, 22, tensor),
                binding: (EXTRA, Symbol(9)),
                raw_binding: None,
            }],
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((DefId(304), Symbol(10))),
            filter: None,
            body: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(24),
                    kind: HirStatementKind::Expr(path(EXTRA, 25, integer)),
                    span: Span::default(),
                }],
                None,
                Span::default(),
            )),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        ty: Some(integer),
        span: Span::default(),
    };
    unit.hir.entry = Some(HirBlock::simple(
        vec![HirStatement { id: HirId(23), kind: HirStatementKind::Expr(reduction), span: Span::default() }],
        None,
        Span::default(),
    ));
    unit
}

fn lockstep_count(unit: &AnalyzedModule) -> usize {
    struct Count(usize);
    impl HirVisitor for Count {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Reduction { lockstep, .. } = &expr.kind {
                self.0 += usize::from(!lockstep.is_empty());
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut count = Count(0);
    count.visit_program(&unit.hir);
    count.0
}

#[test]
fn compiling_routes_desugar_and_authored_routes_preserve_lockstep() {
    for target in [Target::HirRust, Target::MirClif] {
        let mut unit = analyzed(target);
        assert_eq!(lockstep_count(&unit), 1);
        qualify_for_target(&mut unit, &config(target), "qualify_lockstep.fab", "")
            .unwrap_or_else(|errors| panic!("{target:?}: {errors:?}"));
        assert_eq!(lockstep_count(&unit), 0, "{target:?} replaces the lockstep head");
        assert!(matches!(
            &unit.hir.entry.as_ref().unwrap().statements[0].kind,
            HirStatementKind::Expr(expr) if matches!(expr.kind, HirExpressionKind::Block(_))
        ));
    }
    for target in [Target::HirFaber, Target::HirFhir] {
        let mut unit = analyzed(target);
        qualify_for_target(&mut unit, &config(target), "qualify_lockstep.fab", "")
            .unwrap_or_else(|errors| panic!("{target:?}: {errors:?}"));
        assert_eq!(lockstep_count(&unit), 1, "{target:?} retains authored lockstep");
    }
}

#[test]
fn c_qualifies_range_led_lockstep_reductions_and_refuses_other_identities() {
    let range = |n: u32| HirExpression {
        id: HirId(89),
        ty: None,
        span: Span::default(),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(HirExpression {
                id: HirId(90),
                kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
                ty: None,
                span: Span::default(),
            }),
            end: Box::new(HirExpression {
                id: HirId(91),
                kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(n.into())),
                ty: None,
                span: Span::default(),
            }),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: radix_hir::HirRangeKind::Exclusive,
            implied_start: true,
        },
    };
    let plant_range_primary = |unit: &mut AnalyzedModule| {
        let HirStatementKind::Expr(reduction) = &mut unit.hir.entry.as_mut().unwrap().statements[0].kind else {
            panic!()
        };
        let HirExpressionKind::Reduction { source, .. } = &mut reduction.kind else {
            panic!()
        };
        **source = range(4);
    };
    // A range-led head keeps its lockstep form for the C reduction walk.
    let mut admitted = analyzed(Target::HirC);
    plant_range_primary(&mut admitted);
    qualify_for_target(&mut admitted, &config(Target::HirC), "qualify_lockstep.fab", "")
        .unwrap_or_else(|errors| panic!("{errors:?}"));
    assert_eq!(
        lockstep_count(&admitted),
        1,
        "the C route keeps the lockstep head for its reduction walk"
    );
    // An identity outside the C fold subset keeps the named refusal.
    let mut refused = analyzed(Target::HirC);
    plant_range_primary(&mut refused);
    let HirStatementKind::Expr(reduction) = &mut refused.hir.entry.as_mut().unwrap().statements[0].kind else {
        panic!()
    };
    let HirExpressionKind::Reduction { op, .. } = &mut reduction.kind else {
        panic!()
    };
    *op = radix_hir::HirReductionOp::ArgMax;
    let errors = qualify_for_target(&mut refused, &config(Target::HirC), "qualify_lockstep.fab", "").unwrap_err();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0].diagnostic_id, Some(DiagnosticId::ReductionLockstepUnsupported));
}

#[test]
fn go_qualifies_range_led_lockstep_reductions_and_refuses_other_identities() {
    // The planted sources must carry the interval types the Go arm reads; the
    // C arm reads only the range expression kind, so it plants bare ranges
    // and keeps its tensor companion.
    let plant_range_sources = |unit: &mut AnalyzedModule| {
        let integer = unit.types.primitive(Primitive::Int);
        let step = unit.types.intern_index(IndexExpr::Literal(1));
        let range_ty = unit.types.intervallum_with_step(integer, step);
        let range = |id: u32| HirExpression {
            id: HirId(id),
            ty: Some(range_ty),
            span: Span::default(),
            kind: HirExpressionKind::Range {
                descending: false,
                start: Box::new(HirExpression {
                    id: HirId(id + 1),
                    kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
                    ty: Some(integer),
                    span: Span::default(),
                }),
                end: Box::new(HirExpression {
                    id: HirId(id + 2),
                    kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(4)),
                    ty: Some(integer),
                    span: Span::default(),
                }),
                step: None,
                step_fact: radix_hir::HirRangeStepFact::Absent,
                kind: radix_hir::HirRangeKind::Exclusive,
                implied_start: true,
            },
        };
        let HirStatementKind::Expr(reduction) = &mut unit.hir.entry.as_mut().unwrap().statements[0].kind else {
            panic!()
        };
        let HirExpressionKind::Reduction { source, lockstep, .. } = &mut reduction.kind else {
            panic!()
        };
        **source = range(89);
        lockstep[0].source = range(93);
    };
    // A range-led head keeps its lockstep form for the Go reduction walk.
    let mut admitted = analyzed(Target::HirGo);
    plant_range_sources(&mut admitted);
    qualify_for_target(&mut admitted, &config(Target::HirGo), "qualify_lockstep.fab", "")
        .unwrap_or_else(|errors| panic!("{errors:?}"));
    assert_eq!(
        lockstep_count(&admitted),
        1,
        "the Go route keeps the lockstep head for its reduction walk"
    );
    // An operator outside the shared walk's fold subset keeps the named refusal.
    let mut refused = analyzed(Target::HirGo);
    plant_range_sources(&mut refused);
    let HirStatementKind::Expr(reduction) = &mut refused.hir.entry.as_mut().unwrap().statements[0].kind else {
        panic!()
    };
    let HirExpressionKind::Reduction { op, .. } = &mut reduction.kind else {
        panic!()
    };
    *op = radix_hir::HirReductionOp::ArgMax;
    let errors = qualify_for_target(&mut refused, &config(Target::HirGo), "qualify_lockstep.fab", "").unwrap_err();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0].diagnostic_id, Some(DiagnosticId::ReductionLockstepUnsupported));
    // A written identity outside the shared walk keeps the named refusal too.
    let mut identity = analyzed(Target::HirGo);
    plant_range_sources(&mut identity);
    let HirStatementKind::Expr(reduction) = &mut identity.hir.entry.as_mut().unwrap().statements[0].kind else {
        panic!()
    };
    let HirExpressionKind::Reduction { identity: vel, .. } = &mut reduction.kind else {
        panic!()
    };
    *vel = Some(Box::new(HirExpression {
        id: HirId(92),
        kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
        ty: None,
        span: Span::default(),
    }));
    let errors = qualify_for_target(&mut identity, &config(Target::HirGo), "qualify_lockstep.fab", "").unwrap_err();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0].diagnostic_id, Some(DiagnosticId::ReductionLockstepUnsupported));
}

#[test]
fn range_lockstep_is_refused_by_compiling_targets() {
    for target in [Target::HirRust, Target::MirClif] {
        let mut unit = analyzed(target);
        let HirStatementKind::Expr(reduction) = &mut unit.hir.entry.as_mut().unwrap().statements[0].kind else {
            panic!()
        };
        let HirExpressionKind::Reduction { source, .. } = &mut reduction.kind else {
            panic!()
        };
        let literal = |n: u32| HirExpression {
            id: HirId(90 + n),
            kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(n.into())),
            ty: None,
            span: Span::default(),
        };
        **source = HirExpression {
            id: HirId(89),
            ty: None,
            span: Span::default(),
            kind: HirExpressionKind::Range {
                descending: false,
                start: Box::new(literal(0)),
                end: Box::new(literal(4)),
                step: None,
                step_fact: radix_hir::HirRangeStepFact::Absent,
                kind: radix_hir::HirRangeKind::Exclusive,
                implied_start: true,
            },
        };
        let result = qualify_for_target(&mut unit, &config(target), "qualify_lockstep.fab", "");
        if target == Target::MirClif {
            assert!(result.is_ok(), "range primary with rank-one tensor qualifies: {result:?}");
            continue;
        }
        let errors = result.unwrap_err();
        assert_eq!(errors.len(), 1, "{target:?}: {errors:?}");
        assert_eq!(errors[0].diagnostic_id, Some(DiagnosticId::ReductionLockstepUnsupported));
    }
}

#[test]
fn joined_range_after_tensor_is_supported_only_by_clif() {
    for target in [Target::HirRust, Target::MirClif] {
        let mut unit = analyzed(target);
        let HirStatementKind::Expr(reduction) = &mut unit.hir.entry.as_mut().unwrap().statements[0].kind else {
            panic!()
        };
        let HirExpressionKind::Reduction { lockstep, .. } = &mut reduction.kind else {
            panic!()
        };
        let literal = |n: u32| HirExpression {
            id: HirId(90 + n),
            kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(n.into())),
            ty: None,
            span: Span::default(),
        };
        lockstep[0].source = HirExpression {
            id: HirId(89),
            ty: None,
            span: Span::default(),
            kind: HirExpressionKind::Range {
                descending: false,
                start: Box::new(literal(0)),
                end: Box::new(literal(4)),
                step: None,
                step_fact: radix_hir::HirRangeStepFact::Absent,
                kind: radix_hir::HirRangeKind::Exclusive,
                implied_start: true,
            },
        };
        let result = qualify_for_target(&mut unit, &config(target), "qualify_lockstep.fab", "");
        if target == Target::MirClif {
            assert!(result.is_ok(), "{result:?}");
            continue;
        }
        let errors = result.unwrap_err();
        assert_eq!(errors.len(), 1, "{target:?}: {errors:?}");
        assert_eq!(errors[0].diagnostic_id, Some(DiagnosticId::ReductionLockstepUnsupported));
    }
}

const COMPILING_TARGETS: [Target; 12] = [
    Target::HirRust,
    Target::HirTypeScript,
    Target::HirGo,
    Target::HirSwift,
    Target::HirPython,
    Target::HirC,
    Target::MirClif,
    Target::MirAmd,
    Target::MirWasm,
    Target::MirStepper,
    Target::MirMetal,
    Target::MirScena,
];

#[test]
fn authored_range_lockstep_reaches_qualification() {
    for (latin, source) in [
        (
            true,
            "incipit { nota reducta via summa usque 0 cum 0 … 0 sit x cum y { redde x + y } }",
        ),
        (
            true,
            "incipit { nota reducta via summa ex 0 … 0 cum usque 0 sit x cum y { redde x + y } }",
        ),
        (
            false,
            "main { print reduce via sum inclusive 0 with 0 … 0 let x with y { return x + y } }",
        ),
        (
            false,
            "main { print reduce via sum from 0 … 0 with inclusive 0 let x with y { return x + y } }",
        ),
        (
            true,
            "incipit { nota reducta via summa ante -3 cum usque -1 sit x cum y { redde x + y } }",
        ),
        (
            true,
            "incipit { nota reducta via summa usque -1 cum ante 0 sit x cum y { redde x + y } }",
        ),
        (
            false,
            "main { print reduce via sum exclusive -3 with inclusive -1 let x with y { return x + y } }",
        ),
        (
            false,
            "main { print reduce via sum inclusive -1 with exclusive 0 let x with y { return x + y } }",
        ),
        (
            true,
            "incipit { nota reducta via summa ante 4 cum 0 ‥ 4 sit x cum y { redde x + y } }",
        ),
        (
            true,
            "incipit { nota reducta via summa ex 0 ‥ 4 cum ante 4 sit x cum y { redde x + y } }",
        ),
        (
            false,
            "main { print reduce via sum exclusive 4 with 0 ‥ 4 let x with y { return x + y } }",
        ),
        (
            false,
            "main { print reduce via sum from 0 ‥ 4 with exclusive 4 let x with y { return x + y } }",
        ),
        (
            false,
            "main { print reduce via sum exclusive 0 step 2 with inclusive -1 step 3 let x with y { return x + y } }",
        ),
        (
            true,
            "incipit { nota reducta via summa usque -1 per 3 cum ante 0 per 2 sit x cum y { redde x + y } }",
        ),
    ] {
        for target in COMPILING_TARGETS {
            let cfg = Config::default().with_dev_locale_root().with_target(target);
            let cfg = if latin { cfg.with_latin_locale() } else { cfg };
            let analysis_cfg = cfg.clone().with_target(Target::HirFaber);
            let mut unit = analyze_source(&Session::new(analysis_cfg), "ranges.fab", source, AnalyzeRequest::default())
                .unwrap_or_else(|errors| panic!("{source}: {errors:?}"));
            assert_eq!(lockstep_count(&unit), 1);
            if matches!(
                target,
                Target::HirSwift
                    | Target::HirTypeScript
                    | Target::HirC
                    | Target::HirGo
                    | Target::MirClif
                    | Target::MirAmd
                    | Target::MirWasm
                    | Target::MirStepper
                    | Target::MirMetal
                    | Target::MirScena
            ) {
                // Haskell, Swift, TypeScript, COBOL, C, Go, and MIR use plain range
                // walks; COBOL's and C's qualification checks additionally
                // verify the emitter's result/operator subset.
                qualify_for_target(&mut unit, &cfg, "ranges.fab", source)
                    .unwrap_or_else(|errors| panic!("{target:?}: {source}: {errors:?}"));
                assert_eq!(lockstep_count(&unit), 1, "{target:?} keeps the authored head");
                continue;
            }
            let errors = qualify_for_target(&mut unit, &cfg, "ranges.fab", source).unwrap_err();
            assert_eq!(errors.len(), 1, "{target:?}: {errors:?}");
            assert_eq!(errors[0].diagnostic_id, Some(DiagnosticId::ReductionLockstepUnsupported));
            assert!(
                errors[0].args.iter().all(|arg| arg.name == "issue"),
                "expected no extra args: {:?}",
                errors[0].args
            );
        }
    }
}

#[test]
fn authored_mixed_range_tensor_lockstep_reaches_qualification() {
    for (latin, source) in [
        (
            true,
            "functio t(tensor<signatus, [4]> a) → signatus { redde reducta via summa ante 4 cum a sit x cum y { redde x + y } } incipit { }",
        ),
        (
            true,
            "functio t(tensor<signatus, [4]> a) → signatus { redde reducta via summa ex a cum ante 4 sit x cum y { redde x + y } } incipit { }",
        ),
        (
            false,
            "fn t(tensor<signed, [4]> a) → signed { return reduce via sum exclusive 4 with a let x with y { return x + y } } main { }",
        ),
        (
            false,
            "fn t(tensor<signed, [4]> a) → signed { return reduce via sum from a with exclusive 4 let x with y { return x + y } } main { }",
        ),
        (
            false,
            "fn t(tensor<signed, [4]> a, signed n) → signed { return reduce via sum exclusive n with a let x with y { return x + y } } main { }",
        ),
        (
            false,
            "fn t(tensor<signed, [4]> a, signed n) → signed { return reduce via sum from a with exclusive n let x with y { return x + y } } main { }",
        ),
    ] {
        for target in COMPILING_TARGETS {
            let cfg = Config::default().with_dev_locale_root().with_target(target);
            let cfg = if latin { cfg.with_latin_locale() } else { cfg };
            let analysis_cfg = cfg.clone().with_target(Target::HirFaber);
            let mut unit = analyze_source(&Session::new(analysis_cfg), "mixed.fab", source, AnalyzeRequest::default())
                .unwrap_or_else(|errors| panic!("{source}: {errors:?}"));
            if matches!(target, Target::HirC | Target::MirClif | Target::MirStepper) {
                // C and the MIR hosts admit these mixed heads.
                qualify_for_target(&mut unit, &cfg, "mixed.fab", source)
                    .unwrap_or_else(|errors| panic!("{target:?}: {source}: {errors:?}"));
                assert_eq!(lockstep_count(&unit), 1, "{target:?} keeps the authored head");
                continue;
            }
            let errors = qualify_for_target(&mut unit, &cfg, "mixed.fab", source).unwrap_err();
            assert_eq!(errors.len(), 1, "{target:?}: {errors:?}");
            assert_eq!(errors[0].diagnostic_id, Some(DiagnosticId::ReductionLockstepUnsupported));
            assert!(
                errors[0].args.iter().all(|arg| arg.name == "issue"),
                "expected no extra args: {:?}",
                errors[0].args
            );
        }
    }
}

#[test]
fn clif_range_direction_regression_analyzes() {
    let cfg = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);
    let source = faber_section(include_str!("../../../../corpus/behavior/range-direction-regression/main.fab"));
    let errors = match analyze_source(
        &Session::new(cfg),
        "range-direction-regression.fab",
        source,
        AnalyzeRequest::default(),
    ) {
        Ok(_) => return,
        Err(errors) => errors,
    };
    assert!(
        errors
            .iter()
            .all(|error| error.diagnostic_id == Some(DiagnosticId::TypeHasNoField)),
        "{errors:?}"
    );
}

#[test]
fn clif_range_lockstep_length_checks_precede_target_refusal() {
    let cfg = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);
    for (source, id) in [
        (
            "main { print reduce via sum from 1 … 3 with 10 … 11 let x with y { return x + y } }",
            DiagnosticId::ForLoopLockstepLengthMismatch,
        ),
        (
            "main { print reduce via sum exclusive 3 with exclusive 2 let x with y { return x + y } }",
            DiagnosticId::ForLoopLockstepLengthMismatch,
        ),
        (
            "fn t(signed n) → signed { return reduce via sum exclusive n with exclusive 3 let x with y { return x + y } } main { }",
            DiagnosticId::ForLoopLockstepLengthUnproven,
        ),
        (
            "fn t(tensor<signed, [4]> a) → signed { return reduce via sum exclusive 3 with a let x with y { return x + y } } main { }",
            DiagnosticId::ForLoopLockstepLengthMismatch,
        ),
    ] {
        let errors = match analyze_source(&Session::new(cfg.clone()), "ranges.fab", source, AnalyzeRequest::default()) {
            Ok(_) => panic!("expected {id:?}: {source}"),
            Err(errors) => errors,
        };
        assert!(
            errors.iter().any(|error| error.diagnostic_id == Some(id)),
            "{source}: {errors:?}"
        );
    }
}

#[test]
fn clif_three_range_lockstep_checks_every_source_before_qualification() {
    let cfg = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);
    for (source, id) in [
        (
            "main { print reduce via sum exclusive 3 with exclusive 3 with exclusive 3 let x with y with z { return x + y + z } }",
            None,
        ),
        (
            "main { print reduce via sum exclusive 3 with exclusive 2 with exclusive 3 let x with y with z { return x + y + z } }",
            Some(DiagnosticId::ForLoopLockstepLengthMismatch),
        ),
        (
            "main { print reduce via sum exclusive 3 with exclusive 3 with exclusive 2 let x with y with z { return x + y + z } }",
            Some(DiagnosticId::ForLoopLockstepLengthMismatch),
        ),
    ] {
        let result = analyze_source(&Session::new(cfg.clone()), "ranges.fab", source, AnalyzeRequest::default());
        match id {
            None => {
                let unit = result.unwrap_or_else(|errors| panic!("expected qualification: {source}: {errors:?}"));
                assert_eq!(lockstep_count(&unit), 1, "{source}");
            }
            Some(id) => {
                let Err(errors) = result else {
                    panic!("expected {id:?}: {source}");
                };
                assert!(
                    errors.iter().any(|error| error.diagnostic_id == Some(id)),
                    "{source}: {errors:?}"
                );
            }
        }
    }
}

#[test]
fn clif_qualifies_authored_range_lockstep_corpus_cases() {
    // The corpus cases now lower on clif, so they stay parse-clean and keep the
    // authored lockstep head through qualification.
    let cfg = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);
    for (name, case) in [
        (
            "corpus/behavior/reduction/range-lockstep-folds/main.fab",
            include_str!("../../../../corpus/behavior/reduction/range-lockstep-folds/main.fab"),
        ),
        (
            "corpus/behavior/reduction/range-lockstep-implied/main.fab",
            include_str!("../../../../corpus/behavior/reduction/range-lockstep-implied/main.fab"),
        ),
    ] {
        assert!(case.contains("+++ text stdout"), "{name}");
        let source = faber_section(case);
        assert!(!source.contains("+++ "), "{name} stops at the next section");
        let unit = analyze_source(&Session::new(cfg.clone()), name, source, AnalyzeRequest::default())
            .unwrap_or_else(|errors| panic!("expected qualification: {name}: {errors:?}"));
        assert!(lockstep_count(&unit) > 0, "{name} keeps its authored heads");
    }
}

#[test]
fn migrated_lockstep_join_corpus_sources_keep_their_declared_outcomes() {
    // The C concept check keeps a clean analysis with the joined tensor head.
    let c_cfg = Config::default()
        .with_dev_locale_root()
        .with_target(Target::HirC);
    let analyzed = analyze_source(
        &Session::new(c_cfg),
        "reducta-lockstep-check.fab",
        faber_section(include_str!(
            "../../../../corpus/reference/concept/reducta-range-en/reducta-lockstep-check.fab"
        )),
        AnalyzeRequest::default(),
    )
    .unwrap_or_else(|errors| panic!("reducta-lockstep-check: {errors:?}"));
    assert!(
        !analyzed
            .diagnostics
            .iter()
            .any(crate::diagnostics::Diagnostic::is_error)
    );

    // The implied-range mismatch oracle still refuses the walk lengths, not the join.
    let clif_cfg = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);
    let errors = match analyze_source(
        &Session::new(clif_cfg),
        "invalid-lockstep-reduction-mismatch.fab",
        faber_section(include_str!(
            "../../../../corpus/reference/concept/range-head-sugar-en/invalid-lockstep-reduction-mismatch.fab"
        )),
        AnalyzeRequest::default(),
    ) {
        Ok(_) => panic!("expected E0924"),
        Err(errors) => errors,
    };
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(DiagnosticId::ForLoopLockstepLengthMismatch)),
        "{errors:?}"
    );
}

#[test]
fn authored_range_lockstep_length_diagnostics() {
    for (latin, source, id, lengths) in [
        (
            false,
            "main { print reduce via sum exclusive -1 with inclusive 0 let x with y { return x + y } }",
            DiagnosticId::ForLoopLockstepLengthMismatch,
            Some(("0", "1")),
        ),
        (
            false,
            "main { print reduce via sum inclusive 0 with exclusive -1 let x with y { return x + y } }",
            DiagnosticId::ForLoopLockstepLengthMismatch,
            Some(("1", "0")),
        ),
        (
            true,
            "incipit { nota reducta via summa ante -1 cum usque 0 sit x cum y { redde x + y } }",
            DiagnosticId::ForLoopLockstepLengthMismatch,
            Some(("0", "1")),
        ),
        (
            true,
            "incipit { nota reducta via summa usque 0 cum ante -1 sit x cum y { redde x + y } }",
            DiagnosticId::ForLoopLockstepLengthMismatch,
            Some(("1", "0")),
        ),
        (
            false,
            "fn t(signed n) → signed { return reduce via sum exclusive n with inclusive -1 let x with y { return x + y } } main { }",
            DiagnosticId::ForLoopLockstepLengthUnproven,
            None,
        ),
        (
            true,
            "functio t(signatus n) → signatus { redde reducta via summa usque -1 cum ante n sit x cum y { redde x + y } } incipit { }",
            DiagnosticId::ForLoopLockstepLengthUnproven,
            None,
        ),
    ] {
        let cfg = Config::default()
            .with_dev_locale_root()
            .with_target(Target::HirFaber);
        let cfg = if latin { cfg.with_latin_locale() } else { cfg };
        let errors = match analyze_source(&Session::new(cfg), "ranges.fab", source, AnalyzeRequest::default()) {
            Ok(_) => panic!("expected {id:?}: {source}"),
            Err(errors) => errors,
        };
        let error = errors
            .iter()
            .find(|error| error.diagnostic_id == Some(id))
            .unwrap_or_else(|| panic!("{source}: {errors:?}"));
        if let Some((expected, actual)) = lengths {
            for (name, value) in [("expected", expected), ("actual", actual)] {
                assert_eq!(
                    error
                        .args
                        .iter()
                        .find(|arg| arg.name == name)
                        .unwrap()
                        .value,
                    value
                );
            }
        } else {
            assert!(
                error.args.iter().all(|arg| arg.name == "issue"),
                "expected no extra args: {:?}",
                error.args
            );
        }
    }
}

/// A converted lockstep binder converts its member before the term. The desugared
/// shaped path carries that in the reduction prelude; a C range-led head keeps
/// its lockstep form for the native walk.
#[test]
fn a_converted_lockstep_binder_qualifies_c_and_desugars_shaped_ones() {
    let plant_converted_extra = |unit: &mut AnalyzedModule| {
        let integer = unit.types.primitive(Primitive::Int);
        let HirStatementKind::Expr(reduction) = &mut unit.hir.entry.as_mut().unwrap().statements[0].kind else {
            panic!()
        };
        let HirExpressionKind::Reduction { prelude, .. } = &mut reduction.kind else {
            panic!()
        };
        prelude.push(HirStatement {
            id: HirId(40),
            kind: HirStatementKind::Local(radix_hir::HirLocal {
                def_id: EXTRA,
                name: Symbol(9),
                ty: Some(integer),
                init: Some(HirExpression {
                    id: HirId(41),
                    kind: HirExpressionKind::Conversion {
                        source: Box::new(HirExpression {
                            id: HirId(42),
                            kind: HirExpressionKind::Path(DefId(305)),
                            ty: Some(integer),
                            span: Span::default(),
                        }),
                        target: radix_hir::HirConversionTarget::Type(integer),
                        params: Vec::new(),
                        recovery: None,
                        route: None,
                        implicit: None,
                    },
                    ty: Some(integer),
                    span: Span::default(),
                }),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span: Span::default(),
        });
    };
    // Shaped sources desugar, so the converted member rides the prelude of one walk.
    let mut shaped = analyzed(Target::HirRust);
    plant_converted_extra(&mut shaped);
    qualify_for_target(&mut shaped, &config(Target::HirRust), "qualify_lockstep.fab", "")
        .unwrap_or_else(|errors| panic!("{errors:?}"));
    assert_eq!(lockstep_count(&shaped), 0, "the shaped head desugars");

    // A written range keeps the lockstep head for the native C walk.
    let mut refused = analyzed(Target::HirC);
    let HirStatementKind::Expr(reduction) = &mut refused.hir.entry.as_mut().unwrap().statements[0].kind else {
        panic!()
    };
    let HirExpressionKind::Reduction { source, .. } = &mut reduction.kind else {
        panic!()
    };
    **source = HirExpression {
        id: HirId(89),
        ty: None,
        span: Span::default(),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(HirExpression {
                id: HirId(90),
                kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
                ty: None,
                span: Span::default(),
            }),
            end: Box::new(HirExpression {
                id: HirId(91),
                kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(4)),
                ty: None,
                span: Span::default(),
            }),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: radix_hir::HirRangeKind::Exclusive,
            implied_start: true,
        },
    };
    plant_converted_extra(&mut refused);
    qualify_for_target(&mut refused, &config(Target::HirC), "qualify_lockstep.fab", "")
        .expect("the C native walk supports converted members");
    assert_eq!(lockstep_count(&refused), 1);
}

#[test]
fn clif_qualify_lockstep_tensor_extra_rank_boundary() {
    let cfg = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);
    let source = include_str!("../../../../corpus/behavior/reduction/joined-range-tensor-rank-two-refused/main.fab")
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    let source = format!(
        "{}\nmain {{ }}",
        source
            .split_once("fn fold")
            .unwrap()
            .1
            .split_once("\nmain {")
            .map(|(function, _)| format!("fn fold{function}"))
            .unwrap()
    );
    let analysis_cfg = cfg.clone().with_target(Target::HirFaber);
    let mut unit = analyze_source(&Session::new(analysis_cfg), "rank.fab", &source, AnalyzeRequest::default())
        .expect("rank-two head is semantically admitted");
    qualify_for_target(&mut unit, &cfg, "rank.fab", &source).expect("rank-two guarded walk qualifies");
    let rejected = faber_section(include_str!(
        "../../../../corpus/reference/reject/reducta/reducta-lockstep-range-source.fab"
    ));
    let mut unit = analyze_source(
        &Session::new(cfg.clone().with_target(Target::HirFaber)),
        "optional_range.fab",
        rejected,
        AnalyzeRequest::default(),
    )
    .expect("optional tensor companion is semantically admitted");
    let errors = qualify_for_target(&mut unit, &cfg, "optional_range.fab", rejected)
        .expect_err("optional tensor companion is refused at qualification");
    assert_eq!(errors[0].diagnostic_id, Some(DiagnosticId::ReductionLockstepUnsupported));
}

#[test]
fn clif_qualify_lockstep_range_tensor_behavior_case() {
    let cfg = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);
    let source = include_str!("../../../../corpus/behavior/reduction/joined-range-tensor-fold/main.fab")
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    let analysis_cfg = cfg.clone().with_target(Target::HirFaber);
    let mut unit = analyze_source(&Session::new(analysis_cfg), "tensor.fab", source, AnalyzeRequest::default())
        .expect("range and tensor head analyzes");
    qualify_for_target(&mut unit, &cfg, "tensor.fab", source).expect("clif range-tensor heads qualify");
}

#[test]
fn clif_qualify_lockstep_tensor_first_behavior_case() {
    let cfg = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);
    let source = r#"
fn sums(tensor<signed, [3]> a) → signed { return reduce via sum from a with exclusive 3 let x with i { return x + i } }
fn reversed(tensor<signed, [3]> a) → signed { return reduce via sum exclusive 3 with a let i with x { return x + i } }
fn converted(tensor<signed, [3]> a) → f32 { return reduce via sum from a with exclusive 3 let x ↦ f32 with i { return x + (i ↦ f32) } }
fn converted_extra(tensor<signed, [3]> a) → f32 { return reduce via sum from a with exclusive 3 let x with i ↦ f32 { return (x ↦ f32) + i } }
fn multiple(tensor<signed, [3]> a, tensor<signed, [3]> b) → signed { return reduce via sum from a with b with exclusive 3 let x with y with i { return x + y + i } }
fn first(tensor<signed, [3]> a) → signed ∪ none { return reduce via first from a with exclusive 3 let x with i { return i ≡ 1 } }
fn positional(tensor<signed, [3]> a) → signed { return reduce via argmax from a with exclusive 3 let x with i { return x + i } }
fn empty(tensor<signed, [0]> a) → signed ∪ none { return reduce via argmin from a with exclusive 0 let x with i { return x + i } }
fn fallback(tensor<signed, [0]> a) → signed { return reduce via argmax from a with exclusive 0 let x with i { return x + i } coalesce 7 }
main { }
"#;
    let mut unit = analyze_source(
        &Session::new(cfg.clone().with_target(Target::HirFaber)),
        "tensor_first.fab",
        source,
        AnalyzeRequest::default(),
    )
    .expect("tensor-first heads analyze");
    struct SyntheticWalk(bool);
    impl HirVisitor for SyntheticWalk {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Reduction { source, coordinates, walk_coordinates, .. } = &expr.kind
                && !matches!(source.kind, HirExpressionKind::Range { .. })
                && coordinates.is_empty()
                && !walk_coordinates.is_empty()
            {
                self.0 = true;
            }
            crate::hir::visit::walk_expr(self, expr);
        }
    }
    let mut walk = SyntheticWalk(false);
    walk.visit_program(&unit.hir);
    assert!(walk.0, "analysis produced a synthetic tensor walk coordinate");
    qualify_for_target(&mut unit, &cfg, "tensor_first.fab", source).expect("clif tensor-first heads qualify");
    let rejected = faber_section(include_str!(
        "../../../../corpus/reference/reject/reducta/reducta-lockstep-unsupported.fab"
    ));
    let errors = match analyze_source(&Session::new(cfg.clone()), "rank.fab", rejected, AnalyzeRequest::default()) {
        Err(errors) => errors,
        Ok(mut unit) => qualify_for_target(&mut unit, &cfg, "rank.fab", rejected)
            .expect_err("optional tensor cells must be refused"),
    };
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(DiagnosticId::ReductionLockstepUnsupported)),
        "{errors:?}"
    );
    let optional = "fn fold(tensor<signed ∪ none, [2]> a) → signed { return reduce via sum from a with exclusive 2 let x with i { return i + (x coalesce 0) } } main { }";
    let mut unit = analyze_source(
        &Session::new(cfg.clone().with_target(Target::HirFaber)),
        "optional.fab",
        optional,
        AnalyzeRequest::default(),
    )
    .expect("optional tensor analyzes");
    let errors =
        qualify_for_target(&mut unit, &cfg, "optional.fab", optional).expect_err("optional primary cells are refused");
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(DiagnosticId::ReductionLockstepUnsupported)),
        "{errors:?}"
    );
}

#[test]
fn clif_qualify_lockstep_refuses_optional_tensor_cells() {
    let cfg = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);
    let source = include_str!("../../../../corpus/behavior/reduction/joined-range-tensor-optional-refused/main.fab")
        .split_once("+++ faber\n")
        .unwrap()
        .1;
    let mut unit = analyze_source(
        &Session::new(cfg.clone().with_target(Target::HirFaber)),
        "optional.fab",
        source,
        AnalyzeRequest::default(),
    )
    .expect("optional tensor head analyzes");
    let errors =
        qualify_for_target(&mut unit, &cfg, "optional.fab", source).expect_err("optional cells remain refused");
    assert_eq!(errors[0].diagnostic_id, Some(DiagnosticId::ReductionLockstepUnsupported));
}

#[test]
fn clif_lockstep_reject_corpus_diagnostics() {
    let cases = [
        (
            include_str!("../../../../corpus/reference/reject/reducta/reducta-lockstep-filum-refused.fab"),
            true,
            DiagnosticId::ReductionLockstepLaneRefused,
        ),
        (
            include_str!("../../../../corpus/reference/reject/reducta/reducta-lockstep-group-refused.fab"),
            true,
            DiagnosticId::ReductionLockstepGroupRefused,
        ),
        (
            include_str!("../../../../corpus/reference/reject/reducta/reducta-lockstep-runtime-extent.fab"),
            true,
            DiagnosticId::ReductionLockstepShapeUnproven,
        ),
        (
            include_str!("../../../../corpus/reference/reject/reducta/reducta-lockstep-shape-mismatch.fab"),
            true,
            DiagnosticId::ReductionLockstepShapeUnproven,
        ),
        (
            include_str!("../../../../corpus/reference/reject/reducta/reducta-lockstep-unsupported.fab"),
            false,
            DiagnosticId::ReductionLockstepUnsupported,
        ),
        (
            include_str!("../../../../corpus/reference/reject/reducta/reducta-lockstep-range-source.fab"),
            false,
            DiagnosticId::ReductionLockstepUnsupported,
        ),
    ];
    for (case, latin, expected) in cases {
        let source = case.split_once("+++ faber\n").unwrap().1;
        let cfg = Config::default()
            .with_dev_locale_root()
            .with_target(Target::MirClif);
        let cfg = if latin { cfg.with_latin_locale() } else { cfg };
        let errors = match analyze_source(&Session::new(cfg.clone()), "case.fab", source, AnalyzeRequest::default()) {
            Err(errors) => errors,
            Ok(mut unit) => qualify_for_target(&mut unit, &cfg, "case.fab", source).expect_err("must refuse"),
        };
        assert!(
            errors
                .iter()
                .any(|error| error.diagnostic_id == Some(expected)),
            "expected {expected:?}: {errors:?}"
        );
    }
}

#[test]
fn authored_converted_range_lockstep_qualifies_only_the_implemented_native_walks() {
    let source = "main { print reduce via sum exclusive 4 with exclusive 4 let i with j ↦ f32 { return j } }";
    for target in [Target::HirC, Target::HirSwift] {
        let cfg = Config::default().with_dev_locale_root().with_target(target);
        let analysis_cfg = cfg.clone().with_target(Target::HirFaber);
        let mut unit = analyze_source(&Session::new(analysis_cfg), "converted.fab", source, AnalyzeRequest::default())
            .expect("authored conversion analyzes");
        let result = qualify_for_target(&mut unit, &cfg, "converted.fab", source);
        if target == Target::HirC {
            result.expect("C has the converted native walk");
        } else {
            let errors = result.expect_err("unsupported native walks keep their refusal");
            assert!(
                errors
                    .iter()
                    .any(|e| e.diagnostic_id == Some(DiagnosticId::ReductionLockstepUnsupported)),
                "{target:?}: {errors:?}"
            );
        }
    }
}
