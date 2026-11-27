//! Qualification refuses a lockstep reduction head for lowering targets.
//!
//! Typecheck refuses authored lockstep heads, so the fixture analyzes a valid module and
//! then plants a hand-made reduction carrying one joined source into the entry. Faber
//! re-emission and the FHIR artifact return before the check and keep the authored form;
//! the Rust and MIR-backed targets are refused by name.

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, AnalyzedModule, Config, Session, analyze_source, qualify_for_target};
use crate::hir::visit::HirVisitor;
use crate::hir::{HirBlock, HirExpression, HirExpressionKind, HirId, HirStatement, HirStatementKind};
use radix_hir::HirReductionLockstep;
use radix_lexer::{Span, Symbol};
use radix_types::{DefId, Primitive};

const FIRST: DefId = DefId(301);
const SECOND: DefId = DefId(302);

fn config(target: Target) -> crate::driver::Config {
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
    let types = &unit.types;
    let integer = types.primitive(Primitive::Numerus);
    let path = |def: DefId, id: HirId| HirExpression {
        id,
        kind: HirExpressionKind::Path(def),
        ty: Some(integer),
        span: Span::default(),
    };
    let reduction = HirExpression {
        id: HirId(20),
        kind: HirExpressionKind::Reduction {
            op: radix_hir::HirReductionOp::Sum,
            source: Box::new(path(FIRST, HirId(21))),
            lockstep: vec![HirReductionLockstep { source: path(SECOND, HirId(22)), binding: (DefId(303), Symbol(9)) }],
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: false,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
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

fn refusal_issues(unit: &AnalyzedModule) -> usize {
    struct Count(usize);
    impl HirVisitor for Count {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Reduction { lockstep, .. } = &expr.kind {
                if !lockstep.is_empty() {
                    self.0 += 1;
                }
            }
        }
    }
    let mut count = Count(0);
    count.visit_program(&unit.hir);
    count.0
}

#[test]
fn compiling_targets_refuse_lockstep_and_authored_forms_keep_it() {
    for target in [Target::HirRust, Target::MirClif] {
        let mut unit = analyzed(target);
        assert_eq!(refusal_issues(&unit), 1, "{target:?} plants one lockstep head");
        let errors = qualify_for_target(&mut unit, &config(target), "qualify_lockstep.fab", "")
            .expect_err("a lowering target refuses the joined head");
        assert!(
            errors.iter().any(|error| {
                error.code == Some("SEM008")
                    && error
                        .args
                        .iter()
                        .any(|arg| arg.name == "issue" && arg.value == "reducta_lockstep_unsupported")
            }),
            "{target:?} refuses by name: {errors:?}"
        );
    }
    for target in [Target::HirFaber, Target::HirFhir] {
        let mut unit = analyzed(target);
        assert_eq!(refusal_issues(&unit), 1, "{target:?} plants one lockstep head");
        assert!(unit.hir.entry.is_some(), "{target:?} keeps the authored form");
        let result = qualify_for_target(&mut unit, &config(target), "qualify_lockstep.fab", "");
        assert!(result.is_ok(), "{target:?} keeps the authored form: {result:?}");
        assert!(
            unit.hir.entry.as_ref().is_some_and(|entry| {
                matches!(&entry.statements[0].kind, HirStatementKind::Expr(expr)
                    if matches!(&expr.kind, HirExpressionKind::Reduction { lockstep, .. } if !lockstep.is_empty()))
            }),
            "{target:?} keeps the planted lockstep head unevaluated"
        );
    }
}
