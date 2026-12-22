//! A bare trapping-integer result preserves modular-word division origin through HIR and MIR.

use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use crate::mir::{MirBinOp, MirLoweringOptions, MirStatementKind, MirValueKind, lower_analyzed_unit};
use radix_hir::{WordDivisionPolicy, WordRouteFact};
use radix_types::{NumericWidth, Primitive, Type};

fn session() -> Session {
    Session::new(Config::default().with_latin_locale())
}

#[test]
fn bare_integer_result_with_word_operand_carries_the_word_route() {
    let source = r"incipit {
    sit modulus<u32> a ← 8
    sit modulus<u32> w ← 0
    nota a / w
}";
    let analyzed = analyze_source(&session(), "word-route.fab", source, AnalyzeRequest::default())
        .expect("a trapping integer division with a modular word operand analyzes");
    assert_eq!(analyzed.tensor_edge_policies.word_routes.len(), 1);
    let (site, route) = analyzed
        .tensor_edge_policies
        .word_routes
        .iter()
        .map(|(site, route)| (*site, *route))
        .next()
        .expect("semantic checking records the enclosing binary HIR ID");
    assert_eq!(
        route,
        WordRouteFact { policy: WordDivisionPolicy::Modular, width: NumericWidth::U32 }
    );
    use radix_hir::visit::HirVisitor;

    struct Binaries(Vec<(radix_hir::HirId, Option<radix_hir::TypeId>)>);
    impl radix_hir::visit::HirVisitor for Binaries {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if matches!(expr.kind, radix_hir::HirExpressionKind::Binary(radix_hir::HirBinOp::Div, ..)) {
                self.0.push((expr.id, expr.ty));
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut binaries = Binaries(Vec::new());
    binaries.visit_program(&analyzed.hir);
    let result_ty = binaries
        .0
        .iter()
        .find(|(id, _)| *id == site)
        .and_then(|(_, ty)| *ty)
        .expect("the recorded HIR site is the checked division expression");
    assert!(
        matches!(
            analyzed.types.get(result_ty),
            Type::SizedNumeric(Primitive::Int, NumericWidth::U32)
        ),
        "range-based HIR typing keeps this result in the trapping-integer family: {:?}",
        analyzed.types.get(result_ty)
    );

    let artifact = crate::hir::serialize::from_analyzed(&analyzed, "word-route", "word-route.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize word routes");
    let loaded = crate::hir::artifact::load_hir_sexp(&bytes).expect("load word routes");
    assert_eq!(
        loaded.tensor_edge_policies.word_routes, analyzed.tensor_edge_policies.word_routes,
        "the producer's fact survives the analyzed artifact boundary"
    );

    let lowered = lower_analyzed_unit(loaded.application_view(), MirLoweringOptions::default())
        .expect("the analyzed word route lowers");
    let routed_binops = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::Assign {
                    value: radix_mir::MirValue {
                        kind: MirValueKind::Binary { op: MirBinOp::DivWord(NumericWidth::U32), .. },
                        ..
                    },
                    ..
                }
            )
        })
        .count();
    assert_eq!(routed_binops, 1, "MIR retains the fact on the division binop");
}

#[test]
fn ordinary_helper_hot_loop_has_no_word_routes() {
    let source = include_str!(
        "../../../../corpus/reference/concept/performance-helper-hot-loop/performance-helper-hot-loop.fab"
    );
    let session = Session::new(Config::default());
    let analyzed = analyze_source(&session, "helper-hot-loop.fab", source, AnalyzeRequest::default())
        .expect("the plain-integer helper exemplar analyzes");
    assert!(
        analyzed.tensor_edge_policies.word_routes.is_empty(),
        "plain integer arithmetic must not acquire an operand-origin word policy"
    );
    let lowered = lower_analyzed_unit(analyzed.application_view(), MirLoweringOptions::default())
        .expect("the plain-integer helper exemplar lowers");
    let mut binaries = 0;
    for function in &lowered.validated.program().functions {
        for block in &function.blocks {
            for statement in &block.statements {
                if let MirStatementKind::Assign {
                    value: radix_mir::MirValue { kind: MirValueKind::Binary { op, .. }, .. },
                    ..
                } = &statement.kind
                {
                    binaries += 1;
                    assert_eq!(op.word_route_width(), None, "unexpected route on {op:?}");
                }
            }
        }
    }
    assert!(binaries > 0, "the control must exercise binary lowering");
}

#[test]
fn ordinary_integer_division_and_remainder_keep_the_plain_route() {
    let source = r"incipit {
    sit signatus a ← 8
    sit signatus w ← 2
    nota a / w
    nota a % w
}";
    let analyzed = analyze_source(&session(), "plain-route.fab", source, AnalyzeRequest::default())
        .expect("plain integer division analyzes");
    assert!(analyzed.tensor_edge_policies.word_routes.is_empty());
    let lowered = lower_analyzed_unit(analyzed.application_view(), MirLoweringOptions::default())
        .expect("plain integer division lowers");
    let ops: Vec<_> = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Assign {
                value: radix_mir::MirValue { kind: MirValueKind::Binary { op, .. }, .. },
                ..
            } => Some(*op),
            _ => None,
        })
        .collect();
    assert_eq!(ops, [MirBinOp::Div, MirBinOp::Mod]);
}
