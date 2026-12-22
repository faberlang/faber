#![cfg(feature = "private-tests")]
//! MIR lowering of list `argsort`/`topk` into stable collection calls with the
//! resolved direction operand. The corpus cases also pin runtime ordering and
//! count handling on the Rust target.

use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
use super::*;

fn case_body(source: &str) -> &str {
    source
        .split_once("+++ faber\n")
        .and_then(|(_, body)| body.split_once("\n+++ "))
        .map(|(body, _)| body)
        .expect("behavior case has a Faber source section")
}

#[test]
fn list_argsort_and_topk_lower_to_collection_calls_with_resolved_directions() {
    for (case, locale, expected) in [
        (
            include_str!("../../../../../corpus/behavior/list-topk-argsort-en/main.fab"),
            "en",
            &[
                (MirCollectionOp::Argsort, false),
                (MirCollectionOp::Argsort, true),
                (MirCollectionOp::TopK, true),
                (MirCollectionOp::TopK, false),
                (MirCollectionOp::TopK, true),
            ][..],
        ),
        (
            include_str!("../../../../../corpus/behavior/list-argsort-la/main.fab"),
            "la",
            &[
                (MirCollectionOp::Argsort, false),
                (MirCollectionOp::TopK, true),
            ][..],
        ),
    ] {
        with_lowered_case_mode_and_interner(
            case_body(case),
            locale,
            false,
            false,
            |validated, _| {
                let calls: Vec<(MirCollectionOp, bool)> = validated
                    .program()
                    .functions
                    .iter()
                    .flat_map(|function| &function.blocks)
                    .flat_map(|block| &block.statements)
                    .filter_map(|statement| {
                        let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                            return None;
                        };
                        let op = match call.intrinsic {
                            MirIntrinsic::Collection(
                                op @ (MirCollectionOp::Argsort | MirCollectionOp::TopK),
                            ) => op,
                            _ => return None,
                        };
                        let direction_index = if op == MirCollectionOp::Argsort { 1 } else { 2 };
                        let MirOperand::Constant(MirConstant::Bool(descending)) =
                            call.args.get(direction_index)?
                        else {
                            return None;
                        };
                        Some((op, *descending))
                    })
                    .collect();
                assert_eq!(calls, expected, "{locale}");
            },
        );
    }
}

#[test]
fn forwarded_sort_policies_survive_lowering_arena_clone() {
    let source = r#"
fn order<via Dir ∈ [asc, desc]>(list<signed> xs) → list<signed> {
    return xs.sorted<via Dir>()
}
main {
    let list<signed> xs ← [3, 1, 2]
    let list<signed> a ← order<via asc>(xs)
    let list<signed> b ← order<via desc>(xs)
}
"#;
    with_lowered_case_mode_and_interner(source, "en", false, false, |validated, _| {
        let reverses = validated.program().functions.iter().flat_map(|function| &function.blocks)
            .flat_map(|block| &block.statements).filter(|statement| matches!(&statement.kind,
                MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::Reverse)))
            .count();
        assert_eq!(reverses, 2, "only the descending specialization reverses");
    });
}
