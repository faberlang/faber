#![cfg(feature = "private-tests")]
//! Wide list store indices through semantic analysis, MIR validation and CLIF emission.

use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
use super::*;

#[test]
fn sieve_fresh_list_lowers_through_pipeline() {
    let case = include_str!(
        "../../../../../corpus/behavior/list-fill/sieve-counts-primes-after-fresh-list-fill/main.fab"
    );
    let body = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_mode_and_interner(body, "en", false, true, |validated, interner| {
        let object = radix_mir_clif::emit_object(validated, interner).expect("sieve CLIF emission");
        assert!(!object.bytes.is_empty());
    });
}

#[test]
fn wide_list_index_stores_lower_through_pipeline() {
    for case in [
        include_str!("../../../../../corpus/behavior/list-fill/wide-index-store/main.fab"),
        include_str!("../../../../../corpus/behavior/list-fill/wide-index-store-overflow/main.fab"),
    ] {
        let body = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ ")
            .map_or_else(
                || case.split_once("+++ faber\n").unwrap().1,
                |(body, _)| body,
            );
        with_lowered_case_mode_and_interner(body, "en", false, true, |validated, interner| {
            let types = validated.validation().types.as_table();
            assert!(validated.program().functions.iter().flat_map(|f| &f.blocks)
                .flat_map(|b| &b.statements).any(|s| {
                    let MirStatementKind::RuntimeCall { call, .. } = &s.kind else { return false };
                    let MirIntrinsic::Convert(c) = &call.intrinsic else { return false };
                    matches!(types.get(c.source_ty.semantic_id()), Type::SizedNumeric(Primitive::Int, width) if width.is_wide_int())
                        && matches!(types.get(c.target_ty.semantic_id()), Type::Primitive(Primitive::Int))
                        && c.recovery.is_none()
                }), "wide list index must narrow without recovery");
            let object = radix_mir_clif::emit_object(validated, interner)
                .expect("wide index store CLIF emission");
            assert!(!object.bytes.is_empty());
        });
    }
}

#[test]
fn any_list_literal_constructs_concrete_array_and_validates() {
    let source = "main {\n let any xs ← [1, 2, 3]\n let bool a ← xs ⊨ list<signed>\n}\n";
    with_lowered_case_mode_and_interner(source, "en", false, true, |validated, interner| {
        let types = validated.validation().types.as_table();
        let functions = &validated.program().functions;
        assert!(
            functions
                .iter()
                .flat_map(|f| &f.locals)
                .any(|local| matches!(
                    types.get(local.ty.semantic_id()),
                    Type::Primitive(Primitive::Unknown)
                ))
        );
        assert!(
            functions
                .iter()
                .flat_map(|f| &f.blocks)
                .flat_map(|b| &b.statements)
                .any(|s| {
                    matches!(&s.kind, MirStatementKind::Construct { aggregate, .. }
                if matches!(aggregate.kind, MirAggregateKind::Array)
                && matches!(types.get(aggregate.ty.semantic_id()), Type::Array(_)))
                })
        );
        let object = radix_mir_clif::emit_object(validated, interner).expect("CLIF emission");
        assert!(!object.bytes.is_empty());
    });
}
