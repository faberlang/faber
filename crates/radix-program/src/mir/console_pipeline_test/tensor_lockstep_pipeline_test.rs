#![cfg(feature = "private-tests")]
//! Tensor lockstep walks through semantic analysis and MIR lowering.

use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
use super::*;

fn check_tensor_lockstep(source: &str, distinct_elements: bool) {
    let body = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    with_lowered_case_mode_and_interner(body, "en", false, false, |validated, interner| {
        let types = &validated.validation().types;
        let source_elements: Vec<_> = ["xs", "ys"]
            .iter()
            .map(|name| {
                let local = validated
                    .program()
                    .functions
                    .iter()
                    .flat_map(|f| &f.locals)
                    .find(|local| {
                        local
                            .name
                            .is_some_and(|symbol| interner.resolve(symbol) == *name)
                    })
                    .expect("tensor source local");
                let Type::Tensor(element, _) = types.get(local.ty.semantic_id()) else {
                    panic!("source must be a tensor");
                };
                *element
            })
            .collect();
        let flatten_elements: Vec<_> = validated
            .program()
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.statements)
            .filter_map(|s| match &s.kind {
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(
                        call.intrinsic,
                        MirIntrinsic::Collection(MirCollectionOp::TensorFlatten)
                    ) =>
                {
                    let Type::Array(element) = types.get(call.return_ty.semantic_id()) else {
                        panic!("tensor flatten must produce a list");
                    };
                    Some(*element)
                }
                _ => None,
            })
            .collect();
        assert_eq!(flatten_elements, source_elements);
        assert_eq!(
            flatten_elements[0] != flatten_elements[1],
            distinct_elements
        );
    });
}

#[test]
fn tensor_lockstep_rank_two_lowers() {
    check_tensor_lockstep(
        include_str!(
            "../../../../../corpus/behavior/lockstep/tensors-under-and-walk-row-major/main.fab"
        ),
        false,
    );
}

#[test]
fn tensor_lockstep_mixed_elements_lower() {
    check_tensor_lockstep(
        include_str!(
            "../../../../../corpus/behavior/lockstep/tensors-mixed-elements-row-major/main.fab"
        ),
        true,
    );
}
