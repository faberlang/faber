use super::*;
use radix_lexer::Symbol;

#[test]
fn policy_var_serialization_preserves_identity() {
    let mut inference = PolicyInference::default();
    let first = inference.fresh();
    let second = inference.fresh();
    let encoded = serde_json::to_string(&second).unwrap();
    let decoded: PolicyVar = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded, second);
    assert_ne!(decoded, first);
    inference
        .bind(decoded, GenericPolicyArg::Policy(Symbol(1)))
        .unwrap();
    assert_eq!(
        inference.witness(second),
        Some(GenericPolicyArg::Policy(Symbol(1)))
    );
    assert_eq!(inference.witness(first), None);
}

#[test]
fn policy_holes_unify_without_defaulting() {
    let mut inference = PolicyInference::default();
    let a = inference.fresh();
    let b = inference.fresh();
    let independent = inference.fresh();
    inference.equate(a, b).unwrap();
    assert_eq!(inference.witness(a), None);
    let forwarded = GenericPolicyArg::Param(Symbol(1));
    inference.bind(b, forwarded).unwrap();
    assert_eq!(inference.witness(a), Some(forwarded));
    assert_eq!(inference.witness(independent), None);
}

#[test]
fn policy_hole_conflicts_leave_constraints_unchanged() {
    let mut inference = PolicyInference::default();
    let a = inference.fresh();
    let b = inference.fresh();
    let asc = GenericPolicyArg::Policy(Symbol(1));
    let desc = GenericPolicyArg::Policy(Symbol(2));
    inference.bind(a, asc).unwrap();
    inference.bind(b, desc).unwrap();
    assert!(inference.equate(a, b).is_err());
    assert!(inference.bind(a, desc).is_err());
    assert_eq!(inference.witness(a), Some(asc));
    assert_eq!(inference.witness(b), Some(desc));
}

#[test]
fn policy_terms_unify_witnesses_and_independent_holes() {
    let mut inference = PolicyInference::default();
    let a = inference.fresh();
    let b = inference.fresh();
    let independent = inference.fresh();
    let forwarded = GenericPolicyArg::Param(Symbol(1));
    let concrete = GenericPolicyArg::Policy(Symbol(1));

    inference
        .unify(PolicyTerm::Infer(a), PolicyTerm::Infer(b))
        .unwrap();
    inference
        .unify(PolicyTerm::Witness(forwarded), PolicyTerm::Infer(b))
        .unwrap();
    assert_eq!(inference.witness(a), Some(forwarded));
    assert_eq!(inference.witness(independent), None);
    assert!(
        inference
            .unify(
                PolicyTerm::Witness(forwarded),
                PolicyTerm::Witness(forwarded)
            )
            .is_ok()
    );
    assert_eq!(
        inference.unify(
            PolicyTerm::Witness(forwarded),
            PolicyTerm::Witness(concrete)
        ),
        Err(PolicyConflict {
            existing: forwarded,
            incoming: concrete
        }),
    );
    assert!(
        inference
            .unify(PolicyTerm::Infer(a), PolicyTerm::Witness(concrete))
            .is_err()
    );
    assert_eq!(inference.witness(b), Some(forwarded));
}

#[test]
fn policy_inference_grows_lazily_for_table_allocated_vars() {
    let mut inference = PolicyInference::default();
    let hole_a = PolicyVar::from_index(4);
    let hole_b = PolicyVar::from_index(9);
    let untouched = PolicyVar::from_index(12);
    assert_eq!(inference.witness(hole_a), None);
    assert_eq!(inference.witness(untouched), None);

    let full = GenericPolicyArg::Policy(Symbol(7));
    inference
        .unify(
            PolicyTerm::from_arg(GenericPolicyArg::Infer(hole_a)),
            PolicyTerm::from_arg(GenericPolicyArg::Infer(hole_b)),
        )
        .unwrap();
    inference
        .unify(
            PolicyTerm::from_arg(full),
            PolicyTerm::from_arg(GenericPolicyArg::Infer(hole_b)),
        )
        .unwrap();
    assert_eq!(inference.witness(hole_a), Some(full));
    assert_eq!(inference.witness(hole_b), Some(full));
    assert_eq!(inference.witness(untouched), None);
}
