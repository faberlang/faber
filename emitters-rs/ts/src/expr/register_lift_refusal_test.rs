use super::*;

#[test]
fn register_lift_refusal_labels_are_english() {
    for (op, expected) in [(HirBinOp::And, "and"), (HirBinOp::Or, "or")] {
        let label = label(op).expect("supported operator");
        assert_eq!(label, expected);
        let error = vector_lift_error(label);
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "op" && arg.value == expected)
        );
        assert!(error.args.iter().any(|arg| arg.name == "issue"
            && arg.value
                == radix_codegen_shared::not_yet_issue(
                    radix_codegen_shared::tensor_lift_gate::VECTOR_ISSUE
                )));
    }
    assert_eq!(label(HirBinOp::Coalesce), None);
}
