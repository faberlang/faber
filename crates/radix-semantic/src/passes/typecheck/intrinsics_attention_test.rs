use super::tensor_policy_invalid_issue;
use radix_intrinsics::{ATTENTION_ROWS, IntrinsicReceiver, lookup_method};

#[test]
fn staged_attention_policy_has_its_own_issue_without_source_admission() {
    for row in &ATTENTION_ROWS {
        assert!(row.admits_via_word("full"));
        assert!(row.admits_via_word("causal"));
        assert!(!row.admits_via_word("half"));
        assert_eq!(
            tensor_policy_invalid_issue(row.faber_name),
            "attention_policy_unknown"
        );
        assert!(lookup_method(IntrinsicReceiver::Tensor, row.faber_name, row.arg_count).is_none());
    }
    assert_eq!(tensor_policy_invalid_issue("rope"), "rope_policy_invalid");
    assert_eq!(
        tensor_policy_invalid_issue("scatter"),
        "scatter_policy_invalid"
    );
    assert!(lookup_method(IntrinsicReceiver::Tensor, "scatter", 3).is_none());
    assert_eq!(
        tensor_policy_invalid_issue("softmax"),
        "softmax_policy_invalid"
    );
}
