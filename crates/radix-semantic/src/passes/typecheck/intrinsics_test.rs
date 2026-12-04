use crate::test_support::{analyze_ok_la, assert_rejects_with_id_la};
use radix_diagnostics::DiagnosticId;

#[test]
fn method_generic_gates_keep_scatter_policy_and_nongeneric_refusals() {
    let sig = "(tf32[2, 3] x, tensor<i32, [4]> ids, tf32[2, 4] updates) → tf32[2, 3]";
    let call = |policy: &str| {
        format!("functio f{sig} {{ redde x.scatter<via {policy}>(axis 1, ids, updates) }}")
    };
    let _ = analyze_ok_la(&call("summa"));
    assert_rejects_with_id_la(&call("_"), DiagnosticId::PolicyHoleUnsolved);
    assert_rejects_with_id_la(
        "incipit { sit littera c ← 'A'\n nota c.digit<textus>() }",
        DiagnosticId::IntrinsicMethodTypeArgs,
    );
    let _ = analyze_ok_la("incipit { sit littera c ← 'A'\n nota c.digit() }");
}

#[test]
fn list_ordering_gate_covers_bisect_and_both_sort_methods() {
    use super::list_method_requires_ordering;
    use radix_intrinsics::{IntrinsicId, IntrinsicReceiver};

    for method in [IntrinsicId::Bisect, IntrinsicId::Sort, IntrinsicId::Sorted] {
        assert!(list_method_requires_ordering(
            IntrinsicReceiver::List,
            Some(method)
        ));
        assert!(!list_method_requires_ordering(
            IntrinsicReceiver::Tensor,
            Some(method)
        ));
    }
    assert!(!list_method_requires_ordering(
        IntrinsicReceiver::List,
        Some(IntrinsicId::Length)
    ));
    assert!(!list_method_requires_ordering(
        IntrinsicReceiver::List,
        None
    ));
}

#[test]
fn bisect_shares_sort_orderability_gate() {
    assert_rejects_with_id_la(
        "incipit { sit lista<lista<numerus>> xss ← [[2, 1], [1]]\n nota xss.biseca([1]) }",
        DiagnosticId::SortSourceUnordered,
    );
    let _ = analyze_ok_la("incipit { sit lista<numerus> xs ← [1, 2]\n nota xs.biseca(1) }");
}
