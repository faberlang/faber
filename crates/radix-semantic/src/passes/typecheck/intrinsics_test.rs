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
