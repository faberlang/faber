//! The reduction corpus cases must not retain stale Cranelift expected-failure pins.

use std::path::Path;

#[test]
fn reduction_cases_have_no_clif_jit_expected_failure_pins() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let known_results: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.join("corpus/known-results.json")).expect("read known results"),
    )
    .expect("parse known results");
    for name in [
        "a-grouped-reduce-sum-widens-narrow-terms-before-accumulating",
        "a-grouped-reduction-copied-into-a-mut-tensor-takes-its-buckets",
        "a-reduce-sum-widens-narrow-integer-terms-before-accumulating",
        "access-marked-parameters-feed-reductions",
        "axis-reduction-on-rank-three-sums-and-means-each-axis",
        "binderless-max-matches-the-apud-form",
        "filum-admits-partial-literal-and-generic-extents",
        "grouped-reduction-identity-fills-the-empty-bucket",
        "grouped-two-key-out-of-range-coordinate-never-aliases-a-bucket",
        "grouped-two-key-sum-and-count-run-into-a-rank-two-bucket-tensor",
        "thread-placement-is-checked-1",
        "vel-binds-the-identity-to-the-grouped-reduction",
    ] {
        let key = format!("behavior/reduction/{name}/main.fab");
        assert!(
            known_results[&key]["targets"]["clif-jit"].is_null(),
            "{name} still has a clif-jit expected-result pin"
        );
    }
}
