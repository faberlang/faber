//! Reduction cases retain their own output oracles, independent of a target.

use std::path::Path;

#[test]
fn reduction_cases_carry_their_own_output_oracles() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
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
        let path = root.join(format!("corpus/behavior/reduction/{name}/main.fab"));
        let source = std::fs::read_to_string(&path).expect("read reduction case");
        assert!(
            source.contains("+++ text stdout"),
            "{name}: missing output oracle"
        );
        assert!(
            !source.contains("outcome ="),
            "{name}: runtime outcomes do not belong in a case"
        );
    }
}
