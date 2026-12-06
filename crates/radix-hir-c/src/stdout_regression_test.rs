use crate::test_support::run_c;

#[test]
fn reference_chain_self_stdout() {
    let corpus = include_str!("../../../corpus/reference/keyword/genus/chain-self.fab");
    let (_, rest) = corpus.split_once("+++ faber\n").unwrap();
    let (source, expected) = rest.split_once("\n+++ text stdout\n").unwrap();
    assert_eq!(run_c(source), expected);
}

#[test]
fn copied_graph_preserves_shared_children() {
    let corpus = include_str!(
        "../../../corpus/reference/concept/range-head-sugar-en/optional-multi-shared-copy.fab"
    );
    let (_, rest) = corpus.split_once("+++ faber\n").unwrap();
    let (source, expected) = rest.split_once("\n+++ text stdout\n").unwrap();
    assert_eq!(run_c(source), expected);
}

#[test]
fn reference_optional_shared_stdout() {
    let corpus = include_str!(
        "../../../corpus/reference/concept/range-head-sugar-en/optional-shared-record.fab"
    );
    let (_, rest) = corpus.split_once("+++ faber\n").unwrap();
    let (source, expected) = rest.split_once("\n+++ text stdout\n").unwrap();
    assert_eq!(run_c(source), expected);
}

#[test]
fn reference_optional_nested_shared_stdout() {
    let corpus = include_str!(
        "../../../corpus/reference/concept/range-head-sugar-en/optional-nested-direct-shared.fab"
    );
    let (_, rest) = corpus.split_once("+++ faber\n").unwrap();
    let (source, expected) = rest.split_once("\n+++ text stdout\n").unwrap();
    assert_eq!(run_c(source), expected);
}

#[test]
fn optional_and_list_copy_preserve_graph_identity() {
    let corpus =
        include_str!("../../../corpus/behavior/class-copy/shared-optional-and-list/main.fab");
    let (_, rest) = corpus.split_once("+++ faber\n").unwrap();
    let (source, expected) = rest.split_once("\n+++ text stdout\n").unwrap();
    assert_eq!(run_c(source), expected);
}

#[test]
fn static_optional_copy_preserves_shared_children() {
    let corpus =
        include_str!("../../../corpus/behavior/class-copy/static-optional-shared/main.fab");
    let (_, rest) = corpus.split_once("+++ faber\n").unwrap();
    let (source, expected) = rest.split_once("\n+++ text stdout\n").unwrap();
    assert_eq!(run_c(source), expected);
}

#[test]
fn static_returns_preserve_reachable_borrows() {
    let corpus =
        include_str!("../../../corpus/behavior/class-copy/borrowed-aggregate-return/main.fab");
    let (_, rest) = corpus.split_once("+++ faber\n").unwrap();
    let (source, expected) = rest.split_once("\n+++ text stdout\n").unwrap();
    assert_eq!(run_c(source), expected);
}

#[test]
fn static_borrow_snapshot_deduplicates_shared_dag() {
    let corpus = include_str!("../../../corpus/behavior/class-copy/shared-borrow-dag/main.fab");
    let (_, rest) = corpus.split_once("+++ faber\n").unwrap();
    let (source, expected) = rest.split_once("\n+++ text stdout\n").unwrap();
    let code = crate::test_support::program(
        "shared-borrow-dag.fab",
        &crate::test_support::inline(source),
    );
    let result = crate::test_support::run_c_output_with(&code, &["-fsanitize=address,undefined"]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(String::from_utf8(result.stdout).unwrap(), expected);
}
