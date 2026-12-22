#![cfg(feature = "private-tests")]
use crate::test_support::run_c;

#[test]
fn boolean_sort_key_empty_and_singleton() {
    let source = "main {\n    let list<int> empty_values ← []\n    let list<int> one ← [1]\n    print sort via asc from empty_values let x { return x ≡ 0 }\n    print sort via desc from one let x { return x ≡ 0 }\n}";
    assert_eq!(run_c(source), "[]\n[1]\n");
}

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

#[test]
fn saturating_optional_policy_stores() {
    let source = "fn forward(u8 ∪ none x) → u8 ∪ none { return x }\nfn get() → saturating<u8> ∪ none { return 300 }\nmain {\n    let saturating<u8> ∪ none present ← 300\n    let saturating<u8> ∪ none low ← -10\n    let saturating<u8> ∪ none absent ← null\n    let u8 ∪ none a ← present\n    let u8 ∪ none b ← absent\n    let u8 ∪ none c ← forward(present)\n    let u8 ∪ none d ← get()\n    let u8 ∪ none e ← low\n    print a\n    print b\n    print c\n    print d\n    print e\n}";
    assert_eq!(run_c(source), "255\nnone\n255\n255\n0\n");
}

#[test]
fn saturating_optional_u64_keeps_full_width_and_absence() {
    let source = "main {\n    let saturating<u64> high ← 18446744073709551615\n    let saturating<u64> ∪ none x ← high\n    let saturating<u64> ∪ none absent ← null\n    let u64 ∪ none y ← x\n    let u64 ∪ none z ← absent\n    print y\n    print z\n}";
    assert_eq!(run_c(source), "18446744073709551615\nnone\n");
}
