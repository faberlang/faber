//! Text methods and indexing: the call chosen, never a byte-wise shortcut.

use crate::test_support::emitted;

#[test]
fn length_counts_code_points_through_the_runtime() {
    let code = emitted("main {\n    print \"héllo\".length()\n}");
    assert!(
        code.contains("faber_text_length(\"h\\303\\251llo\")"),
        "{code}"
    );
}

#[test]
fn transforming_methods_allocate_in_the_arena() {
    let code = emitted(
        "main {\n    let string s ← \" a b \"\n    print s.trim()\n    print s.split(\" \")\n    print s.replace(\"a\", \"c\")\n    print s.slice(1, 3)\n}",
    );
    for call in [
        "faber_text_trim(faber_a, l_s)",
        "faber_text_split(faber_a, l_s, \" \")",
        "faber_text_replace(faber_a, l_s, \"a\", \"c\")",
    ] {
        assert!(code.contains(call), "{call:?} missing in {code}");
    }
    assert!(
        code.contains("faber_text_slice(faber_a, l_s, faber_w"),
        "{code}"
    );
    assert!(code.contains("slice_out_of_range "), "{code}");
}

#[test]
fn queries_do_not_allocate() {
    let code = emitted(
        "main {\n    let string s ← \"ab\"\n    print s.contains(\"a\"), s.starts_with(\"a\"), s.is_empty()\n}",
    );
    assert!(code.contains("faber_text_contains(l_s, \"a\")"), "{code}");
    assert!(!code.contains("faber_arena faber_root"), "{code}");
}

#[test]
fn indexing_text_reads_a_code_point() {
    let code = emitted("main {\n    let string s ← \"xyz\"\n    print s[1]\n}");
    assert!(
        code.contains("faber_text_at(faber_a, l_s, INT64_C(1))"),
        "{code}"
    );
}

#[test]
fn text_get_returns_a_nullable_code_point_for_valid_and_missing_indices() {
    let code =
        emitted("main {\n    let string s ← \"héj\"\n    print s.get(1)\n    print s.get(8)\n}");
    assert!(
        code.contains("const char *faber_r"),
        "optional text result must use a nullable pointer: {code}"
    );
    assert!(
        code.contains("faber_text_hdr(l_s)->cps") && code.contains("faber_text_at(faber_a, l_s"),
        "text reads must check code-point bounds before using the Unicode accessor: {code}"
    );
}

#[test]
fn an_ascii_literal_is_a_text_literal() {
    let code = emitted("main {\n    let ascii route ← 'pg:query'\n    print route\n}");
    assert!(code.contains("\"pg:query\""), "{code}");
}
