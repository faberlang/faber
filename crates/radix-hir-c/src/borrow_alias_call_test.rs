//! The `borrow-alias-call` method-call rejection rows keep their semantic
//! refusal identities when the target is C: `faber check --target c` must
//! report each row's `code` + `issue` pair and emit no program. The refusal is
//! the borrow checker's, so the C leaf never replaces it with a gap of its own.

use crate::test_support::compile_c;

/// One `borrow-alias-call/method-call-*-is-rejected` row: its directory name and
/// the diagnostic identity its `+++ toml` header demands.
const ROWS: [(&str, &str, &str); 8] = [
    (
        "method-call-overlap-through-a-container-element-is-rejected",
        "SEM052",
        "shared_borrow_conflict",
    ),
    (
        "method-call-overlap-through-an-alias-is-rejected-1",
        "SEM052",
        "use_while_mutably_borrowed",
    ),
    (
        "method-call-overlap-through-an-alias-is-rejected-2",
        "SEM052",
        "use_while_mutably_borrowed",
    ),
    (
        "method-call-overlap-through-an-alias-is-rejected-3",
        "SEM052",
        "mutable_borrow_conflict",
    ),
    (
        "method-call-view-of-the-mut-argument-is-rejected",
        "SEM057",
        "tensor_view_read_only",
    ),
    (
        "method-call-with-the-same-tensor-in-two-mut-arguments-is-rejected",
        "SEM052",
        "mutable_borrow_conflict",
    ),
    (
        "method-call-with-the-same-tensor-mut-and-read-is-rejected",
        "SEM052",
        "use_while_mutably_borrowed",
    ),
    (
        "method-call-with-the-same-tensor-mut-and-ref-is-rejected",
        "SEM052",
        "shared_borrow_conflict",
    ),
];

#[test]
fn method_call_rejection_rows_keep_their_semantic_identities_on_c() {
    for (case, code, issue) in ROWS {
        let source =
            std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
                format!("../../corpus/behavior/borrow-alias-call/{case}/main.fab"),
            ))
            .expect("the corpus row is in the repository");
        let body = source
            .split_once("+++ faber\n")
            .map_or(source.as_str(), |(_, body)| body);
        let result = compile_c(
            &format!("borrow-alias-call/{case}"),
            &format!("+++ toml\nlocale = \"en\"\n+++ faber\n{body}"),
        );
        assert!(result.output.is_none(), "{case} must not emit a C program");
        let matched = result.diagnostics.iter().any(|diagnostic| {
            diagnostic.code.as_deref() == Some(code) && diagnostic.issue().as_deref() == Some(issue)
        });
        assert!(
            matched,
            "{case} must report {code}:{issue}, got {:?}",
            result
                .diagnostics
                .iter()
                .map(|diagnostic| format!(
                    "{}:{}",
                    diagnostic.code.as_deref().unwrap_or("?"),
                    diagnostic.issue().as_deref().unwrap_or("?")
                ))
                .collect::<Vec<_>>()
        );
    }
}
