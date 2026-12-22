//! Guard: this emitter's not-yet refusals name a gap by issue suffix.
//!
//! WHY: the corpus summary classifies a refusal by whether its issue ends in
//! `_not_yet`, so a not-yet refusal and an impossible refusal of the same
//! capability must not share an issue.

use radix_codegen_shared::CodegenError;

fn issue_of(error: &CodegenError) -> String {
    error
        .args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.clone())
        .expect("refusal carries an issue")
}

use crate::error::{impossible, not_yet};

#[test]
fn not_yet_issues_end_in_not_yet_and_impossible_issues_do_not() {
    for construct in [
        "import (library modules)",
        "valor method outside the conversion subset",
    ] {
        let gap = not_yet(construct);
        let never = impossible(construct);
        assert_eq!(
            issue_of(&gap),
            format!("{}_not_yet", issue_of(&never)),
            "{construct}: {gap:?}"
        );
        assert!(
            !issue_of(&never).ends_with("_not_yet"),
            "{construct}: {never:?}"
        );
    }
}
