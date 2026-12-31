//! Inferred set-cell bracket literals: bare `[..]` and `_ [..]` build the set.
//! Ruling 0ee37320e0; residual item 222376cb.

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::test_support::{assert_compile_fails_with_id, test_session};

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
const BARE_LITERAL: &str =
    "+++\nlocale = \"en\"\n+++\n\nmain {\n    let set<signed> s ← [1, 2, 2]\n    print s.length()\n}\n";

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn inferred_set_cell_bare_literal_runs_on_clif_jit() {
    use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};
    let out = run_source_clif_jit(&ClifRunRequest::new("set-bare-run.fab", BARE_LITERAL));
    assert_eq!(out.assert_ok(), &["2"], "duplicates must collapse into the set");
}

#[test]
fn inferred_set_cell_element_type_mismatch_is_named() {
    let session = test_session(Target::HirRust);
    let source = "+++\nlocale = \"en\"\n+++\n\nmain {\n    let set<signed> s ← [\"a\"]\n    print s.length()\n}\n";
    assert_compile_fails_with_id(&session, "set-mismatch.fab", source, DiagnosticId::ExpressionTypeMismatch);
}
