//! Partial holes in a written type argument: `let list<_> a ← list<_>[1, 2]`
//! solves the element hole from the element types. Residual item 222376cb.

use super::compile;
use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::ModuleCompileRequest;
use crate::test_support::{assert_compile_fails_with_id, test_session};

const HOLE_LIST: &str =
    "+++\nlocale = \"en\"\n+++\n\nmain {\n    let list<_> a ← list<_>[1, 2]\n    print a.length()\n}\n";

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn partial_hole_list_runs_on_clif_jit() {
    use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};
    let out = run_source_clif_jit(&ClifRunRequest::new("partial-hole-list-run.fab", HOLE_LIST));
    assert_eq!(out.assert_ok(), &["2"], "both elements are in the list");
}

const HOLE_TUPLE: &str = "+++\nlocale = \"en\"\n+++\n\nmain {\n    let tuple<_, string> t \u{2190} tuple<_, string>[1, \"x\"]\n    print t[1]\n}\n";

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn partial_hole_tuple_runs_on_clif_jit() {
    use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};
    let out = run_source_clif_jit(&ClifRunRequest::new("partial-hole-tuple-run.fab", HOLE_TUPLE));
    assert_eq!(out.assert_ok(), &["x"], "the second tuple element is the string");
}

const NO_ELEMENT_LIST: &str =
    "+++\nlocale = \"en\"\n+++\n\nmain {\n    let list<_> a \u{2190} list<_>[]\n    print a.length()\n}\n";

#[test]
fn partial_hole_list_with_no_element_is_named() {
    let session = test_session(Target::HirRust);
    assert_compile_fails_with_id(
        &session,
        "partial-hole-list-no-element.fab",
        NO_ELEMENT_LIST,
        DiagnosticId::CannotInferEmptyListElementType,
    );
}

const HOLE_TUPLE_ELEMENT_MISMATCH: &str = "+++\nlocale = \"en\"\n+++\n\nmain {\n    let tuple<_, string> t \u{2190} tuple<_, string>[1, 2]\n    print t[1]\n}\n";

#[test]
fn partial_hole_tuple_element_mismatch_is_named() {
    let session = test_session(Target::HirRust);
    assert_compile_fails_with_id(
        &session,
        "partial-hole-tuple-mismatch.fab",
        HOLE_TUPLE_ELEMENT_MISMATCH,
        DiagnosticId::ExpressionTypeMismatch,
    );
}
