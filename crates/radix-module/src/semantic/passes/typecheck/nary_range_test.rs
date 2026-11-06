//! Driver-level coverage for the grouped iteration-head AST.
//!
//! Single-clause loops retain their existing lowering. Multi-clause forms
//! parse in the parser tests but remain a named lowering refusal until the
//! nested-loop lowering part.

use super::test_support::{assert_analysis_accepts_la, assert_analysis_rejects_with_issue_la};

#[test]
fn n2_range_clauses_are_named_until_nested_lowering() {
    assert_analysis_rejects_with_issue_la(
        r"
functio grid(numerus m, numerus n) → vacuum {
    itera ab 0‥m, ab 0‥n sit i, j {
        nota i
    }
}
",
        "itera_nested_clause_unsupported",
    );
}

#[test]
fn n3_range_clauses_are_named_until_nested_lowering() {
    assert_analysis_rejects_with_issue_la(
        r"
functio cube(numerus m, numerus n, numerus k) → vacuum {
    itera ab 0‥m, ab 0‥n, ab 0‥k sit i, j, p {
        nota p
    }
}
",
        "itera_nested_clause_unsupported",
    );
}

#[test]
fn n1_range_keeps_the_shared_itera_path_through_the_driver() {
    assert_analysis_accepts_la(
        r"
functio line(numerus m) → vacuum {
    itera ab 0‥m sit i {
        nota i
    }
}
",
    );
}

#[test]
fn mismatched_binder_clause_count_keeps_its_named_refusal() {
    assert_analysis_rejects_with_issue_la(
        r"
functio short(numerus m, numerus n) → vacuum {
    itera ab 0‥m, ab 0‥n sit i {
        nota i
    }
}
",
        "itera_binder_clause_shape_mismatch",
    );
}

#[test]
fn multi_clause_extent_shadowing_waits_for_nested_lowering() {
    assert_analysis_rejects_with_issue_la(
        r"
functio shadow(numerus m, numerus k) → vacuum {
    itera ab 0‥m, ab 0‥k sit i, k {
        nota i
    }
}
",
        "itera_nested_clause_unsupported",
    );
}

#[test]
fn multi_clause_mixed_range_member_waits_for_nested_lowering() {
    assert_analysis_rejects_with_issue_la(
        r"
functio mixed(numerus m, numerus n) → vacuum {
    itera ab 0‥m, ab n sit i, j {
        nota i
    }
}
",
        "itera_nested_clause_unsupported",
    );
}

#[test]
fn multi_clause_apud_waits_for_nested_lowering() {
    assert_analysis_rejects_with_issue_la(
        r"
functio coord(numerus m, numerus n) → vacuum {
    itera ab 0‥m, ab 0‥n apud [c] sit i, j {
        nota i
    }
}
",
        "itera_nested_clause_unsupported",
    );
}

#[test]
fn single_clause_lockstep_laws_stay_on_the_lockstep_route() {
    assert_analysis_rejects_with_issue_la(
        r"
functio zip(lista<numerus> xs, lista<numerus> ys) → vacuum {
    itera ex xs et ys sit x {
        nota x
    }
}
",
        "itera_lockstep_source_binder_arity_mismatch",
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_target_sees_the_named_multi_clause_refusal() {
    assert_analysis_rejects_with_issue_la(
        r"
functio grid(numerus m, numerus n) → vacuum {
    itera ab 0‥m, ab 0‥n sit i, j {
        nota i
    }
}
",
        "itera_nested_clause_unsupported",
    );
}
