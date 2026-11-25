//! Vector and matrix lane-lift typing: the cataloged unary scalar math
//! functions lift over a vector lane by lane and over a matrix cell by cell,
//! under the same element rules as the tensor lift. Registry-driven: the lifted
//! set is `MirMathFunction::ALL` by canonical Latin name; `absolutum` takes any
//! numeric element (with the host range rule refining an integer element) and
//! every other member takes floats.

use radix_diagnostics::DiagnosticArg;
use radix_types::MirMathFunction;

const ISSUE_FLOAT_ELEMENT: &str = "tensor_math_float_element_required";
const ISSUE_NUMERIC_ELEMENT: &str = "tensor_arithmetic_numeric_element_required";

fn accepts(source: &str) {
    let result = crate::test_support::analyze_source_la(source);
    assert!(
        result.is_ok(),
        "expected typecheck ok: {:?}",
        result.diagnostics
    );
}

fn rejects_with_issue(source: &str, issue: &str) {
    let issue_arg = DiagnosticArg::new("issue", issue);
    let errors: Vec<Vec<DiagnosticArg>> = crate::test_support::analyze_source_la(source)
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| d.args.clone())
        .collect();
    assert!(
        errors.iter().any(|args| args.contains(&issue_arg)),
        "expected issue `{issue}`, got: {errors:?}"
    );
}

#[test]
fn every_function_preserves_a_float_vector_type() {
    for function in MirMathFunction::ALL {
        let name = function.latin_name();
        accepts(&format!(
            "functio lifted(vector<f32, magnitudo 3> x) → vector<f32, magnitudo 3> {{\n    redde x.{name}()\n}}"
        ));
        accepts(&format!(
            "functio lifted(vector<f64, magnitudo 4> x) → vector<f64, magnitudo 4> {{\n    redde x.{name}()\n}}"
        ));
    }
}

#[test]
fn float_only_functions_reject_integer_lanes() {
    for function in MirMathFunction::ALL.into_iter().filter(|f| f.float_only()) {
        let name = function.latin_name();
        rejects_with_issue(
            &format!(
                "functio lifted(vector<i32, magnitudo 3> x) → vector<i32, magnitudo 3> {{\n    redde x.{name}()\n}}"
            ),
            ISSUE_FLOAT_ELEMENT,
        );
    }
}

#[test]
fn absolute_takes_integer_lanes_and_range_types_them() {
    // The host range rule gives `absolutum` the same element refinement the
    // tensor lift has: an `i8` vector's lanes hold `|x|` in `u8`.
    accepts(
        "functio lifted(vector<i8, magnitudo 3> x) → vector<u8, magnitudo 3> {\n    redde x.absolutum()\n}",
    );
    accepts(
        "functio lifted(vector<u8, magnitudo 3> x) → vector<u8, magnitudo 3> {\n    redde x.absolutum()\n}",
    );
    // A float-only member still refuses the integer lanes.
    rejects_with_issue(
        "functio lifted(vector<i8, magnitudo 3> x) → vector<u8, magnitudo 3> {\n    redde x.radix()\n}",
        ISSUE_FLOAT_ELEMENT,
    );
}

#[test]
fn non_numeric_lanes_refuse_the_lift() {
    rejects_with_issue(
        "functio lifted(vector<bivalens, magnitudo 2> x) → vector<bivalens, magnitudo 2> {\n    redde x.absolutum()\n}",
        ISSUE_NUMERIC_ELEMENT,
    );
}

#[test]
fn every_function_preserves_a_float_matrix_type() {
    for function in MirMathFunction::ALL {
        let name = function.latin_name();
        accepts(&format!(
            "functio lifted(matrix<f32, [2, 2]> x) → matrix<f32, [2, 2]> {{\n    redde x.{name}()\n}}"
        ));
    }
}

#[test]
fn float_only_functions_reject_integer_matrix_cells() {
    for function in MirMathFunction::ALL.into_iter().filter(|f| f.float_only()) {
        let name = function.latin_name();
        rejects_with_issue(
            &format!(
                "functio lifted(matrix<i32, [2, 2]> x) → matrix<i32, [2, 2]> {{\n    redde x.{name}()\n}}"
            ),
            ISSUE_FLOAT_ELEMENT,
        );
    }
}

#[test]
fn absolute_takes_integer_matrix_cells_and_range_types_them() {
    // The host range rule gives `absolutum` the same element refinement the
    // tensor lift has: an `i8` matrix's cells hold `|x|` in `u8`.
    accepts(
        "functio lifted(matrix<i8, [2, 2]> x) → matrix<u8, [2, 2]> {\n    redde x.absolutum()\n}",
    );
    rejects_with_issue(
        "functio lifted(matrix<i8, [2, 2]> x) → matrix<u8, [2, 2]> {\n    redde x.radix()\n}",
        ISSUE_FLOAT_ELEMENT,
    );
}
