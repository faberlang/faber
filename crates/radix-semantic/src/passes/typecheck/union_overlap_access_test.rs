//! design note union overlap access: a `∪` of nominal members exposes exactly the
//! methods and fields every member declares with the same signature / type.
//!
//! Access in the overlap is plain (no teaching warning); access outside it is
//! an error that names each member (`union_member_not_common` when a member
//! lacks the name, `union_member_differs` when every member has it but the
//! types or signatures disagree). Writes follow the read rule; field
//! mutability (design note) on writes is covered in `field_modifier_write_test.rs`; member visibility
//! (design note) has no per-field surface yet.
//!
//! Fixtures use latin spellings because the radix unit-test harness compiles
//! bare source without the en-locale lex pack.

use radix_diagnostics::DiagnosticArg;

use crate::test_support;

const FIGURA: &str = "\
genus Circulus {
    varia textus nomen
    varia fractus radius

    functio area() → fractus { redde 3.0 * ego.radius * ego.radius }
}

genus Quadratum {
    varia textus nomen
    varia fractus latus

    functio area() → fractus { redde ego.latus * ego.latus }
}

typus Figura = Circulus ∪ Quadratum

";

fn function(body: &str) -> String {
    format!("{FIGURA}{body}")
}

fn has_union_warning(source: &str) -> bool {
    test_support::analyze_and_get_diagnostics_la(source)
        .iter()
        .any(|err| {
            !err.is_error()
                && matches!(
                    err.diagnostic_id,
                    Some(
                        radix_diagnostics::DiagnosticId::WarnUnionNoCommonMembers025
                            | radix_diagnostics::DiagnosticId::WarnUnionMethodSignatureShadowed026
                    )
                )
        })
}

#[test]
fn overlap_method_call_is_accepted_without_teaching_warning() {
    let source = function("functio f(Figura x) → fractus { redde x.area() }");
    test_support::assert_accepts_la(&source);
    assert!(!has_union_warning(&source));
}

#[test]
fn overlap_field_read_is_accepted_without_teaching_warning() {
    let source = function("functio f(Figura x) → textus { redde x.nomen }");
    test_support::assert_accepts_la(&source);
    assert!(!has_union_warning(&source));
}

#[test]
fn overlap_field_write_is_accepted() {
    test_support::assert_accepts_la(&function(
        "functio f(Figura x) → textus {\n    varia Figura y ← copy x\n    y.nomen ← \"z\"\n    redde y.nomen\n}",
    ));
}

#[test]
fn field_outside_overlap_names_lacking_member() {
    test_support::assert_rejects_with_id_and_args_la(
        &function("functio f(Figura x) → fractus { redde x.radius }"),
        radix_diagnostics::DiagnosticId::UnionMemberNotCommon,
        &[
            DiagnosticArg::new("member", "radius"),
            DiagnosticArg::new("lacking", "Quadratum"),
        ],
    );
}

#[test]
fn field_type_mismatch_names_each_member() {
    test_support::assert_rejects_with_id_and_args_la(
        concat!(
            "genus Circulus {\n    varia fractus area\n}\n\n",
            "genus Quadratum {\n    varia signatus area\n}\n\n",
            "functio f(Circulus ∪ Quadratum x) → fractus { redde x.area }",
        ),
        radix_diagnostics::DiagnosticId::UnionMemberDiffers,
        &[
            DiagnosticArg::new("member", "area"),
            DiagnosticArg::new("detail", "`fractus` in Circulus, `signatus` in Quadratum"),
        ],
    );
}

#[test]
fn field_write_type_mismatch_is_rejected() {
    test_support::assert_rejects_with_id_la(
        concat!(
            "genus Circulus {\n    varia fractus area\n}\n\n",
            "genus Quadratum {\n    varia signatus area\n}\n\n",
            "functio f(Circulus ∪ Quadratum x) {\n    varia Circulus ∪ Quadratum y ← x\n    y.area ← 1\n}",
        ),
        radix_diagnostics::DiagnosticId::UnionMemberDiffers,
    );
}

#[test]
fn method_signature_mismatch_names_each_member() {
    test_support::assert_rejects_with_id_and_args_la(
        concat!(
            "genus Circulus {\n    functio area() → fractus { redde 1.0 }\n}\n\n",
            "genus Quadratum {\n    functio area() → signatus { redde 1 }\n}\n\n",
            "functio f(Circulus ∪ Quadratum x) → fractus { redde x.area() }",
        ),
        radix_diagnostics::DiagnosticId::UnionMemberDiffers,
        &[
            DiagnosticArg::new("member", "area"),
            DiagnosticArg::new(
                "detail",
                "`() → fractus` in Circulus, `() → signatus` in Quadratum",
            ),
        ],
    );
}

#[test]
fn method_outside_overlap_names_lacking_member() {
    test_support::assert_rejects_with_id_and_args_la(
        concat!(
            "genus Circulus {\n    functio area() → fractus { redde 1.0 }\n}\n\n",
            "genus Quadratum {\n    varia textus nomen\n}\n\n",
            "functio f(Circulus ∪ Quadratum x) → fractus { redde x.area() }",
        ),
        radix_diagnostics::DiagnosticId::UnionMemberNotCommon,
        &[
            DiagnosticArg::new("member", "area"),
            DiagnosticArg::new("lacking", "Quadratum"),
        ],
    );
}
