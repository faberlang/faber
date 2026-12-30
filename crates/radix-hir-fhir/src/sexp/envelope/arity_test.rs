use super::kernel::{read_eligibility_reason, read_kernel_failure, read_kernel_range_expr};
use super::*;

#[test]
fn sexp_variant_arities_are_checked_before_reading_fields() {
    let mut interner = Interner::new();
    for text in ["(parameter)", "(annotation-field 0)", "(declared 0)"] {
        assert!(
            read_type_slot(&parse_text(text).unwrap()).is_err(),
            "{text}"
        );
    }
    let types = radix_types::TypeTable::new();
    for text in [
        "(form 0 (semantic) (args) nil)",
        "(form 0 infer (args (range)) nil)",
        "(form 0 infer (args (name 0 1)) nil)",
        "(form 0 infer (args (space)) nil)",
        "(form 0 infer (args (space 0 1)) nil)",
    ] {
        assert!(
            read_type_form(&parse_text(text).unwrap(), &mut interner, &types).is_err(),
            "{text}"
        );
    }
    for text in ["(add)", "(const 0 1)", "(subtract 1)"] {
        assert!(
            read_kernel_range_expr(&parse_text(text).unwrap()).is_err(),
            "{text}"
        );
    }
    for text in ["(signed)", "(float 0 1)"] {
        assert!(
            read_const_value(&parse_text(text).unwrap()).is_err(),
            "{text}"
        );
    }
    for text in ["(text)", "(nil 0)"] {
        assert!(
            read_cli_default(&parse_text(text).unwrap()).is_err(),
            "{text}"
        );
    }
}

#[test]
fn sexp_fixed_arity_variant_matrix() {
    fn malformed(tag: &str, n: usize) -> Sexp {
        node(tag, std::iter::repeat_n(Sexp::Nil, n))
    }
    fn check(error: HirArtifactError, detail: &str) {
        assert!(
            matches!(error, HirArtifactError::MalformedSnapshot { detail: actual, .. } if actual == detail)
        );
    }
    let mut interner = Interner::new();
    let types = radix_types::TypeTable::new();
    for (tag, arity) in [("function", 1), ("type", 2), ("enum", 4), ("struct", 7)] {
        for n in (0..arity).chain(std::iter::once(arity + 1)) {
            check(
                read_file_export_snapshot(&malformed(tag, n), &mut interner, &types).unwrap_err(),
                "node arity mismatch",
            );
        }
    }
    for (tag, arity) in [
        ("recursive-call", 0),
        ("callee-not-admitted", 1),
        ("unsupported-int-width", 2),
        ("store-out-of-range", 2),
    ] {
        for n in (0..arity).chain(std::iter::once(arity + 1)) {
            check(
                read_kernel_failure(&malformed(tag, n)).unwrap_err(),
                "node arity mismatch",
            );
        }
    }
    for (tag, arity) in [("missing-body", 0), ("legality", 1), ("dependency", 1)] {
        for n in (0..arity).chain(std::iter::once(arity + 1)) {
            check(
                read_eligibility_reason(&malformed(tag, n)).unwrap_err(),
                "node arity mismatch",
            );
        }
    }
    for (tag, arity) in [("failed", 1), ("unit", 13)] {
        for n in (0..arity).chain(std::iter::once(arity + 1)) {
            check(
                read_provider_carriage(&malformed(tag, n)).unwrap_err(),
                "node arity mismatch",
            );
        }
    }
}

#[test]
fn closure_then_mark_roundtrips() {
    let mark = HirExprMark::ClosureThen(radix_hir::HirId(7));
    assert_eq!(read_expr_mark(&expr_mark(mark)).unwrap(), mark);
    assert!(crate::SCHEMA_VERSION >= 152);
}
