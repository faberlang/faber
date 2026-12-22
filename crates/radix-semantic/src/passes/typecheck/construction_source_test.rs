//! Copy-with-changes construction typing (DECISIONS design note–design note, design note).
//!
//! `Genus { field = value } ex source` builds a new `Genus`: the braced fields
//! override and every other field is copied from `source`. The source must be
//! the same genus type (`construction_source_type_mismatch`); required fields
//! may be omitted because the source supplies them; `fixum` fields can be set
//! because this is a construction literal.
//!
//! Fixtures use latin spellings because the radix unit-test harness compiles
//! bare source without the en-locale lex pack.

use crate::test_support;

const TYPES: &str = "\
genus Punctum {
    sit signatus x
    varia signatus y
    sit lista<signatus> xs
}

genus Alius {
    sit signatus x
}

";

fn with_types(body: &str) -> String {
    format!(
        "{TYPES}incipit {{\n    sit Punctum p ← Punctum {{ x = 1, y = 2, xs = [] }}\n{body}\n}}"
    )
}

#[test]
fn override_with_source_omits_required_fields() {
    test_support::assert_accepts_la(&with_types(
        "    sit Punctum q ← Punctum { y = 9 } ex p\n    nota q.y",
    ));
}

#[test]
fn empty_override_copies_every_field() {
    test_support::assert_accepts_la(&with_types(
        "    sit Punctum q ← Punctum {} ex p\n    nota q.x",
    ));
}

#[test]
fn constant_field_can_be_set_in_copy_with_changes() {
    test_support::assert_accepts_la(&with_types(
        "    sit Punctum q ← Punctum { x = 5, xs = [1] } ex p\n    nota q.x",
    ));
}

#[test]
fn source_of_another_record_is_rejected() {
    test_support::assert_rejects_with_id_and_args_la(
        &with_types(
            "    sit Alius a ← Alius { x = 3 }\n    sit Punctum q ← Punctum { y = 9 } ex a",
        ),
        radix_diagnostics::DiagnosticId::ConstructionSourceTypeMismatch,
        &[],
    );
}

#[test]
fn scalar_source_is_rejected() {
    test_support::assert_rejects_with_id_la(
        &with_types("    sit Punctum q ← Punctum { y = 9 } ex 3"),
        radix_diagnostics::DiagnosticId::ConstructionSourceTypeMismatch,
    );
}

#[test]
fn override_value_type_is_still_checked() {
    test_support::assert_rejects_with_id_la(
        &with_types("    sit Punctum q ← Punctum { y = \"nine\" } ex p"),
        radix_diagnostics::DiagnosticId::FieldInitializerTypeMismatch,
    );
}

#[test]
fn unknown_override_field_is_still_rejected() {
    test_support::assert_rejects_with_id_la(
        &with_types("    sit Punctum q ← Punctum { z = 9 } ex p"),
        radix_diagnostics::DiagnosticId::UnknownField,
    );
}

#[test]
fn missing_required_field_without_source_is_still_rejected() {
    test_support::assert_rejects_with_id_la(
        &with_types("    sit Punctum q ← Punctum { y = 9 }"),
        radix_diagnostics::DiagnosticId::MissingRequiredStructField,
    );
}

const RECORD_TYPES: &str = "\
incipit {
    sit ratio<a: signatus, b: f64> r ← ratio<a: signatus, b: f64> { a = 1, b = 2.0 }
";

fn with_record_type(body: &str) -> String {
    format!("{RECORD_TYPES}{body}\n}}")
}

#[test]
fn record_override_with_source_omits_other_labels() {
    test_support::assert_accepts_la(&with_record_type(
        "    sit ratio<a: signatus, b: f64> q ← ratio<a: signatus, b: f64> { a = 9 } ex r\n    nota q.b",
    ));
}

#[test]
fn bare_record_override_takes_the_destination_type_with_a_source() {
    test_support::assert_accepts_la(&with_record_type(
        "    sit ratio<a: signatus, b: f64> q ← { a = 9 } ex r\n    nota q.b",
    ));
}

#[test]
fn record_source_of_another_record_type_is_rejected() {
    test_support::assert_rejects_with_id_la(
        &with_record_type(
            "    sit ratio<x: signatus> other ← ratio<x: signatus> { x = 3 }\n    sit ratio<a: signatus, b: f64> q ← ratio<a: signatus, b: f64> { a = 9 } ex other",
        ),
        radix_diagnostics::DiagnosticId::ConstructionSourceTypeMismatch,
    );
}

#[test]
fn record_field_store_stays_refused() {
    test_support::assert_rejects_with_id_la(
        &with_record_type("    r.a ← 5"),
        radix_diagnostics::DiagnosticId::AssignmentToConstField,
    );
}
