//! Genus field writes against the declared modifier (DECISIONS design note, design note, design note).
//!
//! A `fixum` field is set only in a construction literal: any later write
//! (from outside or from the type's own methods) is `assignment_to_fixum_field`.
//! It behaves like the `fixum` binding form (mutability-engine D-1): an
//! assignment whose place passes through the field (`p.inner.y ← …`,
//! `p.xs[0] ← …`) is rejected, while a mutating method on it
//! (`p.xs.appende(3)`) is allowed. `varia` fields stay writable (an unmarked
//! genus field is a parse error since D5c).
//!
//! Writes through a union overlap need `varia` on the member fields: a member
//! whose field declares any other modifier is named in `union_member_not_varia`.
//!
//! Fixtures use latin spellings because the radix unit-test harness compiles
//! bare source without the en-locale lex pack.

use radix_diagnostics::DiagnosticArg;

use crate::test_support;

const PUNCTUM: &str = "\
genus Punctum {
    sit signatus x
    varia signatus y
    varia signatus w
    sit lista<signatus> xs
}

";

fn point(body: &str) -> String {
    format!("{PUNCTUM}{body}")
}

const NEW: &str = "varia Punctum p ← Punctum { x = 1, y = 2, w = 3, xs = [] }";

#[test]
fn constant_field_is_set_by_construction() {
    test_support::assert_accepts_la(&point(&format!("incipit {{\n    {NEW}\n    nota p.x\n}}")));
}

#[test]
fn constant_field_reassignment_is_rejected() {
    test_support::assert_rejects_with_id_and_args_la(
        &point(&format!("incipit {{\n    {NEW}\n    p.x ← 5\n}}")),
        radix_diagnostics::DiagnosticId::AssignmentToConstField,
        &[DiagnosticArg::new("field", "x")],
    );
}

#[test]
fn place_write_through_constant_field_is_rejected_like_the_binding_form() {
    test_support::assert_rejects_with_id_and_args_la(
        &point(&format!("incipit {{\n    {NEW}\n    p.xs[0] ← 5\n}}")),
        radix_diagnostics::DiagnosticId::AssignmentToConstField,
        &[DiagnosticArg::new("field", "xs")],
    );
    test_support::assert_rejects_with_id_and_args_la(
        concat!(
            "genus Intus {\n    varia signatus y\n}\n\n",
            "genus Foris {\n    sit Intus intus\n}\n\n",
            "incipit {\n    varia Foris f ← Foris { intus = Intus { y = 1 } }\n    f.intus.y ← 2\n}",
        ),
        radix_diagnostics::DiagnosticId::AssignmentToConstField,
        &[DiagnosticArg::new("field", "intus")],
    );
}

#[test]
fn mutable_fields_stay_writable() {
    test_support::assert_accepts_la(&point(&format!(
        "incipit {{\n    {NEW}\n    p.y ← 5\n    p.w ← 6\n    nota p.y\n}}"
    )));
}

#[test]
fn constant_list_field_contents_may_change() {
    // Shallow like the binding form (mutability-engine D-1).
    test_support::assert_accepts_la(&point(&format!(
        "incipit {{\n    {NEW}\n    p.xs.appende(3)\n    nota p.xs\n}}"
    )));
}

fn function(circulus: &str, quadratum: &str) -> String {
    format!(
        "genus Circulus {{\n    {circulus}textus nomen\n}}\n\n\
         genus Quadratum {{\n    {quadratum}textus nomen\n}}\n\n\
         functio f(Circulus ∪ Quadratum x) {{\n    varia Circulus ∪ Quadratum y ← copy x\n    y.nomen ← \"z\"\n}}"
    )
}

#[test]
fn union_write_with_every_member_mutable_is_accepted() {
    test_support::assert_accepts_la(&function("varia ", "varia "));
}

#[test]
fn union_write_names_the_member_that_is_not_mutable() {
    test_support::assert_rejects_with_id_and_args_la(
        &function("varia ", "sit "),
        radix_diagnostics::DiagnosticId::UnionMemberNotMut,
        &[
            DiagnosticArg::new("member", "nomen"),
            DiagnosticArg::new("members", "Quadratum"),
        ],
    );
}

/// An imported genus keeps its field modifiers across the file interface.
fn imported_point_interface() -> crate::file_interface::FileInterface {
    use crate::Primitive;
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceStructExport, InterfaceStructField,
        InterfaceTypeSnapshot,
    };
    let field = |name: &str, modifier| InterfaceStructField {
        name: name.to_owned(),
        ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
        optional: false,
        required: true,
        default: None,
        modifier,
        visibility: radix_syntax::MemberVisibility::Public,
    };
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Punctum".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: "Punctum".to_owned(),
            fields: vec![
                field("x", Some(radix_syntax::FieldModifier::Let)),
                field("y", Some(radix_syntax::FieldModifier::Mut)),
            ],
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });
    interface
}

fn analyze_importer(body: &str) -> crate::test_support::AnalyzedFixture {
    use crate::passes::visibility_annotation::VisibilityTier;
    use std::collections::BTreeMap;
    test_support::analyze_source_with_import_contract_la(
        &format!(
            "importa ex \"./forma\" forma\n\nincipit {{\n    varia forma.Punctum p ← forma.Punctum {{ x = 1, y = 2 }}\n{body}\n}}"
        ),
        BTreeMap::from([(
            "forma".to_owned(),
            BTreeMap::from([("Punctum".to_owned(), VisibilityTier::Public)]),
        )]),
        BTreeMap::from([("forma".to_owned(), imported_point_interface())]),
    )
}

#[test]
fn imported_constant_field_reassignment_is_rejected() {
    let result = analyze_importer("    p.y ← 3\n    p.x ← 3");
    assert!(
        result.diagnostics.iter().any(|err| err.is_error()
            && (err).diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::AssignmentToConstField)),
        "{:?}",
        result.diagnostics
    );
    let varia_only = analyze_importer("    p.y ← 3");
    assert!(varia_only.is_ok(), "{:?}", varia_only.diagnostics);
}

#[test]
fn mut_argument_through_constant_field_is_rejected() {
    let decls = "\
genus Cap {
    sit signatus x
    varia signatus y
    sit lista<signatus> xs
    varia lista<signatus> ys
}

functio bump(in signatus n) → vacuum {
    n ← 9
}
";
    test_support::assert_rejects_with_id_and_args_la(
        &format!(
            "{decls}incipit {{\n    varia Cap c ← Cap {{ x = 1, y = 2, xs = [3], ys = [4] }}\n    bump(in c.x)\n}}"
        ),
        radix_diagnostics::DiagnosticId::AssignmentToConstField,
        &[DiagnosticArg::new("field", "x")],
    );
    test_support::assert_rejects_with_id_and_args_la(
        &format!(
            "{decls}incipit {{\n    varia Cap c ← Cap {{ x = 1, y = 2, xs = [3], ys = [4] }}\n    bump(in c.xs[0])\n}}"
        ),
        radix_diagnostics::DiagnosticId::AssignmentToConstField,
        &[DiagnosticArg::new("field", "xs")],
    );
    test_support::assert_accepts_la(&format!(
        "{decls}incipit {{\n    varia Cap c ← Cap {{ x = 1, y = 2, xs = [3], ys = [4] }}\n    bump(in c.y)\n    bump(in c.ys[0])\n}}"
    ));
}

#[test]
fn overlapping_mut_arguments_through_a_literal_field_are_rejected() {
    let decls = "\
genus Cap {
    varia signatus y
    varia signatus w
}

functio duo(in signatus a, in signatus b) → vacuum {
    a ← b
}

functio pair(varia Cap c, in signatus n) → vacuum {
    c.y ← n
}
";
    // A literal-initialized field aliases nothing, but two mutable arguments
    // naming that one field still overlap on the record and stay rejected.
    test_support::assert_rejects_with_id_and_args_la(
        &format!(
            "{decls}incipit {{\n    varia Cap c ← Cap {{ y = 2, w = 3 }}\n    duo(in c.y, in c.y)\n}}"
        ),
        radix_diagnostics::DiagnosticId::MutableBorrowConflict,
        &[DiagnosticArg::new("name", "c")],
    );
    test_support::assert_accepts_la(&format!(
        "{decls}incipit {{\n    varia Cap c ← Cap {{ y = 2, w = 3 }}\n    duo(in c.y, in c.w)\n}}"
    ));
    // Borrowing the whole record and a field initialized by a literal still
    // overlaps.
    test_support::assert_rejects_with_id_la(
        &format!(
            "{decls}incipit {{\n    varia Cap c ← Cap {{ y = 2, w = 3 }}\n    pair(varia c, in c.y)\n}}"
        ),
        radix_diagnostics::DiagnosticId::MutableBorrowConflict,
    );
}

#[test]
fn vector_coordinate_writes_require_a_concrete_supported_width() {
    for source in [
        "functio probe<magnitudo N>(varia vector<f32, magnitudo N> v) { v.x ← 1.0 }",
        "functio probe(varia vector<f32, magnitudo 5> v) { v.x ← 1.0 }",
    ] {
        let result = test_support::analyze_source_la(source);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::TypeHasNoField)),
            "{:?}",
            result.diagnostics
        );
        assert!(
            !result.diagnostics.iter().any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::AssignmentToConstField)),
            "{:?}",
            result.diagnostics
        );
    }
    test_support::assert_rejects_with_id_and_args_la(
        "functio probe(varia vector<f32, magnitudo 3> v) { v.x ← 1.0 }",
        radix_diagnostics::DiagnosticId::AssignmentToConstField,
        &[DiagnosticArg::new("field", "x")],
    );
}
