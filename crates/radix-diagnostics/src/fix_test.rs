use super::{
    Diagnostic, DiagnosticFix, FixApplicability, FixValidationError, Span, TextEdit, apply_edits,
    validate_edits,
};

#[test]
fn single_edit_applies_replacement_in_place() {
    let source = "do all { step() }\n";
    let fix = DiagnosticFix::single(
        FixApplicability::MachineApplicable,
        Span::new(3, 6),
        "batch",
    );

    assert!(fix.is_machine_applicable());
    assert_eq!(fix.validate(), Ok(()));
    assert_eq!(fix.apply(source), Ok("do batch { step() }\n".to_owned()));
}

#[test]
fn unsorted_disjoint_edits_apply_in_ascending_byte_order() {
    let source = "var x = a ≠ b\n";
    let neq_start = u32::try_from(source.find('≠').expect("neq")).expect("fits u32");
    let neq_end = neq_start + u32::try_from('≠'.len_utf8()).expect("fits u32");
    let edits = vec![
        TextEdit::new(Span::new(neq_start, neq_end), "≢"),
        TextEdit::new(Span::new(0, 3), "mut"),
    ];

    assert_eq!(
        apply_edits(source, &edits),
        Ok("mut x = a ≢ b\n".to_owned())
    );
}

#[test]
fn adjacent_edits_and_trailing_insertion_are_admitted() {
    let source = "abcdef";
    let edits = vec![
        TextEdit::new(Span::new(0, 3), "XYZ"),
        TextEdit::new(Span::new(3, 6), "123"),
        TextEdit::new(Span::new(6, 6), "!"),
    ];

    assert_eq!(validate_edits(&edits), Ok(vec![0, 1, 2]));
    assert_eq!(apply_edits(source, &edits), Ok("XYZ123!".to_owned()));
}

#[test]
fn deletion_and_insertion_edits_work() {
    let source = "let x = 1";
    let edits = vec![
        TextEdit::new(Span::new(0, 0), "pub "),
        TextEdit::new(Span::new(3, 4), ""),
    ];

    assert_eq!(apply_edits(source, &edits), Ok("pub letx = 1".to_owned()));
}

#[test]
fn empty_edit_list_is_rejected() {
    let fix = DiagnosticFix::machine_applicable(Vec::new());
    assert_eq!(fix.validate(), Err(FixValidationError::Empty));
    assert_eq!(fix.apply("abc"), Err(FixValidationError::Empty));
}

#[test]
fn reversed_span_is_rejected() {
    let bad = Span { start: 5, end: 2 };
    let edits = vec![TextEdit::new(bad, "x")];
    assert_eq!(
        validate_edits(&edits),
        Err(FixValidationError::ReversedSpan {
            index: 0,
            span: bad,
        })
    );
}

#[test]
fn overlapping_and_same_offset_edits_are_rejected() {
    let overlap = vec![
        TextEdit::new(Span::new(0, 4), "a"),
        TextEdit::new(Span::new(2, 6), "b"),
    ];
    assert_eq!(
        validate_edits(&overlap),
        Err(FixValidationError::OverlappingEdits {
            first: Span::new(0, 4),
            second: Span::new(2, 6),
        })
    );

    let duplicate_insert = vec![
        TextEdit::new(Span::new(3, 3), "a"),
        TextEdit::new(Span::new(3, 3), "b"),
    ];
    assert_eq!(
        validate_edits(&duplicate_insert),
        Err(FixValidationError::OverlappingEdits {
            first: Span::new(3, 3),
            second: Span::new(3, 3),
        })
    );

    let insert_at_replacement_start = vec![
        TextEdit::new(Span::new(3, 5), "b"),
        TextEdit::new(Span::new(3, 3), "a"),
    ];
    assert_eq!(
        validate_edits(&insert_at_replacement_start),
        Err(FixValidationError::OverlappingEdits {
            first: Span::new(3, 3),
            second: Span::new(3, 5),
        })
    );
}

#[test]
fn out_of_bounds_and_non_utf8_boundary_edits_are_rejected() {
    let source = "a≠b";
    let oob = DiagnosticFix::single(FixApplicability::MachineApplicable, Span::new(0, 99), "x");
    assert_eq!(
        oob.validate_against(source),
        Err(FixValidationError::OutOfBounds {
            span: Span::new(0, 99),
            len: source.len(),
        })
    );

    // '≠' occupies bytes 1..4 in "a≠b"; byte 2 splits the scalar.
    let split = DiagnosticFix::single(FixApplicability::MaybeIncorrect, Span::new(1, 2), "x");
    assert!(!split.is_machine_applicable());
    assert_eq!(
        split.apply(source),
        Err(FixValidationError::NonCharBoundary {
            span: Span::new(1, 2),
        })
    );
}

#[test]
fn diagnostic_builder_attaches_and_replaces_fixes() {
    let first = DiagnosticFix::single(FixApplicability::MachineApplicable, Span::new(0, 2), "fn");
    let second =
        DiagnosticFix::single(FixApplicability::HasPlaceholders, Span::new(3, 5), "<name>");

    let diag = Diagnostic::warning("deprecated")
        .with_fix(first.clone())
        .with_fix(second.clone());
    assert_eq!(diag.fixes, vec![first, second.clone()]);

    let replaced = diag.with_fixes(vec![second.clone()]);
    assert_eq!(replaced.fixes, vec![second]);
}
