use crate::source::{
    BodyCoordinates, LineCol, LineIndex, Utf16Position, apply_utf16_edit, diagnostic_raw_span,
};
use radix_module::diagnostics::{Diagnostic, Severity, Span};

#[test]
fn line_index_converts_both_utf16_and_one_based_line_col() {
    // Line 0 (1-based line 1): "a←🎉b\r\n"
    // UTF-8 bytes: 'a'(1) + '←'(3) + '🎉'(4) + 'b'(1) + '\r'(1) + '\n'(1) = 11 bytes
    // UTF-16 units: 'a'(1) + '←'(1) + '🎉'(2) + 'b'(1) = 5 units
    // Unicode scalars: 'a'(1) + '←'(1) + '🎉'(1) + 'b'(1) = 4 chars
    let source = "a←🎉b\r\nlet signed x ← 1\n";
    let index = LineIndex::new(source);
    assert_eq!(index.line_count(), 3);
    assert_eq!(index.line_text(0), Some("a←🎉b"));
    assert_eq!(index.line_text(1), Some("let signed x ← 1"));

    // Byte 8 is 'b': UTF-16 col 4, 1-based Unicode scalar col 4.
    assert_eq!(
        index.utf16_position_at_byte(8),
        Utf16Position {
            line: 0,
            character: 4
        }
    );
    assert_eq!(index.line_col_at_byte(8), LineCol { line: 1, column: 4 });
    assert_eq!(
        index.byte_at_line_col(LineCol { line: 1, column: 4 }),
        Some(8)
    );
    // Line 1, col 3 is '🎉' (byte 4).
    assert_eq!(
        index.byte_at_line_col(LineCol { line: 1, column: 3 }),
        Some(4)
    );
    // Zero line/col are rejected cleanly.
    assert_eq!(index.byte_at_line_col(LineCol { line: 0, column: 1 }), None);
    assert_eq!(index.byte_at_line_col(LineCol { line: 1, column: 0 }), None);
}

#[test]
fn diagnostic_raw_span_maps_frontmatter_and_spanless_lines() {
    let raw = "+++ toml\nlocale = \"en\"\n+++ faber\nlet x ← 1\n";
    let coords = BodyCoordinates::from_raw_source("test.fab", raw).expect("peels cleanly");
    let body = &raw[coords.body_byte_offset as usize..];
    let x_offset = body.find('x').expect("find x");
    let mut diag = Diagnostic::new(Severity::Error, "missing type");
    diag.span = Some(Span::new(
        u32::try_from(x_offset).expect("fits u32"),
        u32::try_from(x_offset + 1).expect("fits u32"),
    ));

    let index = LineIndex::new(raw);
    let span = diagnostic_raw_span(&index, Some(coords), &diag);
    assert_eq!(&raw[span.start..span.end], "x");
    assert_eq!(
        index.line_col_at_byte(span.start),
        LineCol { line: 4, column: 5 }
    );

    let mut spanless = Diagnostic::new(Severity::Error, "frontmatter");
    spanless.line = Some(2);
    let spanless_raw = diagnostic_raw_span(&index, None, &spanless);
    assert_eq!(
        index.line_col_at_byte(spanless_raw.start),
        LineCol { line: 2, column: 1 }
    );
}

#[test]
fn apply_utf16_edit_replaces_slice() {
    let source = "let string s ← \"🎉\"\nlet signed x ← 1\n";
    let updated = apply_utf16_edit(
        source,
        Utf16Position {
            line: 1,
            character: 12,
        },
        Utf16Position {
            line: 1,
            character: 13,
        },
        "42",
    )
    .expect("valid edit");
    assert_eq!(updated, "let string s ← \"🎉\"\nlet signed x ← 42\n");
}
