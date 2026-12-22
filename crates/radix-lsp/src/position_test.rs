use crate::position::{BodyCoordinates, LineIndex, apply_range_edit, range_for_diagnostic};
use crate::protocol::{Position, Range};
use radix_module::diagnostics::{Diagnostic, Severity, Span};

#[test]
fn line_index_handles_lf_crlf_and_non_bmp_utf16_columns() {
    // Line 0: "a←🎉b\r\n"
    // UTF-8 bytes: 'a'(1) + '←'(3) + '🎉'(4) + 'b'(1) + '\r'(1) + '\n'(1) = 11 bytes
    // UTF-16 units: 'a'(1) + '←'(1) + '🎉'(2) + 'b'(1) = 5 units
    let source = "a←🎉b\r\nlet signed x ← 1\n";
    let index = LineIndex::new(source);
    assert_eq!(index.line_count(), 3);

    assert_eq!(
        index.position_at_byte(0),
        Position {
            line: 0,
            character: 0
        }
    );
    assert_eq!(
        index.position_at_byte(1),
        Position {
            line: 0,
            character: 1
        }
    );
    assert_eq!(
        index.position_at_byte(4),
        Position {
            line: 0,
            character: 2
        }
    );
    assert_eq!(
        index.position_at_byte(8),
        Position {
            line: 0,
            character: 4
        }
    );
    assert_eq!(
        index.position_at_byte(9),
        Position {
            line: 0,
            character: 5
        }
    );
    // Byte inside CRLF clamps to end of line 0 content.
    assert_eq!(
        index.position_at_byte(10),
        Position {
            line: 0,
            character: 5
        }
    );
    // First byte of line 1.
    assert_eq!(
        index.position_at_byte(11),
        Position {
            line: 1,
            character: 0
        }
    );

    // Round-trip UTF-16 -> byte offset on non-BMP line.
    assert_eq!(
        index.byte_at_position(Position {
            line: 0,
            character: 4
        }),
        Some(8)
    );
    assert_eq!(
        index.byte_at_position(Position {
            line: 1,
            character: 0
        }),
        Some(11)
    );
}

#[test]
fn diagnostic_range_accounts_for_frontmatter_crlf_and_non_bmp_prefix() {
    let raw = "+++ toml\r\nlocale = \"en\"\r\n+++ faber\r\n# 🎉 header\r\nlet x ← 1\r\n";
    let coords =
        BodyCoordinates::from_raw_source("test.fab", raw).expect("frontmatter should peel cleanly");
    let body = &raw[coords.body_byte_offset as usize..];
    let x_offset = body.find('x').expect("find x in peeled body");
    let span = Span::new(
        u32::try_from(x_offset).expect("offset fits u32"),
        u32::try_from(x_offset + 1).expect("offset fits u32"),
    );

    let mut diag = Diagnostic::new(Severity::Error, "missing type");
    diag.span = Some(span);

    let index = LineIndex::new(raw);
    let range = range_for_diagnostic(&index, Some(coords), &diag);
    // Line 0: +++ toml
    // Line 1: locale = "en"
    // Line 2: +++ faber
    // Line 3: # 🎉 header
    // Line 4: let x ← 1   ('x' is at column 4)
    assert_eq!(
        range,
        Range {
            start: Position {
                line: 4,
                character: 4
            },
            end: Position {
                line: 4,
                character: 5
            },
        }
    );
}

#[test]
fn diagnostic_range_with_non_bmp_on_same_line_as_span() {
    let raw = "+++\r\nlocale = \"en\"\r\n+++\r\nlet string s ← \"🎉\" + bad\r\n";
    let coords = BodyCoordinates::from_raw_source("emoji.fab", raw)
        .expect("bare header should peel cleanly");
    let body = &raw[coords.body_byte_offset as usize..];
    let bad_offset = body.find("bad").expect("find bad in body");
    let span = Span::new(
        u32::try_from(bad_offset).expect("offset fits u32"),
        u32::try_from(bad_offset + 3).expect("offset fits u32"),
    );

    let mut diag = Diagnostic::new(Severity::Error, "unknown name");
    diag.span = Some(span);

    let index = LineIndex::new(raw);
    let range = range_for_diagnostic(&index, Some(coords), &diag);
    // Line 3: `let string s ← "🎉" + bad`
    // UTF-16 length of `let string s ← "🎉" + ` is:
    // `let string s ` (13) + `←` (1) + ` "` (2) + `🎉` (2) + `" + ` (4) = 22
    assert_eq!(
        range,
        Range {
            start: Position {
                line: 3,
                character: 22
            },
            end: Position {
                line: 3,
                character: 25
            },
        }
    );
}

#[test]
fn spanless_diagnostic_uses_valid_raw_line_or_document_start() {
    let raw = "+++ toml\nnot valid toml =\n+++ faber\nmain {}\n";
    let index = LineIndex::new(raw);

    let mut with_line = Diagnostic::new(Severity::Error, "frontmatter");
    with_line.line = Some(2);
    assert_eq!(
        range_for_diagnostic(&index, None, &with_line),
        Range {
            start: Position {
                line: 1,
                character: 0
            },
            end: Position {
                line: 1,
                character: 0
            },
        }
    );

    let mut out_of_bounds_line = Diagnostic::new(Severity::Error, "frontmatter");
    out_of_bounds_line.line = Some(99);
    assert_eq!(
        range_for_diagnostic(&index, None, &out_of_bounds_line),
        Range::default()
    );

    let no_line = Diagnostic::new(Severity::Error, "frontmatter");
    assert_eq!(
        range_for_diagnostic(&index, None, &no_line),
        Range::default()
    );
}

#[test]
fn apply_range_edit_replaces_utf16_slice() {
    let source = "let string s ← \"🎉\"\nlet signed x ← 1\n";
    let updated = apply_range_edit(
        source,
        Range {
            start: Position {
                line: 1,
                character: 12,
            },
            end: Position {
                line: 1,
                character: 13,
            },
        },
        "42",
    )
    .expect("valid edit");
    assert_eq!(updated, "let string s ← \"🎉\"\nlet signed x ← 42\n");
}
