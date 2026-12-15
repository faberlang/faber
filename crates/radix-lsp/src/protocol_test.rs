use crate::protocol::{TransportError, read_message, write_message};
use std::io::Cursor;

#[test]
fn framing_round_trips_multiple_messages_and_eof() {
    let mut wire = Vec::new();
    let first = r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#;
    let second = r#"{"jsonrpc":"2.0","method":"exit"}"#;
    write_message(&mut wire, first).expect("write first");
    write_message(&mut wire, second).expect("write second");

    let mut cursor = Cursor::new(wire);
    assert_eq!(
        read_message(&mut cursor).expect("read first").as_deref(),
        Some(first)
    );
    assert_eq!(
        read_message(&mut cursor).expect("read second").as_deref(),
        Some(second)
    );
    assert_eq!(read_message(&mut cursor).expect("read eof"), None);
}

#[test]
fn framing_accepts_case_insensitive_headers_and_content_type() {
    let body = r#"{"jsonrpc":"2.0","method":"initialized"}"#;
    let raw = format!(
        "content-type: application/vscode-jsonrpc; charset=utf-8\r\ncontent-length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let mut cursor = Cursor::new(raw.into_bytes());
    assert_eq!(
        read_message(&mut cursor).expect("read").as_deref(),
        Some(body)
    );
}

#[test]
fn framing_rejects_missing_content_length() {
    let raw = b"Content-Type: application/vscode-jsonrpc\r\n\r\n{}";
    let mut cursor = Cursor::new(raw.as_slice());
    let err = read_message(&mut cursor).expect_err("missing Content-Length must fail");
    assert!(matches!(err, TransportError::InvalidHeader(_)));
}

#[test]
fn framing_bounds_header_lines() {
    // An unterminated line must be rejected without consuming the entire stream.
    let raw = vec![b'x'; 16 * 1024];
    let mut cursor = Cursor::new(raw);
    assert!(matches!(
        read_message(&mut cursor),
        Err(TransportError::InvalidHeader(_))
    ));
    assert_eq!(cursor.position(), 8193);

    // The boundary includes the line ending, and applies to every header.
    let at_limit = format!("X:{}\nContent-Length: 0\r\n\r\n", "x".repeat(8189));
    assert_eq!(
        read_message(&mut Cursor::new(at_limit)).unwrap().as_deref(),
        Some("")
    );
    let over_limit = format!("Content-Length: 0\r\nX:{}\n\r\n", "x".repeat(8190));
    assert!(matches!(
        read_message(&mut Cursor::new(over_limit)),
        Err(TransportError::InvalidHeader(_))
    ));
}
