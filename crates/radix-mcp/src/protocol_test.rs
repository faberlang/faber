use crate::protocol::{OutgoingResponse, RequestId, TransportError, read_message, write_response};
use serde_json::json;
use std::io::Cursor;

#[test]
fn newline_delimited_framing_skips_blank_lines_and_handles_crlf() {
    let wire = "\n  \r\n{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\r\n{\"jsonrpc\":\"2.0\",\"id\":\"two\",\"method\":\"tools/list\"}\n";
    let mut reader = Cursor::new(wire.as_bytes());
    let first = read_message(&mut reader)
        .expect("read first")
        .expect("first present");
    let second = read_message(&mut reader)
        .expect("read second")
        .expect("second present");
    let eof = read_message(&mut reader).expect("read eof");

    assert!(first.contains("\"ping\""));
    assert!(second.contains("\"tools/list\""));
    assert!(eof.is_none());
}

#[test]
fn write_response_emits_single_newline_delimited_json_frame() {
    let mut buf = Vec::new();
    let response = OutgoingResponse::ok(RequestId::Number(7), json!({"ok": true}));
    write_response(&mut buf, &response).expect("write response");

    let text = String::from_utf8(buf).expect("valid utf8");
    assert!(text.ends_with('\n'));
    assert_eq!(text.lines().count(), 1);
    let parsed: OutgoingResponse = serde_json::from_str(text.trim()).expect("parse response");
    assert_eq!(parsed.id, Some(RequestId::Number(7)));
    assert_eq!(parsed.result, Some(json!({"ok": true})));
}

#[test]
fn framing_bounds_oversized_lines_and_accepts_the_limit() {
    const LIMIT: usize = 16 * 1024 * 1024;
    let mut oversized = vec![b'x'; LIMIT + 100];
    // A cap can fall inside a UTF-8 character: size must win over decoding.
    oversized[LIMIT] = 0xc3;
    oversized[LIMIT + 1] = 0xa9;
    let mut reader = Cursor::new(oversized);
    assert!(
        matches!(read_message(&mut reader), Err(TransportError::MessageTooLarge(n)) if n == LIMIT + 1)
    );
    assert_eq!(reader.position(), (LIMIT + 1) as u64);

    let mut exact = Cursor::new(vec![b'x'; LIMIT]);
    assert_eq!(read_message(&mut exact).unwrap().unwrap().len(), LIMIT);
    let mut newline = vec![b'x'; LIMIT - 1];
    newline.push(b'\n');
    assert_eq!(
        read_message(&mut Cursor::new(newline))
            .unwrap()
            .unwrap()
            .len(),
        LIMIT - 1
    );
    let mut too_long_newline = vec![b'x'; LIMIT];
    too_long_newline.push(b'\n');
    assert!(
        matches!(read_message(&mut Cursor::new(too_long_newline)), Err(TransportError::MessageTooLarge(n)) if n == LIMIT + 1)
    );
    assert!(
        matches!(read_message(&mut Cursor::new(vec![0xff, b'\n'])), Err(TransportError::Io(e)) if e.kind() == std::io::ErrorKind::InvalidData)
    );
}
