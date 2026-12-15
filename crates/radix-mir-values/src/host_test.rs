use super::{BufferHost, Host};

#[test]
fn stderr_scribe_preserves_pending_stdout() {
    let mut host = BufferHost::default();
    host.write_stdout_raw("pending ").unwrap();
    host.scribe(true, "error").unwrap();
    assert_eq!(host.stderr_lines, ["error"]);
    assert!(host.stdout_lines.is_empty());
    host.scribe(false, "line").unwrap();
    assert_eq!(host.stdout_lines, ["pending line"]);
    assert_eq!(host.stderr_lines, ["error"]);
}
