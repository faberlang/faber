use super::verb;
use std::io::Write;
use std::process::{Command, Stdio};

#[cfg(unix)]
#[test]
fn negotiated_operation_preserves_document_and_distinguishes_artifacts() {
    for (build, opt_in, expected) in [
        (false, false, "source"),
        (false, true, "source"),
        (true, false, "source"),
        (true, true, "artifact"),
    ] {
        let mut child = Command::new("/bin/sh")
            .args(["-c", "cat >&2; case \"$1\" in emit) printf source;; build) printf artifact;; *) exit 2;; esac", "mock-emitter", verb(build, opt_in)])
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(b"+++ sexp hir\n(hir)\n")
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        assert_eq!(output.stdout, expected.as_bytes());
        assert_eq!(output.stderr, b"+++ sexp hir\n(hir)\n");
    }
}
