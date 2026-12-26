//! A reader that closes its end of the pipeline (`faber corpus list | head`) must end `faber`
//! quietly instead of panicking inside a print macro.
//!
//! The binary restores the default `SIGPIPE` disposition at startup, so the first write to the
//! closed pipe terminates the process; without that, the write returns `EPIPE` and `println!`
//! panics with a backtrace on stderr.

#![cfg(unix)]

use std::io::Read;
use std::os::fd::FromRawFd;
use std::os::unix::process::ExitStatusExt;
use std::process::{Command, Stdio};

/// Spawn `faber` with stdout connected to a pipe whose reader is already closed.
fn run_into_closed_pipe(args: &[&str]) -> (String, std::process::ExitStatus) {
    let mut fds = [-1; 2];
    assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0, "create pipe");
    // Own both descriptors immediately, and close the reader before the child exists.
    let reader = unsafe { std::fs::File::from_raw_fd(fds[0]) };
    let writer = unsafe { std::fs::File::from_raw_fd(fds[1]) };
    drop(reader);
    let mut child = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::from(writer))
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber");
    let mut stderr = String::new();
    child
        .stderr
        .take()
        .expect("piped stderr")
        .read_to_string(&mut stderr)
        .expect("read faber stderr");
    (stderr, child.wait().expect("wait for faber"))
}

/// Assert the command neither panicked nor reported a failed write on a closed pipe.
#[track_caller]
fn assert_exits_quietly_on_closed_pipe(args: &[&str]) {
    let (stderr, status) = run_into_closed_pipe(args);
    assert!(
        !stderr.contains("panicked"),
        "`faber {}` panicked on a closed stdout:\n{stderr}",
        args.join(" ")
    );
    assert!(
        status.signal() == Some(libc::SIGPIPE) || status.code() == Some(0),
        "`faber {}` ended as {status} on a closed stdout (stderr: {stderr})",
        args.join(" ")
    );
}

#[test]
fn corpus_list_into_closed_pipe_exits_quietly() {
    assert_exits_quietly_on_closed_pipe(&["corpus", "list"]);
}

#[test]
fn corpus_search_into_closed_pipe_exits_quietly() {
    assert_exits_quietly_on_closed_pipe(&["corpus", "search", "proba"]);
}
