use super::*;
use std::thread;

#[cfg(unix)]
#[test]
fn runs_commands_concurrently_and_captures_stdout_stderr_and_exit_code() {
    let mut handles = Vec::new();
    for i in 0..4 {
        handles.push(thread::spawn(move || {
            let argv = vec![
                "/bin/sh".to_owned(),
                "-c".to_owned(),
                format!("printf 'out-{i}'; printf 'err-{i}' >&2; exit {i}"),
            ];
            let out = run_command(&argv, None, Duration::from_secs(5)).unwrap();
            (i, out)
        }));
    }
    for h in handles {
        let (i, out) = h.join().unwrap();
        assert!(!out.timed_out);
        assert_eq!(out.exit_code, Some(i));
        assert_eq!(out.stdout, format!("out-{i}").into_bytes());
        assert_eq!(out.stderr, format!("err-{i}").into_bytes());
    }
}

#[cfg(unix)]
#[test]
fn timeout_cancels_slow_command() {
    let argv = vec!["/bin/sleep".to_owned(), "5".to_owned()];
    let out = run_command(&argv, None, Duration::from_millis(80)).unwrap();
    assert!(out.timed_out);
    assert!(out.timing_ms < 2_000);
}

#[test]
fn rejects_empty_argv() {
    assert!(run_command(&[], None, Duration::from_secs(1)).is_err());
    assert!(run_command(&[String::new()], None, Duration::from_secs(1)).is_err());
}
