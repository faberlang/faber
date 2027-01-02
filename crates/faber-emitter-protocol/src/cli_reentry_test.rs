use super::*;

#[cfg(unix)]
#[test]
fn prefix_is_preserved_once_and_exit_status_propagates() {
    let invocation = CliReentry {
        executable: PathBuf::from("/bin/sh"),
        prefix: vec![
            "-c".into(),
            "printf '%s\\n' \"$@\"; exit 23".into(),
            "host".into(),
            "compiler prefix".into(),
        ],
    };
    let output = std::thread::spawn(move || {
        invocation
            .command()
            .args(["run", "/tmp/path with spaces/file.fab"])
            .output()
            .unwrap()
    })
    .join()
    .unwrap();
    assert_eq!(output.status.code(), Some(23));
    assert_eq!(
        output.stdout,
        b"compiler prefix\nrun\n/tmp/path with spaces/file.fab\n"
    );
}

#[test]
fn default_reentry_uses_current_executable_without_prefix() {
    // This test intentionally does not mutate the process-wide configuration.
    let current = std::env::current_exe().unwrap();
    let invocation = cli_reentry().unwrap();
    let command = invocation.command();
    assert_eq!(command.get_program(), current.as_os_str());
    assert_eq!(command.get_args().count(), 0);
}
