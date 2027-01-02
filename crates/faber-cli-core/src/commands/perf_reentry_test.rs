use super::*;
use std::os::unix::ffi::OsStringExt;
use std::process::Command;

#[test]
fn adapter_preserves_os_arguments_and_status() {
    let dir = tempfile::tempdir().unwrap();
    let executable = dir.path().join("shell path with 'quote'");
    std::fs::copy("/bin/sh", &executable).unwrap();
    let config = crate::CliReentry {
        executable,
        prefix: vec![
            "-c".into(),
            "printf '%s\\n' \"$@\"; exit 19".into(),
            "host".into(),
            "a 'quoted' value".into(),
            std::ffi::OsString::from_vec(b"nonutf-\xff".to_vec()),
        ],
    };
    let adapter = Adapter::new(&config).unwrap();
    let output = Command::new(adapter.path())
        .arg("path with spaces")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(19));
    assert_eq!(
        output.stdout,
        b"a 'quoted' value\nnonutf-\xff\npath with spaces\n"
    );
    let path = adapter.path().to_owned();
    drop(adapter);
    assert!(!path.exists());
}

#[test]
fn empty_prefix_keeps_executable_path() {
    let config = crate::CliReentry {
        executable: "/tmp/a path".into(),
        prefix: vec![],
    };
    let adapter = Adapter::new(&config).unwrap();
    assert_eq!(adapter.path(), config.executable.as_path());
}
