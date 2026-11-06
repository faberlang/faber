use super::{MINIMUM_PYTHON_VERSION, check_python_interpreter_at, parse_version};
use std::fs;
use std::path::Path;

#[test]
fn python_version_parses_and_compares_supported_minimum() {
    let required = parse_version(MINIMUM_PYTHON_VERSION).expect("minimum version");
    assert_eq!(required, (3, 9));
    assert!(parse_version("3.8").expect("old version") < required);
    assert_eq!(parse_version("3.9").expect("minimum"), required);
    assert!(parse_version("3.14").expect("new version") > required);
    assert_eq!(parse_version("3.x"), None);
}

#[cfg(unix)]
#[test]
fn python_version_refuses_fake_old_interpreter_with_named_versions() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("temporary directory");
    let interpreter = dir.path().join("python3");
    fs::write(&interpreter, "#!/bin/sh\nprintf '3.8\\n'\n").expect("fake interpreter");
    let mut permissions = fs::metadata(&interpreter)
        .expect("interpreter metadata")
        .permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&interpreter, permissions).expect("make interpreter executable");

    let error = check_python_interpreter_at(Path::new(&interpreter)).expect_err("must refuse 3.8");
    assert_eq!(error.issue(), Some("python_version_unsupported"));
    assert!(error.args.iter().any(|argument| {
        argument.name == "required" && argument.value == MINIMUM_PYTHON_VERSION
    }));
    assert!(
        error
            .args
            .iter()
            .any(|argument| argument.name == "found" && argument.value == "3.8")
    );
}
