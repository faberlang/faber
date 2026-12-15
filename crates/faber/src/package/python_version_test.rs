use super::{InterpreterRequirement, check_interpreter_requirement_at, parse_version};
use crate::package::target_recipe::interpreter_requirement;
use std::fs;
use std::path::Path;

fn python_requirement() -> InterpreterRequirement {
    interpreter_requirement("python").expect("python target recipe requirement")
}

#[test]
fn python_version_parses_and_compares_supported_minimum() {
    let requirement = python_requirement();
    let required = parse_version(requirement.minimum_version).expect("minimum version");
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

    let requirement = python_requirement();
    let error = check_interpreter_requirement_at(Path::new(&interpreter), &requirement)
        .expect_err("must refuse 3.8");
    assert_eq!(
        error.diagnostic_id,
        Some(radix::module::diagnostics::DiagnosticId::PackageBuildFailed)
    );
    assert!(crate::package::test_support::diagnostic_has_arg(
        &error,
        "issue",
        "python_version_unsupported"
    ));
    assert!(error.args.iter().any(|argument| {
        argument.name == "required" && argument.value == requirement.minimum_version
    }));
    assert!(
        error
            .args
            .iter()
            .any(|argument| argument.name == "found" && argument.value == "3.8")
    );
}

#[test]
fn non_python_target_recipes_have_no_interpreter_requirement() {
    assert_eq!(interpreter_requirement("go"), None);
}
