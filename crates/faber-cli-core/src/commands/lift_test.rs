use super::*;

#[cfg(unix)]
fn script(dir: &Path, name: &str, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

#[cfg(unix)]
#[test]
fn discovery_prioritizes_managed_lifters_and_rejects_paths() {
    let a = tempfile::tempdir().unwrap();
    let b = tempfile::tempdir().unwrap();
    let first = script(a.path(), "faber-lift-wenyan", "exit 0");
    script(b.path(), "faber-lift-wenyan", "exit 0");
    let dirs = vec![a.path().to_owned(), b.path().to_owned()];
    assert_eq!(discover_in("wenyan", &dirs).unwrap(), first);
    assert!(discover_in("../wenyan", &dirs).is_err());
    assert!(discover_in("missing", &dirs).is_err());
}

#[cfg(unix)]
#[test]
fn lifter_reads_input_and_rejects_failure_or_non_faber_output() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input");
    std::fs::write(&input, "source\n").unwrap();
    let plugin = script(dir.path(), "lifter", "printf '+++ faber\\n'; cat");
    let run = || lift_source(&plugin, Stdio::from(std::fs::File::open(&input).unwrap()));
    assert_eq!(run().unwrap(), b"+++ faber\nsource\n");
    script(dir.path(), "lifter", "printf '+++ faber\\n'; exit 7");
    assert!(run().is_err());
    script(dir.path(), "lifter", "printf '+++ sexp hir\\nraw\\n'");
    assert!(run().is_err());
    script(dir.path(), "lifter", "printf '+++ faber\\n+++ sexp hir\\n'");
    assert!(run().is_err());
}

#[cfg(unix)]
#[test]
fn output_file_is_replaced_only_after_successful_lift() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("source");
    let output = dir.path().join("output.fab");
    std::fs::write(&input, "new\n").unwrap();
    std::fs::write(&output, "old").unwrap();
    let plugin = script(dir.path(), "lifter", "printf '+++ faber\n'; exit 7");
    let args = || LiftArgs {
        from: "test".into(),
        input: input.clone(),
        output: Some(output.clone()),
    };
    assert!(run_with_plugin(args(), &plugin).is_err());
    assert_eq!(std::fs::read(&output).unwrap(), b"old");
    script(dir.path(), "lifter", "printf '+++ faber\n'; cat");
    run_with_plugin(args(), &plugin).unwrap();
    assert_eq!(std::fs::read(&output).unwrap(), b"+++ faber\nnew\n");
}
