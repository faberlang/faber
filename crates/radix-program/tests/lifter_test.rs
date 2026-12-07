//! Foreign-source lifter process boundary.

use std::fs;

#[cfg(unix)]
#[test]
fn lifter_process_returns_only_successful_faber_source() {
    use std::os::unix::fs::PermissionsExt;
    use std::process::Stdio;
    let dir = tempfile::tempdir().unwrap();
    let plugin = dir.path().join("lifter");
    let input = dir.path().join("source");
    fs::write(&input, "foreign source\n").unwrap();
    fs::write(&plugin, "#!/bin/sh\nprintf '+++ faber\\n'; cat\n").unwrap();
    fs::set_permissions(&plugin, fs::Permissions::from_mode(0o755)).unwrap();
    let run =
        || faber_cli::lift::lift_source(&plugin, Stdio::from(fs::File::open(&input).unwrap()));
    assert_eq!(run().unwrap(), b"+++ faber\nforeign source\n");
    fs::write(&plugin, "#!/bin/sh\nprintf '+++ faber\\n'; exit 3\n").unwrap();
    assert!(run().is_err());
    fs::write(&plugin, "#!/bin/sh\nprintf '+++ sexp hir\\nraw\\n'\n").unwrap();
    assert!(run().is_err());
}
