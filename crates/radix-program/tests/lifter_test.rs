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

#[cfg(unix)]
#[test]
fn lifter_rejects_oversized_untrusted_output() {
    use std::os::unix::fs::PermissionsExt;
    use std::process::Stdio;
    let dir = tempfile::tempdir().unwrap();
    let plugin = dir.path().join("lifter");
    fs::write(
        &plugin,
        "#!/bin/sh\nprintf '+++ faber\\n'\nhead -c 16777217 /dev/zero\n",
    )
    .unwrap();
    fs::set_permissions(&plugin, fs::Permissions::from_mode(0o755)).unwrap();
    let error = faber_cli::lift::lift_source(&plugin, Stdio::null()).unwrap_err();
    assert!(error.contains("exceeds 16 MiB"), "{error}");
}

#[cfg(unix)]
#[test]
fn output_file_changes_only_after_valid_successful_lift() {
    use std::os::unix::fs::PermissionsExt;
    use std::process::Stdio;
    let dir = tempfile::tempdir().unwrap();
    let plugin = dir.path().join("lifter");
    let source = dir.path().join("input");
    let output = dir.path().join("output");
    fs::write(&source, "foreign\n").unwrap();
    fs::write(&output, "previous").unwrap();
    fs::write(&plugin, "#!/bin/sh\nprintf '+++ faber\\n'\nexit 1\n").unwrap();
    fs::set_permissions(&plugin, fs::Permissions::from_mode(0o755)).unwrap();
    let invoke = || {
        faber_cli::lift::lift_to(
            &plugin,
            Stdio::from(fs::File::open(&source).unwrap()),
            Some(&output),
        )
    };
    assert!(invoke().is_err());
    assert_eq!(fs::read(&output).unwrap(), b"previous");
    fs::write(&plugin, "#!/bin/sh\nprintf '+++ faber\\n'\ncat\n").unwrap();
    invoke().unwrap();
    assert_eq!(fs::read(&output).unwrap(), b"+++ faber\nforeign\n");
}

#[cfg(unix)]
#[test]
fn lifted_source_is_checked_before_hir_bundle_generation() {
    use std::os::unix::fs::PermissionsExt;
    use std::process::Stdio;
    let dir = tempfile::tempdir().unwrap();
    let plugin = dir.path().join("lifter");
    let source = dir.path().join("lifted.fab");
    fs::write(&plugin, "#!/bin/sh\nprintf '+++ faber\\n'\ncat\n").unwrap();
    fs::set_permissions(&plugin, fs::Permissions::from_mode(0o755)).unwrap();
    let mut producer = std::process::Command::new("sh")
        .args(["-c", "printf 'main { print 42 }\\n'"])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    faber_cli::lift::lift_to(
        &plugin,
        Stdio::from(producer.stdout.take().unwrap()),
        Some(&source),
    )
    .unwrap();
    assert!(producer.wait().unwrap().success());
    let config = faber_cli::package::product_locale_base();
    let seams = faber_cli::package::faber_analysis_seams();
    radix_program::fhir::build_package_fhir(&config, &source, &seams).unwrap();
    fs::write(
        &plugin,
        "#!/bin/sh\nprintf '+++ faber\\nmain { print missing_name }\\n'\n",
    )
    .unwrap();
    faber_cli::lift::lift_to(&plugin, Stdio::null(), Some(&source)).unwrap();
    assert!(radix_program::fhir::build_package_fhir(&config, &source, &seams).is_err());
}

#[cfg(unix)]
#[test]
fn lifter_discovery_prioritizes_managed_directory() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let managed = dir.path().join("managed");
    let path = dir.path().join("path");
    fs::create_dir_all(&managed).unwrap();
    fs::create_dir_all(&path).unwrap();
    let first = managed.join("faber-lift-wenyan");
    let second = path.join("faber-lift-wenyan");
    for file in [&first, &second] {
        fs::write(file, "#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(file, fs::Permissions::from_mode(0o755)).unwrap();
    }
    let dirs = [managed, path];
    assert_eq!(
        faber_cli::lift::discover_in("wenyan", &dirs).unwrap(),
        first
    );
    fs::set_permissions(&first, fs::Permissions::from_mode(0o644)).unwrap();
    assert_eq!(
        faber_cli::lift::discover_in("wenyan", &dirs).unwrap(),
        second
    );
    assert!(faber_cli::lift::discover_in("../wenyan", &dirs).is_err());
    assert!(faber_cli::lift::discover_in("missing", &dirs).is_err());
}

#[cfg(unix)]
#[test]
fn lifter_rejects_malformed_section_envelopes() {
    use std::os::unix::fs::PermissionsExt;
    use std::process::Stdio;
    let dir = tempfile::tempdir().unwrap();
    let plugin = dir.path().join("lifter");
    for document in [
        "+++ faber\nmain {}\n+++ faber\nmain {}\n",
        "+++ faber\nmain {}\n+++ sexp hir\n(hir)\n",
        "+++ faber\n",
        "+++ faber\nmain {}\n+++ unknown\n",
    ] {
        fs::write(&plugin, format!("#!/bin/sh\ncat <<'END'\n{document}END\n")).unwrap();
        fs::set_permissions(&plugin, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(
            faber_cli::lift::lift_source(&plugin, Stdio::null()).is_err(),
            "{document}"
        );
    }
}
