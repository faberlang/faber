//! A reduced Faber binary must report and refuse unavailable external HIR routes consistently.
#![cfg(all(unix, feature = "run", not(feature = "hir-fhir")))]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

#[test]
fn unavailable_hir_routes_are_listed_but_refused_before_input_or_output_checks() {
    use faber_cli::exit_status::UNAVAILABLE;

    let dir = tempfile::tempdir().unwrap();
    let command = || {
        let mut command = Command::new(env!("CARGO_BIN_EXE_faber-bare"));
        command
            .current_dir(dir.path())
            .env("HOME", dir.path())
            .env("PATH", dir.path());
        command
    };
    let source = dir.path().join("existing.fab");
    let output = dir.path().join("artifact");
    let invoked = dir.path().join("invoked");
    fs::write(&source, "not valid Faber").unwrap();
    fs::write(&output, "previous artifact").unwrap();

    for (target, schema, package, diagnostic) in [
        (
            "lean-single",
            radix_mir::sexp::SCHEMA_VERSION,
            false,
            "external hir tier preparation is unavailable",
        ),
        (
            "lean-package",
            radix_mir::sexp::serde_codec::ARENA_SCHEMA_VERSION,
            true,
            "external package tier preparation is unavailable",
        ),
    ] {
        let hir_schema = radix_hir_fhir::SCHEMA_VERSION;
        let script = format!(
            r#"#!/bin/sh
if [ "$1" = capabilities ]; then
    printf '%s\n' '{{"protocol_version":1,"target":"{target}","supports_package":true,"supports_build":true,"supports_run":true,"output_extension":"fab","input_tiers":[{{"tier":"mir","schema_version":{schema}}},{{"tier":"hir","schema_version":{hir_schema}}}]}}'
else
    printf 'invoked\n' > invoked
    printf 'partial artifact\n'
fi
"#
        );
        let executable = dir.path().join(format!("faber-emit-{target}"));
        fs::write(&executable, script).unwrap();
        fs::set_permissions(executable, fs::Permissions::from_mode(0o755)).unwrap();

        let listing = command().arg("targets").output().unwrap();
        assert_eq!(listing.status.code(), Some(0));
        let table = String::from_utf8(listing.stdout).unwrap();
        let row = table
            .lines()
            .find(|row| row.starts_with(&format!("{target} ")))
            .expect("unavailable plugin must stay visible");
        assert!(
            row.starts_with(&format!(
                "{target} available=no check=no build=no run=no package=no "
            )),
            "{row}"
        );
        assert!(row.contains("declares_build=yes declares_run=yes declares_package=yes"));

        for action in ["emit", "build"] {
            let mut cmd = command();
            cmd.args([action, "--target", target]);
            if package {
                cmd.arg("--package");
            }
            if action == "build" {
                // The single-input build destination aliases the input. Unavailable
                // preparation must be refused before the build inspects this collision.
                cmd.arg("--out-dir").arg(dir.path());
            } else {
                cmd.arg("-o").arg(&output);
            }
            let result = cmd.arg(&source).output().unwrap();
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert_eq!(
                result.status.code(),
                Some(UNAVAILABLE),
                "{target} {action}: {stderr}"
            );
            assert!(stderr.contains(diagnostic), "{target} {action}: {stderr}");
            assert!(result.stdout.is_empty());
            assert!(!invoked.exists());
            assert_eq!(fs::read(&output).unwrap(), b"previous artifact");
            assert_eq!(fs::read(&source).unwrap(), b"not valid Faber");
        }
    }
}
