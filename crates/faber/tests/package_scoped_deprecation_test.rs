#![cfg(feature = "mir-clif")]

use radix::module::diagnostics::DiagnosticId;
use std::fs;
use std::path::Path;
use std::process::{Command, Output};

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

fn package(dir: &Path, scope: &str, sibling: bool) {
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::write(dir.join("faber.toml"), "[package]\nname = \"scoped\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[build]\nkind = \"bin\"\n[locale]\nlocale = \"en\"\n").unwrap();
    let annotation = if scope.is_empty() {
        String::new()
    } else {
        format!("@ faber {scope}(deprecated)\n")
    };
    let sibling = if sibling {
        "@ public\nfn sibling() → signed { return old_fn() }\n"
    } else {
        ""
    };
    fs::write(
        dir.join("src/main.fab"),
        format!(
            r#"+++ toml
locale = "en"
+++ faber
@ public
@ faber deprecated "use v2"
fn old_fn() → signed {{ return 1 }}
{annotation}fn caller() → signed {{ return old_fn() }}
{sibling}
main {{ print caller() }}
"#
        ),
    )
    .unwrap();
}

fn run(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(args)
        .arg(dir)
        .output()
        .unwrap()
}

fn count(output: &Output, severity: &str) -> usize {
    let header = format!("{severity}[{}]", DiagnosticId::DeprecatedApiUse.code());
    String::from_utf8_lossy(&output.stderr)
        .matches(&header)
        .count()
}

#[test]
fn package_levels_control_check_build_and_run() {
    for (scope, severity, success) in [
        ("allow", None, true),
        ("", Some("info"), true),
        ("deny", Some("error"), false),
    ] {
        let dir = TempDir::new("scoped-deprecation", scope);
        package(&dir, scope, false);
        for args in [
            &["check", "--no-diagnostics"][..],
            &["build", "--target", "clif", "--no-diagnostics"],
            &["run", "--target", "clif-jit", "--no-diagnostics"],
        ] {
            let output = run(&dir, args);
            assert_eq!(output.status.success(), success, "{args:?}: {:?}", output);
            for level in ["info", "warning", "error"] {
                assert_eq!(
                    count(&output, level),
                    usize::from(severity == Some(level)),
                    "{args:?}: {:?}",
                    output
                );
            }
            if args[0] == "run" && !success {
                assert!(output.stdout.is_empty());
            }
        }
        let output = run(&dir, &["run", "--no-diagnostics"]);
        assert_eq!(output.status.success(), success, "{output:?}");
        if success {
            assert!(!output.stdout.is_empty());
        } else {
            assert!(output.stdout.is_empty());
            assert_eq!(count(&output, "error"), 1);
        }
    }
}

#[test]
fn global_policy_and_sibling_scopes() {
    let dir = TempDir::new("scoped-deprecation", "sibling");
    package(&dir, "allow", true);
    for args in [
        &["check", "--no-diagnostics"][..],
        &["build", "--target", "clif", "--no-diagnostics"],
        &["run", "--target", "clif-jit", "--no-diagnostics"],
    ] {
        let output = run(&dir, args);
        assert!(output.status.success(), "{output:?}");
        assert_eq!(count(&output, "info"), 1, "{output:?}");
    }
    package(&dir, "", false);
    let output = run(
        &dir,
        &[
            "run",
            "--target",
            "clif-jit",
            "--allow",
            "deprecated",
            "--no-diagnostics",
        ],
    );
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        count(&output, "info") + count(&output, "warning") + count(&output, "error"),
        0
    );
    let output = run(
        &dir,
        &[
            "run",
            "--target",
            "clif-jit",
            "--warn",
            "deprecated",
            "--no-diagnostics",
        ],
    );
    assert!(output.status.success(), "{output:?}");
    assert_eq!(count(&output, "warning"), 1);
    package(&dir, "warn", true);
    let output = run(
        &dir,
        &[
            "run",
            "--target",
            "clif-jit",
            "--allow",
            "deprecated",
            "--no-diagnostics",
        ],
    );
    assert!(output.status.success(), "{output:?}");
    assert_eq!(count(&output, "warning"), 1);
    assert_eq!(count(&output, "info"), 0);
    package(&dir, "", false);
    let manifest = dir.join("faber.toml");
    let mut text = fs::read_to_string(&manifest).unwrap();
    text.push_str("\n[diagnostics]\ndeprecated = \"allow\"\n");
    fs::write(&manifest, text).unwrap();
    let output = run(&dir, &["run", "--target", "clif-jit", "--no-diagnostics"]);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        count(&output, "info") + count(&output, "warning") + count(&output, "error"),
        0
    );
    let output = run(
        &dir,
        &[
            "run",
            "--target",
            "clif-jit",
            "--warn",
            "deprecated",
            "--no-diagnostics",
        ],
    );
    assert!(output.status.success(), "{output:?}");
    assert_eq!(count(&output, "warning"), 1);
}
