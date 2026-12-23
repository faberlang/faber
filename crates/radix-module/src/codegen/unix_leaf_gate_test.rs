//! End-to-end diagnostic identity tests for AF_UNIX (`norma:net/unix`) and
//! advisory file locking (`norma:fs/lock`) leaf-gate refusals and CLIF admission.

use crate::codegen::{HostEnvironment, Target};
use crate::diagnostics::{Diagnostic, DiagnosticId};
use crate::driver::Config;

const LEAF_ISSUE: &str = "leaf_unsupported_on_target_not_yet";

struct LibraryHomeGuard(Option<std::path::PathBuf>);

impl Drop for LibraryHomeGuard {
    fn drop(&mut self) {
        let _ = crate::import_resolve::library_home_test_support::set_thread_library_home(self.0.take());
    }
}

fn compile_with_host(target: Target, host: HostEnvironment, source: &str) -> crate::CompileResult {
    let home = crate::import_resolve::in_tree_library_home().expect("<repo>/native exists in the tree");
    let _guard = LibraryHomeGuard(crate::import_resolve::library_home_test_support::set_thread_library_home(Some(
        home,
    )));
    let dir = crate::test_support::test_temp_dir("unix-leaf-gate");
    let path = dir.path().join("main.fab");
    std::fs::write(&path, source).expect("write source");
    crate::Compiler::new(
        Config::default()
            .with_target(target)
            .with_host_environment(host)
            .with_dev_locale_root(),
    )
    .compile(&path)
}

fn assert_refusal_identity(
    result: &crate::CompileResult,
    expected_leaf: &str,
    expected_route: &str,
    expected_target: &str,
    expected_host: Option<&str>,
) {
    let errors: Vec<&Diagnostic> = result
        .diagnostics
        .iter()
        .filter(|diag| diag.is_error())
        .collect();
    assert_eq!(
        errors.len(),
        1,
        "expected a single refusal diagnostic, got {:?}",
        crate::test_support::diagnostic_facts(&result.diagnostics)
    );
    let diag = errors[0];
    assert_eq!(
        diag.diagnostic_id,
        Some(DiagnosticId::CodegenUnsupportedNotYet),
        "expected CodegenUnsupportedNotYet (E1765), got {:?}",
        crate::test_support::diagnostic_facts(&result.diagnostics)
    );
    assert_eq!(diag.diagnostic_id.map(DiagnosticId::code), Some("E1765"));
    for (name, value) in [
        ("issue", LEAF_ISSUE),
        ("leaf", expected_leaf),
        ("route", expected_route),
        ("target", expected_target),
    ] {
        assert!(
            crate::test_support::diagnostic_arg_eq(diag, name, value),
            "missing arg {name}={value} in {:?}",
            diag.args
        );
    }
    if let Some(host) = expected_host {
        assert!(
            crate::test_support::diagnostic_arg_eq(diag, "host", host),
            "missing arg host={host} in {:?}",
            diag.args
        );
    }
}

const UNIX_LISTEN_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
import from "norma:net/unix"

main {
    let unix.Listener s ← unix.listen_unix("/tmp/test.sock")
    s.close()
}
"#;

const UNIX_CONNECT_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
import from "norma:net/unix"

main {
    let unix.Socket c ← unix.connect_unix("/tmp/test.sock")
    c.close()
}
"#;

const FLOCK_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
import from "norma:fs/lock"

main {
    let signed g ← lock.acquire("/tmp/test.lock", false, 0)
    lock.release(g)
}
"#;

#[test]
fn non_unix_host_refusal_carries_e1765_and_non_unix_host_arg() {
    for (route, leaf) in [
        ("caelum:ausculta_unix", "tcp"),
        ("caelum:necte_unix", "tcp"),
        ("seratura:acquire", "fs"),
        ("seratura:release", "fs"),
    ] {
        for target in [Target::MirClif, Target::HirRust] {
            let err = radix_codegen_shared::reject_unsupported_leaf_for_platform(
                &[route.to_owned()],
                target,
                HostEnvironment::Process,
                false,
            )
            .expect_err("non-Unix host must refuse Unix-only routes");
            let diag = Diagnostic::codegen_error(&err.message).with_args(err.args);
            assert_eq!(diag.diagnostic_id, Some(DiagnosticId::CodegenUnsupportedNotYet));
            assert_eq!(diag.diagnostic_id.map(DiagnosticId::code), Some("E1765"));
            for (name, value) in [
                ("issue", LEAF_ISSUE),
                ("leaf", leaf),
                ("route", route),
                ("target", target.as_str()),
                ("host", "non-unix"),
            ] {
                assert!(
                    crate::test_support::diagnostic_arg_eq(&diag, name, value),
                    "missing arg {name}={value} in {:?}",
                    diag.args
                );
            }
        }
    }
}

#[cfg(all(unix, feature = "hir-faber"))]
#[test]
fn behavior_unix_socket_and_flock_case_analyzes_cleanly() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/unix-socket-and-flock/request-receipt-and-serialized-writers/main.fab");
    let source = std::fs::read_to_string(&root).unwrap_or_else(|err| panic!("read {}: {err}", root.display()));
    let result = compile_with_host(Target::HirFaber, HostEnvironment::Process, &source);
    assert!(
        result.success(),
        "behavior case must parse and typecheck cleanly: {:?}",
        result.diagnostics
    );
}
