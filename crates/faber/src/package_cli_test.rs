use super::*;

#[test]
fn check_package_validates_mounted_cli_commands_without_emitting() {
    let dir = test_temp_dir("check-cli-mount");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ command "run"
fn run() args args {
  print "running"
}
"#,
    )
    .expect("write jobs");

    let diagnostics = check_with_faber_seams(&Config::default(), &dir);

    assert!(
        !diagnostics.iter().any(Diagnostic::is_error),
        "expected package check success, got {:?}",
        diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn compile_package_rejects_mounted_local_binding_collision_with_root_global() {
    let dir = test_temp_dir("cli-mount-root-global-collision");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ option verbose long "verbose" type bool global
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ command "run"
@ option verbose long "local-verbose"
fn run() {}
"#,
    )
    .expect("write jobs");

    let result = compile_with_faber_seams(&Config::default(), &dir);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "local_option_global_collision")
    }));
}

#[test]
fn compile_package_rejects_named_import_mount_targets() {
    let dir = test_temp_dir("cli-mount-named");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" set_config as jobs

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        "@ command \"run\"\nfn set_config() {}",
    )
    .expect("write jobs");

    let result = compile_with_faber_seams(&Config::default(), &dir);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "mount_requires_wildcard_alias")
            && diagnostic_has_arg(diag, "alias", "jobs")
    }));
}

#[test]
fn check_package_accepts_let_module_binding_mount_target() {
    let dir = test_temp_dir("cli-mount-let-binding");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" let jobs

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ command "run"
fn run() args args {
  print "running"
}
"#,
    )
    .expect("write jobs");

    let diagnostics = check_with_faber_seams(&Config::default(), &dir);

    assert!(
        !diagnostics.iter().any(Diagnostic::is_error),
        "expected let-bound module import to mount, got {:?}",
        diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn check_package_accepts_inferred_module_binding_mount_target() {
    // The canonical re-emitter writes a module binding whose name matches the
    // path-derived default as a bare import; the mount must accept that form too.
    let dir = test_temp_dir("cli-mount-inferred-binding");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs"

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ command "run"
fn run() args args {
  print "running"
}
"#,
    )
    .expect("write jobs");

    let diagnostics = check_with_faber_seams(&Config::default(), &dir);

    assert!(
        !diagnostics.iter().any(Diagnostic::is_error),
        "expected inferred module import to mount, got {:?}",
        diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn compile_package_rejects_mounted_global_options() {
    let dir = test_temp_dir("cli-mount-global");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        "@ command \"run\"\n@ option verbose long \"verbose\" global\nfn run() {}",
    )
    .expect("write jobs");

    let result = compile_with_faber_seams(&Config::default(), &dir);
    assert!(result.output.is_none());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diagnostic_has_id(diag, DiagnosticId::GlobalOptionPlacement))
    );
}

#[test]
fn compile_package_rejects_mounted_command_path_collisions() {
    let dir = test_temp_dir("cli-mount-collision");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}

@ command "jobs/run"
fn root_run() {}
"#,
    )
    .expect("write entry");
    fs::write(dir.join("jobs.fab"), "@ command \"run\"\nfn run() {}").expect("write jobs");

    let result = compile_with_faber_seams(&Config::default(), &dir);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "duplicate_command_path")
            && diagnostic_has_arg(diag, "path", "jobs/run")
    }));
}

#[test]
fn compile_package_rejects_mounted_alias_collisions() {
    let dir = test_temp_dir("cli-mount-alias-collision");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ command "one"
@ alias "same"
fn one() {}

@ command "two"
@ alias "same"
fn two() {}
"#,
    )
    .expect("write jobs");

    let result = compile_with_faber_seams(&Config::default(), &dir);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "duplicate_command_alias")
            && diagnostic_has_arg(diag, "alias", "jobs/same")
    }));
}

#[test]
fn compile_package_rejects_import_cycles() {
    let dir = test_temp_dir("import-cycle");
    fs::write(
        dir.join("main.fab"),
        "import from \"./jobs\" * as jobs\nmain {}",
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        "import from \"./main\" * as main\nfn run() {}",
    )
    .expect("write jobs");

    let result = compile_with_faber_seams(&Config::default(), &dir);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "package_import_cycle")
    }));
}
