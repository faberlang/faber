use crate::{
    CliDispatch, CliToolConfig, SubagentConfig, TaskControl, register_run_tool,
    register_subagent_tool,
};
use radix_mcp::{Server, ServerConfig, WorkspaceRoots};
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Arc;

fn dispatch(root: &Path, cli: &Path, read_only: bool) -> CliDispatch {
    let d = CliDispatch::with_options(Server::new(ServerConfig::default()), read_only);
    let mut config = CliToolConfig::new(cli.into(), WorkspaceRoots::new([root]).unwrap());
    config.scrub_env_var("HOME");
    register_run_tool(&d, config);
    d
}
fn result(d: &CliDispatch, tool: &str, args: Value) -> Value {
    let text = d.call_tool(tool, &args);
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{tool}: {e} {text}"))
}

#[test]
fn child_inherits_execution_only_when_permitted_and_releases_the_registry() {
    let dir = tempfile::tempdir().unwrap();
    let parent = dispatch(dir.path(), Path::new("unused"), false);
    let child = parent.fork_child(
        false,
        None,
        TaskControl::new(),
        Arc::default(),
        Arc::default(),
    );
    assert!(child.registry().contains("faber_run"));
    let restricted = parent.fork_child(
        true,
        None,
        TaskControl::new(),
        Arc::default(),
        Arc::default(),
    );
    assert!(!restricted.registry().contains("faber_run"));
    register_subagent_tool(&parent, SubagentConfig::new(Arc::new(|_| 0)));
    let weak = Arc::downgrade(parent.registry());
    drop(parent);
    assert!(
        weak.upgrade().is_none(),
        "discarded agents must release their registries"
    );
}

#[test]
fn workspace_execution_fails_closed() {
    let dir = tempfile::tempdir().unwrap();
    let ro = dispatch(dir.path(), Path::new("unused"), true);
    assert!(!ro.tools_list().to_string().contains("\"faber_run\""));
    assert!(ro.call_tool("faber_run", &json!({})).contains("read-only"));
    let d = dispatch(dir.path(), Path::new("unused"), false);
    let schema = d
        .registry()
        .get("faber_run")
        .unwrap()
        .definition()
        .input_schema;
    assert_eq!(schema["required"], json!(["path"]));
    assert!(schema["properties"].get("key").is_none());
    assert_eq!(schema["additionalProperties"], false);
    for args in [
        json!({}),
        json!({"key":"k"}),
        json!({"path":""}),
        json!({"path":null}),
        json!({"path":"   "}),
        json!({"key":"k","path":"."}),
        json!({"path":".","cpu_threads":0}),
        json!({"path":".","device_partitions":0}),
        json!({"path":".","threads":1}),
        json!({"path":".","device":"unknown"}),
        json!({"path":".","program_args":[42]}),
        json!({"path":".."}),
    ] {
        let err = d.call_tool("faber_run", &args);
        assert!(
            err.starts_with("error:") && !err.contains("launch Faber"),
            "{err}"
        );
    }
}

#[cfg(unix)]
#[test]
fn cli_receives_workspace_path_device_options_and_literal_arguments() {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let exe = dir.path().join("fixture");
    fs::write(
        &exe,
        r#"#!/bin/sh
set -eu
test "$1" = run
test -z "${HOME+x}"
shift
case "$1" in
--device)
  test "$2" = metal
  test "$(cat "$3")" = 'main {}'
  test "$4" = --
  test "$5" = '--device'
  test "$6" = 'two words'
  printf '%s' "$3"
  printf 'diagnostic' >&2
  exit 65 ;;
--threads)
  test "$2" = 2
  test "$3" = --partitions
  test "$4" = 1
  test -f "$5"
  cat "$5" ;;
*) exit 64 ;;
esac
"#,
    )
    .unwrap();
    fs::set_permissions(&exe, fs::Permissions::from_mode(0o700)).unwrap();
    let d = dispatch(dir.path(), &exe, false);
    fs::write(dir.path().join("example.fab"), "main {}").unwrap();
    let report = result(
        &d,
        "faber_run",
        json!({"path":"example.fab","device":"metal","program_args":["--device","two words"]}),
    );
    assert_eq!(report["exit_code"], 65, "{report}");
    assert_eq!(report["success"], false);
    assert_eq!(report["timed_out"], false);
    assert_eq!(report["stderr"], "diagnostic");
    let executed = Path::new(report["stdout"].as_str().unwrap());
    assert_eq!(
        executed,
        dir.path().join("example.fab").canonicalize().unwrap()
    );
    assert_eq!(fs::read_to_string(executed).unwrap(), "main {}");
    fs::write(dir.path().join("disk.fab"), "disk").unwrap();
    let disk = result(
        &d,
        "faber_run",
        json!({"path":"disk.fab","cpu_threads":2,"device_partitions":1}),
    );
    assert_eq!(disk["success"], true, "{disk}");
    assert_eq!(disk["stdout"], "disk");
}
