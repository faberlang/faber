use crate::{
    CliDispatch, CliToolConfig, SubagentConfig, TaskControl, register_memory_tools,
    register_run_tool, register_subagent_tool,
};
use radix_mcp::{Server, ServerConfig, WorkspaceRoots};
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Arc;

fn dispatch(root: &Path, cli: &Path, read_only: bool) -> CliDispatch {
    let d = CliDispatch::with_options(Server::new(ServerConfig::default()), read_only);
    register_memory_tools(&d);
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
fn private_keys_preserve_exact_values_and_do_not_touch_workspace() {
    let dir = tempfile::tempdir().unwrap();
    let parent = dispatch(dir.path(), Path::new("unused"), false);
    let key = json!({"key":"draft.fab"});
    let text = "  αβ\n";
    assert_eq!(
        result(
            &parent,
            "memory_put",
            json!({"key":"draft.fab","value":text})
        )["bytes"],
        text.len()
    );
    assert_eq!(parent.call_tool("memory_get", &key), text);
    let child = parent.fork_child(
        false,
        None,
        TaskControl::new(),
        Arc::default(),
        Arc::default(),
    );
    assert_eq!(result(&child, "memory_list", json!({}))["keys"], json!([]));
    assert!(
        child
            .call_tool("faber_run", &key)
            .contains("unknown memory key")
    );
    result(
        &child,
        "memory_put",
        json!({"key":"draft.fab","value":"child"}),
    );
    assert_eq!(child.call_tool("memory_get", &key), "child");
    assert_eq!(parent.call_tool("memory_get", &key), text);
    let rejected = parent.call_tool(
        "memory_put",
        &json!({"key":"draft.fab","value":"x".repeat(4*1024*1024+1)}),
    );
    assert!(rejected.contains("exceeds"));
    assert_eq!(parent.call_tool("memory_get", &key), text);
    result(
        &parent,
        "memory_put",
        json!({"key":"draft.fab","value":"new"}),
    );
    assert_eq!(
        result(&parent, "memory_list", json!({}))["keys"],
        json!([{"key":"draft.fab","bytes":3}])
    );
    assert_eq!(
        result(&parent, "memory_delete", key.clone())["deleted"],
        true
    );
    assert!(
        parent
            .call_tool("memory_get", &key)
            .contains("unknown memory key")
    );
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
    register_subagent_tool(&parent, SubagentConfig::new(Arc::new(|_| 0)));
    let weak = Arc::downgrade(parent.registry());
    drop(parent);
    assert!(
        weak.upgrade().is_none(),
        "discarded agents must release their drafts"
    );
}

#[test]
fn run_and_memory_mutations_fail_closed() {
    let dir = tempfile::tempdir().unwrap();
    let ro = dispatch(dir.path(), Path::new("unused"), true);
    for name in ["memory_put", "memory_delete", "faber_run"] {
        assert!(!ro.tools_list().to_string().contains(&format!("\"{name}\"")));
        assert!(ro.call_tool(name, &json!({})).contains("read-only"));
    }
    let d = dispatch(dir.path(), Path::new("unused"), false);
    for args in [
        json!({}),
        json!({"key":"k","path":"."}),
        json!({"path":".","threads":0}),
        json!({"path":".","device":"unknown"}),
        json!({"path":".","args":[42]}),
        json!({"path":".."}),
    ] {
        let err = d.call_tool("faber_run", &args);
        assert!(
            err.starts_with("error:") && !err.contains("launch Faber"),
            "{err}"
        );
    }
    assert!(
        d.call_tool("memory_put", &json!({"key":" ","value":"x"}))
            .starts_with("error:")
    );
}

#[cfg(unix)]
#[test]
fn cli_receives_snapshot_device_options_and_literal_arguments() {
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
  test "$3" = --no-ir-cache
  test "$(cat "$4")" = 'main {}'
  test "$5" = --
  test "$6" = '--device'
  test "$7" = 'two words'
  printf '%s' "$4"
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
    result(
        &d,
        "memory_put",
        json!({"key":"../opaque","value":"main {}"}),
    );
    let report = result(
        &d,
        "faber_run",
        json!({"key":"../opaque","device":"metal","args":["--device","two words"]}),
    );
    assert_eq!(report["exit_code"], 65, "{report}");
    assert_eq!(report["success"], false);
    assert_eq!(report["timed_out"], false);
    assert_eq!(report["stderr"], "diagnostic");
    let staged = Path::new(report["stdout"].as_str().unwrap());
    assert!(staged.is_absolute() && !staged.exists());
    assert_eq!(
        d.call_tool("memory_get", &json!({"key":"../opaque"})),
        "main {}"
    );
    fs::write(dir.path().join("disk.fab"), "disk").unwrap();
    let disk = result(
        &d,
        "faber_run",
        json!({"path":"disk.fab","threads":2,"partitions":1}),
    );
    assert_eq!(disk["success"], true, "{disk}");
    assert_eq!(disk["stdout"], "disk");
}
