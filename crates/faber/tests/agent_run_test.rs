//! Drive the same kernel through the regular CLI from a session key and a disk file.
#![cfg(all(feature = "agent", feature = "run"))]

use faber_cli::agent::{AgentOptions, prepare};
use serde_json::{Value, json};

#[test]
fn private_draft_and_workspace_file_use_the_cpu_device_path() {
    let workspace = tempfile::tempdir().unwrap();
    let session = prepare(AgentOptions {
        roots: vec![workspace.path().to_owned()],
        ..AgentOptions::default()
    })
    .unwrap();
    session.register_run_tool(env!("CARGO_BIN_EXE_faber-bare").into());
    let host = session.dispatch();
    let source = include_str!("../../../corpus/device/c2-device-smoke/src/main.fab");
    let stored = host.call_tool("memory_put", &json!({"key": "probe", "value": source}));
    assert_eq!(
        serde_json::from_str::<Value>(&stored).unwrap()["bytes"],
        source.len()
    );
    for target in ["key", "path"] {
        let mut args = json!({"device":"cpu", "threads":1});
        if target == "key" {
            args["key"] = json!("probe");
        } else {
            std::fs::write(workspace.path().join("probe.fab"), source).unwrap();
            args["path"] = json!("probe.fab");
        }
        let raw = host.call_tool("faber_run", &args);
        let result: Value = serde_json::from_str(&raw).unwrap_or_else(|err| panic!("{err}: {raw}"));
        assert_eq!(result["success"], true, "{raw}");
        assert_eq!(result["exit_code"], 0);
        assert_eq!(result["stdout"], "salve\n[1.0, 64.0]\n");
        assert!(
            result["stderr"].as_str().unwrap().contains("kernels: cpu"),
            "{raw}"
        );
        if target == "key" {
            assert_eq!(workspace.path().read_dir().unwrap().count(), 0);
        }
    }
}
