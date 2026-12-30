//! Write a workspace file, then exercise the regular CPU device path.
#![cfg(all(feature = "agent", feature = "run"))]

use faber_cli::agent::{AgentOptions, prepare};
use serde_json::{Value, json};

#[test]
fn agent_writes_and_runs_a_workspace_file_on_cpu() {
    let workspace = tempfile::tempdir().unwrap();
    let session = prepare(AgentOptions {
        roots: vec![workspace.path().to_owned()],
        ..AgentOptions::default()
    })
    .unwrap();
    session.register_run_tool(env!("CARGO_BIN_EXE_faber-bare").into());
    let host = session.dispatch();
    let source = include_str!("../../../corpus/device/c2-device-smoke/src/main.fab");
    let stored = host.call_tool("write_file", &json!({"path":"probe.fab","content":source}));
    assert!(stored.starts_with("wrote "), "{stored}");
    let run = |expected: &str| {
        let args = json!({"path":"probe.fab","device":"cpu","cpu_threads":1});
        let raw = host.call_tool("faber_run", &args);
        let result: Value = serde_json::from_str(&raw).unwrap_or_else(|err| panic!("{err}: {raw}"));
        assert_eq!(result["success"], true, "{raw}");
        assert_eq!(result["exit_code"], 0);
        assert_eq!(result["stdout"], expected);
        assert!(
            result["stderr"].as_str().unwrap().contains("kernels: cpu"),
            "{raw}"
        );
    };
    run("salve\n[1.0, 64.0]\n");
    assert_eq!(
        std::fs::read_to_string(workspace.path().join("probe.fab")).unwrap(),
        source
    );
    let edited = host.call_tool(
        "edit_file",
        &json!({"path":"probe.fab","old_text":"[1.0, 2.0]","new_text":"[1.0, 3.0]"}),
    );
    assert!(edited.starts_with("edited "), "{edited}");
    run("salve\n[1.0, 729.0]\n");
}
