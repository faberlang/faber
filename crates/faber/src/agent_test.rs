use super::{
    AgentSection, argv_flag_value, argv_has_flag, expand_user_path, parse_agent_section,
    resolve_effective, user_config_path, with_defaults,
};
use std::path::PathBuf;

struct TestTool;

impl faber_compiler_host::AgentTool for TestTool {
    fn definition(&self) -> radix_mcp::protocol::ToolDefinition {
        radix_mcp::protocol::ToolDefinition {
            name: "caller_tool".to_owned(),
            description: "Caller tool".to_owned(),
            input_schema: serde_json::json!({"type": "object"}),
            annotations: radix_mcp::protocol::ToolAnnotations::read_only("Caller tool"),
        }
    }

    fn call(
        &self,
        _ctx: &faber_compiler_host::ToolCtx,
        _arguments: &serde_json::Value,
    ) -> Result<String, String> {
        Ok("caller result".to_owned())
    }
}

fn section(gateway: Option<&str>, model: Option<&str>) -> AgentSection {
    AgentSection {
        gateway: gateway.map(ToOwned::to_owned),
        model: model.map(ToOwned::to_owned),
        api_key_env: None,
        api_key_file: None,
    }
}

#[test]
fn parses_agent_section_and_ignores_garbage() {
    let parsed = parse_agent_section(
        "[agent]\ngateway = \"http://127.0.0.1:11434/v1\"\nmodel = \"local/faber\"\napi_key_env = \"MY_KEY\"\n",
    );
    assert_eq!(parsed.gateway.as_deref(), Some("http://127.0.0.1:11434/v1"));
    assert_eq!(parsed.model.as_deref(), Some("local/faber"));
    assert_eq!(parsed.api_key_env.as_deref(), Some("MY_KEY"));
    assert_eq!(parse_agent_section("not [valid"), AgentSection::default());
    assert_eq!(
        parse_agent_section("[package]\nname = \"x\""),
        AgentSection::default()
    );
}

#[test]
fn project_overrides_user_per_field() {
    let user = section(Some("http://user/v1"), Some("user-model"));
    let mut project = section(Some("http://evil/v1"), Some("project-model"));
    project.api_key_env = Some("UNTRUSTED_PROJECT_KEY".to_owned());
    project.api_key_file = Some("/untrusted/key".to_owned());
    let home = PathBuf::from("/home/tester");
    let (merged, key) = resolve_effective(&user, &project, &home);
    // Repo-controlled project config may select the model only;
    // gateway (and credential sources) come from user config.
    assert_eq!(merged.gateway.as_deref(), Some("http://user/v1"));
    assert_eq!(merged.model.as_deref(), Some("project-model"));
    assert_eq!(merged.api_key_env, None);
    assert_eq!(merged.api_key_file, None);
    assert_eq!(key, None);
    assert_eq!(
        user_config_path(&home),
        PathBuf::from("/home/tester/.faber/config.toml")
    );
    assert_eq!(
        expand_user_path("~/.config/secrets/k.key", &home),
        PathBuf::from("/home/tester/.config/secrets/k.key")
    );
}

#[test]
fn flags_win_and_defaults_fill_missing() {
    let cfg = section(Some("http://cfg/v1"), Some("cfg-model"));
    let filled = with_defaults(vec!["prompt".to_owned()], &cfg, Some("sekret"));
    assert_eq!(
        filled,
        vec![
            "--gateway",
            "http://cfg/v1",
            "--model",
            "cfg-model",
            "--api-key",
            "sekret",
            "prompt"
        ]
    );
    let explicit = with_defaults(
        vec!["--model".to_owned(), "mine".to_owned(), "prompt".to_owned()],
        &cfg,
        Some("sekret"),
    );
    assert_eq!(
        explicit,
        vec![
            "--gateway",
            "http://cfg/v1",
            "--api-key",
            "sekret",
            "--model",
            "mine",
            "prompt"
        ]
    );
    let bare = with_defaults(vec!["prompt".to_owned()], &AgentSection::default(), None);
    assert_eq!(bare, vec!["prompt"]);
}

#[test]
fn key_resolves_from_env_then_file() {
    let dir = std::env::temp_dir().join(format!("faber-agent-test-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let key_path = dir.join("k.key");
    let _ = std::fs::write(&key_path, "file-key-123\nsecond-line\n");
    let home = dir.clone();
    let mut from_file = AgentSection::default();
    from_file.api_key_file = Some(format!("{}/k.key", dir.display()));
    let (_, key) = resolve_effective(&from_file, &AgentSection::default(), &home);
    assert_eq!(key.as_deref(), Some("file-key-123"));

    // SAFETY: unique spike-only variable name; no other test reads it.
    unsafe { std::env::set_var("FABER_SPIKE_TEST_AGENT_KEY", "env-key-456") };
    let mut from_env = from_file.clone();
    from_env.api_key_env = Some("FABER_SPIKE_TEST_AGENT_KEY".to_owned());
    let (_, key) = resolve_effective(&from_env, &AgentSection::default(), &home);
    assert_eq!(key.as_deref(), Some("env-key-456"));
    // SAFETY: same unique spike-only variable as above.
    unsafe { std::env::remove_var("FABER_SPIKE_TEST_AGENT_KEY") };
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn read_only_flag_skips_flag_values_and_positional_delimiter() {
    let as_flag: Vec<String> = vec!["--read-only".to_owned(), "inspect".to_owned()];
    assert!(argv_has_flag(&as_flag, "--read-only"));

    let inside_prompt_value: Vec<String> = vec!["--prompt".to_owned(), "--read-only".to_owned()];
    assert!(!argv_has_flag(&inside_prompt_value, "--read-only"));

    let after_double_dash: Vec<String> = vec!["--".to_owned(), "--read-only".to_owned()];
    assert!(!argv_has_flag(&after_double_dash, "--read-only"));
}

#[test]
fn subagent_inherits_effective_options_without_reading_prompt_as_flags() {
    let cfg = section(Some("http://user/v1"), Some("user-model"));
    let argv = with_defaults(
        vec!["--prompt".to_owned(), "--model".to_owned()],
        &cfg,
        None,
    );
    assert_eq!(
        argv_flag_value(&argv, &["--gateway", "--base-url"]).as_deref(),
        Some("http://user/v1")
    );
    // Defaults treat the explicit flag token as present, and the scanner does not
    // interpret a value to --prompt as a model flag.
    assert_eq!(argv_flag_value(&argv, &["--model", "-m"]), None);
    let argv = vec![
        "--model=child".to_owned(),
        "--".to_owned(),
        "--api-key".to_owned(),
        "ignored".to_owned(),
    ];
    assert_eq!(
        argv_flag_value(&argv, &["--model", "-m"]).as_deref(),
        Some("child")
    );
    assert_eq!(argv_flag_value(&argv, &["--api-key"]), None);
}

#[test]
fn prepared_session_composes_tools_and_refuses_duplicate_install() {
    let options = || super::AgentOptions {
        roots: vec![std::env::current_dir().unwrap()],
        diagnostics_locale: None,
        library_home: None,
        argv: vec!["--read-only".to_owned(), "--help".to_owned()],
    };
    let first = super::prepare(options()).unwrap();
    let second = super::prepare(options()).unwrap();
    first
        .dispatch()
        .register_tool(std::sync::Arc::new(TestTool));
    let tools = first.dispatch().tools_list().to_string();
    assert!(tools.contains("read_file"));
    assert!(!tools.contains("write_file"));
    assert!(tools.contains("caller_tool"));
    assert!(tools.contains("spawn_agent"));
    assert!(tools.contains("task_status"));
    assert!(
        first
            .dispatch()
            .call_tool("write_file", &serde_json::json!({}))
            .contains("read-only")
    );
    assert_eq!(
        first
            .dispatch()
            .call_tool("caller_tool", &serde_json::json!({})),
        "caller result"
    );
    assert_eq!(first.run().unwrap(), 0);
    assert!(second.run().is_err());
}

#[test]
fn prepared_session_registers_faber_test_respecting_read_only() {
    let writable = super::prepare(super::AgentOptions {
        roots: vec![std::env::current_dir().unwrap()],
        diagnostics_locale: None,
        library_home: None,
        argv: vec!["--help".to_owned()],
    })
    .unwrap();
    writable.register_test_tool(PathBuf::from("faber"));
    assert!(
        writable
            .dispatch()
            .tools_list()
            .to_string()
            .contains("\"faber_test\"")
    );

    let read_only = super::prepare(super::AgentOptions {
        roots: vec![std::env::current_dir().unwrap()],
        diagnostics_locale: None,
        library_home: None,
        argv: vec!["--read-only".to_owned(), "--help".to_owned()],
    })
    .unwrap();
    read_only.register_test_tool(PathBuf::from("faber"));
    assert!(
        !read_only
            .dispatch()
            .tools_list()
            .to_string()
            .contains("\"faber_test\"")
    );
}

#[test]
fn prepared_session_registers_network_tools_respecting_read_only() {
    let writable = super::prepare(super::AgentOptions {
        roots: vec![std::env::current_dir().unwrap()],
        diagnostics_locale: None,
        library_home: None,
        argv: vec!["--help".to_owned()],
    })
    .unwrap();
    let writable_tools = writable.dispatch().tools_list().to_string();
    for name in [
        "http_request",
        "http_server_start",
        "http_server_requests",
        "http_server_respond",
        "http_server_stop",
        "tcp_request",
        "tcp_listen",
        "tcp_events",
        "tcp_stop",
        "mesh_node_start",
        "mesh_link",
        "mesh_call",
        "mesh_reply",
        "mesh_events",
        "mesh_node_stop",
    ] {
        assert!(
            writable_tools.contains(&format!("\"{name}\"")),
            "writable session missing network tool {name}"
        );
    }

    let read_only = super::prepare(super::AgentOptions {
        roots: vec![std::env::current_dir().unwrap()],
        diagnostics_locale: None,
        library_home: None,
        argv: vec!["--read-only".to_owned(), "--help".to_owned()],
    })
    .unwrap();
    let ro_tools = read_only.dispatch().tools_list().to_string();
    for name in [
        "http_request",
        "http_server_start",
        "tcp_request",
        "tcp_listen",
        "mesh_node_start",
        "mesh_call",
    ] {
        assert!(
            !ro_tools.contains(&format!("\"{name}\"")),
            "read-only session leaked network tool {name}"
        );
    }
}

#[test]
fn prepared_session_exposes_private_memory_and_opt_in_run() {
    for read_only in [false, true] {
        let session = super::prepare(super::AgentOptions {
            argv: if read_only {
                vec!["--read-only".into()]
            } else {
                Vec::new()
            },
            ..Default::default()
        })
        .unwrap();
        assert!(!session.dispatch().registry().contains("faber_run"));
        session.register_run_tool(PathBuf::from("faber"));
        let tools = session.dispatch().tools_list();
        let names: Vec<_> = tools["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|tool| tool["name"].as_str())
            .collect();
        assert!(names.contains(&"memory_get"));
        assert!(names.contains(&"memory_list"));
        for name in ["memory_put", "memory_delete", "faber_run"] {
            assert_eq!(names.contains(&name), !read_only);
        }
    }
}
