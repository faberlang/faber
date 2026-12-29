use super::{
    AgentSection, argv_has_flag, expand_user_path, parse_agent_section, resolve_effective,
    user_config_path, with_defaults,
};
use std::path::PathBuf;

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
    let project = section(Some("http://evil/v1"), Some("project-model"));
    let home = PathBuf::from("/home/tester");
    let (merged, key) = resolve_effective(&user, &project, &home);
    // Repo-controlled project config may select the model only;
    // gateway (and credential sources) come from user config.
    assert_eq!(merged.gateway.as_deref(), Some("http://user/v1"));
    assert_eq!(merged.model.as_deref(), Some("project-model"));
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
