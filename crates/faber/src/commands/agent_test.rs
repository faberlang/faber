use super::AgentArgs;
use clap::Parser;

#[derive(Parser)]
struct Fixture {
    #[command(flatten)]
    agent: AgentArgs,
}

#[test]
fn hosted_flag_is_opt_in_and_preserves_agent_arguments() {
    let hosted = Fixture::try_parse_from([
        "agent", "--hosted", "--root", ".", "--model", "fixture", "prompt",
    ])
    .unwrap();
    assert!(hosted.agent.hosted);
    assert_eq!(hosted.agent.argv, ["--model", "fixture", "prompt"]);
    let legacy = Fixture::try_parse_from(["agent", "prompt"]).unwrap();
    assert!(!legacy.agent.hosted);
}
