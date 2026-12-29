//! Spike proof: install `CliDispatch`, enter the generated agent.
//!
//! Run with: `cargo run -p faber-compiler-host --example agent_spike`
//! (regenerate `target/generated-agent/agent.rs` first if stale:
//! `faber emit -t rust --library native/agent`).

use faber_compiler_host::CliDispatch;
use radix_mcp::{Server, ServerConfig};
use serde_json::json;

fn main() {
    let dispatch = CliDispatch::new(Server::new(ServerConfig::default()));
    let reply = dispatch.call_tool(
        "faber_check_source",
        &json!({ "source": "main { let signed x ← \"nope\" }" }),
    );
    let excerpt: String = reply.chars().take(160).collect();
    println!("check_source reply excerpt: {excerpt}");

    if let Err(err) = dispatch.install() {
        eprintln!("install failed: {err}");
        std::process::exit(1);
    }
    let mut argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.is_empty() {
        argv.push("--help".to_owned());
    }
    let code = faber::r#gen::block_on(faber_gen_agent::run_from_argv(argv));
    println!("agent --help exit code: {code}");
    std::process::exit(i32::try_from(code).unwrap_or(1));
}
