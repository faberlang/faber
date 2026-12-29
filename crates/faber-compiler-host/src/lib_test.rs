use super::{CliDispatch, TOOLS_LIST_ROUTE, is_cli_route, route_for_tool, routes};
use radix_mcp::{Server, ServerConfig};
use serde_json::json;

fn dispatch() -> CliDispatch {
    CliDispatch::new(Server::new(ServerConfig::default()))
}

#[test]
fn routes_are_derived_from_tool_definitions() {
    let all = routes();
    assert!(all.contains(&"faber:compiler/check_source".to_owned()));
    assert!(all.contains(&"faber:compiler/explain".to_owned()));
    assert!(all.contains(&TOOLS_LIST_ROUTE.to_owned()));
    assert_eq!(all.len(), Server::tool_definitions().len() + 1);
    assert_eq!(
        route_for_tool("faber_corpus_search"),
        "faber:compiler/corpus_search"
    );
    assert!(is_cli_route("faber:compiler/check_source"));
    assert!(!is_cli_route("faber:compiler/nope"));
    assert!(!is_cli_route("faber:process/captura"));
}

#[test]
fn call_tool_unwraps_structured_diagnostics() {
    let host = dispatch();
    let reply = host.call_tool(
        "faber_check_source",
        &json!({ "source": "main { let signed x ← \"nope\" }" }),
    );
    assert!(reply.contains("\"diagnostics\""), "reply: {reply}");
    assert!(!reply.starts_with("error:"), "reply: {reply}");
}

#[test]
fn unknown_tool_is_error_text_not_panic() {
    let host = dispatch();
    let reply = host.call_tool("faber_nope", &json!({}));
    assert!(
        reply.starts_with("error: unknown MCP tool 'faber_nope'"),
        "reply: {reply}"
    );
}

#[test]
fn tools_list_carries_route_fields() {
    let host = dispatch();
    let listed = host.tools_list();
    let tools = listed.get("tools").and_then(|tools| tools.as_array());
    assert!(tools.is_some_and(|tools| {
        tools.iter().any(|tool| {
            tool.get("route").and_then(|route| route.as_str())
                == Some("faber:compiler/check_source")
        })
    }));
}
