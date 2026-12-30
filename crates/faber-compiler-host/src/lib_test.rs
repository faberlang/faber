use super::{
    AgentTool, CliDispatch, INBOX_DRAIN_ROUTE, INBOX_WAIT_ROUTE, TASKS_SUBMIT_ROUTE,
    TOOLS_CALL_ROUTE, TOOLS_LIST_ROUTE, ToolCtx, is_cli_route, route_for_tool, routes,
};
use radix_mcp::protocol::{ToolAnnotations, ToolDefinition};
use radix_mcp::{Server, ServerConfig};
use serde_json::{Value, json};
use std::sync::Arc;

struct EchoTool {
    name: &'static str,
    read_only: bool,
}

impl AgentTool for EchoTool {
    fn definition(&self) -> ToolDefinition {
        let annotations = if self.read_only {
            ToolAnnotations::read_only("Echo")
        } else {
            ToolAnnotations {
                title: Some("Echo".to_owned()),
                read_only_hint: Some(false),
                destructive_hint: Some(true),
                idempotent_hint: None,
                open_world_hint: Some(true),
            }
        };
        ToolDefinition {
            name: self.name.to_owned(),
            description: "Spike echo tool".to_owned(),
            input_schema: json!({ "type": "object", "properties": { "text": { "type": "string" } } }),
            annotations,
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let text = arguments
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default();
        Ok(format!("echo:{text}"))
    }
}

struct PanicTool;

impl AgentTool for PanicTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "panic_spike".to_owned(),
            description: "Spike panicking tool".to_owned(),
            input_schema: json!({ "type": "object" }),
            annotations: ToolAnnotations::read_only("Panic"),
        }
    }

    fn call(&self, _ctx: &ToolCtx, _arguments: &Value) -> Result<String, String> {
        panic!("spike panic");
        #[allow(unreachable_code)]
        Err("unreachable".to_owned())
    }
}

fn dispatch() -> CliDispatch {
    CliDispatch::new(Server::new(ServerConfig::default()))
}

#[test]
fn child_finishing_without_observing_cancellation_preserves_its_result() {
    let parent = dispatch();
    let (start, ready) = std::sync::mpsc::channel();
    let (release, finish) = std::sync::mpsc::channel();
    let finish = std::sync::Mutex::new(finish);
    let timeout = std::time::Duration::from_secs(2);
    crate::register_subagent_tool(
        &parent,
        crate::SubagentConfig::new(Arc::new(move |_| {
            start.send(()).unwrap();
            finish.lock().unwrap().recv_timeout(timeout).unwrap();
            0
        })),
    );
    let receipt: Value = serde_json::from_str(
        &parent.call_tool("spawn_agent", &json!({"task_instructions":"finish"})),
    )
    .unwrap();
    let id = receipt["task_id"].as_str().unwrap();
    ready.recv_timeout(timeout).unwrap();
    assert_eq!(
        parent.tasks().cancel_task(id).unwrap()["status"],
        "cancelling"
    );
    release.send(()).unwrap();
    assert!(parent.tasks().wait_for_idle(timeout));
    assert_eq!(
        parent.tasks().status_json(Some(id)).unwrap()["status"],
        "completed"
    );
}

#[test]
fn routes_are_derived_from_tool_definitions() {
    let all = routes();
    assert!(all.contains(&"faber:compiler/check_source".to_owned()));
    assert!(all.contains(&"faber:compiler/explain".to_owned()));
    assert!(all.contains(&TOOLS_LIST_ROUTE.to_owned()));
    assert!(all.contains(&TOOLS_CALL_ROUTE.to_owned()));
    assert!(all.contains(&TASKS_SUBMIT_ROUTE.to_owned()));
    assert!(all.contains(&INBOX_DRAIN_ROUTE.to_owned()));
    assert!(all.contains(&INBOX_WAIT_ROUTE.to_owned()));
    assert_eq!(all.len(), Server::tool_definitions().len() + 5);
    assert_eq!(
        route_for_tool("faber_corpus_search"),
        "faber:compiler/corpus_search"
    );
    assert!(is_cli_route("faber:compiler/check_source"));
    assert!(is_cli_route(TOOLS_CALL_ROUTE));
    assert!(is_cli_route(TASKS_SUBMIT_ROUTE));
    assert!(is_cli_route(INBOX_DRAIN_ROUTE));
    assert!(is_cli_route(INBOX_WAIT_ROUTE));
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
fn registered_plugin_dispatches_lists_and_routes() {
    let host = dispatch();
    host.register_tool(Arc::new(EchoTool {
        name: "echo_spike",
        read_only: true,
    }));
    assert_eq!(
        host.call_tool("echo_spike", &json!({ "text": "hi" })),
        "echo:hi"
    );
    assert!(
        host.routes()
            .contains(&"faber:compiler/echo_spike".to_owned())
    );
    let listed = host.tools_list();
    let tools = listed.get("tools").and_then(|tools| tools.as_array());
    assert!(tools.is_some_and(|tools| {
        tools.iter().any(|tool| {
            tool.get("route").and_then(|route| route.as_str()) == Some("faber:compiler/echo_spike")
        })
    }));
}

#[test]
fn read_only_host_refuses_writable_plugin() {
    let host = CliDispatch::with_options(Server::new(ServerConfig::default()), true);
    host.register_tool(Arc::new(EchoTool {
        name: "write_spike",
        read_only: false,
    }));
    host.register_tool(Arc::new(EchoTool {
        name: "echo_spike",
        read_only: true,
    }));
    let refused = host.call_tool("write_spike", &json!({ "text": "x" }));
    assert!(
        refused.starts_with("error: tool 'write_spike' is not available in read-only mode"),
        "reply: {refused}"
    );
    assert_eq!(
        host.call_tool("echo_spike", &json!({ "text": "x" })),
        "echo:x"
    );
    let listed = host.tools_list();
    let names: Vec<&str> = listed["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    assert!(names.contains(&"echo_spike"));
    assert!(!names.contains(&"write_spike"));
}

#[test]
fn tools_call_route_dispatches_plugins_and_compiler_tools() {
    let host = dispatch();
    host.register_tool(Arc::new(EchoTool {
        name: "echo_spike",
        read_only: true,
    }));
    // Duplicate registration is ignored so tools_list stays deduplicated.
    host.register_tool(Arc::new(EchoTool {
        name: "echo_spike",
        read_only: false,
    }));
    let count = host
        .tools_list()
        .get("tools")
        .and_then(|tools| tools.as_array())
        .map(|tools| {
            tools
                .iter()
                .filter(|tool| tool.get("name").and_then(|n| n.as_str()) == Some("echo_spike"))
                .count()
        })
        .unwrap_or(0);
    assert_eq!(count, 1);

    let plugin_reply = host
        .answer_tools_call(r#"{"name":"echo_spike","arguments":{"text":"via-call"}}"#)
        .expect("plugin call");
    assert_eq!(plugin_reply, "echo:via-call");

    let compiler_reply = host
        .answer_tools_call(
            r#"{"name":"faber_check_source","arguments":{"source":"main { let signed x ← 1 }"}}"#,
        )
        .expect("compiler call");
    assert!(
        compiler_reply.contains("\"diagnostics\""),
        "reply: {compiler_reply}"
    );

    let bad_args = host
        .answer_tools_call(r#"{"name":"echo_spike","arguments":[1,2]}"#)
        .expect("bad args become tool error");
    assert!(bad_args.starts_with("error:"), "reply: {bad_args}");
}

#[test]
fn forked_child_refuses_filtered_compiler_tools_and_respects_task_allowlist() {
    let parent = dispatch();
    parent.register_tool(Arc::new(EchoTool {
        name: "read_file",
        read_only: true,
    }));
    let allow = vec!["read_file".to_owned(), "task_status".to_owned()];
    let child = parent.fork_child(
        true,
        Some(&allow),
        crate::TaskControl::new(),
        Arc::new(std::sync::Mutex::new(String::new())),
        Arc::new(std::sync::Mutex::new(String::new())),
    );
    crate::tasks::register_task_tools_filtered(&child, Some(&allow));

    let owner = parent.tasks().agent_id().unwrap();
    assert_ne!(owner, child.tasks().agent_id().unwrap());
    let parent_job = parent
        .tasks()
        .spawn_detached("probe", false, |_| Ok("done".into()))
        .unwrap();
    let reply = child.call_tool("task_status", &json!({"task_id": parent_job.to_string()}));
    assert!(
        reply.contains("unknown task"),
        "child read parent task: {reply}"
    );

    // Only the exact allowlisted tools are visible in tools_list.
    let listed = child.tools_list();
    let names: Vec<&str> = listed["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    assert_eq!(names, vec!["read_file", "task_status"]);

    // Excluded compiler tool cannot execute by direct name either.
    let refused = child.call_tool(
        "faber_check_source",
        &json!({ "source": "main { let signed x ← 1 }" }),
    );
    assert!(
        refused.contains("not available in this session"),
        "reply: {refused}"
    );
}

#[test]
fn panicking_plugin_degrades_and_worker_survives() {
    let host = dispatch();
    host.register_tool(Arc::new(PanicTool));
    assert_eq!(
        host.call_tool("panic_spike", &json!({})),
        "error: tool panicked"
    );
    let reply = host.call_tool(
        "faber_check_source",
        &json!({ "source": "main { let signed x ← 1 }" }),
    );
    assert!(reply.contains("\"diagnostics\""), "reply: {reply}");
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

pub(crate) fn assert_task_status_submissions_keep_listings_as_summaries() {
    for _ in 0..2 {
        let dispatch = dispatch();
        crate::register_task_tools(&dispatch);
        for _ in 0..20 {
            let calls = json!({"calls": [
                {"id": "one", "name": "task_status", "arguments": {}},
                {"id": "two", "name": "task_status", "arguments": {}}
            ]});
            let response: Value =
                serde_json::from_str(&dispatch.answer_tasks_submit(&calls.to_string()).unwrap())
                    .unwrap();
            for result in response["results"].as_array().unwrap() {
                let listing: Value =
                    serde_json::from_str(result["output"].as_str().unwrap()).unwrap();
                for task in listing["tasks"].as_array().unwrap() {
                    assert!(task.get("output").is_none());
                }
            }
        }
        let listing = dispatch.tasks().status_json(None).unwrap();
        assert_eq!(listing["tasks"].as_array().unwrap().len(), 40);
        let first = listing["tasks"][0]["task_id"].as_str().unwrap();
        let result = dispatch.tasks().status_json(Some(first)).unwrap();
        assert!(result["output"].as_str().unwrap().len() < 32_000);
    }
}
