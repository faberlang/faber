use super::*;
use crate::history::{HistoryBudget, HistorySession};
use radix_mcp::{Server, ServerConfig};

#[test]
fn history_lookup_scripted_submission_enforces_capabilities() -> Result<(), String> {
    let session = HistorySession::new(HistoryBudget {
        max_payload_bytes: 20_000,
        max_references: 100,
    });
    let message = |role, text: &str| Content::Message {
        role,
        origin: "fixture".into(),
        body: text.as_bytes().to_vec(),
    };
    let mut view = session.view();
    let system = view.append(message(Role::System, "secret-system"))?;
    let a = view.append(message(Role::User, "needle-one"))?;
    let call = view.append(Content::AssistantCall {
        origin: "provider".into(),
        call_id: "x".into(),
        name: "tool".into(),
        arguments: b"needle-call".to_vec(),
    })?;
    let result = view.append(Content::ToolResult {
        origin: "tool".into(),
        call_id: "x".into(),
        body: b"needle-secret-result".to_vec(),
    })?;
    let b = view.append(message(Role::User, "needle-two"))?;
    let mut sibling = view.fork_prefix(view.len())?;
    let foreign = sibling.append(message(Role::User, "needle-foreign"))?;
    view.replace_range(1..4, message(Role::User, "summary"))?;
    view.replace_range(1..2, message(Role::User, "nested"))?;
    let view = Arc::new(Mutex::new(view));
    let host = CliDispatch::new(Server::new(ServerConfig::default()));
    let inventory = host.tools_list();
    assert!(!host.registry().contains("history_lookup"));
    let grants = register_history_lookup(&host, Arc::clone(&view), HashSet::new())?;
    assert!(host.registry().contains("history_lookup"));
    assert!(
        !host
            .registry()
            .get("history_lookup")
            .ok_or("missing tool")?
            .inherit_to_child()
    );
    let parent = host.clone();
    let (sender, receiver) = std::sync::mpsc::channel();
    host.tasks()
        .spawn_detached("history_child", false, move |control| {
            let child = parent.fork_child(
                false,
                None,
                control,
                Arc::new(Mutex::new(String::new())),
                Arc::new(Mutex::new(String::new())),
            );
            sender
                .send(child.registry().contains("history_lookup"))
                .map_err(|error| error.to_string())?;
            Ok(String::new())
        })?;
    assert!(
        !receiver
            .recv_timeout(std::time::Duration::from_secs(2))
            .map_err(|error| error.to_string())?
    );
    let other = CliDispatch::new(Server::new(ServerConfig::default()));
    assert_eq!(other.tools_list(), inventory);
    let script = json!({"calls":[{"id":"read", "name":"history_lookup", "arguments":{"action":"read","reference":a.raw()}},{"id":"search","name":"history_lookup","arguments":{"action":"search","query":"needle","limit":2}}]});
    let answer: Value = serde_json::from_str(
        &host
            .answer_tasks_submit(&script.to_string())
            .map_err(|e| format!("{e:?}"))?,
    )
    .map_err(|e| e.to_string())?;
    let results = answer["results"].as_array().ok_or("results")?;
    let read: Value = serde_json::from_str(results[0]["output"].as_str().ok_or("read")?)
        .map_err(|e| e.to_string())?;
    assert_eq!(read["body"], json!(b"needle-one"));
    let first: Value = serde_json::from_str(results[1]["output"].as_str().ok_or("search")?)
        .map_err(|e| e.to_string())?;
    assert_eq!(first["references"], json!([a.raw(), call.raw()]));
    let token = first["cursor"].as_u64().ok_or("cursor")?;
    let page: Value = serde_json::from_str(&host.call_tool(
        "history_lookup",
        &json!({"action":"continue","cursor":token,"limit":2}),
    ))
    .map_err(|e| e.to_string())?;
    assert_eq!(page["references"], json!([b.raw()]));
    assert!(
        host.call_tool(
            "history_lookup",
            &json!({"action":"continue","cursor":token})
        )
        .starts_with("error:")
    );
    for id in [
        system.raw(),
        result.raw(),
        foreign.raw(),
        u32::from(b'r') << 24 | 0x00fffffe,
    ] {
        assert!(
            host.call_tool("history_lookup", &json!({"action":"read","reference":id}))
                .starts_with("error:")
        );
    }
    assert!(
        host.call_tool(
            "history_lookup",
            &json!({"action":"search","query":"secret-system"})
        )
        .contains("[]")
    );
    assert!(
        host.call_tool(
            "history_lookup",
            &json!({"action":"search","query":"needle","limit":21})
        )
        .starts_with("error:")
    );
    let again: Value = serde_json::from_str(&host.call_tool(
        "history_lookup",
        &json!({"action":"search","query":"needle","limit":1}),
    ))
    .map_err(|e| e.to_string())?;
    let stale = again["cursor"].as_u64().ok_or("cursor")?;
    view.lock()
        .map_err(|e| e.to_string())?
        .append(message(Role::User, "later"))?;
    assert!(
        host.call_tool(
            "history_lookup",
            &json!({"action":"continue","cursor":stale})
        )
        .starts_with("error:")
    );
    let authorized = CliDispatch::new(Server::new(ServerConfig::default()));
    register_history_lookup(&authorized, Arc::clone(&view), HashSet::from([result]))?;
    let permitted = authorized.call_tool(
        "history_lookup",
        &json!({"action":"read","reference":result.raw()}),
    );
    assert!(!permitted.starts_with("error:"));
    let tool_message = view
        .lock()
        .map_err(|e| e.to_string())?
        .append(message(Role::Tool, "tool-only-secret"))?;
    assert!(
        host.call_tool(
            "history_lookup",
            &json!({"action":"read","reference":tool_message.raw(),"grant":true})
        )
        .starts_with("error:")
    );
    assert!(
        host.call_tool(
            "history_lookup",
            &json!({"action":"search","query":"tool-only-secret"})
        )
        .contains("[]")
    );
    let page_before_grant: Value = serde_json::from_str(&host.call_tool(
        "history_lookup",
        &json!({"action":"search","query":"needle","limit":1}),
    ))
    .map_err(|e| e.to_string())?;
    let before_grant = page_before_grant["cursor"].as_u64().ok_or("cursor")?;
    grants.grant(tool_message);
    grants.grant(result);
    assert!(
        host.call_tool(
            "history_lookup",
            &json!({"action":"continue","cursor":before_grant})
        )
        .starts_with("error:")
    );
    assert!(
        !host
            .call_tool(
                "history_lookup",
                &json!({"action":"read","reference":tool_message.raw()})
            )
            .starts_with("error:")
    );
    assert!(
        !host
            .call_tool(
                "history_lookup",
                &json!({"action":"read","reference":result.raw()})
            )
            .starts_with("error:")
    );
    let page_before_revoke: Value = serde_json::from_str(&host.call_tool(
        "history_lookup",
        &json!({"action":"search","query":"needle","limit":1}),
    ))
    .map_err(|e| e.to_string())?;
    let before_revoke = page_before_revoke["cursor"].as_u64().ok_or("cursor")?;
    grants.revoke(tool_message);
    grants.revoke(result);
    assert!(
        host.call_tool(
            "history_lookup",
            &json!({"action":"continue","cursor":before_revoke})
        )
        .starts_with("error:")
    );
    assert!(
        host.call_tool(
            "history_lookup",
            &json!({"action":"read","reference":tool_message.raw()})
        )
        .starts_with("error:")
    );
    assert!(
        host.call_tool(
            "history_lookup",
            &json!({"action":"read","reference":result.raw()})
        )
        .starts_with("error:")
    );
    grants.grant(foreign);
    assert!(
        host.call_tool(
            "history_lookup",
            &json!({"action":"read","reference":foreign.raw()})
        )
        .starts_with("error:")
    );
    assert!(register_history_lookup(&host, Arc::clone(&view), HashSet::new()).is_err());
    let lease_session = HistorySession::new(HistoryBudget {
        max_payload_bytes: 1_000,
        max_references: 5,
    });
    let mut lease_view = lease_session.view();
    lease_view.append(message(Role::User, "match-one"))?;
    lease_view.append(message(Role::User, "match-two"))?;
    let lease_view = Arc::new(Mutex::new(lease_view));
    let lease_host = CliDispatch::new(Server::new(ServerConfig::default()));
    register_history_lookup(&lease_host, Arc::clone(&lease_view), HashSet::new())?;
    let cursor_page: Value = serde_json::from_str(&lease_host.call_tool(
        "history_lookup",
        &json!({"action":"search","query":"match","limit":1}),
    ))
    .map_err(|e| e.to_string())?;
    let lease_cursor = cursor_page["cursor"].as_u64().ok_or("cursor")?;
    *lease_view.lock().map_err(|e| e.to_string())? = lease_session.view();
    assert_eq!(lease_session.stats().references, 0);
    assert!(
        lease_host
            .call_tool(
                "history_lookup",
                &json!({"action":"continue","cursor":lease_cursor})
            )
            .starts_with("error:")
    );
    let bounded = HistorySession::new(HistoryBudget {
        max_payload_bytes: 100_000,
        max_references: 1_100,
    });
    let mut many = bounded.view();
    let early = many.append(message(Role::User, "early"))?;
    for _ in 0..MAX_VISITS {
        many.append(message(Role::User, "x"))?;
    }
    let bounded_host = CliDispatch::new(Server::new(ServerConfig::default()));
    register_history_lookup(&bounded_host, Arc::new(Mutex::new(many)), HashSet::new())?;
    assert!(
        !bounded_host
            .call_tool(
                "history_lookup",
                &json!({"action":"read","reference":early.raw()})
            )
            .starts_with("error:")
    );
    assert!(
        bounded_host
            .call_tool("history_lookup", &json!({"action":"search","query":"x"}))
            .contains("traversal limit")
    );
    let mut large = bounded.view();
    let big = large.append(message(Role::User, &"x".repeat(MAX_ENTRY_BYTES + 1)))?;
    for _ in 0..33 {
        large.append(message(Role::User, &"y".repeat(2_048)))?;
    }
    let large_host = CliDispatch::new(Server::new(ServerConfig::default()));
    register_history_lookup(&large_host, Arc::new(Mutex::new(large)), HashSet::new())?;
    assert!(
        large_host
            .call_tool(
                "history_lookup",
                &json!({"action":"read","reference":big.raw()})
            )
            .contains("entry byte limit")
    );
    assert!(
        large_host
            .call_tool("history_lookup", &json!({"action":"search","query":"y"}))
            .contains("scan byte limit")
    );
    Ok(())
}
