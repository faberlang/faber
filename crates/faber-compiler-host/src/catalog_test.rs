use super::*;
use crate::{AgentTool, CliDispatch, TaskControl, ToolCtx};
use radix_mcp::protocol::{ToolAnnotations, ToolDefinition};
use radix_mcp::{Server, ServerConfig};
use serde_json::json;

struct Fixture(&'static str, bool);
impl AgentTool for Fixture {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.0.into(),
            description: "catalog fixture".into(),
            input_schema: json!({"type":"object", "properties":{"value":{"type":"string"}}}),
            annotations: if self.1 {
                ToolAnnotations::read_only("fixture")
            } else {
                ToolAnnotations {
                    title: None,
                    read_only_hint: Some(false),
                    destructive_hint: None,
                    idempotent_hint: None,
                    open_world_hint: None,
                }
            },
        }
    }
    fn call(&self, _: &ToolCtx, _: &Value) -> Result<String, String> {
        Ok("fixture called".into())
    }
}

#[test]
fn catalog_shares_reclaims_and_respects_dispatch_visibility() {
    let host = CliDispatch::new(Server::new(ServerConfig::default()));
    host.register_tool(Arc::new(Fixture("catalog_read", true)));
    host.register_tool(Arc::new(Fixture("catalog_write", false)));
    let make_child = |read_only, allowed: Option<&[String]>| {
        host.fork_child(
            read_only,
            allowed,
            TaskControl::new(),
            Arc::new(Mutex::new(String::new())),
            Arc::new(Mutex::new(String::new())),
        )
    };
    let allow = vec!["catalog_read".to_string()];
    let a = make_child(false, Some(&allow));
    let b = make_child(false, Some(&allow));
    let old = a.catalog();
    assert!(Arc::ptr_eq(&old, &b.catalog()));
    assert!(Arc::ptr_eq(
        &old.model_tools_wire(true),
        &b.catalog().model_tools_wire(true)
    ));
    assert_eq!(
        serde_json::from_str::<Value>(&old.model_tools_wire(true)).unwrap(),
        json!([{
            "type": "function", "function": {"name": "catalog_read", "description": "catalog fixture", "parameters": {"type":"object", "properties":{"value":{"type":"string"}}}}
        }])
    );
    assert_eq!(&*old.model_tools_wire(false), "[]");
    assert!(Arc::ptr_eq(
        &old.model_tools_wire(false),
        &b.catalog().model_tools_wire(false)
    ));
    assert_eq!(old.value["tools"][0]["name"], "catalog_read");
    assert_eq!(
        a.call_tool("catalog_write", &json!({})),
        "error: unknown MCP tool 'catalog_write'"
    );
    assert_eq!(a.call_tool("catalog_read", &json!({})), "fixture called");
    let denied_allow = vec!["catalog_write".to_string()];
    let denied = make_child(false, Some(&denied_allow));
    assert!(!Arc::ptr_eq(&old, &denied.catalog()));
    assert_eq!(
        denied.call_tool("catalog_read", &json!({})),
        "error: unknown MCP tool 'catalog_read'"
    );
    let ro = make_child(true, None);
    assert!(!ro.catalog().wire.contains("catalog_write"));
    assert!(!Arc::ptr_eq(&old, &ro.catalog()));
    let ro_root = CliDispatch::with_options(Server::new(ServerConfig::default()), true);
    ro_root.register_tool(Arc::new(Fixture("catalog_write", false)));
    assert!(!ro_root.catalog().wire.contains("catalog_write"));
    assert_eq!(
        ro_root.call_tool("catalog_write", &json!({})),
        "error: tool 'catalog_write' is not available in read-only mode"
    );
    let before = host.catalog();
    host.register_tool(Arc::new(Fixture("catalog_read", true)));
    assert!(Arc::ptr_eq(&before, &host.catalog()));
    host.register_tool(Arc::new(Fixture("catalog_later", true)));
    let after = host.catalog();
    assert!(!before.wire.contains("catalog_later"));
    assert!(after.wire.contains("catalog_later"));
    assert_ne!(before.wire, after.wire);
    let model = after.model_tools_wire(true);
    let names: Vec<_> = serde_json::from_str::<Value>(&model)
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["function"]["name"].as_str().unwrap().to_owned())
        .collect();
    assert!(names.ends_with(&[
        "catalog_read".into(),
        "catalog_write".into(),
        "catalog_later".into()
    ]));
    assert!(
        !host
            .tool_catalog(true)
            .model_tools_wire(true)
            .contains("catalog_write")
    );
    let bytes = old.wire.len();
    let model_bytes = old.model_tools_wire(true).len();
    let weak = Arc::downgrade(&old);
    let key = Arc::clone(&old.wire);
    let owners: Vec<_> = (0..128).map(|_| make_child(false, Some(&allow))).collect();
    for owner in &owners {
        assert!(Arc::ptr_eq(&old, &owner.catalog()));
    }
    eprintln!(
        "catalog: 130 equivalent sessions retain one {bytes}-byte inventory wire and one {model_bytes}-byte model wire (versus {} and {} bytes without sharing)",
        bytes * 130,
        model_bytes * 130
    );
    drop(owners);
    drop(a);
    drop(b);
    drop(old);
    assert!(weak.upgrade().is_none());
    assert!(!cache().lock().unwrap().contains_key(&key));
}
