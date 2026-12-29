//! Session-local UTF-8 scratch space. Keys are opaque and never become paths.
//! A run holds an immutable snapshot while later calls can replace the same key.

use crate::{AgentTool, CliDispatch, ToolCtx};
use radix_mcp::protocol::{ToolAnnotations, ToolDefinition};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

const MAX_KEYS: usize = 256;
const MAX_KEY_BYTES: usize = 256;
const MAX_BYTES: usize = 4 * 1024 * 1024;

/// Empty on creation, including when forking a child dispatch.
#[derive(Clone, Default)]
pub struct SessionMemory(Arc<Mutex<BTreeMap<String, Arc<str>>>>);

impl SessionMemory {
    pub(crate) fn get(&self, key: &str) -> Result<Arc<str>, String> {
        self.0
            .lock()
            .map_err(|_| "memory unavailable")?
            .get(key)
            .cloned()
            .ok_or_else(|| format!("unknown memory key '{key}'"))
    }
    fn put(&self, key: &str, value: &str) -> Result<(), String> {
        let mut entries = self.0.lock().map_err(|_| "memory unavailable")?;
        if entries.len() >= MAX_KEYS && !entries.contains_key(key) {
            return Err(format!("memory holds at most {MAX_KEYS} keys"));
        }
        let used: usize = entries
            .iter()
            .filter(|(k, _)| k.as_str() != key)
            .map(|(_, v)| v.len())
            .sum();
        if value.len() > MAX_BYTES - used {
            return Err(format!("session memory exceeds {MAX_BYTES} bytes"));
        }
        entries.insert(key.to_owned(), Arc::from(value));
        Ok(())
    }
}

pub(crate) fn key(args: &Value) -> Result<&str, String> {
    args.get("key")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty() && s.len() <= MAX_KEY_BYTES)
        .ok_or_else(|| format!("key must be nonblank text of at most {MAX_KEY_BYTES} bytes"))
}

/// Register scratch operations on this dispatch. Plugin objects carry no session state.
pub fn register_memory_tools(dispatch: &CliDispatch) {
    for op in [
        Operation::Put,
        Operation::Get,
        Operation::List,
        Operation::Delete,
    ] {
        dispatch.register_tool(Arc::new(op));
    }
}
enum Operation {
    Put,
    Get,
    List,
    Delete,
}
impl AgentTool for Operation {
    fn definition(&self) -> ToolDefinition {
        let (name, description, read_only) = match self {
            Self::Put => (
                "memory_put",
                "Save or replace UTF-8 text under a private session key without writing a file (256 keys, 4 MiB total). To run a complete Faber program, call faber_run with that key in a later batch.",
                false,
            ),
            Self::Get => (
                "memory_get",
                "Retrieve the exact text stored under a private session key.",
                true,
            ),
            Self::List => (
                "memory_list",
                "List the keys and byte sizes in this session's memory.",
                true,
            ),
            Self::Delete => (
                "memory_delete",
                "Remove one key from this session's memory.",
                false,
            ),
        };
        let key =
            json!({"type":"string","description":"Opaque session-local key (1–256 UTF-8 bytes)"});
        let input_schema = match self {
            Self::Put => {
                json!({"type":"object","properties":{"key":key,"value":{"type":"string"}},"required":["key","value"]})
            }
            Self::List => json!({"type":"object","properties":{},"required":[]}),
            Self::Get | Self::Delete => {
                json!({"type":"object","properties":{"key":key},"required":["key"]})
            }
        };
        let annotations = if read_only {
            ToolAnnotations::read_only(name)
        } else {
            ToolAnnotations {
                title: Some(name.into()),
                read_only_hint: Some(false),
                destructive_hint: Some(true),
                idempotent_hint: Some(true),
                open_world_hint: Some(false),
            }
        };
        ToolDefinition {
            name: name.into(),
            description: description.into(),
            input_schema,
            annotations,
        }
    }
    fn call(&self, ctx: &ToolCtx, args: &Value) -> Result<String, String> {
        let memory = &ctx.memory;
        match self {
            Self::Get => Ok(memory.get(key(args)?)?.to_string()),
            Self::Put => {
                let key = key(args)?;
                let value = args
                    .get("value")
                    .and_then(Value::as_str)
                    .ok_or("value must be a string")?;
                memory.put(key, value)?;
                Ok(json!({"key":key,"bytes":value.len()}).to_string())
            }
            Self::List => {
                let entries = memory.0.lock().map_err(|_| "memory unavailable")?;
                let keys: Vec<_> = entries
                    .iter()
                    .map(|(k, v)| json!({"key":k,"bytes":v.len()}))
                    .collect();
                Ok(json!({"keys":keys}).to_string())
            }
            Self::Delete => {
                let key = key(args)?;
                let removed = memory
                    .0
                    .lock()
                    .map_err(|_| "memory unavailable")?
                    .remove(key)
                    .is_some();
                Ok(json!({"key":key,"deleted":removed}).to_string())
            }
        }
    }
}
