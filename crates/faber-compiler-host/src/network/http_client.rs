//! Outbound HTTP/HTTPS client tool (`http_request`) backed by `faber-leaf`.

use super::{
    NetworkManager, network_annotations, optional_str, optional_u64, parse_headers_object,
    require_str, truncate_utf8_preview,
};
use crate::{AgentTool, CliDispatch, ToolCtx};
use faber_leaf::{Arg, Reply};
use radix_mcp::protocol::ToolDefinition;
use serde_json::{Map, Value, json};
use std::sync::Arc;

const MIN_TIMEOUT_MS: u64 = 100;
const MAX_TIMEOUT_MS: u64 = 120_000;

pub(super) fn register(dispatch: &CliDispatch, manager: Arc<NetworkManager>) {
    dispatch.register_tool(Arc::new(HttpRequestTool { manager }));
}

struct AgentHandleGuard {
    id: i64,
}

impl Drop for AgentHandleGuard {
    fn drop(&mut self) {
        drop(faber_leaf::serve("http:stop", &[Arg::Int(self.id)]));
    }
}

struct HttpRequestTool {
    manager: Arc<NetworkManager>,
}

impl AgentTool for HttpRequestTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "http_request".to_owned(),
            description: "Send an outbound HTTP or HTTPS request and return status, headers, and response body. Runs concurrently in parallel tool batches and supports detached=true / notify=false."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Target http:// or https:// URL"
                    },
                    "method": {
                        "type": "string",
                        "description": "HTTP method (default: GET)"
                    },
                    "headers": {
                        "type": "object",
                        "additionalProperties": { "type": "string" },
                        "description": "Optional request headers as string key-value pairs"
                    },
                    "body": {
                        "type": "string",
                        "description": "Optional UTF-8 request body"
                    },
                    "timeout_ms": {
                        "type": "integer",
                        "description": "Socket read/write timeout in milliseconds (default: 30000, range: 100..=120000)"
                    }
                },
                "required": ["url"]
            }),
            annotations: network_annotations("HTTP Request"),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let url = require_str(arguments, "url")?;
        validate_url(url)?;
        let raw_method = optional_str(arguments, "method")?.unwrap_or("GET").trim();
        let method = if raw_method.is_empty() {
            "GET".to_owned()
        } else {
            validate_method(raw_method)?
        };
        let headers = parse_headers_object(arguments.get("headers"))?;
        let body = optional_str(arguments, "body")?.unwrap_or_default();
        let timeout_ms = optional_u64(
            arguments,
            "timeout_ms",
            self.manager.config.http_timeout_ms,
            MIN_TIMEOUT_MS,
            MAX_TIMEOUT_MS,
        )?;
        let timeout_i64 = i64::try_from(timeout_ms).unwrap_or(30_000);

        let agent_reply = faber_leaf::serve("http:agent", &[Arg::Int(timeout_i64)])
            .ok_or_else(|| "http:agent leaf unavailable".to_owned())?
            .map_err(|err| err.to_string())?;
        let Reply::Int(agent_id) = agent_reply else {
            return Err("unexpected http:agent reply".to_owned());
        };
        let _guard = AgentHandleGuard { id: agent_id };

        let leaf_headers = Arg::Map(headers.into_iter().map(|(k, v)| (k, Arg::Str(v))).collect());
        let reply = faber_leaf::serve(
            "http:request",
            &[
                Arg::Int(agent_id),
                Arg::Str(method),
                Arg::Str(url.to_owned()),
                leaf_headers,
                Arg::Str(body.to_owned()),
            ],
        )
        .ok_or_else(|| "http:request leaf unavailable".to_owned())?
        .map_err(|err| err.to_string())?;

        format_response(&reply, self.manager.config.max_body_bytes)
    }
}

fn validate_url(url: &str) -> Result<(), String> {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err("url must start with 'http://' or 'https://'".to_owned());
    }
    if url.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err("url must not contain whitespace or control characters".to_owned());
    }
    Ok(())
}

fn validate_method(raw: &str) -> Result<String, String> {
    let upper = raw.to_ascii_uppercase();
    if upper.is_empty()
        || !upper
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err(format!("invalid HTTP method '{raw}'"));
    }
    Ok(upper)
}

fn format_response(reply: &Reply, max_body_bytes: usize) -> Result<String, String> {
    let Reply::Map(entries) = reply else {
        return Err("unexpected http:request reply shape".to_owned());
    };
    let mut status: i64 = 0;
    let mut headers_map = Map::new();
    let mut headers_list = Vec::new();
    let mut raw_body = String::new();

    for (key, value) in entries {
        match (key.as_str(), value) {
            ("status", Reply::Int(code)) => status = *code,
            ("body", Reply::Str(text)) => raw_body.clone_from(text),
            ("headers", Reply::List(rows)) => {
                for row in rows {
                    if let Reply::Map(fields) = row {
                        let name = fields.iter().find_map(|(k, v)| match (k.as_str(), v) {
                            ("name", Reply::Str(s)) => Some(s.clone()),
                            _ => None,
                        });
                        let val = fields.iter().find_map(|(k, v)| match (k.as_str(), v) {
                            ("value", Reply::Str(s)) => Some(s.clone()),
                            _ => None,
                        });
                        if let (Some(name), Some(val)) = (name, val) {
                            let lower = name.to_ascii_lowercase();
                            match headers_map.get_mut(&lower) {
                                Some(Value::String(existing)) => {
                                    existing.push_str(", ");
                                    existing.push_str(&val);
                                }
                                _ => {
                                    headers_map.insert(lower, Value::String(val.clone()));
                                }
                            }
                            headers_list.push(json!({ "name": name, "value": val }));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let total_body_bytes = raw_body.len();
    let (body, truncated) = truncate_utf8_preview(&raw_body, max_body_bytes);
    let payload = json!({
        "status": status,
        "headers": Value::Object(headers_map),
        "headers_list": headers_list,
        "body": body,
        "total_body_bytes": total_body_bytes,
        "truncated": truncated,
    });
    serde_json::to_string_pretty(&payload).map_err(|err| err.to_string())
}
