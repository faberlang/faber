//! Opt-in, session-bound lookup over a conversation and its retained originals.
use crate::history::{Content, ConversationView, HistoryRef, HistorySnapshot, HistoryStamp, Role};
use crate::{AgentTool, CliDispatch, ToolCtx};
use radix_mcp::protocol::{ToolAnnotations, ToolDefinition};
use serde_json::{Value, json};
use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Mutex};

const MAX_VISITS: usize = 1024;
const MAX_SCAN_BYTES: usize = 65_536;
const MAX_ENTRY_BYTES: usize = 2_048;
const MAX_OUTPUT_BYTES: usize = 16_384;
const MAX_PAGE: usize = 20;
const MAX_CURSORS: usize = 8;
const MAX_QUERY: usize = 128;

/// Explicit host grants are reference-specific and cannot be requested by tool arguments.
/// The tool is bound to this view and is not inherited by child dispatches.
pub fn register_history_lookup(
    dispatch: &CliDispatch,
    view: Arc<Mutex<ConversationView>>,
    allowed_results: HashSet<HistoryRef>,
) -> Result<HistoryGrants, String> {
    let grants = HistoryGrants(Arc::new(Mutex::new(GrantState {
        allowed: allowed_results,
        version: Arc::new(()),
    })));
    let tool: Arc<dyn AgentTool> = Arc::new(HistoryLookup {
        view,
        grants: grants.clone(),
        cursors: Mutex::new(CursorState::default()),
    });
    dispatch.register_tool(Arc::clone(&tool));
    if !dispatch
        .registry()
        .get("history_lookup")
        .is_some_and(|entry| Arc::ptr_eq(&entry, &tool))
    {
        return Err("history lookup already registered".to_owned());
    }
    Ok(grants)
}

/// Trusted host authority. Tool arguments never modify grants. Grant changes
/// invalidate outstanding cursors, including pages containing revoked IDs.
#[derive(Clone)]
pub struct HistoryGrants(Arc<Mutex<GrantState>>);
struct GrantState {
    allowed: HashSet<HistoryRef>,
    version: Arc<()>,
}
impl HistoryGrants {
    pub fn grant(&self, reference: HistoryRef) {
        let mut state = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.allowed.insert(reference) {
            state.version = Arc::new(());
        }
    }
    pub fn revoke(&self, reference: HistoryRef) {
        let mut state = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.allowed.remove(&reference) {
            state.version = Arc::new(());
        }
    }
}
struct HistoryLookup {
    view: Arc<Mutex<ConversationView>>,
    grants: HistoryGrants,
    cursors: Mutex<CursorState>,
}
#[derive(Default)]
struct CursorState {
    next: u64,
    cursors: VecDeque<Cursor>,
}
struct Cursor {
    token: u64,
    stamp: HistoryStamp,
    grant_version: std::sync::Weak<()>,
    matches: Vec<HistoryRef>,
    offset: usize,
}

impl AgentTool for HistoryLookup {
    fn inherit_to_child(&self) -> bool {
        false
    }
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "history_lookup".to_owned(),
            description: "Read or search history reachable from this session".to_owned(),
            input_schema: json!({"type":"object","properties":{"action":{"enum":["read","search","continue"]},"reference":{"type":"integer"},"query":{"type":"string"},"cursor":{"type":"integer"},"limit":{"type":"integer"}},"required":["action"]}),
            annotations: ToolAnnotations::read_only("History lookup"),
        }
    }
    fn call(&self, _: &ToolCtx, args: &Value) -> Result<String, String> {
        let view = self
            .view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let snapshot = view.snapshot();
        let grants = self
            .grants
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match args.get("action").and_then(Value::as_str) {
            Some("read") => {
                let raw = args
                    .get("reference")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or("invalid reference")?;
                let target = HistoryRef::try_from(raw)?;
                let mut found = None;
                walk(&snapshot, |reference, content| {
                    if reference == target && Self::visible(&grants, reference, content) {
                        found = Some(encode(content)?);
                        return Ok(true);
                    }
                    Ok(false)
                })?;
                found.ok_or_else(|| "history reference is stale or inaccessible".to_owned())
            }
            Some("search") => {
                let query = args
                    .get("query")
                    .and_then(Value::as_str)
                    .filter(|q| !q.is_empty() && q.len() <= MAX_QUERY)
                    .ok_or("invalid query")?;
                let limit = page_limit(args)?;
                let mut matches = Vec::new();
                let mut scanned = 0usize;
                walk(&snapshot, |reference, content| {
                    if Self::visible(&grants, reference, content) {
                        let bytes = body(content);
                        scanned = scanned
                            .checked_add(bytes.len())
                            .filter(|n| *n <= MAX_SCAN_BYTES)
                            .ok_or("history scan byte limit exceeded")?;
                        if bytes
                            .windows(query.len())
                            .any(|part| part == query.as_bytes())
                        {
                            matches.push(reference);
                        }
                    }
                    Ok(false)
                })?;
                self.page(&snapshot, &grants, matches, 0, limit)
            }
            Some("continue") => {
                let token = args
                    .get("cursor")
                    .and_then(Value::as_u64)
                    .ok_or("invalid cursor")?;
                let limit = page_limit(args)?;
                let cursor = {
                    let mut state = self
                        .cursors
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let index = state
                        .cursors
                        .iter()
                        .position(|c| c.token == token)
                        .ok_or("stale cursor")?;
                    state.cursors.remove(index).ok_or("stale cursor")?
                };
                if !snapshot.matches_stamp(&cursor.stamp)
                    || !std::sync::Weak::ptr_eq(
                        &cursor.grant_version,
                        &Arc::downgrade(&grants.version),
                    )
                {
                    return Err("stale cursor".to_owned());
                }
                self.page(&snapshot, &grants, cursor.matches, cursor.offset, limit)
            }
            _ => Err("invalid history lookup action".to_owned()),
        }
    }
}
impl HistoryLookup {
    fn visible(grants: &GrantState, reference: HistoryRef, content: &Content) -> bool {
        match content {
            Content::Message {
                role: Role::System, ..
            }
            | Content::RawMessage {
                role: Role::System, ..
            } => false,
            Content::ToolResult { .. }
            | Content::Message {
                role: Role::Tool, ..
            }
            | Content::RawMessage {
                role: Role::Tool, ..
            } => grants.allowed.contains(&reference),
            _ => true,
        }
    }
    fn page(
        &self,
        snapshot: &HistorySnapshot,
        grants: &GrantState,
        matches: Vec<HistoryRef>,
        offset: usize,
        limit: usize,
    ) -> Result<String, String> {
        let end = (offset + limit).min(matches.len());
        let refs: Vec<u32> = matches[offset..end].iter().map(|r| r.raw()).collect();
        let cursor = if end < matches.len() {
            let mut state = self
                .cursors
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let token = state.next.checked_add(1).ok_or("cursor space exhausted")?;
            state.next = token;
            if state.cursors.len() == MAX_CURSORS {
                state.cursors.pop_front();
            }
            state.cursors.push_back(Cursor {
                token,
                stamp: snapshot.stamp(),
                grant_version: Arc::downgrade(&grants.version),
                matches,
                offset: end,
            });
            Some(token)
        } else {
            None
        };
        Ok(json!({"references":refs,"cursor":cursor}).to_string())
    }
}
fn page_limit(args: &Value) -> Result<usize, String> {
    let raw = args
        .get("limit")
        .map_or(Some(10), Value::as_u64)
        .ok_or("invalid limit")?;
    usize::try_from(raw)
        .ok()
        .filter(|n| *n > 0 && *n <= MAX_PAGE)
        .ok_or_else(|| "invalid limit".to_owned())
}
fn body(content: &Content) -> &[u8] {
    match content {
        Content::Message { body, .. }
        | Content::ToolResult { body, .. }
        | Content::RawMessage { body, .. } => body,
        Content::AssistantCall { arguments, .. } => arguments,
    }
}
fn encode(content: &Content) -> Result<String, String> {
    let size = match content {
        Content::RawMessage {
            body,
            call_ids,
            result_id,
            ..
        } => body
            .len()
            .checked_add(result_id.as_ref().map_or(0, String::len))
            .and_then(|size| {
                call_ids
                    .iter()
                    .try_fold(size, |sum, id| sum.checked_add(id.len()))
            }),
        Content::Message { origin, body, .. } => origin.len().checked_add(body.len()),
        Content::AssistantCall {
            origin,
            call_id,
            name,
            arguments,
        } => origin
            .len()
            .checked_add(call_id.len())
            .and_then(|n| n.checked_add(name.len()))
            .and_then(|n| n.checked_add(arguments.len())),
        Content::ToolResult {
            origin,
            call_id,
            body,
        } => origin
            .len()
            .checked_add(call_id.len())
            .and_then(|n| n.checked_add(body.len())),
    }
    .filter(|n| *n <= MAX_ENTRY_BYTES)
    .ok_or("history entry byte limit exceeded")?;
    let _ = size;
    let value = match content {
        Content::RawMessage { role, body, .. } => json!({"kind":"message", "role":format!("{role:?}").to_lowercase(), "body":body}),
        Content::Message { role, origin, body } => json!({"kind":"message", "role":format!("{role:?}").to_lowercase(), "origin":origin,"body":body}),
        Content::AssistantCall { origin, call_id, name, arguments } => json!({"kind":"call","origin":origin,"call_id":call_id,"name":name,"arguments":arguments}),
        Content::ToolResult { origin, call_id, body } => json!({"kind":"result","origin":origin,"call_id":call_id,"body":body}),
    }.to_string();
    if value.len() > MAX_OUTPUT_BYTES {
        return Err("history output byte limit exceeded".to_owned());
    }
    Ok(value)
}
fn walk(
    snapshot: &HistorySnapshot,
    mut visit: impl FnMut(HistoryRef, &Content) -> Result<bool, String>,
) -> Result<(), String> {
    let mut stack = vec![(snapshot.clone(), 0usize)];
    let mut seen = HashSet::new();
    let mut visits = 0usize;
    while let Some((current, index)) = stack.pop() {
        if index == current.len() {
            continue;
        }
        visits += 1;
        if visits > MAX_VISITS {
            return Err("history traversal limit exceeded".to_owned());
        }
        let (reference, content) = current
            .iter()
            .nth(index)
            .ok_or("invalid history traversal")?;
        if seen.insert(reference) {
            if visit(reference, content)? {
                return Ok(());
            }
            let originals = current.originals(index);
            stack.push((current, index + 1));
            if let Some(originals) = originals {
                stack.push((originals, 0));
            }
        } else {
            stack.push((current, index + 1));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "history_lookup_test.rs"]
mod tests;
