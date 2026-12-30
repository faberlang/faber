//! Session-owned immutable history payloads and process-local references.
use crate::{AgentHandle, HandleKind};
use std::collections::HashMap;
use std::sync::Arc;

/// Role is part of the identity of a message payload.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// Exact provider-facing content and its provenance. Arguments and bodies are
/// bytes so that the store never needs to reinterpret or normalize them.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum Content {
    /// One complete provider message, retained without normalization.
    RawMessage {
        role: Role,
        body: Vec<u8>,
        call_ids: Vec<String>,
        result_id: Option<String>,
    },
    Message {
        role: Role,
        origin: String,
        body: Vec<u8>,
    },
    AssistantCall {
        origin: String,
        call_id: String,
        name: String,
        arguments: Vec<u8>,
    },
    ToolResult {
        origin: String,
        call_id: String,
        body: Vec<u8>,
    },
}

impl Content {
    /// Validate one provider message and derive exchange metadata from its wire.
    pub fn raw_message(body: Vec<u8>) -> Result<Self, String> {
        let value: serde_json::Value = serde_json::from_slice(&body).map_err(|e| e.to_string())?;
        let role = match value.get("role").and_then(serde_json::Value::as_str) {
            Some("system") => Role::System,
            Some("user") => Role::User,
            Some("assistant") => Role::Assistant,
            Some("tool") => Role::Tool,
            _ => return Err("unsupported history role".into()),
        };
        let mut call_ids = Vec::new();
        if let Some(calls) = value.get("tool_calls").filter(|v| !v.is_null()) {
            if role != Role::Assistant {
                return Err("tool calls require assistant role".into());
            }
            for call in calls.as_array().ok_or("invalid tool calls")? {
                let id = call
                    .get("id")
                    .and_then(serde_json::Value::as_str)
                    .filter(|id| !id.is_empty())
                    .ok_or("invalid tool call ID")?;
                call_ids.push(id.to_owned());
            }
        }
        let result_id = if role == Role::Tool {
            Some(
                value
                    .get("tool_call_id")
                    .and_then(serde_json::Value::as_str)
                    .filter(|id| !id.is_empty())
                    .ok_or("invalid tool result ID")?
                    .to_owned(),
            )
        } else {
            if value.get("tool_call_id").is_some() {
                return Err("tool result ID requires tool role".into());
            }
            None
        };
        Ok(Self::RawMessage {
            role,
            body,
            call_ids,
            result_id,
        })
    }

    fn byte_len(&self) -> Option<usize> {
        let parts: &[usize] = match self {
            Self::RawMessage {
                body,
                call_ids,
                result_id,
                ..
            } => {
                return call_ids.iter().try_fold(
                    body.len()
                        .checked_add(result_id.as_ref().map_or(0, String::len))?,
                    |sum, id| sum.checked_add(id.len()),
                );
            }
            Self::Message { origin, body, .. } => &[origin.len(), body.len()],
            Self::AssistantCall {
                origin,
                call_id,
                name,
                arguments,
            } => &[origin.len(), call_id.len(), name.len(), arguments.len()],
            Self::ToolResult {
                origin,
                call_id,
                body,
            } => &[origin.len(), call_id.len(), body.len()],
        };
        parts
            .iter()
            .try_fold(0usize, |sum, size| sum.checked_add(*size))
    }
}

/// Four-byte process-local reference. A reference does not grant access to a store.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct HistoryRef(AgentHandle);

impl HistoryRef {
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0.raw()
    }
}

impl TryFrom<u32> for HistoryRef {
    type Error = String;
    fn try_from(raw: u32) -> Result<Self, Self::Error> {
        let handle = AgentHandle::try_from(raw)?;
        if !handle.is_kind(HandleKind::Artifact) || handle.index() == 0 {
            return Err("invalid history reference kind or index".to_owned());
        }
        Ok(Self(handle))
    }
}

/// Limits apply to retained unique content bytes and live references separately.
#[derive(Clone, Copy, Debug)]
pub struct HistoryBudget {
    pub max_payload_bytes: usize,
    pub max_references: usize,
}

/// A single authorization and deduplication scope. It is intentionally not Clone.
pub struct HistoryStore {
    budget: HistoryBudget,
    bytes: usize,
    payloads: HashMap<Arc<Content>, (usize, usize)>,
    references: HashMap<HistoryRef, Arc<Content>>,
}

impl HistoryStore {
    #[must_use]
    pub fn new(budget: HistoryBudget) -> Self {
        Self {
            budget,
            bytes: 0,
            payloads: HashMap::new(),
            references: HashMap::new(),
        }
    }

    /// Admit one reference. Quotas and process-wide exhaustion fail before mutation.
    pub fn append(&mut self, content: Content) -> Result<HistoryRef, String> {
        if let Content::RawMessage { body, .. } = &content
            && Self::validate_raw(&content, body).is_err()
        {
            return Err("invalid raw history metadata".to_owned());
        }
        if self.references.len() >= self.budget.max_references {
            return Err("history reference budget exceeded".to_owned());
        }
        let existing = self
            .payloads
            .get_key_value(&content)
            .map(|(key, _)| Arc::clone(key));
        let added = if existing.is_some() {
            0
        } else {
            content.byte_len().ok_or("history payload size overflow")?
        };
        let bytes = self
            .bytes
            .checked_add(added)
            .filter(|size| *size <= self.budget.max_payload_bytes)
            .ok_or("history payload budget exceeded")?;
        let reference = HistoryRef(AgentHandle::allocate(HandleKind::Artifact)?);
        let payload = existing.unwrap_or_else(|| Arc::new(content));
        self.payloads
            .entry(Arc::clone(&payload))
            .or_insert((0, added))
            .0 += 1;
        self.references.insert(reference, payload);
        self.bytes = bytes;
        Ok(reference)
    }

    fn validate_raw(content: &Content, body: &[u8]) -> Result<(), String> {
        if &Content::raw_message(body.to_vec())? != content {
            return Err("invalid raw history metadata".into());
        }
        Ok(())
    }

    /// Read only references currently owned by this store.
    pub fn get(&self, reference: HistoryRef) -> Result<&Content, String> {
        self.references
            .get(&reference)
            .map(Arc::as_ref)
            .ok_or_else(|| "history reference is stale or inaccessible".to_owned())
    }

    /// Revoke a reference, reclaiming payload bytes when its last reference goes.
    pub fn remove(&mut self, reference: HistoryRef) -> Result<(), String> {
        let payload = self
            .references
            .remove(&reference)
            .ok_or("history reference is stale or inaccessible")?;
        if let Some((count, size)) = self.payloads.get_mut(&payload) {
            *count -= 1;
            if *count == 0 {
                self.bytes -= *size;
                self.payloads.remove(&payload);
            }
        }
        Ok(())
    }

    #[must_use]
    pub const fn payload_bytes(&self) -> usize {
        self.bytes
    }
    #[must_use]
    pub fn reference_count(&self) -> usize {
        self.references.len()
    }
}

#[cfg(test)]
#[path = "history_test.rs"]
mod tests;

/// Shared accounting scope for views belonging to one session.
/// Keeping this scope alive does not retain any history entries.
pub struct HistorySession {
    store: Arc<std::sync::Mutex<HistoryStore>>,
}

impl HistorySession {
    #[must_use]
    pub fn new(budget: HistoryBudget) -> Self {
        Self {
            store: Arc::new(std::sync::Mutex::new(HistoryStore::new(budget))),
        }
    }

    /// Start an empty view. Existing entries can only be inherited from a view.
    #[must_use]
    pub fn view(&self) -> ConversationView {
        ConversationView {
            store: Arc::clone(&self.store),
            entries: Arc::new(Vec::new()),
        }
    }

    #[must_use]
    pub fn stats(&self) -> HistoryStats {
        let store = self
            .store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        HistoryStats {
            entries: store.payloads.len(),
            payload_bytes: store.bytes,
            references: store.references.len(),
        }
    }
}

/// Counts unique payloads, their bytes, and live admitted references.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HistoryStats {
    pub entries: usize,
    pub payload_bytes: usize,
    pub references: usize,
}

struct OwnedEntry {
    store: Arc<std::sync::Mutex<HistoryStore>>,
    reference: HistoryRef,
    content: Arc<Content>,
    originals: Option<Arc<Vec<Arc<OwnedEntry>>>>,
    depth: usize,
}

impl Drop for OwnedEntry {
    fn drop(&mut self) {
        let mut store = self
            .store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Only this lease owns removal; shared views hold clones of the lease.
        let _ = store.remove(self.reference);
    }
}

/// Bound both provenance traversal depth and the recursive release of leases.
pub const MAX_SUMMARY_DEPTH: usize = 64;

fn validate_exchanges(
    entries: &[Arc<OwnedEntry>],
    range: &std::ops::Range<usize>,
) -> Result<(), String> {
    let mut calls: HashMap<&str, (std::collections::VecDeque<bool>, bool)> = HashMap::new();
    for (index, entry) in entries.iter().enumerate() {
        let selected = range.contains(&index);
        let content = entry.content.as_ref();
        if let Content::RawMessage {
            role,
            call_ids,
            result_id,
            ..
        } = content
        {
            if selected && *role == Role::System {
                return Err("cannot replace system instruction".to_owned());
            }
            for call_id in call_ids {
                if selected && call_id.is_empty() {
                    return Err("invalid history call ID".to_owned());
                }
                let (pending, ambiguous) = calls.entry(call_id).or_default();
                if !pending.is_empty() {
                    if selected || pending.iter().any(|selected| *selected) {
                        return Err("ambiguous history exchange".to_owned());
                    }
                    *ambiguous = true;
                }
                pending.push_back(selected);
            }
            if let Some(call_id) = result_id {
                let (pending, ambiguous) = calls.entry(call_id).or_default();
                let call_selected = pending.pop_front();
                if selected && (call_id.is_empty() || *ambiguous) {
                    return Err("ambiguous history result".to_owned());
                }
                if call_selected.is_some_and(|inside| inside != selected)
                    || (selected && call_selected.is_none())
                {
                    return Err("missing or split history exchange".to_owned());
                }
                if pending.is_empty() {
                    *ambiguous = false;
                }
            }
            continue;
        }
        match content {
            Content::Message {
                role: Role::System, ..
            } if selected => return Err("cannot replace system instruction".to_owned()),
            Content::AssistantCall { call_id, .. } => {
                if selected && call_id.is_empty() {
                    return Err("invalid history call ID".to_owned());
                }
                let (pending, ambiguous) = calls.entry(call_id).or_default();
                if !pending.is_empty() {
                    if selected || pending.iter().any(|selected| *selected) {
                        return Err("ambiguous history exchange".to_owned());
                    }
                    *ambiguous = true;
                }
                pending.push_back(selected);
            }
            Content::ToolResult { call_id, .. } => {
                let (pending, ambiguous) = calls.entry(call_id).or_default();
                let call_selected = pending.pop_front();
                if selected && (call_id.is_empty() || *ambiguous) {
                    return Err("ambiguous history result".to_owned());
                }
                if call_selected.is_some_and(|inside| inside != selected)
                    || (selected && call_selected.is_none())
                {
                    return Err("missing or split history exchange".to_owned());
                }
                if pending.is_empty() {
                    *ambiguous = false;
                }
            }
            Content::Message { .. } => {}
            Content::RawMessage { .. } => unreachable!(),
        }
    }
    if calls
        .values()
        .any(|(pending, _)| pending.iter().any(|selected| *selected))
    {
        return Err("incomplete history exchange".to_owned());
    }
    Ok(())
}

/// Ordered capability to read and extend the entries admitted to this view.
pub struct ConversationView {
    store: Arc<std::sync::Mutex<HistoryStore>>,
    entries: Arc<Vec<Arc<OwnedEntry>>>,
}

impl ConversationView {
    /// Create an empty view sharing this session's accounting scope.
    #[must_use]
    pub fn empty_view(&self) -> Self {
        Self {
            store: Arc::clone(&self.store),
            entries: Arc::new(Vec::new()),
        }
    }
    /// Append a new entry, subject to the session budget.
    pub fn append(&mut self, content: Content) -> Result<HistoryRef, String> {
        let mut store = self
            .store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let reference = store.append(content)?;
        let payload = Arc::clone(&store.references[&reference]);
        drop(store);
        Arc::make_mut(&mut self.entries).push(Arc::new(OwnedEntry {
            store: Arc::clone(&self.store),
            reference,
            content: payload,
            originals: None,
            depth: 0,
        }));
        Ok(reference)
    }

    /// Atomically replace a nonempty range with a user summary. Its ordered
    /// originals remain owned by the summary, including any nested summaries.
    /// Tool exchanges touching the range must be unambiguous and complete
    /// within it. Unrelated incomplete exchanges may remain outside the range.
    /// System messages cannot be replaced.
    pub fn replace_range(
        &mut self,
        range: std::ops::Range<usize>,
        summary: Content,
    ) -> Result<HistoryRef, String> {
        if range.start >= range.end || range.end > self.entries.len() {
            return Err("invalid history range".to_owned());
        }
        if !matches!(
            &summary,
            Content::Message {
                role: Role::User,
                ..
            } | Content::RawMessage {
                role: Role::User,
                ..
            }
        ) {
            return Err("history summary must be a user message".to_owned());
        }
        validate_exchanges(&self.entries, &range)?;
        let originals = self.entries[range.clone()].to_vec();
        let depth = originals.iter().map(|entry| entry.depth).max().unwrap_or(0) + 1;
        if depth > MAX_SUMMARY_DEPTH {
            return Err("history summary depth exceeded".to_owned());
        }
        let mut next = Vec::with_capacity(self.entries.len() - originals.len() + 1);
        next.extend_from_slice(&self.entries[..range.start]);
        next.extend_from_slice(&self.entries[range.end..]);
        let mut store = self
            .store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let reference = store.append(summary)?;
        let content = Arc::clone(&store.references[&reference]);
        drop(store);
        next.insert(
            range.start,
            Arc::new(OwnedEntry {
                store: Arc::clone(&self.store),
                reference,
                content,
                originals: Some(Arc::new(originals)),
                depth,
            }),
        );
        self.entries = Arc::new(next);
        Ok(reference)
    }

    /// Read the immediate ordered originals of an entry owned by this view.
    /// Use successive indices on the returned snapshot to traverse nested summaries.
    pub fn originals(&self, index: usize) -> Option<HistorySnapshot> {
        self.entries
            .get(index)?
            .originals
            .as_ref()
            .map(|entries| HistorySnapshot {
                entries: Arc::clone(entries),
            })
    }

    /// Fork exactly the first `len` entries already owned by this view.
    pub fn fork_prefix(&self, len: usize) -> Result<Self, String> {
        let prefix = self
            .entries
            .get(..len)
            .ok_or("history prefix exceeds view")?;
        Ok(Self {
            store: Arc::clone(&self.store),
            entries: if len == self.entries.len() {
                Arc::clone(&self.entries)
            } else {
                Arc::new(prefix.to_vec())
            },
        })
    }

    /// Freeze the current ordering and retain its entries for a request.
    #[must_use]
    pub fn snapshot(&self) -> HistorySnapshot {
        HistorySnapshot {
            entries: Arc::clone(&self.entries),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    /// Iterate in conversation order; references alone do not authorize access.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (HistoryRef, &Content)> {
        self.entries
            .iter()
            .map(|entry| (entry.reference, entry.content.as_ref()))
    }
}

/// Immutable request-owned ordering. It remains valid after its view closes.
#[derive(Clone)]
pub struct HistorySnapshot {
    entries: Arc<Vec<Arc<OwnedEntry>>>,
}

/// Weak identity for cursor invalidation; it does not retain history entries.
pub(crate) struct HistoryStamp(std::sync::Weak<Vec<Arc<OwnedEntry>>>);

impl HistorySnapshot {
    pub(crate) fn stamp(&self) -> HistoryStamp {
        HistoryStamp(Arc::downgrade(&self.entries))
    }
    pub(crate) fn matches_stamp(&self, stamp: &HistoryStamp) -> bool {
        std::sync::Weak::ptr_eq(&Arc::downgrade(&self.entries), &stamp.0)
    }
    /// Read the immediate ordered originals of an entry owned by this snapshot.
    pub fn originals(&self, index: usize) -> Option<Self> {
        self.entries
            .get(index)?
            .originals
            .as_ref()
            .map(|entries| Self {
                entries: Arc::clone(entries),
            })
    }
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (HistoryRef, &Content)> {
        self.entries
            .iter()
            .map(|entry| (entry.reference, entry.content.as_ref()))
    }
}
