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
    fn byte_len(&self) -> Option<usize> {
        let parts: &[usize] = match self {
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

/// Ordered capability to read and extend the entries admitted to this view.
pub struct ConversationView {
    store: Arc<std::sync::Mutex<HistoryStore>>,
    entries: Arc<Vec<Arc<OwnedEntry>>>,
}

impl ConversationView {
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
        }));
        Ok(reference)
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
pub struct HistorySnapshot {
    entries: Arc<Vec<Arc<OwnedEntry>>>,
}

impl HistorySnapshot {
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
