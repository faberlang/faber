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
