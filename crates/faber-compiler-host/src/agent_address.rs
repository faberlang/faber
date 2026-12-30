//! Runtime-scoped agent addressing and bounded, versioned message envelopes.
//!
//! A handle or a claimed runtime ID is never authority. Before delivery, the
//! host must construct a grant from an authenticated peer context and its own
//! authorization policy, then call `decode_for_delivery`. The existing Mesh
//! tool events do not supply that context; they must not be treated as one.
//! This module defines the boundary only and does not route messages.
use crate::{AgentHandle, HandleKind};
use faber_leaf::Reply;
use serde_json::{Value, json};
use std::io::{self, Write};

pub const ENVELOPE_VERSION: u64 = 1;
pub const MAX_ENVELOPE_BYTES: usize = 1024 * 1024;
const MAX_ID_BYTES: usize = 256;

/// An OS-generated runtime incarnation. A restart must allocate a fresh ID.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct RuntimeId(String);

impl RuntimeId {
    pub fn generate() -> Result<Self, String> {
        match faber_leaf::serve("faber:entropy/uuid", &[]) {
            Some(Ok(Reply::Str(id))) => Self::parse(&id),
            Some(Ok(_)) => Err("unexpected runtime ID response".into()),
            Some(Err(err)) => Err(format!("runtime ID unavailable: {err}")),
            None => Err("runtime ID source unavailable".into()),
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        let bytes = value.as_bytes();
        if bytes.len() != 36
            || bytes[14] != b'4'
            || !matches!(bytes[19], b'8' | b'9' | b'a' | b'b')
            || bytes.iter().enumerate().any(|(i, b)| {
                if matches!(i, 8 | 13 | 18 | 23) {
                    *b != b'-'
                } else {
                    !b.is_ascii_digit() && !(b'a'..=b'f').contains(b)
                }
            })
        {
            return Err("invalid runtime ID".into());
        }
        Ok(Self(value.into()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// A local four-byte agent handle scoped to one runtime incarnation.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct AgentAddress {
    pub runtime: RuntimeId,
    pub handle: AgentHandle,
}

impl AgentAddress {
    pub fn new(runtime: RuntimeId, handle: AgentHandle) -> Result<Self, String> {
        if !handle.is_kind(HandleKind::Agent) || handle.index() == 0 {
            return Err("address requires a nonzero agent handle".into());
        }
        Ok(Self { runtime, handle })
    }
}

/// Transport request correlation is independent of any provider tool-call ID.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MessageKind {
    Request,
    Reply,
    Cancel,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AgentEnvelope {
    pub origin: AgentAddress,
    pub destination: AgentAddress,
    pub conversation: String,
    pub request: String,
    pub kind: MessageKind,
    pub tool_call_id: Option<String>,
    pub payload: Value,
}

/// Construct only from the host's authenticated peer and authorization policy.
/// An empty grant authorizes nothing. The runtime must be the current receiver
/// incarnation, not a value copied from the inbound message.
pub struct PeerGrant {
    pub local_runtime: RuntimeId,
    pub origins: Vec<AgentAddress>,
    pub destinations: Vec<AgentAddress>,
}

fn id(value: &str) -> Result<(), String> {
    if value.trim().is_empty() || value.len() > MAX_ID_BYTES {
        return Err("invalid correlation ID".into());
    }
    Ok(())
}

fn address_value(address: &AgentAddress) -> Value {
    json!({"runtime": address.runtime.as_str(), "handle": address.handle.raw()})
}

struct BoundedOutput(Vec<u8>);

impl Write for BoundedOutput {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_ENVELOPE_BYTES - self.0.len() {
            return Err(io::Error::other("envelope too large"));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn parse_address(value: &Value) -> Result<AgentAddress, String> {
    let obj = value.as_object().ok_or("invalid address")?;
    if obj.len() != 2 {
        return Err("invalid address fields".into());
    }
    let runtime = RuntimeId::parse(
        obj.get("runtime")
            .and_then(Value::as_str)
            .ok_or("missing runtime")?,
    )?;
    let raw = obj
        .get("handle")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or("invalid handle")?;
    AgentAddress::new(runtime, AgentHandle::try_from(raw)?)
}

impl AgentEnvelope {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        let kind = match self.kind {
            MessageKind::Request => "request",
            MessageKind::Reply => "reply",
            MessageKind::Cancel => "cancel",
        };
        let mut output = BoundedOutput(Vec::new());
        serde_json::to_writer(
            &mut output,
            &json!({
                "version": ENVELOPE_VERSION, "origin": address_value(&self.origin),
                "destination": address_value(&self.destination), "conversation": self.conversation,
                "request": self.request, "kind": kind, "tool_call_id": self.tool_call_id,
            }),
        )
        .map_err(|e| e.to_string())?;
        // The metadata is a JSON object. Append the borrowed payload without
        // cloning it or ever allowing the serialized buffer past the limit.
        output.0.pop();
        output
            .write_all(b",\"payload\":")
            .map_err(|e| e.to_string())?;
        serde_json::to_writer(&mut output, &self.payload).map_err(|e| e.to_string())?;
        output.write_all(b"}").map_err(|e| e.to_string())?;
        Ok(output.0)
    }

    fn validate(&self) -> Result<(), String> {
        AgentAddress::new(self.origin.runtime.clone(), self.origin.handle)?;
        AgentAddress::new(self.destination.runtime.clone(), self.destination.handle)?;
        id(&self.conversation)?;
        id(&self.request)?;
        if let Some(tool_call_id) = &self.tool_call_id {
            id(tool_call_id)?;
        }
        Ok(())
    }

    /// Decode and authorize before delivering. Reject stale receiver incarnations.
    pub fn decode_for_delivery(bytes: &[u8], grant: &PeerGrant) -> Result<Self, String> {
        Self::decode_authorized(bytes, |origin, destination| {
            destination.runtime == grant.local_runtime
                && grant.origins.contains(origin)
                && grant.destinations.contains(destination)
        })
    }

    pub(crate) fn decode_authorized(
        bytes: &[u8],
        authorized: impl FnOnce(&AgentAddress, &AgentAddress) -> bool,
    ) -> Result<Self, String> {
        if bytes.len() > MAX_ENVELOPE_BYTES {
            return Err("envelope too large".into());
        }
        let mut value: Value = serde_json::from_slice(bytes).map_err(|_| "malformed envelope")?;
        let obj = value.as_object_mut().ok_or("invalid envelope")?;
        if obj.len() != 8 || obj.get("version").and_then(Value::as_u64) != Some(ENVELOPE_VERSION) {
            return Err("unsupported or invalid envelope".into());
        }
        let field = |name| obj.get(name).ok_or("missing envelope field");
        let string = |name| {
            field(name)?
                .as_str()
                .map(str::to_owned)
                .ok_or("invalid envelope field")
        };
        let tool_call_id = match field("tool_call_id")? {
            Value::Null => None,
            Value::String(s) => Some(s.clone()),
            _ => return Err("invalid tool call ID".into()),
        };
        let kind = match field("kind")?.as_str() {
            Some("request") => MessageKind::Request,
            Some("reply") => MessageKind::Reply,
            Some("cancel") => MessageKind::Cancel,
            _ => return Err("invalid message kind".into()),
        };
        let origin = parse_address(field("origin")?)?;
        let destination = parse_address(field("destination")?)?;
        let conversation = string("conversation")?;
        let request = string("request")?;
        let payload = obj.remove("payload").ok_or("missing envelope field")?;
        let envelope = Self {
            origin,
            destination,
            conversation,
            request,
            kind,
            tool_call_id,
            payload,
        };
        envelope.validate()?;
        if !authorized(&envelope.origin, &envelope.destination) {
            return Err("unauthorized agent address".into());
        }
        Ok(envelope)
    }
}

#[cfg(test)]
#[path = "agent_address_test.rs"]
mod tests;
