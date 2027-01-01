//! Internal single-destination delivery routing and opening-envelope codec for `faber:mesh`.
//!
//! When private machine naming is enabled on a node, it advertises exactly one
//! synthetic internal route (`@faber/mesh-node-<origin>:i<incarnation>`) per
//! node incarnation. Aliases never generate routes. Opening frames targeting a
//! resolved `(origin, incarnation)` wrap the requested local operation and
//! original payload inside a version-1 [`Value::Map`] envelope carried inside a
//! normal `FCH1` `FrameKind::Open` frame so intermediate hops (including
//! portable relays) forward via zero-copy transit splicing without inspecting or
//! intercepting payloads.

use faber_channel_wire::protocol::Value;
use std::fmt;

#[cfg(test)]
#[path = "delivery_test.rs"]
mod delivery_tests;

/// Reserved route prefix identifying per-incarnation internal mesh delivery destinations.
pub(crate) const INTERNAL_DELIVERY_ROUTE_PREFIX: &str = "@faber/mesh-node-";

/// Explicit envelope marker tag carried in version-1 named-open [`Value::Map`] payloads.
pub(crate) const NAMED_OPEN_ENVELOPE_KIND: &str = "@faber/mesh-named-open";

/// Supported version of the named-open opening envelope.
pub(crate) const NAMED_OPEN_VERSION: i64 = 1;

/// Structured error produced while validating, wrapping, or delivering a named open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryError {
    /// Envelope structure, field types, or route syntax is malformed.
    Malformed,
    /// Inner operation is a reserved internal route or inner payload is another named-open wrapper.
    NestedWrapper,
    /// Destination incarnation does not match the local node's active incarnation.
    StaleIncarnation,
    /// Envelope `node_id` does not match the local node's mesh ID.
    WrongNodeId,
    /// Private machine naming is disabled on the sender or destination node.
    NamingDisabled,
    /// Destination node does not offer the requested inner operation locally.
    MissingLocalOperation,
    /// No valid route to the target `(origin, incarnation)` is reachable.
    NoRoute,
}

impl DeliveryError {
    /// Static, non-sensitive wire error code emitted in `FrameKind::Error` replies.
    #[must_use]
    pub const fn as_error_str(self) -> &'static str {
        match self {
            Self::Malformed => "malformed_named_open",
            Self::NestedWrapper => "nested_named_open",
            Self::StaleIncarnation => "stale_incarnation",
            Self::WrongNodeId => "wrong_node_id",
            Self::NamingDisabled => "naming_disabled",
            Self::MissingLocalOperation => "missing_local_operation",
            Self::NoRoute => "no_route",
        }
    }
}

impl fmt::Display for DeliveryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_error_str())
    }
}

impl std::error::Error for DeliveryError {}

/// Format the synthetic internal delivery destination for `(origin, incarnation)`.
#[must_use]
pub(crate) fn internal_delivery_route(origin: u16, incarnation: u64) -> String {
    format!("{INTERNAL_DELIVERY_ROUTE_PREFIX}{origin}:i{incarnation}")
}

/// Whether `route` uses the reserved internal mesh delivery prefix.
#[must_use]
pub(crate) fn is_reserved_internal_delivery_route(route: &str) -> bool {
    route.starts_with(INTERNAL_DELIVERY_ROUTE_PREFIX)
}

fn is_canonical_decimal(raw: &str) -> bool {
    !raw.is_empty()
        && raw.bytes().all(|b| b.is_ascii_digit())
        && !(raw.len() > 1 && raw.starts_with('0'))
}

/// Strictly parse `@faber/mesh-node-<origin>:i<incarnation>` into `(origin, incarnation)`.
///
/// Rejects leading zeros (other than `"0"`), signs, whitespace, trailing data,
/// missing `:i` separator, or integer overflow outside `u16` / `u64`.
#[must_use]
pub(crate) fn parse_internal_delivery_route(route: &str) -> Option<(u16, u64)> {
    let rest = route.strip_prefix(INTERNAL_DELIVERY_ROUTE_PREFIX)?;
    let (origin_str, inc_str) = rest.split_once(":i")?;
    if !is_canonical_decimal(origin_str) || !is_canonical_decimal(inc_str) {
        return None;
    }
    let origin = origin_str.parse::<u16>().ok()?;
    let incarnation = inc_str.parse::<u64>().ok()?;
    Some((origin, incarnation))
}

/// Whether `value` carries the named-open envelope marker tag.
#[must_use]
pub(crate) fn is_named_open_envelope(value: &Value) -> bool {
    value.get_str("kind") == Some(NAMED_OPEN_ENVELOPE_KIND)
}

/// Validate the requested inner operation and payload before loopback or wrapped transit.
///
/// Rejects empty operations, reserved internal delivery operations, and payloads
/// that are themselves named-open envelopes.
pub(crate) fn validate_named_open_parts(
    operation: &str,
    payload: &Value,
) -> Result<(), DeliveryError> {
    if operation.is_empty() {
        return Err(DeliveryError::Malformed);
    }
    if is_reserved_internal_delivery_route(operation) || is_named_open_envelope(payload) {
        return Err(DeliveryError::NestedWrapper);
    }
    Ok(())
}

/// Wrap `(expected_node_id, expected_incarnation, operation, payload)` into a version-1
/// named-open envelope [`Value::Map`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn wrap_named_open(
    expected_node_id: u16,
    expected_incarnation: u64,
    operation: &str,
    payload: Value,
) -> Result<Value, DeliveryError> {
    validate_named_open_parts(operation, &payload)?;
    Ok(Value::Map(vec![
        (
            "kind".to_owned(),
            Value::Str(NAMED_OPEN_ENVELOPE_KIND.to_owned()),
        ),
        ("v".to_owned(), Value::Int(NAMED_OPEN_VERSION)),
        (
            "node_id".to_owned(),
            Value::Int(i64::from(expected_node_id)),
        ),
        (
            "incarnation".to_owned(),
            Value::Bytes(expected_incarnation.to_be_bytes().to_vec()),
        ),
        ("route".to_owned(), Value::Str(operation.to_owned())),
        ("payload".to_owned(), payload),
    ]))
}

/// Validate and unwrap a version-1 named-open envelope for `(local_node_id, local_incarnation)`.
///
/// Enforces exact schema membership (no missing, duplicate, or unknown keys),
/// envelope tag and version checks, target node and incarnation match, non-empty
/// non-reserved inner operation, and absence of nested wrapper payloads.
pub(crate) fn unwrap_named_open(
    value: &Value,
    local_node_id: u16,
    local_incarnation: u64,
) -> Result<(String, Value), DeliveryError> {
    let entries = value.as_map().ok_or(DeliveryError::Malformed)?;
    if entries.len() != 6 {
        return Err(DeliveryError::Malformed);
    }

    let mut kind: Option<&Value> = None;
    let mut version: Option<&Value> = None;
    let mut node_id: Option<&Value> = None;
    let mut incarnation: Option<&Value> = None;
    let mut route: Option<&Value> = None;
    let mut payload: Option<&Value> = None;

    for (key, val) in entries {
        let slot = match key.as_str() {
            "kind" => &mut kind,
            "v" => &mut version,
            "node_id" => &mut node_id,
            "incarnation" => &mut incarnation,
            "route" => &mut route,
            "payload" => &mut payload,
            _ => return Err(DeliveryError::Malformed),
        };
        if slot.is_some() {
            return Err(DeliveryError::Malformed);
        }
        *slot = Some(val);
    }

    let (
        Some(kind_val),
        Some(version_val),
        Some(node_id_val),
        Some(inc_val),
        Some(route_val),
        Some(payload_val),
    ) = (kind, version, node_id, incarnation, route, payload)
    else {
        return Err(DeliveryError::Malformed);
    };

    if kind_val.as_str() != Some(NAMED_OPEN_ENVELOPE_KIND) {
        return Err(DeliveryError::Malformed);
    }
    if version_val.as_i64() != Some(NAMED_OPEN_VERSION) {
        return Err(DeliveryError::Malformed);
    }

    let target_node_id = node_id_val
        .as_i64()
        .and_then(|raw| u16::try_from(raw).ok())
        .ok_or(DeliveryError::Malformed)?;
    if target_node_id != local_node_id {
        return Err(DeliveryError::WrongNodeId);
    }

    let Value::Bytes(inc_bytes) = inc_val else {
        return Err(DeliveryError::Malformed);
    };
    let inc_arr: [u8; 8] = inc_bytes
        .as_slice()
        .try_into()
        .map_err(|_| DeliveryError::Malformed)?;
    let target_incarnation = u64::from_be_bytes(inc_arr);
    if target_incarnation != local_incarnation {
        return Err(DeliveryError::StaleIncarnation);
    }

    let operation = route_val.as_str().ok_or(DeliveryError::Malformed)?;
    validate_named_open_parts(operation, payload_val)?;

    Ok((operation.to_owned(), payload_val.clone()))
}
