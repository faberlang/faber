//! Portable owner addresses, checked placement epochs, and a mock resolver boundary.
//!
//! Logical identity (`OwnerAddress`) binds an opaque owner namespace, a pinned
//! domain revision, and a canonical point key. Routing metadata and the
//! monotonically checked `PlacementEpoch` live strictly outside `OwnerAddress`,
//! so relocating a binding never changes its logical key.
//!
//! As with `agent_address`, a well-formed address identifies an entry and is
//! never authorization. No live network transport, migration protocol, or
//! public Norma surface is defined here.

use crate::agent_address::RuntimeId;
use crate::owner_key::OwnerKey;
use radix_types::space_count::SpaceCount;
use ring::digest::{Context, SHA256};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::io::{self, Write};

pub const ADDRESS_VERSION: u64 = 1;
pub const MAX_ADDRESS_BYTES: usize = 64 * 1024;
const MAX_ID_BYTES: usize = 256;
const MAX_COORD_DEPTH: usize = 16;
const MAX_COORD_ITEMS: usize = 256;

const SHA256_PREFIX: &str = "sha256:";
const SNAPSHOT_PREFIX: &str = "snap:";
const SHA256_HEX_LEN: usize = 64;

/// Errors raised when constructing, encoding, decoding, or mutating portable
/// owner addresses and mock placement records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AddressError {
    IdentityUnavailable,
    InvalidOwnerId,
    InvalidDomainRevision,
    InvalidCanonicalKey,
    InvalidMetadata,
    InvalidWireFormat,
    UnsupportedVersion,
    EnvelopeTooLarge,
    EpochOverflow,
    OwnerAlreadyRegistered,
    OwnerNotRegistered,
    OwnerClosed,
    DomainRevisionMismatch,
    AlreadyBound,
    Unavailable,
    EncodeFailed,
}

/// Opaque, non-reusable owner namespace identifier.
/// Identifies a namespace only; never grants authorization.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct OwnerId(RuntimeId);

impl OwnerId {
    /// Mint a fresh owner namespace ID from the host entropy source.
    pub fn generate() -> Result<Self, AddressError> {
        RuntimeId::generate()
            .map(Self)
            .map_err(|_| AddressError::IdentityUnavailable)
    }

    /// Parse a canonical lowercase UUIDv4 owner identifier.
    pub fn parse(value: &str) -> Result<Self, AddressError> {
        RuntimeId::parse(value)
            .map(Self)
            .map_err(|_| AddressError::InvalidOwnerId)
    }

    /// Wrap an already-validated host `RuntimeId` (for example from `OwnerKey::owner`).
    #[must_use]
    pub fn from_runtime_id(id: &RuntimeId) -> Self {
        Self(id.clone())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

/// Pinned identifier for a concrete admitted domain revision.
///
/// Accepts either a portable content digest (`sha256:<64 lowercase hex>`) or an
/// explicit host snapshot token (`snap:<lowercase UUIDv4>`). Snapshot tokens
/// come from `OwnerKey::revision` and are intentionally tagged differently from
/// content digests.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct DomainRevision(String);

impl DomainRevision {
    /// Wrap a host snapshot token from `OwnerKey::revision`.
    #[must_use]
    pub fn from_snapshot(id: &RuntimeId) -> Self {
        Self(format!("{SNAPSHOT_PREFIX}{}", id.as_str()))
    }

    /// Construct a portable content-digest revision from a 32-byte SHA-256 digest.
    #[must_use]
    pub fn from_sha256(bytes: [u8; 32]) -> Self {
        let mut out = String::with_capacity(SHA256_PREFIX.len() + SHA256_HEX_LEN);
        out.push_str(SHA256_PREFIX);
        for byte in bytes {
            out.push(hex_digit(byte >> 4));
            out.push(hex_digit(byte & 0x0f));
        }
        Self(out)
    }

    /// Digest an ordered sequence of canonical descriptor parts using SHA-256
    /// with length framing. Reordering axes or changing predicates yields a
    /// distinct revision without putting raw compiler IDs on the wire.
    pub fn digest_parts(parts: &[&[u8]]) -> Result<Self, AddressError> {
        let mut ctx = Context::new(&SHA256);
        for part in parts {
            let len = u64::try_from(part.len()).map_err(|_| AddressError::InvalidDomainRevision)?;
            ctx.update(&len.to_be_bytes());
            ctx.update(part);
        }
        let digest = ctx.finish();
        let bytes: [u8; 32] = digest
            .as_ref()
            .try_into()
            .map_err(|_| AddressError::InvalidDomainRevision)?;
        Ok(Self::from_sha256(bytes))
    }

    /// Parse a tagged revision token (`sha256:<64 hex>` or `snap:<UUIDv4>`).
    pub fn parse(value: &str) -> Result<Self, AddressError> {
        if let Some(hex) = value.strip_prefix(SHA256_PREFIX) {
            if hex.len() == SHA256_HEX_LEN && hex.bytes().all(is_lower_hex) {
                return Ok(Self(value.to_owned()));
            }
            return Err(AddressError::InvalidDomainRevision);
        }
        if let Some(uuid) = value.strip_prefix(SNAPSHOT_PREFIX) {
            RuntimeId::parse(uuid).map_err(|_| AddressError::InvalidDomainRevision)?;
            return Ok(Self(value.to_owned()));
        }
        Err(AddressError::InvalidDomainRevision)
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Wire-safe coordinate value pinned to a `DomainRevision`.
///
/// Compiler-internal identifiers (`DefId`, `TypeId`, `IndexId`, interned symbols)
/// and runtime handles have no representation in this type.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum CanonicalCoord {
    Int(i128),
    Bool(bool),
    Text(String),
    /// Canonical finite IEEE-754 bits (`-0.0` disallowed; use `+0.0` bits `0`).
    FloatBits(u64),
    Nil,
    Point(Vec<CanonicalCoord>),
}

/// Canonical point key, valid on the wire only inside an `OwnerAddress` paired
/// with an `OwnerId` and pinned `DomainRevision`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum CanonicalKey {
    Ordinal(SpaceCount),
    Coordinates(Vec<CanonicalCoord>),
}

/// Immutable, portable logical address: `(owner, domain_rev, key)`.
///
/// Contains no placement epoch, routing metadata, raw compiler IDs, arena
/// addresses, or process-local handles.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct OwnerAddress {
    owner: OwnerId,
    domain_rev: DomainRevision,
    key: CanonicalKey,
}

impl OwnerAddress {
    pub fn new(
        owner: OwnerId,
        domain_rev: DomainRevision,
        key: CanonicalKey,
    ) -> Result<Self, AddressError> {
        validate_key(&key)?;
        Ok(Self {
            owner,
            domain_rev,
            key,
        })
    }

    /// Bridge a host-local `OwnerKey` into a portable address using its owner
    /// namespace, snapshot-tagged domain revision, and compact ordinal.
    pub fn from_owner_key(key: &OwnerKey) -> Result<Self, AddressError> {
        Self::new(
            OwnerId::from_runtime_id(key.owner()),
            DomainRevision::from_snapshot(key.revision()),
            CanonicalKey::Ordinal(key.ordinal().clone()),
        )
    }

    #[must_use]
    pub fn owner(&self) -> &OwnerId {
        &self.owner
    }

    #[must_use]
    pub fn domain_rev(&self) -> &DomainRevision {
        &self.domain_rev
    }

    #[must_use]
    pub fn key(&self) -> &CanonicalKey {
        &self.key
    }

    /// Encode this logical address to bounded, versioned JSON.
    pub fn encode(&self) -> Result<Vec<u8>, AddressError> {
        validate_key(&self.key)?;
        let value = json!({
            "version": ADDRESS_VERSION,
            "owner": self.owner.as_str(),
            "domain_rev": self.domain_rev.as_str(),
            "key": encode_key(&self.key),
        });
        write_bounded_json(&value)
    }

    /// Decode a bounded, versioned logical address, rejecting extra fields
    /// (such as routing metadata, epochs, compiler IDs, or handles).
    pub fn decode(bytes: &[u8]) -> Result<Self, AddressError> {
        if bytes.len() > MAX_ADDRESS_BYTES {
            return Err(AddressError::EnvelopeTooLarge);
        }
        let value: Value =
            serde_json::from_slice(bytes).map_err(|_| AddressError::InvalidWireFormat)?;
        decode_address_value(&value)
    }
}

/// Strictly monotonic checked placement generation, separate from `OwnerAddress`.
#[derive(Copy, Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PlacementEpoch(u64);

impl PlacementEpoch {
    pub const INITIAL: Self = Self(0);

    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    #[must_use]
    pub const fn value(self) -> u64 {
        self.0
    }

    /// Advance the epoch by 1 using checked arithmetic; never wraps.
    pub fn next(self) -> Result<Self, AddressError> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or(AddressError::EpochOverflow)
    }
}

/// Routing metadata kept separate from `OwnerAddress`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct PlacementMetadata {
    endpoint: String,
    slot: Option<String>,
}

impl PlacementMetadata {
    pub fn new(endpoint: impl Into<String>, slot: Option<String>) -> Result<Self, AddressError> {
        let endpoint = endpoint.into();
        validate_label(&endpoint)?;
        if let Some(ref slot_name) = slot {
            validate_label(slot_name)?;
        }
        Ok(Self { endpoint, slot })
    }

    #[must_use]
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    #[must_use]
    pub fn slot(&self) -> Option<&str> {
        self.slot.as_deref()
    }
}

/// Wire carrier pairing a logical `OwnerAddress` with a separate `PlacementEpoch`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct RoutedAddress {
    pub address: OwnerAddress,
    pub epoch: PlacementEpoch,
}

impl RoutedAddress {
    /// Encode `(address, epoch)` to bounded, versioned JSON with `epoch` outside `address`.
    pub fn encode(&self) -> Result<Vec<u8>, AddressError> {
        validate_key(&self.address.key)?;
        let value = json!({
            "version": ADDRESS_VERSION,
            "address": {
                "version": ADDRESS_VERSION,
                "owner": self.address.owner.as_str(),
                "domain_rev": self.address.domain_rev.as_str(),
                "key": encode_key(&self.address.key),
            },
            "epoch": self.epoch.value(),
        });
        write_bounded_json(&value)
    }

    /// Decode `(address, epoch)` while enforcing strict field separation.
    pub fn decode(bytes: &[u8]) -> Result<Self, AddressError> {
        if bytes.len() > MAX_ADDRESS_BYTES {
            return Err(AddressError::EnvelopeTooLarge);
        }
        let value: Value =
            serde_json::from_slice(bytes).map_err(|_| AddressError::InvalidWireFormat)?;
        let obj = value.as_object().ok_or(AddressError::InvalidWireFormat)?;
        if obj.len() != 3 {
            return Err(AddressError::InvalidWireFormat);
        }
        check_version(obj)?;
        let address =
            decode_address_value(obj.get("address").ok_or(AddressError::InvalidWireFormat)?)?;
        let epoch_raw = obj
            .get("epoch")
            .and_then(Value::as_u64)
            .ok_or(AddressError::InvalidWireFormat)?;
        Ok(Self {
            address,
            epoch: PlacementEpoch::new(epoch_raw),
        })
    }
}

/// Result of resolving an `OwnerAddress` against a resolver boundary.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ResolveResult {
    Bound {
        metadata: PlacementMetadata,
        current_epoch: PlacementEpoch,
    },
    Unavailable,
    StaleEpoch {
        expected: PlacementEpoch,
        current: PlacementEpoch,
    },
    DomainRevisionMismatch {
        expected: DomainRevision,
        actual: DomainRevision,
    },
    OwnerClosed,
}

/// Abstract host-injectable resolver boundary. Contains no network client,
/// migration protocol, or scheduler policy.
pub trait OwnerResolver {
    fn resolve(&self, address: &OwnerAddress, expected_epoch: PlacementEpoch) -> ResolveResult;
}

struct MockBinding {
    epoch: PlacementEpoch,
    metadata: PlacementMetadata,
    state: Option<String>,
    write_count: usize,
}

struct MockOwner {
    domain_rev: DomainRevision,
    closed: bool,
    bindings: HashMap<CanonicalKey, MockBinding>,
}

/// In-memory mock resolver exercising relocation, stale-epoch rejection,
/// domain-revision pinning, unavailable bindings, and closed owners.
#[derive(Default)]
pub struct MockOwnerResolver {
    owners: HashMap<OwnerId, MockOwner>,
}

impl MockOwnerResolver {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register an owner namespace pinned to an immutable `DomainRevision`.
    /// Owner IDs are never recycled, even after close.
    pub fn register_owner(
        &mut self,
        owner: OwnerId,
        domain_rev: DomainRevision,
    ) -> Result<(), AddressError> {
        if self.owners.contains_key(&owner) {
            return Err(AddressError::OwnerAlreadyRegistered);
        }
        self.owners.insert(
            owner,
            MockOwner {
                domain_rev,
                closed: false,
                bindings: HashMap::new(),
            },
        );
        Ok(())
    }

    /// Bind an unbound logical address at `PlacementEpoch::INITIAL`.
    pub fn bind(
        &mut self,
        address: &OwnerAddress,
        metadata: PlacementMetadata,
    ) -> Result<PlacementEpoch, AddressError> {
        let owner = self.open_owner_mut(address)?;
        if owner.bindings.contains_key(address.key()) {
            return Err(AddressError::AlreadyBound);
        }
        owner.bindings.insert(
            address.key().clone(),
            MockBinding {
                epoch: PlacementEpoch::INITIAL,
                metadata,
                state: None,
                write_count: 0,
            },
        );
        Ok(PlacementEpoch::INITIAL)
    }

    /// Update placement metadata and advance the epoch via checked addition.
    /// The logical `OwnerAddress` and stored state remain unchanged.
    pub fn relocate(
        &mut self,
        address: &OwnerAddress,
        metadata: PlacementMetadata,
    ) -> Result<PlacementEpoch, AddressError> {
        let owner = self.open_owner_mut(address)?;
        let binding = owner
            .bindings
            .get_mut(address.key())
            .ok_or(AddressError::Unavailable)?;
        let next_epoch = binding.epoch.next()?;
        binding.epoch = next_epoch;
        binding.metadata = metadata;
        Ok(next_epoch)
    }

    /// Test helper to pin a binding directly to a specific epoch (for example
    /// `u64::MAX` to exercise checked overflow without looping).
    #[cfg(test)]
    fn set_epoch_for_test(
        &mut self,
        address: &OwnerAddress,
        epoch: PlacementEpoch,
    ) -> Result<(), AddressError> {
        let owner = self.open_owner_mut(address)?;
        let binding = owner
            .bindings
            .get_mut(address.key())
            .ok_or(AddressError::Unavailable)?;
        binding.epoch = epoch;
        Ok(())
    }

    /// Remove an active binding so future lookups report `Unavailable`.
    pub fn unbind(&mut self, address: &OwnerAddress) -> Result<(), AddressError> {
        let owner = self.open_owner_mut(address)?;
        if owner.bindings.remove(address.key()).is_none() {
            return Err(AddressError::Unavailable);
        }
        Ok(())
    }

    /// Close an owner namespace; future lookups, writes, and relocations fail
    /// with `OwnerClosed`.
    pub fn close_owner(&mut self, owner: &OwnerId) -> Result<(), AddressError> {
        let entry = self
            .owners
            .get_mut(owner)
            .ok_or(AddressError::OwnerNotRegistered)?;
        entry.closed = true;
        Ok(())
    }

    /// Attempt a write guarded by owner existence, open phase, pinned domain
    /// revision, active binding, and exact placement epoch. Rejected writes
    /// never touch stored state or `write_count`.
    pub fn write(
        &mut self,
        address: &OwnerAddress,
        expected_epoch: PlacementEpoch,
        payload: String,
    ) -> Result<PlacementEpoch, ResolveResult> {
        let Some(owner) = self.owners.get_mut(address.owner()) else {
            return Err(ResolveResult::Unavailable);
        };
        if owner.closed {
            return Err(ResolveResult::OwnerClosed);
        }
        if owner.domain_rev != *address.domain_rev() {
            return Err(ResolveResult::DomainRevisionMismatch {
                expected: owner.domain_rev.clone(),
                actual: address.domain_rev().clone(),
            });
        }
        let Some(binding) = owner.bindings.get_mut(address.key()) else {
            return Err(ResolveResult::Unavailable);
        };
        if binding.epoch != expected_epoch {
            return Err(ResolveResult::StaleEpoch {
                expected: expected_epoch,
                current: binding.epoch,
            });
        }
        binding.state = Some(payload);
        binding.write_count += 1;
        Ok(binding.epoch)
    }

    /// Inspect stored logical state for a matching owner and domain revision.
    #[must_use]
    pub fn read_state(&self, address: &OwnerAddress) -> Option<&str> {
        let owner = self.owners.get(address.owner())?;
        if owner.domain_rev != *address.domain_rev() {
            return None;
        }
        owner.bindings.get(address.key())?.state.as_deref()
    }

    /// Count accepted writes for a matching owner and domain revision.
    #[must_use]
    pub fn write_count(&self, address: &OwnerAddress) -> usize {
        let Some(owner) = self.owners.get(address.owner()) else {
            return 0;
        };
        if owner.domain_rev != *address.domain_rev() {
            return 0;
        }
        owner
            .bindings
            .get(address.key())
            .map_or(0, |binding| binding.write_count)
    }

    fn open_owner_mut(&mut self, address: &OwnerAddress) -> Result<&mut MockOwner, AddressError> {
        let owner = self
            .owners
            .get_mut(address.owner())
            .ok_or(AddressError::OwnerNotRegistered)?;
        if owner.closed {
            return Err(AddressError::OwnerClosed);
        }
        if owner.domain_rev != *address.domain_rev() {
            return Err(AddressError::DomainRevisionMismatch);
        }
        Ok(owner)
    }
}

impl OwnerResolver for MockOwnerResolver {
    fn resolve(&self, address: &OwnerAddress, expected_epoch: PlacementEpoch) -> ResolveResult {
        let Some(owner) = self.owners.get(address.owner()) else {
            return ResolveResult::Unavailable;
        };
        if owner.closed {
            return ResolveResult::OwnerClosed;
        }
        if owner.domain_rev != *address.domain_rev() {
            return ResolveResult::DomainRevisionMismatch {
                expected: owner.domain_rev.clone(),
                actual: address.domain_rev().clone(),
            };
        }
        let Some(binding) = owner.bindings.get(address.key()) else {
            return ResolveResult::Unavailable;
        };
        if binding.epoch != expected_epoch {
            return ResolveResult::StaleEpoch {
                expected: expected_epoch,
                current: binding.epoch,
            };
        }
        ResolveResult::Bound {
            metadata: binding.metadata.clone(),
            current_epoch: binding.epoch,
        }
    }
}

struct BoundedWriter(Vec<u8>);

impl Write for BoundedWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_ADDRESS_BYTES - self.0.len() {
            return Err(io::Error::other("address too large"));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn write_bounded_json(value: &Value) -> Result<Vec<u8>, AddressError> {
    let mut writer = BoundedWriter(Vec::new());
    serde_json::to_writer(&mut writer, value).map_err(|err| {
        if err.is_io() {
            AddressError::EnvelopeTooLarge
        } else {
            AddressError::EncodeFailed
        }
    })?;
    Ok(writer.0)
}

fn check_version(obj: &Map<String, Value>) -> Result<(), AddressError> {
    match obj.get("version").and_then(Value::as_u64) {
        Some(ADDRESS_VERSION) => Ok(()),
        Some(_) => Err(AddressError::UnsupportedVersion),
        None => Err(AddressError::InvalidWireFormat),
    }
}

fn decode_address_value(value: &Value) -> Result<OwnerAddress, AddressError> {
    let obj = value.as_object().ok_or(AddressError::InvalidWireFormat)?;
    if obj.len() != 4 {
        return Err(AddressError::InvalidWireFormat);
    }
    check_version(obj)?;
    let owner = OwnerId::parse(
        obj.get("owner")
            .and_then(Value::as_str)
            .ok_or(AddressError::InvalidOwnerId)?,
    )?;
    let domain_rev = DomainRevision::parse(
        obj.get("domain_rev")
            .and_then(Value::as_str)
            .ok_or(AddressError::InvalidDomainRevision)?,
    )?;
    let key = decode_key(obj.get("key").ok_or(AddressError::InvalidCanonicalKey)?)?;
    OwnerAddress::new(owner, domain_rev, key)
}

fn encode_key(key: &CanonicalKey) -> Value {
    match key {
        CanonicalKey::Ordinal(ordinal) => json!({
            "kind": "ordinal",
            "value": ordinal.to_string(),
        }),
        CanonicalKey::Coordinates(coords) => json!({
            "kind": "coordinates",
            "values": coords.iter().map(encode_coord).collect::<Vec<_>>(),
        }),
    }
}

fn encode_coord(coord: &CanonicalCoord) -> Value {
    match coord {
        CanonicalCoord::Int(n) => json!({ "kind": "int", "value": n.to_string() }),
        CanonicalCoord::Bool(b) => json!({ "kind": "bool", "value": b }),
        CanonicalCoord::Text(s) => json!({ "kind": "text", "value": s }),
        CanonicalCoord::FloatBits(bits) => json!({ "kind": "float_bits", "value": bits }),
        CanonicalCoord::Nil => json!({ "kind": "nil" }),
        CanonicalCoord::Point(items) => json!({
            "kind": "point",
            "values": items.iter().map(encode_coord).collect::<Vec<_>>(),
        }),
    }
}

fn decode_key(value: &Value) -> Result<CanonicalKey, AddressError> {
    let obj = value.as_object().ok_or(AddressError::InvalidCanonicalKey)?;
    match obj.get("kind").and_then(Value::as_str) {
        Some("ordinal") if obj.len() == 2 => {
            let text = obj
                .get("value")
                .and_then(Value::as_str)
                .ok_or(AddressError::InvalidCanonicalKey)?;
            if !is_canonical_decimal(text) {
                return Err(AddressError::InvalidCanonicalKey);
            }
            let ordinal: SpaceCount = text
                .parse()
                .map_err(|_| AddressError::InvalidCanonicalKey)?;
            Ok(CanonicalKey::Ordinal(ordinal))
        }
        Some("coordinates") if obj.len() == 2 => {
            let items = obj
                .get("values")
                .and_then(Value::as_array)
                .ok_or(AddressError::InvalidCanonicalKey)?;
            if items.len() > MAX_COORD_ITEMS {
                return Err(AddressError::InvalidCanonicalKey);
            }
            let coords = items
                .iter()
                .map(|item| decode_coord(item, 0))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(CanonicalKey::Coordinates(coords))
        }
        _ => Err(AddressError::InvalidCanonicalKey),
    }
}

fn decode_coord(value: &Value, depth: usize) -> Result<CanonicalCoord, AddressError> {
    if depth > MAX_COORD_DEPTH {
        return Err(AddressError::InvalidCanonicalKey);
    }
    let obj = value.as_object().ok_or(AddressError::InvalidCanonicalKey)?;
    match obj.get("kind").and_then(Value::as_str) {
        Some("int") if obj.len() == 2 => {
            let text = obj
                .get("value")
                .and_then(Value::as_str)
                .ok_or(AddressError::InvalidCanonicalKey)?;
            if !is_canonical_signed_decimal(text) {
                return Err(AddressError::InvalidCanonicalKey);
            }
            let n = text
                .parse::<i128>()
                .map_err(|_| AddressError::InvalidCanonicalKey)?;
            Ok(CanonicalCoord::Int(n))
        }
        Some("bool") if obj.len() == 2 => obj
            .get("value")
            .and_then(Value::as_bool)
            .map(CanonicalCoord::Bool)
            .ok_or(AddressError::InvalidCanonicalKey),
        Some("text") if obj.len() == 2 => {
            let s = obj
                .get("value")
                .and_then(Value::as_str)
                .ok_or(AddressError::InvalidCanonicalKey)?;
            if s.len() > MAX_ADDRESS_BYTES {
                return Err(AddressError::EnvelopeTooLarge);
            }
            Ok(CanonicalCoord::Text(s.to_owned()))
        }
        Some("float_bits") if obj.len() == 2 => {
            let bits = obj
                .get("value")
                .and_then(Value::as_u64)
                .ok_or(AddressError::InvalidCanonicalKey)?;
            if !is_canonical_finite_float_bits(bits) {
                return Err(AddressError::InvalidCanonicalKey);
            }
            Ok(CanonicalCoord::FloatBits(bits))
        }
        Some("nil") if obj.len() == 1 => Ok(CanonicalCoord::Nil),
        Some("point") if obj.len() == 2 => {
            let items = obj
                .get("values")
                .and_then(Value::as_array)
                .ok_or(AddressError::InvalidCanonicalKey)?;
            if items.len() > MAX_COORD_ITEMS {
                return Err(AddressError::InvalidCanonicalKey);
            }
            let nested = items
                .iter()
                .map(|item| decode_coord(item, depth + 1))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(CanonicalCoord::Point(nested))
        }
        _ => Err(AddressError::InvalidCanonicalKey),
    }
}

fn validate_key(key: &CanonicalKey) -> Result<(), AddressError> {
    match key {
        CanonicalKey::Ordinal(_) => Ok(()),
        CanonicalKey::Coordinates(coords) => validate_coords(coords, 0),
    }
}

fn validate_coords(coords: &[CanonicalCoord], depth: usize) -> Result<(), AddressError> {
    if depth > MAX_COORD_DEPTH || coords.len() > MAX_COORD_ITEMS {
        return Err(AddressError::InvalidCanonicalKey);
    }
    for coord in coords {
        match coord {
            CanonicalCoord::FloatBits(bits) if !is_canonical_finite_float_bits(*bits) => {
                return Err(AddressError::InvalidCanonicalKey);
            }
            CanonicalCoord::Point(nested) => validate_coords(nested, depth + 1)?,
            _ => {}
        }
    }
    Ok(())
}

fn validate_label(label: &str) -> Result<(), AddressError> {
    if label.trim().is_empty() || label.len() > MAX_ID_BYTES || label.chars().any(char::is_control)
    {
        return Err(AddressError::InvalidMetadata);
    }
    Ok(())
}

fn is_canonical_decimal(s: &str) -> bool {
    if s == "0" {
        return true;
    }
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && bytes[0].is_ascii_digit()
        && bytes[0] != b'0'
        && bytes.iter().all(u8::is_ascii_digit)
}

fn is_canonical_signed_decimal(s: &str) -> bool {
    if let Some(rest) = s.strip_prefix('-') {
        return rest != "0" && is_canonical_decimal(rest);
    }
    is_canonical_decimal(s)
}

fn is_canonical_finite_float_bits(bits: u64) -> bool {
    f64::from_bits(bits).is_finite() && bits != (-0.0_f64).to_bits()
}

fn is_lower_hex(byte: u8) -> bool {
    byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)
}

fn hex_digit(nibble: u8) -> char {
    match nibble {
        0..=9 => (b'0' + nibble) as char,
        10..=15 => (b'a' + (nibble - 10)) as char,
        _ => '0',
    }
}

#[cfg(test)]
#[path = "owner_address_test.rs"]
mod tests;
