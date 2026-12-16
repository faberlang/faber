//! Physical device identity + health epoch types (ported from
//! `hosts/crates/host-coordinator/src/device_identity.rs`, gpu-reset C1-b).
//!
//! Frozen identity vocabulary:
//!
//! - [`PhysicalDeviceId`] — an **opaque identity class** for one physical
//!   device on one machine. Canonical source is per backend (CUDA: the PCI
//!   UUID reported by the driver; Metal: a registry/stable identifier). Scope is
//!   **machine-local**: ids never travel across machines and never enter
//!   package/program identity. **The ordinal is a locator only, never
//!   identity**: the same class + same ordinal + different identity facts
//!   is a *distinct* id (a replaced device), and renaming an ordinal never
//!   changes an id.
//! - [`DeviceHealthGeneration`] — a monotonic machine-local epoch over the
//!   admission-gating fact set (presence, identity, capability set, memory
//!   totals, healthy/degraded transition). It is **distinct from any
//!   semantic value-generation epoch** carried by compiler crates; the two
//!   are never conflated.
//!
//! Discovery facts live in [`crate::discovery`]: they are timestamped
//! samples and never retroactively rewrite a [`PhysicalDeviceId`].

use crate::backend::{DeviceBackend, DeviceClass};

/// Canonical stable identity facts for one physical device, per backend.
///
/// These are the facts [`PhysicalDeviceId`] derives from. **Ordinal,
/// topology, capability, and memory facts never appear here**: capability
/// and memory facts are discovery samples, not identity.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DeviceIdentityFacts {
    /// NVIDIA CUDA device. Canonical source: the **PCI UUID** as reported by
    /// nvidia-smi, `GPU-…` prefix included (for example:
    /// `GPU-01234567-89ab-cdef-0123-456789abcdef`).
    Cuda(CudaIdentityFacts),
    /// Apple Metal device. Canonical source: the device registry/stable
    /// identifier.
    Metal(MetalIdentityFacts),
    /// AMD HIP device. Canonical source: the PCI bus id.
    Amd(AmdIdentityFacts),
    /// The host CPU package. Canonical source: the CPU model descriptor
    /// (one package per machine; the worker count is a partition budget,
    /// never identity).
    Cpu(CpuIdentityFacts),
}

/// CUDA identity facts.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CudaIdentityFacts {
    /// Canonical source: nvidia-smi PCI UUID (`GPU-3e017562-…`, prefix
    /// included).
    pub pci_uuid: String,
    /// Corroborating driver API UUID without the `GPU-` prefix
    /// (`3e017562-…`). Both reports are kept distinct; `None` when a probe
    /// exposed only one report. A differing driver UUID at the same ordinal
    /// is a changed identity fact and yields a distinct id.
    pub driver_uuid: Option<String>,
}

/// AMD identity facts.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AmdIdentityFacts {
    /// Canonical source: the PCI bus id (`0000:c1:00.0`), lowercase.
    pub pci_bus_id: String,
    /// Corroborating HIP UUID when the device reports one.
    pub uuid: Option<String>,
}

/// Metal identity facts.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MetalIdentityFacts {
    /// Registry/stable device identifier.
    pub registry_id: String,
}

/// CPU identity facts.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CpuIdentityFacts {
    /// CPU model descriptor (e.g. the host brand string). The core and
    /// worker count never appear here: they are partition budget, not
    /// identity.
    pub model: String,
}

/// An opaque, machine-local identity of one physical device.
///
/// Equality, ordering, and hashing are over the canonical identity facts
/// only — the ordinal locator never participates. An id is **immutable**:
/// discovery facts never retroactively rewrite one; a changed fact set at
/// the same ordinal is a *new* id (replacement), and the
/// [`DeviceHealthGeneration`] advances.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PhysicalDeviceId {
    facts: DeviceIdentityFacts,
}

impl PhysicalDeviceId {
    /// Build an id from canonical identity facts.
    #[must_use]
    pub fn from_facts(facts: DeviceIdentityFacts) -> Self {
        Self { facts }
    }

    /// CUDA convenience constructor (canonical PCI UUID + optional
    /// corroborating driver API UUID).
    #[must_use]
    pub fn cuda(pci_uuid: impl Into<String>, driver_uuid: Option<String>) -> Self {
        Self::from_facts(DeviceIdentityFacts::Cuda(CudaIdentityFacts {
            pci_uuid: pci_uuid.into(),
            driver_uuid,
        }))
    }

    /// AMD convenience constructor (PCI bus id + optional HIP UUID).
    #[must_use]
    pub fn amd(pci_bus_id: impl Into<String>, uuid: Option<String>) -> Self {
        Self::from_facts(DeviceIdentityFacts::Amd(AmdIdentityFacts {
            pci_bus_id: pci_bus_id.into(),
            uuid,
        }))
    }

    /// Metal convenience constructor (registry/stable identifier).
    #[must_use]
    pub fn metal(registry_id: impl Into<String>) -> Self {
        Self::from_facts(DeviceIdentityFacts::Metal(MetalIdentityFacts {
            registry_id: registry_id.into(),
        }))
    }

    /// CPU convenience constructor (host CPU model descriptor).
    #[must_use]
    pub fn cpu(model: impl Into<String>) -> Self {
        Self::from_facts(DeviceIdentityFacts::Cpu(CpuIdentityFacts {
            model: model.into(),
        }))
    }

    /// The device class this device belongs to.
    #[must_use]
    pub fn class(&self) -> DeviceClass {
        match &self.facts {
            DeviceIdentityFacts::Cuda(_) => DeviceClass::Backend(DeviceBackend::Cuda),
            DeviceIdentityFacts::Metal(_) => DeviceClass::Backend(DeviceBackend::Metal),
            DeviceIdentityFacts::Amd(_) => DeviceClass::Backend(DeviceBackend::Amd),
            DeviceIdentityFacts::Cpu(_) => DeviceClass::Cpu,
        }
    }

    /// The canonical identity facts this id derives from (read access; the id
    /// itself stays opaque and immutable).
    #[must_use]
    pub fn facts(&self) -> &DeviceIdentityFacts {
        &self.facts
    }

    /// Deterministic canonical byte encoding of the identity facts — the
    /// encoding used inside discovery snapshot canonical bytes. Stable across
    /// processes and machines; the ordinal never enters it.
    #[must_use]
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match &self.facts {
            DeviceIdentityFacts::Cuda(c) => {
                out.push(0u8); // tag: Cuda
                push_str(&mut out, &c.pci_uuid);
                push_bool(&mut out, c.driver_uuid.is_some());
                if let Some(uuid) = &c.driver_uuid {
                    push_str(&mut out, uuid);
                }
            }
            DeviceIdentityFacts::Metal(m) => {
                out.push(1u8); // tag: Metal
                push_str(&mut out, &m.registry_id);
            }
            DeviceIdentityFacts::Amd(a) => {
                out.push(3u8); // tag: Amd
                push_str(&mut out, &a.pci_bus_id);
                push_bool(&mut out, a.uuid.is_some());
                if let Some(uuid) = &a.uuid {
                    push_str(&mut out, uuid);
                }
            }
            DeviceIdentityFacts::Cpu(c) => {
                out.push(2u8); // tag: Cpu
                push_str(&mut out, &c.model);
            }
        }
        out
    }

    /// Replacement detection: whether `previous` — the identity observed at
    /// the *same ordinal locator* — is a different device. Any difference in
    /// identity facts (or backend) at the same ordinal means the device was
    /// replaced; the caller mints the new id from the current facts and
    /// advances [`DeviceHealthGeneration`].
    #[must_use]
    pub fn change_against(&self, previous: &Self) -> IdentityChange {
        if self == previous {
            IdentityChange::SameDevice
        } else {
            IdentityChange::Replaced
        }
    }
}

impl std::fmt::Display for PhysicalDeviceId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.facts {
            DeviceIdentityFacts::Cuda(c) => {
                write!(f, "cuda:{}", c.pci_uuid)?;
                if let Some(uuid) = &c.driver_uuid {
                    write!(f, " (driver {uuid})")?;
                }
            }
            DeviceIdentityFacts::Metal(m) => write!(f, "metal:{}", m.registry_id)?,
            DeviceIdentityFacts::Amd(a) => write!(f, "amd:{}", a.pci_bus_id)?,
            DeviceIdentityFacts::Cpu(c) => write!(f, "cpu:{}", c.model)?,
        }
        Ok(())
    }
}

/// Whether an observed identity is the same device as a previously recorded
/// one at the same ordinal locator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IdentityChange {
    /// Same backend + identical identity facts: the same device.
    SameDevice,
    /// Different identity facts at the same ordinal: the device was
    /// replaced. Mint the new [`PhysicalDeviceId`] and advance
    /// [`DeviceHealthGeneration`].
    Replaced,
}

/// Locator-only ordinal of a device within one machine.
///
/// **Never identity**. The ordinal names *where* a device sits in the
/// enumeration order of a probe; it may change without changing the device,
/// and the same ordinal may name different devices over time (replacement).
/// Ordering is over the device id, never this locator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DeviceOrdinal(u32);

impl DeviceOrdinal {
    /// Build a locator ordinal.
    #[must_use]
    pub const fn new(ordinal: u32) -> Self {
        Self(ordinal)
    }

    /// The raw ordinal value.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl std::fmt::Display for DeviceOrdinal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Monotonic machine-local epoch over the admission-gating fact set.
///
/// Advances on **any** observed change in facts that gate admission: device
/// presence, identity (replacement), capability set, memory totals, and
/// healthy/degraded transitions. **Distinct from any compiler-side semantic
/// value epoch** — never conflated. A snapshot, plan, or session bound to a
/// stale generation is rejected before it gates admission or planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DeviceHealthGeneration(u64);

impl DeviceHealthGeneration {
    /// The first health generation (epoch 1).
    #[must_use]
    pub const fn initial() -> Self {
        Self(1)
    }

    /// The raw epoch value.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Advance the epoch by one. Called on any observed admission-gating
    /// change (presence, identity/capability/memory, healthy/degraded).
    ///
    /// Returns `None` when the generation is already `u64::MAX`. The caller
    /// must refuse admission for the changed device state rather than reuse a
    /// generation and make it appear unchanged.
    #[must_use]
    pub const fn advance(self) -> Option<Self> {
        match self.0.checked_add(1) {
            Some(next) => Some(Self(next)),
            None => None,
        }
    }

    /// True when `candidate` is not the current generation — a snapshot or
    /// session recorded under `candidate` is stale and must be rejected.
    #[must_use]
    pub fn is_stale(self, candidate: Self) -> bool {
        candidate != self
    }

    /// True when `candidate` is exactly the current generation.
    #[must_use]
    pub fn is_current(self, candidate: Self) -> bool {
        candidate == self
    }
}

impl std::fmt::Display for DeviceHealthGeneration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

// --- deterministic canonical byte helpers (shared with discovery.rs) ---
//
// Lengths are u64 little-endian so the encoding is stable across platforms
// (no `size_t` or endianness dependence).

pub(crate) fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub(crate) fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub(crate) fn push_bool(out: &mut Vec<u8>, v: bool) {
    out.push(u8::from(v));
}

pub(crate) fn push_str(out: &mut Vec<u8>, s: &str) {
    push_u64(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

#[cfg(test)]
#[path = "device_identity_test.rs"]
mod tests;
