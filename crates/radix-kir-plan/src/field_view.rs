//! Bounded scalar field view layout descriptors for device session binding (`#4459`).
//!
//! Translates validated domain metadata from `radix-types` into a handle-free
//! descriptor that carries compact/masked layout, native dense scalar kind,
//! exact base shape, authoritative validity mask bits (for masked views),
//! SHA-256 domain/mask digests, and semantic versioning independent of physical
//! device residency.
//!
//! Deliberate exclusions:
//! - Mapping-point elements and mapping domains belong to `#4460`.
//! - Bit-packed word RMW conflicts remain rejected by `#4458`.
//! - Live backing handles or host pointers are never stored here (`#4445`).

use crate::device_program::BufferVersion;
use radix_mir::MirType;
use radix_types::{
    CompactScalarFieldKind, EXACT_COUNT_BUDGET, FieldLayout, MaskedFieldDomainError,
    SpaceCardinality, SpaceRef, TypeId, TypeTable, compact_scalar_field_kind,
    masked_field_domain_layout, space_mapping,
};

/// Errors produced when validating a scalar field view descriptor for device binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScalarFieldViewError {
    /// Element type is not a bounded native dense scalar (boxed, packed, host-only,
    /// or mapping-point element belonging to `#4460`).
    UnsupportedElement,
    /// Function/mapping space domains belong to `#4460`.
    MappingDomain,
    /// Masked layout requires a positional, non-ragged concrete domain.
    NotPositional,
    /// Shape, cardinality, or byte count exceeds budget or overflows.
    LayoutInvalid,
    /// `semantic_version` must be nonzero.
    InvalidSemanticVersion,
    /// Existing tensor backing shape/rank does not match the field layout shape.
    ShapeMismatch { expected: Vec<u64>, found: Vec<u64> },
    /// Supplied validity mask length does not match the masked field capacity.
    MaskLengthMismatch { expected: u64, found: u64 },
    /// Supplied validity mask disagrees with the domain membership at `position`.
    MaskDisagreement {
        position: u64,
        expected: bool,
        found: bool,
    },
}

/// Handle-free descriptor for a bounded scalar domain-indexed field view.
///
/// The domain and mask digests use SHA-256 (matching `boundary_abi`'s typed
/// identity convention; never FNV).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScalarFieldViewDescriptor {
    /// Logical field identifier, independent of physical residency handles.
    pub field_id: u64,
    /// SHA-256 digest of the canonical domain layout contract (shape, rank, layout,
    /// element width, active count, and mask bits when masked).
    pub domain_digest: [u8; 32],
    /// Static layout (`Compact` or `Masked`).
    pub layout: FieldLayout,
    /// Bounded native dense scalar element kind.
    pub kind: CompactScalarFieldKind,
    /// Backing tensor shape (`[length]` for compact; base rectangular shape for masked).
    pub shape: Vec<u64>,
    /// Product of `shape`.
    pub capacity: u64,
    /// Number of admitted domain members (`== capacity` for compact; `<= capacity` for masked).
    pub active_count: u64,
    /// LSB-first packed validity bitmask for `Masked` views; `None` for `Compact`.
    pub mask_bits: Option<Vec<u8>>,
    /// SHA-256 digest of `mask_bits` for `Masked` views; `None` for `Compact`.
    pub mask_digest: Option<[u8; 32]>,
    /// Monotonic logical content version, checked independently of device residency.
    pub semantic_version: u64,
    /// Whether this view permits writes / writeback.
    pub writable: bool,
}

impl ScalarFieldViewDescriptor {
    /// Build and validate a scalar field descriptor directly from semantic domain metadata.
    ///
    /// # Errors
    /// Rejects non-scalar elements (including mapping points `#4460` and packed words `#4458`),
    /// mapping domains (`#4460`), non-positional masked domains, zero semantic versions,
    /// and overflowing shapes or byte counts.
    pub fn from_domain(
        types: &TypeTable,
        domain: &SpaceRef,
        element: TypeId,
        layout: FieldLayout,
        field_id: u64,
        semantic_version: u64,
        writable: bool,
    ) -> Result<Self, ScalarFieldViewError> {
        if semantic_version == 0 {
            return Err(ScalarFieldViewError::InvalidSemanticVersion);
        }
        let kind = compact_scalar_field_kind(types, element)
            .ok_or(ScalarFieldViewError::UnsupportedElement)?;
        if space_mapping::is_mapping_ref(domain, types) {
            return Err(ScalarFieldViewError::MappingDomain);
        }
        let (shape, capacity, active_count, mask_bits, mask_digest) = match layout {
            FieldLayout::Compact => {
                let Ok(Some(spec)) = types.resolve_space_ref_domain_readonly(domain) else {
                    return Err(ScalarFieldViewError::NotPositional);
                };
                let metrics = spec
                    .metrics_with_budget(types, EXACT_COUNT_BUDGET)
                    .map_err(|_| ScalarFieldViewError::LayoutInvalid)?;
                let SpaceCardinality::Exact(count) = metrics.cardinality else {
                    return Err(ScalarFieldViewError::LayoutInvalid);
                };
                let count_u64 = count
                    .to_u128()
                    .and_then(|v| u64::try_from(v).ok())
                    .ok_or(ScalarFieldViewError::LayoutInvalid)?;
                count_u64
                    .checked_mul(kind.elem_bytes())
                    .ok_or(ScalarFieldViewError::LayoutInvalid)?;
                (vec![count_u64], count_u64, count_u64, None, None)
            }
            FieldLayout::Masked => {
                let masked =
                    masked_field_domain_layout(types, domain, kind).map_err(|err| match err {
                        MaskedFieldDomainError::MappingDomain => {
                            ScalarFieldViewError::MappingDomain
                        }
                        MaskedFieldDomainError::NotPositional => {
                            ScalarFieldViewError::NotPositional
                        }
                        MaskedFieldDomainError::LayoutInvalid => {
                            ScalarFieldViewError::LayoutInvalid
                        }
                    })?;
                let active = masked
                    .mask_bits
                    .iter()
                    .map(|byte| u64::from(byte.count_ones()))
                    .sum();
                let digest = handroll::sha256(&masked.mask_bits);
                (
                    masked.shape,
                    masked.capacity,
                    active,
                    Some(masked.mask_bits),
                    Some(digest),
                )
            }
        };
        let domain_digest =
            compute_domain_digest(domain, layout, kind, &shape, active_count, mask_digest);
        Ok(Self {
            field_id,
            domain_digest,
            layout,
            kind,
            shape,
            capacity,
            active_count,
            mask_bits,
            mask_digest,
            semantic_version,
            writable,
        })
    }

    /// Checked total byte length of the backing scalar buffer.
    #[must_use]
    pub fn byte_len(&self) -> Option<u64> {
        self.capacity.checked_mul(self.kind.elem_bytes())
    }

    /// Whether the rectangular position `pos` is admitted (`true`) or a masked hole (`false`).
    #[must_use]
    pub fn is_active_position(&self, pos: u64) -> bool {
        if pos >= self.capacity {
            return false;
        }
        match &self.mask_bits {
            None => true,
            Some(bits) => {
                let Ok(idx) = usize::try_from(pos) else {
                    return false;
                };
                bits.get(idx >> 3)
                    .is_some_and(|byte| (byte >> (idx & 7)) & 1 == 1)
            }
        }
    }

    /// Validate that an existing backing tensor's shape matches rank and every extent exactly.
    ///
    /// Equal product capacities with different ranks or axis orders are rejected.
    ///
    /// # Errors
    /// Returns [`ScalarFieldViewError::ShapeMismatch`] when `backing_shape != self.shape`.
    pub fn validate_backing_shape(
        &self,
        backing_shape: &[u64],
    ) -> Result<(), ScalarFieldViewError> {
        if backing_shape != self.shape.as_slice() {
            return Err(ScalarFieldViewError::ShapeMismatch {
                expected: self.shape.clone(),
                found: backing_shape.to_vec(),
            });
        }
        Ok(())
    }

    /// Validate a rectangular observation record's `valid` mask against the domain bits.
    ///
    /// Admitted zero values stay valid as long as `valid[pos] == true`; excluded holes
    /// must carry `valid[pos] == false`.
    ///
    /// # Errors
    /// Returns length mismatch or the first disagreeing position.
    pub fn validate_mask_bools(&self, valid_mask: &[bool]) -> Result<(), ScalarFieldViewError> {
        let found = u64::try_from(valid_mask.len()).unwrap_or(u64::MAX);
        if found != self.capacity {
            return Err(ScalarFieldViewError::MaskLengthMismatch {
                expected: self.capacity,
                found,
            });
        }
        if self.mask_bits.is_none() {
            return Ok(());
        }
        for (idx, &actual) in valid_mask.iter().enumerate() {
            let pos = u64::try_from(idx).unwrap_or(u64::MAX);
            let expected = self.is_active_position(pos);
            if actual != expected {
                return Err(ScalarFieldViewError::MaskDisagreement {
                    position: pos,
                    expected,
                    found: actual,
                });
            }
        }
        Ok(())
    }

    /// Project the descriptor's backing shape into a device-program [`BufferVersion`].
    #[must_use]
    pub fn to_buffer_version(&self, version: u32, element_ty: MirType) -> BufferVersion {
        BufferVersion {
            version,
            element_ty,
            element_count: self.capacity,
            shape: Some(self.shape.clone()),
            reduced_projection: None,
        }
    }

    /// Compute a read-only snapshot descriptor preserving the current `semantic_version`.
    #[must_use]
    pub fn as_snapshot(&self) -> Self {
        let mut snap = self.clone();
        snap.writable = false;
        snap
    }

    /// Advance `semantic_version` by one after a write or swap.
    ///
    /// # Errors
    /// Returns [`ScalarFieldViewError::InvalidSemanticVersion`] on overflow.
    pub fn next_version(&self) -> Result<Self, ScalarFieldViewError> {
        let next = self
            .semantic_version
            .checked_add(1)
            .ok_or(ScalarFieldViewError::InvalidSemanticVersion)?;
        let mut updated = self.clone();
        updated.semantic_version = next;
        Ok(updated)
    }

    /// SHA-256 digest of the complete field contract (excluding any live handles).
    #[must_use]
    pub fn contract_digest(&self) -> [u8; 32] {
        let mut bytes = Vec::with_capacity(64 + self.shape.len() * 8);
        bytes.extend_from_slice(b"faber:scalar-field-view:v1");
        bytes.extend_from_slice(&self.field_id.to_le_bytes());
        bytes.extend_from_slice(&self.domain_digest);
        bytes.push(match self.layout {
            FieldLayout::Compact => 0,
            FieldLayout::Masked => 1,
        });
        bytes.push(kind_tag(self.kind));
        bytes.extend_from_slice(&(self.shape.len() as u64).to_le_bytes());
        for &dim in &self.shape {
            bytes.extend_from_slice(&dim.to_le_bytes());
        }
        bytes.extend_from_slice(&self.capacity.to_le_bytes());
        bytes.extend_from_slice(&self.active_count.to_le_bytes());
        match self.mask_digest {
            Some(digest) => {
                bytes.push(1);
                bytes.extend_from_slice(&digest);
            }
            None => bytes.push(0),
        }
        bytes.extend_from_slice(&self.semantic_version.to_le_bytes());
        bytes.push(u8::from(self.writable));
        handroll::sha256(&bytes)
    }
}

fn kind_tag(kind: CompactScalarFieldKind) -> u8 {
    match kind {
        CompactScalarFieldKind::F32 => 1,
        CompactScalarFieldKind::F64 => 2,
        CompactScalarFieldKind::I32 => 3,
        CompactScalarFieldKind::I64 => 4,
        CompactScalarFieldKind::U8 => 5,
        CompactScalarFieldKind::U32 => 6,
        CompactScalarFieldKind::U64 => 7,
        CompactScalarFieldKind::Bool => 8,
    }
}

fn compute_domain_digest(
    domain: &SpaceRef,
    layout: FieldLayout,
    kind: CompactScalarFieldKind,
    shape: &[u64],
    active_count: u64,
    mask_digest: Option<[u8; 32]>,
) -> [u8; 32] {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"faber:field-domain:v1");
    // Include the canonical domain identity debug spelling so distinct named spaces
    // with identical extents and masks still produce distinct digests.
    bytes.extend_from_slice(format!("{domain:?}").as_bytes());
    bytes.push(0);
    bytes.push(match layout {
        FieldLayout::Compact => 0,
        FieldLayout::Masked => 1,
    });
    bytes.push(kind_tag(kind));
    bytes.extend_from_slice(&(shape.len() as u64).to_le_bytes());
    for &dim in shape {
        bytes.extend_from_slice(&dim.to_le_bytes());
    }
    bytes.extend_from_slice(&active_count.to_le_bytes());
    if let Some(digest) = mask_digest {
        bytes.push(1);
        bytes.extend_from_slice(&digest);
    } else {
        bytes.push(0);
    }
    handroll::sha256(&bytes)
}

#[cfg(test)]
#[path = "field_view_test.rs"]
mod field_view_test;
