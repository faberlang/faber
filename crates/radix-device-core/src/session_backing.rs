//! Backing transfers and ordinary resident bindings shared by device-session callers.

use std::borrow::Cow;
use std::time::Instant;

use crate::error::HostError;
use crate::runtime::{Layout, LayoutKind};
use crate::session::{DeviceSession, SessionHandle};

/// Host backing facts and typed little-endian bytes, independent of the caller's value model.
pub trait BackingSource {
    fn byte_len(&self) -> u64;
    fn is_deferred_zeros(&self) -> bool;

    /// Access the matching whole-backing representation, if available. A caller that must
    /// convert the element encoding returns `None` and supplies a fallback to the transfer.
    fn with_typed_bytes<R>(&self, use_bytes: impl FnOnce(Cow<'_, [u8]>) -> R) -> Option<R>;

    /// Backing buffer byte alignment when known by the caller (`None` if unreported).
    fn byte_align(&self) -> Option<u64> {
        None
    }
}

/// Session and caller-owned measurements shared by typed and fallback writes.
pub struct BackingTransfer<'a> {
    pub session: &'a mut DeviceSession,
    pub write_api_ns: &'a mut u64,
    pub peak_staging_bytes: &'a mut usize,
    pub settlement_proven: &'a mut bool,
}

/// Binding facts after the caller handles placement moves and streamed backings.
pub struct ResidentBinding<'a, Resolve> {
    pub layout: &'a Layout,
    /// Token of the existing mirror and whether its device copy is current.
    pub marker: Option<(u64, bool)>,
    pub resolve: Resolve,
}

/// Transfer work done by one binding, for caller-side accounting.
pub enum BindingTransfer {
    Reused,
    Reuploaded { typed: bool },
    FirstUse { typed: bool, cleared: bool },
}

/// Static backing layout for a bounded scalar domain-indexed field view (`#4459`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FieldViewLayoutKind {
    /// Dense 1-D storage indexed by receiving-domain compact ordinal (`[len]`).
    Compact,
    /// Rectangular base storage paired with an authoritative validity mask (`shape`).
    Masked,
}

/// Native dense scalar element kinds admitted across the device field session ABI.
///
/// For ordinary scalar fields (`mapping_payload: None`) all eight kinds are valid.
/// For bounded mapping-point fields (`mapping_payload: Some(_)`), only unsigned
/// fixed-width carriers (`U8`, `U32`, `U64`) are admitted (`#4444`, `#4460`).
/// Boxed/widened elements, arbitrary-precision host handles (`inf`/closures), and
/// bit-packed sub-byte words (`#4458`) are excluded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarFieldElem {
    F32,
    F64,
    I32,
    I64,
    U8,
    U32,
    U64,
    Bool,
}

impl ScalarFieldElem {
    /// Element storage width in bytes.
    #[must_use]
    pub const fn elem_bytes(self) -> u64 {
        match self {
            Self::U8 | Self::Bool => 1,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }

    /// Required element alignment in bytes.
    #[must_use]
    pub const fn elem_align(self) -> u64 {
        self.elem_bytes()
    }

    /// Total distinct bit patterns representable by an unsigned mapping carrier.
    #[must_use]
    pub const fn unsigned_carrier_capacity(self) -> Option<u128> {
        match self {
            Self::U8 => Some(1_u128 << 8),
            Self::U32 => Some(1_u128 << 32),
            Self::U64 => Some(1_u128 << 64),
            Self::F32 | Self::F64 | Self::I32 | Self::I64 | Self::Bool => None,
        }
    }
}

/// Handle-free canonical ordinal payload contract for a bounded finite mapping point
/// stored in a fixed-width dense unsigned field element (`#4444`, `#4460`).
///
/// Carries only exact arithmetic bounds and a SHA-256 identity digest — never host
/// closures, arbitrary-precision (`inf`) handles, or live pointers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MappingPayloadContract {
    /// SHA-256 digest of the canonical mapping point space identity
    /// (space identity, input count, output radix, carrier width, and digit order).
    pub payload_digest: [u8; 32],
    /// Exclusive upper bound on canonical ordinals when unused bit patterns exist
    /// (`1..=u64::MAX`), or `0` when every bit pattern of `elem` is canonical.
    pub cardinality_limit: u64,
    /// Exact number of admitted input points (`|domain|`).
    pub input_count: u64,
    /// Exact output radix (`|codomain|`).
    pub output_radix: u128,
}

impl MappingPayloadContract {
    /// Validate that `elem` is an admitted unsigned carrier wide enough for this payload.
    ///
    /// # Errors
    /// Returns [`FieldBindingError::UnsupportedMappingCarrier`] for signed, float, or bool
    /// kinds, or [`FieldBindingError::InvalidLayout`] if `cardinality_limit` does not fit
    /// strictly below the carrier's full bit-pattern capacity.
    pub const fn validate_elem(self, elem: ScalarFieldElem) -> Result<(), FieldBindingError> {
        let Some(capacity) = elem.unsigned_carrier_capacity() else {
            return Err(FieldBindingError::UnsupportedMappingCarrier { elem });
        };
        if self.cardinality_limit != 0 && (self.cardinality_limit as u128) >= capacity {
            return Err(FieldBindingError::InvalidLayout(
                "mapping cardinality_limit must be strictly below carrier capacity (use 0 for full range)",
            ));
        }
        Ok(())
    }

    /// Test whether a raw ordinal fits the canonical mapping range.
    #[must_use]
    pub const fn is_canonical_ordinal(self, raw: u64) -> bool {
        self.cardinality_limit == 0 || raw < self.cardinality_limit
    }

    /// Validate that every little-endian element in `bytes` carries a canonical ordinal.
    ///
    /// Returns `Ok(())` in O(1) when `cardinality_limit == 0` (full carrier range valid).
    ///
    /// # Errors
    /// Rejects unsupported carriers, misaligned byte lengths, and the first ordinal
    /// `>= cardinality_limit`.
    pub fn validate_payload_bytes(
        self,
        elem: ScalarFieldElem,
        bytes: &[u8],
    ) -> Result<(), FieldBindingError> {
        self.validate_elem(elem)?;
        let width = elem.elem_bytes();
        if !(bytes.len() as u64).is_multiple_of(width) {
            return Err(FieldBindingError::InvalidLayout(
                "mapping payload byte length is not a multiple of carrier width",
            ));
        }
        let limit = self.cardinality_limit;
        if limit == 0 {
            return Ok(());
        }
        match elem {
            ScalarFieldElem::U8 => {
                for (index, &byte) in bytes.iter().enumerate() {
                    let value = u64::from(byte);
                    if value >= limit {
                        return Err(FieldBindingError::NonCanonicalPayload {
                            index: index as u64,
                            value,
                            limit,
                        });
                    }
                }
            }
            ScalarFieldElem::U32 => {
                for (index, chunk) in bytes.chunks_exact(4).enumerate() {
                    let value =
                        u64::from(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                    if value >= limit {
                        return Err(FieldBindingError::NonCanonicalPayload {
                            index: index as u64,
                            value,
                            limit,
                        });
                    }
                }
            }
            ScalarFieldElem::U64 => {
                for (index, chunk) in bytes.chunks_exact(8).enumerate() {
                    let value = u64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]);
                    if value >= limit {
                        return Err(FieldBindingError::NonCanonicalPayload {
                            index: index as u64,
                            value,
                            limit,
                        });
                    }
                }
            }
            ScalarFieldElem::F32
            | ScalarFieldElem::F64
            | ScalarFieldElem::I32
            | ScalarFieldElem::I64
            | ScalarFieldElem::Bool => {
                return Err(FieldBindingError::UnsupportedMappingCarrier { elem });
            }
        }
        Ok(())
    }
}

/// Opaque semantic identity and layout stamp stored alongside a resident field mirror.
///
/// `semantic_version` is validated independently of the physical `SessionHandle` and
/// device-current residency bit, so stale descriptors cannot silently alias an updated
/// or swapped backing buffer.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FieldResidencyStamp {
    pub field_id: u64,
    pub domain_digest: [u8; 32],
    pub layout: FieldViewLayoutKind,
    pub elem: ScalarFieldElem,
    pub shape: Vec<u64>,
    pub active_count: u64,
    pub mask_digest: Option<[u8; 32]>,
    pub mapping_payload: Option<MappingPayloadContract>,
    pub semantic_version: u64,
}

/// Validated bounded scalar or mapping-point field view descriptor passed to device
/// parameter binding.
///
/// Carries only domain/layout/payload metadata and semantic versioning — never live
/// pointers, closures, or arbitrary-precision host handles (`#4445`, `#4460`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FieldViewDescriptor {
    pub field_id: u64,
    pub domain_digest: [u8; 32],
    pub layout: FieldViewLayoutKind,
    pub elem: ScalarFieldElem,
    pub shape: Vec<u64>,
    pub active_count: u64,
    pub mask_digest: Option<[u8; 32]>,
    pub mapping_payload: Option<MappingPayloadContract>,
    pub semantic_version: u64,
    pub writable: bool,
}

/// Pre-dispatch validation failures for bounded scalar and mapping-point field binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldBindingError {
    /// Descriptor shape, mask presence, active count, version, or byte count is invalid.
    InvalidLayout(&'static str),
    /// A resident backing expected by the descriptor is absent or released.
    MissingBacking { field_id: u64 },
    /// Field identity does not match the resident stamp.
    FieldIdMismatch { expected: u64, found: u64 },
    /// Domain identity digest does not match (equal extents never grant compatibility).
    DomainMismatch,
    /// Compact vs masked layout does not match.
    LayoutMismatch {
        expected: FieldViewLayoutKind,
        found: FieldViewLayoutKind,
    },
    /// Element kind does not match.
    ElementMismatch {
        expected: ScalarFieldElem,
        found: ScalarFieldElem,
    },
    /// Exact rank and per-axis extents do not match.
    ShapeMismatch { expected: Vec<u64>, found: Vec<u64> },
    /// Active member count does not match.
    ActiveCountMismatch { expected: u64, found: u64 },
    /// Masked validity digest does not match.
    MaskMismatch,
    /// Mapping-point payload contract does not match the resident stamp.
    PayloadMismatch,
    /// Mapping-point field carrier is not an admitted unsigned fixed-width integer.
    UnsupportedMappingCarrier { elem: ScalarFieldElem },
    /// Backing contains a raw mapping ordinal outside the canonical range.
    NonCanonicalPayload { index: u64, value: u64, limit: u64 },
    /// Backing buffer alignment does not satisfy the element carrier requirement.
    AlignmentMismatch { expected: u64, found: u64 },
    /// Backing byte length does not equal `element_count * elem_bytes`.
    ByteLengthMismatch { expected: u64, found: u64 },
    /// Semantic version disagrees with the live stamp, even if the handle is resident.
    StaleDescriptor { expected: u64, found: u64 },
    /// Writeback was requested through a read-only or snapshot descriptor.
    ReadOnlyWrite { field_id: u64 },
    /// Semantic version cannot advance without overflowing `u64`.
    VersionOverflow { field_id: u64 },
}

impl FieldViewDescriptor {
    /// Checked dense element count (product of `shape`).
    #[must_use]
    pub fn element_count(&self) -> Option<u64> {
        if self.shape.is_empty() {
            return None;
        }
        self.shape
            .iter()
            .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
    }

    /// Checked backing byte length (`element_count * elem.elem_bytes()`).
    #[must_use]
    pub fn byte_len(&self) -> Option<u64> {
        self.element_count()?.checked_mul(self.elem.elem_bytes())
    }

    /// Project the immutable residency stamp matching this descriptor.
    #[must_use]
    pub fn stamp(&self) -> FieldResidencyStamp {
        FieldResidencyStamp {
            field_id: self.field_id,
            domain_digest: self.domain_digest,
            layout: self.layout,
            elem: self.elem,
            shape: self.shape.clone(),
            active_count: self.active_count,
            mask_digest: self.mask_digest,
            mapping_payload: self.mapping_payload,
            semantic_version: self.semantic_version,
        }
    }

    /// Validate internal layout invariants before binding or dispatch.
    ///
    /// # Errors
    /// Returns [`FieldBindingError::InvalidLayout`] for malformed shape, mask,
    /// version, active count, or byte-length overflow, and carrier errors for
    /// invalid mapping-point payloads.
    pub fn validate(&self) -> Result<(), FieldBindingError> {
        if self.semantic_version == 0 {
            return Err(FieldBindingError::InvalidLayout(
                "semantic_version must be nonzero",
            ));
        }
        if let Some(payload) = self.mapping_payload {
            payload.validate_elem(self.elem)?;
        }
        if self.shape.is_empty() {
            return Err(FieldBindingError::InvalidLayout("shape must be non-empty"));
        }
        let count = self
            .element_count()
            .ok_or(FieldBindingError::InvalidLayout(
                "shape product overflows u64",
            ))?;
        if self.byte_len().is_none() {
            return Err(FieldBindingError::InvalidLayout(
                "backing byte length overflows u64",
            ));
        }
        match self.layout {
            FieldViewLayoutKind::Compact => {
                if self.shape.len() != 1 {
                    return Err(FieldBindingError::InvalidLayout(
                        "compact field view shape must be rank 1",
                    ));
                }
                if self.active_count != count {
                    return Err(FieldBindingError::InvalidLayout(
                        "compact field active_count must equal shape length",
                    ));
                }
                if self.mask_digest.is_some() {
                    return Err(FieldBindingError::InvalidLayout(
                        "compact field view must not carry a mask digest",
                    ));
                }
            }
            FieldViewLayoutKind::Masked => {
                if self.active_count > count {
                    return Err(FieldBindingError::InvalidLayout(
                        "masked field active_count exceeds capacity",
                    ));
                }
                if self.mask_digest.is_none() {
                    return Err(FieldBindingError::InvalidLayout(
                        "masked field view requires a mask digest",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Validate this descriptor and backing byte length against a resident stamp.
    ///
    /// Semantic version is checked independently of physical residency so a stale
    /// descriptor fails even when the underlying device handle is still live and current.
    ///
    /// # Errors
    /// Returns the first mismatch discovered.
    pub fn validate_against_resident(
        &self,
        resident: &FieldResidencyStamp,
        backing_bytes: u64,
    ) -> Result<(), FieldBindingError> {
        self.validate()?;
        if self.field_id != resident.field_id {
            return Err(FieldBindingError::FieldIdMismatch {
                expected: resident.field_id,
                found: self.field_id,
            });
        }
        if self.domain_digest != resident.domain_digest {
            return Err(FieldBindingError::DomainMismatch);
        }
        if self.layout != resident.layout {
            return Err(FieldBindingError::LayoutMismatch {
                expected: resident.layout,
                found: self.layout,
            });
        }
        if self.elem != resident.elem {
            return Err(FieldBindingError::ElementMismatch {
                expected: resident.elem,
                found: self.elem,
            });
        }
        if self.shape != resident.shape {
            return Err(FieldBindingError::ShapeMismatch {
                expected: resident.shape.clone(),
                found: self.shape.clone(),
            });
        }
        if self.active_count != resident.active_count {
            return Err(FieldBindingError::ActiveCountMismatch {
                expected: resident.active_count,
                found: self.active_count,
            });
        }
        if self.mask_digest != resident.mask_digest {
            return Err(FieldBindingError::MaskMismatch);
        }
        if self.mapping_payload != resident.mapping_payload {
            return Err(FieldBindingError::PayloadMismatch);
        }
        let expected_bytes = self.byte_len().ok_or(FieldBindingError::InvalidLayout(
            "backing byte length overflows u64",
        ))?;
        if backing_bytes != expected_bytes {
            return Err(FieldBindingError::ByteLengthMismatch {
                expected: expected_bytes,
                found: backing_bytes,
            });
        }
        if self.semantic_version != resident.semantic_version {
            return Err(FieldBindingError::StaleDescriptor {
                expected: resident.semantic_version,
                found: self.semantic_version,
            });
        }
        Ok(())
    }

    /// Return a writable-checked descriptor with `semantic_version` incremented by one.
    ///
    /// # Errors
    /// Returns [`FieldBindingError::ReadOnlyWrite`] for read-only/snapshot views or
    /// [`FieldBindingError::VersionOverflow`] at `u64::MAX`.
    pub fn advance_version(&self) -> Result<Self, FieldBindingError> {
        if !self.writable {
            return Err(FieldBindingError::ReadOnlyWrite {
                field_id: self.field_id,
            });
        }
        let next =
            self.semantic_version
                .checked_add(1)
                .ok_or(FieldBindingError::VersionOverflow {
                    field_id: self.field_id,
                })?;
        let mut updated = self.clone();
        updated.semantic_version = next;
        Ok(updated)
    }
}

/// Result of binding a validated scalar field view over a session backing.
pub struct BoundFieldTransfer {
    pub handle: SessionHandle,
    pub transfer: BindingTransfer,
    pub stamp: FieldResidencyStamp,
}

impl BackingTransfer<'_> {
    /// Make the backing device-current and return its session handle and transfer work.
    /// `resolve` looks up a live allocation for a residency marker (possibly forwarded).
    /// The caller registers new handles in its own residency table. Rebinding the same
    /// current handle must not replace the marker: its host twin may be stale. `mark_current`
    /// publishes a device-current/host-current marker after a transfer or token move. The
    /// fallback uploads either explicit slab shares (when supplied) or an encoded whole backing.
    ///
    /// # Errors
    ///
    /// Propagates session failures through `device_error` and encoding failures from `fallback`.
    pub fn bind<E>(
        &mut self,
        binding: ResidentBinding<'_, impl FnOnce(u64) -> Option<(SessionHandle, LayoutKind)>>,
        source: &impl BackingSource,
        mark_current: impl FnOnce(u64),
        device_error: impl Fn(&HostError) -> E,
        fallback: impl FnOnce(&mut Self, SessionHandle, Option<&[u64]>) -> Result<bool, E>,
    ) -> Result<(SessionHandle, BindingTransfer), E> {
        let resident = binding.marker.and_then(|(token, current)| {
            (binding.resolve)(token).map(|(handle, layout)| (token, current, handle, layout))
        });
        let (handle, transfer) = match resident {
            Some((token, true, handle, _)) => {
                if token != handle.id() {
                    mark_current(handle.id());
                }
                return Ok((handle, BindingTransfer::Reused));
            }
            Some((_, false, handle, layout)) => {
                let typed = self.upload(handle, layout, source, &device_error, fallback)?;
                (handle, BindingTransfer::Reuploaded { typed })
            }
            None => {
                let (handle, typed, cleared) =
                    self.allocate(binding.layout, source, device_error, fallback)?;
                (handle, BindingTransfer::FirstUse { typed, cleared })
            }
        };
        mark_current(handle.id());
        Ok((handle, transfer))
    }

    /// Validate a bounded scalar field descriptor and its backing before delegating to
    /// [`Self::bind`].
    ///
    /// When `source` is `None`, or when `resident_stamp` mismatches `descriptor` (including
    /// a stale `semantic_version` on an otherwise live resident mirror), this returns an
    /// error before allocating or uploading any bytes.
    ///
    /// # Errors
    /// Propagates validation/missing-backing errors via `field_error`, session failures via
    /// `device_error`, and encoding failures from `fallback`.
    #[allow(clippy::too_many_arguments)]
    pub fn bind_field<E>(
        &mut self,
        descriptor: &FieldViewDescriptor,
        resident_stamp: Option<&FieldResidencyStamp>,
        binding: ResidentBinding<'_, impl FnOnce(u64) -> Option<(SessionHandle, LayoutKind)>>,
        source: Option<&impl BackingSource>,
        mark_current: impl FnOnce(u64),
        field_error: impl FnOnce(FieldBindingError) -> E,
        device_error: impl Fn(&HostError) -> E,
        fallback: impl FnOnce(&mut Self, SessionHandle, Option<&[u64]>) -> Result<bool, E>,
    ) -> Result<BoundFieldTransfer, E> {
        if let Err(error) = descriptor.validate() {
            return Err(field_error(error));
        }
        let Some(source) = source else {
            return Err(field_error(FieldBindingError::MissingBacking {
                field_id: descriptor.field_id,
            }));
        };
        let expected_bytes = match descriptor.byte_len() {
            Some(bytes) => bytes,
            None => {
                return Err(field_error(FieldBindingError::InvalidLayout(
                    "backing byte length overflows u64",
                )));
            }
        };
        if let Some(align) = source.byte_align() {
            let required = descriptor.elem.elem_align();
            if align == 0
                || !align.is_power_of_two()
                || align < required
                || !align.is_multiple_of(required)
            {
                return Err(field_error(FieldBindingError::AlignmentMismatch {
                    expected: required,
                    found: align,
                }));
            }
        }
        let backing_bytes = source.byte_len();
        if let Some(stamp) = resident_stamp {
            if let Err(error) = descriptor.validate_against_resident(stamp, backing_bytes) {
                return Err(field_error(error));
            }
        } else if backing_bytes != expected_bytes {
            return Err(field_error(FieldBindingError::ByteLengthMismatch {
                expected: expected_bytes,
                found: backing_bytes,
            }));
        }
        // Validate canonical mapping-point ordinals before any allocation or upload.
        // Already-resident current mirrors skip the host scan to preserve zero hot-loop reads.
        let already_current = resident_stamp.is_some() && matches!(binding.marker, Some((_, true)));
        if let Some(payload) = descriptor.mapping_payload
            && !already_current
            && !source.is_deferred_zeros()
        {
            match source
                .with_typed_bytes(|bytes| payload.validate_payload_bytes(descriptor.elem, &bytes))
            {
                Some(Ok(())) => {}
                Some(Err(error)) => return Err(field_error(error)),
                None if payload.cardinality_limit != 0 => {
                    return Err(field_error(FieldBindingError::InvalidLayout(
                        "mapping payload requires typed bytes for canonicality check",
                    )));
                }
                None => {}
            }
        }
        let (handle, transfer) =
            self.bind(binding, source, mark_current, device_error, fallback)?;
        Ok(BoundFieldTransfer {
            handle,
            transfer,
            stamp: descriptor.stamp(),
        })
    }

    /// Allocate for the requested layout and upload the backing, or use the device clear for
    /// eligible deferred zeros. Return the handle, typed-encoding flag, and device-clear flag.
    ///
    /// # Errors
    ///
    /// Propagates allocation or upload failures. Releases the new handle on upload error.
    pub fn allocate<E>(
        &mut self,
        layout: &Layout,
        source: &impl BackingSource,
        device_error: impl Fn(&HostError) -> E,
        fallback: impl FnOnce(&mut Self, SessionHandle, Option<&[u64]>) -> Result<bool, E>,
    ) -> Result<(SessionHandle, bool, bool), E> {
        if layout.clears_deferred_zeros() && source.is_deferred_zeros() {
            *self.settlement_proven = false;
            let handle = match layout {
                Layout::Replica { forced_by: None } => self.session.alloc_zeroed(source.byte_len()),
                _ => self
                    .session
                    .alloc_laid_out_zeroed(source.byte_len(), layout),
            }
            .map_err(|e| device_error(&e))?;
            return Ok((handle, true, true));
        }
        let handle = match layout {
            Layout::Replica { forced_by: None } => self.session.alloc(source.byte_len()),
            _ => self.session.alloc_laid_out(source.byte_len(), layout),
        }
        .map_err(|e| device_error(&e))?;
        match self.upload(handle, layout.kind(), source, &device_error, fallback) {
            Ok(typed) => Ok((handle, typed, false)),
            Err(error) => {
                self.session.release(handle).ok();
                Err(error)
            }
        }
    }

    fn upload<E>(
        &mut self,
        handle: SessionHandle,
        layout: LayoutKind,
        source: &impl BackingSource,
        device_error: impl Fn(&HostError) -> E,
        fallback: impl FnOnce(&mut Self, SessionHandle, Option<&[u64]>) -> Result<bool, E>,
    ) -> Result<bool, E> {
        let shares = (layout == LayoutKind::Slab)
            .then(|| self.session.placement_of(handle))
            .flatten()
            .map(|row| row.shares);
        let expected_bytes = source.byte_len();
        if shares.is_none()
            && let Some(Some(result)) = source.with_typed_bytes(|bytes| {
                if bytes.len() as u64 != expected_bytes {
                    return None;
                }
                if matches!(bytes, Cow::Owned(_)) {
                    *self.peak_staging_bytes = (*self.peak_staging_bytes).max(bytes.len());
                }
                Some(self.write(handle, 0, &bytes))
            })
        {
            result.map_err(|e| device_error(&e))?;
            return Ok(true);
        }
        fallback(self, handle, shares.as_deref())
    }

    /// Write a range and account for time inside the session API, even on error.
    ///
    /// # Errors
    ///
    /// Returns the session's write error unchanged.
    pub fn write(
        &mut self,
        handle: SessionHandle,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), HostError> {
        let start = Instant::now();
        let result = self.session.write(handle, offset, bytes);
        *self.write_api_ns = self
            .write_api_ns
            .saturating_add(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
        result
    }
}
