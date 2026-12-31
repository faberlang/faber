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
/// Excludes boxed/widened elements, arbitrary-precision host handles, bit-packed
/// words (`#4458`), and bounded mapping-point elements (`#4460`).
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
    pub semantic_version: u64,
}

/// Validated bounded scalar field view descriptor passed to device parameter binding.
///
/// Carries only domain/layout metadata and semantic versioning — never live pointers
/// or host handles (`#4445`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FieldViewDescriptor {
    pub field_id: u64,
    pub domain_digest: [u8; 32],
    pub layout: FieldViewLayoutKind,
    pub elem: ScalarFieldElem,
    pub shape: Vec<u64>,
    pub active_count: u64,
    pub mask_digest: Option<[u8; 32]>,
    pub semantic_version: u64,
    pub writable: bool,
}

/// Pre-dispatch validation failures for bounded scalar field session binding.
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
            semantic_version: self.semantic_version,
        }
    }

    /// Validate internal layout invariants before binding or dispatch.
    ///
    /// # Errors
    /// Returns [`FieldBindingError::InvalidLayout`] for malformed shape, mask,
    /// version, active count, or byte-length overflow.
    pub fn validate(&self) -> Result<(), FieldBindingError> {
        if self.semantic_version == 0 {
            return Err(FieldBindingError::InvalidLayout(
                "semantic_version must be nonzero",
            ));
        }
        if self.shape.is_empty() {
            return Err(FieldBindingError::InvalidLayout("shape must be non-empty"));
        }
        let count = self
            .element_count()
            .ok_or(FieldBindingError::InvalidLayout(
                "shape product overflows u64",
            ))?;
        let _ = self.byte_len().ok_or(FieldBindingError::InvalidLayout(
            "backing byte length overflows u64",
        ))?;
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
