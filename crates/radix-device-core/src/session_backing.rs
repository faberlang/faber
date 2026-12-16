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
