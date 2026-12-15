//! Host interface for copying, dispatching, and observing placement buffers.
//!
//! This module owns the ordering/error vocabulary, not buffer allocation, kernel compilation,
//! binding reflection, or a device queue. `crate::device_program` describes planned launches;
//! a host-specific consumer supplies the resources and implements [`PlacementHost`]. Resource
//! compatibility is a caller/implementation contract: the associated types alone do not prove
//! that buffers, bindings, and kernels belong to one host or have matching layouts.
//!
//! Calls borrow existing resources and return [`PlacementError`] on failure. No method has a
//! default implementation; this file performs no copies, launches, I/O, or diagnostics itself.
//! Implementations own those effects and must preserve copy-in/dispatch/readback ordering.
//! [`PlacementHost::sync`] is a device-local barrier, not a prerequisite for host readback:
//! readback itself waits for completion. The trait defines no rollback or automatic retry on
//! error, and implementing it is not evidence of physical device execution.

/// Placement execution contract: every host must implement these four
/// operations with the ordering guarantees and error categories below.
///
/// Allocation, compilation, and resource ownership are implementation-specific. Callers must
/// use compatible resources from the intended host, with binding slots, layouts, and access
/// modes matching the kernel signature. An empty binding slice is meaningful only for a
/// kernel requiring no bindings; an empty buffer is not an absent-resource sentinel.
///
/// Implementations must not retain borrowed Rust references beyond a call. Deferred work must
/// instead retain its own valid resources and satisfy the documented visibility guarantees.
/// `Err` does not promise unchanged buffers: in particular, a failed dispatch can have written
/// partial output. Recovery/recreation policy belongs to the caller and host implementation.
///
/// # Associated types
///
/// Each associated type models a concept that every host must provide:
///
/// | Type               | Concept                                            |
/// |--------------------|----------------------------------------------------|
/// | `HostBuffer`       | Buffer whose data lives in host-accessible memory   |
/// | `DeviceBuffer`     | Buffer whose data lives in device-accessible memory |
/// | `CompiledKernel`   | A kernel that has been compiled and is ready to run |
/// | `BufferBinding`    | A binding from a buffer slot to a concrete buffer   |
pub trait PlacementHost {
    /// Host-accessible storage, including the implementation's size/type description.
    /// Its contents are the source of `copy_in` and destination of `readback`.
    type HostBuffer;

    /// Storage accessible to the execution device; it need not use a separate address space.
    /// Allocation and lifetime management are outside this trait.
    type DeviceBuffer;

    /// Kernel reference and signature information used for dispatch.
    /// Compilation is external to this trait; an unresolved reference may yield `KernelNotFound`.
    type CompiledKernel;

    /// A concrete buffer and the kernel slot/access description that binds it.
    /// The host must be able to access writable outputs through a mutable binding borrow.
    type BufferBinding;

    /// Copy data from a host buffer to a device buffer.
    ///
    /// # Preconditions
    ///
    /// * `buffer` is materialized in host-accessible memory.
    /// * `device_buffer` exists on the device with a size and element type
    ///   matching `buffer`.
    ///
    /// # Postconditions
    ///
    /// * The device buffer holds a copy of the host data.
    /// * The host may mutate or drop the source buffer without affecting the
    ///   device buffer.
    ///
    /// # Ordering
    ///
    /// Must complete before any [`dispatch`](Self::dispatch) that uses the
    /// target `device_buffer`.
    ///
    /// # Errors
    ///
    /// * [`PlacementError::BufferSizeMismatch`] if the host and device
    ///   buffer sizes do not match.
    /// * [`PlacementError::DeviceLost`] if the device is no longer available.
    fn copy_in(
        &mut self,
        buffer: &Self::HostBuffer,
        device_buffer: &mut Self::DeviceBuffer,
    ) -> Result<(), PlacementError>;

    /// Dispatch a compiled kernel with the given buffer bindings.
    ///
    /// The host may mutate buffer contents in place during dispatch (e.g.,
    /// the kernel writes results directly into output buffers). Callers must
    /// pass a mutable binding slice so the host can obtain valid mutable
    /// pointers to buffer memory without forming `*mut` from a shared `&`.
    ///
    /// # Preconditions
    ///
    /// * All input buffers referenced by `bindings` have been initialized by
    ///   [`copy_in`](Self::copy_in) before use.
    /// * `kernel` has been compiled and is ready to execute.
    /// * Bindings cover the required slots with compatible sizes, element layouts,
    ///   and access modes; output buffers remain valid for the operation.
    ///
    /// # Postconditions
    ///
    /// * The kernel has executed on the device.
    /// * Any output buffers referenced by `bindings` contain the kernel's
    ///   results.
    ///
    /// # Ordering
    ///
    /// Must complete before any [`readback`](Self::readback) on the output
    /// buffers.
    ///
    /// # Errors
    ///
    /// * [`PlacementError::KernelNotFound`] if `kernel` has not been
    ///   compiled.
    /// * [`PlacementError::BindingMismatch`] if `bindings` do not match the
    ///   compiled kernel's signature.
    /// * [`PlacementError::RuntimeFailure`] if the kernel reports a
    ///   runtime execution failure. Output buffers may already be partially modified.
    /// * [`PlacementError::DeviceLost`] if the device is no longer available.
    fn dispatch(
        &mut self,
        kernel: &Self::CompiledKernel,
        bindings: &mut [Self::BufferBinding],
    ) -> Result<(), PlacementError>;

    /// Copy data from a device buffer back to a host buffer.
    ///
    /// # Preconditions
    ///
    /// * `device_buffer` holds post-kernel data (or data written by another
    ///   device-side writer).
    /// * `host_buffer` is materialized with a logical size and element layout matching
    ///   `device_buffer`. Spare allocation capacity alone does not establish a size match.
    ///
    /// # Postconditions
    ///
    /// * `host_buffer` holds a copy of the device data.
    /// * The device buffer is unchanged by the read.
    ///
    /// # Ordering
    ///
    /// Implicitly waits for device-side completion before making data
    /// visible to the host; a separate [`sync`](Self::sync) is not required.
    /// This is a data-moving operation, not merely an ordering barrier.
    ///
    /// # Errors
    ///
    /// * [`PlacementError::BufferSizeMismatch`] if the host and device
    ///   buffer sizes do not match.
    /// * [`PlacementError::DeviceLost`] if the device is no longer available.
    fn readback(
        &mut self,
        device_buffer: &Self::DeviceBuffer,
        host_buffer: &mut Self::HostBuffer,
    ) -> Result<(), PlacementError>;

    /// Insert a device-side ordering barrier.
    ///
    /// # Preconditions
    ///
    /// * Prior work to be ordered has already been submitted to this host's device queue.
    ///   Submission need not mean that the device has finished executing that work.
    ///
    /// # Postconditions
    ///
    /// * Subsequent operations on the device are ordered after all prior
    ///   operations.
    ///
    /// # Ordering
    ///
    /// Returns immediately after submitting the barrier. `sync` is a
    /// device-local ordering assertion; it does not block the host and does
    /// not move data. Host-visible waiting is a separate concern.
    ///
    /// # Errors
    ///
    /// * [`PlacementError::SyncTimeout`] if the barrier submission does not
    ///   complete within a host-defined timeout.
    /// * [`PlacementError::DeviceLost`] if the device is no longer available.
    fn sync(&mut self) -> Result<(), PlacementError>;
}

/// Errors that any [`PlacementHost`] implementation may return.
///
/// Placement is failable, not fatal: every placement operation returns a
/// `Result<(), PlacementError>`. The caller decides whether an error is
/// recoverable. The enum carries categories only, not driver messages or retry state;
/// it implements neither automatic recovery nor rollback of partially completed operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlacementError {
    /// The device was lost or disconnected. No placement operation is valid
    /// on a lost device; the host must recreate the device and all resources
    /// before retrying.
    DeviceLost,
    /// The host and device buffer sizes do not match for a copy-in or
    /// readback operation. This is a caller error — fix the buffer
    /// descriptor and retry.
    BufferSizeMismatch,
    /// The kernel referenced by a dispatch operation has not been compiled.
    /// Compile the kernel before dispatching.
    KernelNotFound,
    /// The buffer bindings supplied to a dispatch operation do not match the
    /// compiled kernel's signature (wrong count, wrong types, or wrong
    /// access modes).
    BindingMismatch,
    /// The kernel reported a runtime execution failure, for example a nonzero
    /// status code. This is distinct from `BindingMismatch`, which is detected
    /// before dispatch, and from `KernelNotFound`, which means the kernel
    /// was never compiled. The exact failure reason is host-specific.
    RuntimeFailure,
    /// A sync operation timed out before the barrier was acknowledged.
    /// Timeout configuration and whether retry is safe are host-specific; this
    /// trait does not expose a timeout parameter or cancel submitted work.
    SyncTimeout,
}
