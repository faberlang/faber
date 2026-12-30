//! Opaque caller-facing lifecycle over one admitted device runtime.
//!
//! Session ids carry no backend payload. The session owns the runtime handles
//! and releases them in reverse creation order on teardown.
//!
//! Failure rule (campaign rules 9 and 13.3): a **recoverable** operation
//! error ([`HostError::is_recoverable`]: out-of-memory, kernel fault,
//! invalid handle, rejected arguments, unsupported operation) is returned
//! to the caller and leaves the session open with every resident buffer
//! intact. Any other error is **fatal**: the runtime state is unknown, so
//! the session releases every handle in reverse creation order and closes.

use crate::backend::DeviceClass;
use crate::device_handle::{DeviceHandle, DeviceHandleKind};
use crate::device_identity::PhysicalDeviceId;
use crate::error::{HostError, HostResult};
use crate::partition::{MemoryBudget, VirtualDevicePartitionId};
use crate::policy::BudgetRequest;
use crate::registry::{DeviceRegistry, DeviceSelection, OpenedDevice};
use crate::runtime::{
    Arg, BUFFER_BINDING_ALIGNMENT_BYTES, DeviceRuntime, InlineWord, LaunchGeometry, LaunchId,
    LaunchSpan, Layout, ModuleId, ModuleSource, PartitionOperation, ReadbackToken, RuntimeStats,
    SpanPlacement, StreamEvent,
};
use crate::stream::{Ring, StreamHostInputs, StreamOutcome};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[path = "session_proven.rs"]
mod proven;

/// Opaque id for a module or buffer owned by a [`DeviceSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SessionHandle(u64);

/// Facts measured over a complete first upload to a watched allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UploadFacts {
    pub bytes: u64,
    pub i32_min: Option<i32>,
    pub i32_max: Option<i32>,
    pub u8_min: u8,
    pub u8_max: u8,
}

fn is_pre_submission_rejection(error: &HostError) -> bool {
    error.launch_ids.is_empty()
        && matches!(
            error.code.as_str(),
            crate::error::E_INVALID_ARGS
                | crate::error::E_DEVICE_INVALID_HANDLE
                | crate::error::E_DEVICE_UNSUPPORTED
                | crate::error::E_DEVICE_UNSUPPORTED_NOT_YET
        )
}

impl SessionHandle {
    /// Session-local id, for constructing a buffer launch argument.
    #[must_use]
    pub const fn id(self) -> u64 {
        self.0
    }
}

#[derive(Debug, Clone)]
enum HandleToken {
    Module(ModuleId),
    Buffer(DeviceHandle),
}

impl HandleToken {
    fn runtime_handle(
        &self,
        class: DeviceClass,
        device: &PhysicalDeviceId,
        partition: VirtualDevicePartitionId,
    ) -> DeviceHandle {
        match self {
            Self::Module(id) => DeviceHandle {
                class,
                kind: DeviceHandleKind::Module,
                id: id.get(),
                device: device.clone(),
                partition,
            },
            Self::Buffer(handle) => handle.clone(),
        }
    }
}

/// A runtime operation observed at the session boundary. Buffer IDs are session-local;
/// launch arguments use the same IDs as readbacks. Waits are runtime counter deltas,
/// not estimates from the number of calls. A `stream_lanes` event aggregates the
/// entire stream, including any internal transfers; it is not a per-read trace.
/// Every readback carries a session-local `readback=<n>` in its detail, and its
/// completion repeats it, so reads whose runtime token is absent (a completed
/// synchronous fallback) still correlate when they complete out of order.
/// The wait and byte counts inherit the runtime's counter semantics; some backends
/// count only waits retiring launches. Tracing changes execution overhead and must
/// not be used for timing comparisons.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionTraceEvent {
    pub operation: &'static str,
    pub detail: String,
    pub succeeded: bool,
    pub waits: u64,
    pub downloaded_bytes: u64,
}

/// Detail fragment correlating a readback's submission with its completion:
/// the session-local id, plus the runtime token when the runtime queued it.
fn readback_trace_detail(id: Option<u64>, token: Option<ReadbackToken>) -> String {
    let id = id.map_or_else(|| "none".to_string(), |id| id.to_string());
    format!("readback={id} token={token:?}")
}

/// One admitted runtime with opaque handle registration; a fatal error closes it.
pub struct DeviceSession {
    runtime: Box<dyn DeviceRuntime>,
    class: DeviceClass,
    device: PhysicalDeviceId,
    partition: VirtualDevicePartitionId,
    handles: BTreeMap<u64, HandleToken>,
    creation_order: Vec<u64>,
    next_handle: u64,
    next_readback: u64,
    closed: bool,
    trace: Option<Vec<SessionTraceEvent>>,
    track_uploads: bool,
    watched_upload_sizes: BTreeSet<u64>,
    first_uploads: BTreeMap<u64, u64>,
    upload_facts: BTreeMap<u64, UploadFacts>,
    proven: VecDeque<proven::ProvenLaunch>,
    proven_starts: Vec<u32>,
    draining_proven: bool,
    proven_revision: u64,
    proven_replayed: u64,
}

impl DeviceSession {
    /// Number of proven launches currently held by this session.
    #[must_use]
    pub fn pending_proven_count(&self) -> usize {
        self.proven.len().saturating_add(self.proven_starts.len())
    }

    /// Monotonic revision of the pending command group.
    #[must_use]
    pub fn proven_revision(&self) -> u64 {
        self.proven_revision
    }

    /// Physical submissions made while replaying captured launches.
    #[must_use]
    pub fn proven_replayed_launches(&self) -> u64 {
        self.proven_replayed
    }

    /// Submit a certified replacement and discard the captured group only on
    /// success. A documented pre-execution rejection replays the group.
    ///
    /// # Safety
    /// The replacement must be proven fault-free and preserve all observable
    /// effects and ordering of the entire captured group. Listed read-only
    /// handles must not be written through any alias by the exact entry.
    ///
    /// # Errors
    /// Returns ambiguous, fatal, or replay errors. An ambiguous submission is
    /// never replayed because it may already have had effects.
    pub unsafe fn replace_proven(
        &mut self,
        module: SessionHandle,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        readonly: &[SessionHandle],
    ) -> HostResult<Option<LaunchId>> {
        self.ensure_open()?;
        if self.proven.is_empty() || self.draining_proven {
            return Err(HostError::invalid_args("no replaceable proven group"));
        }
        if self.validate_proven_args(module, args, readonly).is_err() {
            self.flush_proven()?;
            return Ok(None);
        }
        // Keep the queue available until the runtime confirms submission.
        self.draining_proven = true;
        let result = self.launch_with(module, entry, args, geometry, None, readonly);
        self.draining_proven = false;
        match result {
            Ok(id) => {
                self.proven_revision = self.proven_revision.saturating_add(1);
                self.proven.clear();
                self.proven_starts.clear();
                Ok(Some(id))
            }
            Err(error) if is_pre_submission_rejection(&error) => {
                self.flush_proven()?;
                Ok(None)
            }
            Err(error) => {
                self.proven_revision = self.proven_revision.saturating_add(1);
                self.proven.clear();
                self.proven_starts.clear();
                Err(error)
            }
        }
    }

    /// Queue an already-proven fault-free launch, retaining owned arguments.
    ///
    /// # Safety
    /// The launch must be infallible and its effects limited to the buffers
    /// described by the caller. Every listed read-only handle must be
    /// genuinely read-only through all aliases for this exact compiled entry.
    /// The caller must either flush the queue or replace it with an equivalent
    /// certified submission before using `discard_proven`.
    ///
    /// # Errors
    /// Returns an invalid-handle or invalid-argument error, or a preceding
    /// deferred launch error if an invalid capture forces a drain.
    pub unsafe fn defer_proven_launch(
        &mut self,
        module: SessionHandle,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        readonly: &[SessionHandle],
    ) -> HostResult<()> {
        self.ensure_open()?;
        if !self.proven_starts.is_empty() {
            self.flush_proven()?;
        }
        if self.proven_revision == u64::MAX {
            self.flush_proven()?;
            return Err(HostError::internal("proven queue revision exhausted"));
        }
        let validation = self.validate_proven_args(module, args, readonly);
        if let Err(error) = validation {
            self.flush_proven()?;
            return self.fail(error);
        }
        self.invalidate_arguments(args, readonly);
        self.proven_revision += 1;
        self.proven.push_back(proven::ProvenLaunch::new(
            module, entry, args, geometry, readonly,
        ));
        Ok(())
    }

    /// Extend two captured alternating templates with one scalar start.
    ///
    /// # Safety
    /// The next launch must equal the appropriate alternating template except
    /// for the first four bytes of argument zero, encoded little-endian. It
    /// must satisfy the same proof requirements as `defer_proven_launch`.
    ///
    /// # Errors
    /// Returns an error for a closed session, malformed templates, or an
    /// earlier deferred submission failure.
    pub unsafe fn extend_proven_pair(&mut self, start: u32) -> HostResult<()> {
        self.ensure_open()?;
        if self.proven_revision == u64::MAX {
            self.flush_proven()?;
            return Err(HostError::internal("proven queue revision exhausted"));
        }
        let valid = self.proven.len() == 2
            && self.proven.iter().all(|command| {
                matches!(command.args.first(), Some(proven::OwnedArg::Bytes(bytes)) if bytes.len() >= 4)
            });
        if !valid {
            self.flush_proven()?;
            return self.fail(HostError::invalid_args(
                "proven pair requires two inline templates",
            ));
        }
        self.proven_revision += 1;
        self.proven_starts.push(start);
        Ok(())
    }

    fn validate_proven_args(
        &self,
        module: SessionHandle,
        args: &[Arg<'_>],
        readonly: &[SessionHandle],
    ) -> HostResult<()> {
        if !matches!(self.handles.get(&module.id()), Some(HandleToken::Module(_))) {
            return Err(HostError::device_invalid_handle(
                "session handle is not a live module",
            ));
        }
        for arg in args {
            if let Arg::Buffer {
                id,
                offset_bytes,
                span_bytes,
            } = arg
            {
                let Some(HandleToken::Buffer(buffer)) = self.handles.get(id) else {
                    return Err(HostError::device_invalid_handle(
                        "launch names an unknown or non-buffer session handle",
                    ));
                };
                if *offset_bytes % BUFFER_BINDING_ALIGNMENT_BYTES != 0
                    || offset_bytes
                        .checked_add(*span_bytes)
                        .is_none_or(|end| buffer.len_bytes().is_none_or(|len| end > len))
                {
                    return Err(HostError::invalid_args(
                        "deferred buffer range or alignment is invalid",
                    ));
                }
            }
        }
        if readonly.iter().any(|handle| {
            !args
                .iter()
                .any(|arg| matches!(arg, Arg::Buffer { id, .. } if *id == handle.id()))
        }) {
            return Err(HostError::invalid_args("read-only handle is not bound"));
        }
        Ok(())
    }

    /// Submit queued launches in order; completed submissions are not replayed.
    ///
    /// # Errors
    /// Returns the first physical submission error and abandons later entries.
    pub fn flush_proven(&mut self) -> HostResult<()> {
        if self.draining_proven || self.proven.is_empty() {
            return Ok(());
        }
        self.proven_revision = self.proven_revision.saturating_add(1);
        self.draining_proven = true;
        let mut commands = std::mem::take(&mut self.proven);
        let starts = std::mem::take(&mut self.proven_starts);
        let result = (|| {
            for command in &commands {
                self.replay_proven(command)?;
            }
            for (index, start) in starts.into_iter().enumerate() {
                let command = &mut commands[index % 2];
                let updated = command.set_start(start);
                debug_assert!(updated);
                self.replay_proven(command)?;
            }
            Ok(())
        })();
        if result.is_err() {
            self.proven.clear();
        }
        self.draining_proven = false;
        result
    }

    fn replay_proven(&mut self, command: &proven::ProvenLaunch) -> HostResult<()> {
        let args = command.args();
        self.launch_with(
            command.module,
            &command.entry,
            &args,
            command.geometry,
            None,
            &command.readonly,
        )?;
        self.proven_replayed = self.proven_replayed.saturating_add(1);
        Ok(())
    }

    /// Discard captures only after arranging an equivalent certified replacement.
    ///
    /// # Safety
    /// The caller must preserve all observable effects and ordering of every
    /// discarded command using its replacement submissions.
    pub unsafe fn discard_proven(&mut self) {
        if !self.proven.is_empty() {
            self.proven_revision = self.proven_revision.saturating_add(1);
        }
        self.proven.clear();
        self.proven_starts.clear();
    }

    fn flush_if_held(&mut self, buffer: SessionHandle) -> HostResult<()> {
        if self.proven.iter().any(|command| command.holds(buffer.id())) {
            self.flush_proven()?;
        }
        Ok(())
    }

    /// Track complete first writes to subsequent allocations. Existing buffers
    /// are deliberately excluded because their prior state is unknown.
    pub fn watch_first_upload_size(&mut self, bytes: u64) {
        if bytes != 0 {
            self.track_uploads = true;
            self.watched_upload_sizes.insert(bytes);
        }
    }

    #[must_use]
    pub fn upload_facts(&self, handle: SessionHandle) -> Option<UploadFacts> {
        self.upload_facts.get(&handle.id()).copied()
    }

    /// Forget facts before a host backing changes or becomes stale.
    pub fn invalidate_upload_facts(&mut self, handle: SessionHandle) {
        self.invalidate_upload(handle.id());
    }

    fn record_allocation(
        &mut self,
        handle: SessionHandle,
        len: u64,
        eligible: bool,
    ) -> SessionHandle {
        if self.track_uploads && eligible && self.watched_upload_sizes.contains(&len) {
            self.first_uploads.insert(handle.id(), len);
        }
        handle
    }

    fn invalidate_upload(&mut self, id: u64) {
        if !self.track_uploads {
            return;
        }
        self.first_uploads.remove(&id);
        self.upload_facts.remove(&id);
    }

    fn invalidate_arguments(&mut self, args: &[Arg<'_>], readonly: &[SessionHandle]) {
        if !self.track_uploads {
            return;
        }
        for arg in args {
            if let Arg::Buffer { id, .. } = arg
                && !readonly.iter().any(|handle| handle.id() == *id)
            {
                self.invalidate_upload(*id);
            }
        }
    }

    fn completed_first_upload(&mut self, buffer: SessionHandle, offset: u64, bytes: &[u8]) {
        if !self.track_uploads {
            return;
        }
        let expected = self.first_uploads.remove(&buffer.id());
        if offset != 0 || expected != u64::try_from(bytes.len()).ok() || bytes.is_empty() {
            return;
        }
        let (mut u8_min, mut u8_max) = (u8::MAX, u8::MIN);
        let (mut i32_min, mut i32_max) = (None, None);
        let words = bytes.chunks_exact(4);
        let remainder = words.remainder();
        let aligned = remainder.is_empty();
        for word in words {
            for &byte in word {
                u8_min = u8_min.min(byte);
                u8_max = u8_max.max(byte);
            }
            if aligned {
                let value = i32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                i32_min = Some(i32_min.map_or(value, |old: i32| old.min(value)));
                i32_max = Some(i32_max.map_or(value, |old: i32| old.max(value)));
            }
        }
        for &byte in remainder {
            u8_min = u8_min.min(byte);
            u8_max = u8_max.max(byte);
        }
        self.upload_facts.insert(
            buffer.id(),
            UploadFacts {
                bytes: bytes.len() as u64,
                i32_min,
                i32_max,
                u8_min,
                u8_max,
            },
        );
    }

    /// Whether launch submission needs explicit private ownership facts.
    #[must_use]
    pub fn owns_private_partitions(&self) -> bool {
        self.runtime.owns_private_partitions()
    }

    #[must_use]
    pub fn requires_private_partition_facts(&self) -> bool {
        self.runtime.requires_private_partition_facts()
    }

    /// Forward runtime-shaped planning facts without exposing session handles.
    ///
    /// # Errors
    ///
    /// Returns an error if the session is closed, `module` is not a live module
    /// handle, or the runtime cannot configure the operation.
    pub fn configure_partitioned_launch(
        &mut self,
        module: SessionHandle,
        entry: &str,
        operation: crate::runtime::PartitionOperation,
    ) -> HostResult<()> {
        self.ensure_open()?;
        self.flush_proven()?;
        let Some(HandleToken::Module(module_id)) = self.handles.get(&module.0) else {
            return self.fail(HostError::device_invalid_handle(
                "partition plan names no module",
            ));
        };
        let module_id = *module_id;
        match self.traced(
            "configure",
            || format!("entry={entry:?}"),
            |runtime| runtime.configure_partitioned_launch(module_id, entry, operation),
        ) {
            Ok(()) => Ok(()),
            Err(error) => self.fail(error),
        }
    }

    /// Discover and admit exactly one runtime; no fallback occurs beyond the
    /// selection policy implemented by [`DeviceRegistry`].
    ///
    /// # Errors
    ///
    /// Returns the registry's fail-closed admission error when no selected
    /// runtime can be opened.
    pub fn open(
        registry: &mut DeviceRegistry,
        selection: DeviceSelection,
        budget: MemoryBudget,
    ) -> HostResult<Self> {
        let opened = registry.open(selection, BudgetRequest::Declared(budget.bytes()))?;
        Self::from_opened(opened)
    }

    /// Take exclusive ownership of an already admitted runtime.
    ///
    /// # Errors
    ///
    /// Returns an error if the opened device does not carry physical identity.
    pub fn from_opened(opened: OpenedDevice) -> HostResult<Self> {
        let Some(device) = opened.device.bound_device().cloned() else {
            return Err(HostError::invalid_args(
                "opened device has no physical identity",
            ));
        };
        Ok(Self {
            class: opened.runtime.class(),
            device,
            partition: opened.device.partition_id(),
            runtime: opened.runtime,
            handles: BTreeMap::new(),
            creation_order: Vec::new(),
            next_handle: 1,
            next_readback: 1,
            closed: false,
            trace: None,
            track_uploads: false,
            watched_upload_sizes: BTreeSet::new(),
            first_uploads: BTreeMap::new(),
            upload_facts: BTreeMap::new(),
            proven: VecDeque::new(),
            proven_starts: Vec::new(),
            draining_proven: false,
            proven_revision: 0,
            proven_replayed: 0,
        })
    }

    /// The device class this session runs on.
    #[must_use]
    pub fn class(&self) -> DeviceClass {
        self.class
    }

    /// Whether a fatal error or teardown has closed this session.
    ///
    /// A closed session rejects every further operation; callers that retain an
    /// admitted session must check this before attempting another request.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Number of currently registered opaque handles.
    #[must_use]
    pub fn live_handle_count(&self) -> usize {
        self.handles.len()
    }

    /// Runtime counters, including submit/wait counts and GPU timestamps.
    #[must_use]
    pub fn stats(&self) -> RuntimeStats {
        self.runtime.stats()
    }

    /// Enable or disable in-memory session tracing. Enabling starts a fresh trace.
    /// Events accumulate until drained with [`Self::take_trace`] or tracing is disabled.
    pub fn set_trace(&mut self, enabled: bool) {
        self.trace = enabled.then(Vec::new);
    }

    /// Drain recorded events without disabling tracing.
    pub fn take_trace(&mut self) -> Vec<SessionTraceEvent> {
        self.trace
            .as_mut()
            .map_or_else(Vec::new, |trace| std::mem::take(trace))
    }

    fn traced<T>(
        &mut self,
        operation: &'static str,
        detail: impl FnOnce() -> String,
        call: impl FnOnce(&mut dyn DeviceRuntime) -> HostResult<T>,
    ) -> HostResult<T> {
        let before = self.trace.as_ref().map(|_| self.runtime.stats());
        let result = call(self.runtime.as_mut());
        if let Some(before) = before {
            let after = self.runtime.stats();
            let event = SessionTraceEvent {
                operation,
                detail: detail(),
                succeeded: result.is_ok(),
                waits: after
                    .blocking_wait_count
                    .saturating_sub(before.blocking_wait_count),
                downloaded_bytes: after
                    .device_to_host_bytes
                    .saturating_sub(before.device_to_host_bytes),
            };
            if let Some(trace) = &mut self.trace {
                trace.push(event);
            }
        }
        result
    }

    fn traced_read_async(
        &mut self,
        token: DeviceHandle,
        buffer: SessionHandle,
        offset: u64,
        len: u64,
    ) -> HostResult<crate::runtime::AsyncReadback> {
        let readback_id = self.mint_readback_trace()?;
        let result = self.traced(
            "read_async",
            || {
                format!(
                    "buffer={} offset={offset} len={len} readback={readback_id}",
                    buffer.id()
                )
            },
            |runtime| runtime.read_async(token, offset, len),
        );
        let result = result.map(|mut readback| {
            readback.set_session_trace(readback_id);
            readback
        });
        if let (Some(event), Ok(readback)) = (
            self.trace.as_mut().and_then(|trace| trace.last_mut()),
            &result,
        ) {
            event
                .detail
                .push_str(&format!(" token={:?}", readback.token()));
        }
        result
    }

    /// Mint the session-local id that names one readback across its submission
    /// and completion trace events. Fallback readbacks carry no runtime token,
    /// so this id is what correlates them.
    fn mint_readback_trace(&mut self) -> HostResult<u64> {
        let id = self.next_readback;
        let Some(next) = id.checked_add(1) else {
            return self.fail(HostError::internal("session readback id space exhausted"));
        };
        self.next_readback = next;
        Ok(id)
    }

    /// Backend compilation sub-windows, separate from launch/execution statistics.
    #[must_use]
    pub fn module_compile_timing(&self) -> crate::runtime::ModuleCompileTiming {
        self.runtime.module_compile_timing()
    }

    /// Attribute one dispatcher entry to a CPU runtime when applicable.
    pub fn record_cpu_logical_call(&mut self) {
        self.runtime.record_cpu_logical_call();
    }

    /// Ask the runtime to time each launch on the device; see
    /// [`DeviceRuntime::set_gpu_timing`]. Call before the first launch.
    pub fn set_gpu_timing(&mut self, enabled: bool) {
        self.runtime.set_gpu_timing(enabled);
    }

    /// Cumulative host wall nanoseconds blocked in committing waits; cheap
    /// enough to read around every launch.
    #[must_use]
    pub fn blocking_wait_ns(&self) -> u64 {
        self.runtime.blocking_wait_ns()
    }

    /// Compile a module and register its opaque session handle.
    ///
    /// # Errors
    ///
    /// Returns a runtime error; a fatal one closes the session.
    pub fn compile(&mut self, source: &ModuleSource) -> HostResult<SessionHandle> {
        self.ensure_open()?;
        match self.traced("compile", String::new, |runtime| runtime.compile(source)) {
            Ok(module) => {
                if let Some((&id, _)) = self.handles.iter().find(|(_, token)| matches!(token, HandleToken::Module(existing) if *existing == module)) {
                    Ok(SessionHandle(id))
                } else {
                    self.insert(HandleToken::Module(module))
                }
            }
            Err(error) => self.fail(error),
        }
    }

    /// Allocate a device buffer and register its opaque session handle.
    ///
    /// # Errors
    ///
    /// Returns a runtime error; a fatal one closes the session.
    pub fn alloc(&mut self, len_bytes: u64) -> HostResult<SessionHandle> {
        self.ensure_open()?;
        match self.traced("alloc", String::new, |runtime| runtime.alloc(len_bytes)) {
            Ok(buffer) => self
                .insert(HandleToken::Buffer(buffer))
                .map(|h| self.record_allocation(h, len_bytes, true)),
            Err(error) => self.fail(error),
        }
    }

    /// Allocate a device buffer that reads as zeros ([`DeviceRuntime::alloc_zeroed`])
    /// and register its opaque session handle.
    ///
    /// # Errors
    ///
    /// Returns a runtime error; a fatal one closes the session.
    pub fn alloc_zeroed(&mut self, len_bytes: u64) -> HostResult<SessionHandle> {
        self.ensure_open()?;
        match self.traced("alloc_zeroed", String::new, |runtime| {
            runtime.alloc_zeroed(len_bytes)
        }) {
            Ok(buffer) => self
                .insert(HandleToken::Buffer(buffer))
                .map(|h| self.record_allocation(h, len_bytes, false)),
            Err(error) => self.fail(error),
        }
    }

    /// Allocate a device buffer held as `layout` (see
    /// [`DeviceRuntime::alloc_laid_out`]) and register its opaque session
    /// handle.
    ///
    /// # Errors
    ///
    /// Returns a runtime error; a fatal one closes the session.
    pub fn alloc_laid_out(&mut self, len_bytes: u64, layout: &Layout) -> HostResult<SessionHandle> {
        self.ensure_open()?;
        match self.traced("alloc_laid_out", String::new, |runtime| {
            runtime.alloc_laid_out(len_bytes, layout)
        }) {
            Ok(buffer) => self
                .insert(HandleToken::Buffer(buffer))
                .map(|h| self.record_allocation(h, len_bytes, false)),
            Err(error) => self.fail(error),
        }
    }

    /// Allocate a zero-initialized device buffer held as `layout` (see
    /// [`DeviceRuntime::alloc_laid_out_zeroed`]) and register its opaque
    /// session handle.
    ///
    /// # Errors
    ///
    /// Returns a runtime error; a fatal one closes the session.
    pub fn alloc_laid_out_zeroed(
        &mut self,
        len_bytes: u64,
        layout: &Layout,
    ) -> HostResult<SessionHandle> {
        self.ensure_open()?;
        match self.traced("alloc_laid_out_zeroed", String::new, |runtime| {
            runtime.alloc_laid_out_zeroed(len_bytes, layout)
        }) {
            Ok(buffer) => self
                .insert(HandleToken::Buffer(buffer))
                .map(|h| self.record_allocation(h, len_bytes, false)),
            Err(error) => self.fail(error),
        }
    }

    /// How a spanned runtime holds `buffer` across its partitions: the
    /// placement row of the logical buffer, or `None` when the runtime does
    /// not span or the handle is not a live buffer.
    #[must_use]
    pub fn placement_of(&self, buffer: SessionHandle) -> Option<SpanPlacement> {
        let Some(HandleToken::Buffer(token)) = self.handles.get(&buffer.0) else {
            return None;
        };
        self.runtime
            .stats()
            .span?
            .placement
            .into_iter()
            .find(|row| row.buffer == token.id)
    }

    /// Copy bytes into a session buffer.
    ///
    /// # Errors
    ///
    /// Returns an invalid-handle or runtime error; a fatal one closes the session.
    pub fn write(
        &mut self,
        buffer: SessionHandle,
        offset_bytes: u64,
        bytes: &[u8],
    ) -> HostResult<()> {
        self.ensure_open()?;
        self.flush_if_held(buffer)?;
        if self.track_uploads {
            self.upload_facts.remove(&buffer.id());
        }
        let token = self.buffer_token(buffer)?;
        match self.traced(
            "write",
            || {
                format!(
                    "buffer={} offset={offset_bytes} len={}",
                    buffer.id(),
                    bytes.len()
                )
            },
            |runtime| runtime.write(token, offset_bytes, bytes),
        ) {
            Ok(()) => {
                self.completed_first_upload(buffer, offset_bytes, bytes);
                Ok(())
            }
            Err(error) => {
                self.invalidate_upload(buffer.id());
                self.fail(error)
            }
        }
    }

    /// Copy bytes into a session buffer without retiring queued work.
    ///
    /// # Errors
    ///
    /// Returns an invalid-handle or runtime error; a fatal one closes the session.
    pub fn write_async(
        &mut self,
        buffer: SessionHandle,
        offset_bytes: u64,
        bytes: &[u8],
    ) -> HostResult<()> {
        self.ensure_open()?;
        self.flush_if_held(buffer)?;
        self.invalidate_upload(buffer.id());
        let token = self.buffer_token(buffer)?;
        match self.traced(
            "write_async",
            || {
                format!(
                    "buffer={} offset={offset_bytes} len={}",
                    buffer.id(),
                    bytes.len()
                )
            },
            |runtime| runtime.write_async(token, offset_bytes, bytes),
        ) {
            Ok(()) => Ok(()),
            Err(error) => self.fail(error),
        }
    }

    /// Zero a byte range of a session buffer without retiring queued work.
    ///
    /// # Errors
    ///
    /// Returns an invalid-handle or runtime error; a fatal one closes the session.
    pub fn clear_range(
        &mut self,
        buffer: SessionHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<()> {
        self.ensure_open()?;
        self.flush_if_held(buffer)?;
        self.invalidate_upload(buffer.id());
        let token = self.buffer_token(buffer)?;
        match self.traced(
            "clear",
            || {
                format!(
                    "buffer={} offset={offset_bytes} len={len_bytes}",
                    buffer.id()
                )
            },
            |runtime| runtime.clear_range(token, offset_bytes, len_bytes),
        ) {
            Ok(()) => Ok(()),
            Err(error) => self.fail(error),
        }
    }

    /// Read a bounded byte range. The runtime read is the synchronization point.
    ///
    /// # Errors
    ///
    /// Returns an invalid-handle or runtime error; a fatal one closes the session.
    pub fn read(
        &mut self,
        buffer: SessionHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<Vec<u8>> {
        self.ensure_open()?;
        self.flush_proven()?;
        let token = self.buffer_token(buffer)?;
        let readback_id = self.mint_readback_trace()?;
        match self.traced(
            "read",
            || {
                format!(
                    "buffer={} offset={offset_bytes} len={len_bytes} readback={readback_id}",
                    buffer.id()
                )
            },
            |runtime| runtime.read(token, offset_bytes, len_bytes),
        ) {
            Ok(bytes) => Ok(bytes),
            Err(error) => self.fail(error),
        }
    }

    /// Enqueue a bounded readback without waiting for its transfer to finish.
    /// Runtimes without async support return an already-completed result.
    ///
    /// # Errors
    ///
    /// Returns an invalid-handle error if the session or buffer handle is
    /// invalid, or a runtime error if the read cannot be submitted. A fatal
    /// runtime error closes the session.
    pub fn read_async(
        &mut self,
        buffer: SessionHandle,
        offset_bytes: u64,
        len_bytes: u64,
    ) -> HostResult<crate::runtime::AsyncReadback> {
        self.ensure_open()?;
        self.flush_proven()?;
        let token = self.buffer_token(buffer)?;
        match self.traced_read_async(token, buffer, offset_bytes, len_bytes) {
            Ok(readback) => Ok(readback),
            Err(error) => self.fail(error),
        }
    }

    /// Wait for an async readback and return its owned bytes.
    ///
    /// # Errors
    ///
    /// Returns an invalid-handle error if the session is closed, or a runtime
    /// error if completion fails. A fatal runtime error closes the session.
    pub fn complete_readback(
        &mut self,
        readback: crate::runtime::AsyncReadback,
    ) -> HostResult<Vec<u8>> {
        self.ensure_open()?;
        self.flush_proven()?;
        let token = readback.token();
        let readback_id = readback.session_trace();
        match self.traced(
            "complete_readback",
            || readback_trace_detail(readback_id, token),
            |runtime| runtime.complete_readback(readback),
        ) {
            Ok(bytes) => Ok(bytes),
            Err(error) => self.fail(error),
        }
    }

    /// Read a byte range in pieces, submitting every piece before completing
    /// any of them.
    ///
    /// `[offset_bytes, offset_bytes + len_bytes)` splits into pieces of at most
    /// `chunk_bytes` (the final piece carries the remainder); a zero
    /// `chunk_bytes` reads the whole range as one piece. Every piece is
    /// enqueued with [`Self::read_async`] first, so an asynchronous runtime can
    /// overlap the copies, and the pieces then complete in order, each one
    /// handed to `sink` as `(piece_offset, bytes)` where `piece_offset` is the
    /// piece's start in the caller's byte coordinates. On any error the read
    /// stops handing pieces to `sink` but still completes every pending
    /// readback, so none leaks. Runtimes without async support return completed
    /// readbacks, so this works everywhere.
    ///
    /// # Errors
    ///
    /// Returns an invalid range, invalid-handle or runtime error; a fatal one
    /// closes the session after pending readbacks have been drained.
    pub fn read_chunked(
        &mut self,
        buffer: SessionHandle,
        offset_bytes: u64,
        len_bytes: u64,
        chunk_bytes: u64,
        mut sink: impl FnMut(u64, &[u8]),
    ) -> HostResult<()> {
        self.ensure_open()?;
        self.flush_proven()?;
        let chunk = if chunk_bytes == 0 {
            len_bytes
        } else {
            chunk_bytes
        };
        let end = offset_bytes
            .checked_add(len_bytes)
            .ok_or_else(|| HostError::invalid_args("chunked read range overflows byte offsets"))?;
        let token = self.buffer_token(buffer)?;
        let mut pending = Vec::new();
        let mut piece_offset = offset_bytes;
        while piece_offset < end {
            let piece = (end - piece_offset).min(chunk);
            match self.traced_read_async(token.clone(), buffer, piece_offset, piece) {
                Ok(readback) => pending.push((piece_offset, readback)),
                Err(mut error) => {
                    for (read_offset, readback) in pending {
                        let read_token = readback.token();
                        let readback_id = readback.session_trace();
                        if let Err(drain_error) = self.traced(
                            "complete_readback",
                            || {
                                format!(
                                    "buffer={} offset={read_offset} {}",
                                    buffer.id(),
                                    readback_trace_detail(readback_id, read_token)
                                )
                            },
                            |runtime| runtime.complete_readback(readback),
                        ) {
                            if error.is_recoverable() && !drain_error.is_recoverable() {
                                error = drain_error;
                            }
                        }
                    }
                    if !error.is_recoverable() {
                        drop(self.teardown());
                    }
                    return Err(error);
                }
            }
            piece_offset += piece;
        }
        let mut failure = None;
        for (piece_offset, readback) in pending {
            let read_token = readback.token();
            let readback_id = readback.session_trace();
            match self.traced(
                "complete_readback",
                || {
                    format!(
                        "buffer={} offset={piece_offset} {}",
                        buffer.id(),
                        readback_trace_detail(readback_id, read_token)
                    )
                },
                |runtime| runtime.complete_readback(readback),
            ) {
                Ok(bytes) => {
                    if failure.is_none() {
                        sink(piece_offset, &bytes);
                    }
                }
                Err(error) => {
                    Self::record_readback_error(&mut failure, error);
                }
            }
        }
        match failure {
            Some(error) => {
                if !error.is_recoverable() {
                    drop(self.teardown());
                }
                Err(error)
            }
            None => Ok(()),
        }
    }

    /// Preserve the first error unless a later fatal error requires teardown.
    fn record_readback_error(failure: &mut Option<HostError>, error: HostError) {
        if failure
            .as_ref()
            .is_none_or(|previous| previous.is_recoverable() && !error.is_recoverable())
        {
            *failure = Some(error);
        }
    }

    /// Encode a launch using session ids. Buffer argument ids refer to the
    /// opaque session handles, never runtime payloads.
    ///
    /// # Errors
    ///
    /// Returns an invalid-handle or runtime error; a fatal one closes the session.
    pub fn launch(
        &mut self,
        module: SessionHandle,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        self.flush_proven()?;
        self.launch_with(module, entry, args, geometry, None, &[])
    }

    /// [`Self::launch`] with the caller's proof of how the launch may span
    /// the logical device's partitions ([`LaunchSpan`]); a one-partition
    /// runtime ignores it.
    ///
    /// # Errors
    ///
    /// As [`Self::launch`].
    pub fn launch_spanned(
        &mut self,
        module: SessionHandle,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        span: &LaunchSpan,
    ) -> HostResult<LaunchId> {
        self.flush_proven()?;
        self.launch_with(module, entry, args, geometry, Some(span), &[])
    }

    /// Launch while retaining facts for handles proven read-only by the caller.
    ///
    /// # Safety
    /// The exact compiled entry must never write any listed physical buffer,
    /// including through aliased bindings, for this submission.
    pub unsafe fn launch_with_readonly(
        &mut self,
        module: SessionHandle,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        readonly: &[SessionHandle],
    ) -> HostResult<LaunchId> {
        self.flush_proven()?;
        self.launch_with(module, entry, args, geometry, None, readonly)
    }

    fn launch_with(
        &mut self,
        module: SessionHandle,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        span: Option<&LaunchSpan>,
        readonly: &[SessionHandle],
    ) -> HostResult<LaunchId> {
        self.ensure_open()?;
        self.invalidate_arguments(args, readonly);
        let (module_id, runtime_args) = self.translate_module_and_args(module, args, &[])?;
        let launched = self.traced(
            "launch",
            || {
                format!(
                    "entry={entry:?} buffers={:?}",
                    args.iter()
                        .filter_map(|arg| match arg {
                            Arg::Buffer { id, .. } => Some(*id),
                            Arg::Bytes(_) => None,
                        })
                        .collect::<Vec<_>>()
                )
            },
            |runtime| match span {
                Some(span) => {
                    runtime.launch_spanned(module_id, entry, &runtime_args, geometry, span)
                }
                None => runtime.launch(module_id, entry, &runtime_args, geometry),
            },
        );
        match launched {
            Ok(id) => Ok(id),
            Err(error) => self.fail(error),
        }
    }

    /// Stream a `Lanes` operation over chunk-sized ring allocations.
    /// Buffer arguments use session handles just as they do for [`Self::launch`],
    /// except the operation's windowed bindings: the executor replaces those
    /// arguments with ring allocations per chunk, so their pre-bound handles
    /// are dispatcher placeholders that are never resolved to runtime buffers.
    ///
    /// # Errors
    ///
    /// Returns an invalid-handle or runtime error; a fatal one closes the session.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_lanes(
        &mut self,
        module: SessionHandle,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        lane_range_arg: InlineWord,
        op: &PartitionOperation,
        chunk_bytes: u64,
        host_inputs: StreamHostInputs<'_>,
        ring: &mut Ring<StreamEvent, Option<ReadbackToken>>,
    ) -> HostResult<StreamOutcome> {
        self.ensure_open()?;
        self.flush_proven()?;
        self.invalidate_arguments(args, &[]);
        // Every windowed binding is replaced per chunk by a ring allocation,
        // so its handle needs no translation: passing the placeholder through
        // keeps the binding invariant (an unknown handle is refused) for every
        // argument the executor binds as-is.
        let windowed: Vec<usize> = match op {
            PartitionOperation::Lanes { bindings, .. } => {
                bindings.iter().map(|binding| binding.argument).collect()
            }
            _ => Vec::new(),
        };
        let (module_id, runtime_args) = self.translate_module_and_args(module, args, &windowed)?;
        match self.traced(
            "stream_lanes",
            || format!("entry={entry:?}"),
            |runtime| {
                crate::stream::stream_lanes(
                    runtime,
                    module_id,
                    entry,
                    &runtime_args,
                    geometry,
                    lane_range_arg,
                    op,
                    chunk_bytes,
                    host_inputs,
                    ring,
                )
            },
        ) {
            Ok(outcome) => Ok(outcome),
            Err(error) => self.fail(error),
        }
    }

    fn translate_module_and_args<'a>(
        &mut self,
        module: SessionHandle,
        args: &[Arg<'a>],
        // Argument positions whose handles are placeholders the stream
        // executor replaces per chunk; their lookup is skipped.
        unresolved_handles: &[usize],
    ) -> HostResult<(ModuleId, Vec<Arg<'a>>)> {
        let Some(HandleToken::Module(module_id)) = self.handles.get(&module.0) else {
            return self.fail(HostError::device_invalid_handle(
                "session handle is not a live module",
            ));
        };
        let module_id = *module_id;
        let mut runtime_args = Vec::with_capacity(args.len());
        for (index, arg) in args.iter().enumerate() {
            match arg {
                Arg::Buffer {
                    id,
                    offset_bytes,
                    span_bytes,
                } => {
                    // The binding invariant, refused here for every backend
                    // before anything is encoded: a misaligned device access is
                    // an asynchronous fault that loses the context.
                    if *offset_bytes % BUFFER_BINDING_ALIGNMENT_BYTES != 0 {
                        return self.fail(HostError::invalid_args(format!(
                            "launch argument {index} binds byte offset {offset_bytes}, which is \
                             not a multiple of {BUFFER_BINDING_ALIGNMENT_BYTES}: bind an aligned \
                             base and pass the residual as an inline uniform"
                        )));
                    }
                    if unresolved_handles.contains(&index) {
                        // A windowed streaming argument: the id is a
                        // dispatcher placeholder, never resolved to a runtime
                        // buffer because the executor rebinds it per chunk.
                        runtime_args.push(Arg::Buffer {
                            id: *id,
                            offset_bytes: *offset_bytes,
                            span_bytes: *span_bytes,
                        });
                        continue;
                    }
                    let Some(HandleToken::Buffer(buffer)) = self.handles.get(id) else {
                        return self.fail(HostError::device_invalid_handle(
                            "launch names an unknown or non-buffer session handle",
                        ));
                    };
                    runtime_args.push(Arg::Buffer {
                        id: buffer.id,
                        offset_bytes: *offset_bytes,
                        span_bytes: *span_bytes,
                    });
                }
                Arg::Bytes(bytes) => runtime_args.push(Arg::Bytes(bytes)),
            }
        }
        Ok((module_id, runtime_args))
    }

    /// Commit pending work and wait.
    ///
    /// # Errors
    ///
    /// Returns a runtime error; a fatal one closes the session.
    pub fn sync(&mut self) -> HostResult<()> {
        self.ensure_open()?;
        self.flush_proven()?;
        match self.traced("sync", String::new, |runtime| runtime.sync()) {
            Ok(()) => Ok(()),
            Err(error) => self.fail(error),
        }
    }

    /// Release one opaque handle.
    ///
    /// # Errors
    ///
    /// Returns an invalid-handle or runtime error; a fatal one closes the session.
    pub fn release(&mut self, handle: SessionHandle) -> HostResult<()> {
        self.ensure_open()?;
        self.flush_proven()?;
        self.invalidate_upload(handle.id());
        let Some(token) = self.handles.get(&handle.0).cloned() else {
            return self.fail(HostError::device_invalid_handle(
                "unknown or released session handle",
            ));
        };
        let token = token.runtime_handle(self.class, &self.device, self.partition);
        match self.traced(
            "release",
            || format!("handle={}", handle.id()),
            |runtime| runtime.release(token),
        ) {
            Ok(()) => {
                self.handles.remove(&handle.0);
                self.creation_order.retain(|id| *id != handle.0);
                Ok(())
            }
            Err(error) => self.fail(error),
        }
    }

    /// Release all remaining handles in reverse creation order. Attempts every
    /// release and returns the first error, if any.
    ///
    /// # Errors
    ///
    /// Returns the first runtime release error after attempting all handles.
    pub fn teardown(&mut self) -> HostResult<()> {
        let mut first_error = if self.draining_proven {
            None
        } else {
            self.flush_proven().err()
        };
        self.proven.clear();
        self.proven_starts.clear();
        self.first_uploads.clear();
        self.upload_facts.clear();
        if self.closed && self.handles.is_empty() {
            return first_error.map_or(Ok(()), Err);
        }
        let mut failed_ids = Vec::new();
        while let Some(id) = self.creation_order.pop() {
            let Some(token) = self.handles.get(&id).cloned() else {
                continue;
            };
            let token = token.runtime_handle(self.class, &self.device, self.partition);
            match self.traced(
                "teardown_release",
                || format!("handle={id}"),
                |runtime| runtime.release(token),
            ) {
                Ok(()) => {
                    self.handles.remove(&id);
                }
                Err(error) => {
                    first_error.get_or_insert(error);
                    failed_ids.push(id);
                }
            }
        }
        failed_ids.reverse();
        self.creation_order = failed_ids;
        self.closed = true;
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// The runtime buffer behind a live session buffer handle; naming any
    /// other handle is the caller's recoverable error.
    fn buffer_token(&mut self, buffer: SessionHandle) -> HostResult<DeviceHandle> {
        let Some(HandleToken::Buffer(token)) = self.handles.get(&buffer.0).cloned() else {
            return self.fail(HostError::device_invalid_handle(
                "session handle is not a live buffer",
            ));
        };
        Ok(token)
    }

    fn ensure_open(&self) -> HostResult<()> {
        if self.closed {
            Err(HostError::device_invalid_handle("device session is closed"))
        } else {
            Ok(())
        }
    }

    fn insert(&mut self, token: HandleToken) -> HostResult<SessionHandle> {
        let id = self.next_handle;
        let Some(next) = id.checked_add(1) else {
            return self.fail(HostError::internal("session handle id space exhausted"));
        };
        self.next_handle = next;
        self.handles.insert(id, token);
        self.creation_order.push(id);
        Ok(SessionHandle(id))
    }

    /// Return `error`; close the session first unless it is recoverable.
    fn fail<T>(&mut self, error: HostError) -> HostResult<T> {
        // A failure in an otherwise unrelated operation must not overtake a
        // deferred submission's failure. Avoid recursion during replay.
        let earlier = if self.draining_proven {
            None
        } else {
            self.flush_proven().err()
        };
        if !error.is_recoverable() {
            let _ = self.teardown();
        }
        Err(earlier.unwrap_or(error))
    }
}

impl Drop for DeviceSession {
    fn drop(&mut self) {
        let _ = self.teardown();
    }
}

#[cfg(test)]
#[path = "session_test.rs"]
mod tests;
