//! A host-memory CUDA driver for sequencing tests.
//!
//! It proves the runtime's laws (budget, handle identity, lazy launch,
//! one-wait-per-batch, fault attribution, classification) on any machine. It
//! does not generally execute PTX: a launch is recorded, not computed. A marked
//! halo-copy fixture is emulated for cross-node payload verification. What it does
//! take from real PTX is the entry signatures, so the argument-width
//! validation that protects a real driver is exercised by emitter output too.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError, Weak};

use radix_device_core::runtime::{PeerEndpoint, PeerLinkClass, PeerSource, StreamEvent};

use crate::driver::{
    BufferBinding, CudaDeviceInfo, CudaDriver, CudaError, CudaErrorClass, CudaResult,
    CudaTransferId, DriverArg, DriverCounters, EntrySignature, FunctionAttributes, GpuLaunchTiming,
    GpuStepTiming, HandleId, LoadedModule, check_compute_capability, validate_launch_args,
    validate_range,
};

/// One recorded launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FakeLaunch {
    pub entry: String,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    /// The buffer ranges this launch bound, in parameter order. Inline bytes
    /// bind no buffer and contribute nothing.
    pub buffer_bindings: Vec<BufferBinding>,
}

struct FakeModule {
    entries: BTreeMap<String, EntrySignature>,
    halo_copy_fixture: bool,
}

/// A fake driver's buffers, shared so another fake can copy from them: a
/// peer copy between two fakes reads the source's bytes through the fabric.
type Buffers = Arc<Mutex<BTreeMap<HandleId, Vec<u8>>>>;

/// Every live fake driver's buffers by serial.
type Fabric = BTreeMap<u64, Weak<Mutex<BTreeMap<HandleId, Vec<u8>>>>>;

/// Every live fake driver's buffers by serial: the fake's device memory
/// fabric, standing in for the address space a real peer copy reads.
static FABRIC: LazyLock<Mutex<Fabric>> = LazyLock::new(|| Mutex::new(BTreeMap::new()));
static NEXT_SERIAL: AtomicU64 = AtomicU64::new(1);
static NEXT_EVENT: AtomicU64 = AtomicU64::new(1);

/// Lock a fake's shared state; a poisoned lock still holds the bytes.
fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A fake peer address packs the owner's serial, buffer handle and offset.
const ADDRESS_OFFSET_BITS: u32 = 28;
const ADDRESS_HANDLE_BITS: u32 = 28;

/// One device-to-device operation the fake saw, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FakePeerOp {
    /// An event recorded at the end of the stream.
    Record(StreamEvent),
    /// The stream waited on the device for an event.
    Wait(StreamEvent),
    /// A copy into this driver's buffer from a peer's bytes.
    Copy {
        buffer: HandleId,
        offset: u64,
        len: u64,
        after: Option<StreamEvent>,
        /// The copy stayed inside one device (the source shares this
        /// driver's context) rather than crossing a peer link.
        same_device: bool,
    },
}

/// One accepted async operation in the fake driver's deterministic stream log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FakeTransferOp {
    Write {
        buffer: HandleId,
        offset: u64,
        len: u64,
    },
    Launch {
        entry: String,
    },
    Read {
        transfer: CudaTransferId,
        buffer: HandleId,
        offset: u64,
        len: u64,
    },
    Complete {
        transfer: CudaTransferId,
    },
}

/// Sequencing fake used to prove validation, handle lifetime, and wait rules.
#[derive(Default)]
pub struct FakeCudaDriver {
    devices: Vec<CudaDeviceInfo>,
    bound: Option<u32>,
    modules: BTreeMap<HandleId, FakeModule>,
    buffers: Buffers,
    next: u64,
    pending: u64,
    counters: DriverCounters,
    launches: Vec<FakeLaunch>,
    #[cfg(test)]
    launch_bytes: Option<Arc<Mutex<Vec<Vec<Vec<u8>>>>>>,
    #[cfg(test)]
    launch_oracle: Option<
        Arc<dyn for<'a> Fn(&str, &[DriverArg<'a>], &mut BTreeMap<HandleId, Vec<u8>>) + Send + Sync>,
    >,
    capacity: Option<u64>,
    /// The kernel attributes `function_attributes` reports; none until set.
    function_attributes: Option<FunctionAttributes>,
    allocated: u64,
    fault_at_wait: Option<CudaError>,
    poisoned: Option<CudaError>,
    last_step: Option<GpuStepTiming>,
    stream_gap_ns: Option<u64>,
    serial: u64,
    next_transfer: u64,
    pending_readbacks: BTreeMap<CudaTransferId, Vec<u8>>,
    peer_links: bool,
    #[cfg(test)]
    host_staged_destination: Option<u32>,
    #[cfg(test)]
    drop_peer_bytes: bool,
    peer_ops: Vec<FakePeerOp>,
    transfer_ops: Vec<FakeTransferOp>,
    module_load_delay: Option<std::time::Duration>,
    /// Zeroing work the driver performed: a fresh allocation's clear, plus one
    /// per non-empty `clear` / `clear_range`.
    clears: u64,
    /// The next clear fails with this error, as a rejected stream memset does.
    fail_clear: Option<CudaError>,
}

impl FakeCudaDriver {
    #[must_use]
    pub fn with_devices(devices: Vec<CudaDeviceInfo>) -> Self {
        let serial = NEXT_SERIAL.fetch_add(1, Ordering::Relaxed);
        let driver = Self {
            devices,
            next: 1,
            next_transfer: 1,
            serial,
            peer_links: true,
            ..Self::default()
        };
        locked(&FABRIC).insert(serial, Arc::downgrade(&driver.buffers));
        driver
    }

    #[cfg(test)]
    pub(crate) fn with_launch_oracle(
        mut self,
        oracle: Arc<
            dyn for<'a> Fn(&str, &[DriverArg<'a>], &mut BTreeMap<HandleId, Vec<u8>>) + Send + Sync,
        >,
    ) -> Self {
        self.launch_oracle = Some(oracle);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_dropped_peer_bytes(mut self) -> Self {
        self.drop_peer_bytes = true;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_host_staged_destination(mut self, ordinal: u32) -> Self {
        self.host_staged_destination = Some(ordinal);
        self
    }

    /// No pair copies device to device: bytes between drivers are host-staged.
    #[must_use]
    pub fn without_peer_links(mut self) -> Self {
        self.peer_links = false;
        self
    }

    /// Every `load_module` sleeps for `delay` first, standing in for the real
    /// `cuModuleLoadDataEx` JIT so tests can time the driver-load window.
    #[must_use]
    pub fn with_module_load_delay(mut self, delay: std::time::Duration) -> Self {
        self.module_load_delay = Some(delay);
        self
    }

    /// Every device-to-device operation the driver saw, in order.
    #[must_use]
    pub fn peer_ops(&self) -> &[FakePeerOp] {
        &self.peer_ops
    }

    /// Accepted asynchronous transfers and launches in stream order.
    #[must_use]
    pub fn transfer_ops(&self) -> &[FakeTransferOp] {
        &self.transfer_ops
    }

    /// The device holds `bytes` in total; an allocation past it is a driver
    /// out-of-memory, independent of the runtime's own budget.
    #[must_use]
    pub fn with_capacity(mut self, bytes: u64) -> Self {
        self.capacity = Some(bytes);
        self
    }

    /// The next blocking call that retires queued launches fails with
    /// `error`, as an asynchronous kernel fault would. A
    /// [`CudaErrorClass::ContextLost`] fault also poisons the driver.
    #[must_use]
    pub fn with_fault_at_wait(mut self, error: CudaError) -> Self {
        self.fault_at_wait = Some(error);
        self
    }

    /// Every launch the driver accepted, in order.
    #[must_use]
    pub fn launches(&self) -> &[FakeLaunch] {
        &self.launches
    }

    #[cfg(test)]
    pub(crate) fn with_launch_bytes(mut self, capture: Arc<Mutex<Vec<Vec<Vec<u8>>>>>) -> Self {
        self.launch_bytes = Some(capture);
        self
    }

    /// Launches enqueued but not yet retired by a blocking call.
    #[must_use]
    pub fn pending_launches(&self) -> u64 {
        self.pending
    }

    /// Set the event timings the last blocking call should report. This is a
    /// recorded-event source for runtime accounting tests and accepts batches
    /// larger than any hardware-specific sampling threshold.
    pub fn set_last_step_gpu_times(&mut self, times: Vec<(u64, u64)>) {
        let wall_us = times
            .last()
            .map_or(0, |(start_us, gpu_us)| start_us.saturating_add(*gpu_us));
        self.last_step = Some(GpuStepTiming {
            launches: times
                .into_iter()
                .map(|(start_us, gpu_us)| {
                    Some(GpuLaunchTiming {
                        start_us,
                        gpu_us,
                        gpu_ns: gpu_us.saturating_mul(1_000),
                    })
                })
                .collect(),
            wall_ns: Some(wall_us.saturating_mul(1_000)),
        });
    }

    /// Set a recorded event result including launches whose timestamp pair is
    /// missing or unreadable.
    pub fn set_last_step_gpu_timing(&mut self, timing: GpuStepTiming) {
        self.last_step = Some(timing);
    }

    /// Set the cross-batch event gap returned to runtime accounting tests.
    pub fn set_stream_gap_ns(&mut self, gap: Option<u64>) {
        self.stream_gap_ns = gap;
    }

    /// The wall nanoseconds the host reports as spent blocked in waits.
    pub fn set_blocking_wait_ns(&mut self, nanoseconds: u64) {
        self.counters.blocking_wait_ns = nanoseconds;
    }

    /// Zeroing work the driver performed so far: a fresh allocation's clear
    /// and every non-empty `clear` / `clear_range`.
    #[must_use]
    pub fn clear_calls(&self) -> u64 {
        self.clears
    }

    /// The next clear fails with `error`, as a rejected stream memset would.
    pub fn set_failing_clear(&mut self, error: Option<CudaError>) {
        self.fail_clear = error;
    }

    /// The kernel attributes [`CudaDriver::function_attributes`] reports.
    pub fn set_function_attributes(&mut self, attributes: FunctionAttributes) {
        self.function_attributes = Some(attributes);
    }

    #[must_use]
    pub fn live_handles(&self) -> usize {
        self.modules.len() + locked(&self.buffers).len()
    }

    /// The bytes of a live buffer, without waiting (a test peek).
    #[must_use]
    pub fn peek(&self, id: HandleId) -> Option<Vec<u8>> {
        locked(&self.buffers).get(&id).cloned()
    }

    /// The device memory the fake's context stands for: every fake bound to
    /// one ordinal shares it, as primary contexts do.
    fn context_token(ordinal: u32) -> u64 {
        u64::from(ordinal) + 1
    }

    fn live(&self) -> CudaResult<()> {
        match &self.poisoned {
            Some(error) => Err(CudaError::new(
                CudaErrorClass::ContextLost,
                format!("the context was lost earlier: {}", error.message),
            )),
            None => Ok(()),
        }
    }

    fn mint(&mut self) -> HandleId {
        let id = HandleId(self.next);
        self.next += 1;
        id
    }

    /// The point where the host observes queued launches finish.
    fn wait(&mut self) -> CudaResult<()> {
        self.live()?;
        if self.pending == 0 {
            return Ok(());
        }
        if let Some(error) = self.fault_at_wait.take() {
            if error.class == CudaErrorClass::ContextLost {
                self.poisoned = Some(error.clone());
            }
            return Err(error);
        }
        self.pending = 0;
        self.counters.command_submits += 1;
        self.counters.blocking_waits += 1;
        Ok(())
    }

    fn buffer_len(&self, id: HandleId) -> CudaResult<u64> {
        locked(&self.buffers)
            .get(&id)
            .map(|buffer| buffer.len() as u64)
            .ok_or_else(|| {
                CudaError::new(
                    CudaErrorClass::InvalidHandle,
                    format!("handle {} is not a live buffer", id.0),
                )
            })
    }

    /// Run `edit` on a live buffer's bytes.
    fn with_buffer<T>(&self, id: HandleId, edit: impl FnOnce(&mut Vec<u8>) -> T) -> CudaResult<T> {
        let mut buffers = locked(&self.buffers);
        buffers.get_mut(&id).map(edit).ok_or_else(|| {
            CudaError::new(
                CudaErrorClass::InvalidHandle,
                format!("handle {} is not a live buffer", id.0),
            )
        })
    }
}

impl CudaDriver for FakeCudaDriver {
    fn last_stream_gap_ns(&self) -> Option<u64> {
        self.stream_gap_ns
    }

    fn bound_ordinal(&self) -> Option<u32> {
        self.bound
    }

    fn discover(&mut self) -> CudaResult<Vec<CudaDeviceInfo>> {
        if self.devices.is_empty() {
            return Err(CudaError::new(
                CudaErrorClass::Unavailable,
                "no CUDA device enumerated",
            ));
        }
        Ok(self.devices.clone())
    }

    fn bind(&mut self, ordinal: u32) -> CudaResult<()> {
        if self.bound.is_some() {
            return Err(CudaError::new(
                CudaErrorClass::Rejected,
                "exactly one CUDA device per driver",
            ));
        }
        let device = self
            .devices
            .iter()
            .find(|device| device.ordinal == ordinal)
            .ok_or_else(|| {
                CudaError::new(
                    CudaErrorClass::Rejected,
                    format!("no CUDA device with ordinal {ordinal}"),
                )
            })?;
        check_compute_capability(device.compute_capability.0, device.compute_capability.1)?;
        self.bound = Some(ordinal);
        Ok(())
    }

    fn load_module(&mut self, image: &[u8], entries: &[String]) -> CudaResult<LoadedModule> {
        self.live()?;
        if let Some(delay) = self.module_load_delay {
            std::thread::sleep(delay);
        }
        let text = std::str::from_utf8(image)
            .map_err(|_| CudaError::new(CudaErrorClass::Rejected, "PTX image is not UTF-8 text"))?;
        let parsed = ptx_entry_signatures(text);
        let mut resolved = BTreeMap::new();
        for entry in entries {
            let signature = parsed.get(entry).ok_or_else(|| {
                CudaError::new(
                    CudaErrorClass::Rejected,
                    format!("declared entry `{entry}` is not in the module"),
                )
            })?;
            resolved.insert(entry.clone(), signature.clone());
        }
        let id = self.mint();
        self.modules.insert(
            id,
            FakeModule {
                entries: resolved.clone(),
                halo_copy_fixture: text.contains("// fake-cuda: halo-copy-v1"),
            },
        );
        self.counters.module_loads += 1;
        Ok(LoadedModule {
            id,
            entries: resolved,
        })
    }

    fn memory_info(&mut self) -> CudaResult<(u64, u64)> {
        self.live()?;
        let total = self.capacity.unwrap_or(u64::MAX);
        Ok((total.saturating_sub(self.allocated), total))
    }

    fn function_attributes(
        &mut self,
        module: HandleId,
        entry: &str,
    ) -> CudaResult<FunctionAttributes> {
        self.live()?;
        let record = self.modules.get(&module).ok_or_else(|| {
            CudaError::new(
                CudaErrorClass::InvalidHandle,
                format!("handle {} is not a live module", module.0),
            )
        })?;
        if !record.entries.contains_key(entry) {
            return Err(CudaError::new(
                CudaErrorClass::Rejected,
                format!("entry `{entry}` was not declared when the module was compiled"),
            ));
        }
        self.function_attributes
            .ok_or_else(|| CudaError::not_yet("the fake device reports no kernel attributes"))
    }

    fn alloc(&mut self, bytes: u64) -> CudaResult<HandleId> {
        self.live()?;
        let total = self.allocated.saturating_add(bytes);
        if self.capacity.is_some_and(|capacity| total > capacity) {
            return Err(CudaError::new(
                CudaErrorClass::OutOfMemory,
                "the fake device is out of memory",
            ));
        }
        let size = usize::try_from(bytes).map_err(|_| {
            CudaError::new(
                CudaErrorClass::OutOfMemory,
                "allocation exceeds the address space",
            )
        })?;
        let id = self.mint();
        locked(&self.buffers).insert(id, vec![0; size]);
        self.allocated = total;
        self.counters.buffer_allocations += 1;
        // A fresh allocation is zeroed like `cuMemAlloc` plus the driver's
        // stream memset; an empty buffer needs no fill.
        if bytes != 0 {
            self.clears += 1;
        }
        Ok(id)
    }

    fn write(&mut self, id: HandleId, offset: u64, bytes: &[u8]) -> CudaResult<()> {
        self.live()?;
        let len = self.buffer_len(id)?;
        validate_range("write", offset, bytes.len() as u64, len)?;
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        self.with_buffer(id, |buffer| {
            buffer[start..start + bytes.len()].copy_from_slice(bytes);
        })?;
        // A stream-ordered copy returns after every queued launch has run.
        self.wait()
    }

    fn write_async(&mut self, id: HandleId, offset: u64, bytes: &[u8]) -> CudaResult<()> {
        self.live()?;
        let len = self.buffer_len(id)?;
        validate_range("write", offset, bytes.len() as u64, len)?;
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        self.with_buffer(id, |buffer| {
            buffer[start..start + bytes.len()].copy_from_slice(bytes);
        })?;
        // A stream-ordered copy becomes visible to launches enqueued after it
        // and never retires the queue; the fake applies it immediately, which
        // is the same stream order because launches are recorded, not computed.
        self.counters.async_writes += 1;
        self.transfer_ops.push(FakeTransferOp::Write {
            buffer: id,
            offset,
            len: bytes.len() as u64,
        });
        Ok(())
    }

    fn read_async(&mut self, id: HandleId, offset: u64, len: u64) -> CudaResult<CudaTransferId> {
        self.live()?;
        let buffer_len = self.buffer_len(id)?;
        validate_range("read", offset, len, buffer_len)?;
        let transfer = CudaTransferId(self.next_transfer);
        let next = self.next_transfer.checked_add(1).ok_or_else(|| {
            CudaError::new(CudaErrorClass::Driver, "fake transfer id space exhausted")
        })?;
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        let end = usize::try_from(offset + len).unwrap_or(usize::MAX);
        let bytes = self.with_buffer(id, |buffer| buffer[start..end].to_vec())?;
        self.next_transfer = next;
        self.pending_readbacks.insert(transfer, bytes);
        self.counters.async_reads += 1;
        self.transfer_ops.push(FakeTransferOp::Read {
            transfer,
            buffer: id,
            offset,
            len,
        });
        Ok(transfer)
    }

    fn complete_readback(&mut self, transfer: CudaTransferId) -> CudaResult<Vec<u8>> {
        self.live()?;
        if !self.pending_readbacks.contains_key(&transfer) {
            return Err(CudaError::new(
                CudaErrorClass::InvalidHandle,
                format!("readback {} is unknown or already completed", transfer.0),
            ));
        }
        self.wait()?;
        let bytes = self.pending_readbacks.remove(&transfer).ok_or_else(|| {
            CudaError::new(
                CudaErrorClass::InvalidHandle,
                "readback was already completed",
            )
        })?;
        self.transfer_ops
            .push(FakeTransferOp::Complete { transfer });
        Ok(bytes)
    }

    fn launch(
        &mut self,
        module: HandleId,
        entry: &str,
        args: &[DriverArg<'_>],
        grid: [u32; 3],
        block: [u32; 3],
    ) -> CudaResult<()> {
        self.live()?;
        let record = self.modules.get(&module).ok_or_else(|| {
            CudaError::new(
                CudaErrorClass::InvalidHandle,
                format!("handle {} is not a live module", module.0),
            )
        })?;
        let signature = record.entries.get(entry).ok_or_else(|| {
            CudaError::new(
                CudaErrorClass::Rejected,
                format!("entry `{entry}` was not declared when the module was compiled"),
            )
        })?;
        if grid.contains(&0) || block.contains(&0) {
            return Err(CudaError::new(
                CudaErrorClass::Rejected,
                "grid and block dimensions must be non-zero",
            ));
        }
        let halo_fixture =
            record.halo_copy_fixture && matches!(entry, "produce_halo" | "consume_halo");
        validate_launch_args(entry, signature, args, |handle| {
            self.buffer_len(handle).ok()
        })?;
        if halo_fixture {
            emulate_halo_copy(entry, args, &mut locked(&self.buffers))?;
        }
        #[cfg(test)]
        if let Some(capture) = &self.launch_bytes {
            let buffers = locked(&self.buffers);
            let bytes = args
                .iter()
                .map(|arg| match arg {
                    DriverArg::Buffer(binding) => {
                        let buffer = &buffers[&binding.handle];
                        buffer[binding.offset as usize..(binding.offset + binding.span) as usize]
                            .to_vec()
                    }
                    DriverArg::Bytes(bytes) => bytes.to_vec(),
                })
                .collect();
            locked(capture).push(bytes);
        }
        #[cfg(test)]
        if let Some(oracle) = &self.launch_oracle {
            oracle(entry, args, &mut locked(&self.buffers));
        }
        let buffer_bindings = args
            .iter()
            .filter_map(|arg| match arg {
                DriverArg::Buffer(binding) => Some(*binding),
                DriverArg::Bytes(_) => None,
            })
            .collect();
        self.launches.push(FakeLaunch {
            entry: entry.to_owned(),
            grid,
            block,
            buffer_bindings,
        });
        self.transfer_ops.push(FakeTransferOp::Launch {
            entry: entry.to_owned(),
        });
        self.counters.launches += 1;
        self.pending += 1;
        Ok(())
    }

    fn peer_endpoint(&self) -> Option<PeerEndpoint> {
        self.bound.map(|ordinal| PeerEndpoint {
            device: ordinal,
            context: Self::context_token(ordinal),
        })
    }

    fn link_to_peer(&mut self, peer: PeerEndpoint) -> CudaResult<PeerLinkClass> {
        let own = self
            .bound
            .ok_or_else(|| CudaError::new(CudaErrorClass::Driver, "no CUDA device is bound"))?;
        #[cfg(test)]
        if self.host_staged_destination == Some(own) && peer.device != own {
            return Ok(PeerLinkClass::HostStaged);
        }
        Ok(if !self.peer_links {
            PeerLinkClass::HostStaged
        } else if peer.context == Self::context_token(own) {
            PeerLinkClass::SameDevice
        } else {
            PeerLinkClass::Peer
        })
    }

    fn peer_source(&mut self, id: HandleId, offset: u64, len: u64) -> CudaResult<PeerSource> {
        self.live()?;
        let endpoint = self
            .peer_endpoint()
            .ok_or_else(|| CudaError::new(CudaErrorClass::Driver, "no CUDA device is bound"))?;
        let buffer_len = self.buffer_len(id)?;
        validate_range("peer source", offset, len, buffer_len)?;
        if id.0 >= 1 << ADDRESS_HANDLE_BITS || offset >= 1 << ADDRESS_OFFSET_BITS {
            return Err(CudaError::new(
                CudaErrorClass::Rejected,
                "the fake's peer address space is small",
            ));
        }
        Ok(PeerSource {
            endpoint,
            address: self.serial << (ADDRESS_HANDLE_BITS + ADDRESS_OFFSET_BITS)
                | id.0 << ADDRESS_OFFSET_BITS
                | offset,
            len,
        })
    }

    fn record_event(&mut self) -> CudaResult<StreamEvent> {
        self.live()?;
        let event = StreamEvent(NEXT_EVENT.fetch_add(1, Ordering::Relaxed));
        self.peer_ops.push(FakePeerOp::Record(event));
        Ok(event)
    }

    fn wait_event(&mut self, event: StreamEvent) -> CudaResult<()> {
        self.live()?;
        self.peer_ops.push(FakePeerOp::Wait(event));
        Ok(())
    }

    fn copy_from_peer(
        &mut self,
        id: HandleId,
        offset: u64,
        source: &PeerSource,
        after: Option<StreamEvent>,
    ) -> CudaResult<()> {
        self.live()?;
        let len = self.buffer_len(id)?;
        validate_range("peer copy", offset, source.len, len)?;
        let own = self
            .bound
            .ok_or_else(|| CudaError::new(CudaErrorClass::Driver, "no CUDA device is bound"))?;
        let serial = source.address >> (ADDRESS_HANDLE_BITS + ADDRESS_OFFSET_BITS);
        let handle =
            HandleId((source.address >> ADDRESS_OFFSET_BITS) & ((1 << ADDRESS_HANDLE_BITS) - 1));
        let from = source.address & ((1 << ADDRESS_OFFSET_BITS) - 1);
        let owner = locked(&FABRIC)
            .get(&serial)
            .and_then(Weak::upgrade)
            .ok_or_else(|| {
                CudaError::new(CudaErrorClass::InvalidHandle, "the peer driver is gone")
            })?;
        let bytes = {
            let owner = locked(&owner);
            let buffer = owner.get(&handle).ok_or_else(|| {
                CudaError::new(
                    CudaErrorClass::InvalidHandle,
                    format!("peer handle {} is not a live buffer", handle.0),
                )
            })?;
            validate_range("peer source", from, source.len, buffer.len() as u64)?;
            let start = usize::try_from(from).unwrap_or(usize::MAX);
            let len = usize::try_from(source.len).unwrap_or(usize::MAX);
            buffer[start..start + len].to_vec()
        };
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        #[cfg(test)]
        let deliver = !self.drop_peer_bytes;
        #[cfg(not(test))]
        let deliver = true;
        if deliver {
            self.with_buffer(id, |buffer| {
                buffer[start..start + bytes.len()].copy_from_slice(&bytes);
            })?;
        }
        if let Some(event) = after {
            self.peer_ops.push(FakePeerOp::Wait(event));
        }
        self.peer_ops.push(FakePeerOp::Copy {
            buffer: id,
            offset,
            len: source.len,
            after,
            same_device: source.endpoint.context == Self::context_token(own),
        });
        self.counters.peer.copies += 1;
        self.counters.peer.bytes += source.len;
        Ok(())
    }

    fn read(&mut self, id: HandleId, offset: u64, len: u64) -> CudaResult<Vec<u8>> {
        self.live()?;
        let buffer_len = self.buffer_len(id)?;
        validate_range("read", offset, len, buffer_len)?;
        self.wait()?;
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        let end = usize::try_from(offset + len).unwrap_or(usize::MAX);
        self.with_buffer(id, |buffer| buffer[start..end].to_vec())
    }

    fn sync(&mut self) -> CudaResult<()> {
        self.wait()
    }

    fn release(&mut self, id: HandleId) -> CudaResult<()> {
        self.live()?;
        let removed = locked(&self.buffers).remove(&id);
        if let Some(buffer) = removed {
            self.allocated -= buffer.len() as u64;
            self.counters.buffer_releases += 1;
            return self.wait();
        }
        if self.modules.remove(&id).is_some() {
            self.counters.module_releases += 1;
            return self.wait();
        }
        Err(CudaError::new(
            CudaErrorClass::InvalidHandle,
            format!("handle {} is unknown or already released", id.0),
        ))
    }

    fn clear(&mut self, id: HandleId) -> CudaResult<()> {
        self.live()?;
        let len = self.buffer_len(id)?;
        self.clear_range(id, 0, len)
    }

    fn clear_range(&mut self, id: HandleId, offset: u64, len: u64) -> CudaResult<()> {
        self.live()?;
        let buffer_len = self.buffer_len(id)?;
        validate_range("clear", offset, len, buffer_len)?;
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        let end = usize::try_from(offset + len).unwrap_or(usize::MAX);
        if let Some(error) = self.fail_clear.take() {
            return Err(error);
        }
        if len != 0 {
            self.clears += 1;
        }
        self.with_buffer(id, |buffer| buffer[start..end].fill(0))
    }

    fn counters(&self) -> DriverCounters {
        self.counters.clone()
    }

    fn last_step_gpu_times(&self) -> Vec<(u64, u64)> {
        self.last_step
            .as_ref()
            .map(|step| {
                step.launches
                    .iter()
                    .map(|timing| timing.map_or((0, 0), |timing| (timing.start_us, timing.gpu_us)))
                    .collect()
            })
            .unwrap_or_default()
    }

    fn last_step_gpu_timing(&self) -> Option<GpuStepTiming> {
        self.last_step.clone()
    }

    fn gpu_timer_available(&self) -> Option<bool> {
        self.last_step
            .as_ref()
            .map(|step| step.launches.iter().all(Option::is_some))
    }
}

// The marked fixture changes owned bytes before copying the other equal-sized
// half into owned output. The two XORs expose stale halos and no-op launches.
fn emulate_halo_copy(
    entry: &str,
    args: &[DriverArg<'_>],
    buffers: &mut BTreeMap<HandleId, Vec<u8>>,
) -> CudaResult<()> {
    let invalid = || {
        CudaError::new(
            CudaErrorClass::Rejected,
            "invalid halo-copy fixture arguments",
        )
    };
    let [
        DriverArg::Buffer(binding),
        DriverArg::Bytes(range),
        DriverArg::Bytes(origin),
    ] = args
    else {
        return Err(invalid());
    };
    let word = |bytes: &[u8]| -> Option<u32> {
        Some(u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?))
    };
    let start = u64::from(word(range).ok_or_else(invalid)?);
    let end = u64::from(word(range.get(4..).ok_or_else(invalid)?).ok_or_else(invalid)?);
    let origin = u64::from_le_bytes(
        origin
            .get(..8)
            .ok_or_else(invalid)?
            .try_into()
            .map_err(|_| invalid())?,
    )
    .checked_mul(4)
    .ok_or_else(invalid)?;
    let width = end
        .checked_sub(start)
        .and_then(|n| n.checked_mul(16))
        .filter(|&n| n > 0)
        .ok_or_else(invalid)?;
    let own = start
        .checked_mul(16)
        .and_then(|n| n.checked_sub(origin))
        .ok_or_else(invalid)?;
    let other_global = if start == 0 {
        width
    } else if start.checked_mul(16) == Some(width) {
        0
    } else {
        return Err(invalid());
    };
    let other = other_global.checked_sub(origin).ok_or_else(invalid)?;
    let buffer = buffers.get_mut(&binding.handle).ok_or_else(invalid)?;
    let index = |offset: u64| -> CudaResult<usize> {
        let end = offset.checked_add(width).ok_or_else(invalid)?;
        if end > binding.span {
            return Err(invalid());
        }
        usize::try_from(binding.offset.checked_add(offset).ok_or_else(invalid)?)
            .map_err(|_| invalid())
    };
    let dst = index(own)?;
    let src = index(if entry == "produce_halo" { own } else { other })?;
    let len = usize::try_from(width).map_err(|_| invalid())?;
    if dst.checked_add(len).is_none_or(|end| end > buffer.len())
        || src.checked_add(len).is_none_or(|end| end > buffer.len())
    {
        return Err(invalid());
    }
    for i in 0..len {
        buffer[dst + i] = buffer[src + i] ^ if entry == "produce_halo" { 0x3c } else { 0xa5 };
    }
    Ok(())
}

/// Entry signatures of a PTX module, from its `.entry` declarations.
///
/// Reads the parameter widths the way the driver reports them to
/// `cuFuncGetParamInfo`: scalar `.param .u32` is 4, `.u64` is 8, and an
/// array `.param .align A .b8 name[N]` is `N` bytes. A module this does not
/// recognize yields no entries, so a declared entry fails closed.
#[must_use]
pub fn ptx_entry_signatures(ptx: &str) -> BTreeMap<String, EntrySignature> {
    let mut signatures = BTreeMap::new();
    let mut rest = ptx;
    while let Some(position) = rest.find(".entry") {
        rest = &rest[position + ".entry".len()..];
        let Some(open) = rest.find('(') else { break };
        let name = rest[..open].trim();
        if name.is_empty() || name.contains(char::is_whitespace) {
            continue;
        }
        let Some(close) = rest[open..].find(')') else {
            break;
        };
        let params = &rest[open + 1..open + close];
        let param_sizes = params
            .split(',')
            .map(str::trim)
            .filter(|declaration| !declaration.is_empty())
            .filter_map(param_width)
            .collect();
        signatures.insert(name.to_owned(), EntrySignature { param_sizes });
        rest = &rest[open + close..];
    }
    signatures
}

/// Byte width of one `.param` declaration, or `None` when unrecognized.
fn param_width(declaration: &str) -> Option<u32> {
    let mut tokens = declaration.split_whitespace();
    let mut element = None;
    let mut count = 1_u32;
    while let Some(token) = tokens.next() {
        match token {
            ".param" | ".ptr" | ".global" | ".const" | ".local" | ".shared" => {}
            ".align" => {
                tokens.next();
            }
            ".u8" | ".s8" | ".b8" => element = Some(1),
            ".u16" | ".s16" | ".b16" | ".f16" | ".bf16" => element = Some(2),
            ".u32" | ".s32" | ".b32" | ".f32" => element = Some(4),
            ".u64" | ".s64" | ".b64" | ".f64" => element = Some(8),
            name => {
                if let (Some(open), Some(close)) = (name.find('['), name.find(']')) {
                    count = name[open + 1..close].parse().ok()?;
                }
            }
        }
    }
    element.map(|width| width * count)
}

#[cfg(test)]
#[path = "fake_test.rs"]
mod tests;
