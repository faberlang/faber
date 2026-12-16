//! A host-memory AMD driver for sequencing tests.
//!
//! It proves the runtime's laws (budget, handle identity, lazy launch,
//! one-wait-per-batch, fault attribution, classification) on any machine. It
//! does not execute machine code: a launch is recorded, not computed. What it
//! does take from a module image is the entry signatures, so the
//! argument-width validation that protects a real driver is exercised by
//! compiler output too.
//!
//! A module image is either
//!
//! - a real code object (an ELF image, read through [`crate::codeobject`]
//!   exactly as the system driver reads it, including the check that it was
//!   built for the bound device's `gfx` processor), or
//! - a stand-in: UTF-8 text whose first line is [`STAND_IN_MAGIC`] and whose
//!   other lines are `entry <name> <param bytes>...`, for tests that need a
//!   kernel without a compiler. [`stand_in_code_object`] writes one.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError, Weak};

use radix_device_core::runtime::{PeerEndpoint, PeerLinkClass, PeerSource, StreamEvent};

use crate::codeobject;
use crate::driver::{
    AmdDeviceInfo, AmdDriver, AmdError, AmdErrorClass, AmdResult, AmdTransferId, BufferBinding,
    DriverArg, DriverCounters, EntrySignature, GpuLaunchTiming, GpuStepTiming, HandleId,
    LoadedModule, validate_launch_args, validate_range,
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
        transfer: AmdTransferId,
        buffer: HandleId,
        offset: u64,
        len: u64,
    },
    Complete {
        transfer: AmdTransferId,
    },
}

/// Sequencing fake used to prove validation, handle lifetime, and wait rules.
#[derive(Default)]
pub struct FakeAmdDriver {
    devices: Vec<AmdDeviceInfo>,
    bound: Option<u32>,
    modules: BTreeMap<HandleId, FakeModule>,
    buffers: Buffers,
    next: u64,
    pending: u64,
    counters: DriverCounters,
    launches: Vec<FakeLaunch>,
    capacity: Option<u64>,
    allocated: u64,
    fault_at_wait: Option<AmdError>,
    poisoned: Option<AmdError>,
    last_step: Option<GpuStepTiming>,
    serial: u64,
    next_transfer: u64,
    pending_readbacks: BTreeMap<AmdTransferId, Vec<u8>>,
    peer_links: bool,
    peer_ops: Vec<FakePeerOp>,
    transfer_ops: Vec<FakeTransferOp>,
}

impl FakeAmdDriver {
    #[must_use]
    pub fn with_devices(devices: Vec<AmdDeviceInfo>) -> Self {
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

    /// No pair copies device to device: bytes between drivers are host-staged.
    #[must_use]
    pub fn without_peer_links(mut self) -> Self {
        self.peer_links = false;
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
    /// [`AmdErrorClass::ContextLost`] fault also poisons the driver.
    #[must_use]
    pub fn with_fault_at_wait(mut self, error: AmdError) -> Self {
        self.fault_at_wait = Some(error);
        self
    }

    /// Every launch the driver accepted, in order.
    #[must_use]
    pub fn launches(&self) -> &[FakeLaunch] {
        &self.launches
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

    /// The wall nanoseconds the host reports as spent blocked in waits.
    pub fn set_blocking_wait_ns(&mut self, nanoseconds: u64) {
        self.counters.blocking_wait_ns = nanoseconds;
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

    /// The bound device's description, once bound.
    fn bound_device(&self) -> Option<&AmdDeviceInfo> {
        let ordinal = self.bound?;
        self.devices.iter().find(|device| device.ordinal == ordinal)
    }

    fn live(&self) -> AmdResult<()> {
        match &self.poisoned {
            Some(error) => Err(AmdError::new(
                AmdErrorClass::ContextLost,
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
    fn wait(&mut self) -> AmdResult<()> {
        self.live()?;
        if self.pending == 0 {
            return Ok(());
        }
        if let Some(error) = self.fault_at_wait.take() {
            if error.class == AmdErrorClass::ContextLost {
                self.poisoned = Some(error.clone());
            }
            return Err(error);
        }
        self.pending = 0;
        self.counters.command_submits += 1;
        self.counters.blocking_waits += 1;
        Ok(())
    }

    fn buffer_len(&self, id: HandleId) -> AmdResult<u64> {
        locked(&self.buffers)
            .get(&id)
            .map(|buffer| buffer.len() as u64)
            .ok_or_else(|| {
                AmdError::new(
                    AmdErrorClass::InvalidHandle,
                    format!("handle {} is not a live buffer", id.0),
                )
            })
    }

    /// Run `edit` on a live buffer's bytes.
    fn with_buffer<T>(&self, id: HandleId, edit: impl FnOnce(&mut Vec<u8>) -> T) -> AmdResult<T> {
        let mut buffers = locked(&self.buffers);
        buffers.get_mut(&id).map(edit).ok_or_else(|| {
            AmdError::new(
                AmdErrorClass::InvalidHandle,
                format!("handle {} is not a live buffer", id.0),
            )
        })
    }
}

impl AmdDriver for FakeAmdDriver {
    fn bound_ordinal(&self) -> Option<u32> {
        self.bound
    }

    fn discover(&mut self) -> AmdResult<Vec<AmdDeviceInfo>> {
        if self.devices.is_empty() {
            return Err(AmdError::new(
                AmdErrorClass::Unavailable,
                "no AMD device enumerated",
            ));
        }
        Ok(self.devices.clone())
    }

    fn bind(&mut self, ordinal: u32) -> AmdResult<()> {
        if self.bound.is_some() {
            return Err(AmdError::new(
                AmdErrorClass::Rejected,
                "exactly one AMD device per driver",
            ));
        }
        if !self.devices.iter().any(|device| device.ordinal == ordinal) {
            return Err(AmdError::new(
                AmdErrorClass::Rejected,
                format!("no AMD device with ordinal {ordinal}"),
            ));
        }
        self.bound = Some(ordinal);
        Ok(())
    }

    fn load_module(&mut self, image: &[u8], entries: &[String]) -> AmdResult<LoadedModule> {
        self.live()?;
        let parsed = if codeobject::is_elf(image) {
            let object = codeobject::parse(image)?;
            let device_arch = self.bound_device().map(|device| device.gcn_arch.as_str());
            codeobject::check_target(&object, device_arch)?;
            object.kernels
        } else {
            stand_in_entry_signatures(image)?
        };
        let mut resolved = BTreeMap::new();
        for entry in entries {
            let signature = parsed.get(entry).ok_or_else(|| {
                AmdError::new(
                    AmdErrorClass::Rejected,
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
            },
        );
        self.counters.module_loads += 1;
        Ok(LoadedModule {
            id,
            entries: resolved,
        })
    }

    fn alloc(&mut self, bytes: u64) -> AmdResult<HandleId> {
        self.live()?;
        let total = self.allocated.saturating_add(bytes);
        if self.capacity.is_some_and(|capacity| total > capacity) {
            return Err(AmdError::new(
                AmdErrorClass::OutOfMemory,
                "the fake device is out of memory",
            ));
        }
        let size = usize::try_from(bytes).map_err(|_| {
            AmdError::new(
                AmdErrorClass::OutOfMemory,
                "allocation exceeds the address space",
            )
        })?;
        let id = self.mint();
        locked(&self.buffers).insert(id, vec![0; size]);
        self.allocated = total;
        self.counters.buffer_allocations += 1;
        Ok(id)
    }

    fn write(&mut self, id: HandleId, offset: u64, bytes: &[u8]) -> AmdResult<()> {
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

    fn write_async(&mut self, id: HandleId, offset: u64, bytes: &[u8]) -> AmdResult<()> {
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

    fn read_async(&mut self, id: HandleId, offset: u64, len: u64) -> AmdResult<AmdTransferId> {
        self.live()?;
        let buffer_len = self.buffer_len(id)?;
        validate_range("read", offset, len, buffer_len)?;
        let transfer = AmdTransferId(self.next_transfer);
        let next = self.next_transfer.checked_add(1).ok_or_else(|| {
            AmdError::new(AmdErrorClass::Driver, "fake transfer id space exhausted")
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

    fn complete_readback(&mut self, transfer: AmdTransferId) -> AmdResult<Vec<u8>> {
        self.live()?;
        if !self.pending_readbacks.contains_key(&transfer) {
            return Err(AmdError::new(
                AmdErrorClass::InvalidHandle,
                format!("readback {} is unknown or already completed", transfer.0),
            ));
        }
        self.wait()?;
        let bytes = self.pending_readbacks.remove(&transfer).ok_or_else(|| {
            AmdError::new(
                AmdErrorClass::InvalidHandle,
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
    ) -> AmdResult<()> {
        self.live()?;
        let record = self.modules.get(&module).ok_or_else(|| {
            AmdError::new(
                AmdErrorClass::InvalidHandle,
                format!("handle {} is not a live module", module.0),
            )
        })?;
        let signature = record.entries.get(entry).ok_or_else(|| {
            AmdError::new(
                AmdErrorClass::Rejected,
                format!("entry `{entry}` was not declared when the module was compiled"),
            )
        })?;
        if grid.contains(&0) || block.contains(&0) {
            return Err(AmdError::new(
                AmdErrorClass::Rejected,
                "grid and block dimensions must be non-zero",
            ));
        }
        validate_launch_args(entry, signature, args, |handle| {
            self.buffer_len(handle).ok()
        })?;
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

    fn link_to_peer(&mut self, peer: PeerEndpoint) -> AmdResult<PeerLinkClass> {
        let own = self
            .bound
            .ok_or_else(|| AmdError::new(AmdErrorClass::Driver, "no AMD device is bound"))?;
        Ok(if !self.peer_links {
            PeerLinkClass::HostStaged
        } else if peer.context == Self::context_token(own) {
            PeerLinkClass::SameDevice
        } else {
            PeerLinkClass::Peer
        })
    }

    fn peer_source(&mut self, id: HandleId, offset: u64, len: u64) -> AmdResult<PeerSource> {
        self.live()?;
        let endpoint = self
            .peer_endpoint()
            .ok_or_else(|| AmdError::new(AmdErrorClass::Driver, "no AMD device is bound"))?;
        let buffer_len = self.buffer_len(id)?;
        validate_range("peer source", offset, len, buffer_len)?;
        if id.0 >= 1 << ADDRESS_HANDLE_BITS || offset >= 1 << ADDRESS_OFFSET_BITS {
            return Err(AmdError::new(
                AmdErrorClass::Rejected,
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

    fn record_event(&mut self) -> AmdResult<StreamEvent> {
        self.live()?;
        let event = StreamEvent(NEXT_EVENT.fetch_add(1, Ordering::Relaxed));
        self.peer_ops.push(FakePeerOp::Record(event));
        Ok(event)
    }

    fn wait_event(&mut self, event: StreamEvent) -> AmdResult<()> {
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
    ) -> AmdResult<()> {
        self.live()?;
        let len = self.buffer_len(id)?;
        validate_range("peer copy", offset, source.len, len)?;
        let own = self
            .bound
            .ok_or_else(|| AmdError::new(AmdErrorClass::Driver, "no AMD device is bound"))?;
        let serial = source.address >> (ADDRESS_HANDLE_BITS + ADDRESS_OFFSET_BITS);
        let handle =
            HandleId((source.address >> ADDRESS_OFFSET_BITS) & ((1 << ADDRESS_HANDLE_BITS) - 1));
        let from = source.address & ((1 << ADDRESS_OFFSET_BITS) - 1);
        let owner = locked(&FABRIC)
            .get(&serial)
            .and_then(Weak::upgrade)
            .ok_or_else(|| {
                AmdError::new(AmdErrorClass::InvalidHandle, "the peer driver is gone")
            })?;
        let bytes = {
            let owner = locked(&owner);
            let buffer = owner.get(&handle).ok_or_else(|| {
                AmdError::new(
                    AmdErrorClass::InvalidHandle,
                    format!("peer handle {} is not a live buffer", handle.0),
                )
            })?;
            validate_range("peer source", from, source.len, buffer.len() as u64)?;
            let start = usize::try_from(from).unwrap_or(usize::MAX);
            let len = usize::try_from(source.len).unwrap_or(usize::MAX);
            buffer[start..start + len].to_vec()
        };
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        self.with_buffer(id, |buffer| {
            buffer[start..start + bytes.len()].copy_from_slice(&bytes);
        })?;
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

    fn read(&mut self, id: HandleId, offset: u64, len: u64) -> AmdResult<Vec<u8>> {
        self.live()?;
        let buffer_len = self.buffer_len(id)?;
        validate_range("read", offset, len, buffer_len)?;
        self.wait()?;
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        let end = usize::try_from(offset + len).unwrap_or(usize::MAX);
        self.with_buffer(id, |buffer| buffer[start..end].to_vec())
    }

    fn sync(&mut self) -> AmdResult<()> {
        self.wait()
    }

    fn release(&mut self, id: HandleId) -> AmdResult<()> {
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
        Err(AmdError::new(
            AmdErrorClass::InvalidHandle,
            format!("handle {} is unknown or already released", id.0),
        ))
    }

    fn clear(&mut self, id: HandleId) -> AmdResult<()> {
        self.live()?;
        self.with_buffer(id, |buffer| buffer.fill(0))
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

/// The first line of a stand-in module image.
pub const STAND_IN_MAGIC: &str = "AMDGCN-STAND-IN 1";

/// A stand-in module image declaring `entries`: each a name and the byte
/// width of every parameter in order (a buffer binds as 8).
#[must_use]
pub fn stand_in_code_object(entries: &[(&str, &[u32])]) -> Vec<u8> {
    let mut text = String::from(STAND_IN_MAGIC);
    for (name, params) in entries {
        text.push_str("\nentry ");
        text.push_str(name);
        for width in *params {
            text.push(' ');
            text.push_str(&width.to_string());
        }
    }
    text.push('\n');
    text.into_bytes()
}

/// Entry signatures of a stand-in module image.
///
/// # Errors
///
/// [`AmdErrorClass::Rejected`] when the image is not UTF-8, lacks
/// [`STAND_IN_MAGIC`], or has a malformed `entry` line.
pub fn stand_in_entry_signatures(image: &[u8]) -> AmdResult<BTreeMap<String, EntrySignature>> {
    let reject = |message: &str| AmdError::new(AmdErrorClass::Rejected, message.to_owned());
    let text = std::str::from_utf8(image)
        .map_err(|_| reject("the module image is neither a code object nor stand-in text"))?;
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some(STAND_IN_MAGIC) {
        return Err(reject(
            "the module image is neither a code object nor a stand-in (missing magic line)",
        ));
    }
    let mut signatures = BTreeMap::new();
    for line in lines.map(str::trim).filter(|line| !line.is_empty()) {
        let mut words = line.split_whitespace();
        if words.next() != Some("entry") {
            return Err(reject("a stand-in line is not an `entry` declaration"));
        }
        let name = words
            .next()
            .ok_or_else(|| reject("a stand-in `entry` has no name"))?;
        let param_sizes = words
            .map(|word| {
                word.parse::<u32>()
                    .map_err(|_| reject("a stand-in parameter width is not a number"))
            })
            .collect::<AmdResult<Vec<_>>>()?;
        signatures.insert(name.to_owned(), EntrySignature { param_sizes });
    }
    Ok(signatures)
}

#[cfg(test)]
#[path = "fake_test.rs"]
mod tests;
