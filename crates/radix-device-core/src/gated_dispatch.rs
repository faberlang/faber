//! Device-gated chunked step dispatch.
//!
//! An autoregressive decode loop runs many short steps whose stop predicate
//! (EOS, maximum length) is decided on the device. Reading that predicate
//! after every step would synchronize the host once per token. This module
//! is the backend-neutral mechanism that keeps the device fed instead:
//!
//! - [`GatedDispatch`] is a pure machine. It hands out at most
//!   [`GatedChunkConfig::chunk_steps`] step permits per chunk, keeps at most
//!   [`GatedChunkConfig::max_in_flight`] sealed chunks outstanding, and asks
//!   for exactly one boundary settlement ([`Boundary::Settle`]) before a new
//!   chunk may open when that bound is reached.
//! - [`dispatch_gated_steps`] drives it over a [`DeviceRuntime`]: every step
//!   is one [`DeviceRuntime::launch`]; each sealed chunk is submitted before
//!   the next chunk encodes, and a settlement is one [`DeviceRuntime::sync`]
//!   followed by one read of the device-resident stop flag. A set flag stops the dispatch at that
//!   boundary: no later step is encoded, so the host never mutates loop state
//!   after an observed stop. Trailing steps inside chunks that were already
//!   encoded remain the kernels' business: a step kernel gated on the same
//!   flag returns before it writes anything.
//!
//! Ordering is by construction: steps are encoded in call order, chunk after
//! chunk, into the runtime's single stream, so a chunk that is already
//! in flight observes every write of the chunks before it.
//!
//! Sampling, EOS policy and the step kernels stay with the caller (the
//! `encode` closure); nothing here interprets the flag beyond "nonzero".

use crate::device_handle::DeviceHandle;
use crate::error::{HostError, HostResult};
use crate::runtime::{DeviceRuntime, LaunchId};

/// Byte width of the stop flag read at a chunk boundary.
pub const STOP_FLAG_BYTES: u64 = 4;

/// Chunk shape of one gated dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatedChunkConfig {
    /// Steps encoded per chunk (`K`), at least 1.
    pub chunk_steps: u32,
    /// Sealed chunks allowed outstanding before a boundary settlement, at
    /// least 1. Two lets submission of chunk `c + 1` overlap execution of
    /// chunk `c`.
    pub max_in_flight: u32,
}

impl Default for GatedChunkConfig {
    fn default() -> Self {
        Self {
            chunk_steps: 4,
            max_in_flight: 2,
        }
    }
}

impl GatedChunkConfig {
    /// The error for a zero chunk width or in-flight bound.
    #[must_use]
    pub fn validate(self) -> HostResult<()> {
        if self.chunk_steps == 0 {
            return Err(
                HostError::invalid_args("gated dispatch chunk_steps must be at least 1")
                    .with_arg("chunk_steps", "0"),
            );
        }
        if self.max_in_flight == 0 {
            return Err(
                HostError::invalid_args("gated dispatch max_in_flight must be at least 1")
                    .with_arg("max_in_flight", "0"),
            );
        }
        Ok(())
    }
}

/// What the caller must do before encoding the step it asked about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepPermit {
    /// Encode the step now; it joins the open chunk.
    Encode,
    /// Settle the oldest sealed chunk first ([`DeviceRuntime::sync`]), then
    /// report the stop flag through [`GatedDispatch::settled`] before asking
    /// again.
    Settle,
    /// The stop flag was observed set: the dispatch is over and this step,
    /// and every later one, must not be encoded.
    Stopped,
}

/// Where a step landed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepRecord {
    /// Zero-based index of the step in dispatch order.
    pub step: u64,
    /// Zero-based index of the chunk that carries the step.
    pub chunk: u64,
    /// The launch the runtime returned for the step.
    pub launch: LaunchId,
}

/// Why [`dispatch_gated_steps`] returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchEnd {
    /// Every step was encoded.
    Exhausted,
    /// The stop flag was observed set at a chunk boundary.
    Stopped,
}

/// What a dispatch did, for tests and callers that account for overlap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatedDispatchReport {
    /// Steps encoded, in dispatch order.
    pub steps: Vec<StepRecord>,
    /// Chunks sealed (a partial final chunk counts once sealed).
    pub chunks_sealed: u64,
    /// Boundary settlements: one [`DeviceRuntime::sync`] each.
    pub settlements: u64,
    /// The stop flag was observed set.
    pub stopped: bool,
}

/// Pure chunk/stop state of one gated dispatch. No I/O: the caller performs
/// every settlement and reports its outcome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatedDispatch {
    config: GatedChunkConfig,
    /// Steps encoded into the open (unsealed) chunk.
    open_steps: u32,
    /// Sealed chunks not yet settled.
    in_flight: u32,
    /// Chunks sealed so far; the index of the chunk a step joins.
    sealed: u64,
    steps: Vec<StepRecord>,
    settlements: u64,
    stopped: bool,
}

impl GatedDispatch {
    /// A fresh dispatch. Refuses a zero chunk width or in-flight bound.
    ///
    /// # Errors
    ///
    /// [`HostError::invalid_args`] for a zero `chunk_steps` or `max_in_flight`.
    pub fn new(config: GatedChunkConfig) -> HostResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            open_steps: 0,
            in_flight: 0,
            sealed: 0,
            steps: Vec::new(),
            settlements: 0,
            stopped: false,
        })
    }

    /// The chunk shape this dispatch was built with.
    #[must_use]
    pub const fn config(&self) -> GatedChunkConfig {
        self.config
    }

    /// Whether the stop flag was observed set.
    #[must_use]
    pub const fn stopped(&self) -> bool {
        self.stopped
    }

    /// Sealed chunks not yet settled.
    #[must_use]
    pub const fn in_flight(&self) -> u32 {
        self.in_flight
    }

    /// The chunk the next encoded step joins.
    #[must_use]
    pub const fn current_chunk(&self) -> u64 {
        self.sealed
    }

    /// Ask to encode the next step. After [`StepPermit::Settle`], the caller
    /// settles and reports the flag with [`Self::settled`], then asks again.
    #[must_use]
    pub fn before_step(&self) -> StepPermit {
        if self.stopped {
            return StepPermit::Stopped;
        }
        if self.open_steps == 0 && self.in_flight >= self.config.max_in_flight {
            return StepPermit::Settle;
        }
        StepPermit::Encode
    }

    /// A boundary settlement finished one sealed chunk. `stop_flag_set` is
    /// the device-resident stop flag read after the sync: when set, the
    /// dispatch stops here and no later step is encoded.
    ///
    /// # Errors
    ///
    /// [`HostError::internal`] when nothing is in flight (a settlement
    /// without a sealed chunk would hide an unrequested host wait).
    pub fn settled(&mut self, stop_flag_set: bool) -> HostResult<()> {
        if self.in_flight == 0 {
            return Err(HostError::internal(
                "gated dispatch settled a boundary with no chunk in flight",
            ));
        }
        self.in_flight -= 1;
        self.settlements += 1;
        if stop_flag_set {
            self.stopped = true;
        }
        Ok(())
    }

    /// Record the launch returned for the step just encoded.
    pub fn step_encoded(&mut self, launch: LaunchId) -> HostResult<()> {
        match self.before_step() {
            StepPermit::Encode => {}
            StepPermit::Settle => {
                return Err(HostError::internal(
                    "gated dispatch encoded a step across an unsettled boundary",
                ));
            }
            StepPermit::Stopped => {
                return Err(HostError::internal(
                    "gated dispatch encoded a step after the stop flag was set",
                ));
            }
        }
        self.steps.push(StepRecord {
            step: self.steps.len() as u64,
            chunk: self.sealed,
            launch,
        });
        self.open_steps += 1;
        if self.open_steps == self.config.chunk_steps {
            self.seal_chunk();
        }
        Ok(())
    }

    /// Seal the open chunk, even when partial. A no-op for an empty chunk.
    pub fn seal_chunk(&mut self) {
        if self.open_steps > 0 {
            self.open_steps = 0;
            self.in_flight += 1;
            self.sealed += 1;
        }
    }

    /// Consume the machine into its report.
    #[must_use]
    pub fn into_report(self) -> GatedDispatchReport {
        GatedDispatchReport {
            steps: self.steps,
            chunks_sealed: self.sealed,
            settlements: self.settlements,
            stopped: self.stopped,
        }
    }
}

/// Encode `step_count` gated steps over `runtime`, chunk by chunk.
///
/// `encode` encodes step `n` (zero-based, in order) and returns its launch;
/// it must only encode, never synchronize. `stop_flag` is the device buffer
/// whose first [`STOP_FLAG_BYTES`] bytes at `stop_offset` hold the flag every
/// gated kernel checks. Each full or partial chunk is submitted before the
/// next chunk encodes; backends may synchronize if asynchronous submission is
/// unsupported. The dispatch settles (one [`DeviceRuntime::sync`])
/// only when a sealed chunk must make room for the next one or at the end,
/// and reads the flag after each settlement.
///
/// # Errors
///
/// The first error of `encode`, submission, a settlement sync, or a flag read,
/// returned at once. Nothing in flight is reported as successful: the
/// partial dispatch is dropped with the error.
pub fn dispatch_gated_steps<R: DeviceRuntime>(
    runtime: &mut R,
    config: GatedChunkConfig,
    stop_flag: DeviceHandle,
    stop_offset: u64,
    step_count: u64,
    mut encode: impl FnMut(&mut R, u64) -> HostResult<LaunchId>,
) -> HostResult<GatedDispatchReport> {
    let mut machine = GatedDispatch::new(config)?;
    for step in 0..step_count {
        loop {
            match machine.before_step() {
                StepPermit::Encode => break,
                StepPermit::Stopped => {
                    machine.seal_chunk();
                    drain(runtime, &mut machine, &stop_flag, stop_offset)?;
                    return Ok(machine.into_report());
                }
                StepPermit::Settle => settle(runtime, &mut machine, &stop_flag, stop_offset)?,
            }
        }
        let launch = encode(runtime, step)?;
        let sealed = machine.sealed;
        machine.step_encoded(launch)?;
        if machine.sealed != sealed {
            runtime
                .submit()
                .map_err(|error| error.with_arg("phase", "gated_chunk_submit"))?;
        }
    }
    let sealed = machine.sealed;
    machine.seal_chunk();
    if machine.sealed != sealed {
        runtime
            .submit()
            .map_err(|error| error.with_arg("phase", "gated_chunk_submit"))?;
    }
    drain(runtime, &mut machine, &stop_flag, stop_offset)?;
    Ok(machine.into_report())
}

/// One boundary settlement: synchronize, read the flag, retire the oldest
/// sealed chunk. A sync or read failure keeps the error's identity and names
/// the phase.
fn settle<R: DeviceRuntime>(
    runtime: &mut R,
    machine: &mut GatedDispatch,
    stop_flag: &DeviceHandle,
    stop_offset: u64,
) -> HostResult<()> {
    runtime
        .sync()
        .map_err(|error| error.with_arg("phase", "gated_boundary_sync"))?;
    let flag = read_stop_flag(runtime, stop_flag, stop_offset)?;
    machine.settled(flag)
}

fn read_stop_flag<R: DeviceRuntime>(
    runtime: &mut R,
    stop_flag: &DeviceHandle,
    stop_offset: u64,
) -> HostResult<bool> {
    let bytes = runtime.read(stop_flag.clone(), stop_offset, STOP_FLAG_BYTES)?;
    let word: [u8; 4] = bytes.as_slice().try_into().map_err(|_| {
        HostError::internal("gated dispatch stop flag read returned a short word")
            .with_arg("phase", "gated_stop_flag_read")
    })?;
    Ok(u32::from_le_bytes(word) != 0)
}

fn drain<R: DeviceRuntime>(
    runtime: &mut R,
    machine: &mut GatedDispatch,
    stop_flag: &DeviceHandle,
    stop_offset: u64,
) -> HostResult<()> {
    while machine.in_flight() > 0 {
        settle(runtime, machine, stop_flag, stop_offset)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "gated_dispatch_test.rs"]
mod gated_dispatch_test;
