//! Explicit window, encoder, and GPU-timestamp state machine for the Metal driver.
//!
//! This module is intentionally platform-independent and free of Metal FFI types so
//! that every state transition can be verified by bounded model checking across
//! reachable interleavings (launches, blits, mid-step timing toggles, sample-buffer
//! exhaustion, window rotations, and command-buffer failures) without hardware or
//! external provers.
//!
//! ## State invariants enforced by construction + bounded model check
//! 1. **Encoder exclusivity:** A `Timed` window never holds a shared serial compute
//!    encoder; an `Untimed` window never holds a `SampleStore`; any blit closes the
//!    open serial encoder first.
//! 2. **Strict prefix timing:** Within any step (`Fresh -> TimedPrefix -> UntimedTail`),
//!    timed launches are always a contiguous prefix `[0..k)` of the step's launches.
//!    Once a step encodes an untimed launch (or sample storage is refused), no later
//!    window in that step may open as `Timed`.
//! 3. **Exact sample-buffer conservation:** Every allocated `SampleStore` lives in
//!    exactly one place: `open`, `in_flight`, or `sample_pool`.
//! 4. **Clean failure teardown:** A failed `commit_step` clears `last_step`, resets
//!    `step_timing` to `Fresh`, drains `in_flight`, and returns every `SampleStore`
//!    to `sample_pool`.

use std::collections::VecDeque;

/// Where a device can take a GPU timestamp for one launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SamplingPoint {
    /// Start and end of the launch's own compute encoder (Apple GPUs). One
    /// dispatch per encoder makes the encoder window the dispatch window.
    StageBoundary,
    /// Before and after the dispatch inside the encoder (discrete GPUs).
    DispatchBoundary,
}

/// Device timestamp-sampling capability, probed lazily on first timed use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SamplingCapability {
    Unprobed,
    Supported(SamplingPoint),
    /// Sticky: once the device reports no sampling support or refuses its first
    /// sample buffer, the driver stays on the plain path forever.
    Unsupported,
}

/// Timing prefix state of the step currently being encoded.
///
/// The runtime attributes resolved timestamps to launches by position from index 0,
/// so timed launches must always form a contiguous prefix of each step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StepTiming {
    /// No launches have been encoded in this step yet.
    Fresh,
    /// Every launch encoded so far in this step has a timestamp slot.
    TimedPrefix { timed: u64 },
    /// At least one untimed launch has been encoded in this step; subsequent
    /// windows in this step must remain untimed to preserve the prefix invariant.
    UntimedTail { timed_prefix: u64, untimed: u64 },
}

impl StepTiming {
    /// Total launches encoded in the current step so far.
    #[must_use]
    pub const fn total_launches(self) -> u64 {
        match self {
            Self::Fresh => 0,
            Self::TimedPrefix { timed } => timed,
            Self::UntimedTail {
                timed_prefix,
                untimed,
            } => timed_prefix + untimed,
        }
    }

    /// Count of timed launches in the current step's prefix.
    #[must_use]
    pub const fn timed_prefix(self) -> u64 {
        match self {
            Self::Fresh => 0,
            Self::TimedPrefix { timed } => timed,
            Self::UntimedTail { timed_prefix, .. } => timed_prefix,
        }
    }

    /// Whether opening a new `Timed` window is permitted in this step.
    #[must_use]
    pub const fn allows_timed_window(self) -> bool {
        !matches!(self, Self::UntimedTail { .. })
    }
}

/// Capacity bounds for the window state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WindowConfig {
    pub timed_window_cap: u64,
    pub untimed_window_cap: u64,
    pub max_in_flight: usize,
}

/// The single open command buffer currently being encoded.
///
/// Encoding the Timed/Untimed distinction in this enum makes it unrepresentable to
/// hold a shared serial compute encoder on a timed window or a `SampleStore` on an
/// untimed window.
#[derive(Debug)]
pub enum OpenWindow<CB, Enc, Store> {
    Untimed {
        command_buffer: CB,
        serial_encoder: Option<Enc>,
        launches: u64,
    },
    Timed {
        command_buffer: CB,
        samples: Store,
        launches: u64,
        point: SamplingPoint,
    },
}

impl<CB, Enc, Store> OpenWindow<CB, Enc, Store> {
    #[must_use]
    pub const fn command_buffer(&self) -> &CB {
        match self {
            Self::Untimed { command_buffer, .. } | Self::Timed { command_buffer, .. } => {
                command_buffer
            }
        }
    }

    #[must_use]
    pub const fn launches(&self) -> u64 {
        match self {
            Self::Untimed { launches, .. } | Self::Timed { launches, .. } => *launches,
        }
    }

    #[must_use]
    pub const fn is_timed(&self) -> bool {
        matches!(self, Self::Timed { .. })
    }
}

/// A command buffer committed without waiting, awaiting rotation or step settle.
#[derive(Debug)]
pub struct SealedWindow<CB, Store> {
    pub command_buffer: CB,
    pub samples: Option<Store>,
    pub launches: u64,
}

/// Result of waiting on and resolving one or more sealed windows.
#[derive(Debug)]
pub struct SettledBatch<Store> {
    pub completed_ok: bool,
    pub points: Vec<u64>,
    pub returned_stores: Vec<Store>,
    pub window_count: u64,
}

/// Outcome of `WindowMachine::commit_step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitOutcome {
    /// Neither an open window nor any in-flight/rotated windows existed.
    NothingPending,
    /// Every window in the step completed and `last_step` was updated.
    Committed { submits: u64 },
    /// At least one window failed; the step was drained and `last_step` cleared.
    Failed { submits: u64 },
}

/// Hardware/effect boundary driven by [`WindowMachine`].
pub trait WindowOps<CB, Enc, Store> {
    /// Probe timestamp sampling once; returns the supported sampling point and
    /// an initial `SampleStore`, or `None` if sampling is unavailable.
    fn probe_sampling(&mut self) -> Option<(SamplingPoint, Store)>;
    /// Allocate an additional `SampleStore` when the pool is empty.
    fn alloc_sample_store(&mut self) -> Option<Store>;
    /// Create a fresh command buffer for a new window.
    fn new_command_buffer(&mut self) -> CB;
    /// Open the serial compute encoder an untimed window shares.
    fn new_serial_encoder(&mut self, command_buffer: &CB) -> Enc;
    /// Close an open serial compute encoder before a blit, commit, or drop.
    fn end_encoder(&mut self, encoder: Enc);
    /// Commit a sealed command buffer to the GPU queue without waiting.
    fn commit_command_buffer(&mut self, command_buffer: &CB);
    /// Wait for `windows` to complete, account their GPU time, resolve their
    /// timestamp samples, and return their `SampleStore`s for reuse.
    ///
    /// `is_full_settle` is `true` when draining the entire step (clearing retired
    /// resources) and `false` during mid-step oldest-window rotation.
    fn wait_and_resolve(
        &mut self,
        windows: Vec<SealedWindow<CB, Store>>,
        point: Option<SamplingPoint>,
        is_full_settle: bool,
    ) -> SettledBatch<Store>;
}

/// Explicit state machine owning Metal command-buffer windows, serial encoder
/// lifetime, timestamp sampling capability, in-flight rotation, and step timing.
#[derive(Debug)]
pub struct WindowMachine<CB, Enc, Store> {
    config: WindowConfig,
    capability: SamplingCapability,
    gpu_timing: bool,
    step_timing: StepTiming,
    open: Option<OpenWindow<CB, Enc, Store>>,
    in_flight: VecDeque<SealedWindow<CB, Store>>,
    sample_pool: Vec<Store>,
    step_points: Vec<u64>,
    step_windows: u64,
    step_failed: bool,
    last_step: Vec<(u64, u64)>,
}

impl<CB, Enc, Store> WindowMachine<CB, Enc, Store> {
    #[must_use]
    pub const fn new(config: WindowConfig) -> Self {
        Self {
            config,
            capability: SamplingCapability::Unprobed,
            gpu_timing: false,
            step_timing: StepTiming::Fresh,
            open: None,
            in_flight: VecDeque::new(),
            sample_pool: Vec::new(),
            step_points: Vec::new(),
            step_windows: 0,
            step_failed: false,
            last_step: Vec::new(),
        }
    }

    #[must_use]
    pub const fn capability(&self) -> SamplingCapability {
        self.capability
    }

    #[must_use]
    pub const fn sampling_point(&self) -> Option<SamplingPoint> {
        match self.capability {
            SamplingCapability::Supported(point) => Some(point),
            SamplingCapability::Unprobed | SamplingCapability::Unsupported => None,
        }
    }

    #[must_use]
    pub const fn gpu_timer_available(&self) -> Option<bool> {
        match self.capability {
            SamplingCapability::Supported(_) => Some(true),
            SamplingCapability::Unsupported => Some(false),
            SamplingCapability::Unprobed => None,
        }
    }

    #[must_use]
    pub const fn gpu_timing(&self) -> bool {
        self.gpu_timing
    }

    pub fn set_gpu_timing(&mut self, enabled: bool) {
        self.gpu_timing = enabled;
    }

    #[must_use]
    pub const fn step_timing(&self) -> StepTiming {
        self.step_timing
    }

    #[must_use]
    pub fn has_pending_work(&self) -> bool {
        self.open.is_some() || !self.in_flight.is_empty()
    }

    #[must_use]
    pub fn open_command_buffer(&self) -> Option<&CB> {
        self.open.as_ref().map(OpenWindow::command_buffer)
    }

    #[must_use]
    pub fn newest_command_buffer(&self) -> Option<&CB> {
        self.open
            .as_ref()
            .map(OpenWindow::command_buffer)
            .or_else(|| self.in_flight.back().map(|window| &window.command_buffer))
    }

    #[must_use]
    pub fn last_step(&self) -> &[(u64, u64)] {
        &self.last_step
    }

    #[must_use]
    pub fn in_flight_len(&self) -> usize {
        self.in_flight.len()
    }

    #[must_use]
    pub fn sample_pool_len(&self) -> usize {
        self.sample_pool.len()
    }

    #[must_use]
    pub fn open_window(&self) -> Option<&OpenWindow<CB, Enc, Store>> {
        self.open.as_ref()
    }

    #[must_use]
    pub fn in_flight_windows(&self) -> &VecDeque<SealedWindow<CB, Store>> {
        &self.in_flight
    }

    /// Close any open serial compute encoder without sealing the window.
    pub fn end_pending_encoder(&mut self, ops: &mut impl WindowOps<CB, Enc, Store>) {
        if let Some(OpenWindow::Untimed { serial_encoder, .. }) = &mut self.open {
            if let Some(encoder) = serial_encoder.take() {
                ops.end_encoder(encoder);
            }
        }
    }

    /// Take any open serial compute encoder out (used on `Drop` when no `ops` is needed).
    pub fn take_pending_encoder(&mut self) -> Option<Enc> {
        match &mut self.open {
            Some(OpenWindow::Untimed { serial_encoder, .. }) => serial_encoder.take(),
            _ => None,
        }
    }

    fn ensure_probed(&mut self, ops: &mut impl WindowOps<CB, Enc, Store>) {
        if !self.gpu_timing || self.capability != SamplingCapability::Unprobed {
            return;
        }
        match ops.probe_sampling() {
            Some((point, first_store)) => {
                self.sample_pool.push(first_store);
                self.capability = SamplingCapability::Supported(point);
            }
            None => {
                self.capability = SamplingCapability::Unsupported;
            }
        }
    }

    fn acquire_sample_store(&mut self, ops: &mut impl WindowOps<CB, Enc, Store>) -> Option<Store> {
        self.sample_pool.pop().or_else(|| ops.alloc_sample_store())
    }

    /// Acquire sample storage for a new `Timed` window, rotating the oldest
    /// in-flight window if the device refuses another buffer. Returns `None` if
    /// timing is disabled, unsupported, the step already degraded to untimed, or
    /// the device still refuses storage after rotation.
    fn acquire_window_samples(
        &mut self,
        ops: &mut impl WindowOps<CB, Enc, Store>,
    ) -> Option<(SamplingPoint, Store)> {
        if !self.gpu_timing || !self.step_timing.allows_timed_window() {
            return None;
        }
        let SamplingCapability::Supported(point) = self.capability else {
            return None;
        };
        let mut store = self.acquire_sample_store(ops);
        if store.is_none() && !self.in_flight.is_empty() {
            self.rotate_oldest_window(ops);
            store = self.acquire_sample_store(ops);
        }
        store.map(|store| (point, store))
    }

    fn build_fresh_window(
        &mut self,
        ops: &mut impl WindowOps<CB, Enc, Store>,
    ) -> OpenWindow<CB, Enc, Store> {
        match self.acquire_window_samples(ops) {
            Some((point, samples)) => OpenWindow::Timed {
                command_buffer: ops.new_command_buffer(),
                samples,
                launches: 0,
                point,
            },
            None => OpenWindow::Untimed {
                command_buffer: ops.new_command_buffer(),
                serial_encoder: None,
                launches: 0,
            },
        }
    }

    /// Prepare the open window for encoding one compute launch.
    ///
    /// Handles lazy capability probing, capacity rotation, and mid-step
    /// `gpu_timing` toggles without ever creating an untimed hole inside a
    /// timed prefix. After encoding succeeds, the caller must call
    /// [`Self::record_launch_encoded`].
    pub fn prepare_launch(
        &mut self,
        ops: &mut impl WindowOps<CB, Enc, Store>,
    ) -> &mut OpenWindow<CB, Enc, Store> {
        self.ensure_probed(ops);
        match &self.open {
            Some(OpenWindow::Timed { launches, .. }) => {
                if !self.gpu_timing {
                    if *launches == 0 {
                        // Downgrade an empty timed window in place instead of committing an empty buffer.
                        if let Some(OpenWindow::Timed {
                            command_buffer,
                            samples,
                            ..
                        }) = self.open.take()
                        {
                            self.sample_pool.push(samples);
                            self.open = Some(OpenWindow::Untimed {
                                command_buffer,
                                serial_encoder: None,
                                launches: 0,
                            });
                        }
                    } else {
                        self.seal_window(ops);
                    }
                } else if *launches >= self.config.timed_window_cap {
                    self.seal_window(ops);
                }
            }
            Some(OpenWindow::Untimed { launches, .. }) => {
                if *launches == 0 && self.gpu_timing && self.step_timing == StepTiming::Fresh {
                    // An empty untimed window opened by a blit before timing was enabled
                    // can be upgraded in place before the first launch encodes.
                    if let Some((point, samples)) = self.acquire_window_samples(ops) {
                        if let Some(OpenWindow::Untimed {
                            command_buffer,
                            serial_encoder,
                            ..
                        }) = self.open.take()
                        {
                            if let Some(encoder) = serial_encoder {
                                ops.end_encoder(encoder);
                            }
                            self.open = Some(OpenWindow::Timed {
                                command_buffer,
                                samples,
                                launches: 0,
                                point,
                            });
                        }
                    }
                } else if *launches >= self.config.untimed_window_cap {
                    self.seal_window(ops);
                }
            }
            None => {}
        }

        match self.open {
            Some(ref mut window) => window,
            None => {
                let window = self.build_fresh_window(ops);
                self.open.insert(window)
            }
        }
    }

    /// Whether [`Self::prepare_internal_dispatch`] would use the serial encoder
    /// instead of falling back to a blit.
    #[must_use]
    pub fn internal_dispatch_is_untimed(&self) -> bool {
        match &self.open {
            Some(OpenWindow::Untimed { .. }) => true,
            Some(OpenWindow::Timed { .. }) => false,
            None => {
                !self.gpu_timing
                    || !self.step_timing.allows_timed_window()
                    || !matches!(self.capability, SamplingCapability::Supported(_))
            }
        }
    }

    /// Prepare the open window for an internal (driver-owned) dispatch, such as
    /// a zero-fill, that is not a user launch.
    ///
    /// Returns the shared serial encoder only when the open window is untimed,
    /// or when no window is open and the next one would be untimed. An open
    /// timed window returns `None`, and the caller falls back to a blit. A
    /// fresh untimed window is opened through the same path as a launch. This
    /// encodes nothing, records no launch, takes no timed sample slot, leaves
    /// `StepTiming` alone, and does not count toward the untimed launch cap.
    pub fn prepare_internal_dispatch(
        &mut self,
        ops: &mut impl WindowOps<CB, Enc, Store>,
    ) -> Option<&Enc> {
        self.ensure_probed(ops);
        if self.open.is_none() {
            // Decide from the timing mode and capability alone; a timed window
            // would take a sample slot, which an internal dispatch must not do.
            if !self.internal_dispatch_is_untimed() {
                return None;
            }
            let window = self.build_fresh_window(ops);
            self.open = Some(window);
        }
        match &mut self.open {
            Some(OpenWindow::Untimed {
                command_buffer,
                serial_encoder,
                ..
            }) => {
                let encoder =
                    serial_encoder.get_or_insert_with(|| ops.new_serial_encoder(command_buffer));
                Some(&*encoder)
            }
            _ => None,
        }
    }

    /// Record that one compute launch was encoded into the currently open window.
    pub fn record_launch_encoded(&mut self) {
        match &mut self.open {
            Some(OpenWindow::Timed { launches, .. }) => {
                *launches = launches.saturating_add(1);
                self.step_timing = match self.step_timing {
                    StepTiming::Fresh => StepTiming::TimedPrefix { timed: 1 },
                    StepTiming::TimedPrefix { timed } => StepTiming::TimedPrefix {
                        timed: timed.saturating_add(1),
                    },
                    StepTiming::UntimedTail {
                        timed_prefix,
                        untimed,
                    } => {
                        debug_assert!(false, "timed window must not open during an UntimedTail");
                        StepTiming::UntimedTail {
                            timed_prefix,
                            untimed: untimed.saturating_add(1),
                        }
                    }
                };
            }
            Some(OpenWindow::Untimed { launches, .. }) => {
                *launches = launches.saturating_add(1);
                self.step_timing = match self.step_timing {
                    StepTiming::Fresh => StepTiming::UntimedTail {
                        timed_prefix: 0,
                        untimed: 1,
                    },
                    StepTiming::TimedPrefix { timed } => StepTiming::UntimedTail {
                        timed_prefix: timed,
                        untimed: 1,
                    },
                    StepTiming::UntimedTail {
                        timed_prefix,
                        untimed,
                    } => StepTiming::UntimedTail {
                        timed_prefix,
                        untimed: untimed.saturating_add(1),
                    },
                };
            }
            None => {
                debug_assert!(false, "record_launch_encoded requires an open window");
            }
        }
    }

    /// Prepare the open window for encoding a blit (`write_async`, `clear_on_device`,
    /// or `clear`). Always closes any open serial compute encoder and opens a window
    /// through the same unified path as launches so blits never create untimed holes.
    pub fn prepare_blit(&mut self, ops: &mut impl WindowOps<CB, Enc, Store>) -> &CB {
        self.ensure_probed(ops);
        self.end_pending_encoder(ops);
        match self.open {
            Some(ref window) => window.command_buffer(),
            None => {
                let window = self.build_fresh_window(ops);
                self.open.insert(window).command_buffer()
            }
        }
    }

    /// Commit the open window without waiting, rotating the oldest in-flight window
    /// if the in-flight cap is reached.
    pub fn seal_window(&mut self, ops: &mut impl WindowOps<CB, Enc, Store>) {
        let Some(window) = self.open.take() else {
            return;
        };
        let sealed = match window {
            OpenWindow::Untimed {
                command_buffer,
                serial_encoder,
                launches,
            } => {
                if let Some(encoder) = serial_encoder {
                    ops.end_encoder(encoder);
                }
                ops.commit_command_buffer(&command_buffer);
                SealedWindow {
                    command_buffer,
                    samples: None,
                    launches,
                }
            }
            OpenWindow::Timed {
                command_buffer,
                samples,
                launches,
                ..
            } => {
                ops.commit_command_buffer(&command_buffer);
                SealedWindow {
                    command_buffer,
                    samples: Some(samples),
                    launches,
                }
            }
        };
        self.in_flight.push_back(sealed);
        if self.in_flight.len() >= self.config.max_in_flight {
            self.rotate_oldest_window(ops);
        }
    }

    fn rotate_oldest_window(&mut self, ops: &mut impl WindowOps<CB, Enc, Store>) {
        let Some(window) = self.in_flight.pop_front() else {
            return;
        };
        let batch = ops.wait_and_resolve(vec![window], self.sampling_point(), false);
        self.apply_settled_batch(batch);
    }

    fn apply_settled_batch(&mut self, batch: SettledBatch<Store>) {
        self.step_windows = self.step_windows.saturating_add(batch.window_count);
        if !batch.completed_ok {
            self.step_failed = true;
        }
        self.step_points.extend(batch.points);
        self.sample_pool.extend(batch.returned_stores);
    }

    /// Seal any open window, wait for all in-flight windows, resolve timestamps,
    /// and reset per-step state.
    pub fn commit_step(&mut self, ops: &mut impl WindowOps<CB, Enc, Store>) -> CommitOutcome {
        self.seal_window(ops);
        if self.in_flight.is_empty() && self.step_windows == 0 {
            return CommitOutcome::NothingPending;
        }
        if !self.in_flight.is_empty() {
            let windows: Vec<_> = std::mem::take(&mut self.in_flight).into();
            let batch = ops.wait_and_resolve(windows, self.sampling_point(), true);
            self.apply_settled_batch(batch);
        }
        let submits = std::mem::take(&mut self.step_windows);
        let points = std::mem::take(&mut self.step_points);
        let failed = std::mem::take(&mut self.step_failed);
        self.step_timing = StepTiming::Fresh;
        if failed {
            self.last_step.clear();
            CommitOutcome::Failed { submits }
        } else {
            self.last_step = launch_times_from_samples(&points);
            CommitOutcome::Committed { submits }
        }
    }
}

/// Turn resolved counter timestamps (nanoseconds, `(start, end)` per launch)
/// into `(start_us, gpu_us)` windows: starts are normalized so the first launch
/// of the step reports 0, and both differences saturate rather than underflow.
pub(crate) fn launch_times_from_samples(points: &[u64]) -> Vec<(u64, u64)> {
    // `MTLCounterErrorValue`: the GPU could not take that sample.
    const ERROR_VALUE: u64 = u64::MAX;
    let Some(origin) = points.iter().copied().find(|point| *point != ERROR_VALUE) else {
        return vec![(0, 0); points.len() / 2];
    };
    let mut last_start = 0;
    points
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            if pair.contains(&ERROR_VALUE) {
                return (last_start, 0);
            }
            let start = pair[0].saturating_sub(origin) / 1000;
            let end = pair[1].saturating_sub(pair[0]) / 1000;
            last_start = start;
            (start, end)
        })
        .collect()
}

#[cfg(test)]
#[path = "window_machine_proof_test.rs"]
mod proof_tests;
