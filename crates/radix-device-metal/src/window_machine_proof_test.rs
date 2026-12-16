//! Bounded model check of [`WindowMachine`] and its lockstep
//! `MetalRuntime` pending-launch tracker.
//!
//! Under small capacity bounds (`timed_window_cap = 2`, `untimed_window_cap = 2`,
//! `max_in_flight = 2`, `max_stores <= 2`, at most 6 launches per step), this BFS
//! explores every reachable state across launches, blits, mid-step timing toggles,
//! sample-buffer exhaustion, window rotations, and failed commits, asserting the
//! state invariants at every state.

use super::{
    CommitOutcome, OpenWindow, SamplingCapability, SamplingPoint, SealedWindow, SettledBatch,
    StepTiming, WindowConfig, WindowMachine, WindowOps,
};
use std::collections::{HashSet, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FakeCb {
    /// Whether this command buffer is injected to fail on completion.
    will_fail: bool,
    /// Step-local launch indices encoded into this window (in exact encode order).
    launch_ids: Vec<u64>,
    /// Number of blits encoded into this window.
    blits: u8,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FakeEnc {
    open: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FakeStore {
    id: u8,
    /// `(start_ns, end_ns)` pairs written by timed launches into this store.
    /// We encode each launch's `step_launch_id` as `gpu_us = step_launch_id + 1`
    /// so `launch_times_from_samples` recovers the exact launch index!
    samples: Vec<(u64, u64)>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FakeHardware {
    probe_result: Option<SamplingPoint>,
    /// Hard cap on total sample stores the device will ever allocate.
    max_stores: u8,
    allocated_stores: u8,
    /// Whether newly created command buffers will fail on settle.
    fail_next_cb: bool,
    /// Count of open serial encoders currently unended (must be <= 1, 0 after blit/commit).
    open_encoders: u8,
}

impl WindowOps<FakeCb, FakeEnc, FakeStore> for FakeHardware {
    fn probe_sampling(&mut self) -> Option<(SamplingPoint, FakeStore)> {
        let point = self.probe_result?;
        let store = self.alloc_sample_store()?;
        Some((point, store))
    }

    fn alloc_sample_store(&mut self) -> Option<FakeStore> {
        if self.allocated_stores >= self.max_stores {
            return None;
        }
        let id = self.allocated_stores;
        self.allocated_stores += 1;
        Some(FakeStore {
            id,
            samples: Vec::new(),
        })
    }

    fn new_command_buffer(&mut self) -> FakeCb {
        let will_fail = self.fail_next_cb;
        self.fail_next_cb = false;
        FakeCb {
            will_fail,
            launch_ids: Vec::new(),
            blits: 0,
        }
    }

    fn new_serial_encoder(&mut self, _command_buffer: &FakeCb) -> FakeEnc {
        self.open_encoders += 1;
        FakeEnc { open: true }
    }

    fn end_encoder(&mut self, encoder: FakeEnc) {
        assert!(encoder.open, "encoder ended twice");
        self.open_encoders = self
            .open_encoders
            .checked_sub(1)
            .expect("open_encoders underflow");
    }

    fn commit_command_buffer(&mut self, _command_buffer: &FakeCb) {}

    fn wait_and_resolve(
        &mut self,
        windows: Vec<SealedWindow<FakeCb, FakeStore>>,
        _point: Option<SamplingPoint>,
        _is_full_settle: bool,
    ) -> SettledBatch<FakeStore> {
        let mut completed_ok = true;
        let mut points = Vec::new();
        let mut returned_stores = Vec::new();
        let window_count = windows.len() as u64;
        for window in windows {
            if window.command_buffer.will_fail {
                completed_ok = false;
            }
            if let Some(mut store) = window.samples {
                assert_eq!(
                    store.samples.len() as u64,
                    window.launches,
                    "timed window sample count must match encoded launch count"
                );
                for (start, end) in store.samples.drain(..) {
                    points.push(start);
                    points.push(end);
                }
                returned_stores.push(store);
            }
        }
        SettledBatch {
            completed_ok,
            points,
            returned_stores,
            window_count,
        }
    }
}

/// Mirror of `MetalRuntime`'s pending queue + submit-counter flush logic.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct RuntimeShadow {
    pending: Vec<u64>,
    driver_submits: u64,
    flushed_submits: u64,
    timed_total: u64,
    untimed_total: u64,
}

impl RuntimeShadow {
    fn new() -> Self {
        Self {
            pending: Vec::new(),
            driver_submits: 0,
            flushed_submits: 0,
            timed_total: 0,
            untimed_total: 0,
        }
    }

    fn flush_stats(&mut self, last_step: &[(u64, u64)]) {
        let committed = self.driver_submits > self.flushed_submits;
        self.flushed_submits = self.driver_submits;
        if committed {
            if !self.pending.is_empty() {
                let sampled_count = if last_step.len() <= self.pending.len() {
                    last_step.len()
                } else {
                    0
                };
                // Verify exact prefix attribution: every sampled launch i got timestamp i+1 us.
                for (index, (_, gpu_us)) in last_step.iter().enumerate().take(sampled_count) {
                    assert_eq!(
                        *gpu_us,
                        self.pending[index] + 1,
                        "GPU timestamp misattributed: slot {index} expected launch {}, got {}",
                        self.pending[index],
                        gpu_us.saturating_sub(1),
                    );
                }
                self.timed_total += sampled_count as u64;
                self.untimed_total += (self.pending.len() - sampled_count) as u64;
                self.pending.clear();
            }
        }
    }
}

/// Canonical, hashable snapshot of the entire coupled system for BFS deduplication.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ModelKey {
    capability: SamplingCapability,
    gpu_timing: bool,
    step_timing: StepTiming,
    open_kind: Option<(bool, bool, u64, bool)>, // (is_timed, has_serial_enc, launches, will_fail)
    in_flight: Vec<(bool, u64, bool)>,          // (has_samples, launches, will_fail)
    sample_pool_len: usize,
    step_windows: u64,
    step_failed: bool,
    last_step_len: usize,
    allocated_stores: u8,
    open_encoders: u8,
    fail_next_cb: bool,
    runtime_pending_len: usize,
}

/// Launch placement captured around an internal dispatch: it must not change
/// any launch id, timed sample slot, `StepTiming`, or pending runtime launch.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DispatchSnapshot {
    timed_prefix: u64,
    total_launches: u64,
    open_launch_ids: Vec<u64>,
    open_samples: Vec<(u64, u64)>,
    open_launches: u64,
    in_flight: Vec<(Vec<u64>, u64, Vec<(u64, u64)>)>,
    runtime_pending: Vec<u64>,
}

#[derive(Clone, Debug)]
struct ModelState {
    machine: WindowMachine<FakeCb, FakeEnc, FakeStore>,
    hw: FakeHardware,
    runtime: RuntimeShadow,
    /// Exact sequence of `(is_timed)` for every launch in the current step.
    step_launch_log: Vec<bool>,
}

impl Clone for WindowMachine<FakeCb, FakeEnc, FakeStore> {
    fn clone(&self) -> Self {
        let mut cloned = Self::new(self.config);
        cloned.capability = self.capability;
        cloned.gpu_timing = self.gpu_timing;
        cloned.step_timing = self.step_timing;
        cloned.open = self.open.as_ref().map(|w| match w {
            OpenWindow::Untimed {
                command_buffer,
                serial_encoder,
                launches,
            } => OpenWindow::Untimed {
                command_buffer: command_buffer.clone(),
                serial_encoder: serial_encoder.clone(),
                launches: *launches,
            },
            OpenWindow::Timed {
                command_buffer,
                samples,
                launches,
                point,
            } => OpenWindow::Timed {
                command_buffer: command_buffer.clone(),
                samples: samples.clone(),
                launches: *launches,
                point: *point,
            },
        });
        cloned.in_flight = self
            .in_flight
            .iter()
            .map(|w| SealedWindow {
                command_buffer: w.command_buffer.clone(),
                samples: w.samples.clone(),
                launches: w.launches,
            })
            .collect();
        cloned.sample_pool = self.sample_pool.clone();
        cloned.step_points = self.step_points.clone();
        cloned.step_windows = self.step_windows;
        cloned.step_failed = self.step_failed;
        cloned.last_step = self.last_step.clone();
        cloned
    }
}

impl ModelState {
    fn key(&self) -> ModelKey {
        let open_kind = self.machine.open_window().map(|w| match w {
            OpenWindow::Untimed {
                command_buffer,
                serial_encoder,
                launches,
            } => (
                false,
                serial_encoder.is_some(),
                *launches,
                command_buffer.will_fail,
            ),
            OpenWindow::Timed {
                command_buffer,
                launches,
                ..
            } => (true, false, *launches, command_buffer.will_fail),
        });
        let in_flight = self
            .machine
            .in_flight_windows()
            .iter()
            .map(|w| (w.samples.is_some(), w.launches, w.command_buffer.will_fail))
            .collect();
        ModelKey {
            capability: self.machine.capability(),
            gpu_timing: self.machine.gpu_timing(),
            step_timing: self.machine.step_timing(),
            open_kind,
            in_flight,
            sample_pool_len: self.machine.sample_pool_len(),
            step_windows: self.machine.step_windows,
            step_failed: self.machine.step_failed,
            last_step_len: self.machine.last_step().len(),
            allocated_stores: self.hw.allocated_stores,
            open_encoders: self.hw.open_encoders,
            fail_next_cb: self.hw.fail_next_cb,
            runtime_pending_len: self.runtime.pending.len(),
        }
    }

    /// Global invariants checked at EVERY reachable state in the BFS.
    fn assert_invariants(&self, max_in_flight: usize) {
        // 1. Sample-store conservation: no leaked or duplicated SampleStores.
        let open_stores = usize::from(self.machine.open_window().is_some_and(OpenWindow::is_timed));
        let in_flight_stores = self
            .machine
            .in_flight_windows()
            .iter()
            .filter(|w| w.samples.is_some())
            .count();
        assert_eq!(
            open_stores + in_flight_stores + self.machine.sample_pool_len(),
            usize::from(self.hw.allocated_stores),
            "sample store conservation violated"
        );

        // 2. Open serial encoder count matches the open Untimed window exactly.
        let expected_open_encoders = u8::from(matches!(
            self.machine.open_window(),
            Some(OpenWindow::Untimed {
                serial_encoder: Some(_),
                ..
            })
        ));
        assert_eq!(
            self.hw.open_encoders, expected_open_encoders,
            "serial encoder leak or mismatch"
        );

        // 3. In-flight window cap strictly maintained by rotation.
        assert!(
            self.machine.in_flight_len() < max_in_flight,
            "in_flight len {} reached cap {}",
            self.machine.in_flight_len(),
            max_in_flight
        );

        // 4. Strict prefix invariant on the encoded launch log:
        //    no Timed launch may EVER follow an Untimed launch in the same step.
        let mut saw_untimed = false;
        let mut timed_count = 0_u64;
        for &was_timed in &self.step_launch_log {
            if was_timed {
                assert!(
                    !saw_untimed,
                    "prefix invariant violated: timed launch followed untimed launch ({:?})",
                    self.step_launch_log
                );
                timed_count += 1;
            } else {
                saw_untimed = true;
            }
        }
        assert_eq!(
            self.machine.step_timing().timed_prefix(),
            timed_count,
            "step_timing.timed_prefix diverged from actual launch log"
        );
        assert_eq!(
            self.machine.step_timing().total_launches(),
            self.step_launch_log.len() as u64,
            "step_timing.total_launches diverged from actual launch log"
        );

        // 5. Runtime shadow-queue lockstep invariant:
        //    MetalRuntime's pending vector always equals the step's encoded launches.
        assert_eq!(
            self.runtime.pending.len(),
            self.step_launch_log.len(),
            "MetalRuntime pending queue diverged from WindowMachine step launches"
        );
    }

    fn apply_launch(&mut self) {
        let step_idx = self.step_launch_log.len() as u64;
        let window = self.machine.prepare_launch(&mut self.hw);
        let was_timed = match window {
            OpenWindow::Timed {
                command_buffer,
                samples,
                ..
            } => {
                // Encode launch index as (start=0, end=(step_idx+1)*1000 ns) => gpu_us = step_idx+1.
                samples.samples.push((0, (step_idx + 1) * 1000));
                command_buffer.launch_ids.push(step_idx);
                true
            }
            OpenWindow::Untimed {
                command_buffer,
                serial_encoder,
                ..
            } => {
                if serial_encoder.is_none() {
                    self.hw.open_encoders += 1;
                    *serial_encoder = Some(FakeEnc { open: true });
                }
                command_buffer.launch_ids.push(step_idx);
                false
            }
        };
        // Responsiveness invariant: when gpu_timing is false, no launch is timed.
        if !self.machine.gpu_timing() {
            assert!(!was_timed, "launch was timed while gpu_timing == false");
        }
        self.machine.record_launch_encoded();
        self.step_launch_log.push(was_timed);
        self.runtime.pending.push(step_idx);
    }

    fn apply_blit(&mut self) {
        let _cb = self.machine.prepare_blit(&mut self.hw);
        // After prepare_blit, no serial compute encoder may remain open.
        assert_eq!(
            self.hw.open_encoders, 0,
            "serial encoder still open during blit"
        );
    }

    fn dispatch_snapshot(&self) -> DispatchSnapshot {
        let (open_launch_ids, open_samples, open_launches) = match self.machine.open_window() {
            Some(OpenWindow::Untimed {
                command_buffer,
                launches,
                ..
            }) => (command_buffer.launch_ids.clone(), Vec::new(), *launches),
            Some(OpenWindow::Timed {
                command_buffer,
                samples,
                launches,
                ..
            }) => (
                command_buffer.launch_ids.clone(),
                samples.samples.clone(),
                *launches,
            ),
            None => (Vec::new(), Vec::new(), 0),
        };
        let in_flight = self
            .machine
            .in_flight_windows()
            .iter()
            .map(|window| {
                (
                    window.command_buffer.launch_ids.clone(),
                    window.launches,
                    window
                        .samples
                        .as_ref()
                        .map_or_else(Vec::new, |samples| samples.samples.clone()),
                )
            })
            .collect();
        DispatchSnapshot {
            timed_prefix: self.machine.step_timing().timed_prefix(),
            total_launches: self.machine.step_timing().total_launches(),
            open_launch_ids,
            open_samples,
            open_launches,
            in_flight,
            runtime_pending: self.runtime.pending.clone(),
        }
    }

    fn apply_internal_dispatch(&mut self) {
        let before = self.dispatch_snapshot();
        let before_open_encoders = self.hw.open_encoders;
        let returned_untimed = self
            .machine
            .prepare_internal_dispatch(&mut self.hw)
            .is_some();
        assert_eq!(
            self.dispatch_snapshot(),
            before,
            "internal dispatch changed launch ids, timed samples, StepTiming, or pending launches"
        );
        assert!(
            self.hw.open_encoders >= before_open_encoders,
            "internal dispatch ended a live serial encoder"
        );
        if returned_untimed {
            assert!(
                matches!(
                    self.machine.open_window(),
                    Some(OpenWindow::Untimed {
                        serial_encoder: Some(_),
                        ..
                    })
                ),
                "internal dispatch returned without an open serial encoder"
            );
            assert_eq!(
                self.hw.open_encoders, 1,
                "internal dispatch left the serial encoder count wrong"
            );
        }
    }

    fn apply_commit(&mut self) {
        let expected_timed = self.machine.step_timing().timed_prefix() as usize;
        let outcome = self.machine.commit_step(&mut self.hw);
        match outcome {
            CommitOutcome::NothingPending => {
                assert!(self.step_launch_log.is_empty());
            }
            CommitOutcome::Committed { submits } => {
                assert!(submits >= 1);
                assert_eq!(
                    self.machine.last_step().len(),
                    expected_timed,
                    "last_step len must equal timed prefix count"
                );
                self.runtime.driver_submits += submits;
                self.runtime.flush_stats(self.machine.last_step());
                self.step_launch_log.clear();
            }
            CommitOutcome::Failed { submits } => {
                assert!(submits >= 1);
                assert!(
                    self.machine.last_step().is_empty(),
                    "failed commit must clear stale last_step"
                );
                self.runtime.driver_submits += submits;
                // Mirrors fixed MetalRuntime: flush_stats runs even on commit error!
                self.runtime.flush_stats(self.machine.last_step());
                self.step_launch_log.clear();
            }
        }
        assert_eq!(self.machine.step_timing(), StepTiming::Fresh);
        assert_eq!(self.machine.in_flight_len(), 0);
        assert!(self.machine.open_window().is_none());
    }
}

#[derive(Clone, Copy, Debug)]
enum Action {
    Launch,
    InternalDispatch,
    Blit,
    SetTiming(bool),
    ArmNextCbFailure,
    Seal,
    Commit,
}

const ALL_ACTIONS: [Action; 7] = [
    Action::Launch,
    Action::InternalDispatch,
    Action::Blit,
    Action::SetTiming(true),
    Action::SetTiming(false),
    Action::Seal,
    Action::Commit,
];

fn explore_configuration(
    probe_result: Option<SamplingPoint>,
    max_stores: u8,
    include_cb_failures: bool,
) -> usize {
    let config = WindowConfig {
        timed_window_cap: 2,
        untimed_window_cap: 2,
        max_in_flight: 2,
    };
    let initial = ModelState {
        machine: WindowMachine::new(config),
        hw: FakeHardware {
            probe_result,
            max_stores,
            allocated_stores: 0,
            fail_next_cb: false,
            open_encoders: 0,
        },
        runtime: RuntimeShadow::new(),
        step_launch_log: Vec::new(),
    };
    initial.assert_invariants(config.max_in_flight);

    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    visited.insert(initial.key());
    queue.push_back(initial);

    // Cap launches per step at 6 (3 full windows of cap 2, forcing rotation + settle).
    const MAX_STEP_LAUNCHES: usize = 6;

    while let Some(state) = queue.pop_front() {
        let mut actions = ALL_ACTIONS.to_vec();
        if include_cb_failures && !state.hw.fail_next_cb {
            actions.push(Action::ArmNextCbFailure);
        }
        for action in actions {
            if matches!(action, Action::Launch) && state.step_launch_log.len() >= MAX_STEP_LAUNCHES
            {
                continue;
            }
            if matches!(action, Action::Seal)
                && state
                    .machine
                    .open_window()
                    .is_some_and(|window| window.launches() == 0)
            {
                continue;
            }
            let mut next = state.clone();
            match action {
                Action::Launch => next.apply_launch(),
                Action::InternalDispatch => next.apply_internal_dispatch(),
                Action::Blit => next.apply_blit(),
                Action::SetTiming(enabled) => next.machine.set_gpu_timing(enabled),
                Action::ArmNextCbFailure => next.hw.fail_next_cb = true,
                Action::Seal => next.machine.seal_window(&mut next.hw),
                Action::Commit => next.apply_commit(),
            }
            next.assert_invariants(config.max_in_flight);
            let key = next.key();
            if visited.insert(key) {
                queue.push_back(next);
            }
        }
    }
    visited.len()
}

#[test]
fn bounded_model_check_verifies_window_machine_invariants_across_device_modes() {
    // 1. Apple GPU (StageBoundary) with tight sample-buffer ceiling (forces rotation & mid-step exhaustion).
    let stage_tight = explore_configuration(Some(SamplingPoint::StageBoundary), 1, true);
    assert!(stage_tight > 100);

    // 2. Apple GPU with 2 sample buffers (allows full in-flight pipeline before rotation).
    let stage_two = explore_configuration(Some(SamplingPoint::StageBoundary), 2, true);
    assert!(stage_two > 100);

    // 3. Discrete GPU (DispatchBoundary) with 2 sample buffers.
    let dispatch_two = explore_configuration(Some(SamplingPoint::DispatchBoundary), 2, false);
    assert!(dispatch_two > 50);

    // 4. Unsupported sampling device (sticky fallback to untimed path).
    let unsupported = explore_configuration(None, 0, true);
    assert!(unsupported > 20);

    eprintln!(
        "WindowMachine BFS proof verified {} reachable states (stage_tight={}, stage_two={}, dispatch_two={}, unsupported={})",
        stage_tight + stage_two + dispatch_two + unsupported,
        stage_tight,
        stage_two,
        dispatch_two,
        unsupported,
    );
}
