//! Integration tests for device-resident early-exit stop-predicate gating
//! (`radix-kir-lower::stop_gate`) driven under chunked dispatch
//! (`radix_device_core::gated_dispatch::GatedDispatch`):
//! - Gating real lowered recipes (`row_stats` RMSNorm, `gemv`), KV-cache update
//!   and single-workgroup `ReadWrite` state-update kernels on a shared `u32`
//!   stop predicate word.
//! - Executing the gated multi-kernel step chain through `radix-kir-oracle`
//!   under chunked dispatch (`GatedDispatch`): stopping on step 0, middle step,
//!   across chunk boundaries, and on the final step leaves outputs, KV cache,
//!   intermediates and loop state bit-identical for every trailing step.

use radix_device_core::gated_dispatch::{GatedChunkConfig, GatedDispatch, StepPermit};
use radix_device_core::runtime::LaunchId;
use radix_kir::build::expr::{add, eq, ge, lit_u32, mul};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::{Axis, Expr, StorePolicy};
use radix_kir::param::Access;
use radix_kir::types::AccessWidth as KirAccessWidth;
use radix_kir::{Determinism, KernelTier, Launch, Program, ScalarType, Size, Target, validate};
use radix_kir_lower::gemv::{CrossLaneFold, GemvProduct, GemvSpec, build as build_gemv};
use radix_kir_lower::row_stats::{
    Epsilon, RowClass, RowKind, RowParam, RowStatSpec, build as build_row_stats,
};
use radix_kir_lower::stop_gate::{STOP_FLAG_WORD_BYTES, StopGateSpec, gate_program};
use radix_kir_oracle::{Buffer, Memory, run};

const DIM: usize = 8;
const MAX_STEPS: usize = 8;
const SENTINEL_F32: f32 = -999.25;
const SENTINEL_U32: u32 = 0xDEAD_BEEF;

/// Layout of the device-resident `u32` loop-state buffer:
/// - word 0 (byte 0): `pos` (current decode step index)
/// - word 1 (byte 4): `done` (stop predicate: 0 = run, nonzero = stop)
/// - word 2 (byte 8): `stop_after_pos` (generic caller threshold: set `done = 1`
///   after writing step `pos >= stop_after_pos`)
const STATE_POS_WORD: u32 = 0;
const STATE_DONE_WORD: u32 = 1;
const STATE_LIMIT_WORD: u32 = 2;

fn metal() -> Target {
    Target::metal()
}

fn state_stop_spec() -> StopGateSpec {
    StopGateSpec::at_byte_offset("state", u64::from(STATE_DONE_WORD) * STOP_FLAG_WORD_BYTES)
        .expect("4-byte aligned done offset")
}

/// Real lowered RMSNorm recipe (`row_stats`) over `[1, DIM]`.
fn rms_norm_program() -> Program {
    let spec = RowStatSpec {
        name: "step_rms".to_owned(),
        kind: RowKind::RmsNorm,
        params: vec![
            RowParam::Input("x".to_owned(), ScalarType::F32),
            RowParam::Gamma("gamma".to_owned(), ScalarType::F32),
            RowParam::Output("norm".to_owned(), ScalarType::F32),
        ],
        rows: Size::lit(1),
        width: Size::lit(DIM as u64),
        epsilon: Some(Epsilon::Literal(1e-5)),
        scale: None,
        determinism: Determinism::Deterministic,
    };
    build_row_stats(&spec, &metal(), KernelTier::Default, RowClass::Standard)
        .expect("lower rms_norm")
}

/// Real lowered GEMV recipe over `[DIM, DIM] * [DIM] -> [DIM]`.
fn gemv_program() -> Program {
    let spec = GemvSpec {
        name: "step_proj".to_owned(),
        input: ("norm".to_owned(), ScalarType::F32),
        width: Size::lit(DIM as u64),
        products: vec![GemvProduct {
            weight: ("w".to_owned(), ScalarType::F32),
            output: ("proj".to_owned(), ScalarType::F32),
            rows: Size::lit(DIM as u64),
        }],
        cross_lane: CrossLaneFold::Defined,
        determinism: Determinism::Deterministic,
        scaled: None,
    };
    build_gemv(&spec, &metal(), KernelTier::Default).expect("lower gemv")
}

/// KV-cache update kernel: writes `proj[0..DIM]` into `kv_cache[pos * DIM + i]`
/// where `pos = state[0]`. Reads `state` read-only.
fn kv_cache_update_program() -> Program {
    let target = metal();
    let mut k = KernelBuilder::new("step_kv_update");
    let proj = k.buffer("proj", ScalarType::F32, Access::Read);
    let kv_cache = k.buffer("kv_cache", ScalarType::F32, Access::ReadWrite);
    let state = k.buffer("state", ScalarType::U32, Access::Read);

    let tid = Expr::ThreadId(Axis::X);
    let pos = k.bind(state.load(lit_u32(STATE_POS_WORD)));
    let slot = k.bind(add(mul(pos, lit_u32(DIM as u32)), tid.clone()));
    let val = k.bind(proj.load(tid));
    k.store(kv_cache.at(slot), val);

    let mut p = ProgramBuilder::new("step_kv_update", &target, KernelTier::Default);
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(DIM as u64), Size::lit(1)),
    );
    p.build()
}

/// Single-workgroup (`1×1×1`) state-update kernel with a workgroup barrier:
/// computes a per-step summary word from `proj`, records it into
/// `output_tokens[pos]`, copies `proj` into `x` for the next step, advances
/// `state[pos] += 1`, and sets `state[done] = 1` when `pos >= state[limit]`.
///
/// The kernel itself carries no sampling or EOS policy — the caller controls
/// `state[limit]` as a generic threshold.
fn state_update_program() -> Program {
    let target = metal();
    let mut k = KernelBuilder::new("step_state_update");
    let proj = k.buffer("proj", ScalarType::F32, Access::Read);
    let x = k.buffer("x", ScalarType::F32, Access::ReadWrite);
    let output_tokens = k.buffer("output_tokens", ScalarType::U32, Access::ReadWrite);
    let state = k.buffer("state", ScalarType::U32, Access::ReadWrite);
    let shared = k.shared("lane_vals", ScalarType::F32, Size::lit(DIM as u64));

    let tid = Expr::ThreadId(Axis::X);
    // Phase one: every lane copies its projected activation into threadgroup
    // memory and refreshes `x` for the next step, then synchronizes.
    let v = k.bind(proj.load(tid.clone()));
    k.store(shared.at(tid.clone()), v.clone());
    k.store(x.at(tid.clone()), v);
    k.barrier();

    // Phase two: lane 0 records the step index + 100 into output_tokens[pos],
    // increments pos, and raises done when the generic threshold is reached.
    k.if_then(eq(tid, lit_u32(0)), |b| {
        let pos = b.bind(state.load(lit_u32(STATE_POS_WORD)));
        let limit = b.bind(state.load(lit_u32(STATE_LIMIT_WORD)));
        b.store_with(
            output_tokens.at(pos.clone()),
            add(pos.clone(), lit_u32(100)),
            KirAccessWidth::W1,
            StorePolicy::Wrapping,
        );
        b.store_with(
            state.at(lit_u32(STATE_POS_WORD)),
            add(pos.clone(), lit_u32(1)),
            KirAccessWidth::W1,
            StorePolicy::Wrapping,
        );
        b.if_then(ge(pos, limit), |stop| {
            stop.store(state.at(lit_u32(STATE_DONE_WORD)), lit_u32(1));
        });
    });

    let mut p = ProgramBuilder::new("step_state_update", &target, KernelTier::Default);
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(DIM as u64), Size::lit(1)),
    );
    p.build()
}

struct GatedStepPipeline {
    rms: Program,
    gemv: Program,
    kv_update: Program,
    state_update: Program,
}

impl GatedStepPipeline {
    fn build() -> Self {
        let spec = state_stop_spec();
        let rms = gate_program(&rms_norm_program(), &spec).expect("gate rms");
        let gemv = gate_program(&gemv_program(), &spec).expect("gate gemv");
        let kv_update = gate_program(&kv_cache_update_program(), &spec).expect("gate kv");
        let state_update = gate_program(&state_update_program(), &spec).expect("gate state_update");
        for prog in [&rms, &gemv, &kv_update, &state_update] {
            validate(prog, &metal()).unwrap_or_else(|e| panic!("{} invalid: {e:?}", prog.name));
        }
        Self {
            rms,
            gemv,
            kv_update,
            state_update,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct DecodeBuffers {
    x: Vec<f32>,
    gamma: Vec<f32>,
    w: Vec<f32>,
    norm: Vec<f32>,
    proj: Vec<f32>,
    kv_cache: Vec<f32>,
    output_tokens: Vec<u32>,
    state: Vec<u32>,
}

impl DecodeBuffers {
    fn new(initial_done: u32, stop_after_pos: u32) -> Self {
        let x: Vec<f32> = (0..DIM).map(|i| 0.5 + (i as f32) * 0.25).collect();
        let gamma = vec![1.0_f32; DIM];
        // Simple well-conditioned matrix so each step produces distinct outputs.
        let mut w = vec![0.0_f32; DIM * DIM];
        for r in 0..DIM {
            for c in 0..DIM {
                w[r * DIM + c] = if r == c {
                    0.75
                } else if (r + 1) % DIM == c {
                    0.25
                } else {
                    0.0
                };
            }
        }
        Self {
            x,
            gamma,
            w,
            norm: vec![SENTINEL_F32; DIM],
            proj: vec![SENTINEL_F32; DIM],
            kv_cache: vec![SENTINEL_F32; MAX_STEPS * DIM],
            output_tokens: vec![SENTINEL_U32; MAX_STEPS],
            state: vec![0, initial_done, stop_after_pos],
        }
    }

    fn execute_one_step(&mut self, pipe: &GatedStepPipeline) {
        // 1. RMSNorm: x, gamma, state -> norm
        let mut mem = Memory::new()
            .with_buffer("x", Buffer::from_f32(&self.x))
            .with_buffer("gamma", Buffer::from_f32(&self.gamma))
            .with_buffer("norm", Buffer::from_f32(&self.norm))
            .with_buffer("state", Buffer::from_u32(&self.state));
        run(&pipe.rms, &mut mem).expect("run gated rms");
        self.norm = mem.buffer("norm").unwrap().f32s();

        // 2. GEMV: norm, w, state -> proj
        let mut mem = Memory::new()
            .with_buffer("norm", Buffer::from_f32(&self.norm))
            .with_buffer("w", Buffer::from_f32(&self.w))
            .with_buffer("proj", Buffer::from_f32(&self.proj))
            .with_buffer("state", Buffer::from_u32(&self.state));
        run(&pipe.gemv, &mut mem).expect("run gated gemv");
        self.proj = mem.buffer("proj").unwrap().f32s();

        // 3. KV-cache update: proj, kv_cache, state -> kv_cache
        let mut mem = Memory::new()
            .with_buffer("proj", Buffer::from_f32(&self.proj))
            .with_buffer("kv_cache", Buffer::from_f32(&self.kv_cache))
            .with_buffer("state", Buffer::from_u32(&self.state));
        run(&pipe.kv_update, &mut mem).expect("run gated kv_update");
        self.kv_cache = mem.buffer("kv_cache").unwrap().f32s();

        // 4. State update: proj, x, output_tokens, state -> x, output_tokens, state
        let mut mem = Memory::new()
            .with_buffer("proj", Buffer::from_f32(&self.proj))
            .with_buffer("x", Buffer::from_f32(&self.x))
            .with_buffer("output_tokens", Buffer::from_u32(&self.output_tokens))
            .with_buffer("state", Buffer::from_u32(&self.state));
        run(&pipe.state_update, &mut mem).expect("run gated state_update");
        self.x = mem.buffer("x").unwrap().f32s();
        self.output_tokens = mem.buffer("output_tokens").unwrap().u32s();
        self.state = mem.buffer("state").unwrap().u32s();
    }

    fn assert_bit_identical(&self, other: &Self, context: &str) {
        let bits = |xs: &[f32]| xs.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&self.x), bits(&other.x), "{context}: x differs");
        assert_eq!(
            bits(&self.norm),
            bits(&other.norm),
            "{context}: norm differs"
        );
        assert_eq!(
            bits(&self.proj),
            bits(&other.proj),
            "{context}: proj differs"
        );
        assert_eq!(
            bits(&self.kv_cache),
            bits(&other.kv_cache),
            "{context}: kv_cache differs"
        );
        assert_eq!(
            self.output_tokens, other.output_tokens,
            "{context}: output_tokens differs"
        );
        assert_eq!(self.state, other.state, "{context}: loop state differs");
    }
}

/// Drive `max_steps` through `GatedDispatch` (chunk width `chunk_steps`,
/// `max_in_flight = 2`) where each encoded step queues all 4 gated kernels
/// and executes them in order when chunks settle.
fn run_chunked(
    pipe: &GatedStepPipeline,
    bufs: &mut DecodeBuffers,
    config: GatedChunkConfig,
    max_steps: usize,
) -> (usize, u64) {
    let mut machine = GatedDispatch::new(config).expect("valid config");
    let mut steps_executed = 0usize;
    let mut settlements = 0u64;
    let mut queued_steps = 0usize;
    let mut next_launch = 1u64;
    let drain = |bufs: &mut DecodeBuffers,
                 machine: &mut GatedDispatch,
                 queued_steps: &mut usize,
                 steps_executed: &mut usize,
                 settlements: &mut u64| {
        while machine.in_flight() > 0 {
            for _ in 0..*queued_steps {
                bufs.execute_one_step(pipe);
                *steps_executed += 1;
            }
            *queued_steps = 0;
            let stopped = bufs.state[STATE_DONE_WORD as usize] != 0;
            machine.settled(stopped).expect("drain settle");
            *settlements += 1;
        }
    };

    for _ in 0..max_steps {
        loop {
            match machine.before_step() {
                StepPermit::Encode => {
                    queued_steps += 1;
                    machine
                        .step_encoded(LaunchId::new(next_launch))
                        .expect("encoded");
                    next_launch += 1;
                    break;
                }
                StepPermit::Settle => {
                    for _ in 0..queued_steps {
                        bufs.execute_one_step(pipe);
                        steps_executed += 1;
                    }
                    queued_steps = 0;
                    let stopped = bufs.state[STATE_DONE_WORD as usize] != 0;
                    machine.settled(stopped).expect("settled");
                    settlements += 1;
                }
                StepPermit::Stopped => {
                    machine.seal_chunk();
                    drain(
                        bufs,
                        &mut machine,
                        &mut queued_steps,
                        &mut steps_executed,
                        &mut settlements,
                    );
                    return (steps_executed, settlements);
                }
            }
        }
    }
    machine.seal_chunk();
    drain(
        bufs,
        &mut machine,
        &mut queued_steps,
        &mut steps_executed,
        &mut settlements,
    );
    (steps_executed, settlements)
}

#[test]
fn trailing_steps_in_chunk_leave_outputs_cache_and_state_bit_identical() {
    let pipe = GatedStepPipeline::build();
    let config = GatedChunkConfig {
        chunk_steps: 4,
        max_in_flight: 2,
    };

    // Test stopping on:
    // - step 0 (first step of chunk 0; trailing steps 1..=7 must be no-ops)
    // - step 1 (middle of chunk 0; trailing steps 2..=7 must be no-ops)
    // - step 3 (last step of chunk 0; trailing chunk 1 steps 4..=7 must be no-ops)
    // - step 5 (middle of chunk 1 across a chunk boundary; trailing steps 6..=7 no-ops)
    // - step 7 (final step of the entire run)
    for stop_after_pos in [0u32, 1, 3, 5, 7] {
        // Reference: single-step execution that halts immediately when `done` rises.
        let mut single_step = DecodeBuffers::new(0, stop_after_pos);
        for _ in 0..MAX_STEPS {
            if single_step.state[STATE_DONE_WORD as usize] != 0 {
                break;
            }
            single_step.execute_one_step(&pipe);
        }

        // Chunked execution: trailing steps inside the chunk (and in-flight
        // overlapping chunk) STILL run every gated kernel on the device.
        let mut chunked = DecodeBuffers::new(0, stop_after_pos);
        let (executed, settlements) = run_chunked(&pipe, &mut chunked, config, MAX_STEPS);

        let expected_pos = stop_after_pos + 1;
        assert_eq!(
            single_step.state[STATE_POS_WORD as usize], expected_pos,
            "reference pos for stop_after_pos={stop_after_pos}"
        );
        assert_eq!(
            single_step.state[STATE_DONE_WORD as usize], 1,
            "reference done for stop_after_pos={stop_after_pos}"
        );
        // Trailing steps actually ran (proving the kernel gates did the work,
        // not merely host suppression).
        assert!(
            executed >= expected_pos as usize,
            "chunked must execute at least the active steps"
        );
        if stop_after_pos < 7 {
            assert!(
                executed > expected_pos as usize,
                "stop_after_pos={stop_after_pos} must have trailing gated steps executed (got {executed})"
            );
        }
        assert!(settlements < MAX_STEPS as u64, "no per-step host sync");

        chunked.assert_bit_identical(
            &single_step,
            &format!("chunked vs single-step (stop_after_pos={stop_after_pos})"),
        );

        // Verify untouched KV-cache rows and output slots past `expected_pos`
        // still hold their exact initial sentinels.
        for step in (expected_pos as usize)..MAX_STEPS {
            assert_eq!(
                chunked.output_tokens[step], SENTINEL_U32,
                "output_tokens[{step}] mutated after stop_after_pos={stop_after_pos}"
            );
            for d in 0..DIM {
                assert_eq!(
                    chunked.kv_cache[step * DIM + d].to_bits(),
                    SENTINEL_F32.to_bits(),
                    "kv_cache[{step},{d}] mutated after stop_after_pos={stop_after_pos}"
                );
            }
        }
    }
}
