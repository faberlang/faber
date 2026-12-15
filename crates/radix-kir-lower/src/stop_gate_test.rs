//! Tests for device-resident early-exit stop-predicate gating in
//! `radix-kir-lower`:
//! - Gating real lowered recipes (`row_stats` RMSNorm, `gemv`), KV-cache update
//!   and single-workgroup `ReadWrite` state-update kernels on a shared `u32`
//!   stop predicate word.
//! - Validating every gated program for Metal.
//! - Executing the gated multi-kernel step chain through `radix-kir-oracle`
//!   with a pre-set stop flag to verify outputs, KV cache, intermediates and
//!   loop state remain bit-identical. (Chunked `GatedDispatch` integration lives
//!   in `device/radix-device-core/tests/stop_gate_gated_dispatch.rs`.)
//! - Multi-stage scratch programs, idempotence, and fail-closed refusals.

use crate::gemv::{CrossLaneFold, GemvProduct, GemvSpec, build as build_gemv};
use crate::row_stats::{
    Epsilon, RowClass, RowKind, RowParam, RowStatSpec, build as build_row_stats,
};
use crate::stop_gate::{
    DEFAULT_STOP_FLAG_BUFFER, STOP_FLAG_WORD_BYTES, StopGateError, StopGateSpec, gate_program,
    stop_gate_stmt,
};
use radix_kir::build::expr::{add, eq, ge, lit_u32, mul};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::{Axis, Expr, StorePolicy};
use radix_kir::param::Access;
use radix_kir::program::{RoutineCall, RoutineOp, ScratchInit, Stage, StageSpan, StageWork};
use radix_kir::types::AccessWidth as KirAccessWidth;
use radix_kir::{Determinism, KernelTier, Launch, Program, ScalarType, Size, Target, validate};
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

#[test]
fn preset_stop_flag_guards_all_step_kernels_and_preserves_every_buffer() {
    let pipe = GatedStepPipeline::build();
    let initial = DecodeBuffers::new(1, 3);
    let mut bufs = initial.clone();

    // Execute an entire 4-step chunk while `done` is already nonzero.
    for _ in 0..4 {
        bufs.execute_one_step(&pipe);
    }

    // Every output, intermediate, KV-cache slot, and loop state word is
    // bit-identical to its pre-launch sentinel values.
    bufs.assert_bit_identical(&initial, "pre-set stop flag");
    assert_eq!(bufs.state[STATE_POS_WORD as usize], 0);
    assert_eq!(bufs.state[STATE_DONE_WORD as usize], 1);
    assert!(bufs.output_tokens.iter().all(|&tok| tok == SENTINEL_U32));
    assert!(
        bufs.kv_cache
            .iter()
            .all(|v| v.to_bits() == SENTINEL_F32.to_bits())
    );
}

#[test]
fn multistage_program_with_scratch_gates_every_stage() {
    let target = metal();
    let mut p = ProgramBuilder::new("two_stage_scratch", &target, KernelTier::Default);
    let tmp = p.scratch("tmp", ScalarType::F32, Size::lit(4), ScratchInit::Undefined);

    let mut s0 = KernelBuilder::new("produce");
    let inp = s0.buffer("inp", ScalarType::F32, Access::Read);
    let tmp0 = tmp.clone();
    let tid0 = Expr::ThreadId(Axis::X);
    s0.store(tmp0.at(tid0.clone()), inp.load(tid0));
    p.stage(s0.finish(), Launch::linear(Size::lit(4), Size::lit(1)));

    let mut s1 = KernelBuilder::new("consume");
    let out = s1.buffer("out", ScalarType::F32, Access::Write);
    let tmp1 = tmp;
    let tid1 = Expr::ThreadId(Axis::X);
    s1.store(out.at(tid1.clone()), tmp1.load(tid1));
    p.stage(s1.finish(), Launch::linear(Size::lit(4), Size::lit(1)));

    let program = p.build();
    let spec = StopGateSpec::default();
    let gated = gate_program(&program, &spec).expect("gate multi-stage");
    validate(&gated, &target).expect("valid gated multi-stage program");

    // When flag == 1, neither phase touches `out` (and phase one never reads
    // undefined scratch `tmp` because it exits immediately!).
    let mut mem_stopped = Memory::new()
        .with_buffer("inp", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0]))
        .with_buffer("out", Buffer::from_f32(&[SENTINEL_F32; 4]))
        .with_buffer(DEFAULT_STOP_FLAG_BUFFER, Buffer::from_u32(&[1]));
    run(&gated, &mut mem_stopped).expect("stopped run succeeds without reading scratch");
    assert_eq!(
        mem_stopped.buffer("out").unwrap().f32s(),
        vec![SENTINEL_F32; 4]
    );

    // When flag == 0, both stages execute normally.
    let mut mem_active = Memory::new()
        .with_buffer("inp", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0]))
        .with_buffer("out", Buffer::from_f32(&[SENTINEL_F32; 4]))
        .with_buffer(DEFAULT_STOP_FLAG_BUFFER, Buffer::from_u32(&[0]));
    run(&gated, &mut mem_active).expect("active run succeeds");
    assert_eq!(
        mem_active.buffer("out").unwrap().f32s(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn gate_program_is_idempotent_and_refuses_invalid_inputs() {
    assert_eq!(
        StopGateSpec::new("", 0),
        Err(StopGateError::EmptyBufferName)
    );
    assert_eq!(
        StopGateSpec::at_byte_offset("state", 2),
        Err(StopGateError::UnalignedByteOffset { byte_offset: 2 })
    );
    let spec = StopGateSpec::at_byte_offset("state", 8).expect("aligned");
    assert_eq!(spec.word_offset, 2);
    assert_eq!(spec.byte_offset(), 8);

    // Idempotence: gating twice produces the exact same Program.
    let base = gemv_program();
    let once = gate_program(&base, &StopGateSpec::default()).expect("first gate");
    let twice = gate_program(&once, &StopGateSpec::default()).expect("second gate");
    assert_eq!(once, twice);
    assert_eq!(
        once.stages[0].kernel().unwrap().body[0],
        stop_gate_stmt(&StopGateSpec::default())
    );

    // Routine stage without KIR body is refused explicitly.
    let routine_prog = Program {
        name: "routine_gemm".to_owned(),
        target: metal().id,
        tier: KernelTier::Default,
        determinism: Determinism::Bounded,
        stages: vec![Stage {
            work: StageWork::Routine(RoutineCall {
                name: "gemm".to_owned(),
                params: Vec::new(),
                op: RoutineOp::Gemm {
                    left: "a".to_owned(),
                    right: "b".to_owned(),
                    out: "c".to_owned(),
                    m: Size::lit(4),
                    k: Size::lit(4),
                    n: Size::lit(4),
                },
            }),
            launch: Launch::linear(Size::lit(1), Size::lit(1)),
            span: StageSpan::default(),
            wide_buffers: Vec::new(),
        }],
        scratch: Vec::new(),
        selection: None,
        extent_map: Default::default(),
    };
    assert_eq!(
        gate_program(&routine_prog, &StopGateSpec::default()),
        Err(StopGateError::RoutineStageUnsupported {
            program: "routine_gemm".to_owned(),
            stage: "gemm".to_owned(),
        })
    );

    // Write-only existing param is refused.
    let target = metal();
    let mut k_wo = KernelBuilder::new("write_only");
    let flag = k_wo.buffer("flag", ScalarType::U32, Access::Write);
    k_wo.store(flag.at(lit_u32(0)), lit_u32(1));
    let mut p_wo = ProgramBuilder::new("wo", &target, KernelTier::Default);
    p_wo.stage(k_wo.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    assert!(matches!(
        gate_program(&p_wo.build(), &StopGateSpec::new("flag", 0).unwrap()),
        Err(StopGateError::IncompatibleExistingParam { .. })
    ));

    // Non-u32 existing param is refused.
    let mut k_f32 = KernelBuilder::new("wrong_elem");
    let flag = k_f32.buffer("flag", ScalarType::F32, Access::Read);
    let out = k_f32.buffer("out", ScalarType::F32, Access::Write);
    k_f32.store(out.at(lit_u32(0)), flag.load(lit_u32(0)));
    let mut p_f32 = ProgramBuilder::new("f32", &target, KernelTier::Default);
    p_f32.stage(k_f32.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    assert!(matches!(
        gate_program(&p_f32.build(), &StopGateSpec::new("flag", 0).unwrap()),
        Err(StopGateError::IncompatibleExistingParam { .. })
    ));

    // Same-named Scalar (non-buffer) must refuse, not append a duplicate buffer.
    let mut k_scalar = KernelBuilder::new("scalar_collision");
    let _flag = k_scalar.scalar("flag", ScalarType::U32);
    let out = k_scalar.buffer("out", ScalarType::U32, Access::Write);
    k_scalar.store(out.at(lit_u32(0)), lit_u32(0));
    let mut p_scalar = ProgramBuilder::new("scalar", &target, KernelTier::Default);
    p_scalar.stage(
        k_scalar.finish(),
        Launch::linear(Size::lit(1), Size::lit(1)),
    );
    assert_eq!(
        gate_program(&p_scalar.build(), &StopGateSpec::new("flag", 0).unwrap()),
        Err(StopGateError::IncompatibleExistingParam {
            kernel: "scalar_collision".to_owned(),
            param: "flag".to_owned(),
            reason: "parameter is not a buffer",
        })
    );

    // Multi-workgroup ReadWrite stop flag is refused to prevent cross-workgroup races.
    let mut k_rw = KernelBuilder::new("multi_wg_rw");
    let state = k_rw.buffer("state", ScalarType::U32, Access::ReadWrite);
    k_rw.store(state.at(lit_u32(0)), lit_u32(1));
    let mut p_rw = ProgramBuilder::new("rw", &target, KernelTier::Default);
    p_rw.stage(k_rw.finish(), Launch::linear(Size::lit(4), Size::lit(2)));
    assert!(matches!(
        gate_program(&p_rw.build(), &StopGateSpec::new("state", 1).unwrap()),
        Err(StopGateError::IncompatibleExistingParam { .. })
    ));
}
