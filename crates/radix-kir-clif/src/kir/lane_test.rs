//! Hand-built KIR programs, JIT-compiled through the Cranelift printer and run
//! against `radix-kir-oracle` in its exact mode.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::redundant_closure_for_method_calls,
    clippy::unreadable_literal,
    reason = "test data over small, known element counts, in the kernel-builder idiom"
)]

use super::{ClifPrinter, compile_lane_stage};
use crate::abi::{self, PackedArgRepr};
use radix_kir::build::expr::{
    self, add, bit_and, bit_not, bit_or, bit_xor, convert, convert_with, div, fma, ge, gt, lit_f32,
    lit_f64, lit_i32, lit_int, lit_u32, lt, math1, math2, mul, neg, rem, select, shl, shr, sub,
    thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::{MathFn, Rounding, StorePolicy};
use radix_kir::param::{Access, BoundParam, Param};
use radix_kir::printer::{BindingSource, Printer};
use radix_kir::types::{AccessWidth, Type};
use radix_kir::{KernelTier, Launch, Program, ScalarType, Size, Target};
use radix_kir_oracle::{Buffer, Memory, Value, run};

use std::collections::BTreeMap;

/// One lane, or a grid of `lanes` lanes in workgroups of four.
pub(super) fn grid(lanes: u64) -> Launch {
    Launch::linear(Size::lit(4), Size::lit(lanes.div_ceil(4)))
}

pub(super) fn one_stage(kernel: radix_kir::Kernel, launch: Launch) -> Program {
    let target = Target::cranelift();
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(kernel, launch);
    p.build()
}

/// What a native run ended with: the status words and every written buffer.
pub(super) struct Native {
    pub status: [u32; 4],
    pub buffers: BTreeMap<String, Vec<u8>>,
}

fn scalar_bytes(value: &Value, ty: &Type) -> Vec<u8> {
    let Type::Scalar(scalar) = ty else {
        panic!("a scalar test parameter is a scalar");
    };
    match (value, scalar) {
        (Value::F32(x), _) => x.to_le_bytes().to_vec(),
        (Value::F64(x), _) => x.to_le_bytes().to_vec(),
        (Value::Bool(x), _) => vec![u8::from(*x)],
        (Value::Int(x), scalar) => x.to_le_bytes()[..scalar.size_bytes() as usize].to_vec(),
        _ => panic!("a scalar test value"),
    }
}

/// Compile validation step 0 and run the chunks in order over `memory`'s buffers, as
/// the CPU runtime does: reads see the launch snapshot, writes land in the
/// private copy. Stops at the first chunk that does not end `STATUS_OK`.
pub(super) fn native(program: &Program, memory: &Memory, chunks: &[(u32, u32)]) -> Native {
    let mut target = Target::cranelift();
    if matches!(
        program.stages.first().map(|stage| &stage.work),
        Some(radix_kir::StageWork::Routine(_))
    ) {
        target.routines = radix_kir::target::accelerate_routines();
    }
    let stage = compile_lane_stage(program, &target, 0)
        .unwrap_or_else(|error| panic!("the Cranelift printer refused: {error}"));
    let mut reads: Vec<Vec<u8>> = Vec::new();
    let mut scratches: Vec<Option<Vec<u8>>> = Vec::new();
    let mut names: Vec<Option<String>> = Vec::new();
    for binding in &stage.stage.bindings {
        let (bytes, writable, name) = match &binding.source {
            BindingSource::Param(BoundParam::Buffer { name, access, .. }) => (
                memory.buffers[name].bytes().to_vec(),
                *access != Access::Read,
                Some(name.clone()),
            ),
            BindingSource::Param(BoundParam::Scalar { name, .. }) => {
                (memory.records[name].clone(), false, None)
            }
            BindingSource::Constants(block) => {
                let mut bytes = vec![0; block.size as usize];
                // A kernel stage packs its `Param::Constants` slots from the
                // memory's constant blocks; a routine stage has no kernel, so
                // every entry resolves itself (extent, scalar, window, origin).
                let slots = program.stages[0].kernel().and_then(|kernel| {
                    kernel.params.iter().find_map(|param| match param {
                        Param::Constants { name, slots } => Some((name, slots.len())),
                        _ => None,
                    })
                });
                for (index, entry) in block.entries.iter().enumerate() {
                    let value = if let Some((name, _)) = slots.filter(|(_, count)| index < *count) {
                        let raw = &memory.constant_blocks[name];
                        raw[entry.offset as usize
                            ..entry.offset as usize + entry.value.size() as usize]
                            .to_vec()
                    } else {
                        match &entry.value {
                            radix_kir::ConstantValue::Extent { buffer, axis } => {
                                u32::try_from(memory.extents[&(buffer.clone(), *axis)])
                                    .unwrap()
                                    .to_le_bytes()
                                    .to_vec()
                            }
                            radix_kir::ConstantValue::Scalar { name, ty } => {
                                scalar_bytes(&memory.scalars[name], &Type::Scalar(*ty))
                            }
                            radix_kir::ConstantValue::Window(name) => {
                                let (a, b) =
                                    memory.ranges.get(name).copied().unwrap_or((0, u32::MAX));
                                [a.to_le_bytes(), b.to_le_bytes()].concat()
                            }
                            radix_kir::ConstantValue::SlabOrigin { buffer } => {
                                let (a, b) =
                                    memory.slab_origins.get(buffer).copied().unwrap_or((0, 0));
                                [a.to_le_bytes(), b.to_le_bytes()].concat()
                            }
                        }
                    };
                    let start = entry.offset as usize;
                    bytes[start..start + value.len()].copy_from_slice(&value);
                }
                (bytes, false, None)
            }
            // A stage that reports a fault site binds the record; the body never touches it
            // (the native boundary writes it from the status).
            BindingSource::FaultRecord => (vec![0u8; 16], false, None),
            BindingSource::Scratch(name) => (
                memory.buffers[name].bytes().to_vec(),
                true,
                Some(name.clone()),
            ),
        };
        scratches.push(writable.then(|| bytes.clone()));
        reads.push(bytes);
        names.push(name);
    }
    let rows: Vec<PackedArgRepr> = reads
        .iter()
        .zip(scratches.iter_mut())
        .map(|(read, scratch)| PackedArgRepr {
            read: read.as_ptr(),
            scratch: scratch
                .as_mut()
                .map_or(std::ptr::null_mut(), Vec::as_mut_ptr),
            len: read.len(),
            element: u32::from(scratch.is_some()),
        })
        .collect();
    let mut status = [0u32; 4];
    for (start, end) in chunks {
        status = [u32::MAX; 4];
        // SAFETY: `rows` describes live buffers that outlive the call, with
        // writable scratch of the same length for every write target.
        unsafe {
            (stage.entry())(
                u64::from(*start),
                u64::from(*end),
                rows.as_ptr(),
                rows.len(),
                status.as_mut_ptr(),
            );
        }
        if status[abi::STATUS_KIND] != abi::STATUS_OK {
            break;
        }
    }
    let mut buffers = BTreeMap::new();
    for (name, scratch) in names.iter().zip(&scratches) {
        if let (Some(name), Some(bytes)) = (name, scratch) {
            buffers.insert(name.clone(), bytes.clone());
        }
    }
    Native { status, buffers }
}

/// The oracle's exact-mode run over a clone of `memory`.
pub(super) fn oracle(program: &Program, memory: &Memory) -> (Memory, radix_kir_oracle::Execution) {
    let mut memory = memory.clone();
    let execution =
        run(program, &mut memory).unwrap_or_else(|error| panic!("the oracle refused: {error}"));
    (memory, execution)
}

pub(super) fn lane_count(program: &Program) -> u32 {
    let launch = &program.stages[0].launch;
    let value = |size: &Size| size.eval(&radix_kir::NamedExtents::new()).expect("literal");
    u32::try_from(value(&launch.workgroup[0]) * value(&launch.grid[0])).expect("small grid")
}

/// Run `program` natively in `chunks` and in the oracle; every written buffer
/// is byte-identical and neither faults.
pub(super) fn assert_matches_oracle(program: &Program, memory: &Memory, chunks: &[(u32, u32)]) {
    let (expected, execution) = oracle(program, memory);
    assert_eq!(execution.fault, None, "the oracle faulted");
    let got = native(program, memory, chunks);
    assert_eq!(
        got.status[abi::STATUS_KIND],
        abi::STATUS_OK,
        "{:?}",
        got.status
    );
    assert!(!got.buffers.is_empty(), "the program writes nothing");
    for (name, bytes) in &got.buffers {
        assert_eq!(
            bytes,
            expected.buffer(name).expect("bound").bytes(),
            "buffer `{name}` differs from the oracle"
        );
    }
}

pub(super) fn f32_buffer(values: &[f32]) -> Buffer {
    Buffer::from_f32(values)
}

fn f32_ramp(n: usize) -> Vec<f32> {
    (0..n).map(|i| (i as f32) * 0.37 - 1.9).collect()
}

fn whole(program: &Program) -> [(u32, u32); 1] {
    [(0, lane_count(program))]
}

// ---- float lanes ---------------------------------------------------------------

#[test]
fn a_guarded_lane_copy_with_fma_matches_the_oracle_across_chunks() {
    let mut k = KernelBuilder::new("axpy");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let a = k.scalar("a", ScalarType::F32);
    let n = k.extent(&out, 0);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    k.if_then(lt(i.clone(), n), |k| {
        let v = fma(a, x.load(i.clone()), y.load(i.clone()));
        k.store(out.at(i), v);
    });
    let program = one_stage(k.finish(), grid(12));
    let memory = Memory::new()
        .with_buffer("x", f32_buffer(&f32_ramp(10)))
        .with_buffer(
            "y",
            f32_buffer(&f32_ramp(10).iter().rev().copied().collect::<Vec<_>>()),
        )
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 10))
        .with_extent("out", 0, 10)
        .with_scalar("a", Value::F32(2.5));
    // The CPU engine's chunks: one whole run and two uneven pieces agree.
    assert_matches_oracle(&program, &memory, &[(0, 12)]);
    assert_matches_oracle(&program, &memory, &[(0, 5), (5, 12)]);
    assert_matches_oracle(&program, &memory, &[(0, 1), (1, 7), (7, 7), (7, 12)]);
}

#[test]
fn empty_grid_executes_no_lanes_and_preserves_output() {
    let mut k = KernelBuilder::new("empty");
    k.lane_domain();
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(
        out.at(add(mul(expr::group_x(), expr::group_size_x()), thread_x())),
        lit_f32(42.0),
    );
    let program = one_stage(k.finish(), grid(0));
    let memory = Memory::new().with_buffer("out", f32_buffer(&[7.0]));
    let got = native(&program, &memory, &[(0, 0)]);
    assert_eq!(got.status[abi::STATUS_KIND], abi::STATUS_OK);
    assert_eq!(got.buffers["out"], 7.0f32.to_le_bytes());
    // A caller must not execute lanes on an empty grid.
    let invalid = native(&program, &memory, &[(0, 1)]);
    assert_ne!(invalid.status[abi::STATUS_KIND], abi::STATUS_OK);
}

/// One packed record argument carries every field, each read at its byte
/// offset: a field of each width, none of them a binding of its own.
#[test]
fn a_record_parameter_is_one_packed_argument_read_by_field_offset() {
    let layout = radix_kir::types::Record {
        name: "scales".to_owned(),
        size: 16,
        align: 8,
        fields: vec![
            radix_kir::types::Field {
                name: "gain".to_owned(),
                offset: 0,
                ty: Type::Scalar(ScalarType::F32),
            },
            radix_kir::types::Field {
                name: "steps".to_owned(),
                offset: 4,
                ty: Type::Scalar(ScalarType::U32),
            },
            radix_kir::types::Field {
                name: "bias".to_owned(),
                offset: 8,
                ty: Type::Scalar(ScalarType::F64),
            },
        ],
    };
    assert!(layout.is_consistent());
    let mut k = KernelBuilder::new("scaled");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.scalar("p", Type::Record(layout));
    let n = k.extent(&out, 0);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    k.if_then(lt(i.clone(), n), |k| {
        let steps = convert(expr::field_of("p", "steps"), ScalarType::F32);
        let bias = convert(expr::field_of("p", "bias"), ScalarType::F32);
        let v = add(
            fma(expr::field_of("p", "gain"), x.load(i.clone()), bias),
            steps,
        );
        k.store(out.at(i), v);
    });
    let program = one_stage(k.finish(), grid(12));
    // The record's bytes, laid out as its fields say.
    let mut bytes = Vec::new();
    bytes.extend(2.5_f32.to_le_bytes());
    bytes.extend(7_u32.to_le_bytes());
    bytes.extend(0.125_f64.to_le_bytes());
    let memory = Memory::new()
        .with_buffer("x", f32_buffer(&f32_ramp(10)))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 10))
        .with_extent("out", 0, 10)
        .with_record("p", bytes);
    // One binding for the record, whatever its field count.
    let stage = compile_lane_stage(&program, &Target::cranelift(), 0).expect("prints");
    let records = stage
        .stage
        .bindings
        .iter()
        .filter(|binding| {
            matches!(
                &binding.source,
                BindingSource::Param(BoundParam::Scalar { .. })
            )
        })
        .count();
    assert_eq!(records, 1);
    assert_matches_oracle(&program, &memory, &[(0, 12)]);
    assert_matches_oracle(&program, &memory, &[(0, 5), (5, 12)]);
    let got = native(&program, &memory, &[(0, 12)]);
    let out = &got.buffers["out"];
    let first = f32::from_le_bytes(out[0..4].try_into().unwrap());
    assert_eq!(first, 2.5_f32.mul_add(f32_ramp(10)[0], 0.125) + 7.0);
}

#[test]
fn float_arithmetic_comparison_and_math_match_the_oracle() {
    let mut k = KernelBuilder::new("floats");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let flags = k.buffer("flags", ScalarType::U32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let v = k.bind(x.load(i.clone()));
    let scaled = k.bind(div(
        add(mul(v.clone(), lit_f32(1.5)), lit_f32(0.25)),
        lit_f32(3.0),
    ));
    let mixed = k.bind(add(
        add(
            math1(MathFn::Sqrt, math1(MathFn::Abs, scaled.clone())),
            math1(MathFn::Floor, scaled.clone()),
        ),
        add(
            math1(MathFn::Ceil, scaled.clone()),
            math1(MathFn::Trunc, scaled.clone()),
        ),
    ));
    let transcendental = k.bind(add(
        add(math1(MathFn::Exp, v.clone()), math1(MathFn::Sin, v.clone())),
        add(
            math1(MathFn::Tanh, v.clone()),
            math1(MathFn::Cos, v.clone()),
        ),
    ));
    let logs = k.bind(add(
        math1(
            MathFn::Log,
            add(math1(MathFn::Abs, v.clone()), lit_f32(1.0)),
        ),
        math1(
            MathFn::Rsqrt,
            add(math1(MathFn::Abs, v.clone()), lit_f32(0.5)),
        ),
    ));
    k.store(out.at(i.clone()), add(add(mixed, transcendental), logs));
    let picked = select(gt(v.clone(), lit_f32(0.0)), lit_u32(7), lit_u32(9));
    let ordered = select(ge(v.clone(), lit_f32(0.0)), lit_u32(100), lit_u32(0));
    k.store(flags.at(i), add(picked, ordered));
    let mut builder = ProgramBuilder::new("t", &Target::cranelift(), KernelTier::Relaxed);
    builder.stage(k.finish(), grid(8));
    let program = builder.build();
    let memory = Memory::new()
        .with_buffer("x", f32_buffer(&f32_ramp(8)))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 8))
        .with_buffer("flags", Buffer::zeroed(ScalarType::U32, 8));
    assert_matches_oracle(&program, &memory, &whole(&program));
}

#[test]
fn rsqrt_special_values_on_both_kernel_tiers() {
    // Exercise both the default expansion and the relaxed sqrt/divide route.
    for tier in [KernelTier::Default, KernelTier::Relaxed] {
        for scalar in [ScalarType::F32, ScalarType::F64] {
            let mut k = KernelBuilder::new("rsqrt_specials");
            k.lane_domain();
            let input = k.buffer("input", scalar, Access::Read);
            let out = k.buffer("out", scalar, Access::Write);
            let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
            k.store(out.at(i.clone()), math1(MathFn::Rsqrt, input.load(i)));
            let mut builder = ProgramBuilder::new("t", &Target::cranelift(), tier);
            builder.stage(k.finish(), grid(8));
            let program = builder.build();
            let inputs = [
                0.0_f64,
                -0.0,
                f64::INFINITY,
                -1.0,
                4.0,
                1.0,
                f64::NEG_INFINITY,
                f64::NAN,
            ];
            let bytes: Vec<u8> = if scalar == ScalarType::F32 {
                inputs
                    .iter()
                    .flat_map(|x| (*x as f32).to_le_bytes())
                    .collect()
            } else {
                inputs.iter().flat_map(|x| x.to_le_bytes()).collect()
            };
            let memory = Memory::new()
                .with_buffer("input", Buffer::from_bytes(scalar, bytes))
                .with_buffer("out", Buffer::zeroed(scalar, inputs.len()));
            let got = native(&program, &memory, &whole(&program));
            assert_eq!(got.status[abi::STATUS_KIND], abi::STATUS_OK);
            let width = scalar.size_bytes() as usize;
            for (lane, bytes) in got.buffers["out"].chunks_exact(width).enumerate() {
                let actual = if scalar == ScalarType::F32 {
                    f64::from(f32::from_le_bytes(bytes.try_into().unwrap()))
                } else {
                    f64::from_le_bytes(bytes.try_into().unwrap())
                };
                let expected = 1.0 / inputs[lane].sqrt();
                if expected.is_nan() {
                    assert!(actual.is_nan(), "{tier:?} {scalar:?} lane {lane}: {actual}");
                } else {
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "{tier:?} {scalar:?} lane {lane}"
                    );
                }
            }
        }
    }
}

#[test]
fn default_tier_math_expansions_match_radix_kir_math_bit_for_bit() {
    use radix_kir_math::Function;
    use radix_kir_math::eval::Evaluator;

    let f32_cases: &[(MathFn, Function)] = &[
        (MathFn::Exp, Function::Exp),
        (MathFn::Exp2, Function::Exp2),
        (MathFn::Log, Function::Log),
        (MathFn::Log2, Function::Log2),
        (MathFn::Sin, Function::Sin),
        (MathFn::Cos, Function::Cos),
        (MathFn::Tanh, Function::Tanh),
        (MathFn::Erf, Function::Erf),
        (MathFn::Pow, Function::Pow),
        (MathFn::Rsqrt, Function::Rsqrt),
        (MathFn::Atan2, Function::Atan2),
    ];
    let xs32: [f32; 4] = [0.5, 1.25, 3.5, 100.0];
    let ys32: [f32; 4] = [2.0, -0.5, 1.5, 0.25];
    for &(math_fn, kir_fn) in f32_cases {
        let mut k = KernelBuilder::new("m32");
        k.lane_domain();
        let a = k.buffer("a", ScalarType::F32, Access::Read);
        let b = k.buffer("b", ScalarType::F32, Access::Read);
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
        let expr = if math_fn.arity() == 2 {
            math2(math_fn, a.load(i.clone()), b.load(i.clone()))
        } else {
            math1(math_fn, a.load(i.clone()))
        };
        k.store(out.at(i), expr);
        let program = one_stage(k.finish(), grid(4));
        let memory = Memory::new()
            .with_buffer("a", f32_buffer(&xs32))
            .with_buffer("b", f32_buffer(&ys32))
            .with_buffer("out", Buffer::zeroed(ScalarType::F32, 4));
        let got = native(&program, &memory, &whole(&program));
        let prog = kir_fn.expand_f32();
        let mut eval = Evaluator::new();
        for lane in 0..4 {
            let expected = if math_fn.arity() == 2 {
                eval.f32x2(&prog, xs32[lane], ys32[lane])
            } else {
                eval.f32(&prog, xs32[lane])
            };
            let actual = f32::from_le_bytes(
                got.buffers["out"][lane * 4..(lane + 1) * 4]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "f32 {} lane {lane}: actual {actual} vs expected {expected}",
                math_fn.name()
            );
        }
    }

    let f64_cases: &[(MathFn, Function)] = &[
        (MathFn::Exp, Function::Exp),
        (MathFn::Exp2, Function::Exp2),
        (MathFn::Log, Function::Log),
        (MathFn::Log2, Function::Log2),
        (MathFn::Rsqrt, Function::Rsqrt),
        (MathFn::Sin, Function::Sin),
        (MathFn::Cos, Function::Cos),
    ];
    let xs64: [f64; 4] = [0.5, 1.25, 3.5, 100.0];
    let x64_bytes: Vec<u8> = xs64.iter().flat_map(|v| v.to_le_bytes()).collect();
    for &(math_fn, kir_fn) in f64_cases {
        let mut k = KernelBuilder::new("m64");
        k.lane_domain();
        let a = k.buffer("a", ScalarType::F64, Access::Read);
        let out = k.buffer("out", ScalarType::F64, Access::Write);
        let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
        k.store(out.at(i.clone()), math1(math_fn, a.load(i)));
        let program = one_stage(k.finish(), grid(4));
        let memory = Memory::new()
            .with_buffer("a", Buffer::from_bytes(ScalarType::F64, x64_bytes.clone()))
            .with_buffer("out", Buffer::zeroed(ScalarType::F64, 4));
        let got = native(&program, &memory, &whole(&program));
        let prog = kir_fn.expand_f64().expect("f64 expansion");
        let mut eval = Evaluator::new();
        for lane in 0..4 {
            let expected = eval.f64(&prog, xs64[lane]);
            let actual = f64::from_le_bytes(
                got.buffers["out"][lane * 8..(lane + 1) * 8]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "f64 {} lane {lane}: actual {actual} vs expected {expected}",
                math_fn.name()
            );
        }
    }

    // Verify Default avoids libm calls while Relaxed emits them.
    let clif_text = |tier: KernelTier| -> String {
        let mut k = KernelBuilder::new("exp_tier");
        k.lane_domain();
        let a = k.buffer("a", ScalarType::F32, Access::Read);
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
        k.store(out.at(i.clone()), math1(MathFn::Exp, a.load(i)));
        let mut builder = ProgramBuilder::new("t", &Target::cranelift(), tier);
        builder.stage(k.finish(), grid(4));
        let printed = ClifPrinter
            .print(&builder.build(), &Target::cranelift())
            .expect("prints");
        let radix_kir::printer::Artifact::Text(text) = printed.artifact else {
            panic!("expected text");
        };
        text
    };
    let default_clif = clif_text(KernelTier::Default);
    assert!(!default_clif.contains("call fn"), "{default_clif}");
    let relaxed_clif = clif_text(KernelTier::Relaxed);
    assert!(relaxed_clif.contains("call fn"), "{relaxed_clif}");
}

#[test]
fn fmod_keeps_the_dividend_sign_and_matches_the_oracle() {
    let mut k = KernelBuilder::new("fmod");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let wide = k.buffer("wide", ScalarType::F64, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let a = x.load(i.clone());
    let b = y.load(i.clone());
    k.store(out.at(i.clone()), math2(MathFn::Fmod, a.clone(), b.clone()));
    let widen = |e| radix_kir::Expr::Convert {
        value: Box::new(e),
        to: ScalarType::F64,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    };
    k.store(wide.at(i), math2(MathFn::Fmod, widen(a), widen(b)));
    let program = one_stage(k.finish(), grid(8));
    let memory = Memory::new()
        .with_buffer(
            "x",
            f32_buffer(&[5.5, -5.5, 5.5, -5.5, 0.0, 7.0, -0.0, 9.0]),
        )
        .with_buffer(
            "y",
            f32_buffer(&[2.0, 2.0, -2.0, -2.0, 3.0, f32::INFINITY, 4.0, 4.0]),
        )
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 8))
        .with_buffer("wide", Buffer::zeroed(ScalarType::F64, 8));
    assert_matches_oracle(&program, &memory, &whole(&program));
}

#[test]
fn atan2_of_a_binary64_pair_takes_the_quadrant_and_matches_the_oracle() {
    let mut k = KernelBuilder::new("atan2");
    k.lane_domain();
    let y = k.buffer("y", ScalarType::F32, Access::Read);
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let wide = k.buffer("wide", ScalarType::F64, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let widen = |e| radix_kir::Expr::Convert {
        value: Box::new(e),
        to: ScalarType::F64,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    };
    k.store(
        wide.at(i.clone()),
        math2(MathFn::Atan2, widen(y.load(i.clone())), widen(x.load(i))),
    );
    let program = one_stage(k.finish(), grid(8));
    let memory = Memory::new()
        .with_buffer(
            "y",
            f32_buffer(&[1.0, 1.0, -1.0, -1.0, 0.0, -0.0, 5.0, f32::INFINITY]),
        )
        .with_buffer(
            "x",
            f32_buffer(&[2.0, -2.0, -2.0, 2.0, -3.0, -3.0, 0.0, f32::NEG_INFINITY]),
        )
        .with_buffer("wide", Buffer::zeroed(ScalarType::F64, 8));
    assert_matches_oracle(&program, &memory, &whole(&program));
}

#[test]
fn f64_lanes_and_float_precision_changes_at_the_store_match_the_oracle() {
    let mut k = KernelBuilder::new("wide");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::F64, Access::Read);
    let narrow = k.buffer("narrow", ScalarType::F32, Access::Write);
    let wide = k.buffer("wide", ScalarType::F64, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let v = k.bind(mul(x.load(i.clone()), lit_f64(1.0e10)));
    k.store(narrow.at(i.clone()), v.clone());
    k.store(wide.at(i), math1(MathFn::Sqrt, v));
    let program = one_stage(k.finish(), grid(4));
    let values: Vec<u8> = [0.1f64, 2.0, 3.3333333333, 12345.678]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let memory = Memory::new()
        .with_buffer("x", Buffer::from_bytes(ScalarType::F64, values))
        .with_buffer("narrow", Buffer::zeroed(ScalarType::F32, 4))
        .with_buffer("wide", Buffer::zeroed(ScalarType::F64, 4));
    assert_matches_oracle(&program, &memory, &whole(&program));
}

#[test]
fn bf16_cells_widen_on_load_and_round_to_nearest_even_on_store() {
    let mut k = KernelBuilder::new("bf16");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::Bf16, Access::Read);
    let wide = k.buffer("wide", ScalarType::F32, Access::Write);
    let back = k.buffer("back", ScalarType::Bf16, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let v = k.bind(mul(x.load(i.clone()), lit_f32(1.1)));
    k.store(wide.at(i.clone()), v.clone());
    k.store(back.at(i), v);
    let program = one_stage(k.finish(), grid(8));
    let values: Vec<u8> = (0..8u16)
        .flat_map(|i| (0x3f80 + i * 0x31).to_le_bytes())
        .collect();
    let memory = Memory::new()
        .with_buffer("x", Buffer::from_bytes(ScalarType::Bf16, values))
        .with_buffer("wide", Buffer::zeroed(ScalarType::F32, 8))
        .with_buffer("back", Buffer::zeroed(ScalarType::Bf16, 8));
    assert_matches_oracle(&program, &memory, &whole(&program));
}

#[test]
fn f16_cells_widen_on_load_and_round_to_nearest_even_on_store() {
    let mut k = KernelBuilder::new("f16");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::F16, Access::Read);
    let wide = k.buffer("wide", ScalarType::F32, Access::Write);
    let back = k.buffer("back", ScalarType::F16, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let v = k.bind(mul(x.load(i.clone()), lit_f32(1.1)));
    k.store(wide.at(i.clone()), v.clone());
    k.store(back.at(i), v);
    let program = one_stage(k.finish(), grid(8));
    let values: Vec<u8> = (0..8u16)
        .flat_map(|i| (0x3c00 + i * 0x111).to_le_bytes())
        .collect();
    let memory = Memory::new()
        .with_buffer("x", Buffer::from_bytes(ScalarType::F16, values))
        .with_buffer("wide", Buffer::zeroed(ScalarType::F32, 8))
        .with_buffer("back", Buffer::zeroed(ScalarType::F16, 8));
    assert_matches_oracle(&program, &memory, &whole(&program));
}

// ---- integers and store policies ----------------------------------------------

#[test]
fn u64_values_are_exact_offsets_and_convert_like_the_oracle() {
    let mut k = KernelBuilder::new("offsets");
    k.lane_domain();
    let rest = k.buffer("rest", ScalarType::U32, Access::Write);
    let wide = k.buffer("wide", ScalarType::F64, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    // 3e9 * lane + 7 leaves u32 and stays exact in the 64-bit carrier.
    let offset = k.bind(add(
        mul(
            convert(i.clone(), ScalarType::U64),
            expr::lit_u64(3_000_000_000),
        ),
        expr::lit_u64(7),
    ));
    k.store(
        rest.at(i.clone()),
        convert(rem(offset.clone(), expr::lit_u64(1000)), ScalarType::U32),
    );
    k.store(wide.at(i), convert(offset, ScalarType::F64));
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new()
        .with_buffer("rest", Buffer::zeroed(ScalarType::U32, 4))
        .with_buffer("wide", Buffer::zeroed(ScalarType::F64, 4));
    assert_matches_oracle(&program, &memory, &whole(&program));
}

#[test]
fn a_negative_value_does_not_become_a_u64() {
    let mut k = KernelBuilder::new("negative");
    k.lane_domain();
    let out = k.buffer("out", ScalarType::I32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let below = sub(convert(i.clone(), ScalarType::I32), lit_i32(2));
    k.store(
        out.at(i),
        convert(convert(below, ScalarType::U64), ScalarType::I32),
    );
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::I32, 4));
    let got = native(&program, &memory, &whole(&program));
    assert_eq!(got.status, [abi::STATUS_FATAL, 0, abi::FATAL_ARITHMETIC, 0]);
}

#[test]
fn integer_arithmetic_is_exact_and_floors_like_the_oracle() {
    let mut k = KernelBuilder::new("ints");
    k.lane_domain();
    let a = k.buffer("a", ScalarType::I32, Access::Read);
    let b = k.buffer("b", ScalarType::I32, Access::Read);
    let quotient = k.buffer("quotient", ScalarType::I32, Access::Write);
    let rest = k.buffer("rest", ScalarType::I32, Access::Write);
    let bits = k.buffer("bits", ScalarType::I32, Access::Write);
    let shifts = k.buffer("shifts", ScalarType::I32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let x = k.bind(a.load(i.clone()));
    let y = k.bind(b.load(i.clone()));
    k.store(quotient.at(i.clone()), div(x.clone(), y.clone()));
    k.store(rest.at(i.clone()), rem(x.clone(), y.clone()));
    k.store(
        bits.at(i.clone()),
        bit_xor(
            bit_or(bit_and(x.clone(), y.clone()), bit_not(x.clone())),
            neg(y.clone()),
        ),
    );
    k.store(
        shifts.at(i),
        add(
            shl(x.clone(), lit_u32(3)),
            shr(sub(x, lit_i32(100)), lit_u32(2)),
        ),
    );
    let program = one_stage(k.finish(), grid(8));
    let xs = [7i32, -7, 7, -7, 100, -100, 0, 1_000_000];
    let ys = [2i32, 2, -2, -2, 7, -7, 5, -3];
    let memory = Memory::new()
        .with_buffer("a", Buffer::from_i32(&xs))
        .with_buffer("b", Buffer::from_i32(&ys))
        .with_buffer("quotient", Buffer::zeroed(ScalarType::I32, 8))
        .with_buffer("rest", Buffer::zeroed(ScalarType::I32, 8))
        .with_buffer("bits", Buffer::zeroed(ScalarType::I32, 8))
        .with_buffer("shifts", Buffer::zeroed(ScalarType::I32, 8));
    assert_matches_oracle(&program, &memory, &whole(&program));
}

#[test]
fn store_policies_and_conversions_match_the_oracle() {
    let mut k = KernelBuilder::new("policies");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::I32, Access::Read);
    let f = k.buffer("f", ScalarType::F32, Access::Read);
    let saturated = k.buffer("saturated", ScalarType::I8, Access::Write);
    let wrapped = k.buffer("wrapped", ScalarType::U8, Access::Write);
    let to_int = k.buffer("to_int", ScalarType::I32, Access::Write);
    let to_float = k.buffer("to_float", ScalarType::F32, Access::Write);
    let to_u8 = k.buffer("to_u8", ScalarType::U8, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let v = k.bind(x.load(i.clone()));
    let g = k.bind(f.load(i.clone()));
    k.store_with(
        saturated.at(i.clone()),
        v.clone(),
        AccessWidth::W1,
        StorePolicy::Saturating,
    );
    k.store_with(
        wrapped.at(i.clone()),
        v.clone(),
        AccessWidth::W1,
        StorePolicy::Wrapping,
    );
    k.store(
        to_int.at(i.clone()),
        convert_with(
            g.clone(),
            ScalarType::I32,
            StorePolicy::Saturating,
            Rounding::NearestEven,
        ),
    );
    k.store(to_float.at(i.clone()), convert(v, ScalarType::F32));
    k.store(
        to_u8.at(i),
        convert_with(
            g,
            ScalarType::U8,
            StorePolicy::Saturating,
            Rounding::NearestEven,
        ),
    );
    let program = one_stage(k.finish(), grid(8));
    let xs = [0i32, 5, -5, 127, 128, -129, 300, -70000];
    let fs = [0.0f32, 2.9, -2.9, 1e12, -1e12, f32::NAN, 255.9, 300.0];
    let memory = Memory::new()
        .with_buffer("x", Buffer::from_i32(&xs))
        .with_buffer("f", f32_buffer(&fs))
        .with_buffer("saturated", Buffer::zeroed(ScalarType::I8, 8))
        .with_buffer("wrapped", Buffer::zeroed(ScalarType::U8, 8))
        .with_buffer("to_int", Buffer::zeroed(ScalarType::I32, 8))
        .with_buffer("to_float", Buffer::zeroed(ScalarType::F32, 8))
        .with_buffer("to_u8", Buffer::zeroed(ScalarType::U8, 8));
    assert_matches_oracle(&program, &memory, &whole(&program));
}

#[test]
fn raw_bits_act_at_their_width() {
    let mut k = KernelBuilder::new("bits");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::B8, Access::Read);
    let flipped = k.buffer("flipped", ScalarType::B8, Access::Write);
    let moved = k.buffer("moved", ScalarType::B8, Access::Write);
    let order = k.buffer("order", ScalarType::U32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let v = k.bind(x.load(i.clone()));
    k.store(flipped.at(i.clone()), bit_not(v.clone()));
    k.store(
        moved.at(i.clone()),
        shl(v.clone(), add(thread_x(), lit_u32(5))),
    );
    let pivot = lit_int(ScalarType::B8, 0x80);
    k.store(order.at(i), select(ge(v, pivot), lit_u32(1), lit_u32(0)));
    let program = one_stage(k.finish(), grid(8));
    let memory = Memory::new()
        .with_buffer(
            "x",
            Buffer::from_bytes(
                ScalarType::B8,
                vec![0, 1, 0x7f, 0x80, 0xff, 0x55, 0xaa, 0x10],
            ),
        )
        .with_buffer("flipped", Buffer::zeroed(ScalarType::B8, 8))
        .with_buffer("moved", Buffer::zeroed(ScalarType::B8, 8))
        .with_buffer("order", Buffer::zeroed(ScalarType::U32, 8));
    assert_matches_oracle(&program, &memory, &whole(&program));
}

#[test]
fn bitcast_moves_a_float_and_its_pattern_and_a_shift_at_the_width_gives_zeros() {
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("pattern");
    k.lane_domain();
    let f = k.buffer("f", ScalarType::F32, Access::Read);
    let w = k.buffer("w", ScalarType::U32, Access::Read);
    let c = k.buffer("c", ScalarType::I64, Access::Read);
    let pattern = k.buffer("pattern", ScalarType::U32, Access::Write);
    let back = k.buffer("back", ScalarType::F32, Access::Write);
    let shl_out = k.buffer("shl", ScalarType::U32, Access::Write);
    let shr_out = k.buffer("shr", ScalarType::U32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let bits = k.bind(convert(
        expr::bitcast(f.load(i.clone()), ScalarType::U32),
        ScalarType::U64,
    ));
    k.store(
        pattern.at(i.clone()),
        convert(bits.clone(), ScalarType::U32),
    );
    k.store(
        back.at(i.clone()),
        expr::bitcast(w.load(i.clone()), ScalarType::F32),
    );
    let x = k.bind(convert(w.load(i.clone()), ScalarType::U64));
    let count = k.bind(convert(c.load(i.clone()), ScalarType::U64));
    let moved = bit_and(
        Expr::arith(ArithOp::WrapShl, x.clone(), count.clone()),
        expr::lit_u64(0xffff_ffff),
    );
    k.store(shl_out.at(i.clone()), convert(moved, ScalarType::U32));
    k.store(
        shr_out.at(i),
        convert(Expr::arith(ArithOp::Shr, x, count), ScalarType::U32),
    );
    let program = one_stage(k.finish(), grid(8));
    let words: Vec<u8> = [
        0u32,
        1,
        0x8000_0000,
        0xffff_ffff,
        0x1234_5678,
        0x7fc0_0000,
        0xdead_beef,
        0xffff,
    ]
    .iter()
    .flat_map(|w| w.to_le_bytes())
    .collect();
    let floats: Vec<u8> = [
        0.0f32,
        -0.0,
        1.0,
        -2.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE,
        1.0e-40,
    ]
    .iter()
    .flat_map(|f| f.to_le_bytes())
    .collect();
    let counts: Vec<u8> = [0i64, 1, 31, 32, 33, 63, 64, 65]
        .iter()
        .flat_map(|c| c.to_le_bytes())
        .collect();
    let memory = Memory::new()
        .with_buffer("f", Buffer::from_bytes(ScalarType::F32, floats))
        .with_buffer("w", Buffer::from_bytes(ScalarType::U32, words))
        .with_buffer("c", Buffer::from_bytes(ScalarType::I64, counts))
        .with_buffer("pattern", Buffer::zeroed(ScalarType::U32, 8))
        .with_buffer("back", Buffer::zeroed(ScalarType::F32, 8))
        .with_buffer("shl", Buffer::zeroed(ScalarType::U32, 8))
        .with_buffer("shr", Buffer::zeroed(ScalarType::U32, 8));
    assert_matches_oracle(&program, &memory, &whole(&program));
}

#[test]
fn a_stage_that_reports_a_site_binds_the_fault_record_last_and_a_fatal_class_does_not() {
    let target = Target::cranelift();
    let binds = |code: u32| {
        let mut k = KernelBuilder::new("record");
        k.lane_domain();
        let x = k.buffer("x", ScalarType::I32, Access::Read);
        let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
        k.if_then(lt(x.load(i), lit_i32(0)), |k| k.fault(code, None));
        let program = one_stage(k.finish(), grid(4));
        let stage = compile_lane_stage(&program, &target, 0).unwrap();
        stage
            .stage
            .bindings
            .last()
            .is_some_and(|binding| binding.source == BindingSource::FaultRecord)
    };
    assert!(binds(7));
    assert!(!binds(radix_kir::FAULT_FATAL_ARITHMETIC));
    assert!(!binds(radix_kir::FAULT_FATAL_BOUNDS));
    assert!(!binds(radix_kir::FAULT_FATAL_GATHER_BOUNDS));
}

#[test]
fn a_gather_bounds_fault_takes_the_fatal_gather_status_at_its_lane() {
    let mut k = KernelBuilder::new("gather_bounds");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::I32, Access::Read);
    let out = k.buffer("out", ScalarType::I32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let v = k.bind(x.load(i.clone()));
    k.if_then(lt(v.clone(), lit_i32(0)), |k| {
        k.fault(radix_kir::FAULT_FATAL_GATHER_BOUNDS, None)
    });
    k.store(out.at(i), mul(v, lit_i32(10)));
    let program = one_stage(k.finish(), grid(8));
    let memory = Memory::new()
        .with_buffer("x", Buffer::from_i32(&[1, 2, -3, 4, 5, 6, 7, 8]))
        .with_buffer("out", Buffer::from_i32(&[0; 8]));
    let (_, execution) = oracle(&program, &memory);
    let report = execution.fault.expect("the oracle faults");
    assert_eq!(report.lane, 2);
    assert_eq!(
        report.kind,
        radix_kir_oracle::FaultKind::Explicit {
            code: radix_kir::FAULT_FATAL_GATHER_BOUNDS,
            detail: None,
        }
    );
    let got = native(&program, &memory, &whole(&program));
    assert_eq!(
        got.status,
        [abi::STATUS_FATAL, 2, abi::FATAL_GATHER_BOUNDS, 0]
    );
}

#[test]
fn a_signed_gather_bounds_fault_maps_to_the_fatal_gather_status() {
    let mut k = KernelBuilder::new("signed_gather_bounds");
    k.lane_domain();
    k.fault(radix_kir::FAULT_FATAL_GATHER_SIGNED_BOUNDS, None);
    let program = one_stage(k.finish(), grid(1));
    let memory = Memory::new();
    let (_, execution) = oracle(&program, &memory);
    let report = execution.fault.expect("the oracle faults");
    assert_eq!(report.lane, 0);
    assert_eq!(
        report.kind,
        radix_kir_oracle::FaultKind::Explicit {
            code: radix_kir::FAULT_FATAL_GATHER_SIGNED_BOUNDS,
            detail: None,
        }
    );
    let got = native(&program, &memory, &whole(&program));
    assert_eq!(
        got.status,
        [abi::STATUS_FATAL, 0, abi::FATAL_GATHER_BOUNDS, 0]
    );
}

#[test]
fn a_gather_bounds_fault_at_lane_zero_is_not_read_as_no_fault() {
    let mut k = KernelBuilder::new("gather_bounds_lane_zero");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::I32, Access::Read);
    let out = k.buffer("out", ScalarType::I32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let v = k.bind(x.load(i.clone()));
    k.if_then(lt(v.clone(), lit_i32(0)), |k| {
        k.fault(radix_kir::FAULT_FATAL_GATHER_BOUNDS, None)
    });
    k.store(out.at(i), mul(v, lit_i32(10)));
    let program = one_stage(k.finish(), grid(8));
    let memory = Memory::new()
        .with_buffer("x", Buffer::from_i32(&[-1, 2, 3, 4, 5, 6, 7, 8]))
        .with_buffer("out", Buffer::from_i32(&[0; 8]));
    let (_, execution) = oracle(&program, &memory);
    let report = execution.fault.expect("the oracle faults");
    assert_eq!(report.lane, 0);
    assert_eq!(
        report.kind,
        radix_kir_oracle::FaultKind::Explicit {
            code: radix_kir::FAULT_FATAL_GATHER_BOUNDS,
            detail: None,
        }
    );
    let got = native(&program, &memory, &whole(&program));
    assert_eq!(
        got.status,
        [abi::STATUS_FATAL, 0, abi::FATAL_GATHER_BOUNDS, 0]
    );
}

// ---- control flow, wide access and the window ----------------------------------

#[test]
fn counted_loops_uncounted_loops_and_early_return_match_the_oracle() {
    let mut k = KernelBuilder::new("control");
    k.lane_domain();
    let out = k.buffer("out", ScalarType::I32, Access::Write);
    let steps = k.buffer("steps", ScalarType::U32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    k.if_then(ge(i.clone(), lit_u32(7)), KernelBuilder::return_);
    let acc = k.var(ScalarType::I32, lit_i32(0));
    k.for_range(
        lit_u32(0),
        add(i.clone(), lit_u32(3)),
        Size::lit(2),
        |k, j| {
            k.assign(acc, add(acc.get(), mul(j, lit_i32(3))));
        },
    );
    let count = k.var(ScalarType::U32, lit_u32(0));
    k.loop_(|k| {
        k.assign(count, add(count.get(), lit_u32(1)));
        k.if_then(
            ge(count.get(), add(i.clone(), lit_u32(2))),
            KernelBuilder::break_,
        );
    });
    k.store(out.at(i.clone()), acc.get());
    k.store(steps.at(i), count.get());
    let program = one_stage(k.finish(), grid(8));
    let memory = Memory::new()
        .with_buffer("out", Buffer::from_i32(&[-1; 8]))
        .with_buffer("steps", Buffer::from_u32(&[99; 8]));
    assert_matches_oracle(&program, &memory, &whole(&program));
}

#[test]
fn select_is_lazy_so_the_untaken_load_never_faults() {
    let mut k = KernelBuilder::new("lazy");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let n = k.extent(&x, 0);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let inside = lt(i.clone(), n.clone());
    let value = select(inside.clone(), x.load(i.clone()), lit_f32(-1.0));
    let both = expr::and(inside, gt(x.load(i.clone()), lit_f32(0.0)));
    k.store(out.at(i), select(both, value, lit_f32(-2.0)));
    let program = one_stage(k.finish(), grid(8));
    let memory = Memory::new()
        .with_buffer("x", f32_buffer(&[1.0, -1.0, 2.0, 3.0, -4.0]))
        .with_extent("x", 0, 5)
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 8));
    // The oracle would fault on `x[i]` past the end; only the guarded path is
    // compared natively, over the lanes that exist.
    let got = native(&program, &memory, &[(0, 5)]);
    assert_eq!(got.status[abi::STATUS_KIND], abi::STATUS_OK);
    let out: Vec<f32> = got.buffers["out"][..20]
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(out, [1.0, -2.0, 2.0, 3.0, -2.0]);
}

#[test]
fn wide_bf16_loads_widen_to_f32_lanes() {
    let mut k = KernelBuilder::new("bf16_wide");
    let input = k.buffer("input", ScalarType::Bf16, Access::Read);
    let output = k.buffer("output", ScalarType::F32, Access::Write);
    let wide = expr::load_wide(
        input.at(lit_u32(0)),
        AccessWidth::W4,
        radix_kir::AlignFact::Element,
    );
    k.store_with(
        output.at(lit_u32(0)),
        wide,
        AccessWidth::W4,
        StorePolicy::Plain,
    );
    let program = one_stage(k.finish(), grid(1));
    let bytes: Vec<u8> = [0x3f80u16, 0xc020, 0x0001, 0x7f80]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let memory = Memory::new()
        .with_buffer("input", Buffer::from_bytes(ScalarType::Bf16, bytes))
        .with_buffer("output", Buffer::zeroed(ScalarType::F32, 4));
    assert_matches_oracle(&program, &memory, &whole(&program));
}

#[test]
fn wide_loads_and_stores_extract_and_dot_match_the_oracle() {
    use radix_kir::param::AlignFact;
    let mut k = KernelBuilder::new("wide_access");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let dots = k.buffer("dots", ScalarType::F32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let base = k.bind(mul(i.clone(), lit_u32(4)));
    let a = k.bind(expr::load_wide(
        x.at(base.clone()),
        AccessWidth::W4,
        AlignFact::Element,
    ));
    let b = k.bind(expr::load_wide(
        y.at(base.clone()),
        AccessWidth::W4,
        AlignFact::Element,
    ));
    k.store_with(
        out.at(base),
        add_vectors(&a, &b),
        AccessWidth::W1,
        StorePolicy::Plain,
    );
    k.store(dots.at(i), expr::dot(a, b, AccessWidth::W4));
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new()
        .with_buffer("x", f32_buffer(&f32_ramp(16)))
        .with_buffer(
            "y",
            f32_buffer(
                &f32_ramp(16)
                    .iter()
                    .map(|v| v * 2.0 - 1.0)
                    .collect::<Vec<_>>(),
            ),
        )
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 16))
        .with_buffer("dots", Buffer::zeroed(ScalarType::F32, 4));
    let got = native(&program, &memory, &whole(&program));
    assert_eq!(
        got.status[abi::STATUS_KIND],
        abi::STATUS_OK,
        "{:?}",
        got.status
    );
    let x = f32_ramp(16);
    let y: Vec<f32> = x.iter().map(|v| v * 2.0 - 1.0).collect();
    let dots: Vec<f32> = got.buffers["dots"]
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for lane in 0..4 {
        // Ascending fused multiply-adds from the first product.
        let first = x[lane * 4] * y[lane * 4];
        let expected = (1..4).fold(first, |acc, k| {
            x[lane * 4 + k].mul_add(y[lane * 4 + k], acc)
        });
        assert_eq!(dots[lane], expected, "lane {lane}");
    }
    let out: Vec<f32> = got.buffers["out"]
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for lane in 0..4 {
        assert_eq!(out[lane * 4], x[lane * 4] + y[lane * 4]);
    }
}

/// `a + b` over the first lanes of two vectors (a wide store of a scalar sum
/// is not allowed, so the test stores lane 0).
fn add_vectors(a: &radix_kir::Expr, b: &radix_kir::Expr) -> radix_kir::Expr {
    add(expr::extract(a.clone(), 0), expr::extract(b.clone(), 0))
}

/// Three distinct `f32` sequences with mixed magnitudes, so a lane that is
/// misread or a differently rounded operation changes the bytes.
fn fma_terms(n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let x: Vec<f32> = (0..n).map(|i| 1.0 + i as f32 * 0.1).collect();
    let y: Vec<f32> = (0..n).map(|i| 7.0 - i as f32 * 1.3).collect();
    let z: Vec<f32> = (0..n).map(|i| 0.3 - i as f32 * 0.7).collect();
    (x, y, z)
}

/// The same four-lane fused multiply-add written two ways: packed `W4` loads
/// and one vector `Fma` into a `W4` store, and four scalar loads, `Fma`s and
/// stores. The two routes must write byte-identical output, and both must
/// match the oracle.
#[test]
fn packed_f32x4_load_fma_and_store_match_the_scalar_route_bit_for_bit() {
    use radix_kir::param::AlignFact;

    let lanes = |k: &mut KernelBuilder| {
        let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
        k.bind(mul(i, lit_u32(4)))
    };

    let mut vector = KernelBuilder::new("packed_fma");
    vector.lane_domain();
    let vx = vector.buffer("x", ScalarType::F32, Access::Read);
    let vy = vector.buffer("y", ScalarType::F32, Access::Read);
    let vz = vector.buffer("z", ScalarType::F32, Access::Read);
    let vout = vector.buffer("out", ScalarType::F32, Access::Write);
    let base = lanes(&mut vector);
    let a = vector.bind(expr::load_wide(
        vx.at(base.clone()),
        AccessWidth::W4,
        AlignFact::Bytes(16),
    ));
    let b = vector.bind(expr::load_wide(
        vy.at(base.clone()),
        AccessWidth::W4,
        AlignFact::Bytes(16),
    ));
    let c = vector.bind(expr::load_wide(
        vz.at(base.clone()),
        AccessWidth::W4,
        AlignFact::Bytes(16),
    ));
    let sum = vector.bind(fma(a, b, c));
    vector.store_with(vout.at(base), sum, AccessWidth::W4, StorePolicy::Plain);
    let vector = one_stage(vector.finish(), grid(4));

    let mut scalar = KernelBuilder::new("scalar_fma");
    scalar.lane_domain();
    let sx = scalar.buffer("x", ScalarType::F32, Access::Read);
    let sy = scalar.buffer("y", ScalarType::F32, Access::Read);
    let sz = scalar.buffer("z", ScalarType::F32, Access::Read);
    let sout = scalar.buffer("out", ScalarType::F32, Access::Write);
    let base = lanes(&mut scalar);
    for lane in 0..4 {
        let at = scalar.bind(add(base.clone(), lit_u32(lane)));
        let sum = scalar.bind(fma(
            sx.load(at.clone()),
            sy.load(at.clone()),
            sz.load(at.clone()),
        ));
        scalar.store(sout.at(at), sum);
    }
    let scalar = one_stage(scalar.finish(), grid(4));

    let (mut x, mut y, mut z) = fma_terms(16);
    // This lane loses its nonzero residual if multiply and add are split.
    x[0] = f32::from_bits(0x3f80_0001);
    y[0] = f32::from_bits(0x3f7f_fffe);
    z[0] = -1.0;
    let fused = x[0].mul_add(y[0], z[0]);
    assert_ne!(fused, x[0] * y[0] + z[0]);
    let memory = Memory::new()
        .with_buffer("x", f32_buffer(&x))
        .with_buffer("y", f32_buffer(&y))
        .with_buffer("z", f32_buffer(&z))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 16));

    assert_matches_oracle(&vector, &memory, &whole(&vector));
    assert_matches_oracle(&scalar, &memory, &whole(&scalar));
    let packed = native(&vector, &memory, &whole(&vector));
    let lanes = native(&scalar, &memory, &whole(&scalar));
    assert_eq!(packed.status[abi::STATUS_KIND], abi::STATUS_OK);
    assert_eq!(lanes.status[abi::STATUS_KIND], abi::STATUS_OK);
    assert_eq!(&packed.buffers["out"][..4], &fused.to_le_bytes());
    assert_eq!(&lanes.buffers["out"][..4], &fused.to_le_bytes());
    assert_eq!(
        packed.buffers["out"], lanes.buffers["out"],
        "the packed route differs from the scalar route"
    );

    let target = Target::cranelift();
    let text = ClifPrinter
        .print(&vector, &target)
        .expect("prints")
        .artifact
        .text()
        .expect("text")
        .to_owned();
    assert!(text.contains("f32x4"), "{text}");
    assert!(text.contains("load.f32x4"), "{text}");
    assert!(text.contains("store.f32x4"), "{text}");
    assert!(text.contains("fma.f32x4"), "{text}");
    let scalar_text = ClifPrinter
        .print(&scalar, &target)
        .expect("prints")
        .artifact
        .text()
        .expect("text")
        .to_owned();
    assert!(!scalar_text.contains("f32x4"), "{scalar_text}");
}

/// F64 FMA preserves the residual that separate multiply and add lose.
#[test]
fn f64_fma_remains_fused_in_cranelift() {
    let a = f64::from_bits(0x3ff0_0000_0000_0001);
    let b = f64::from_bits(0x3fef_ffff_ffff_fffe);
    let expected = a.mul_add(b, -1.0);
    assert_ne!(expected, a * b - 1.0);

    let mut k = KernelBuilder::new("f64_fma");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::F64, Access::Read);
    let y = k.buffer("y", ScalarType::F64, Access::Read);
    let out = k.buffer("out", ScalarType::F64, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    k.store(
        out.at(i.clone()),
        fma(x.load(i.clone()), y.load(i), lit_f64(-1.0)),
    );
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new()
        .with_buffer(
            "x",
            Buffer::from_bytes(ScalarType::F64, [a.to_le_bytes(); 4].concat()),
        )
        .with_buffer(
            "y",
            Buffer::from_bytes(ScalarType::F64, [b.to_le_bytes(); 4].concat()),
        )
        .with_buffer("out", Buffer::zeroed(ScalarType::F64, 4));
    assert_matches_oracle(&program, &memory, &whole(&program));
    let got = native(&program, &memory, &whole(&program));
    assert_eq!(got.status[abi::STATUS_KIND], abi::STATUS_OK);
    for bytes in got.buffers["out"].chunks_exact(8) {
        assert_eq!(bytes, &expected.to_le_bytes());
    }
    let text = ClifPrinter
        .print(&program, &Target::cranelift())
        .expect("prints")
        .artifact
        .text()
        .expect("text")
        .to_owned();
    assert!(text.contains(" = fma "), "{text}");
}

/// Explicit f32 FMA retains the residual; an ordinary multiply-add must not fuse.
#[test]
fn f32_fma_is_fused_but_multiply_add_is_not() {
    let a = f32::from_bits(0x3f80_0001);
    let b = f32::from_bits(0x3f7f_fffe);
    let fused = a.mul_add(b, -1.0);
    let separate = a * b - 1.0;
    assert_ne!(fused.to_bits(), separate.to_bits());

    let mut k = KernelBuilder::new("f32_fma_and_separate");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Read);
    let out_fused = k.buffer("fused", ScalarType::F32, Access::Write);
    let out_separate = k.buffer("separate", ScalarType::F32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let x_value = x.load(i.clone());
    let y_value = y.load(i.clone());
    k.store(
        out_fused.at(i.clone()),
        fma(x_value.clone(), y_value.clone(), lit_f32(-1.0)),
    );
    k.store(
        out_separate.at(i),
        add(mul(x_value, y_value), lit_f32(-1.0)),
    );
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new()
        .with_buffer(
            "x",
            Buffer::from_bytes(ScalarType::F32, [a.to_le_bytes(); 4].concat()),
        )
        .with_buffer(
            "y",
            Buffer::from_bytes(ScalarType::F32, [b.to_le_bytes(); 4].concat()),
        )
        .with_buffer("fused", Buffer::zeroed(ScalarType::F32, 4))
        .with_buffer("separate", Buffer::zeroed(ScalarType::F32, 4));
    let got = native(&program, &memory, &whole(&program));
    assert_eq!(got.status[abi::STATUS_KIND], abi::STATUS_OK);
    for bytes in got.buffers["fused"].chunks_exact(4) {
        assert_eq!(bytes, &fused.to_le_bytes());
    }
    for bytes in got.buffers["separate"].chunks_exact(4) {
        assert_eq!(bytes, &separate.to_le_bytes());
    }
}

#[test]
fn a_partition_window_offsets_the_lane_and_stops_at_its_end() {
    let mut k = KernelBuilder::new("windowed");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let window = k.range("window");
    let first = k.bind(expr::extract(window.clone(), 0));
    let end = k.bind(expr::extract(window, 1));
    let position = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let at = k.bind(add(first, position));
    k.if_then(lt(at.clone(), end), |k| {
        k.store(out.at(at.clone()), mul(x.load(at), lit_f32(2.0)));
    });
    let target = Target::cranelift();
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), grid(8));
    p.span(radix_kir::StageSpan::SplitLanes {
        range: "window".into(),
        lanes: Size::lit(16),
        owned: vec![radix_kir::OwnedWrite {
            target: radix_kir::WriteTarget::Buffer("out".into()),
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::lit(4),
            total_bytes: Size::lit(64),
        }],
        reads: Vec::new(),
    });
    let program = p.build();
    let memory = Memory::new()
        .with_buffer("x", f32_buffer(&f32_ramp(16)))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 16))
        // The second partition: lanes 8..16 of the logical grid, only 12 exist.
        .with_range("window", 8, 12);
    assert_matches_oracle(&program, &memory, &[(0, 3), (3, 8)]);
    let got = native(&program, &memory, &whole(&program));
    let out: Vec<f32> = got.buffers["out"]
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert!(out[..8].iter().all(|v| *v == 0.0), "{out:?}");
    assert!(out[12..].iter().all(|v| *v == 0.0), "{out:?}");
    assert_ne!(out[8], 0.0);
}

// ---- faults and statuses ---------------------------------------------------------

#[test]
fn an_explicit_fault_reports_the_lowest_lane_and_stops_the_chunk() {
    let mut k = KernelBuilder::new("faults");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::I32, Access::Read);
    let out = k.buffer("out", ScalarType::I32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let v = k.bind(x.load(i.clone()));
    k.if_then(lt(v.clone(), lit_i32(0)), |k| k.fault(7, None));
    k.store(out.at(i), mul(v, lit_i32(10)));
    let program = one_stage(k.finish(), grid(8));
    let memory = Memory::new()
        .with_buffer("x", Buffer::from_i32(&[1, 2, 3, -4, 5, -6, 7, 8]))
        .with_buffer("out", Buffer::from_i32(&[0; 8]));
    let (expected, execution) = oracle(&program, &memory);
    let report = execution.fault.expect("the oracle faults");
    assert_eq!(report.lane, 3);
    let got = native(&program, &memory, &whole(&program));
    assert_eq!(got.status, [abi::STATUS_RECOVERABLE, 3, 7, 0]);
    // The lanes before the fault wrote; the chunk stopped there.
    assert_eq!(
        &got.buffers["out"][..12],
        &expected.buffer("out").unwrap().bytes()[..12]
    );
    assert_eq!(&got.buffers["out"][12..], &[0u8; 20]);
    // A later chunk of the same launch is not reached.
    let chunked = native(&program, &memory, &[(0, 2), (2, 5), (5, 8)]);
    assert_eq!(chunked.status, [abi::STATUS_RECOVERABLE, 3, 7, 0]);
}

#[test]
fn i64_max_plus_one_at_a_trapping_store_takes_the_fatal_arithmetic_status() {
    let mut k = KernelBuilder::new("one_past_i64_max");
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    k.store_with(
        out.at(lit_u32(0)),
        add(
            lit_int(ScalarType::I64, i128::from(i64::MAX)),
            lit_int(ScalarType::I64, 1),
        ),
        AccessWidth::W1,
        StorePolicy::Trapping,
    );
    let program = one_stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let memory = Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::I64, 1));
    let (_, execution) = oracle(&program, &memory);
    assert_eq!(execution.fault.expect("the i64 landing faults").lane, 0);
    let got = native(&program, &memory, &[(0, 1)]);
    assert_eq!(got.status, [abi::STATUS_FATAL, 0, abi::FATAL_ARITHMETIC, 0]);
}

#[test]
fn a_trapping_store_and_a_zero_divisor_are_fatal_arithmetic_at_their_lane() {
    let mut k = KernelBuilder::new("traps");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::I32, Access::Read);
    let d = k.buffer("d", ScalarType::I32, Access::Read);
    let out = k.buffer("out", ScalarType::U8, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let q = k.bind(div(x.load(i.clone()), d.load(i.clone())));
    k.store_with(out.at(i), q, AccessWidth::W1, StorePolicy::Trapping);
    let program = one_stage(k.finish(), grid(4));
    let fits = Memory::new()
        .with_buffer("x", Buffer::from_i32(&[10, 20, 30, 40]))
        .with_buffer("d", Buffer::from_i32(&[1, 2, 3, 4]))
        .with_buffer("out", Buffer::zeroed(ScalarType::U8, 4));
    assert_matches_oracle(&program, &fits, &whole(&program));

    let too_big = fits
        .clone()
        .with_buffer("x", Buffer::from_i32(&[10, 20, 3000, 40]));
    let (_, execution) = oracle(&program, &too_big);
    assert_eq!(execution.fault.expect("oracle traps").lane, 2);
    let got = native(&program, &too_big, &whole(&program));
    assert_eq!(got.status, [abi::STATUS_FATAL, 2, abi::FATAL_ARITHMETIC, 0]);

    let by_zero = fits.with_buffer("d", Buffer::from_i32(&[1, 0, 3, 4]));
    let (_, execution) = oracle(&program, &by_zero);
    assert_eq!(execution.fault.expect("oracle faults").lane, 1);
    let got = native(&program, &by_zero, &whole(&program));
    assert_eq!(got.status, [abi::STATUS_FATAL, 1, abi::FATAL_ARITHMETIC, 0]);
}

#[test]
fn an_index_outside_its_buffer_is_fatal_bounds_before_any_access() {
    let mut k = KernelBuilder::new("bounds");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    k.store(out.at(i.clone()), x.load(sub(i, lit_i32(1))));
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new()
        .with_buffer("x", f32_buffer(&[1.0, 2.0, 3.0]))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 4));
    let got = native(&program, &memory, &whole(&program));
    // Lane 0 reads x[-1]; lane 4 would read x[3], past the end.
    assert_eq!(got.status, [abi::STATUS_FATAL, 0, abi::FATAL_BOUNDS, 0]);
    let memory = memory.with_buffer("x", f32_buffer(&[1.0, 2.0]));
    let shifted = {
        let mut k = KernelBuilder::new("bounds_tail");
        k.lane_domain();
        let x = k.buffer("x", ScalarType::F32, Access::Read);
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
        k.store(out.at(i.clone()), x.load(i));
        one_stage(k.finish(), grid(4))
    };
    let got = native(&shifted, &memory, &whole(&shifted));
    assert_eq!(got.status, [abi::STATUS_FATAL, 2, abi::FATAL_BOUNDS, 0]);
}

#[test]
fn two_f32_cells_transfer_with_one_checked_word_access() {
    for offset in [0, 1] {
        let mut k = KernelBuilder::new("pair_transfer");
        let input = k.buffer("input", ScalarType::F32, Access::Read);
        let output = k.buffer("output", ScalarType::F32, Access::Write);
        let index = lit_u32(offset);
        let value = expr::load_wide(
            input.at(index.clone()),
            AccessWidth::W2,
            radix_kir::AlignFact::Element,
        );
        k.store_with(output.at(index), value, AccessWidth::W2, StorePolicy::Plain);
        let program = one_stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let printed = ClifPrinter.print(&program, &Target::cranelift()).unwrap();
        let text = printed.artifact.text().unwrap();
        if cfg!(target_endian = "little") {
            assert!(text.contains("load.i64 v"), "{text}");
            // The printer expands the immediate shift into an iconst and ishl.
            assert!(text.contains(" = ishl "), "{text}");
        }
        let source = [1.25f32, -0.0, f32::from_bits(0x7fc01234), 17.0];
        let memory = Memory::new()
            .with_buffer("input", f32_buffer(&source))
            .with_buffer("output", f32_buffer(&[9.0; 4]));
        let got = native(&program, &memory, &[(0, 1)]);
        assert_eq!(got.status[abi::STATUS_KIND], abi::STATUS_OK);
        let expected: Vec<u8> = (0..4)
            .flat_map(|i| {
                if (offset as usize..offset as usize + 2).contains(&i) {
                    source[i]
                } else {
                    9.0
                }
                .to_le_bytes()
            })
            .collect();
        assert_eq!(got.buffers["output"], expected);

        let short = Memory::new()
            .with_buffer("input", f32_buffer(&source[..offset as usize + 1]))
            .with_buffer("output", f32_buffer(&[9.0; 4]));
        let got = native(&program, &short, &[(0, 1)]);
        assert_eq!(got.status[abi::STATUS_KIND], abi::STATUS_FATAL);
        assert_eq!(got.status[abi::STATUS_DETAIL], abi::FATAL_BOUNDS);
        assert_eq!(
            got.buffers["output"],
            [9.0f32; 4]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        );

        let short_output = Memory::new()
            .with_buffer("input", f32_buffer(&source))
            .with_buffer("output", f32_buffer(&[9.0; 1][..]));
        let got = native(&program, &short_output, &[(0, 1)]);
        assert_eq!(got.status[abi::STATUS_KIND], abi::STATUS_FATAL);
        assert_eq!(got.status[abi::STATUS_DETAIL], abi::FATAL_BOUNDS);
        assert_eq!(got.buffers["output"], 9.0f32.to_le_bytes());
    }
}

/// Wide addresses must reject arithmetic wrap even for an ABI row reporting a
/// very large count. No backing memory is touched: the access must fault first.
#[test]
fn wide_access_rejects_last_index_overflow_before_memory_access() {
    for width in [AccessWidth::W2, AccessWidth::W4] {
        let mut k = KernelBuilder::new("wide_overflow");
        let input = k.buffer("input", ScalarType::U8, Access::Read);
        let output = k.buffer("output", ScalarType::U8, Access::Write);
        let index = lit_int(ScalarType::U64, i128::from(u64::MAX - 1));
        let value = expr::load_wide(input.at(index), width, radix_kir::AlignFact::Element);
        k.store_with(output.at(lit_u32(0)), value, width, StorePolicy::Plain);
        let program = one_stage(k.finish(), grid(1));
        let stage = compile_lane_stage(&program, &Target::cranelift(), 0).unwrap();
        let mut output = [0u8; 4];
        let input = [0u8; 1];
        let rows = [
            PackedArgRepr {
                read: input.as_ptr(),
                scratch: std::ptr::null_mut(),
                len: usize::MAX,
                element: 0,
            },
            PackedArgRepr {
                read: output.as_ptr(),
                scratch: output.as_mut_ptr(),
                len: output.len(),
                element: 1,
            },
        ];
        let mut status = [0u32; 4];
        // SAFETY: the advertised large input row is only used to test the
        // overflow guard. Its last index is out of range (W2) or wraps (W4),
        // so the generated code must fault without dereferencing it.
        unsafe { (stage.entry())(0, 1, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
        assert_eq!(status, [abi::STATUS_FATAL, 0, abi::FATAL_BOUNDS, 0]);
        assert_eq!(output, [0; 4]);
    }
}

#[test]
fn a_short_argument_array_is_fatal_before_anything_is_read() {
    let mut k = KernelBuilder::new("short");
    k.lane_domain();
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    k.store(out.at(i), lit_f32(1.0));
    let program = one_stage(k.finish(), grid(4));
    let stage = compile_lane_stage(&program, &Target::cranelift(), 0).unwrap();
    let mut status = [0u32; 4];
    // SAFETY: zero rows are declared, so nothing is dereferenced.
    unsafe { (stage.entry())(0, 4, std::ptr::null(), 0, status.as_mut_ptr()) };
    assert_eq!(
        status,
        [
            abi::STATUS_FATAL,
            abi::LANE_NONE,
            abi::FATAL_BOUNDS,
            u32::MAX
        ]
    );
}

/// A row whose declared length is short, with a null read pointer, is a fatal status before the
/// prologue loads from it. (Before the fix the load ran first and a null row crashed the process.)
fn short_row_status(kernel: radix_kir::Kernel) -> [u32; 4] {
    let program = one_stage(kernel, grid(4));
    let stage = compile_lane_stage(&program, &Target::cranelift(), 0).unwrap();
    let mut out = vec![0u8; 16];
    let mut rows = vec![
        PackedArgRepr {
            read: out.as_ptr(),
            scratch: out.as_mut_ptr(),
            len: out.len(),
            element: 1,
        },
        PackedArgRepr {
            read: std::ptr::null(),
            scratch: std::ptr::null_mut(),
            len: 0,
            element: 0,
        },
    ];
    // The `out` row is complete; the second row is short and null.
    rows.push(rows[1]);
    let mut status = [0u32; 4];
    // SAFETY: the buffer row is live; the short rows must be rejected before they are read.
    unsafe { (stage.entry())(0, 4, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
    status
}

#[test]
fn a_short_extent_row_is_fatal_before_it_is_read() {
    let mut k = KernelBuilder::new("short_extent");
    k.lane_domain();
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let n = k.extent(&out, 0);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    k.store(out.at(i), convert(n, ScalarType::F32));
    assert_eq!(
        short_row_status(k.finish()),
        [
            abi::STATUS_FATAL,
            abi::LANE_NONE,
            abi::FATAL_BOUNDS,
            u32::MAX
        ]
    );
}

#[test]
fn a_short_range_row_is_fatal_before_it_is_read() {
    let mut k = KernelBuilder::new("short_range");
    k.lane_domain();
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let _window = k.range("window");
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    k.store(out.at(i), lit_f32(1.0));
    assert_eq!(
        short_row_status(k.finish()),
        [
            abi::STATUS_FATAL,
            abi::LANE_NONE,
            abi::FATAL_BOUNDS,
            u32::MAX
        ]
    );
}

#[test]
fn a_short_scalar_row_is_fatal_before_it_is_read() {
    let mut k = KernelBuilder::new("short_scalar");
    k.lane_domain();
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let a = k.scalar("a", ScalarType::F32);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    k.store(out.at(i), a);
    assert_eq!(
        short_row_status(k.finish()),
        [
            abi::STATUS_FATAL,
            abi::LANE_NONE,
            abi::FATAL_BOUNDS,
            u32::MAX
        ]
    );
}

// ---- the printer seam ------------------------------------------------------------

#[test]
fn the_printer_returns_clif_text_and_one_binding_per_slot() {
    let mut k = KernelBuilder::new("copy.me");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let n = k.extent(&out, 0);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    k.if_then(lt(i.clone(), n), |k| k.store(out.at(i.clone()), x.load(i)));
    let program = one_stage(k.finish(), grid(4));
    let target = Target::cranelift();
    let printed = ClifPrinter.print(&program, &target).expect("prints");
    let text = printed.artifact.text().expect("text");
    assert!(text.contains("function"), "{text}");
    assert_eq!(printed.stages[0].entry, "kir_copy_me");
    let slots: Vec<u32> = printed.stages[0].bindings.iter().map(|b| b.slot).collect();
    assert_eq!(slots, [0, 1, 2]);
}

fn refused(kernel: radix_kir::Kernel) -> String {
    let program = one_stage(kernel, grid(4));
    let target = Target::cranelift();
    match ClifPrinter.print(&program, &target) {
        Err(error) => error.to_string(),
        Ok(_) => panic!("the printer admitted a construct outside the subset"),
    }
}

#[test]
fn u64_values_carry_to_2_pow_64_and_match_the_oracle() {
    // Products and sums above 2^63, a u64 cell and scalar, unsigned division,
    // comparison and shift, and the u32 range check at a store.
    let mut k = KernelBuilder::new("wide_unsigned");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U64, Access::Write);
    let low = k.buffer("low", ScalarType::U32, Access::Write);
    let flags = k.buffer("flags", ScalarType::U32, Access::Write);
    let base = k.scalar("base", ScalarType::U64);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let v = k.bind(convert(x.load(i.clone()), ScalarType::U64));
    let product = k.bind(mul(v.clone(), v.clone()));
    let total = k.bind(add(product.clone(), base));
    k.store(out.at(i.clone()), total.clone());
    k.store(
        low.at(i.clone()),
        convert_with(
            rem(total.clone(), expr::lit_u64(1_000_003)),
            ScalarType::U32,
            StorePolicy::Wrapping,
            Rounding::NearestEven,
        ),
    );
    let big = select(
        gt(total.clone(), expr::lit_u64(9_223_372_036_854_775_807)),
        lit_u32(1),
        lit_u32(0),
    );
    let halved = convert_with(
        shr(total, expr::lit_u64(33)),
        ScalarType::U32,
        StorePolicy::Wrapping,
        Rounding::NearestEven,
    );
    k.store(flags.at(i), add(big, halved));
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new()
        .with_buffer(
            "x",
            Buffer::from_bytes(
                ScalarType::U32,
                [u32::MAX, 3_000_000_000, 5, 0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            ),
        )
        .with_buffer("out", Buffer::zeroed(ScalarType::U64, 4))
        .with_buffer("low", Buffer::zeroed(ScalarType::U32, 4))
        .with_buffer("flags", Buffer::zeroed(ScalarType::U32, 4))
        .with_scalar("base", Value::Int(1_000));
    assert_matches_oracle(&program, &memory, &whole(&program));
}

#[test]
fn constructs_outside_the_subset_are_refused_by_name() {
    // A fault detail has no word in the CPU status record.
    let mut k = KernelBuilder::new("detail");
    k.fault(1, Some(lit_u32(5)));
    assert!(refused(k.finish()).contains("fault detail"), "detail");

    // A float to bf16 conversion as a value.
    let mut k = KernelBuilder::new("toward");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(
        out.at(lit_u32(0)),
        convert_with(
            lit_i32(3),
            ScalarType::F32,
            StorePolicy::Plain,
            Rounding::TowardZero,
        ),
    );
    assert!(refused(k.finish()).contains("toward_zero"), "toward_zero");

    // A barrier.
    let mut k = KernelBuilder::new("barrier");
    k.barrier();
    assert!(refused(k.finish()).contains("barrier"), "barrier");

    // A shared array.
    let mut k = KernelBuilder::new("shared");
    k.shared("tile", ScalarType::F32, Size::lit(4));
    assert!(refused(k.finish()).contains("shared"), "shared");
}

#[test]
fn another_target_kind_is_not_implemented_and_an_invalid_program_is_invalid() {
    use radix_kir::printer::PrintError;
    let metal = Target::metal();
    let mut k = KernelBuilder::new("copy");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(out.at(lit_u32(0)), lit_f32(1.0));
    let mut p = ProgramBuilder::new("t", &metal, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let error = ClifPrinter.print(&p.build(), &metal).unwrap_err();
    assert!(
        matches!(&error, PrintError::NotImplemented { feature, printer: "clif", .. } if feature.contains("metal")),
        "{error:?}"
    );

    let target = Target::cranelift();
    let mut k = KernelBuilder::new("bad");
    k.break_();
    let program = one_stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    assert!(matches!(
        ClifPrinter.print(&program, &target),
        Err(PrintError::Invalid(_))
    ));
}

// ---- one lane ------------------------------------------------------------------

/// A one-lane stage is one sequential call: a read after a write of the same cell sees the
/// write, as it does in the oracle and on a device. (A grid of lanes reads the launch snapshot, except
/// for a cell it stores to itself.)
#[test]
fn a_read_after_a_write_in_a_one_lane_stage_sees_the_write() {
    let mut k = KernelBuilder::new("chain");
    let t = k.buffer("t", ScalarType::F32, Access::ReadWrite);
    k.store(t.at(lit_u32(0)), lit_f32(5.0));
    k.store(t.at(lit_u32(1)), add(t.load(lit_u32(0)), lit_f32(1.0)));
    k.store(t.at(lit_u32(2)), mul(t.load(lit_u32(1)), lit_f32(2.0)));
    k.store(
        t.at(lit_u32(3)),
        add(t.load(lit_u32(2)), t.load(lit_u32(3))),
    );
    let program = one_stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let memory = Memory::new().with_buffer("t", f32_buffer(&[9.0, 9.0, 9.0, 0.5]));
    assert_matches_oracle(&program, &memory, &whole(&program));
    let got = native(&program, &memory, &whole(&program));
    let t: Vec<f32> = got.buffers["t"]
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(t, [5.0, 6.0, 12.0, 12.5]);
}

/// A lane of a grid reads back what it wrote itself: its own earlier store to its cell, as in the
/// oracle and on a device. (Other lanes' stores stay invisible within the launch.)
#[test]
fn a_lane_of_a_grid_reads_its_own_earlier_write() {
    let mut k = KernelBuilder::new("own");
    k.lane_domain();
    let t = k.buffer("t", ScalarType::F32, Access::ReadWrite);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    k.store(t.at(i.clone()), add(t.load(i.clone()), lit_f32(1.0)));
    k.store(t.at(i.clone()), mul(t.load(i.clone()), lit_f32(2.0)));
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new().with_buffer("t", f32_buffer(&[1.0, 2.0, 3.0, 4.0]));
    assert_matches_oracle(&program, &memory, &whole(&program));
    let got = native(&program, &memory, &whole(&program));
    let t: Vec<f32> = got.buffers["t"]
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(t, [4.0, 6.0, 8.0, 10.0]);
}

/// A lane's read of another lane's cell still sees the launch snapshot, however the lanes are
/// chunked: only a lane's own stores are read back.
#[test]
fn a_lane_reads_the_snapshot_of_a_cell_it_does_not_store_to() {
    let mut k = KernelBuilder::new("shift");
    k.lane_domain();
    let t = k.buffer("t", ScalarType::F32, Access::ReadWrite);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    k.store(t.at(i.clone()), t.load(add(i, lit_u32(1))));
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new().with_buffer("t", f32_buffer(&[1.0, 2.0, 3.0, 4.0, 5.0]));
    for chunks in [vec![(0, 4)], vec![(0, 2), (2, 4)], vec![(0, 1), (1, 4)]] {
        let got = native(&program, &memory, &chunks);
        let t: Vec<f32> = got.buffers["t"]
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(t, [2.0, 3.0, 4.0, 5.0, 5.0], "{chunks:?}");
    }
}

/// A lane that stores its own cell from the cell before it does not read the store the lane
/// before it made in the same chunk: the row's private copy is one view for the whole chunk, so
/// only a cell the lane stores to itself may come from it. This kernel reads a cell another lane
/// writes, so it is a race outside the oracle's contract; what a chunk must not do is change the
/// result, and every chunking reads the launch snapshot there.
#[test]
fn a_lane_reads_the_snapshot_of_the_previous_cells_store() {
    let mut k = KernelBuilder::new("shift_up");
    k.lane_domain();
    let t = k.buffer("t", ScalarType::F32, Access::ReadWrite);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    // Lane 0 has no previous cell; every later lane stores its own cell from the cell the lane
    // before it stores to, which that lane has already written in this chunk.
    k.if_then(gt(i.clone(), lit_u32(0)), |k| {
        let previous = sub(i.clone(), lit_u32(1));
        k.store(t.at(i.clone()), t.load(previous));
    });
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new().with_buffer("t", f32_buffer(&[1.0, 2.0, 3.0, 4.0]));
    for chunks in [vec![(0, 4)], vec![(0, 2), (2, 4)], vec![(0, 1), (1, 4)]] {
        let got = native(&program, &memory, &chunks);
        assert_eq!(
            got.status[abi::STATUS_KIND],
            abi::STATUS_OK,
            "{:?}",
            got.status
        );
        let t: Vec<f32> = got.buffers["t"]
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(t, [1.0, 1.0, 2.0, 3.0], "{chunks:?}");
    }
}

/// A lane reads back a cell of its own row however the load's index is spelled, not only when the
/// two trees are identical: the load's index resolves through its bound local to the store's
/// index, so it names the cell this lane wrote.
#[test]
fn a_lane_reads_back_its_row_however_the_index_is_spelled() {
    let mut k = KernelBuilder::new("row");
    k.lane_domain();
    let t = k.buffer("t", ScalarType::F32, Access::ReadWrite);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let even = mul(i, lit_u32(2));
    k.store(t.at(even.clone()), add(t.load(even.clone()), lit_f32(10.0)));
    // The cell the store above wrote, bound to a local and loaded through its `Var` spelling.
    let spelled = k.bind(even.clone());
    k.store(
        t.at(add(even, lit_u32(1))),
        mul(t.load(spelled), lit_f32(3.0)),
    );
    let program = one_stage(k.finish(), grid(4));
    let memory =
        Memory::new().with_buffer("t", f32_buffer(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]));
    assert_matches_oracle(&program, &memory, &whole(&program));
    let got = native(&program, &memory, &whole(&program));
    let t: Vec<f32> = got.buffers["t"]
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(t, [11.0, 33.0, 13.0, 39.0, 15.0, 45.0, 17.0, 51.0]);
}

/// A lane reads back its own row after a serial inner loop, and a load before its own store
/// still sees the launch snapshot: the inner loop is an ordinary loop whose stores land in the
/// lane's own cell, not a second lane region.
#[test]
fn a_lane_reads_back_its_row_after_a_serial_inner_loop() {
    let mut k = KernelBuilder::new("repeat");
    k.lane_domain();
    let t = k.buffer("t", ScalarType::F32, Access::ReadWrite);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    // Before the lane's own store below, the cell still holds the launch snapshot.
    k.store(out.at(i.clone()), t.load(i.clone()));
    // Three stores to the lane's own cell inside a serial inner loop: after the first, each load
    // reads back the lane's own previous store.
    k.for_range(lit_u32(0), lit_u32(3), Size::lit(1), |k, _k| {
        k.store(t.at(i.clone()), add(t.load(i.clone()), lit_f32(1.0)));
    });
    // After the loop, the load sees the last store the loop made.
    k.store(t.at(i.clone()), mul(t.load(i.clone()), lit_f32(10.0)));
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new()
        .with_buffer("t", f32_buffer(&[1.0, 2.0, 3.0, 4.0]))
        .with_buffer("out", f32_buffer(&[0.0; 4]));
    assert_matches_oracle(&program, &memory, &whole(&program));
    let got = native(&program, &memory, &whole(&program));
    let floats = |name: &str| -> Vec<f32> {
        got.buffers[name]
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    assert_eq!(floats("t"), [40.0, 50.0, 60.0, 70.0]);
    assert_eq!(floats("out"), [1.0, 2.0, 3.0, 4.0]);
}

/// A one-thread workgroup's group coordinate is its linear lane coordinate.
#[test]
fn group_coordinate_stripes_require_one_thread_per_group() {
    let mut k = KernelBuilder::new("group_rows");
    let scratch = k.buffer("scratch", ScalarType::F32, Access::ReadWrite);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let group = expr::group_x();
    let base = mul(group.clone(), lit_u32(2));
    k.store(scratch.at(base.clone()), lit_f32(5.0));
    k.store(scratch.at(add(base.clone(), lit_u32(1))), lit_f32(8.0));
    k.store(out.at(group.clone()), scratch.load(add(base, group)));
    let kernel = k.finish();
    let program = one_stage(kernel.clone(), Launch::linear(Size::lit(1), Size::lit(2)));
    let stripes = super::stripe::row_stripes(&program.stages[0]);
    assert_eq!(
        stripes.get(&(radix_kir::ir::MemorySpace::Global, "scratch".into())),
        Some(&(2, 0))
    );
    let memory = Memory::new()
        .with_buffer("scratch", f32_buffer(&[1.0, 2.0, 3.0, 4.0]))
        .with_buffer("out", f32_buffer(&[0.0; 2]));
    let got = native(&program, &memory, &[(0, 2)]);
    assert_eq!(got.status[abi::STATUS_KIND], abi::STATUS_OK);
    let out: Vec<f32> = got.buffers["out"]
        .chunks(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    assert_eq!(out, [5.0, 8.0]);

    let multi = one_stage(kernel, Launch::linear(Size::lit(2), Size::lit(2)));
    let stripes = super::stripe::row_stripes(&multi.stages[0]);
    assert!(!stripes.contains_key(&(radix_kir::ir::MemorySpace::Global, "scratch".into())));
}

/// A lane whose stores prove a disjoint per-lane row stripe (`lane * 4 + [0..4)`) reads its own
/// earlier writes when shifting across that row in a serial loop, while a load outside its stripe
/// still reads the launch snapshot.
#[test]
fn a_lane_shifts_across_its_own_row_in_serial_loop() {
    let mut k = KernelBuilder::new("shift_rows");
    let rows = k.buffer("rows", ScalarType::F32, Access::Read);
    let scratch = k.buffer("scratch", ScalarType::F32, Access::ReadWrite);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let v = k.bind(rows.load(i.clone()));
    k.store(scratch.at(mul(i.clone(), lit_u32(4))), v.clone());
    k.for_range(lit_u32(0), lit_u32(3), Size::lit(1), |k, j| {
        let prev = add(mul(i.clone(), lit_u32(4)), j.clone());
        let next = add(mul(i.clone(), lit_u32(4)), add(j, lit_u32(1)));
        k.store(scratch.at(next), add(scratch.load(prev), v.clone()));
    });
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new()
        .with_buffer("rows", f32_buffer(&[1.0, 2.0, 3.0, 4.0]))
        .with_buffer("scratch", f32_buffer(&[0.0; 16]));
    assert_matches_oracle(&program, &memory, &whole(&program));
    for chunks in [vec![(0, 4)], vec![(0, 2), (2, 4)], vec![(0, 1), (1, 4)]] {
        let got = native(&program, &memory, &chunks);
        let floats = |name: &str| -> Vec<f32> {
            got.buffers[name]
                .chunks(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        assert_eq!(
            floats("scratch"),
            [
                1.0, 2.0, 3.0, 4.0, // row 0
                2.0, 4.0, 6.0, 8.0, // row 1
                3.0, 6.0, 9.0, 12.0, // row 2
                4.0, 8.0, 12.0, 16.0, // row 3
            ],
            "{chunks:?}"
        );
    }
}

/// Reading outside a lane's proven row stripe still observes the launch snapshot, even when the
/// other lane already wrote to its own row in the same chunk.
#[test]
fn a_lane_reading_outside_its_row_stripe_sees_the_snapshot() {
    let mut k = KernelBuilder::new("cross_row_read");
    let rows = k.buffer("rows", ScalarType::F32, Access::Read);
    let scratch = k.buffer("scratch", ScalarType::F32, Access::ReadWrite);
    let other = k.buffer("other", ScalarType::F32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let v = k.bind(rows.load(i.clone()));
    k.store(scratch.at(mul(i.clone(), lit_u32(4))), v.clone());
    k.for_range(lit_u32(0), lit_u32(3), Size::lit(1), |k, j| {
        let prev = add(mul(i.clone(), lit_u32(4)), j.clone());
        let next = add(mul(i.clone(), lit_u32(4)), add(j, lit_u32(1)));
        k.store(scratch.at(next), add(scratch.load(prev), v.clone()));
    });
    k.if_then(gt(i.clone(), lit_u32(0)), |k| {
        k.store(
            other.at(i.clone()),
            scratch.load(mul(sub(i, lit_u32(1)), lit_u32(4))),
        );
    });
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new()
        .with_buffer("rows", f32_buffer(&[1.0, 2.0, 3.0, 4.0]))
        .with_buffer("scratch", f32_buffer(&[0.0; 16]))
        .with_buffer("other", f32_buffer(&[9.0; 4]));
    for chunks in [vec![(0, 4)], vec![(0, 2), (2, 4)], vec![(0, 1), (1, 4)]] {
        let got = native(&program, &memory, &chunks);
        let floats = |name: &str| -> Vec<f32> {
            got.buffers[name]
                .chunks(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        assert_eq!(floats("other"), [9.0, 0.0, 0.0, 0.0], "{chunks:?}");
    }
}

/// A four-wide vector load that crosses a lane stripe boundary reads its in-stripe cells from
/// scratch and its out-of-stripe cells from the launch snapshot, per cell.
#[test]
fn a_wide_load_crossing_a_stripe_boundary_reads_per_cell() {
    let mut k = KernelBuilder::new("wide_boundary");
    let t = k.buffer("t", ScalarType::F32, Access::ReadWrite);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    // Each lane owns a 4-cell stripe and writes cells 2 and 3 of its stripe.
    let c2 = add(mul(i.clone(), lit_u32(4)), lit_u32(2));
    let c3 = add(mul(i.clone(), lit_u32(4)), lit_u32(3));
    let f_lane = convert(i.clone(), ScalarType::F32);
    k.store(t.at(c2.clone()), add(f_lane.clone(), lit_f32(10.0)));
    k.store(t.at(c3), add(f_lane, lit_f32(20.0)));
    // Lane 0 loads 4 cells starting at its cell 2: [t[2], t[3], t[4], t[5]].
    // Cells 2 and 3 belong to lane 0 (must see 10.0 and 20.0 from scratch);
    // cells 4 and 5 belong to lane 1 (must see the launch snapshot 4.0 and 5.0).
    k.if_then(lt(i.clone(), lit_u32(1)), |k| {
        let vec = expr::load_wide(t.at(c2), AccessWidth::W4, radix_kir::AlignFact::Element);
        for lane in 0..4u8 {
            k.store(
                out.at(lit_u32(u32::from(lane))),
                expr::extract(vec.clone(), lane),
            );
        }
    });
    let program = one_stage(k.finish(), grid(4));
    let initial: Vec<f32> = (0..16).map(|n| n as f32).collect();
    let memory = Memory::new()
        .with_buffer("t", f32_buffer(&initial))
        .with_buffer("out", f32_buffer(&[0.0; 4]));
    for chunks in [vec![(0, 4)], vec![(0, 1), (1, 4)], vec![(0, 2), (2, 4)]] {
        let got = native(&program, &memory, &chunks);
        let floats = |name: &str| -> Vec<f32> {
            got.buffers[name]
                .chunks(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        assert_eq!(floats("out"), [10.0, 20.0, 4.0, 5.0], "{chunks:?}");
    }
}

/// A four-wide vector load when the proven stripe width is smaller than the vector (`stride = 1`)
/// reads only this lane's single cell from scratch and the remaining cells from the launch
/// snapshot, without unsigned underflow on `stride - (width - 1)`.
#[test]
fn a_wide_load_wider_than_the_stripe_reads_only_its_own_cell_from_scratch() {
    let mut k = KernelBuilder::new("wide_over_stride1");
    let t = k.buffer("t", ScalarType::F32, Access::ReadWrite);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    // Each lane owns a 1-cell stripe (`stride = 1`).
    let f_lane = convert(i.clone(), ScalarType::F32);
    k.store(t.at(i.clone()), add(f_lane, lit_f32(100.0)));
    // Lane 0 loads 4 cells starting at cell 0: [t[0], t[1], t[2], t[3]].
    // Only t[0] belongs to lane 0 (must see 100.0); t[1..4] must see the snapshot [1.0, 2.0, 3.0].
    k.if_then(lt(i.clone(), lit_u32(1)), |k| {
        let vec = expr::load_wide(t.at(i), AccessWidth::W4, radix_kir::AlignFact::Element);
        for lane in 0..4u8 {
            k.store(
                out.at(lit_u32(u32::from(lane))),
                expr::extract(vec.clone(), lane),
            );
        }
    });
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new()
        .with_buffer("t", f32_buffer(&[0.0, 1.0, 2.0, 3.0]))
        .with_buffer("out", f32_buffer(&[0.0; 4]));
    for chunks in [vec![(0, 4)], vec![(0, 1), (1, 4)], vec![(0, 2), (2, 4)]] {
        let got = native(&program, &memory, &chunks);
        let floats = |name: &str| -> Vec<f32> {
            got.buffers[name]
                .chunks(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        assert_eq!(floats("out"), [100.0, 1.0, 2.0, 3.0], "{chunks:?}");
    }
}

/// An assignment in an `if`'s `then` branch must not leak into the `else` branch's counted-loop
/// initial value: if `else` actually starts at a negative index and writes into another lane's
/// stripe, the row must not be certified.
#[test]
fn a_then_branch_assignment_does_not_leak_into_else_branch_counted_loop() {
    let lit_i64 = |v: i64| {
        radix_kir::ir::Expr::Const(radix_kir::ir::Constant::Int {
            ty: ScalarType::I64,
            value: i128::from(v),
        })
    };
    let mut k = KernelBuilder::new("branch_leak");
    let t = k.buffer("t", ScalarType::F32, Access::ReadWrite);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let j = k.var(ScalarType::I64, lit_i64(-4));
    k.assign(j, lit_i64(-4));
    k.if_else(
        lt(i.clone(), lit_u32(0)),
        |k| {
            k.assign(j, lit_i64(0));
        },
        |k| {
            k.loop_(|k| {
                k.if_else(
                    lt(j.get(), lit_i64(3)),
                    |k| {
                        k.if_then(gt(i.clone(), lit_u32(0)), |k| {
                            let idx = add(
                                mul(convert(i.clone(), ScalarType::I64), lit_i64(4)),
                                j.get(),
                            );
                            k.store(t.at(idx), lit_f32(99.0));
                        });
                        k.assign(j, add(j.get(), lit_i64(1)));
                    },
                    |k| {
                        k.break_();
                    },
                );
            });
        },
    );
    // Lane 0 loads t[0], which lane 1 overwrote in scratch via j = -4; it must read the snapshot.
    k.if_then(lt(i.clone(), lit_u32(1)), |k| {
        k.store(out.at(i), t.load(lit_u32(0)));
    });
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new()
        .with_buffer("t", f32_buffer(&[0.0; 16]))
        .with_buffer("out", f32_buffer(&[7.0; 4]));
    for chunks in [vec![(0, 4)], vec![(0, 2), (2, 4)]] {
        let got = native(&program, &memory, &chunks);
        let floats = |name: &str| -> Vec<f32> {
            got.buffers[name]
                .chunks(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        assert_eq!(floats("out"), [0.0, 7.0, 7.0, 7.0], "{chunks:?}");
    }
}

/// A `For` loop whose body modifies its own induction variable must not use the loop's initial
/// bounds to certify a stripe, because the store can land in another lane's stripe.
#[test]
fn a_for_loop_modifying_its_induction_variable_does_not_certify_a_stripe() {
    let lit_i64 = |v: i64| {
        radix_kir::ir::Expr::Const(radix_kir::ir::Constant::Int {
            ty: ScalarType::I64,
            value: i128::from(v),
        })
    };
    let mut k = KernelBuilder::new("for_mod_iv");
    let t = k.buffer("t", ScalarType::F32, Access::ReadWrite);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    k.for_range(lit_i64(0), lit_i64(3), Size::lit(1), |k, j| {
        let radix_kir::ir::Expr::Var(j_id) = j else {
            panic!("expected loop induction variable");
        };
        // Reassigning the induction variable inside the body invalidates [0, 3).
        k.push(radix_kir::ir::Stmt::Assign {
            var: j_id,
            value: lit_i64(-4),
        });
        k.if_then(gt(i.clone(), lit_u32(0)), |k| {
            let idx = add(mul(convert(i.clone(), ScalarType::I64), lit_i64(4)), j);
            k.store(t.at(idx), lit_f32(99.0));
        });
    });
    k.if_then(lt(i.clone(), lit_u32(1)), |k| {
        k.store(out.at(i), t.load(lit_u32(0)));
    });
    let mut p = ProgramBuilder::new("for_mod_iv", &Target::cranelift(), KernelTier::Default);
    p.stage(k.finish(), grid(4));
    let program = p.build();
    let stripes = super::stripe::row_stripes(&program.stages[0]);
    assert!(
        !stripes.contains_key(&(radix_kir::ir::MemorySpace::Global, "t".to_owned())),
        "For loop modifying its induction variable must not certify a stripe for `t`: {stripes:?}"
    );
    let _ = (t, out);
}

/// A conditional single assignment to a mutable local must not be treated as a global alias
/// when certifying a row stripe.
#[test]
fn a_conditional_single_assignment_does_not_certify_a_stripe() {
    let lit_i64 = |v: i64| {
        radix_kir::ir::Expr::Const(radix_kir::ir::Constant::Int {
            ty: ScalarType::I64,
            value: i128::from(v),
        })
    };
    let mut k = KernelBuilder::new("cond_single_assign");
    let t = k.buffer("t", ScalarType::F32, Access::ReadWrite);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let offset = k.declare(ScalarType::I64);
    k.if_then(gt(i.clone(), lit_u32(0)), |k| {
        k.assign(offset, lit_i64(-4));
        let idx = add(
            mul(convert(i.clone(), ScalarType::I64), lit_i64(4)),
            offset.get(),
        );
        k.store(t.at(idx), lit_f32(99.0));
    });
    k.if_then(lt(i.clone(), lit_u32(1)), |k| {
        k.store(out.at(i), t.load(lit_u32(0)));
    });
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new()
        .with_buffer("t", f32_buffer(&[0.0; 16]))
        .with_buffer("out", f32_buffer(&[7.0; 4]));
    for chunks in [vec![(0, 4)], vec![(0, 2), (2, 4)]] {
        let got = native(&program, &memory, &chunks);
        let floats = |name: &str| -> Vec<f32> {
            got.buffers[name]
                .chunks(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        assert_eq!(floats("out"), [0.0, 7.0, 7.0, 7.0], "{chunks:?}");
    }
}

/// An outer loop that modifies an inner loop's counter variable invalidates the pre-loop
/// initial value of that counter before scanning the outer loop's body.
#[test]
fn an_outer_loop_modifying_an_inner_counter_invalidates_its_initial_value() {
    let lit_i64 = |v: i64| {
        radix_kir::ir::Expr::Const(radix_kir::ir::Constant::Int {
            ty: ScalarType::I64,
            value: i128::from(v),
        })
    };
    let mut k = KernelBuilder::new("outer_loop_mod_inner");
    let t = k.buffer("t", ScalarType::F32, Access::ReadWrite);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let j = k.var(ScalarType::I64, lit_i64(0));
    k.for_range(lit_i64(0), lit_i64(2), Size::lit(1), |k, _outer| {
        k.loop_(|k| {
            k.if_else(
                lt(j.get(), lit_i64(3)),
                |k| {
                    k.if_then(gt(i.clone(), lit_u32(0)), |k| {
                        let idx = add(
                            mul(convert(i.clone(), ScalarType::I64), lit_i64(4)),
                            j.get(),
                        );
                        k.store(t.at(idx), lit_f32(99.0));
                    });
                    k.assign(j, add(j.get(), lit_i64(1)));
                },
                |k| {
                    k.break_();
                },
            );
        });
        // On outer iteration 1, j starts at -4, so lane 1 writes t[0].
        k.assign(j, lit_i64(-4));
    });
    k.if_then(lt(i.clone(), lit_u32(1)), |k| {
        k.store(out.at(i), t.load(lit_u32(0)));
    });
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new()
        .with_buffer("t", f32_buffer(&[0.0; 16]))
        .with_buffer("out", f32_buffer(&[7.0; 4]));
    for chunks in [vec![(0, 4)], vec![(0, 2), (2, 4)]] {
        let got = native(&program, &memory, &chunks);
        let floats = |name: &str| -> Vec<f32> {
            got.buffers[name]
                .chunks(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        assert_eq!(floats("out"), [0.0, 7.0, 7.0, 7.0], "{chunks:?}");
    }
}

/// A store whose index uses wrapping arithmetic (`WrapAdd`, `WrapSub`, `WrapMul`) must not
/// certify a row stripe, since wrapping can alias into another lane's stripe.
#[test]
fn a_wrapping_index_store_does_not_certify_a_stripe() {
    let mut k = KernelBuilder::new("wrap_index");
    let t = k.buffer("t", ScalarType::F32, Access::ReadWrite);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let wrapped = radix_kir::ir::Expr::Arith(
        radix_kir::ir::ArithOp::WrapAdd,
        Box::new(mul(i, lit_u32(4))),
        Box::new(lit_u32(0)),
    );
    k.store(t.at(wrapped), lit_f32(1.0));
    let mut p = ProgramBuilder::new("wrap_index", &Target::cranelift(), KernelTier::Default);
    p.stage(k.finish(), grid(4));
    let program = p.build();
    let stripes = super::stripe::row_stripes(&program.stages[0]);
    assert!(
        stripes.is_empty(),
        "wrapping index arithmetic must not certify a stripe: {stripes:?}"
    );
}

/// A `Let` that captures a mutable variable before it becomes a loop counter must not be
/// resolved using the loop's counter bounds inside the loop.
#[test]
fn a_let_capturing_a_mutable_variable_before_a_loop_does_not_certify_a_stripe() {
    let lit_i64 = |v: i64| {
        radix_kir::ir::Expr::Const(radix_kir::ir::Constant::Int {
            ty: ScalarType::I64,
            value: i128::from(v),
        })
    };
    let mut k = KernelBuilder::new("captured_mut_loop");
    let t = k.buffer("t", ScalarType::F32, Access::ReadWrite);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let j = k.var(ScalarType::I64, lit_i64(-4));
    let captured = k.bind(j.get());
    k.assign(j, lit_i64(0));
    k.loop_(|k| {
        k.if_else(
            lt(j.get(), lit_i64(4)),
            |k| {
                k.if_then(gt(i.clone(), lit_u32(0)), |k| {
                    let idx = add(
                        mul(convert(i.clone(), ScalarType::I64), lit_i64(4)),
                        captured.clone(),
                    );
                    k.store(t.at(idx), lit_f32(99.0));
                });
                k.assign(j, add(j.get(), lit_i64(1)));
            },
            |k| {
                k.break_();
            },
        );
    });
    k.if_then(lt(i.clone(), lit_u32(1)), |k| {
        k.store(out.at(i), t.load(lit_u32(0)));
    });
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new()
        .with_buffer("t", f32_buffer(&[0.0; 16]))
        .with_buffer("out", f32_buffer(&[7.0; 4]));
    for chunks in [vec![(0, 4)], vec![(0, 2), (2, 4)]] {
        let got = native(&program, &memory, &chunks);
        let floats = |name: &str| -> Vec<f32> {
            got.buffers[name]
                .chunks(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        assert_eq!(floats("out"), [0.0, 7.0, 7.0, 7.0], "{chunks:?}");
    }
}

/// Two stages whose kernel names print to the same stem still get the entries the printer gave
/// them: compiling stage `n` alone must name the entry stage `n` has in the printed program.
#[test]
fn a_stage_compiles_under_the_entry_the_printer_gave_it_when_stems_repeat() {
    let target = Target::cranelift();
    let stage_named = |name: &str| {
        let mut k = KernelBuilder::new(name);
        k.lane_domain();
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
        k.store(out.at(i), lit_f32(1.0));
        k.finish()
    };
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    for name in ["a.b", "a_b", "a-b"] {
        p.stage(stage_named(name), grid(4));
    }
    let program = p.build();
    let printed = ClifPrinter.print(&program, &target).unwrap();
    let entries: Vec<&str> = printed
        .stages
        .iter()
        .map(|stage| stage.entry.as_str())
        .collect();
    assert_eq!(entries, ["kir_a_b", "kir_a_b_2", "kir_a_b_3"]);
    for (index, entry) in entries.iter().enumerate() {
        let compiled = compile_lane_stage(&program, &target, index).unwrap();
        assert_eq!(compiled.stage.entry, *entry, "stage {index}");
    }
}

#[test]
fn erf_f32_and_f64_match_the_oracle() {
    let mut k = KernelBuilder::new("erf_ops");
    k.lane_domain();
    let x32 = k.buffer("x32", ScalarType::F32, Access::Read);
    let y32 = k.buffer("y32", ScalarType::F32, Access::Write);
    let x64 = k.buffer("x64", ScalarType::F64, Access::Read);
    let y64 = k.buffer("y64", ScalarType::F64, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    k.store(y32.at(i.clone()), math1(MathFn::Erf, x32.load(i.clone())));
    k.store(y64.at(i.clone()), math1(MathFn::Erf, x64.load(i)));
    let program = one_stage(k.finish(), grid(4));
    let xs32: [f32; 4] = [-2.0, -0.5, 0.0, 1.5];
    let xs64: [f64; 4] = [-2.0, -0.5, 0.0, 1.5];
    let memory = Memory::new()
        .with_buffer(
            "x32",
            Buffer::from_bytes(
                ScalarType::F32,
                xs32.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
        )
        .with_buffer("y32", Buffer::zeroed(ScalarType::F32, 4))
        .with_buffer(
            "x64",
            Buffer::from_bytes(
                ScalarType::F64,
                xs64.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
        )
        .with_buffer("y64", Buffer::zeroed(ScalarType::F64, 4));
    assert_matches_oracle(&program, &memory, &whole(&program));
}

#[test]
fn packed_load_int_dot_and_float_from_bits_match_the_oracle() {
    use radix_kir::build::expr::{float_from_bits, int_dot};
    use radix_kir::ir::FloatBits;
    use radix_kir::types::{AccessWidth, ElemType, Packed};
    let mut k = KernelBuilder::new("packed_ops");
    k.lane_domain();
    let w = k.buffer(
        "w",
        ElemType::Packed(Packed { bits: 8, block: 32 }),
        Access::Read,
    );
    let out_u = k.buffer("out_u", ScalarType::U32, Access::Write);
    let out_i = k.buffer("out_i", ScalarType::I32, Access::Write);
    let out_f = k.buffer("out_f", ScalarType::F32, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let off = k.bind(mul(i.clone(), lit_u32(4)));
    let b1 = w.packed_load(off.clone(), AccessWidth::W1);
    let b2 = w.packed_load(off.clone(), AccessWidth::W2);
    let b4 = w.packed_load(off, AccessWidth::W4);
    k.store(out_u.at(i.clone()), b4.clone());
    let d1 = int_dot(b4.clone(), b4.clone(), lit_i32(7), true, true);
    let d2 = int_dot(b4.clone(), b1.clone(), d1, true, false);
    let d3 = int_dot(b1.clone(), b4.clone(), d2, false, true);
    let d4 = int_dot(b1, b4, d3, false, false);
    k.store(out_i.at(i.clone()), d4);
    let h = float_from_bits(b2.clone(), FloatBits::Half);
    let bf = float_from_bits(b2, FloatBits::Brain);
    k.store(out_f.at(i), add(h, bf));

    let program = one_stage(k.finish(), grid(4));
    // 16 bytes: 4 lanes * 4 bytes, including f16 1.0 (0x3c00), -2.0 (0xc000),
    // subnormal (0x0001), and signed/unsigned byte values.
    let raw: Vec<u8> = vec![
        0x00, 0x3c, 0xfe, 0x03, // lane 0
        0x00, 0xc0, 0x80, 0x7f, // lane 1
        0x01, 0x00, 0xff, 0x01, // lane 2
        0x80, 0x3f, 0x10, 0x20, // lane 3
    ];
    let memory = Memory::new()
        .with_buffer("w", Buffer::from_bytes(ScalarType::U8, raw))
        .with_buffer("out_u", Buffer::zeroed(ScalarType::U32, 4))
        .with_buffer("out_i", Buffer::zeroed(ScalarType::I32, 4))
        .with_buffer("out_f", Buffer::zeroed(ScalarType::F32, 4));
    assert_matches_oracle(&program, &memory, &whole(&program));
}

#[test]
fn integer_dot_and_private_arrays_match_the_oracle() {
    let mut k = KernelBuilder::new("idot_priv");
    let a = k.buffer("a", ScalarType::I32, Access::Read);
    let b = k.buffer("b", ScalarType::I32, Access::Read);
    let out = k.buffer("out", ScalarType::I32, Access::Write);
    let scratch = k.private("tmp", ScalarType::I32, Size::lit(4));
    let lane = k.bind(thread_x());
    let base = k.bind(mul(lane.clone(), lit_u32(4)));
    let va = k.bind(expr::load_wide(
        a.at(base.clone()),
        AccessWidth::W4,
        radix_kir::AlignFact::Element,
    ));
    let vb = k.bind(expr::load_wide(
        b.at(base),
        AccessWidth::W4,
        radix_kir::AlignFact::Element,
    ));
    let dp = k.bind(expr::dot(va, vb, AccessWidth::W4));
    // Store into private array slots and read them back within each lane.
    k.store(scratch.at(lit_u32(0)), dp);
    k.store(
        scratch.at(lit_u32(1)),
        convert(lane.clone(), ScalarType::I32),
    );
    k.store(
        out.at(lane),
        add(scratch.load(lit_u32(0)), scratch.load(lit_u32(1))),
    );

    let program = one_stage(k.finish(), Launch::linear(Size::lit(3), Size::lit(1)));
    let memory = Memory::new()
        .with_buffer(
            "a",
            Buffer::from_i32(&[1, 2, 3, 4, -2, 5, -1, 3, 10, 0, -5, 2]),
        )
        .with_buffer(
            "b",
            Buffer::from_i32(&[5, 6, 7, 8, 4, -3, 2, 1, 3, 9, -2, 4]),
        )
        .with_buffer("out", Buffer::zeroed(ScalarType::I32, 3));
    assert_matches_oracle(&program, &memory, &whole(&program));
}

#[test]
fn subgroup_ops_run_with_width_one() {
    let mut k = KernelBuilder::new("sg");
    let out_u = k.buffer("out_u", ScalarType::U32, Access::Write);
    let out_f = k.buffer("out_f", ScalarType::F32, Access::Write);
    let lane = k.bind(expr::subgroup_lane());
    let width = k.bind(expr::subgroup_width());
    let bcast = k.bind(expr::subgroup_broadcast(lit_f32(3.25), lit_u32(0)));
    let shuf = k.bind(expr::subgroup_shuffle(bcast, lane.clone()));
    k.store(out_u.at(lit_u32(0)), lane);
    k.store(out_u.at(lit_u32(1)), width);
    k.store(out_f.at(lit_u32(0)), shuf);

    let program = one_stage(k.finish(), grid(1));
    let memory = Memory::new()
        .with_buffer("out_u", Buffer::zeroed(ScalarType::U32, 2))
        .with_buffer("out_f", Buffer::zeroed(ScalarType::F32, 1));
    let result = native(&program, &memory, &whole(&program));
    assert_eq!(result.status[0], abi::STATUS_OK);
    let out_u: Vec<u32> = result.buffers["out_u"]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let out_f: Vec<f32> = result.buffers["out_f"]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(out_u, vec![0, 1]);
    assert_eq!(out_f, vec![3.25]);
}

#[test]
fn multidimensional_launch_matches_the_oracle() {
    use radix_kir::ir::Axis;
    let mut k = KernelBuilder::new("nd");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let tx = k.bind(expr::thread_id(Axis::X));
    let ty = k.bind(expr::thread_id(Axis::Y));
    let tz = k.bind(expr::thread_id(Axis::Z));
    let gx = k.bind(expr::group_id(Axis::X));
    let gy = k.bind(expr::group_id(Axis::Y));
    let gz = k.bind(expr::group_id(Axis::Z));
    let sx = k.bind(expr::group_size(Axis::X));
    let sy = k.bind(expr::group_size(Axis::Y));
    let sz = k.bind(expr::group_size(Axis::Z));
    // Pack unique lane coordinate into one u32 and write to linear slot.
    let tid_lin = k.bind(add(
        tx.clone(),
        mul(sx.clone(), add(ty.clone(), mul(sy.clone(), tz.clone()))),
    ));
    let wg_size = k.bind(mul(mul(sx.clone(), sy.clone()), sz.clone()));
    let gid_lin = k.bind(add(
        gx.clone(),
        mul(lit_u32(2), add(gy.clone(), mul(lit_u32(2), gz.clone()))),
    ));
    let slot = k.bind(add(mul(gid_lin, wg_size), tid_lin));
    let code = k.bind(add(
        add(add(tx, mul(ty, lit_u32(10))), mul(tz, lit_u32(100))),
        add(
            add(mul(gx, lit_u32(1000)), mul(gy, lit_u32(10_000))),
            add(
                mul(gz, lit_u32(100_000)),
                add(
                    mul(sx, lit_u32(1_000_000)),
                    add(mul(sy, lit_u32(10_000_000)), mul(sz, lit_u32(100_000_000))),
                ),
            ),
        ),
    ));
    k.store(out.at(slot), code);

    let launch = Launch {
        workgroup: [Size::lit(2), Size::lit(3), Size::lit(2)],
        grid: [Size::lit(2), Size::lit(2), Size::lit(2)],
    };
    let total = 2 * 3 * 2 * 2 * 2 * 2;
    let program = one_stage(k.finish(), launch);
    let memory = Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::U32, total));
    assert_matches_oracle(&program, &memory, &[(0, total as u32)]);
}

#[test]
fn fence_and_atomics_execute_cleanly() {
    use radix_kir::ir::{AtomicOp, MemoryOrder, Scope};
    let mut k = KernelBuilder::new("fence_atom");
    let sum = k.buffer("sum", ScalarType::U32, Access::ReadWrite);
    let hi = k.buffer("hi", ScalarType::I64, Access::ReadWrite);
    let lane = k.bind(thread_x());
    k.fence(Scope::Device, MemoryOrder::Acquire);
    k.atomic(
        AtomicOp::Add,
        sum.at(lit_u32(0)),
        add(lane.clone(), lit_u32(1)),
        Scope::Device,
        MemoryOrder::Relaxed,
    );
    k.atomic(
        AtomicOp::Max,
        hi.at(lit_u32(0)),
        convert(add(lane, lit_u32(10)), ScalarType::I64),
        Scope::Device,
        MemoryOrder::Relaxed,
    );
    let program = one_stage(k.finish(), Launch::linear(Size::lit(4), Size::lit(1)));
    let memory = Memory::new()
        .with_buffer("sum", Buffer::from_u32(&[0]))
        .with_buffer("hi", Buffer::zeroed(ScalarType::I64, 1));
    let result = native(&program, &memory, &[(0, 4)]);
    assert_eq!(result.status[0], abi::STATUS_OK);
    let got_sum = u32::from_le_bytes(result.buffers["sum"][..4].try_into().unwrap());
    let got_hi = i64::from_le_bytes(result.buffers["hi"][..8].try_into().unwrap());
    assert_eq!(got_sum, 10);
    assert_eq!(got_hi, 13);
}

#[test]
fn folded_scalars_and_extent_share_the_first_slot_across_buffers() {
    let mut k = KernelBuilder::new("mixed_constants");
    k.lane_domain();
    let a = k.scalar("a", ScalarType::U32);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let n = k.extent(&out, 0);
    let b = k.scalar("b", ScalarType::U32);
    k.store(out.at(thread_x()), add(add(a, n), b));
    let program = one_stage(k.finish(), grid(4));
    let printed = ClifPrinter.print(&program, &Target::cranelift()).unwrap();
    let bindings = &printed.stages[0].bindings;
    assert_eq!(bindings.len(), 2);
    let BindingSource::Constants(block) = &bindings[0].source else {
        panic!("first binding is not the block")
    };
    assert_eq!(
        *block,
        radix_kir::ConstantsBlock::layout("stage", &program.stages[0].kernel().unwrap().params)
            .unwrap()
    );
    assert!(
        matches!(&bindings[1].source, BindingSource::Param(BoundParam::Buffer { name, .. }) if name == "out")
    );
    let memory = Memory::new()
        .with_buffer("out", Buffer::zeroed(ScalarType::U32, 4))
        .with_scalar("a", Value::Int(13))
        .with_extent("out", 0, 4)
        .with_scalar("b", Value::Int(29));
    let got = native(&program, &memory, &whole(&program));
    assert_eq!(got.status[0], abi::STATUS_OK);
    for word in got.buffers["out"].chunks_exact(4) {
        assert_eq!(u32::from_le_bytes(word.try_into().unwrap()), 46);
    }
}

#[test]
fn one_constants_block_matches_the_per_parameter_form() {
    use radix_kir::ir::Expr;
    use radix_kir::param::ConstantSlot;

    fn program(block: bool) -> Program {
        let mut k = KernelBuilder::new("constants");
        k.lane_domain();
        for name in ["a", "b", "c"] {
            k.buffer(name, ScalarType::U32, Access::Read);
        }
        let out_window = k.buffer("out_window", ScalarType::U32, Access::Write);
        let out_a = k.buffer("out_a", ScalarType::U32, Access::Write);
        let out_b = k.buffer("out_b", ScalarType::U32, Access::Write);
        let out_c = k.buffer("out_c", ScalarType::U32, Access::Write);
        if block {
            k.param(Param::Constants {
                name: "cfg".into(),
                slots: vec![
                    ConstantSlot::Window("window".into()),
                    ConstantSlot::SlabOrigin { buffer: "a".into() },
                    ConstantSlot::SlabOrigin { buffer: "b".into() },
                    ConstantSlot::SlabOrigin { buffer: "c".into() },
                ],
            });
        } else {
            k.range("window");
            k.slab_origin("a");
            k.slab_origin("b");
            k.slab_origin("c");
        }
        let vectors = [
            (out_window, Expr::RangeOf("window".into())),
            (out_a, Expr::SlabOriginOf("a".into())),
            (out_b, Expr::SlabOriginOf("b".into())),
            (out_c, Expr::SlabOriginOf("c".into())),
        ];
        for (buffer, vector) in vectors {
            k.store(
                buffer.at(thread_x()),
                radix_kir::build::expr::convert(
                    Expr::Extract {
                        vector: Box::new(vector),
                        lane: 0,
                    },
                    radix_kir::ScalarType::U32,
                ),
            );
        }
        one_stage(k.finish(), grid(4))
    }

    let packed: Vec<u8> = [5u32, 7, 11, 0, 13, 0, 17, 0, 19, 0, 23, 0, 29, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let block = program(true);
    let per_parameter = program(false);
    let outputs = |memory: Memory| {
        let mut memory = memory;
        for name in ["a", "b", "c", "out_window", "out_a", "out_b", "out_c"] {
            memory = memory.with_buffer(name, Buffer::zeroed(ScalarType::U32, 4));
        }
        memory
    };
    let block_memory = outputs(Memory::new()).with_constants("cfg", packed);
    let parameter_memory = outputs(Memory::new())
        .with_range("window", 5, 7)
        .with_slab_origin("a", 11, 13)
        .with_slab_origin("b", 17, 19)
        .with_slab_origin("c", 23, 29);
    assert_matches_oracle(&block, &block_memory, &whole(&block));
    assert_matches_oracle(&per_parameter, &parameter_memory, &whole(&per_parameter));
    let got = native(&block, &block_memory, &whole(&block));
    let expected = native(&per_parameter, &parameter_memory, &whole(&per_parameter));
    assert_eq!(got.buffers, expected.buffers);
    for (name, value) in [
        ("out_window", 5u32),
        ("out_a", 11),
        ("out_b", 17),
        ("out_c", 23),
    ] {
        let words: Vec<u32> = got.buffers[name]
            .chunks(4)
            .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
            .collect();
        assert_eq!(words, [value; 4], "{name}");
    }
}

#[test]
fn float_from_bits_and_float_to_bits_preserve_subnormals_signed_zeros_infinities_and_nans() {
    use radix_kir::build::expr::{float_from_bits, float_to_bits};
    use radix_kir::ir::FloatBits;

    let mut k = KernelBuilder::new("b16_half_brain");
    k.lane_domain();
    let f16_bits_in = k.buffer("f16_bits_in", ScalarType::U16, Access::Read);
    let bf16_bits_in = k.buffer("bf16_bits_in", ScalarType::U16, Access::Read);
    let f16_widen_out = k.buffer("f16_widen_out", ScalarType::F32, Access::Write);
    let bf16_widen_out = k.buffer("bf16_widen_out", ScalarType::F32, Access::Write);
    let f16_round_out = k.buffer("f16_round_out", ScalarType::U16, Access::Write);
    let bf16_round_out = k.buffer("bf16_round_out", ScalarType::U16, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let h = k.bind(float_from_bits(
        convert(f16_bits_in.load(i.clone()), ScalarType::U32),
        FloatBits::Half,
    ));
    let bf = k.bind(float_from_bits(
        convert(bf16_bits_in.load(i.clone()), ScalarType::U32),
        FloatBits::Brain,
    ));
    k.store(f16_widen_out.at(i.clone()), h.clone());
    k.store(bf16_widen_out.at(i.clone()), bf.clone());
    k.store_with(
        f16_round_out.at(i.clone()),
        convert(float_to_bits(h, FloatBits::Half), ScalarType::U16),
        AccessWidth::W1,
        StorePolicy::Wrapping,
    );
    k.store_with(
        bf16_round_out.at(i),
        convert(float_to_bits(bf, FloatBits::Brain), ScalarType::U16),
        AccessWidth::W1,
        StorePolicy::Wrapping,
    );
    let program = one_stage(k.finish(), grid(8));

    // +0.0, -0.0, smallest subnormal, largest subnormal, 1.0, +inf, -inf, qNaN with payload.
    let f16_patterns: [u16; 8] = [
        0x0000, 0x8000, 0x0001, 0x83ff, 0x3c00, 0x7c00, 0xfc00, 0x7e42,
    ];
    let bf16_patterns: [u16; 8] = [
        0x0000, 0x8000, 0x0001, 0x807f, 0x3f80, 0x7f80, 0xff80, 0x7fc3,
    ];
    let to_bytes =
        |pats: [u16; 8]| -> Vec<u8> { pats.into_iter().flat_map(u16::to_le_bytes).collect() };
    let memory = Memory::new()
        .with_buffer(
            "f16_bits_in",
            Buffer::from_bytes(ScalarType::U16, to_bytes(f16_patterns)),
        )
        .with_buffer(
            "bf16_bits_in",
            Buffer::from_bytes(ScalarType::U16, to_bytes(bf16_patterns)),
        )
        .with_buffer("f16_widen_out", Buffer::zeroed(ScalarType::F32, 8))
        .with_buffer("bf16_widen_out", Buffer::zeroed(ScalarType::F32, 8))
        .with_buffer("f16_round_out", Buffer::zeroed(ScalarType::U16, 8))
        .with_buffer("bf16_round_out", Buffer::zeroed(ScalarType::U16, 8));
    assert_matches_oracle(&program, &memory, &whole(&program));
}

/// A staged nested term writes `group * total + j` into its terms scratch and
/// the fold reads `group * total + index`; both indices wrap the loop variable
/// in the unsigned conversion the lane lowering emits. The row-stripe proof
/// must see through that conversion, or every lane folds the launch snapshot
/// instead of its own partition.
#[test]
fn a_staged_terms_scratch_reads_the_partition_of_its_own_group() {
    use radix_kir::ScratchInit;
    use radix_kir::fold::{FoldOp, FoldOrder, FoldScope};
    let total = 3u64;
    let groups = 2u64;
    let mut k = KernelBuilder::new("staged");
    let source = k.buffer("source", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let mut p = ProgramBuilder::new("t", &Target::cranelift(), KernelTier::Default);
    let terms = p.scratch(
        "nested_terms",
        ScalarType::F32,
        Size::lit(total * groups),
        ScratchInit::Undefined,
    );
    let group = expr::group_x();
    let partition = mul(
        convert(group.clone(), ScalarType::U64),
        expr::lit_u64(total),
    );
    k.for_range(
        expr::lit_int(ScalarType::I64, 0),
        convert(expr::lit_u64(total), ScalarType::I64),
        Size::lit(1),
        |k, j| {
            let index = convert(j, ScalarType::U64);
            let cell = add(partition.clone(), index.clone());
            let value = add(source.load(index), convert(group.clone(), ScalarType::F32));
            k.store(terms.at(cell), value);
        },
    );
    let sum = k.fold(
        FoldOp::Sum,
        ScalarType::F32,
        FoldScope::Serial,
        FoldOrder::defined(256),
        Size::lit(total),
        |index| terms.load(add(partition.clone(), convert(index, ScalarType::U64))),
    );
    k.store(out.at(group), sum);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(groups)));
    let program = p.build();
    let stripes = super::stripe::row_stripes(&program.stages[0]);
    assert_eq!(
        stripes.get(&(radix_kir::ir::MemorySpace::Scratch, "nested_terms".into())),
        Some(&(i64::try_from(total).unwrap(), 0)),
        "the terms scratch is one row stripe per group"
    );
    let memory = Memory::new()
        .with_buffer("source", f32_buffer(&[1.0, 2.0, 3.0]))
        .with_buffer("nested_terms", Buffer::zeroed(ScalarType::F32, 6))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 2));
    let expected: Vec<f32> = vec![6.0, 9.0];
    for chunks in [&[(0, 2)][..], &[(0, 1), (1, 2)][..]] {
        let got = native(&program, &memory, chunks);
        assert_eq!(got.status[abi::STATUS_KIND], abi::STATUS_OK);
        let values: Vec<f32> = got.buffers["out"]
            .chunks(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        assert_eq!(values, expected, "chunks {chunks:?}");
    }
}

/// The faulting shape of the staged nested term: the term reads a captured
/// tensor one past its end while filling its terms scratch. The staging load
/// is checked before its address is formed, so the run ends as a fatal bounds
/// fault at the lowest offending lane and no group folds a partial partition
/// into `out`.
#[test]
fn a_staged_terms_capture_read_past_its_end_is_fatal_bounds() {
    use radix_kir::ScratchInit;
    use radix_kir::fold::{FoldOp, FoldOrder, FoldScope};
    let total = 3u64;
    let groups = 2u64;
    let mut k = KernelBuilder::new("staged_fault");
    let source = k.buffer("source", ScalarType::F32, Access::Read);
    let scale = k.buffer("scale", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let mut p = ProgramBuilder::new("t", &Target::cranelift(), KernelTier::Default);
    let terms = p.scratch(
        "nested_terms",
        ScalarType::F32,
        Size::lit(total * groups),
        ScratchInit::Undefined,
    );
    let group = expr::group_x();
    let partition = mul(
        convert(group.clone(), ScalarType::U64),
        expr::lit_u64(total),
    );
    k.for_range(
        expr::lit_int(ScalarType::I64, 0),
        convert(expr::lit_u64(total), ScalarType::I64),
        Size::lit(1),
        |k, j| {
            let index = convert(j, ScalarType::U64);
            // `scale` holds one cell, so `j + 1` leaves it at j = 1.
            let shifted = add(index.clone(), expr::lit_u64(1));
            let value = add(
                mul(source.load(index.clone()), scale.load(shifted)),
                convert(group.clone(), ScalarType::F32),
            );
            k.store(terms.at(add(partition.clone(), index)), value);
        },
    );
    let sum = k.fold(
        FoldOp::Sum,
        ScalarType::F32,
        FoldScope::Serial,
        FoldOrder::defined(256),
        Size::lit(total),
        |index| terms.load(add(partition.clone(), convert(index, ScalarType::U64))),
    );
    k.store(out.at(group), sum);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(groups)));
    let program = p.build();
    let memory = Memory::new()
        .with_buffer("source", f32_buffer(&[1.0, 2.0, 3.0]))
        .with_buffer("scale", f32_buffer(&[0.5]))
        .with_buffer("nested_terms", Buffer::zeroed(ScalarType::F32, 6))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 2));
    let got = native(&program, &memory, &whole(&program));
    // Group 0's staging loop reaches j = 1 first, so lane 0 is the fatal lane
    // and the fold never stores the sum for either group.
    assert_eq!(got.status, [abi::STATUS_FATAL, 0, abi::FATAL_BOUNDS, 0]);
    assert_eq!(
        got.buffers["out"],
        vec![0u8; 8],
        "no partial partition folds"
    );
}

/// A lane coordinate assignment is valid only until that mutable slot is reassigned.
#[test]
fn reassigned_lane_coordinate_does_not_certify_a_stripe() {
    let mut k = KernelBuilder::new("reassigned_lane");
    let t = k.buffer("t", ScalarType::F32, Access::ReadWrite);
    let i = k.declare(ScalarType::U32);
    k.assign(
        i,
        add(mul(expr::group_x(), expr::group_size_x()), thread_x()),
    );
    k.store(t.at(mul(i.get(), lit_u32(4))), lit_f32(1.0));
    k.assign(i, lit_u32(0));
    k.store(
        t.at(add(mul(i.get(), lit_u32(4)), lit_u32(1))),
        lit_f32(2.0),
    );
    let program = one_stage(k.finish(), grid(4));
    let stripes = super::stripe::row_stripes(&program.stages[0]);
    assert!(
        !stripes.contains_key(&(radix_kir::ir::MemorySpace::Global, "t".into())),
        "{stripes:?}"
    );
}

/// Counted `Stmt::Loop` over a runtime `ExtentOf` bound (including a vectorized
/// `d < ExtentOf - 3` prefix followed by a `d < ExtentOf` scalar tail) proves a
/// per-lane runtime row stripe so read-after-write sees this lane's own writes.
#[test]
fn runtime_row_stripe_certifies_counted_and_vectorized_loops() {
    let lit_i64 = |v: i64| lit_int(ScalarType::I64, i128::from(v));
    let mut k = KernelBuilder::new("runtime_counted_stripe");
    let src = k.buffer("src", ScalarType::F32, Access::Read);
    let buf = k.buffer("buf", ScalarType::F32, Access::ReadWrite);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let hp = k.declare(ScalarType::I64);
    k.assign(
        hp,
        convert(
            add(mul(expr::group_x(), expr::group_size_x()), thread_x()),
            ScalarType::I64,
        ),
    );
    let extent = convert(k.extent(&buf, 1), ScalarType::I64);
    let d = k.declare(ScalarType::I64);

    // Phase 1: write `buf[hp * DH + d] = src[d] + hp` via a plain counted `Stmt::Loop`.
    k.assign(d, lit_i64(0));
    k.loop_(|k| {
        k.if_else(
            lt(d.get(), extent.clone()),
            |k| {
                let idx = add(mul(hp.get(), extent.clone()), d.get());
                let val = add(src.load(d.get()), convert(hp.get(), ScalarType::F32));
                k.store(buf.at(idx), val);
                k.assign(d, add(d.get(), lit_i64(1)));
            },
            |k| k.break_(),
        );
    });

    // Phase 2: read-modify-write `buf[hp * DH + d] *= 2` via a 2-wide prefix loop + scalar tail.
    k.assign(d, lit_i64(0));
    k.if_then(gt(extent.clone(), lit_i64(i64::MIN + 1)), |k| {
        k.loop_(|k| {
            k.if_else(
                lt(d.get(), sub(extent.clone(), lit_i64(1))),
                |k| {
                    for _ in 0..2 {
                        let idx = add(mul(hp.get(), extent.clone()), d.get());
                        let val = mul(buf.load(idx.clone()), lit_f32(2.0));
                        k.store(buf.at(idx), val);
                        k.assign(d, add(d.get(), lit_i64(1)));
                    }
                },
                |k| k.break_(),
            );
        });
    });
    k.loop_(|k| {
        k.if_else(
            lt(d.get(), extent.clone()),
            |k| {
                let idx = add(mul(hp.get(), extent.clone()), d.get());
                let val = mul(buf.load(idx.clone()), lit_f32(2.0));
                k.store(buf.at(idx), val);
                k.assign(d, add(d.get(), lit_i64(1)));
            },
            |k| k.break_(),
        );
    });

    // Phase 3: read back `buf[hp * DH + 0]` into `out[hp]`.
    let head = mul(hp.get(), extent.clone());
    k.store(out.at(hp.get()), buf.load(head));

    let program = one_stage(k.finish(), grid(4));
    let stripes = super::stripe::runtime_row_stripes(&program.stages[0]);
    assert_eq!(
        stripes.get(&(radix_kir::ir::MemorySpace::Global, "buf".into())),
        Some(&Size::extent("buf", 1)),
        "counted + vectorized runtime loops must certify `buf`'s row stripe: {stripes:?}"
    );
    let memory = Memory::new()
        .with_buffer("src", f32_buffer(&[1.0, 2.0, 3.0, 4.0, 5.0]))
        .with_buffer("buf", f32_buffer(&[0.0; 20]))
        .with_buffer("out", f32_buffer(&[0.0; 4]))
        .with_extent("buf", 1, 5);
    assert_matches_oracle(&program, &memory, &[(0, 4)]);
    assert_matches_oracle(&program, &memory, &[(0, 2), (2, 4)]);
}

/// A counted runtime loop that starts negative or over-steps past `ExtentOf` must not certify
/// a runtime row stripe.
#[test]
fn uncertified_runtime_counted_loop_does_not_certify_a_stripe() {
    let lit_i64 = |v: i64| lit_int(ScalarType::I64, i128::from(v));
    let mut k = KernelBuilder::new("runtime_negative_start");
    let buf = k.buffer("buf", ScalarType::F32, Access::ReadWrite);
    let hp = k.declare(ScalarType::I64);
    k.assign(
        hp,
        convert(
            add(mul(expr::group_x(), expr::group_size_x()), thread_x()),
            ScalarType::I64,
        ),
    );
    let extent = convert(k.extent(&buf, 1), ScalarType::I64);
    let d = k.declare(ScalarType::I64);
    k.assign(d, lit_i64(-1));
    k.loop_(|k| {
        k.if_else(
            lt(d.get(), extent.clone()),
            |k| {
                let idx = add(mul(hp.get(), extent.clone()), d.get());
                k.store(buf.at(idx), lit_f32(1.0));
                k.assign(d, add(d.get(), lit_i64(1)));
            },
            |k| k.break_(),
        );
    });
    let program = one_stage(k.finish(), grid(4));
    let stripes = super::stripe::runtime_row_stripes(&program.stages[0]);
    assert!(
        !stripes.contains_key(&(radix_kir::ir::MemorySpace::Global, "buf".into())),
        "negative counter start must not certify runtime stripe: {stripes:?}"
    );
}
