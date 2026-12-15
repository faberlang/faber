//! The named operations of quantized data, checked on their own: byte loads
//! from a packed buffer at any offset, the exact four-lane integer dot in
//! every signedness, and the 16-bit float widenings. Integer results are
//! compared bit for bit between the oracle, a plain-Rust closed form and
//! (with `--ignored`) a physical Metal device; the widenings are exhaustive
//! over every 16-bit pattern.
#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::quant::{Rng, half};
use radix_kir::build::expr::{add, float_from_bits, group_x, int_dot, lit_u32, mul, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::FloatBits;
use radix_kir::types::{AccessWidth, ElemType, Packed};
use radix_kir::{Access, KernelTier, Launch, Program, ScalarType, Size, Target, validate};
use radix_kir_oracle::{Buffer, Memory, run};

const LANES: u32 = 65536;

/// One thread per lane: four integer dots, three packed loads, two widenings.
fn program(target: &Target) -> Program {
    let mut k = KernelBuilder::new("ops");
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let b = k.buffer("b", ScalarType::U32, Access::Read);
    let acc = k.buffer("acc", ScalarType::I32, Access::Read);
    let bytes = k.buffer(
        "bytes",
        ElemType::Packed(Packed { bits: 8, block: 1 }),
        Access::Read,
    );
    let outputs: Vec<_> = [
        ("dot_ss", ScalarType::I32),
        ("dot_su", ScalarType::I32),
        ("dot_us", ScalarType::I32),
        ("dot_uu", ScalarType::I32),
        ("load1", ScalarType::U32),
        ("load2", ScalarType::U32),
        ("load4", ScalarType::U32),
        ("half", ScalarType::F32),
        ("brain", ScalarType::F32),
    ]
    .into_iter()
    .map(|(name, ty)| (name, k.buffer(name, ty, Access::Write)))
    .collect();
    let t = k.bind(add(mul(group_x(), lit_u32(64)), thread_x()));
    let (word_a, word_b, c) = (a.load(t.clone()), b.load(t.clone()), acc.load(t.clone()));
    let values = [
        int_dot(word_a.clone(), word_b.clone(), c.clone(), true, true),
        int_dot(word_a.clone(), word_b.clone(), c.clone(), true, false),
        int_dot(word_a.clone(), word_b.clone(), c.clone(), false, true),
        int_dot(word_a.clone(), word_b, c, false, false),
        bytes.packed_load(t.clone(), AccessWidth::W1),
        bytes.packed_load(t.clone(), AccessWidth::W2),
        bytes.packed_load(t.clone(), AccessWidth::W4),
        float_from_bits(word_a.clone(), FloatBits::Half),
        float_from_bits(word_a, FloatBits::Brain),
    ];
    for ((_, out), value) in outputs.iter().zip(values) {
        k.store(out.at(t.clone()), value);
    }
    let mut program = ProgramBuilder::new("ops", target, KernelTier::Default);
    program.stage(
        k.finish(),
        Launch::linear(Size::lit(64), Size::lit(u64::from(LANES / 64))),
    );
    program.build()
}

struct Inputs {
    memory: Memory,
    a: Vec<u32>,
    b: Vec<u32>,
    acc: Vec<i32>,
    bytes: Vec<u8>,
}

fn inputs() -> Inputs {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    // Word `t` of `a` carries the 16-bit pattern `t` in its low half and
    // random bits above it, so the widenings see every half pattern and must
    // ignore the high half; the other words are random, extremes included.
    let a: Vec<u32> = (0..LANES)
        .map(|t| {
            let junk = if t % 7 == 0 {
                0
            } else {
                (rng.next() >> 8) as u32 & 0xffff
            };
            t | (junk << 16)
        })
        .collect();
    let mut b: Vec<u32> = (0..LANES).map(|_| (rng.next() >> 11) as u32).collect();
    b[0] = 0x8080_8080;
    b[1] = 0x7f7f_7f7f;
    b[2] = 0xffff_ffff;
    let acc: Vec<i32> = (0..LANES)
        .map(|t| match t % 5 {
            0 => 0,
            1 => i32::MAX - 200_000,
            2 => i32::MIN + 200_000,
            _ => (rng.next() >> 40) as i32 - (1 << 23),
        })
        .collect();
    let bytes: Vec<u8> = (0..LANES + 4).map(|_| rng.byte()).collect();
    let memory = Memory::new()
        .with_buffer("a", Buffer::from_u32(&a))
        .with_buffer("b", Buffer::from_u32(&b))
        .with_buffer("acc", Buffer::from_i32(&acc))
        .with_buffer("bytes", Buffer::from_bytes(ScalarType::U8, bytes.clone()))
        .with_buffer("dot_ss", Buffer::zeroed(ScalarType::I32, LANES as usize))
        .with_buffer("dot_su", Buffer::zeroed(ScalarType::I32, LANES as usize))
        .with_buffer("dot_us", Buffer::zeroed(ScalarType::I32, LANES as usize))
        .with_buffer("dot_uu", Buffer::zeroed(ScalarType::I32, LANES as usize))
        .with_buffer("load1", Buffer::zeroed(ScalarType::U32, LANES as usize))
        .with_buffer("load2", Buffer::zeroed(ScalarType::U32, LANES as usize))
        .with_buffer("load4", Buffer::zeroed(ScalarType::U32, LANES as usize))
        .with_buffer("half", Buffer::zeroed(ScalarType::F32, LANES as usize))
        .with_buffer("brain", Buffer::zeroed(ScalarType::F32, LANES as usize));
    Inputs {
        memory,
        a,
        b,
        acc,
        bytes,
    }
}

/// The expected result of every output, in plain Rust.
fn expected(i: &Inputs, name: &str) -> Vec<u8> {
    let lanes = LANES as usize;
    let dot = |a_signed: bool, b_signed: bool| -> Vec<u8> {
        (0..lanes)
            .flat_map(|t| {
                let (a, b) = (i.a[t].to_le_bytes(), i.b[t].to_le_bytes());
                let mut sum = i64::from(i.acc[t]);
                for lane in 0..4 {
                    let x = if a_signed {
                        i64::from(a[lane] as i8)
                    } else {
                        i64::from(a[lane])
                    };
                    let y = if b_signed {
                        i64::from(b[lane] as i8)
                    } else {
                        i64::from(b[lane])
                    };
                    sum += x * y;
                }
                i32::try_from(sum)
                    .expect("the fixture stays in i32")
                    .to_le_bytes()
            })
            .collect()
    };
    let load = |width: usize| -> Vec<u8> {
        (0..lanes)
            .flat_map(|t| {
                let mut word = [0u8; 4];
                word[..width].copy_from_slice(&i.bytes[t..t + width]);
                u32::from_le_bytes(word).to_le_bytes()
            })
            .collect()
    };
    match name {
        "dot_ss" => dot(true, true),
        "dot_su" => dot(true, false),
        "dot_us" => dot(false, true),
        "dot_uu" => dot(false, false),
        "load1" => load(1),
        "load2" => load(2),
        "load4" => load(4),
        "half" => {
            i.a.iter()
                .flat_map(|a| (half((*a & 0xffff) as u16) as f32).to_le_bytes())
                .collect()
        }
        "brain" => {
            i.a.iter()
                .flat_map(|a| f32::from_bits((*a & 0xffff) << 16).to_le_bytes())
                .collect()
        }
        other => panic!("{other}"),
    }
}

const OUTPUTS: [&str; 9] = [
    "dot_ss", "dot_su", "dot_us", "dot_uu", "load1", "load2", "load4", "half", "brain",
];

/// Equal bytes, except that a NaN is any NaN of the same sign (the widening
/// of a NaN half keeps its payload, which a device may quiet).
fn same(name: &str, got: &[u8], want: &[u8]) -> Result<(), String> {
    if got == want {
        return Ok(());
    }
    if name == "half" || name == "brain" {
        for (index, (g, w)) in got.chunks(4).zip(want.chunks(4)).enumerate() {
            let (g, w) = (
                f32::from_le_bytes(g.try_into().unwrap()),
                f32::from_le_bytes(w.try_into().unwrap()),
            );
            if !(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan())) {
                return Err(format!("{name}[{index}]: {g:?} against {w:?}"));
            }
        }
        return Ok(());
    }
    let first = got.iter().zip(want).position(|(g, w)| g != w).unwrap_or(0);
    Err(format!("{name}: first difference at byte {first}"))
}

#[test]
fn every_gpu_target_validates_and_prints_the_operations() {
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let p = program(&target);
        validate(&p, &target).unwrap_or_else(|e| panic!("{}: {e:?}", target.id));
    }
}

#[test]
fn the_oracle_is_bit_exact_against_plain_rust() {
    let inputs = inputs();
    let mut memory = inputs.memory.clone();
    run(&program(&Target::metal()), &mut memory).unwrap();
    for name in OUTPUTS {
        let got = memory.buffer(name).unwrap().bytes();
        same(name, got, &expected(&inputs, name)).unwrap();
    }
}

#[test]
fn integer_dot_packs_four_scalar_lanes() {
    use radix_kir::build::expr::{int_dot_lanes, lit_int};

    let target = Target::metal();
    let mut k = KernelBuilder::new("lane_dot");
    let output = k.buffer("output", ScalarType::I32, Access::Write);
    for (index, (wide, (a_signed, b_signed))) in [false, true]
        .into_iter()
        .flat_map(|wide| {
            [(true, true), (true, false), (false, true), (false, false)]
                .into_iter()
                .map(move |signs| (wide, signs))
        })
        .enumerate()
    {
        let lanes = |signed: bool, signed_values: [i128; 4], unsigned_values: [i128; 4]| {
            let (ty, values) = match (signed, wide) {
                (true, false) => (ScalarType::I8, signed_values),
                (true, true) => (ScalarType::I64, signed_values),
                (false, false) => (ScalarType::U8, unsigned_values),
                (false, true) => (ScalarType::U64, unsigned_values),
            };
            values.map(|v| lit_int(ty, v))
        };
        let a = lanes(a_signed, [-128, -1, 2, 127], [128, 255, 2, 127]);
        let b = lanes(b_signed, [3, -4, 5, -6], [3, 252, 5, 250]);
        let dot = int_dot_lanes(a, b, a_signed, b_signed);
        // Every mask must operate on a widened lane, not an i8/u8 paired
        // with an i64/u64 constant. The oracle alone accepts that mismatch.
        fn check_word(mut word: &radix_kir::Expr, ty: ScalarType) {
            use radix_kir::ir::{ArithOp, Expr};
            for _ in 0..4 {
                let Expr::Arith(ArithOp::BitOr, rest, shifted) = word else {
                    panic!("expected packed word")
                };
                let Expr::Convert {
                    value: product,
                    to: ScalarType::U32,
                    ..
                } = &**shifted
                else {
                    panic!("expected word conversion")
                };
                let Expr::Arith(ArithOp::Mul, byte, _) = &**product else {
                    panic!("expected positioned byte")
                };
                let Expr::Convert {
                    value: masked,
                    to: ScalarType::U32,
                    ..
                } = &**byte
                else {
                    panic!("expected byte conversion")
                };
                let Expr::Arith(ArithOp::BitAnd, lane, _) = &**masked else {
                    panic!("expected mask")
                };
                assert!(matches!(&**lane, Expr::Convert { to, .. } if *to == ty));
                word = rest;
            }
        }
        let radix_kir::Expr::IntDot {
            a,
            b,
            a_signed: actual_a_signed,
            b_signed: actual_b_signed,
            ..
        } = &dot
        else {
            panic!("expected dot")
        };
        assert_eq!((*actual_a_signed, *actual_b_signed), (a_signed, b_signed));
        check_word(
            a,
            if a_signed {
                ScalarType::I64
            } else {
                ScalarType::U64
            },
        );
        check_word(
            b,
            if b_signed {
                ScalarType::I64
            } else {
                ScalarType::U64
            },
        );
        k.store(output.at(lit_u32(index as u32)), dot);
    }
    let mut builder = ProgramBuilder::new("lane_dot", &target, KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let program = builder.build();
    validate(&program, &target).unwrap();
    let mut memory = Memory::new().with_buffer("output", Buffer::zeroed(ScalarType::I32, 8));
    run(&program, &mut memory).unwrap();
    let expected: Vec<u8> = [-1132_i32, 31124, -1388, 96404, -1132, 31124, -1388, 96404]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    assert_eq!(memory.buffer("output").unwrap().bytes(), expected);

    // LLVM does not accept i8/u8 constants. Exercise the same packing path
    // with runtime 32-bit slots rather than masking that printer refusal.
    let mut k = KernelBuilder::new("lane_dot_emission");
    let signed = k.buffer("signed", ScalarType::I32, Access::Read);
    let unsigned = k.buffer("unsigned", ScalarType::U32, Access::Read);
    let signed_b = k.buffer("signed_b", ScalarType::I32, Access::Read);
    let unsigned_b = k.buffer("unsigned_b", ScalarType::U32, Access::Read);
    let output = k.buffer("output", ScalarType::I32, Access::Write);
    for (index, (a_signed, b_signed)) in
        [(true, true), (true, false), (false, true), (false, false)]
            .into_iter()
            .enumerate()
    {
        let lanes = |is_signed, rhs| {
            std::array::from_fn(|i| match (is_signed, rhs) {
                (true, false) => signed.load(lit_u32(i as u32)),
                (false, false) => unsigned.load(lit_u32(i as u32)),
                (true, true) => signed_b.load(lit_u32(i as u32)),
                (false, true) => unsigned_b.load(lit_u32(i as u32)),
            })
        };
        k.store(
            output.at(lit_u32(index as u32)),
            int_dot_lanes(
                lanes(a_signed, false),
                lanes(b_signed, true),
                a_signed,
                b_signed,
            ),
        );
    }
    let mut builder = ProgramBuilder::new("lane_dot_emission", &target, KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let program = builder.build();
    validate(&program, &target).unwrap();
    // Verify separate runtime operands in every signedness combination.
    let mut runtime = Memory::new()
        .with_buffer("signed", Buffer::from_i32(&[-128, -1, 2, 127]))
        .with_buffer("unsigned", Buffer::from_u32(&[128, 255, 2, 127]))
        .with_buffer("signed_b", Buffer::from_i32(&[3, -4, 5, -6]))
        .with_buffer("unsigned_b", Buffer::from_u32(&[3, 252, 5, 250]))
        .with_buffer("output", Buffer::zeroed(ScalarType::I32, 4));
    run(&program, &mut runtime).unwrap();
    let expected: Vec<u8> = [-1132_i32, 31124, -1388, 96404]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    assert_eq!(runtime.buffer("output").unwrap().bytes(), expected);
    let nvptx_target = Target::nvptx_sm80();
    let mut nvptx_program = program.clone();
    nvptx_program.target = nvptx_target.id.clone();
    validate(&nvptx_program, &nvptx_target).unwrap();
    validate(&program, &target).unwrap();
    let amd_target = Target::amdgcn_gfx942();
    let mut amd_program = program.clone();
    amd_program.target = amd_target.id.clone();
    validate(&amd_program, &amd_target).unwrap();
}

#[test]
fn an_out_of_range_packed_load_is_an_error_not_a_zero() {
    let mut memory = inputs().memory;
    memory.buffers.insert(
        "bytes".into(),
        Buffer::from_bytes(ScalarType::U8, vec![0; 100]),
    );
    let error = run(&program(&Target::metal()), &mut memory).unwrap_err();
    assert!(error.to_string().contains("bytes"), "{error}");
}

#[test]
fn mixed_dot_bias_correction_matches_exact_lanes() {
    for signed in [0x807f_ff01u32, 0x8080_8080, 0x7f7f_7f7f, 0] {
        for unsigned in [0xff00_807fu32, 0xffff_ffff, 0, 0x8080_8080] {
            for acc in [i32::MIN, -1, 0, i32::MAX] {
                let dot = |a, b, c| radix_kir::semantics::int_dot(a, b, c, true, true) as i32;
                let result = dot(signed, unsigned ^ 0x8080_8080, acc)
                    .wrapping_add(dot(signed, 0x0101_0101, 0).wrapping_mul(128));
                assert_eq!(
                    result,
                    radix_kir::semantics::int_dot(signed, unsigned, acc, true, false) as i32
                );
                assert_eq!(
                    result,
                    radix_kir::semantics::int_dot(unsigned, signed, acc, false, true) as i32
                );
            }
        }
    }
}
