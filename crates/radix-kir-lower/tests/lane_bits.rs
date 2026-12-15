//! Raw bits in a user lane kernel, as the lowering writes them: a `b32` slot is a `u64`
//! whose value stays below `2^32`, `∼` is the exclusive-or with the width's mask, a left
//! shift is the 64-bit ring shift masked to the width, a right shift is the unsigned shift,
//! and a float meets its bit pattern through `Bitcast`.
//!
//! The oracle runs the program and its bytes must be what the raw-bits semantics of
//! `radix_kir::semantics` state at the width's edges (a shift by the width, by the width plus
//! one, by 63, 64 and 65; the complement of zero and of all ones; the unsigned ordering
//! across the top bit); every GPU printer prints it; and the program runs on a physical
//! Metal device and writes the oracle's bytes.
#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use radix_kir::build::expr::{
    add, bit_and, bit_xor, bitcast, convert, group_size_x, group_x, lit_int, lit_u64, lt, mul,
    select, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::{ArithOp, StorePolicy};
use radix_kir::semantics::{bits_compare, bits_not, bits_shl, bits_shr};
use radix_kir::{Access, Expr, KernelTier, Launch, Program, ScalarType, Size, Target};
use radix_kir_oracle::{Buffer, Memory, Value, run};

const WORKGROUP: u64 = 8;

/// The words and the shift counts: the edges of a 32-bit word.
const WORDS: [u32; 8] = [
    0,
    1,
    0x8000_0000,
    0xffff_ffff,
    0x1234_5678,
    0x7fff_ffff,
    0xdead_beef,
    0x0000_ffff,
];
const COUNTS: [i64; 8] = [0, 1, 31, 32, 33, 63, 64, 65];
const LANES: u64 = 8;

fn lane() -> Expr {
    convert(
        add(mul(group_x(), group_size_x()), thread_x()),
        ScalarType::I64,
    )
}

fn word(value: Expr) -> Expr {
    convert(value, ScalarType::U64)
}

/// One lane per element, written the way the lane lowering writes `b32`.
fn bits(target: &Target) -> Program {
    let mut p = ProgramBuilder::new("bits", target, KernelTier::Default);
    let mut k = KernelBuilder::new("bits");
    let xs = k.buffer("xs", ScalarType::U32, Access::Read);
    let counts = k.buffer("counts", ScalarType::I64, Access::Read);
    let floats = k.buffer("floats", ScalarType::F32, Access::Read);
    let shl = k.buffer("shl", ScalarType::U32, Access::Write);
    let shr = k.buffer("shr", ScalarType::U32, Access::Write);
    let not = k.buffer("not", ScalarType::U32, Access::Write);
    let less = k.buffer("less", ScalarType::U32, Access::Write);
    let pattern = k.buffer("pattern", ScalarType::U32, Access::Write);
    let back = k.buffer("back", ScalarType::F32, Access::Write);
    let i = k.bind(lane());
    let x = k.bind(word(xs.load(i.clone())));
    let count = k.bind(word(counts.load(i.clone())));
    let mask = lit_u64(0xffff_ffff);
    let wrapping = |k: &mut KernelBuilder, place, value| {
        // The value is below `2^32` already: the narrowing is the plain cast.
        k.store(place, convert(value, ScalarType::U32));
    };
    wrapping(
        &mut k,
        shl.at(i.clone()),
        bit_and(
            Expr::arith(ArithOp::WrapShl, x.clone(), count.clone()),
            mask.clone(),
        ),
    );
    wrapping(
        &mut k,
        shr.at(i.clone()),
        Expr::arith(ArithOp::Shr, x.clone(), count),
    );
    wrapping(&mut k, not.at(i.clone()), bit_xor(x.clone(), mask));
    let next = k.bind(word(xs.load(select(
        lt(i.clone(), lit_int(ScalarType::I64, LANES as i128 - 1)),
        add(i.clone(), lit_int(ScalarType::I64, 1)),
        lit_int(ScalarType::I64, 0),
    ))));
    wrapping(
        &mut k,
        less.at(i.clone()),
        select(lt(x, next), lit_u64(1), lit_u64(0)),
    );
    // A float's pattern as a word and back.
    let value = k.bind(floats.load(i.clone()));
    let bits = k.bind(convert(bitcast(value, ScalarType::U32), ScalarType::U64));
    wrapping(&mut k, pattern.at(i.clone()), bits.clone());
    k.store(
        back.at(i),
        bitcast(convert(bits, ScalarType::U32), ScalarType::F32),
    );
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(WORKGROUP), Size::lit(LANES.div_ceil(WORKGROUP))),
    );
    p.build()
}

const FLOATS: [f32; 8] = [
    0.0,
    -0.0,
    1.0,
    -2.5,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::MIN_POSITIVE,
    1.0e-40,
];

fn inputs() -> Memory {
    let mut xs = Buffer::zeroed(ScalarType::U32, 8);
    let mut counts = Buffer::zeroed(ScalarType::I64, 8);
    let mut floats = Buffer::zeroed(ScalarType::F32, 8);
    for index in 0..8 {
        xs.write(
            index as i128,
            &Value::Int(i128::from(WORDS[index])),
            StorePolicy::Wrapping,
        )
        .unwrap();
        counts
            .write(
                index as i128,
                &Value::Int(i128::from(COUNTS[index])),
                StorePolicy::Plain,
            )
            .unwrap();
        floats
            .write(
                index as i128,
                &Value::F32(FLOATS[index]),
                StorePolicy::Plain,
            )
            .unwrap();
    }
    Memory::new()
        .with_buffer("xs", xs)
        .with_buffer("counts", counts)
        .with_buffer("floats", floats)
        .with_buffer("shl", Buffer::zeroed(ScalarType::U32, 8))
        .with_buffer("shr", Buffer::zeroed(ScalarType::U32, 8))
        .with_buffer("not", Buffer::zeroed(ScalarType::U32, 8))
        .with_buffer("less", Buffer::zeroed(ScalarType::U32, 8))
        .with_buffer("pattern", Buffer::zeroed(ScalarType::U32, 8))
        .with_buffer("back", Buffer::zeroed(ScalarType::F32, 8))
}

fn read(memory: &Memory, name: &str, index: usize) -> Value {
    memory.buffer(name).unwrap().read(index as i128).unwrap()
}

#[test]
fn the_oracle_agrees_with_the_raw_bits_semantics_at_the_width_edges() {
    let target = Target::metal();
    let mut memory = inputs();
    run(&bits(&target), &mut memory).unwrap();
    for index in 0..8 {
        let (x, count) = (u64::from(WORDS[index]), i128::from(COUNTS[index]));
        let expect = |value: u64| Value::Int(i128::from(value));
        assert_eq!(
            read(&memory, "shl", index),
            expect(bits_shl(32, x, count).unwrap()),
            "{x:#x} << {count}"
        );
        assert_eq!(
            read(&memory, "shr", index),
            expect(bits_shr(32, x, count).unwrap()),
            "{x:#x} >> {count}"
        );
        assert_eq!(
            read(&memory, "not", index),
            expect(bits_not(32, x)),
            "!{x:#x}"
        );
        let next = u64::from(WORDS[(index + 1) % 8]);
        assert_eq!(
            read(&memory, "less", index),
            Value::Int(i128::from(bits_compare(32, x, next).is_lt())),
            "{x:#x} < {next:#x}"
        );
        assert_eq!(
            read(&memory, "pattern", index),
            expect(u64::from(FLOATS[index].to_bits())),
            "bits of {}",
            FLOATS[index]
        );
        match read(&memory, "back", index) {
            Value::F32(back) => assert_eq!(back.to_bits(), FLOATS[index].to_bits()),
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn a_shift_by_the_width_or_more_validates_on_every_gpu_target() {
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        radix_kir::validate(&bits(&target), &target)
            .unwrap_or_else(|e| panic!("{} bits KIR validates: {e:?}", target.id));
    }
}

/// Edge patterns for `b16 <-> f16` and `b16 <-> bf16`:
/// +0.0, -0.0, smallest subnormal, largest subnormal, 1.0, +inf, -inf, qNaN with payload.
const F16_PATTERNS: [u16; 8] = [
    0x0000, 0x8000, 0x0001, 0x83ff, 0x3c00, 0x7c00, 0xfc00, 0x7e42,
];
const BF16_PATTERNS: [u16; 8] = [
    0x0000, 0x8000, 0x0001, 0x807f, 0x3f80, 0x7f80, 0xff80, 0x7fc3,
];

fn u16_bytes(patterns: &[u16; 8]) -> Vec<u8> {
    patterns.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_u16_bits(memory: &Memory, name: &str) -> Vec<u16> {
    let bytes = memory.buffer(name).unwrap().bytes();
    bytes
        .chunks_exact(2)
        .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
        .collect()
}

fn read_f32_bits(memory: &Memory, name: &str) -> Vec<u32> {
    (0..8)
        .map(|i| match memory.buffer(name).unwrap().read(i).unwrap() {
            Value::F32(v) => v.to_bits(),
            other => panic!("expected f32, got {other:?}"),
        })
        .collect()
}

#[test]
fn b16_to_half_and_bf16_widen_to_f32_and_store_to_half_cells_across_targets() {
    use common::mir_kernel::{
        Body, CELLS, OUTPUT, Types, cell, cell_operand, lower_kernel_on, temp,
    };
    use radix_kir::semantics::{bf16_to_f32, half_to_f32};
    use radix_mir::{MirConversionFlavor, MirPlace, MirTempId};
    use radix_types::{BitsWidth, NumericWidth, Primitive, Type};

    for is_bf16 in [false, true] {
        let mut types = Types::new();
        let b16_ty = types.table.intern(Type::Bits(BitsWidth::B16));
        let half_ty = types.table.sized_numeric(
            Primitive::Float,
            if is_bf16 {
                NumericWidth::BF16
            } else {
                NumericWidth::F16
            },
        );
        let f32_ty = types
            .table
            .sized_numeric(Primitive::Float, NumericWidth::F32);
        let in_tensor = types.tensor(b16_ty);

        // Case 1: `(b16 ↦ f16|bf16) ↦ f32` into `tensor<f32>`.
        let make_widen_body = || {
            let mut widen_body = Body::new();
            for lane in 0..CELLS as i64 {
                let t_half = widen_body.temp(half_ty);
                widen_body.convert(
                    MirPlace::temp(MirTempId(t_half)),
                    cell_operand(common::mir_kernel::INPUT, lane),
                    b16_ty,
                    half_ty,
                    MirConversionFlavor::Runtime,
                    None,
                );
                widen_body.convert(
                    cell(OUTPUT, lane),
                    temp(t_half),
                    half_ty,
                    f32_ty,
                    MirConversionFlavor::Runtime,
                    None,
                );
            }
            widen_body
        };

        // Case 2: `out_half[[i]] ← b16 ↦ f16|bf16` directly into `tensor<f16|bf16>`.
        let make_store_body = || {
            let mut store_body = Body::new();
            for lane in 0..CELLS as i64 {
                let t_half = store_body.temp(half_ty);
                store_body.convert(
                    MirPlace::temp(MirTempId(t_half)),
                    cell_operand(common::mir_kernel::INPUT, lane),
                    b16_ty,
                    half_ty,
                    MirConversionFlavor::Runtime,
                    None,
                );
                store_body.copy(cell(OUTPUT, lane), half_ty, temp(t_half));
            }
            store_body
        };

        let patterns = if is_bf16 {
            &BF16_PATTERNS
        } else {
            &F16_PATTERNS
        };
        let half_scalar = if is_bf16 {
            ScalarType::Bf16
        } else {
            ScalarType::F16
        };

        for target in [
            Target::cranelift(),
            Target::metal(),
            Target::nvptx_sm80(),
            Target::amdgcn_gfx942(),
        ] {
            let widened = lower_kernel_on(
                &mut types,
                in_tensor,
                CELLS,
                b16_ty,
                f32_ty,
                make_widen_body(),
                &target,
            )
            .unwrap_or_else(|e| panic!("widen lower failed on {}: {e}", target.id));
            let stored = lower_kernel_on(
                &mut types,
                in_tensor,
                CELLS,
                b16_ty,
                half_ty,
                make_store_body(),
                &target,
            )
            .unwrap_or_else(|e| panic!("store lower failed on {}: {e}", target.id));

            match target.kind {
                radix_kir::TargetKind::Metal => {
                    radix_kir::validate(&widened, &target).expect("metal widen validates");
                    radix_kir::validate(&stored, &target).expect("metal store validates");
                }
                radix_kir::TargetKind::Nvptx => {
                    radix_kir::validate(&widened, &target).expect("nvptx widen validates");
                    radix_kir::validate(&stored, &target).expect("nvptx store validates");
                }
                radix_kir::TargetKind::Amdgcn(_) => {
                    radix_kir::validate(&widened, &target).expect("amdgcn widen validates");
                    radix_kir::validate(&stored, &target).expect("amdgcn store validates");
                }
                _ => {}
            }
        }

        let metal = Target::metal();
        let widened = lower_kernel_on(
            &mut types,
            in_tensor,
            CELLS,
            b16_ty,
            f32_ty,
            make_widen_body(),
            &metal,
        )
        .unwrap();
        let mut memory = Memory::new()
            .with_buffer(
                "b0",
                Buffer::from_bytes(ScalarType::U16, u16_bytes(patterns)),
            )
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, CELLS as usize));
        run(&widened, &mut memory).unwrap();
        let got_f32 = read_f32_bits(&memory, "b1");
        let want_f32: Vec<u32> = patterns
            .iter()
            .map(|&bits| {
                if is_bf16 {
                    bf16_to_f32(bits).to_bits()
                } else {
                    half_to_f32(bits).to_bits()
                }
            })
            .collect();
        assert_eq!(got_f32, want_f32, "is_bf16={is_bf16}");

        let stored = lower_kernel_on(
            &mut types,
            in_tensor,
            CELLS,
            b16_ty,
            half_ty,
            make_store_body(),
            &metal,
        )
        .unwrap();
        let mut memory = Memory::new()
            .with_buffer(
                "b0",
                Buffer::from_bytes(ScalarType::U16, u16_bytes(patterns)),
            )
            .with_buffer("b1", Buffer::zeroed(half_scalar, CELLS as usize));
        run(&stored, &mut memory).unwrap();
        assert_eq!(read_u16_bits(&memory, "b1"), patterns, "is_bf16={is_bf16}");
    }
}

#[test]
fn half_and_bf16_elements_and_f32_conversions_read_as_b16() {
    use common::mir_kernel::{
        Body, CELLS, OUTPUT, Types, cell, cell_operand, lower_kernel_on, temp,
    };
    use radix_kir::ir::Rounding;
    use radix_kir::semantics::{f32_to_bf16, f32_to_f16};
    use radix_mir::{MirConversionFlavor, MirPlace, MirTempId};
    use radix_types::{BitsWidth, NumericWidth, Primitive, Type};

    for is_bf16 in [false, true] {
        let mut types = Types::new();
        let b16_ty = types.table.intern(Type::Bits(BitsWidth::B16));
        let half_ty = types.table.sized_numeric(
            Primitive::Float,
            if is_bf16 {
                NumericWidth::BF16
            } else {
                NumericWidth::F16
            },
        );
        let f32_ty = types
            .table
            .sized_numeric(Primitive::Float, NumericWidth::F32);
        let half_tensor = types.tensor(half_ty);
        let f32_tensor = types.tensor(f32_ty);

        // Case 1: `in_half[[i]] ↦ b16` into `tensor<b16>`.
        let make_read_body = || {
            let mut read_body = Body::new();
            for lane in 0..CELLS as i64 {
                read_body.convert(
                    cell(OUTPUT, lane),
                    cell_operand(common::mir_kernel::INPUT, lane),
                    half_ty,
                    b16_ty,
                    MirConversionFlavor::Runtime,
                    None,
                );
            }
            read_body
        };

        // Case 2: `(in_f32[[i]] ↦ f16|bf16) ↦ b16` into `tensor<b16>`.
        let make_round_body = || {
            let mut round_body = Body::new();
            for lane in 0..CELLS as i64 {
                let t_half = round_body.temp(half_ty);
                round_body.convert(
                    MirPlace::temp(MirTempId(t_half)),
                    cell_operand(common::mir_kernel::INPUT, lane),
                    f32_ty,
                    half_ty,
                    MirConversionFlavor::Runtime,
                    None,
                );
                round_body.convert(
                    cell(OUTPUT, lane),
                    temp(t_half),
                    half_ty,
                    b16_ty,
                    MirConversionFlavor::Runtime,
                    None,
                );
            }
            round_body
        };

        let patterns = if is_bf16 {
            &BF16_PATTERNS
        } else {
            &F16_PATTERNS
        };
        let half_scalar = if is_bf16 {
            ScalarType::Bf16
        } else {
            ScalarType::F16
        };

        let metal = Target::metal();
        let from_cell = lower_kernel_on(
            &mut types,
            half_tensor,
            CELLS,
            half_ty,
            b16_ty,
            make_read_body(),
            &metal,
        )
        .unwrap();
        radix_kir::validate(&from_cell, &metal).expect("metal KIR validates");
        let nvptx = Target::nvptx_sm80();
        let from_cell_ptx = lower_kernel_on(
            &mut types,
            half_tensor,
            CELLS,
            half_ty,
            b16_ty,
            make_read_body(),
            &nvptx,
        )
        .unwrap();
        radix_kir::validate(&from_cell_ptx, &nvptx).expect("nvptx KIR validates");
        let amd = Target::amdgcn_gfx942();
        let from_cell_amd = lower_kernel_on(
            &mut types,
            half_tensor,
            CELLS,
            half_ty,
            b16_ty,
            make_read_body(),
            &amd,
        )
        .unwrap();
        radix_kir::validate(&from_cell_amd, &amd).expect("amdgcn KIR validates");

        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_bytes(half_scalar, u16_bytes(patterns)))
            .with_buffer("b1", Buffer::zeroed(ScalarType::U16, CELLS as usize));
        run(&from_cell, &mut memory).unwrap();
        assert_eq!(read_u16_bits(&memory, "b1"), patterns, "is_bf16={is_bf16}");

        let from_f32 = lower_kernel_on(
            &mut types,
            f32_tensor,
            CELLS,
            f32_ty,
            b16_ty,
            make_round_body(),
            &metal,
        )
        .unwrap();
        let f32_inputs: [f32; 8] = [
            0.0,
            -0.0,
            1.0e-7,
            -65504.0,
            1.0001,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_1234),
        ];
        let f32_bytes: Vec<u8> = f32_inputs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_bytes(ScalarType::F32, f32_bytes))
            .with_buffer("b1", Buffer::zeroed(ScalarType::U16, CELLS as usize));
        run(&from_f32, &mut memory).unwrap();
        let want: Vec<u16> = f32_inputs
            .iter()
            .map(|&x| {
                if is_bf16 {
                    f32_to_bf16(x, Rounding::NearestEven)
                } else {
                    f32_to_f16(x, Rounding::NearestEven)
                }
            })
            .collect();
        assert_eq!(read_u16_bits(&memory, "b1"), want, "is_bf16={is_bf16}");
    }
}

#[test]
fn half_and_bf16_arithmetic_remainder_and_sqrt_round_per_operation() {
    use common::mir_kernel::{
        Body, INPUT, OUTPUT, Types, cell, cell_operand, lower_kernel_on, temp,
    };
    use radix_kir::ir::Rounding;
    use radix_kir::semantics::{f32_to_bf16, f32_to_f16};
    use radix_mir::{MirBinOp, MirConversionFlavor, MirPlace, MirTempId, MirUnOp};
    use radix_types::{BitsWidth, NumericWidth, Primitive, Type};

    for is_bf16 in [false, true] {
        let mut types = Types::new();
        let b16_ty = types.table.intern(Type::Bits(BitsWidth::B16));
        let half_ty = types.table.sized_numeric(
            Primitive::Float,
            if is_bf16 {
                NumericWidth::BF16
            } else {
                NumericWidth::F16
            },
        );
        let half_tensor = types.tensor(half_ty);
        let half_scalar = if is_bf16 {
            ScalarType::Bf16
        } else {
            ScalarType::F16
        };

        // Lane 0: (a + b) + b — ties-to-even at ULP=1 keeps 1024 (f16) / 128 (bf16).
        // Lane 1: sqrt(a) - b — rounds sqrt(3) to half before subtracting 1.
        // Lane 2: (a + b) % c — rounds (a + b) to half before remainder.
        let mut body = Body::new();

        // Lane 0: input[0] = a (1024 / 128), input[1] = b (0.5)
        let t_c0 = body.temp(half_ty);
        body.binary(
            MirPlace::temp(MirTempId(t_c0)),
            half_ty,
            MirBinOp::Add,
            cell_operand(INPUT, 0),
            cell_operand(INPUT, 1),
        );
        let t_d0 = body.temp(half_ty);
        body.binary(
            MirPlace::temp(MirTempId(t_d0)),
            half_ty,
            MirBinOp::Add,
            temp(t_c0),
            cell_operand(INPUT, 1),
        );
        body.convert(
            cell(OUTPUT, 0),
            temp(t_d0),
            half_ty,
            b16_ty,
            MirConversionFlavor::Runtime,
            None,
        );

        // Lane 1: input[2] = 3.0, input[3] = 1.0
        let t_s1 = body.temp(half_ty);
        body.unary(
            MirPlace::temp(MirTempId(t_s1)),
            half_ty,
            MirUnOp::Sqrt,
            cell_operand(INPUT, 2),
        );
        let t_diff1 = body.temp(half_ty);
        body.binary(
            MirPlace::temp(MirTempId(t_diff1)),
            half_ty,
            MirBinOp::Sub,
            temp(t_s1),
            cell_operand(INPUT, 3),
        );
        body.convert(
            cell(OUTPUT, 1),
            temp(t_diff1),
            half_ty,
            b16_ty,
            MirConversionFlavor::Runtime,
            None,
        );

        // Lane 2: (input[0] + input[1]) % input[2] = (1024.0 + 0.5) % 3.0 -> 1024 % 3 = 1.0 (not 1.5)
        let t_sum2 = body.temp(half_ty);
        body.binary(
            MirPlace::temp(MirTempId(t_sum2)),
            half_ty,
            MirBinOp::Add,
            cell_operand(INPUT, 0),
            cell_operand(INPUT, 1),
        );
        let t_rem2 = body.temp(half_ty);
        body.binary(
            MirPlace::temp(MirTempId(t_rem2)),
            half_ty,
            MirBinOp::Mod,
            temp(t_sum2),
            cell_operand(INPUT, 2),
        );
        body.convert(
            cell(OUTPUT, 2),
            temp(t_rem2),
            half_ty,
            b16_ty,
            MirConversionFlavor::Runtime,
            None,
        );

        let inputs_f32: [f32; 8] = [
            if is_bf16 { 128.0 } else { 1024.0 },
            0.5,
            3.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let input_bits: [u16; 8] = inputs_f32.map(|x| {
            if is_bf16 {
                f32_to_bf16(x, Rounding::NearestEven)
            } else {
                f32_to_f16(x, Rounding::NearestEven)
            }
        });

        let metal = Target::metal();
        let program =
            lower_kernel_on(&mut types, half_tensor, 8, half_ty, b16_ty, body, &metal).unwrap();
        radix_kir::validate(&program, &metal).expect("metal KIR validates");

        let mut memory = Memory::new()
            .with_buffer(
                "b0",
                Buffer::from_bytes(half_scalar, u16_bytes(&input_bits)),
            )
            .with_buffer("b1", Buffer::zeroed(ScalarType::U16, 8));
        run(&program, &mut memory).unwrap();
        let got = read_u16_bits(&memory, "b1");
        if is_bf16 {
            assert_eq!(got[0], 0x4300, "bf16 (128+0.5)+0.5");
            assert_eq!(got[2], 0x4000, "bf16 (128+0.5)%3 = 2.0");
        } else {
            assert_eq!(got[0], 0x6400, "f16 (1024+0.5)+0.5");
            assert_eq!(got[1], 0x39dc, "f16 sqrt(3)-1");
            assert_eq!(got[2], 0x3c00, "f16 (1024+0.5)%3 = 1.0");
        }
    }
}

#[test]
fn packed_bits_tensor_read_lowers_with_uint_carrier_for_bitnot_and_bitcasts() {
    use common::mir_kernel::{
        Body, CELLS, INPUT, OUTPUT, Types, cell, cell_operand, lower_kernel_on, temp,
    };
    use radix_kir::ir::{ArithOp, Constant, Expr, Stmt};
    use radix_mir::{MirBinOp, MirConversionFlavor, MirPlace, MirTempId, MirUnOp};
    use radix_types::{BitsWidth, NumericWidth, Primitive, Type};

    let mut types = Types::new();
    let bits4_ty = types.table.intern(Type::Bits(BitsWidth::Width(4)));
    let u4_ty = types
        .table
        .sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(4));
    let i4_ty = types
        .table
        .sized_numeric(Primitive::Int, NumericWidth::SignedBits(4));
    let u8_ty = types.table.sized_numeric(Primitive::Int, NumericWidth::U8);
    let i32_ty = types.table.sized_numeric(Primitive::Int, NumericWidth::I32);
    let bits4_tensor = types.tensor(bits4_ty);

    // Kernel 1: read `bits[4]` from packed tensor, apply `∼` and `⊻`, convert `↦ u4` -> `u8`.
    let mut body_u = Body::new();
    for lane in 0..CELLS as i64 {
        let t_not = body_u.temp(bits4_ty);
        body_u.unary(
            MirPlace::temp(MirTempId(t_not)),
            bits4_ty,
            MirUnOp::BitNot,
            cell_operand(INPUT, lane),
        );
        let t_xor = body_u.temp(bits4_ty);
        body_u.binary(
            MirPlace::temp(MirTempId(t_xor)),
            bits4_ty,
            MirBinOp::BitXor,
            temp(t_not),
            cell_operand(INPUT, lane),
        );
        let t_u4 = body_u.temp(u4_ty);
        body_u.convert(
            MirPlace::temp(MirTempId(t_u4)),
            temp(t_not),
            bits4_ty,
            u4_ty,
            MirConversionFlavor::Runtime,
            None,
        );
        body_u.copy(cell(OUTPUT, lane), u8_ty, temp(t_u4));
    }

    let metal = Target::metal();
    let program_u = lower_kernel_on(
        &mut types,
        bits4_tensor,
        CELLS,
        bits4_ty,
        u8_ty,
        body_u,
        &metal,
    )
    .expect("packed tensor<bits[4]> BitNot + u4 lowers");
    radix_kir::validate(&program_u, &metal).expect("metal KIR validates");

    // Verify `∼` emitted a 4-bit `BitXor` with mask 0xf (not signed `-1 - x`).
    fn has_u64_bitxor_mask(expr: &Expr, mask: i128) -> bool {
        match expr {
            Expr::Arith(ArithOp::BitXor, lhs, rhs) => {
                matches!(
                    rhs.as_ref(),
                    Expr::Const(Constant::Int {
                        ty: ScalarType::U64,
                        value
                    }) if *value == mask
                ) || has_u64_bitxor_mask(lhs, mask)
                    || has_u64_bitxor_mask(rhs, mask)
            }
            Expr::Arith(_, a, b) | Expr::Compare(_, a, b) => {
                has_u64_bitxor_mask(a, mask) || has_u64_bitxor_mask(b, mask)
            }
            Expr::Unary(_, e) | Expr::Convert { value: e, .. } | Expr::Bitcast { value: e, .. } => {
                has_u64_bitxor_mask(e, mask)
            }
            _ => false,
        }
    }
    fn stmts_have_bitxor_mask(stmts: &[Stmt], mask: i128) -> bool {
        stmts.iter().any(|stmt| match stmt {
            Stmt::Let { value, .. } | Stmt::Assign { value, .. } | Stmt::Store { value, .. } => {
                has_u64_bitxor_mask(value, mask)
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                stmts_have_bitxor_mask(then_block, mask) || stmts_have_bitxor_mask(else_block, mask)
            }
            Stmt::For { body, .. } => stmts_have_bitxor_mask(body, mask),
            _ => false,
        })
    }
    let kernel_u = program_u.stages[0].kernel().expect("kernel stage");
    assert!(
        stmts_have_bitxor_mask(&kernel_u.body, 0xf),
        "packed bits[4] BitNot must emit U64 BitXor with mask 0xf"
    );

    // Pack 8 nibbles [0x0, 0x5, 0xa, 0xf, 0x1, 0x2, 0x8, 0x7] into one little-endian u32 word.
    let nibbles: [u8; 8] = [0x0, 0x5, 0xa, 0xf, 0x1, 0x2, 0x8, 0x7];
    let packed_word: u32 = nibbles
        .iter()
        .enumerate()
        .fold(0u32, |acc, (i, &n)| acc | (u32::from(n) << (i * 4)));
    let mut memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_bytes(ScalarType::U32, packed_word.to_le_bytes().to_vec()),
        )
        .with_buffer("b1", Buffer::zeroed(ScalarType::U8, CELLS as usize));
    run(&program_u, &mut memory).expect("oracle run u4");
    let got_u8: Vec<u8> = memory.buffer("b1").unwrap().bytes().to_vec();
    let want_u8: Vec<u8> = nibbles.iter().map(|&n| (!n) & 0xf).collect();
    assert_eq!(got_u8, want_u8, "packed bits[4] BitNot -> u4");

    // Kernel 2: read `bits[4]` from packed tensor, apply `∼`, bitcast `↦ i4` -> `i32`.
    let mut body_s = Body::new();
    for lane in 0..CELLS as i64 {
        let t_not = body_s.temp(bits4_ty);
        body_s.unary(
            MirPlace::temp(MirTempId(t_not)),
            bits4_ty,
            MirUnOp::BitNot,
            cell_operand(INPUT, lane),
        );
        let t_i4 = body_s.temp(i4_ty);
        body_s.convert(
            MirPlace::temp(MirTempId(t_i4)),
            temp(t_not),
            bits4_ty,
            i4_ty,
            MirConversionFlavor::Runtime,
            None,
        );
        body_s.copy(cell(OUTPUT, lane), i32_ty, temp(t_i4));
    }
    let program_s = lower_kernel_on(
        &mut types,
        bits4_tensor,
        CELLS,
        bits4_ty,
        i32_ty,
        body_s,
        &metal,
    )
    .expect("packed tensor<bits[4]> BitNot + i4 lowers");
    let mut memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_bytes(ScalarType::U32, packed_word.to_le_bytes().to_vec()),
        )
        .with_buffer("b1", Buffer::zeroed(ScalarType::I32, CELLS as usize));
    run(&program_s, &mut memory).expect("oracle run i4");
    let got_i32: Vec<i32> = memory
        .buffer("b1")
        .unwrap()
        .bytes()
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let want_i32: Vec<i32> = nibbles
        .iter()
        .map(|&n| {
            let flipped = i32::from((!n) & 0xf);
            if flipped >= 8 { flipped - 16 } else { flipped }
        })
        .collect();
    assert_eq!(got_i32, want_i32, "packed bits[4] BitNot -> i4");
}
