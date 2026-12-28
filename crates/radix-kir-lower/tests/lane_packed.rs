//! The bit-packed read of a read-only `tensor<uK|iK>` parameter in a user lane
//! kernel (prior work Phase 2, wave 2), as the lowering writes it.
//!
//! The parameter is one `u32` word buffer whose rows are padded to whole
//! words (the prior work `DenseStorage::PackedWords` layout). Every read decodes
//! in ordinary integer KIR from that one place, so the tests check:
//!
//! * the **structure** of the three width regimes — the divisor widths
//!   `u1`/`u4`/`i4` emit no straddle branch at all, the other widths up to 32
//!   emit one guarded second load, and the wider ones load the second word
//!   unconditionally with a guarded third load once `K >= 34`;
//! * the **values**, against a bit-by-bit packing oracle, for every width the
//!   issue names (`u1`, `i2`, `u4`, `i4`, `u6`, `i7`, `u12`, `i24`, `u33`,
//!   `u34`, `i48`, `u63`, `i63`) over rank-one, rank-two literal and
//!   `size`-shaped (run-time extent) tensors, including rows that pad
//!   (`[1,3]` of `u12` reads the row's padding word) and rows that would read
//!   the next row without the guard (`[2,5]` of `u6` has one word per row);
//! * that the **emitted text** validates: Metal prints (its own legalization
//!   included), NVPTX and AMDGCN print, and the Cranelift printer JIT-compiles
//!   the stage (`compile_lane_stage`);
//! * the **admission law**: a width above 32 bits lowers on the 64-bit-capable
//!   rows and is refused by name on the 32-bit-only WGSL row, a width up to 32
//!   lowers on WGSL too (its printer's own shift refusal stays the printer's),
//!   `mut tensor<uK|iK>` is refused, and a scalar `uK` parameter is declared
//!   at its next native width.

#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::{
    Body, CELLS, INPUT, OUTPUT, Types, cell, cell_operand, lower_kernel_on, lower_kernel_on_tier,
};
use radix_kir::capability::Feature;
use radix_kir::ir::Place;
use radix_kir::param::{Access, Param};
use radix_kir::types::{ElemType, Type as KirType};
use radix_kir::{Determinism, Expr, KernelTier, Program, ScalarType, Stmt, Target};
use radix_kir_oracle::{Buffer, Memory, Value, run};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirKernelDispatchSize,
    MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole,
    MirKernelSignature, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase,
    MirProjection, MirTerminator, MirTerminatorKind, MirType, MirValidationContext,
    MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeId};

/// Every width the issue names, as `(bits, signed)`.
const WIDTHS: [(u8, bool); 13] = [
    (1, false),
    (2, true),
    (4, false),
    (4, true),
    (6, false),
    (7, true),
    (12, false),
    (24, true),
    (33, false),
    (34, false),
    (48, true),
    (63, false),
    (63, true),
];

fn sized_type(types: &mut Types, bits: u8, signed: bool) -> TypeId {
    types.table.sized_numeric(
        Primitive::Int,
        if signed {
            NumericWidth::SignedBits(u16::from(bits))
        } else {
            NumericWidth::UnsignedBits(u16::from(bits))
        },
    )
}

fn tensor_of(types: &mut Types, element: TypeId, dims: Vec<IndexExpr>) -> TypeId {
    let shape = match dims.len() {
        1 => types.table.intern_index(dims[0].clone()),
        _ => {
            let ids: Vec<_> = dims
                .iter()
                .map(|dim| types.table.intern_index(dim.clone()))
                .collect();
            types.table.intern_index(IndexExpr::Tuple(ids))
        }
    };
    types.table.tensor_with_shape(element, shape)
}

fn lit(n: u64) -> IndexExpr {
    IndexExpr::Literal(n)
}

fn size_param(types: &mut Types, name: &str) -> IndexExpr {
    IndexExpr::Param(types.interner.intern(name))
}

/// The independent packing oracle: the same bit-by-bit assembly the prior work
/// `packed_words_test` oracle states (LSB-first, rows padded to words).
fn pack_words(bits: u8, dims: &[u64], values: &[i64]) -> Vec<u32> {
    let inner = *dims.last().expect("rank >= 1");
    let row_words = (inner * u64::from(bits) + 31) / 32;
    let outer = dims.iter().product::<u64>() / inner.max(1);
    let mut image = vec![false; (row_words * outer * 32) as usize];
    for (index, value) in values.iter().enumerate() {
        let row = (index as u64 / inner.max(1)) as usize;
        let col = (index as u64 % inner.max(1)) as usize;
        let start = row * row_words as usize * 32 + col * usize::from(bits);
        #[expect(clippy::cast_sign_loss, reason = "the low K bits are the encoding")]
        let raw = (*value as u64) & ((1_u64 << bits) - 1);
        for k in 0..usize::from(bits) {
            image[start + k] = (raw >> k) & 1 == 1;
        }
    }
    image
        .chunks(32)
        .map(|chunk| {
            chunk
                .iter()
                .enumerate()
                .fold(0_u32, |word, (bit, set)| word | u32::from(*set) << bit)
        })
        .collect()
}

/// Deterministic in-range values including both extremes and `-1`.
fn sample_values(bits: u8, signed: bool, count: usize) -> Vec<i64> {
    let (min, max) = if signed {
        (
            i64::try_from(-(1_i128 << (bits - 1))).unwrap(),
            i64::try_from((1_i128 << (bits - 1)) - 1).unwrap(),
        )
    } else {
        (0, i64::try_from((1_u128 << bits) - 1).unwrap())
    };
    (0..count)
        .map(|index| {
            let value = match index % 5 {
                0 => min,
                1 => max,
                2 if signed => -1,
                _ => (i64::try_from(index).unwrap() * 7 + 3) % 1000,
            };
            value.max(min).min(max)
        })
        .collect()
}

/// The value a read of the element must produce (sign-extended when signed).
fn expected(value: i64, bits: u8, signed: bool) -> i128 {
    let mask = (1_i128 << bits) - 1;
    if signed {
        let half = 1_i128 << (bits - 1);
        ((i128::from(value) & mask) ^ half) - half
    } else {
        i128::from(value) & mask
    }
}

/// `out[i] = in[i]` for the first `reads` elements: a straight-line body of
/// literal-index reads at every flat position.
fn copy_body(out_elem: TypeId, reads: usize) -> Body {
    let mut body = Body::new();
    for index in 0..reads {
        body.copy(
            cell(OUTPUT, index as i64),
            out_elem,
            cell_operand(INPUT, index as i64),
        );
    }
    body
}

/// `out[1] = in[t]` with `t = out[0] & 7` at run time: the decode's shape
/// (its straddle branches, its stride arithmetic) survives the simplifier's
/// constant folding, which a literal index would fold away, and the masked
/// index carries the provable `[0, 8)` range a real kernel's lane coordinate
/// has (the capability analysis then proves the decode's arithmetic fits the
/// signed carrier).
fn runtime_index_body(out_elem: TypeId) -> Body {
    let mut body = Body::new();
    let t = body.local(out_elem);
    body.copy(
        radix_mir::MirPlace::local(MirLocalId(t)),
        out_elem,
        cell_operand(OUTPUT, 0),
    );
    body.binary(
        radix_mir::MirPlace::local(MirLocalId(t)),
        out_elem,
        MirBinOp::BitAnd,
        MirOperand::Place(radix_mir::MirPlace::local(MirLocalId(t))),
        MirOperand::Constant(MirConstant::Int(7)),
    );
    body.copy(
        cell(OUTPUT, 1),
        out_elem,
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(INPUT)),
            projections: vec![MirProjection::Index(MirOperand::Place(
                radix_mir::MirPlace::local(MirLocalId(t)),
            ))],
        }),
    );
    body
}

/// Lower `out[i] = in[i]` over the packed `in_tensor` and run it on the
/// oracle; every read cell must decode to its packed value.
fn decode_matches(
    types: &mut Types,
    bits: u8,
    signed: bool,
    dims: &[u64],
    runtime_shaped: bool,
    target: &Target,
) {
    let element = sized_type(types, bits, signed);
    let dims_index: Vec<IndexExpr> = if runtime_shaped {
        (0..dims.len())
            .map(|axis| size_param(types, &format!("d{axis}")))
            .collect()
    } else {
        dims.iter().map(|dim| lit(*dim)).collect()
    };
    let in_tensor = tensor_of(types, element, dims_index);
    let out_elem = types.int();
    let total: u64 = dims.iter().product();
    let reads = total.min(CELLS) as usize;
    let values = sample_values(bits, signed, total as usize);
    let words = pack_words(bits, dims, &values);
    let count = if runtime_shaped {
        radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT
    } else {
        total
    };
    let program = lower_kernel_on_tier(
        types,
        in_tensor,
        count,
        element,
        out_elem,
        copy_body(out_elem, reads),
        target,
        KernelTier::Default,
    )
    .unwrap_or_else(|error| panic!("u{bits} dims {dims:?} does not lower: {error:?}"));
    // Run on the oracle: the input bound as its packed words.
    let mut memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_bytes(
                ScalarType::U32,
                words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            ),
        )
        .with_buffer("b1", Buffer::zeroed(ScalarType::I64, CELLS as usize));
    if runtime_shaped {
        for (axis, dim) in dims.iter().enumerate() {
            memory = memory.with_extent("b0", u8::try_from(axis).unwrap(), *dim);
        }
    }
    let execution = run(&program, &mut memory)
        .unwrap_or_else(|error| panic!("oracle run u{bits} dims {dims:?}: {error:?}"));
    assert!(
        execution.fault.is_none(),
        "u{bits} dims {dims:?} faulted: {:?}",
        execution.fault
    );
    let out = memory.buffer("b1").unwrap();
    for index in 0..reads {
        assert_eq!(
            out.read(index as i128).unwrap(),
            Value::Int(expected(values[index], bits, signed)),
            "u{bits} dims {dims:?} runtime={runtime_shaped} element {index}"
        );
    }
}

#[test]
fn every_named_width_decodes_across_shapes_and_runtime_extents() {
    let mut types = Types::new();
    for (bits, signed) in WIDTHS {
        // Rank one, static extent.
        decode_matches(&mut types, bits, signed, &[8], false, &Target::cranelift());
        // Rank two, static extents: two words per row (straddling rows).
        decode_matches(
            &mut types,
            bits,
            signed,
            &[2, 7],
            false,
            &Target::cranelift(),
        );
        // The three-word straddle: `K = 63` at column 1 starts at bit 63.
        decode_matches(&mut types, 63, signed, &[1, 2], false, &Target::cranelift());
        // Run-time shaped: the inner extent is the buffer's extent parameter.
        decode_matches(&mut types, bits, signed, &[8], true, &Target::cranelift());
        decode_matches(
            &mut types,
            bits,
            signed,
            &[2, 4],
            true,
            &Target::cranelift(),
        );
    }
    // Rows of one word (`[2,5]` of `u6`: an unguarded second load would read
    // the next row's word) and a straddle into the row's padding word
    // (`[1,3]` of `u12`).
    decode_matches(&mut types, 6, false, &[2, 5], false, &Target::cranelift());
    decode_matches(&mut types, 12, false, &[1, 3], false, &Target::cranelift());
}

#[test]
fn every_regime_also_lowers_and_decodes_for_a_gpu_target() {
    // The GPU body writes its own bounds checks over the same decode; one
    // width per regime is enough to prove the route.
    let mut types = Types::new();
    for (bits, signed) in [(4_u8, false), (7_u8, true), (34_u8, false), (63_u8, true)] {
        decode_matches(&mut types, bits, signed, &[8], false, &Target::metal());
        decode_matches(&mut types, bits, signed, &[2, 7], false, &Target::metal());
    }
}

/// Every statement of a body, in order, nested blocks included.
fn statements(block: &[Stmt]) -> Vec<Stmt> {
    let mut out = Vec::new();
    fn walk(block: &[Stmt], out: &mut Vec<Stmt>) {
        for stmt in block {
            out.push(stmt.clone());
            match stmt {
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    walk(then_block, out);
                    walk(else_block, out);
                }
                Stmt::For { body, .. } | Stmt::Loop { body } => walk(body, out),
                _ => {}
            }
        }
    }
    walk(block, &mut out);
    out
}

/// The buffer loads of `expr` and everything below it.
fn loads_of(expr: &Expr) -> Vec<&Place> {
    let mut out = Vec::new();
    fn walk<'a>(expr: &'a Expr, out: &mut Vec<&'a Place>) {
        match expr {
            Expr::Load { from, .. } | Expr::PackedLoad { from, .. } => out.push(from),
            _ => {}
        }
        for child in expr.children() {
            walk(child, out);
        }
    }
    walk(expr, &mut out);
    out
}

/// The decode shape of the single-lane kernel of `program`: how many branches
/// guard a straddle load of `b0`, how many are bounds checks, and how many
/// loads of `b0` the body makes in total.
fn decode_shape(program: &Program) -> (usize, usize, usize) {
    let kernel = program.stages[0].kernel().expect("a kernel stage");
    let stmts = statements(&kernel.body);
    let loads_of_b0 = |value: &Expr| {
        loads_of(value)
            .iter()
            .filter(|place| matches!(place, Place::Buffer { param, .. } if param == "b0"))
            .count()
    };
    let mut straddle = 0;
    let mut bounds = 0;
    let mut loads = 0;
    for stmt in &stmts {
        match stmt {
            Stmt::If { then_block, .. } => {
                if matches!(then_block.as_slice(), [Stmt::Fault(record)] if record.code == radix_kir::FAULT_FATAL_BOUNDS)
                {
                    bounds += 1;
                } else if statements(then_block).iter().any(|stmt| {
                    let value = match stmt {
                        Stmt::Let { value, .. } | Stmt::Assign { value, .. } => value,
                        Stmt::Store { value, .. } => value,
                        _ => return false,
                    };
                    loads_of_b0(value) > 0
                }) {
                    straddle += 1;
                }
            }
            Stmt::Let { value, .. } | Stmt::Assign { value, .. } => loads += loads_of_b0(value),
            Stmt::Store { value, .. } => loads += loads_of_b0(value),
            _ => {}
        }
    }
    (straddle, bounds, loads)
}

fn lower_copy(types: &mut Types, bits: u8, signed: bool, target: &Target) -> Program {
    let element = sized_type(types, bits, signed);
    let in_tensor = tensor_of(types, element, vec![lit(8)]);
    let out_elem = types.int();
    lower_kernel_on(
        types,
        in_tensor,
        8,
        element,
        out_elem,
        copy_body(out_elem, 8),
        target,
    )
    .unwrap_or_else(|error| panic!("u{bits} does not lower: {error:?}"))
}

/// Lower `out[1] = in[t]` (a run-time index) over a packed `[8]` tensor.
fn lower_runtime(types: &mut Types, bits: u8, signed: bool, target: &Target) -> Program {
    let element = sized_type(types, bits, signed);
    let in_tensor = tensor_of(types, element, vec![lit(8)]);
    let out_elem = types.int();
    lower_kernel_on(
        types,
        in_tensor,
        8,
        element,
        out_elem,
        runtime_index_body(out_elem),
        target,
    )
    .unwrap_or_else(|error| panic!("u{bits} does not lower: {error:?}"))
}

fn assert_param_is_word_buffer(program: &Program) {
    let kernel = program.stages[0].kernel().unwrap();
    assert!(
        kernel.params.iter().any(|param| matches!(
            param,
            Param::Buffer {
                name,
                elem: ElemType::Value(KirType::Scalar(ScalarType::U32)),
                access: Access::Read,
                ..
            } if name == "b0"
        )),
        "the packed parameter is the read-only u32 word buffer: {:?}",
        kernel.params
    );
}

/// The zero-branch, one-load decode of the divisor widths: a run-time index
/// keeps the decode's own shape (the bounds checks of the index remain).
#[test]
fn divisor_widths_elide_the_straddle_branch_whole() {
    let mut types = Types::new();
    for (bits, signed) in [(1_u8, false), (4_u8, false), (4_u8, true)] {
        let program = lower_runtime(&mut types, bits, signed, &Target::metal());
        let (straddle, bounds, loads) = decode_shape(&program);
        assert_eq!(straddle, 0, "u{bits}: no straddle branch");
        assert_eq!(loads, 1, "u{bits}: exactly one word load");
        assert_eq!(bounds, 2, "u{bits}: the index keeps its bounds checks");
        assert_param_is_word_buffer(&program);
    }
}

/// The guarded second load of the non-divisor widths up to 32.
#[test]
fn other_widths_to_32_guard_one_second_load() {
    let mut types = Types::new();
    for (bits, signed) in [(6_u8, false), (7_u8, true), (12_u8, false), (24_u8, true)] {
        let program = lower_runtime(&mut types, bits, signed, &Target::metal());
        let (straddle, bounds, loads) = decode_shape(&program);
        assert_eq!(bounds, 2, "u{bits}: the index keeps its bounds checks");
        assert_eq!(
            straddle, 1,
            "u{bits}: exactly one straddle branch, guarding the second load"
        );
        assert_eq!(loads, 2, "u{bits}: the base load and the guarded second");
        // The guard is the straddle fact `shift + K > 32`.
        let kernel = program.stages[0].kernel().unwrap();
        let guards: Vec<String> = statements(&kernel.body)
            .into_iter()
            .filter_map(|stmt| match stmt {
                Stmt::If { cond, .. } => Some(format!("{cond:?}")),
                _ => None,
            })
            .filter(|cond| cond.contains("value: 32"))
            .collect();
        assert_eq!(guards.len(), 1, "u{bits}: one comparison against 32");
        assert!(
            guards[0].contains("Gt"),
            "u{bits}: the guard compares past 32"
        );
        assert_param_is_word_buffer(&program);
    }
}

/// The unconditional second word and the guarded third of the wide widths.
#[test]
fn widths_past_32_load_the_second_word_unconditionally() {
    let mut types = Types::new();
    for (bits, signed) in [(33_u8, false), (34_u8, false), (48_u8, true), (63_u8, true)] {
        let program = lower_runtime(&mut types, bits, signed, &Target::metal());
        let (straddle, bounds, loads) = decode_shape(&program);
        assert_eq!(bounds, 2, "u{bits}: the index keeps its bounds checks");
        let third = if bits >= 34 { 1 } else { 0 };
        assert_eq!(
            straddle, third,
            "u{bits}: exactly the third-word branch (K >= 34 only)"
        );
        // The base load, the unconditional second, and (K >= 34) the guarded
        // third.
        let expected_loads = if bits >= 34 { 3 } else { 2 };
        assert_eq!(
            loads, expected_loads,
            "u{bits}: the second word is unconditional"
        );
        assert_param_is_word_buffer(&program);
    }
}

/// A run-time shaped packed tensor declares its inner axis and computes the
/// row stride from it.
#[test]
fn a_runtime_shaped_row_stride_is_computed_from_the_extent() {
    let mut types = Types::new();
    let element = sized_type(&mut types, 6, false);
    let n = size_param(&mut types, "n");
    let in_tensor = tensor_of(&mut types, element, vec![n]);
    let out_elem = types.int();
    let program = lower_kernel_on(
        &mut types,
        in_tensor,
        radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT,
        element,
        out_elem,
        runtime_index_body(out_elem),
        &Target::cranelift(),
    )
    .unwrap_or_else(|error| panic!("a size-shaped packed tensor does not lower: {error:?}"));
    let kernel = program.stages[0].kernel().unwrap();
    assert!(
        kernel
            .params
            .iter()
            .any(|param| matches!(param, Param::Extent { buffer, axis: 0 } if buffer == "b0")),
        "the inner axis is declared: {:?}",
        kernel.params
    );
    // The row stride `(inner * K + 31) / 32` reads the extent, and the row
    // split divides and takes the remainder by it.
    let body = format!("{:?}", kernel.body);
    assert!(body.contains("ExtentOf"), "the decode reads the extent");
    for needle in ["value: 31", "Div", "value: 6"] {
        assert!(body.contains(needle), "the stride names {needle}");
    }
}

/// The emitted text validates on every printer that takes the decode's ops.
#[test]
fn the_decode_prints_on_metal_ptx_amdgcn_and_jits_on_clif() {
    let mut types = Types::new();
    for (bits, signed) in [(4_u8, false), (6_u8, false), (34_u8, false), (63_u8, true)] {
        let metal = Target::metal();
        let program = lower_copy(&mut types, bits, signed, &metal);
        radix_kir::validate(&program, &metal)
            .unwrap_or_else(|error| panic!("{} validates u{bits}: {error:?}", metal.id));
        let nvptx = Target::nvptx_sm80();
        let program = lower_copy(&mut types, bits, signed, &nvptx);
        radix_kir::validate(&program, &nvptx)
            .unwrap_or_else(|error| panic!("{} validates u{bits}: {error:?}", nvptx.id));
        let amdgcn = Target::amdgcn_gfx942();
        let program = lower_copy(&mut types, bits, signed, &amdgcn);
        radix_kir::validate(&program, &amdgcn)
            .unwrap_or_else(|error| panic!("{} validates u{bits}: {error:?}", amdgcn.id));
        let program = lower_copy(&mut types, bits, signed, &Target::cranelift());
        radix_kir_clif::kir::compile_lane_stage(&program, &Target::cranelift(), 0)
            .unwrap_or_else(|error| panic!("clif jits u{bits}: {error}"));
    }
}

/// A width above 32 needs a 64-bit-capable target; WGSL refuses by name.
#[test]
fn a_width_past_32_is_refused_by_name_on_the_32_bit_only_target() {
    let mut types = Types::new();
    let element = sized_type(&mut types, 33, false);
    let in_tensor = tensor_of(&mut types, element, vec![lit(8)]);
    let out_elem = types.sized(NumericWidth::I32);
    let error = lower_kernel_on(
        &mut types,
        in_tensor,
        8,
        element,
        out_elem,
        copy_body(out_elem, 8),
        &Target::wgsl(),
    )
    .expect_err("u33 is refused on wgsl");
    let text = error.to_string();
    assert!(text.contains("u33"), "the refusal names the width: {text}");
    assert!(
        text.contains("wgsl"),
        "the refusal names the target: {text}"
    );

    // Up to 32 the lowering admits the element on WGSL too (into a 32-bit output).
    let wgsl = Target::wgsl();
    let elem6 = sized_type(&mut types, 6, false);
    let in6 = tensor_of(&mut types, elem6, vec![lit(8)]);
    let program = lower_kernel_on(
        &mut types,
        in6,
        8,
        elem6,
        out_elem,
        copy_body(out_elem, 8),
        &wgsl,
    )
    .unwrap_or_else(|error| panic!("u6 on wgsl does not lower: {error:?}"));
    radix_kir::validate(&program, &wgsl).expect("wgsl 6-bit packed copy validates");

    // The 64-bit-capable rows take the wide widths.
    for target in [
        Target::cranelift(),
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        lower_copy(&mut types, 48, true, &target);
    }
}

/// A `mut` packed tensor parameter is refused, as the semantic gate refuses
/// it upstream; the lowering is the fail-closed backstop.
#[test]
fn a_mut_packed_tensor_parameter_is_refused() {
    let mut types = Types::new();
    let element = sized_type(&mut types, 6, false);
    let in_tensor = tensor_of(&mut types, element, vec![lit(8)]);
    let out_elem = types.int();
    let out_tensor = tensor_of(&mut types, out_elem, vec![lit(8)]);
    let mir = |ty| MirType::semantic(ty);
    let param = |local, ty| MirParam {
        local: MirLocalId(local),
        name: None,
        ty: mir(ty),
        mode: MirParamMode::Owned,
        span: Default::default(),
    };
    // A store into the packed parameter: `in[0] = 1`.
    let mut body = Body::new();
    body.copy(
        cell(INPUT, 0),
        element,
        MirOperand::Constant(MirConstant::Int(1)),
    );
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(INPUT, in_tensor), param(OUTPUT, out_tensor)],
        locals: body.locals.clone(),
        temps: body.temps.clone(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: body.statements.clone(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Default::default(),
            },
            span: Default::default(),
        }],
        return_ty: mir(types.table.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Default::default(),
    };
    let resource = |binding, role, access, local, element_ty, count| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: mir(element_ty),
        element_count: count,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: function.id,
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Write,
            INPUT,
            element,
            8,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            OUTPUT,
            out_elem,
            8,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let mut context = MirValidationContext::new(&types.table);
    context.interner = radix_mir::MirInterner::Borrowed(&types.interner);
    let kernel = radix_kir_lower::lane::LaneKernel {
        name: "mut_packed",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let error = radix_kir_lower::lane::lower_single_lane_kernel(
        &kernel,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::default(),
    )
    .expect_err("a mut packed tensor is refused");
    let text = error.to_string();
    assert!(
        text.contains("mut bit-packed tensor"),
        "the refusal names the mut packed tensor: {text}"
    );
}

/// A scalar `uK` parameter is declared at its next native KIR width and its
/// value flows through the exact carrier.
#[test]
fn a_scalar_non_native_parameter_takes_its_next_native_width() {
    let mut types = Types::new();
    let element = sized_type(&mut types, 6, false);
    let in_tensor = tensor_of(&mut types, element, vec![lit(8)]);
    let out_elem = types.int();
    let out_tensor = tensor_of(&mut types, out_elem, vec![lit(8)]);
    let mir = |ty| MirType::semantic(ty);
    let param = |local, ty| MirParam {
        local: MirLocalId(local),
        name: None,
        ty: mir(ty),
        mode: MirParamMode::Owned,
        span: Default::default(),
    };
    // `out[0] = in[0] + s`.
    let mut body = Body::new();
    body.binary(
        cell(OUTPUT, 0),
        out_elem,
        MirBinOp::Add,
        cell_operand(INPUT, 0),
        MirOperand::Place(MirPlace::local(MirLocalId(2))),
    );
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            param(INPUT, in_tensor),
            param(OUTPUT, out_tensor),
            param(2, element),
        ],
        locals: body.locals.clone(),
        temps: body.temps.clone(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: body.statements.clone(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Default::default(),
            },
            span: Default::default(),
        }],
        return_ty: mir(types.table.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Default::default(),
    };
    let resource = |binding, role, access, local, element_ty, count| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: mir(element_ty),
        element_count: count,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: function.id,
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            INPUT,
            element,
            8,
        ),
        extra_inputs: vec![resource(
            1,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            2,
            element,
            1,
        )],
        output: resource(
            2,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            OUTPUT,
            out_elem,
            8,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let mut context = MirValidationContext::new(&types.table);
    context.interner = radix_mir::MirInterner::Borrowed(&types.interner);
    let kernel = radix_kir_lower::lane::LaneKernel {
        name: "scalar_packed_add",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let program = radix_kir_lower::lane::lower_single_lane_kernel(
        &kernel,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::default(),
    )
    .expect("the scalar-parameter kernel lowers");
    let kir_kernel = program.stages[0].kernel().unwrap();
    assert!(
        kir_kernel.params.iter().any(|param| matches!(
            param,
            Param::Scalar {
                name,
                ty: KirType::Scalar(ScalarType::U8),
            } if name == "b1"
        )),
        "the u6 scalar is a u8 parameter: {:?}",
        kir_kernel.params
    );
    // The oracle: element 3 of the packed row plus the scalar 42.
    let values: Vec<i64> = (0..8)
        .map(|index| i64::try_from(index).unwrap() * 7 + 3)
        .collect();
    let words = pack_words(6, &[8], &values);
    let mut memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_bytes(
                ScalarType::U32,
                words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            ),
        )
        .with_buffer("b2", Buffer::zeroed(ScalarType::I64, 8));
    memory.scalars.insert("b1".to_owned(), Value::Int(42));
    let execution = run(&program, &mut memory).expect("the oracle runs the kernel");
    assert!(execution.fault.is_none());
    assert_eq!(
        memory.buffer("b2").unwrap().read(0).unwrap(),
        Value::Int(i128::from(3 + 42)),
        "in[0] is 3 and the scalar is 42"
    );
}

/// The decode never needs a wide carrier: its partials stay inside `2^K`.
#[test]
fn the_decode_needs_no_wide_carrier() {
    let mut types = Types::new();
    for (bits, signed) in [(6_u8, false), (34_u8, false), (63_u8, true)] {
        let program = lower_copy(&mut types, bits, signed, &Target::metal());
        let report = radix_kir::capability::report(&program, &Target::metal());
        assert!(
            report.needs.iter().all(|need| {
                !matches!(
                    need.feature,
                    Feature::WideIntegerCarrier | Feature::WideUnsignedCarrier
                )
            }),
            "u{bits}: the decode fits the signed carrier: {}",
            report.render()
        );
        // Every stitch is the ring shift, whose exact result always fits: no
        // exact `Shl` (which two printers refuse) is ever emitted, so every
        // `Shl` the debug body names is half of a `WrapShl`.
        let body = format!("{:?}", program.stages[0].kernel().unwrap().body);
        assert_eq!(
            body.matches("Shl").count(),
            body.matches("WrapShl").count(),
            "u{bits}: every shift is the ring shift"
        );
    }
}
