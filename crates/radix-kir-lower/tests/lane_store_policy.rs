//! Integer stores in a lane kernel: arithmetic is exact in the ether, the width
//! of a slot applies at the store and nowhere else, and each policy does what
//! its word says there. The kernels are hand-built MIR, lowered by the
//! product's lane lowering and run on the oracle.
#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::*;
use radix_kir::ScalarType;
use radix_mir::{MirBinOp, MirConversionFlavor, MirLocalId, MirPlace, MirTempId};
use radix_types::NumericWidth::{U8, U32, U64};

fn temp_place(id: u32) -> MirPlace {
    MirPlace::temp(MirTempId(id))
}

fn local_place(id: u32) -> MirPlace {
    MirPlace::local(MirLocalId(id))
}

/// `t = a - b` over a saturating byte is -10 in the ether; the store clamps it
/// to 0. Unsigned subtraction past zero is not a carrier overflow.
#[test]
fn a_saturating_difference_below_zero_clamps_at_the_store() {
    let mut types = Types::new();
    let (i64_ty, sat) = (types.int(), types.saturating(U8));
    let mut body = Body::new();
    let (a, b, s) = (body.local(sat), body.local(sat), body.local(sat));
    let t = body.temp(sat);
    body.copy(local_place(a), sat, cell_operand(INPUT, 0));
    body.copy(local_place(b), sat, cell_operand(INPUT, 1));
    body.binary(temp_place(t), sat, MirBinOp::Sub, local(a), local(b));
    body.copy(local_place(s), sat, temp(t));
    body.copy(cell(OUTPUT, 0), i64_ty, local(s));
    let outcome = run_kernel(&mut types, sat, ScalarType::U8, &[10, 20], body);
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[0], 0);
}

/// An operand is not clamped before the operation: `10 + -1` is 9, and
/// `10 / -2` is -5 (clamped at the store to 0), not a division by zero.
#[test]
fn an_operand_is_not_clamped_before_the_operation() {
    let mut types = Types::new();
    let (i64_ty, sat) = (types.int(), types.saturating(U8));
    let mut body = Body::new();
    let (a, sum, quotient) = (body.local(sat), body.local(sat), body.local(sat));
    let (t1, t2) = (body.temp(sat), body.temp(sat));
    body.copy(local_place(a), sat, cell_operand(INPUT, 0));
    body.binary(temp_place(t1), sat, MirBinOp::Add, local(a), int(-1));
    body.copy(local_place(sum), sat, temp(t1));
    body.binary(temp_place(t2), sat, MirBinOp::Div, local(a), int(-2));
    body.copy(local_place(quotient), sat, temp(t2));
    body.copy(cell(OUTPUT, 0), i64_ty, local(sum));
    body.copy(cell(OUTPUT, 1), i64_ty, local(quotient));
    let outcome = run_kernel(&mut types, sat, ScalarType::U8, &[10], body);
    assert_eq!(outcome.fault, None);
    assert_eq!(&outcome.out[..2], &[9, 0]);
}

/// `(a + b) / 2` over `wrapping<u8>` 200 and 100 is 150: the sum is 300 while
/// it is an intermediate, and reduced (to 44) only where it is stored.
#[test]
fn a_wrapping_intermediate_is_reduced_only_at_a_store() {
    let mut types = Types::new();
    let (i64_ty, wrap) = (types.int(), types.wrapping(U8));
    let mut body = Body::new();
    let (a, b, half, whole) = (
        body.local(wrap),
        body.local(wrap),
        body.local(wrap),
        body.local(wrap),
    );
    let (sum, quotient) = (body.temp(wrap), body.temp(wrap));
    body.copy(local_place(a), wrap, cell_operand(INPUT, 0));
    body.copy(local_place(b), wrap, cell_operand(INPUT, 1));
    body.binary(temp_place(sum), wrap, MirBinOp::Add, local(a), local(b));
    body.binary(temp_place(quotient), wrap, MirBinOp::Div, temp(sum), int(2));
    body.copy(local_place(half), wrap, temp(quotient));
    body.copy(local_place(whole), wrap, temp(sum));
    body.copy(cell(OUTPUT, 0), i64_ty, local(half));
    body.copy(cell(OUTPUT, 1), i64_ty, local(whole));
    let outcome = run_kernel(&mut types, wrap, ScalarType::U8, &[200, 100], body);
    assert_eq!(outcome.fault, None);
    assert_eq!(&outcome.out[..2], &[150, 44]);
}

/// A sum that only a reducing store observes is the ring's: a 64-bit word
/// wraps without leaving the carrier.
#[test]
fn a_wrapping_sum_that_only_a_store_observes_wraps_at_64_bits() {
    let mut types = Types::new();
    let (i64_ty, wrap) = (types.int(), types.wrapping(U64));
    let mut body = Body::new();
    let (a, sum) = (body.local(wrap), body.local(wrap));
    let t = body.temp(wrap);
    body.copy(local_place(a), wrap, cell_operand(INPUT, 0));
    body.binary(temp_place(t), wrap, MirBinOp::Add, local(a), local(a));
    body.copy(local_place(sum), wrap, temp(t));
    body.copy(cell(OUTPUT, 0), i64_ty, local(sum));
    // Twice 2^63 is 2^64, which is 0 as a 64-bit word.
    let outcome = run_kernel(&mut types, wrap, ScalarType::U64, &[i64::MIN], body);
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[0], 0);
}

/// The store node of a saturating local clamps: 450 is 255.
#[test]
fn a_saturating_store_clamps_a_converted_value() {
    let mut types = Types::new();
    let (i64_ty, sat) = (types.int(), types.saturating(U8));
    let mut body = Body::new();
    let (high, low) = (body.local(sat), body.local(sat));
    body.store_convert(local_place(high), cell_operand(INPUT, 0), i64_ty, sat);
    body.store_convert(local_place(low), cell_operand(INPUT, 1), i64_ty, sat);
    body.copy(cell(OUTPUT, 0), i64_ty, local(high));
    body.copy(cell(OUTPUT, 1), i64_ty, local(low));
    let outcome = run_kernel(&mut types, i64_ty, ScalarType::I64, &[450, -5], body);
    assert_eq!(outcome.fault, None);
    assert_eq!(&outcome.out[..2], &[255, 0]);
}

/// A wrapping local reduces: 300 is 44.
#[test]
fn a_wrapping_store_reduces_a_converted_value() {
    let mut types = Types::new();
    let (i64_ty, wrap) = (types.int(), types.wrapping(U8));
    let mut body = Body::new();
    let x = body.local(wrap);
    body.store_convert(local_place(x), cell_operand(INPUT, 0), i64_ty, wrap);
    body.copy(cell(OUTPUT, 0), i64_ty, local(x));
    let outcome = run_kernel(&mut types, i64_ty, ScalarType::I64, &[300], body);
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[0], 44);
}

/// A plain `u8` local traps at the store of a value that does not fit, and
/// keeps one that does.
#[test]
fn a_plain_store_that_does_not_fit_leaves_the_lane() {
    let mut types = Types::new();
    let (i64_ty, byte) = (types.int(), types.sized(U8));
    let mut body = Body::new();
    let x = body.local(byte);
    body.store_convert(local_place(x), cell_operand(INPUT, 0), i64_ty, byte);
    body.copy(cell(OUTPUT, 0), i64_ty, local(x));
    let outcome = run_kernel(&mut types, i64_ty, ScalarType::I64, &[300], body);
    assert!(outcome.fault.is_some(), "{outcome:?}");

    let mut body = Body::new();
    let x = body.local(byte);
    body.store_convert(local_place(x), cell_operand(INPUT, 0), i64_ty, byte);
    body.copy(cell(OUTPUT, 0), i64_ty, local(x));
    let outcome = run_kernel(&mut types, i64_ty, ScalarType::I64, &[200], body);
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[0], 200);
}

/// A computed value stored into a `u8` local: `100 * 3 / 2` is 150 and fits,
/// though the product 300 does not; `100 * 3` stored itself does not.
#[test]
fn a_computed_value_meets_the_range_only_when_it_is_stored() {
    let mut types = Types::new();
    let byte = types.sized(U8);
    let i64_ty = types.int();
    let build = |keep_the_product: bool| {
        let mut body = Body::new();
        let (x, y) = (body.local(byte), body.local(byte));
        let (product, quotient) = (body.temp(byte), body.temp(byte));
        body.copy(local_place(x), byte, cell_operand(INPUT, 0));
        body.binary(temp_place(product), byte, MirBinOp::Mul, local(x), int(3));
        body.binary(
            temp_place(quotient),
            byte,
            MirBinOp::Div,
            temp(product),
            int(2),
        );
        body.copy(
            local_place(y),
            byte,
            if keep_the_product {
                temp(product)
            } else {
                temp(quotient)
            },
        );
        body.copy(cell(OUTPUT, 0), i64_ty, local(y));
        body
    };
    let outcome = run_kernel(&mut types, byte, ScalarType::U8, &[100], build(false));
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[0], 150);
    let outcome = run_kernel(&mut types, byte, ScalarType::U8, &[100], build(true));
    assert!(outcome.fault.is_some(), "{outcome:?}");
}

/// Unsigned subtraction is the exact difference: `20 - 10` is 10, and
/// `10 - 20` is -10, which a `u8` slot refuses at the store.
#[test]
fn an_unsigned_difference_is_exact_and_the_store_decides() {
    let mut types = Types::new();
    let byte = types.sized(U8);
    let i64_ty = types.int();
    let build = || {
        let mut body = Body::new();
        let (a, b, d) = (body.local(byte), body.local(byte), body.local(byte));
        let t = body.temp(byte);
        body.copy(local_place(a), byte, cell_operand(INPUT, 0));
        body.copy(local_place(b), byte, cell_operand(INPUT, 1));
        body.binary(temp_place(t), byte, MirBinOp::Sub, local(a), local(b));
        body.copy(local_place(d), byte, temp(t));
        body.copy(cell(OUTPUT, 0), i64_ty, local(d));
        body
    };
    let outcome = run_kernel(&mut types, byte, ScalarType::U8, &[20, 10], build());
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[0], 10);
    let outcome = run_kernel(&mut types, byte, ScalarType::U8, &[10, 20], build());
    assert!(outcome.fault.is_some(), "{outcome:?}");
}

/// `x ↦ u8 ⊥ 99`: a value that does not fit takes the fallback, one that fits
/// is kept.
#[test]
fn a_conversion_that_does_not_fit_takes_its_recovery() {
    let mut types = Types::new();
    let (i64_ty, byte) = (types.int(), types.sized(U8));
    let build = || {
        let mut body = Body::new();
        let (kept, recovered) = (body.local(byte), body.local(byte));
        body.convert(
            local_place(kept),
            cell_operand(INPUT, 0),
            i64_ty,
            byte,
            MirConversionFlavor::Runtime,
            Some(int(99)),
        );
        body.convert(
            local_place(recovered),
            cell_operand(INPUT, 1),
            i64_ty,
            byte,
            MirConversionFlavor::Runtime,
            Some(int(99)),
        );
        body.copy(cell(OUTPUT, 0), i64_ty, local(kept));
        body.copy(cell(OUTPUT, 1), i64_ty, local(recovered));
        body
    };
    let outcome = run_kernel(&mut types, i64_ty, ScalarType::I64, &[7, 300], build());
    assert_eq!(outcome.fault, None);
    assert_eq!(&outcome.out[..2], &[7, 99]);
}

/// A shift by a negative count is a fault whatever the shifted value's carrier.
#[test]
fn a_negative_shift_count_faults_for_an_unsigned_value() {
    let mut types = Types::new();
    let (i64_ty, wide) = (types.int(), types.sized(U64));
    let mut body = Body::new();
    let (a, s) = (body.local(wide), body.local(wide));
    let t = body.temp(wide);
    body.copy(local_place(a), wide, cell_operand(INPUT, 0));
    body.binary(temp_place(t), wide, MirBinOp::Shl, local(a), int(-1));
    body.copy(local_place(s), wide, temp(t));
    body.copy(cell(OUTPUT, 0), i64_ty, local(s));
    let outcome = run_kernel(&mut types, wide, ScalarType::U64, &[3], body);
    assert!(outcome.fault.is_some(), "{outcome:?}");
}

/// A `u32` read, doubled and stored into an `i64` cell, is exact above 2^32.
#[test]
fn a_u32_product_is_exact() {
    let mut types = Types::new();
    let (i64_ty, word) = (types.int(), types.sized(U32));
    let mut body = Body::new();
    let a = body.local(word);
    let t = body.temp(i64_ty);
    body.copy(local_place(a), word, cell_operand(INPUT, 0));
    body.binary(temp_place(t), i64_ty, MirBinOp::Mul, local(a), local(a));
    body.copy(cell(OUTPUT, 0), i64_ty, temp(t));
    let outcome = run_kernel(&mut types, word, ScalarType::U32, &[65_535], body);
    assert_eq!(outcome.fault, None);
    assert_eq!(outcome.out[0], 65_535 * 65_535);
}

/// Converting an unsigned carrier into a trapping ranged `i32` lowers to a
/// two-sided faulting guard (`y < lo || y > hi`) ahead of a plain carrier
/// conversion, and `Facts` narrows the converted value to `[lo, hi]` through
/// that guard. The oracle faults outside the declared range.
#[test]
fn ranged_int_conversion_guards_the_declared_range_and_narrows_range_facts() {
    use radix_kir::StageWork;
    use radix_kir::ir::{ArithOp, CompareOp, Constant, Expr, Stmt};
    use radix_kir::range::Facts;
    use radix_types::{IntPolicy, NumericWidth::I32, Type};

    let mut types = Types::new();
    let i64_ty = types.int();
    let u64_ty = types.sized(U64);
    let ranged = types.table.intern(Type::RangedInt {
        policy: IntPolicy::Trapping,
        width: I32,
        lo: 0,
        hi: 7,
    });
    let mut body = Body::new();
    let x = body.local(ranged);
    body.store_convert(local_place(x), cell_operand(INPUT, 0), u64_ty, ranged);
    body.copy(cell(OUTPUT, 0), i64_ty, local(x));

    let program = lower_kernel(&mut types, u64_ty, i64_ty, body)
        .expect("lowering trapping ranged conversion");
    let stage = program.stages.first().expect("lowered stage");
    let StageWork::Kernel(kernel) = &stage.work else {
        panic!("expected kernel stage, got {:?}", stage.work);
    };

    // The conversion's range check is a faulting guard, written on both sides
    // even where the carrier proves a side impossible: the backends cannot
    // print a bounded policy on a conversion, so the guard carries the check,
    // and `Facts` recognizes this two-sided shape and narrows through it.
    fn guard_bound(expr: &Expr, op: CompareOp) -> Option<i128> {
        let Expr::Compare(seen, _, bound) = expr else {
            return None;
        };
        if *seen != op {
            return None;
        }
        let Expr::Const(Constant::Int { value, .. }) = bound.as_ref() else {
            return None;
        };
        Some(*value)
    }

    fn find_range_guard(stmts: &[Stmt]) -> Option<(i128, i128)> {
        for stmt in stmts {
            let Stmt::If {
                cond,
                then_block,
                else_block,
            } = stmt
            else {
                continue;
            };
            if matches!(then_block.as_slice(), [Stmt::Fault(_)]) && else_block.is_empty() {
                if let Expr::Arith(ArithOp::Or, below, above) = cond {
                    if let (Some(low), Some(high)) = (
                        guard_bound(below, CompareOp::Lt),
                        guard_bound(above, CompareOp::Gt),
                    ) {
                        return Some((low, high));
                    }
                }
            }
        }
        None
    }

    let guard = find_range_guard(&kernel.body)
        .expect("lowered KIR should guard the conversion with `y < 0 || y > 7`");
    assert_eq!(guard, (0, 7));

    // The plain carrier conversion behind the guard narrows to the declared
    // range: the checked variable carries `[0, 7]` through the guard.
    let convert_expr = kernel
        .body
        .iter()
        .find_map(|stmt| match stmt {
            Stmt::Let { value, .. } | Stmt::Assign { value, .. } => match value {
                Expr::Convert { value, .. } => Some(value.as_ref().clone()),
                _ => None,
            },
            _ => None,
        })
        .expect("lowered KIR should convert the checked value into the carrier");
    let mut facts = Facts::analyze(&kernel.body, &kernel.params, Some(&stage.launch));
    assert_eq!(facts.range(&convert_expr), (Some(0), Some(7)));

    // The oracle faults outside the declared range and passes inside it.
    for (input, faulted) in [(0, false), (5, false), (7, false), (8, true), (100, true)] {
        let outcome = run_program(&program, ScalarType::U64, &[input], ScalarType::I64);
        assert_eq!(outcome.fault.is_some(), faulted, "input {input}");
        if !faulted {
            assert_eq!(outcome.out[0], input, "input {input}");
        }
    }
}

#[test]
fn disjoint_trapping_ranges_fault_for_signed_and_unsigned_carriers() {
    use radix_types::{IntPolicy, NumericWidth::I32, Type};

    for (unsigned, lo, hi, input) in [
        (true, -10, -1, 0),
        (
            false,
            i128::from(i64::MAX) + 1,
            i128::from(i64::MAX) + 2,
            i64::MAX,
        ),
    ] {
        let mut types = Types::new();
        let i64_ty = types.int();
        let source = if unsigned { types.sized(U64) } else { i64_ty };
        let ranged = types.table.intern(Type::RangedInt {
            policy: IntPolicy::Trapping,
            width: I32,
            lo,
            hi,
        });
        let mut body = Body::new();
        let x = body.local(ranged);
        body.store_convert(local_place(x), cell_operand(INPUT, 0), source, ranged);
        body.copy(cell(OUTPUT, 0), i64_ty, local(x));
        let program = lower_kernel(&mut types, source, i64_ty, body).expect("lowering conversion");
        let radix_kir::StageWork::Kernel(kernel) = &program.stages[0].work else {
            panic!("expected kernel");
        };
        assert!(
            kernel
                .body
                .iter()
                .any(|stmt| matches!(stmt, radix_kir::ir::Stmt::Fault(_))),
            "missing unconditional fault: {:?}",
            kernel.body
        );
        let outcome = run_program(
            &program,
            if unsigned {
                ScalarType::U64
            } else {
                ScalarType::I64
            },
            &[input],
            ScalarType::I64,
        );
        assert!(outcome.fault.is_some(), "range {lo}..={hi}: {outcome:?}");
    }
}

#[test]
fn f16_and_bf16_narrowing_casts_round_into_slots_and_tensor_stores() {
    use radix_kir::Target;
    use radix_types::{NumericWidth, Primitive};

    let mut types = Types::new();
    let f32_ty = types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let f16_ty = types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F16);
    let bf16_ty = types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::BF16);
    let in_tensor = types.tensor(f32_ty);

    for (target_elem, scalar, input_f32, expected_bits) in [
        (f16_ty, ScalarType::F16, 20.5_f32, 0x4d20_i64),
        (bf16_ty, ScalarType::Bf16, 20.5_f32, 0x41a4_i64),
        (f16_ty, ScalarType::F16, 1.000_488_3_f32, 0x3c00_i64),
        (bf16_ty, ScalarType::Bf16, 1.003_906_3_f32, 0x3f80_i64),
    ] {
        let mut body = Body::new();
        let t = body.temp(target_elem);
        body.convert(
            temp_place(t),
            cell_operand(INPUT, 0),
            f32_ty,
            target_elem,
            MirConversionFlavor::Runtime,
            None,
        );
        body.copy(cell(OUTPUT, 0), target_elem, temp(t));
        let program = lower_kernel_on(
            &mut types,
            in_tensor,
            CELLS,
            f32_ty,
            target_elem,
            body,
            &Target::cranelift(),
        )
        .unwrap_or_else(|error| panic!("narrow store kernel failed to lower: {error:?}"));
        let outcome = run_program(
            &program,
            ScalarType::F32,
            &[i64::from(input_f32.to_bits())],
            scalar,
        );
        assert_eq!(outcome.fault, None);
        assert_eq!(outcome.out[0], expected_bits);

        // Passing the narrowed conversion temp through a local slot initializes and preserves the
        // rounded half-float value on targets that support FloatToBits.
        let mut local_body = Body::new();
        let slot = local_body.local(target_elem);
        let t_local = local_body.temp(target_elem);
        local_body.convert(
            temp_place(t_local),
            cell_operand(INPUT, 0),
            f32_ty,
            target_elem,
            MirConversionFlavor::Runtime,
            None,
        );
        local_body.copy(local_place(slot), target_elem, temp(t_local));
        local_body.copy(cell(OUTPUT, 0), target_elem, local(slot));
        let local_program = lower_kernel_on(
            &mut types,
            in_tensor,
            CELLS,
            f32_ty,
            target_elem,
            local_body,
            &Target::cranelift(),
        )
        .unwrap_or_else(|error| panic!("narrow local slot kernel failed to lower: {error:?}"));
        let local_outcome = run_program(
            &local_program,
            ScalarType::F32,
            &[i64::from(input_f32.to_bits())],
            scalar,
        );
        assert_eq!(local_outcome.fault, None);
        assert_eq!(local_outcome.out[0], expected_bits);
    }

    // Targets without FloatToBits (such as WGSL) still refuse f16/bf16 narrowing conversions
    // during KIR validation.
    let mut wgsl_body = Body::new();
    let t = wgsl_body.temp(f16_ty);
    wgsl_body.convert(
        temp_place(t),
        cell_operand(INPUT, 0),
        f32_ty,
        f16_ty,
        MirConversionFlavor::Runtime,
        None,
    );
    wgsl_body.copy(cell(OUTPUT, 0), f16_ty, temp(t));
    let wgsl = Target::wgsl();
    let wgsl_program = lower_kernel_on(
        &mut types, in_tensor, CELLS, f32_ty, f16_ty, wgsl_body, &wgsl,
    )
    .expect("wgsl lowering emits KIR for target validation to gate");
    radix_kir::validate(&wgsl_program, &wgsl)
        .expect_err("wgsl without FloatToBits must fail validation for f16 narrowing");
}

fn count_faults(stmts: &[radix_kir::ir::Stmt]) -> usize {
    use radix_kir::ir::Stmt;
    stmts
        .iter()
        .map(|stmt| match stmt {
            Stmt::Fault(_) => 1,
            Stmt::If {
                then_block,
                else_block,
                ..
            } => count_faults(then_block) + count_faults(else_block),
            Stmt::For { body, .. } | Stmt::Loop { body } => count_faults(body),
            _ => 0,
        })
        .sum()
}

/// Converting through a modular word (`raw ↦ wrapping<W> ↦ W`) reduces in
/// `convert_int_to_int` so the narrowing conversion discharges its range check
/// statically with zero `Stmt::Fault` sites on both Metal and CUDA targets,
/// and wraps out-of-range values accurately.
#[test]
fn wrapping_word_conversions_reduce_without_fault_on_metal_and_cuda() {
    use radix_kir::{StageWork, Target};
    use radix_types::NumericWidth::{I8, I16, I32, U16};

    let cases = [
        (U32, ScalarType::U32, U16, 0x1_0005_i64, 5_i64),
        (U32, ScalarType::U32, U16, 0x1_0000_i64, 0_i64),
        (U32, ScalarType::U32, U16, 0xffff_i64, 65_535_i64),
        (U32, ScalarType::U32, U16, u32::MAX as i64, 65_535_i64),
        (U32, ScalarType::U32, U8, 0x1234_i64, 0x34_i64),
        (I32, ScalarType::I32, I16, 32_768_i64, -32_768_i64),
        (I32, ScalarType::I32, I16, -32_769_i64, 32_767_i64),
        (I32, ScalarType::I32, I8, 128_i64, -128_i64),
        (I32, ScalarType::I32, U16, -1_i64, 65_535_i64),
        (U64, ScalarType::U64, U16, (u64::MAX - 2) as i64, 0xfffd_i64),
        (U64, ScalarType::U64, U32, 0x1_0000_0007_i64, 7_i64),
        (
            radix_types::NumericWidth::I64,
            ScalarType::I64,
            I16,
            -65_539_i64,
            -3_i64,
        ),
    ];

    for (src_width, src_scalar, dst_width, input, expected) in cases {
        for via_local in [false, true] {
            for target in [Target::metal(), Target::nvptx_sm80()] {
                let mut types = Types::new();
                let i64_ty = types.int();
                let src_ty = types.sized(src_width);
                let wrap_ty = types.wrapping(dst_width);
                let dst_ty = types.sized(dst_width);
                let in_tensor = types.tensor(src_ty);

                let mut body = Body::new();
                let narrowed = body.temp(dst_ty);
                let wrapped_op = if via_local {
                    let w = body.local(wrap_ty);
                    body.convert(
                        local_place(w),
                        cell_operand(INPUT, 0),
                        src_ty,
                        wrap_ty,
                        MirConversionFlavor::Runtime,
                        None,
                    );
                    local(w)
                } else {
                    let w = body.temp(wrap_ty);
                    body.convert(
                        temp_place(w),
                        cell_operand(INPUT, 0),
                        src_ty,
                        wrap_ty,
                        MirConversionFlavor::Runtime,
                        None,
                    );
                    temp(w)
                };
                body.convert(
                    temp_place(narrowed),
                    wrapped_op,
                    wrap_ty,
                    dst_ty,
                    MirConversionFlavor::Runtime,
                    None,
                );
                body.copy(cell(OUTPUT, 0), i64_ty, temp(narrowed));

                let program = lower_kernel_on(
                    &mut types, in_tensor, CELLS, src_ty, i64_ty, body, &target,
                )
                .unwrap_or_else(|err| {
                    panic!(
                        "wrapping conversion {src_width:?} -> {dst_width:?} (via_local={via_local}, target={}) failed: {err:?}",
                        target.id.0
                    )
                });
                radix_kir::validate(&program, &target).unwrap_or_else(|err| {
                    panic!(
                        "invalid KIR for {src_width:?} -> {dst_width:?} (via_local={via_local}, target={}): {err:?}",
                        target.id.0
                    )
                });
                let StageWork::Kernel(kernel) = &program.stages[0].work else {
                    panic!("expected kernel stage");
                };
                let faults = count_faults(&kernel.body);
                assert_eq!(
                    faults, 0,
                    "expected 0 fault sites for {src_width:?} -> wrapping<{dst_width:?}> -> {dst_width:?} (via_local={via_local}, target={}), got {faults}:\n{:#?}",
                    target.id.0, kernel.body
                );
                let outcome = run_program(&program, src_scalar, &[input], ScalarType::I64);
                assert_eq!(
                    outcome.fault, None,
                    "unexpected fault for {src_width:?} -> {dst_width:?} input={input} (via_local={via_local}, target={})",
                    target.id.0
                );
                assert_eq!(
                    outcome.out[0], expected,
                    "wrong wrapped result for {src_width:?} -> {dst_width:?} input={input} (via_local={via_local}, target={})",
                    target.id.0
                );
            }
        }
    }
}

/// Converting through a saturating word (`raw ↦ saturating<W> ↦ W`) clamps in
/// `convert_int_to_int` so the narrowing conversion discharges its range check
/// statically with zero `Stmt::Fault` sites on both Metal and CUDA targets.
#[test]
fn saturating_word_conversions_clamp_without_fault_on_metal_and_cuda() {
    use radix_kir::{StageWork, Target};
    use radix_types::NumericWidth::{I8, I64, U16};

    let cases = [
        (U32, ScalarType::U32, U16, 0x1_0005_i64, 65_535_i64),
        (U32, ScalarType::U32, U16, 42_i64, 42_i64),
        (U64, ScalarType::U64, U16, u64::MAX as i64, 65_535_i64),
        (I64, ScalarType::I64, I8, -500_i64, -128_i64),
        (I64, ScalarType::I64, I8, 500_i64, 127_i64),
        (I64, ScalarType::I64, U8, -5_i64, 0_i64),
        (I64, ScalarType::I64, U8, 300_i64, 255_i64),
    ];

    for (src_width, src_scalar, dst_width, input, expected) in cases {
        for via_local in [false, true] {
            for target in [Target::metal(), Target::nvptx_sm80()] {
                let mut types = Types::new();
                let i64_ty = types.int();
                let src_ty = types.sized(src_width);
                let sat_ty = types.saturating(dst_width);
                let dst_ty = types.sized(dst_width);
                let in_tensor = types.tensor(src_ty);

                let mut body = Body::new();
                let narrowed = body.temp(dst_ty);
                let sat_op = if via_local {
                    let s = body.local(sat_ty);
                    body.convert(
                        local_place(s),
                        cell_operand(INPUT, 0),
                        src_ty,
                        sat_ty,
                        MirConversionFlavor::Runtime,
                        None,
                    );
                    local(s)
                } else {
                    let s = body.temp(sat_ty);
                    body.convert(
                        temp_place(s),
                        cell_operand(INPUT, 0),
                        src_ty,
                        sat_ty,
                        MirConversionFlavor::Runtime,
                        None,
                    );
                    temp(s)
                };
                body.convert(
                    temp_place(narrowed),
                    sat_op,
                    sat_ty,
                    dst_ty,
                    MirConversionFlavor::Runtime,
                    None,
                );
                body.copy(cell(OUTPUT, 0), i64_ty, temp(narrowed));

                let program = lower_kernel_on(
                    &mut types, in_tensor, CELLS, src_ty, i64_ty, body, &target,
                )
                .unwrap_or_else(|err| {
                    panic!(
                        "saturating conversion {src_width:?} -> {dst_width:?} (via_local={via_local}, target={}) failed: {err:?}",
                        target.id.0
                    )
                });
                radix_kir::validate(&program, &target).unwrap_or_else(|err| {
                    panic!(
                        "invalid KIR for {src_width:?} -> {dst_width:?} (via_local={via_local}, target={}): {err:?}",
                        target.id.0
                    )
                });
                let StageWork::Kernel(kernel) = &program.stages[0].work else {
                    panic!("expected kernel stage");
                };
                let faults = count_faults(&kernel.body);
                assert_eq!(
                    faults, 0,
                    "expected 0 fault sites for {src_width:?} -> saturating<{dst_width:?}> -> {dst_width:?} (via_local={via_local}, target={}), got {faults}:\n{:#?}",
                    target.id.0, kernel.body
                );
                let outcome = run_program(&program, src_scalar, &[input], ScalarType::I64);
                assert_eq!(
                    outcome.fault, None,
                    "unexpected fault for {src_width:?} -> {dst_width:?} input={input} (via_local={via_local}, target={})",
                    target.id.0
                );
                assert_eq!(
                    outcome.out[0], expected,
                    "wrong saturated result for {src_width:?} -> {dst_width:?} input={input} (via_local={via_local}, target={})",
                    target.id.0
                );
            }
        }
    }
}
