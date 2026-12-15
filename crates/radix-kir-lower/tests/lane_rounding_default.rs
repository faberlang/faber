//! The rounding a lane conversion takes into an integer when its `via` names
//! none: a float truncates toward zero, a `d64` rounds half-even, the same
//! defaults the language gives every other target. A `via` word the lowering
//! cannot read is refused, never replaced by a default.
#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::*;
use radix_kir::ScalarType;
use radix_types::NumericWidth::D64;
use radix_types::Primitive;

fn int_operand(value: i64) -> radix_mir::MirOperand {
    int(value)
}

fn float_to_int(input: f64, via: Option<&str>) -> i64 {
    let mut types = Types::new();
    let (int, float) = (types.int(), types.table.primitive(Primitive::Float));
    let params = via
        .map(|word| types.interner.intern(word))
        .into_iter()
        .collect();
    let mut body = Body::new();
    body.convert_via(
        cell(OUTPUT, 0),
        cell_operand(INPUT, 0),
        float,
        int,
        Some(int_operand(-99)),
        params,
    );
    let outcome = run_kernel(
        &mut types,
        float,
        ScalarType::F64,
        &[i64::from_le_bytes(input.to_le_bytes())],
        body,
    );
    assert_eq!(outcome.fault, None);
    outcome.out[0]
}

#[test]
fn a_float_truncates_toward_zero_without_a_hint() {
    assert_eq!(float_to_int(2.5, None), 2);
    assert_eq!(float_to_int(-2.5, None), -2);
    assert_eq!(float_to_int(2.9, None), 2);
}

#[test]
fn a_float_takes_the_rounding_its_hint_names() {
    assert_eq!(float_to_int(-2.1, Some("floor")), -3);
    assert_eq!(float_to_int(2.1, Some("ceil")), 3);
    assert_eq!(float_to_int(2.9, Some("trunc")), 2);
}

#[test]
fn a_float_rounds_half_even_on_ties() {
    assert_eq!(float_to_int(2.5, Some("half_even")), 2);
    assert_eq!(float_to_int(3.5, Some("half_even")), 4);
    assert_eq!(float_to_int(-2.5, Some("half_even")), -2);
    assert_eq!(float_to_int(-3.5, Some("half_even")), -4);
    assert_eq!(float_to_int(2.6, Some("half_even")), 3);
    assert_eq!(float_to_int(2.4, Some("half_even")), 2);
    assert_eq!(float_to_int(-2.6, Some("half_even")), -3);
    assert_eq!(float_to_int(-2.4, Some("half_even")), -2);
}

/// The lowered program of `d64 ↦ i64`, or why it does not lower.
fn decimal_conversion(
    via: Option<&str>,
    names: bool,
) -> Result<String, radix_kir_lower::LowerError> {
    let mut types = Types::new();
    let (int, d64) = (types.int(), types.sized(D64));
    let params = via
        .map(|word| types.interner.intern(word))
        .into_iter()
        .collect();
    let mut body = Body::new();
    body.convert_via(
        cell(OUTPUT, 0),
        cell_operand(INPUT, 0),
        d64,
        int,
        Some(int_operand(-99)),
        params,
    );
    if !names {
        return lower_without_names(&mut types, d64, int, body);
    }
    lower_kernel(&mut types, d64, int, body).map(|program| format!("{program:?}"))
}

fn lower_without_names(
    types: &mut Types,
    d64: radix_types::TypeId,
    int: radix_types::TypeId,
    body: Body,
) -> Result<String, radix_kir_lower::LowerError> {
    types.no_names = true;
    lower_kernel(types, d64, int, body).map(|program| format!("{program:?}"))
}

#[test]
fn a_decimal_rounds_half_even_into_an_integer_without_a_hint() {
    let program = decimal_conversion(None, true).expect("lowers");
    assert!(program.contains("ToInt { mode: HalfEven"), "{program}");
}

#[test]
fn a_decimal_takes_the_rounding_its_hint_names() {
    for (word, mode) in [
        ("trunc", "Trunc"),
        ("floor", "Floor"),
        ("ceil", "Ceil"),
        ("half_even", "HalfEven"),
    ] {
        let program = decimal_conversion(Some(word), true).expect("lowers");
        assert!(
            program.contains(&format!("ToInt {{ mode: {mode}")),
            "{word}: {program}"
        );
    }
}

#[test]
fn a_hint_that_cannot_be_read_is_refused_not_defaulted() {
    let error = decimal_conversion(Some("floor"), false).expect_err("no names to read the hint");
    assert!(format!("{error:?}").contains("hint"), "{error:?}");
}

#[test]
fn decimal_floor_i32_checks_the_rounded_width_and_recovers() {
    use radix_types::NumericWidth::I32;
    for (input, expected) in [
        (-1, -1),
        (199_999_999, 1),
        (214_748_364_799_999_999, i64::from(i32::MAX)),
        (214_748_364_800_000_000, -99),
        (-214_748_364_800_000_000, i64::from(i32::MIN)),
        (-214_748_364_800_000_001, -99),
    ] {
        let mut types = Types::new();
        let (d64, i32_ty) = (types.sized(D64), types.sized(I32));
        let floor = types.interner.intern("floor");
        let mut body = Body::new();
        body.convert_via(
            cell(OUTPUT, 0),
            cell_operand(INPUT, 0),
            d64,
            i32_ty,
            Some(int(-99)),
            vec![floor],
        );
        let outcome = run_kernel(&mut types, d64, ScalarType::I64, &[input], body);
        assert_eq!(outcome.fault, None, "{input}");
        assert_eq!(outcome.out[0], expected, "{input}");
    }
}

#[test]
fn decimal_i32_other_rounding_remains_refused() {
    use radix_types::NumericWidth::I32;
    let mut types = Types::new();
    let (d64, i32_ty) = (types.sized(D64), types.sized(I32));
    let ceil = types.interner.intern("ceil");
    let mut body = Body::new();
    body.convert_via(
        cell(OUTPUT, 0),
        cell_operand(INPUT, 0),
        d64,
        i32_ty,
        Some(int(-99)),
        vec![ceil],
    );
    let output = types.int();
    let error = lower_kernel(&mut types, d64, output, body).expect_err("ceil remains refused");
    assert!(format!("{error:?}").contains("without floor"), "{error:?}");
}

#[test]
fn decimal_floor_i32_without_recovery_faults_outside_width() {
    use radix_types::NumericWidth::I32;
    for (input, faults) in [
        (214_748_364_799_999_999, false),
        (214_748_364_800_000_000, true),
        (-214_748_364_800_000_001, true),
    ] {
        let mut types = Types::new();
        let (d64, i32_ty) = (types.sized(D64), types.sized(I32));
        let floor = types.interner.intern("floor");
        let mut body = Body::new();
        body.convert_via(
            cell(OUTPUT, 0),
            cell_operand(INPUT, 0),
            d64,
            i32_ty,
            None,
            vec![floor],
        );
        let outcome = run_kernel(&mut types, d64, ScalarType::I64, &[input], body);
        assert_eq!(outcome.fault.is_some(), faults, "{input}");
        if !faults {
            assert_eq!(outcome.out[0], i64::from(i32::MAX));
        }
    }
}

#[test]
fn decimal_floor_i32_lowers_for_metal_and_gpu_targets() {
    use radix_kir::Target;
    use radix_types::NumericWidth::I32;
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let mut types = Types::new();
        let (d64, i32_ty) = (types.sized(D64), types.sized(I32));
        let input = types.tensor(d64);
        let floor = types.interner.intern("floor");
        let mut body = Body::new();
        body.convert_via(
            cell(OUTPUT, 0),
            cell_operand(INPUT, 0),
            d64,
            i32_ty,
            Some(int(-99)),
            vec![floor],
        );
        let program = lower_kernel_on(&mut types, input, CELLS, d64, i32_ty, body, &target)
            .expect("lowering d64 floor conversion");
        radix_kir::validate(&program, &target).unwrap_or_else(|e| panic!("{}: {e:?}", target.id));
    }
}

#[test]
fn f32_floor_i64_boundaries_and_target_printers() {
    use radix_kir::Target;
    use radix_types::NumericWidth::{F32, I64};
    for (input, expected) in [
        (-0.25_f32, -1),
        (1.75, 1),
        (f32::from_bits(0x5eff_ffff), 9_223_371_487_098_961_920),
        (f32::from_bits(0x5f00_0000), -99),
        (f32::from_bits(0xdf00_0000), i64::MIN),
        (f32::from_bits(0xdf00_0001), -99),
        (f32::NAN, -99),
        (f32::INFINITY, -99),
    ] {
        let mut types = Types::new();
        let f32_ty = types.table.sized_numeric(Primitive::Float, F32);
        let i64_ty = types.sized(I64);
        let floor = types.interner.intern("floor");
        let mut body = Body::new();
        body.convert_via(
            cell(OUTPUT, 0),
            cell_operand(INPUT, 0),
            f32_ty,
            i64_ty,
            Some(int(-99)),
            vec![floor],
        );
        let outcome = run_kernel(
            &mut types,
            f32_ty,
            ScalarType::F32,
            &[i64::from(input.to_bits())],
            body,
        );
        assert_eq!(outcome.fault, None, "{input}");
        assert_eq!(outcome.out[0], expected, "{input}");
    }
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let mut types = Types::new();
        let f32_ty = types.table.sized_numeric(Primitive::Float, F32);
        let i64_ty = types.sized(I64);
        let input = types.tensor(f32_ty);
        let floor = types.interner.intern("floor");
        let mut body = Body::new();
        body.convert_via(
            cell(OUTPUT, 0),
            cell_operand(INPUT, 0),
            f32_ty,
            i64_ty,
            Some(int(-99)),
            vec![floor],
        );
        let program = lower_kernel_on(&mut types, input, CELLS, f32_ty, i64_ty, body, &target)
            .expect("lowering");
        radix_kir::validate(&program, &target).unwrap_or_else(|e| panic!("{}: {e:?}", target.id));
    }
}

#[test]
fn f32_i64_other_hints_remain_refused() {
    use radix_types::NumericWidth::{F32, I64};
    let mut types = Types::new();
    let f32_ty = types.table.sized_numeric(Primitive::Float, F32);
    let i64_ty = types.sized(I64);
    let ceil = types.interner.intern("ceil");
    let mut body = Body::new();
    body.convert_via(
        cell(OUTPUT, 0),
        cell_operand(INPUT, 0),
        f32_ty,
        i64_ty,
        Some(int(-99)),
        vec![ceil],
    );
    let error = lower_kernel(&mut types, f32_ty, i64_ty, body).expect_err("ceil remains refused");
    assert!(
        format!("{error:?}").contains("other than floor"),
        "{error:?}"
    );
}

#[test]
fn decimal_sqrt_lowers_for_metal_and_gpu_targets() {
    use radix_kir::Target;
    use radix_mir::MirCollectionOp;
    use radix_types::MirMathFunction;
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let mut types = Types::new();
        let d64 = types.sized(D64);
        let input = types.tensor(d64);
        let mut body = Body::new();
        body.round(
            cell(OUTPUT, 0),
            cell_operand(INPUT, 0),
            d64,
            MirCollectionOp::ScalarMath(MirMathFunction::Sqrt),
        );
        let program = lower_kernel_on(&mut types, input, CELLS, d64, d64, body, &target)
            .expect("decimal sqrt lowers");
        radix_kir::validate(&program, &target).unwrap_or_else(|e| panic!("{}: {e:?}", target.id));
    }
}

#[test]
fn decimal_sqrt_negative_faults() {
    use radix_kir::FAULT_FATAL_ARITHMETIC;
    use radix_mir::MirCollectionOp;
    use radix_types::MirMathFunction;
    for (input, expected) in [(200_000_000, Some(141_421_356)), (0, Some(0)), (-1, None)] {
        let mut types = Types::new();
        let d64 = types.sized(D64);
        let mut body = Body::new();
        body.round(
            cell(OUTPUT, 0),
            cell_operand(INPUT, 0),
            d64,
            MirCollectionOp::ScalarMath(MirMathFunction::Sqrt),
        );
        let program = lower_kernel(&mut types, d64, d64, body).expect("decimal sqrt lowers");
        let outcome = run_program(&program, ScalarType::I64, &[input], ScalarType::I64);
        if let Some(expected) = expected {
            assert_eq!(outcome.fault, None, "input {input}");
            assert_eq!(outcome.out[0], expected, "input {input}");
        } else {
            assert!(
                matches!(
                    outcome.fault,
                    Some(radix_kir_oracle::FaultKind::Explicit {
                        code: FAULT_FATAL_ARITHMETIC,
                        ..
                    })
                ),
                "expected fatal arithmetic fault, got {:?}",
                outcome.fault
            );
        }
    }
}

#[test]
fn decimal_sqrt_wide_product_rounds_at_operand_scale_and_faults() {
    use radix_kir::{FAULT_FATAL_ARITHMETIC, decimal as reference};
    use radix_mir::{MirBinOp, MirCollectionOp};
    use radix_types::MirMathFunction;
    // Scale-16 product `x * factor` stays non-scale-8 before `DecimalOp::Sqrt`.
    for (x, factor, expected) in [
        (2i64, 3i64, Some(2i64)),
        (2, 4, Some(3)),
        (1, 20_000_000, Some(4_472)),
        (-1, 1, None),
    ] {
        let product = reference::mul(reference::widen(x), reference::widen(factor));
        assert_ne!(product.scale, 8, "({x}, {factor}) must stay non-scale-8");
        let mut types = Types::new();
        let d64 = types.sized(D64);
        let mut body = Body::new();
        let wide = body.temp(d64);
        body.binary(
            radix_mir::MirPlace::temp(radix_mir::MirTempId(wide)),
            d64,
            MirBinOp::Mul,
            cell_operand(INPUT, 0),
            int(factor),
        );
        body.round(
            cell(OUTPUT, 0),
            temp(wide),
            d64,
            MirCollectionOp::ScalarMath(MirMathFunction::Sqrt),
        );
        let program = lower_kernel(&mut types, d64, d64, body).expect("wide decimal sqrt lowers");
        let outcome = run_program(&program, ScalarType::I64, &[x], ScalarType::I64);
        if let Some(expected) = expected {
            let want = reference::store(reference::sqrt(product));
            assert!(!want.bad);
            assert_eq!(want.value as i64, expected);
            assert_eq!(outcome.fault, None, "({x}, {factor})");
            assert_eq!(outcome.out[0], expected, "({x}, {factor})");
        } else {
            assert!(
                matches!(
                    outcome.fault,
                    Some(radix_kir_oracle::FaultKind::Explicit {
                        code: FAULT_FATAL_ARITHMETIC,
                        ..
                    })
                ),
                "expected fatal arithmetic fault, got {:?}",
                outcome.fault
            );
        }
    }
}

#[test]
fn decimal_sqrt_prints_on_ptx_and_other_decimal_math_refuses() {
    use radix_kir::Target;
    use radix_mir::MirCollectionOp;
    use radix_types::MirMathFunction;
    let mut types = Types::new();
    let d64 = types.sized(D64);
    let mut body = Body::new();
    body.round(
        cell(OUTPUT, 0),
        cell_operand(INPUT, 0),
        d64,
        MirCollectionOp::ScalarMath(MirMathFunction::Sin),
    );
    let error =
        lower_kernel(&mut types, d64, d64, body).expect_err("decimal sin must remain refused");
    assert!(format!("{error:?}").contains("not a float"));

    let target = Target::nvptx_sm80();
    let input = types.tensor(d64);
    let mut body = Body::new();
    body.round(
        cell(OUTPUT, 0),
        cell_operand(INPUT, 0),
        d64,
        MirCollectionOp::ScalarMath(MirMathFunction::Sqrt),
    );
    let program = lower_kernel_on(&mut types, input, CELLS, d64, d64, body, &target).unwrap();
    radix_kir::validate(&program, &target).expect("NVPTX decimal sqrt KIR validates");
}
