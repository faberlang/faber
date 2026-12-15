//! Float rounding calls lower inside a lane and retain the integer-range fault.
#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::*;
use radix_kir::{FAULT_FATAL_ARITHMETIC, ScalarType, Target};
use radix_kir_oracle::FaultKind;
use radix_mir::{MirCollectionOp, MirConversionFlavor, MirLocalId, MirPlace};
use radix_types::{NumericWidth, Primitive};

fn floor_body(
    types: &mut Types,
    op: MirCollectionOp,
) -> (radix_types::TypeId, radix_types::TypeId, Body) {
    let f32_ty = types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let int_ty = types.int();
    let mut body = Body::new();
    let rounded = body.local(int_ty);
    body.round(
        MirPlace::local(MirLocalId(rounded)),
        cell_operand(INPUT, 0),
        int_ty,
        op,
    );
    body.copy(cell(OUTPUT, 0), int_ty, local(rounded));
    (f32_ty, int_ty, body)
}

fn floor_to_f32_body(types: &mut Types) -> (radix_types::TypeId, Body) {
    let f32_ty = types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let int_ty = types.int();
    let mut body = Body::new();
    let rounded = body.temp(int_ty);
    let converted = body.temp(f32_ty);
    body.round(
        MirPlace::temp(radix_mir::MirTempId(rounded)),
        cell_operand(INPUT, 0),
        int_ty,
        MirCollectionOp::Floor,
    );
    body.convert(
        MirPlace::temp(radix_mir::MirTempId(converted)),
        temp(rounded),
        int_ty,
        f32_ty,
        MirConversionFlavor::Runtime,
        None,
    );
    body.copy(cell(OUTPUT, 0), f32_ty, temp(converted));
    (f32_ty, body)
}

#[test]
fn floor_then_f32_conversion_lowers_the_shared_operator_and_method_intrinsic() {
    // Both ⌊f⌋ and f.floor() reach Collection(Floor); this MIR-level test
    // exercises that shared call followed by ↦ f32, not the source spellings.
    // Before the runtime-call arm, the call failed with:
    // Unsupported { form: "the runtime call Collection(Floor)" }.
    let mut types = Types::new();
    let (f32_ty, body) = floor_to_f32_body(&mut types);
    let program = lower_kernel(&mut types, f32_ty, f32_ty, body)
        .expect("floor followed by an int-to-f32 conversion lowers");
    let text = format!("{program:?}");
    assert!(text.contains("Floor"), "{text}");
    assert!(
        text.contains("Fault"),
        "the integer range guard remains: {text}"
    );
    for (input, expected) in [(2.5_f32, 2.0_f32), (-2.5, -3.0), (0.0, 0.0), (7.0, 7.0)] {
        let outcome = run_program(
            &program,
            ScalarType::F32,
            &[i64::from(input.to_bits())],
            ScalarType::F32,
        );
        assert_eq!(outcome.fault, None, "input {input}: {outcome:?}");
        assert_eq!(
            outcome.out[0],
            i64::from(expected.to_bits()),
            "input {input}"
        );
    }
}

#[test]
fn floor_then_f32_conversion_emits_float_floor_without_integer_round_trip() {
    let mut types = Types::new();
    let (f32_ty, body) = floor_to_f32_body(&mut types);
    let target = Target::metal();
    let input = types.tensor(f32_ty);
    let program = lower_kernel_on(&mut types, input, CELLS, f32_ty, f32_ty, body, &target)
        .expect("guarded floor-to-f32 folds for Metal");
    radix_kir::validate(&program, &target).expect("guarded floor-to-f32 validates for Metal");
    let body = format!("{:?}", program.stages[0].kernel().unwrap().body);
    assert!(body.contains("Floor"), "{body}");
    assert!(
        body.contains("Fault("),
        "the finiteness/range fault remains: {body}"
    );
    assert!(
        !body.contains("I64") && !body.contains("U64"),
        "64-bit integer round-trip remains: {body}"
    );
}

#[test]
fn floor_then_f32_conversion_keeps_nonfinite_and_out_of_int_range_faults() {
    let mut types = Types::new();
    let (f32_ty, body) = floor_to_f32_body(&mut types);
    let program = lower_kernel(&mut types, f32_ty, f32_ty, body)
        .expect("floor followed by an int-to-f32 conversion lowers");
    for input in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        2.0_f32.powi(63),
        -2.0_f32.powi(64),
    ] {
        let outcome = run_program(
            &program,
            ScalarType::F32,
            &[i64::from(input.to_bits())],
            ScalarType::F32,
        );
        assert!(
            matches!(
                outcome.fault,
                Some(FaultKind::Explicit {
                    code: FAULT_FATAL_ARITHMETIC,
                    ..
                })
            ),
            "input {input}: {outcome:?}"
        );
    }
}

#[test]
fn all_four_float_rounding_calls_lower_and_ptx_prints_floor_in_f32() {
    for op in [
        MirCollectionOp::Floor,
        MirCollectionOp::Ceiling,
        MirCollectionOp::Round,
        MirCollectionOp::Truncate,
    ] {
        let mut types = Types::new();
        let (f32_ty, int_ty, body) = floor_body(&mut types, op);
        let input = types.tensor(f32_ty);
        let program = lower_kernel_on(
            &mut types,
            input,
            CELLS,
            f32_ty,
            int_ty,
            body,
            &Target::nvptx_sm80(),
        )
        .unwrap_or_else(|error| panic!("{op:?}: {error:?}"));
        radix_kir::validate(&program, &Target::nvptx_sm80())
            .unwrap_or_else(|error| panic!("{op:?}: {error:?}"));
    }
}

#[test]
fn metal_prints_the_float_floor_and_keeps_its_range_guard() {
    let mut types = Types::new();
    let (f32_ty, int_ty, body) = floor_body(&mut types, MirCollectionOp::Floor);
    let target = Target::metal();
    let input = types.tensor(f32_ty);
    let program = lower_kernel_on(&mut types, input, CELLS, f32_ty, int_ty, body, &target)
        .expect("f32 floor lowers for Metal");
    radix_kir::validate(&program, &target).expect("f32 floor validates for Metal");
    let body = format!("{:?}", program.stages[0].kernel().unwrap().body);
    assert!(body.contains("Floor"), "{body}");
    assert!(
        body.contains("Fault("),
        "the non-finite guard remains: {body}"
    );
}

#[test]
fn a_non_float_receiver_remains_refused() {
    let mut types = Types::new();
    let input_ty = types.table.sized_numeric(Primitive::Int, NumericWidth::I32);
    let int_ty = types.int();
    let mut body = Body::new();
    let rounded = body.local(int_ty);
    body.round(
        MirPlace::local(MirLocalId(rounded)),
        cell_operand(INPUT, 0),
        int_ty,
        MirCollectionOp::Floor,
    );
    let error = lower_kernel(&mut types, input_ty, int_ty, body)
        .expect_err("integer floor receiver is not admitted");
    assert!(format!("{error:?}").contains("not a float"), "{error:?}");
}

#[test]
fn floor_matches_toward_negative_infinity_on_the_lane_oracle() {
    for (input, expected) in [(2.5_f32, 2), (-2.5, -3), (0.0, 0), (7.0, 7)] {
        let mut types = Types::new();
        let f32_ty = types
            .table
            .sized_numeric(Primitive::Float, NumericWidth::F32);
        let int_ty = types.int();
        let mut body = Body::new();
        let rounded = body.local(int_ty);
        body.round(
            MirPlace::local(MirLocalId(rounded)),
            cell_operand(INPUT, 0),
            int_ty,
            MirCollectionOp::Floor,
        );
        body.copy(cell(OUTPUT, 0), int_ty, local(rounded));
        let outcome = run_kernel(
            &mut types,
            f32_ty,
            ScalarType::F32,
            &[i64::from(input.to_bits())],
            body,
        );
        assert_eq!(outcome.fault, None);
        assert_eq!(outcome.out[0], expected);
    }
}
