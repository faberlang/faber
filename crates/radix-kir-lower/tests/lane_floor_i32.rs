//! Recovered binary32 floor casts preserve the i32 range at both GPU targets.
#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::*;
use radix_kir::{Program, ScalarType, Target};
use radix_types::{NumericWidth, Primitive};

fn kernel_with_fallback(target: &Target, fallback: i64) -> Program {
    kernel(target, Some(fallback), None, false)
}

fn kernel(
    target: &Target,
    fallback: Option<i64>,
    constant: Option<f64>,
    narrow_output: bool,
) -> Program {
    let mut types = Types::new();
    let source = types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let dest = types.sized(NumericWidth::I32);
    let tensor = types.tensor(source);
    let output = if narrow_output { dest } else { types.int() };
    let floor = types.interner.intern("floor");
    let mut body = Body::new();
    let output_tensor = types.tensor(output);
    for (id, ty) in [(INPUT, tensor), (OUTPUT, output_tensor)] {
        body.locals.push(radix_mir::MirLocal {
            id: radix_mir::MirLocalId(id),
            name: None,
            ty: mir(ty),
            mutable: true,
            span: radix_lexer::Span::default(),
        });
    }
    let fallback = if let Some(fallback) = fallback {
        int(fallback)
    } else {
        let local_id = body.local(output);
        body.convert_via(
            radix_mir::MirPlace::local(radix_mir::MirLocalId(local_id)),
            cell_operand(INPUT, 1),
            source,
            output,
            Some(int(-42)),
            vec![floor],
        );
        local(local_id)
    };
    body.convert_via(
        cell(OUTPUT, 0),
        constant.map_or_else(
            || cell_operand(INPUT, 0),
            |value| radix_mir::MirOperand::Constant(radix_mir::MirConstant::Float(value)),
        ),
        source,
        dest,
        Some(fallback),
        vec![floor],
    );
    lower_kernel_on(&mut types, tensor, CELLS, source, output, body, target).expect("lowering")
}

#[test]
fn recovered_f32_floor_i32() {
    for target in [Target::metal(), Target::nvptx_sm80()] {
        let program = kernel_with_fallback(&target, -99);
        for (x, expected) in [
            (-0.25_f32, -1),
            (1.75, 1),
            (0.0, 0),
            (f32::from_bits(1), 0),
            (f32::from_bits(0x8000_0001), -1),
            (f32::from_bits(0xcf00_0001), -99),
            (f32::from_bits(0xcf00_0000), -2147483648),
            (f32::from_bits(0xceff_ffff), -2147483520),
            (f32::from_bits(0x4eff_ffff), 2147483520),
            (f32::from_bits(0x4f00_0000), -99),
            (f32::from_bits(0x4f00_0001), -99),
            (f32::NAN, -99),
            (f32::INFINITY, -99),
            (f32::NEG_INFINITY, -99),
        ] {
            let result = run_program(
                &program,
                ScalarType::F32,
                &[i64::from(x.to_bits())],
                ScalarType::I64,
            );
            assert_eq!(result.fault, None, "{} {x}", target.id);
            assert_eq!(result.out[0], expected, "{} {x}", target.id);
        }
        radix_kir::validate(&program, &target).expect("KIR validates");
    }
}

#[test]
fn dynamic_fallback_preserves_the_full_carrier() {
    for target in [Target::metal(), Target::nvptx_sm80()] {
        let program = kernel(&target, None, None, false);
        for (input, fallback, expected) in [
            (f32::NAN, -12.25_f32, -13),
            (f32::INFINITY, 5_000_000_000.0_f32, 5_000_000_000),
            (1.75_f32, 5_000_000_000.0_f32, 1),
        ] {
            let result = run_program(
                &program,
                ScalarType::F32,
                &[i64::from(input.to_bits()), i64::from(fallback.to_bits())],
                ScalarType::I64,
            );
            assert_eq!(result.fault, None);
            assert_eq!(result.out[0], expected);
        }
    }
}

#[test]
fn wide_fallback_keeps_its_original_value() {
    for target in [Target::metal(), Target::nvptx_sm80()] {
        let program = kernel_with_fallback(&target, 5_000_000_000);
        let result = run_program(
            &program,
            ScalarType::F32,
            &[i64::from(f32::NAN.to_bits())],
            ScalarType::I64,
        );
        assert_eq!(result.fault, None);
        assert_eq!(result.out[0], 5_000_000_000);
        radix_kir::validate(&program, &target).expect("KIR validates");
    }
}

#[test]
fn proven_finite_literal_elides_fallback_check() {
    for target in [Target::metal(), Target::nvptx_sm80()] {
        for (value, expected) in [(12.25, 12), (-0.25, -1), (-2147483648.0, -2147483648)] {
            let program = kernel(&target, Some(-99), Some(value), false);
            let result = run_program(&program, ScalarType::F32, &[], ScalarType::I64);
            assert_eq!(result.fault, None);
            assert_eq!(result.out[0], expected);
            radix_kir::validate(&program, &target).expect("KIR validates");
            let body = format!("{:?}", program.stages[0].kernel().unwrap().body);
            assert!(!body.contains("-99"), "{body}");
            assert!(!body.contains("Select"), "{body}");
        }
        for value in [f64::NAN, f64::INFINITY, 2147483648.0, -2147483904.0] {
            let program = kernel(&target, Some(-99), Some(value), false);
            let result = run_program(&program, ScalarType::F32, &[], ScalarType::I64);
            assert_eq!(result.fault, None);
            assert_eq!(result.out[0], -99, "{value}");
        }
    }
}

#[test]
fn recovered_cast_to_i32_storage_is_word_width() {
    for target in [Target::metal(), Target::nvptx_sm80()] {
        let program = kernel(&target, Some(-99), None, true);
        let result = run_program(
            &program,
            ScalarType::F32,
            &[i64::from((-1.5_f32).to_bits())],
            ScalarType::I32,
        );
        assert_eq!(result.fault, None);
        assert_eq!(result.out[0] as u32 as i32, -2);
        radix_kir::validate(&program, &target).unwrap();
    }
}

#[test]
fn dynamic_word_fallback_uses_word_select() {
    for target in [Target::metal(), Target::nvptx_sm80()] {
        let program = kernel(&target, None, None, true);
        for (input, fallback, expected) in [(f32::NAN, -12.25_f32, -13), (1.75, -12.25, 1)] {
            let result = run_program(
                &program,
                ScalarType::F32,
                &[i64::from(input.to_bits()), i64::from(fallback.to_bits())],
                ScalarType::I32,
            );
            assert_eq!(result.fault, None);
            assert_eq!(result.out[0] as u32 as i32, expected);
        }
        radix_kir::validate(&program, &target).unwrap();
    }
}

fn clamped_kernel(
    target: &Target,
    finite: bool,
    lo: f64,
    hi: f64,
    overwrite: bool,
    narrow_output: bool,
) -> Program {
    use radix_mir::{
        MirCollectionOp, MirIntrinsic, MirRuntimeCall, MirStatement, MirStatementKind,
    };
    let mut types = Types::new();
    let float = types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let word = types.sized(NumericWidth::I32);
    let input = if finite { word } else { float };
    let tensor = types.tensor(input);
    let output = if narrow_output { word } else { types.int() };
    let floor = types.interner.intern("floor");
    let mut body = Body::new();
    let out_tensor = types.tensor(output);
    for (id, ty) in [(INPUT, tensor), (OUTPUT, out_tensor)] {
        body.locals.push(radix_mir::MirLocal {
            id: radix_mir::MirLocalId(id),
            name: None,
            ty: mir(ty),
            mutable: true,
            span: Default::default(),
        });
    }
    let source = body.local(float);
    let lower = body.local(float);
    let upper = body.local(float);
    let place = |id| radix_mir::MirPlace::local(radix_mir::MirLocalId(id));
    if finite {
        body.convert(
            place(source),
            cell_operand(INPUT, 0),
            input,
            float,
            radix_mir::MirConversionFlavor::Runtime,
            None,
        );
    } else {
        body.copy(place(source), float, cell_operand(INPUT, 0));
    }
    let lit = |v| radix_mir::MirOperand::Constant(radix_mir::MirConstant::Float(v));
    for (dest, op, left, right) in [
        (lower, MirCollectionOp::Maximum, local(source), lit(lo)),
        (upper, MirCollectionOp::Minimum, local(lower), lit(hi)),
    ] {
        body.statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(place(dest)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(op),
                    args: vec![left, right],
                    return_ty: mir(float),
                },
            },
            span: Default::default(),
        });
    }
    if overwrite {
        body.copy(place(upper), float, cell_operand(INPUT, 0));
    }
    body.convert_via(
        cell(OUTPUT, 0),
        local(upper),
        float,
        word,
        Some(int(-99)),
        vec![floor],
    );
    lower_kernel_on(&mut types, tensor, CELLS, input, output, body, target).unwrap()
}

#[test]
fn bounded_finite_clamp_elides_recovery_but_nan_clamp_does_not() {
    for target in [Target::metal(), Target::nvptx_sm80()] {
        let proven = clamped_kernel(&target, true, 0.0, 64.0, false, false);
        for (input, expected) in [(-10, 0), (23, 23), (100, 64)] {
            let result = run_program(&proven, ScalarType::I32, &[input], ScalarType::I64);
            assert_eq!(result.fault, None);
            assert_eq!(result.out[0], expected);
        }
        radix_kir::validate(&proven, &target).unwrap();
        let body = format!("{:?}", proven.stages[0].kernel().unwrap().body);
        assert!(!body.contains("-99"), "{body}");
        let unknown = clamped_kernel(&target, false, 0.0, 64.0, false, false);
        for (input, expected) in [
            (f32::NAN, -99),
            (f32::INFINITY, 64),
            (f32::NEG_INFINITY, 0),
            (3.5, 3),
        ] {
            let result = run_program(
                &unknown,
                ScalarType::F32,
                &[i64::from(input.to_bits())],
                ScalarType::I64,
            );
            assert_eq!(result.fault, None);
            assert_eq!(result.out[0], expected);
        }
        radix_kir::validate(&unknown, &target).unwrap();
        let body = format!("{:?}", unknown.stages[0].kernel().unwrap().body);
        assert!(body.contains("-99"), "{body}");
    }
}

#[test]
fn finite_clamp_at_i32_upper_exclusive_bound_retains_recovery() {
    for target in [Target::metal(), Target::nvptx_sm80()] {
        let program = clamped_kernel(&target, true, -2147483648.0, 2147483648.0, false, false);
        for (input, expected) in [(i32::MIN, i64::from(i32::MIN)), (i32::MAX, -99)] {
            let result = run_program(
                &program,
                ScalarType::I32,
                &[i64::from(input)],
                ScalarType::I64,
            );
            assert_eq!(result.fault, None);
            assert_eq!(result.out[0], expected);
        }
        radix_kir::validate(&program, &target).unwrap();
        assert!(format!("{:?}", program.stages[0].kernel().unwrap().body).contains("-99"));
    }
}

#[test]
fn overwritten_clamp_is_not_a_range_proof() {
    for target in [Target::metal(), Target::nvptx_sm80()] {
        let program = clamped_kernel(&target, true, 0.0, 64.0, true, false);
        let result = run_program(
            &program,
            ScalarType::I32,
            &[i64::from(i32::MAX)],
            ScalarType::I64,
        );
        assert_eq!(result.fault, None);
        assert_eq!(result.out[0], -99);
        radix_kir::validate(&program, &target).unwrap();
        assert!(format!("{:?}", program.stages[0].kernel().unwrap().body).contains("-99"));
    }
}

#[test]
fn word_typed_temporary_fallback_is_not_assumed_narrow() {
    for target in [Target::metal(), Target::nvptx_sm80()] {
        let mut types = Types::new();
        let float = types
            .table
            .sized_numeric(Primitive::Float, NumericWidth::F32);
        let word = types.sized(NumericWidth::I32);
        let output = types.int();
        let tensor = types.tensor(float);
        let floor = types.interner.intern("floor");
        let mut body = Body::new();
        let out_tensor = types.tensor(output);
        for (id, ty) in [(INPUT, tensor), (OUTPUT, out_tensor)] {
            body.locals.push(radix_mir::MirLocal {
                id: radix_mir::MirLocalId(id),
                name: None,
                ty: mir(ty),
                mutable: true,
                span: Default::default(),
            });
        }
        let tmp = body.temp(word);
        body.copy(
            radix_mir::MirPlace::temp(radix_mir::MirTempId(tmp)),
            word,
            int(5_000_000_000),
        );
        body.convert_via(
            cell(OUTPUT, 0),
            cell_operand(INPUT, 0),
            float,
            word,
            Some(radix_mir::MirOperand::Place(radix_mir::MirPlace::temp(
                radix_mir::MirTempId(tmp),
            ))),
            vec![floor],
        );
        let program =
            lower_kernel_on(&mut types, tensor, CELLS, float, output, body, &target).unwrap();
        let result = run_program(
            &program,
            ScalarType::F32,
            &[i64::from(f32::NAN.to_bits())],
            ScalarType::I64,
        );
        assert_eq!(result.fault, None);
        assert_eq!(result.out[0], 5_000_000_000);
    }
}

#[test]
fn proven_clamp_to_word_storage_has_no_wide_cast() {
    for target in [Target::metal(), Target::nvptx_sm80()] {
        let program = clamped_kernel(&target, true, 0.0, 64.0, false, true);
        let result = run_program(&program, ScalarType::I32, &[42], ScalarType::I32);
        assert_eq!(result.fault, None);
        assert_eq!(result.out[0], 42);
        radix_kir::validate(&program, &target).unwrap();
    }
}
