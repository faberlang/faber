//! S07-12 equality test: the runner's observable decimal behavior is
//! `radix_codegen_shared::decimal` — the one carrier-math copy — on the same
//! boundary texts (round-half-even midpoints, width-scale overflow, the
//! >=39-digit parse wrap, a beyond-i128 divisor, malformed text).

use crate::value::{Value, decimal_scale_factor, round_half_even_quotient};
use crate::{Runner, RunnerError};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlockId, MirConversion, MirConversionFlavor, MirFunction, MirFunctionId, MirProgram,
    MirType, MirValidationContext,
};
use radix_types::{NumericWidth, Primitive, Type, TypeTable};

fn run_text_to_decimal(text: &str, width: NumericWidth) -> Result<Value, RunnerError> {
    let mut types = TypeTable::new();
    let source_ty = types.intern(Type::Primitive(Primitive::String));
    let target_ty = types.intern(Type::SizedNumeric(Primitive::Int, width));
    let interner = Interner::new();
    let context = MirValidationContext::new(&types);
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![],
        return_ty: MirType::semantic(target_ty),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    let mut host = crate::host::BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    let conversion = MirConversion {
        store: None,
        flavor: MirConversionFlavor::Runtime,
        source_ty: MirType::semantic(source_ty),
        target_ty: MirType::semantic(target_ty),
        params: vec![],
        recovery: None,
        recovery_block: None,
        struct_defaults: vec![],
    };
    runner.eval_runtime_convert(
        &conversion,
        Value::Str(text.to_owned().into()),
        Span::default(),
    )
}

#[test]
fn runner_text_to_decimal_agrees_with_shared_decimal_on_boundary_texts() {
    let cases: &[(&str, NumericWidth)] = &[
        // Round-half-even midpoints at the d64 scale.
        ("2.0000000005", NumericWidth::D64),
        ("2.0000000015", NumericWidth::D64),
        ("-2.0000000015", NumericWidth::D64),
        ("0.0000000005", NumericWidth::D64),
        ("0.00000000015", NumericWidth::D64),
        // Plain carriers.
        ("4.2", NumericWidth::D64),
        ("1e-3", NumericWidth::D64),
        // Width-scale overflow: the shared tier's `None` is the runner's
        // explicit conversion error.
        ("1e40", NumericWidth::D64),
        ("2e29", NumericWidth::D64),
        // The >=39-digit parse wrap (S07-1b sibling boundary): a mantissa
        // beyond i128 is an explicit failure on both tiers.
        ("340282366920938463463374607431768211456", NumericWidth::D64),
        // A beyond-i128 divisor rounds to the shared tier's reasoned zero.
        ("1e-100", NumericWidth::D64),
        // Malformed text fails on both tiers.
        ("4.2eX", NumericWidth::D64),
    ];

    for (text, width) in cases {
        let observed = run_text_to_decimal(text, *width);
        match radix_codegen_shared::decimal::decimal_text_to_carrier(text, *width) {
            Some(expected) => assert_eq!(
                observed.unwrap_or_else(|err| panic!("text {text:?} at {width:?}: {err:?}")),
                Value::Int(expected),
                "text {text:?} at {width:?}: runner must yield the shared tier's carrier"
            ),
            None => assert!(
                observed.is_err(),
                "text {text:?} at {width:?}: shared tier fails explicitly, so must the runner"
            ),
        }
    }
}

#[test]
fn runner_decimal_helper_symbols_agree_with_the_shared_crate() {
    // `crate::value` re-exports the shared symbols (S07-12); the runner-visible
    // helpers and the shared crate agree on every boundary input, including
    // the checked-overflow `None`s.
    for width in [NumericWidth::D64, NumericWidth::I32] {
        assert_eq!(
            decimal_scale_factor(width),
            radix_codegen_shared::decimal::decimal_scale_factor(width),
            "scale factor must be the shared crate's for {width:?}"
        );
    }
    for (numerator, denominator) in [
        (5_i128, 2_i128),
        (7, 2),
        (-5, 2),
        (-7, 2),
        (6, 2),
        (1, 0),
        (i128::MAX, 2),
    ] {
        assert_eq!(
            round_half_even_quotient(numerator, denominator),
            radix_codegen_shared::decimal::round_half_even_quotient(numerator, denominator),
            "quotient must be the shared crate's for {numerator}/{denominator}"
        );
    }
}

#[test]
fn decimal_to_bits_bitcast_traps_on_carrier_overflow() {
    use radix_types::BitsWidth;

    let run_dec_to_bits = |value: Value,
                           dec_width: NumericWidth,
                           bits_width: BitsWidth|
     -> Result<Value, RunnerError> {
        let mut types = TypeTable::new();
        let source_ty = types.intern(Type::SizedNumeric(Primitive::Int, dec_width));
        let target_ty = types.intern(Type::Bits(bits_width));
        let interner = Interner::new();
        let context = MirValidationContext::new(&types);
        let mut program = MirProgram::new();
        program.functions.push(MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![],
            blocks: vec![],
            return_ty: MirType::semantic(target_ty),
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        });
        let mut host = crate::host::BufferHost::default();
        let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
        runner.push_frame(MirFunctionId(0), MirBlockId(0));
        let conversion = MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty: MirType::semantic(source_ty),
            target_ty: MirType::semantic(target_ty),
            params: vec![],
            recovery: None,
            recovery_block: None,
            struct_defaults: vec![],
        };
        runner.eval_runtime_convert(&conversion, value, Span::default())
    };

    let dec8_2 = NumericWidth::decimal_bits(8, 2).expect("decimal[8, 2]");
    // In-range: -0.01 (carrier -1) -> 0xff in b8.
    let ok_b8 = run_dec_to_bits(Value::Dec(-1, 2), dec8_2, BitsWidth::B8).expect("in-range b8");
    assert_eq!(ok_b8, Value::UInt(0xff));

    // Overflowing unstored intermediate: 1.00 + 0.50 = 1.50 (carrier 150 > 127) must trap cleanly.
    let err_b8 = run_dec_to_bits(Value::Dec(150, 2), dec8_2, BitsWidth::B8)
        .expect_err("1.50 -> b8 must trap on carrier overflow");
    assert_eq!(err_b8.code, radix_mir_values::RUNNER_CODE_INTERNAL);

    // Overflowing d64 intermediate (narrow i128 and wide Magnus) -> b64 must trap cleanly.
    let err_d64_narrow = run_dec_to_bits(
        Value::Dec(i128::from(i64::MAX) + 1, 8),
        NumericWidth::D64,
        BitsWidth::B64,
    )
    .expect_err("i64::MAX + 1 at scale 8 -> b64 must trap");
    assert_eq!(err_d64_narrow.code, radix_mir_values::RUNNER_CODE_INTERNAL);

    let big = handroll::Magnus::from_i128(i128::MAX) * handroll::Magnus::from_i128(i128::MAX);
    let err_d64_wide = run_dec_to_bits(
        Value::DecWide(std::rc::Rc::new(big), 0),
        NumericWidth::D64,
        BitsWidth::B64,
    )
    .expect_err("wide Magnus decimal -> b64 must trap");
    assert_eq!(err_d64_wide.code, radix_mir_values::RUNNER_CODE_INTERNAL);
}
