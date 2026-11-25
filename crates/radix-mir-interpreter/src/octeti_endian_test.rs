//! Runner pins for bytes window ↦ sized int via be/le.

use super::*;
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlockId, MirFunction, MirFunctionId, MirProgram, MirType, MirValidationContext,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeId, TypeTable};

fn eval_float_bytes(bytes: Vec<u8>, hint: &str, width: NumericWidth) -> Result<Value, RunnerError> {
    let mut type_table = TypeTable::new();
    let _target_ty = type_table.sized_numeric(Primitive::Fractus, width);
    let mut interner = Interner::new();
    let hint_sym = interner.intern(hint);
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![],
        return_ty: MirType::semantic(TypeId(0)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    let mut host = crate::host::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &type_table, &interner, &mut host);
    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    runner.convert_to_fractus(
        Value::Octeti(bytes),
        &[hint_sym],
        width,
        None,
        Span::default(),
    )
}

#[test]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn bytes_endian_le_f32_preserves_noncanonical_bits() {
    let result =
        eval_float_bytes(vec![0xde, 0xad, 0xbe, 0xef], "le", NumericWidth::F32).expect("le f32");
    let Value::Float(value) = result else {
        panic!("expected float result");
    };
    assert_eq!((value as f32).to_bits(), 0xefbe_adde);
}

/// A throwaway function frame for the value-level round-trip helpers.
fn throwaway_program() -> MirProgram {
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![],
        return_ty: MirType::semantic(TypeId(0)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    program
}

/// Byte width of one endian scalar (`W ↦ octeti<N>` capacity).
fn endian_scalar_bytes(width: NumericWidth) -> u64 {
    match width {
        NumericWidth::I16 | NumericWidth::U16 => 2,
        NumericWidth::I32 | NumericWidth::U32 | NumericWidth::F32 => 4,
        NumericWidth::I64 | NumericWidth::U64 | NumericWidth::F64 => 8,
        _ => panic!("not an endian scalar width: {width:?}"),
    }
}

/// `W ↦ octeti<N> via hint`: encode one scalar as its own bytes.
fn encode_scalar(value: Value, width: NumericWidth, hint: &str) -> Vec<u8> {
    let mut type_table = TypeTable::new();
    let source_ty = match width {
        NumericWidth::F32 | NumericWidth::F64 => {
            type_table.sized_numeric(Primitive::Fractus, width)
        }
        _ => type_table.sized_numeric(Primitive::Numerus, width),
    };
    let capacity = type_table.intern_index(IndexExpr::Literal(endian_scalar_bytes(width)));
    let mut interner = Interner::new();
    let hint_sym = interner.intern(hint);
    let context = MirValidationContext::new(&type_table);
    let program = throwaway_program();
    let mut host = crate::host::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &type_table, &interner, &mut host);
    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    let encoded = runner
        .convert_scalar_to_bounded_octeti(value, source_ty, capacity, &[hint_sym], Span::default())
        .expect("scalar write to bounded octeti");
    let Value::Octeti(bytes) = encoded else {
        panic!("expected octeti encode, got {encoded:?}");
    };
    bytes
}

/// `octeti<N> via hint ↦ W`: decode bytes with the bytes scalar reader.
fn decode_scalar(bytes: Vec<u8>, width: NumericWidth, hint: &str) -> Value {
    let type_table = TypeTable::new();
    let mut interner = Interner::new();
    let hint_sym = interner.intern(hint);
    let context = MirValidationContext::new(&type_table);
    let program = throwaway_program();
    let mut host = crate::host::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &type_table, &interner, &mut host);
    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    let decoded = match width {
        NumericWidth::F32 | NumericWidth::F64 => runner.convert_to_fractus(
            Value::Octeti(bytes),
            &[hint_sym],
            width,
            None,
            Span::default(),
        ),
        _ => runner.convert_to_numerus_from(
            Value::Octeti(bytes),
            TypeId(0),
            &[hint_sym],
            width,
            None,
            Span::default(),
        ),
    };
    decoded.expect("octeti read to scalar")
}

/// Float bit pattern → carrier → bytes → carrier → float bit pattern.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn round_trip_float(bits_in: u64, width: NumericWidth, hint: &str) -> u64 {
    let value = match width {
        NumericWidth::F32 => f64::from(f32::from_bits(
            u32::try_from(bits_in).expect("f32 pattern fits 32 bits"),
        )),
        NumericWidth::F64 => f64::from_bits(bits_in),
        _ => panic!("not a float width: {width:?}"),
    };
    let encoded = encode_scalar(Value::Float(value), width, hint);
    let Value::Float(decoded) = decode_scalar(encoded, width, hint) else {
        panic!("expected float decode");
    };
    match width {
        NumericWidth::F32 => u64::from((decoded as f32).to_bits()),
        NumericWidth::F64 => decoded.to_bits(),
        _ => panic!("not a float width: {width:?}"),
    }
}

#[test]
fn scalar_bytes_roundtrip_f32_bit_patterns() {
    let cases = [
        (0x0000_0000_u64, "+0.0"),
        (0x8000_0000, "-0.0"),
        (0x7f80_0000, "+inf"),
        (0xff80_0000, "-inf"),
        (0x0000_0001, "smallest subnormal"),
        (0x007f_ffff, "largest subnormal"),
        (0x7f7f_ffff, "f32::MAX"),
        (0x7fc0_0001, "quiet NaN payload"),
        (0xffc0_1234, "negative quiet NaN"),
    ];
    for hint in ["le", "be"] {
        for (bits, name) in cases {
            assert_eq!(
                round_trip_float(bits, NumericWidth::F32, hint),
                bits,
                "f32 {name} via {hint}"
            );
        }
    }
}

#[test]
fn scalar_bytes_roundtrip_f64_bit_patterns() {
    let cases = [
        (0x0000_0000_0000_0000_u64, "+0.0"),
        (0x8000_0000_0000_0000, "-0.0"),
        (0x7ff0_0000_0000_0000, "+inf"),
        (0xfff0_0000_0000_0000, "-inf"),
        (0x0000_0000_0000_0001, "smallest subnormal"),
        (0x7fef_ffff_ffff_ffff, "f64::MAX"),
        (0x7ff8_0000_0000_0001, "quiet NaN payload"),
        (0xfff8_0000_dead_beef, "negative quiet NaN"),
    ];
    for hint in ["le", "be"] {
        for (bits, name) in cases {
            assert_eq!(
                round_trip_float(bits, NumericWidth::F64, hint),
                bits,
                "f64 {name} via {hint}"
            );
        }
    }
}
