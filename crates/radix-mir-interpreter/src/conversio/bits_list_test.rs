//! Runner parity for endian regrouping through array and primitive byte carriers.
//!
//! Both representations must preserve fixed-width patterns, including floating
//! payloads, and route incomplete target elements through the same failure.

use crate::host::BufferHost;
use crate::{Runner, RunnerError, Value};
use radix_lexer::{Interner, Span};
use radix_mir::{MirConversion, MirConversionFlavor, MirProgram, MirType, MirValidationContext};
use radix_types::{BitsWidth, NumericWidth, Primitive, Type, TypeTable};
use std::cell::RefCell;
use std::rc::Rc;

fn element_type(types: &mut TypeTable, width: NumericWidth) -> radix_types::TypeId {
    let primitive = match width {
        NumericWidth::F32 | NumericWidth::F64 => Primitive::Float,
        _ => Primitive::Int,
    };
    types.sized_numeric(primitive, width)
}

fn byte_list(bytes: &[u8]) -> Value {
    Value::Array(Rc::new(RefCell::new(
        bytes.iter().map(|b| Value::UInt(u64::from(*b))).collect(),
    )))
}

fn list_bytes(value: &Value) -> Vec<u8> {
    if let Value::Bytes(bytes) = value {
        return bytes.to_vec();
    }
    let Value::Array(cell) = value else {
        panic!("expected a list, got {value:?}");
    };
    cell.borrow()
        .iter()
        .map(|item| match item {
            Value::UInt(b) => u8::try_from(*b).expect("byte pattern"),
            other => panic!("expected a byte pattern, got {other:?}"),
        })
        .collect()
}

/// `bytes ↦ lista<element> via hint`.
fn bytes_to_list(bytes: &[u8], element: NumericWidth, hint: &str) -> Result<Value, RunnerError> {
    let mut types = TypeTable::new();
    let b8 = types.intern(Type::Bits(BitsWidth::B8));
    let source = types.intern(Type::Array(b8));
    let element = element_type(&mut types, element);
    let target = types.intern(Type::Array(element));
    let array = convert(&types, byte_list(bytes), source, target, hint);
    let primitive = convert(
        &types,
        Value::Bytes(bytes.to_vec().into()),
        types.primitive(Primitive::Bytes),
        target,
        hint,
    );
    match (&array, &primitive) {
        (Ok(array), Ok(primitive)) => {
            let array = elements(array);
            let primitive = elements(primitive);
            assert_eq!(array.len(), primitive.len());
            for (array, primitive) in array.iter().zip(&primitive) {
                match (array, primitive) {
                    (Value::Float(a), Value::Float(b)) => assert_eq!(a.to_bits(), b.to_bits()),
                    _ => assert_eq!(array, primitive),
                }
            }
        }
        (Err(array), Err(primitive)) => assert_eq!(array.issue, primitive.issue),
        _ => panic!("byte carrier disagreement: {array:?} vs {primitive:?}"),
    }
    primitive
}

/// `lista<element> ↦ octeti via hint`.
fn list_to_bytes(list: Value, element: NumericWidth, hint: &str) -> Result<Value, RunnerError> {
    let mut types = TypeTable::new();
    let b8 = types.intern(Type::Bits(BitsWidth::B8));
    let element = element_type(&mut types, element);
    let source = types.intern(Type::Array(element));
    let target = types.intern(Type::Array(b8));
    let array = convert(&types, list.clone(), source, target, hint).expect("array byte encode");
    let primitive = convert(
        &types,
        list,
        source,
        types.primitive(Primitive::Bytes),
        hint,
    )?;
    assert_eq!(list_bytes(&array), list_bytes(&primitive));
    Ok(primitive)
}

fn convert(
    types: &TypeTable,
    value: Value,
    source: radix_types::TypeId,
    target: radix_types::TypeId,
    hint: &str,
) -> Result<Value, RunnerError> {
    let mut interner = Interner::new();
    let param = interner.intern(hint);
    let context = MirValidationContext::new(types);
    let program = MirProgram::new();
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, types, &interner, &mut host);
    runner.eval_runtime_convert(
        &MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty: MirType::semantic(source),
            target_ty: MirType::semantic(target),
            params: vec![param],
            recovery: None,
            recovery_block: None,
            struct_defaults: vec![],
        },
        value,
        Span::default(),
    )
}

fn elements(value: &Value) -> Vec<Value> {
    let Value::Array(cell) = value else {
        panic!("expected a list, got {value:?}");
    };
    cell.borrow().clone()
}

#[test]
fn bytes_list_round_trip_keeps_float_nan_payloads_and_signed_zero() {
    // f32: signaling NaN, quiet NaN with payload, -0.0, smallest subnormal,
    // negative infinity. A hardware widen to f64 quiets a signaling NaN, so
    // these must not take that route.
    let f32_bits: [u32; 6] = [
        0x7f80_0001,
        0x7fc0_0001,
        0xffa0_0000,
        0x8000_0000,
        0x0000_0001,
        0xff80_0000,
    ];
    let f64_bits: [u64; 6] = [
        0x7ff0_0000_0000_0001,
        0x7ff8_0000_0000_0001,
        0xfff4_0000_0000_0000,
        0x8000_0000_0000_0000,
        0x0000_0000_0000_0001,
        0xfff0_0000_0000_0000,
    ];
    for hint in ["le", "be"] {
        let f32_bytes: Vec<u8> = f32_bits
            .iter()
            .flat_map(|bits| {
                if hint == "le" {
                    bits.to_le_bytes()
                } else {
                    bits.to_be_bytes()
                }
            })
            .collect();
        let list = bytes_to_list(&f32_bytes, NumericWidth::F32, hint).expect("f32 list");
        let back = list_to_bytes(list, NumericWidth::F32, hint).expect("f32 octeti");
        assert_eq!(list_bytes(&back), f32_bytes, "f32 via {hint}");

        let f64_bytes: Vec<u8> = f64_bits
            .iter()
            .flat_map(|bits| {
                if hint == "le" {
                    bits.to_le_bytes()
                } else {
                    bits.to_be_bytes()
                }
            })
            .collect();
        let list = bytes_to_list(&f64_bytes, NumericWidth::F64, hint).expect("f64 list");
        let back = list_to_bytes(list, NumericWidth::F64, hint).expect("f64 octeti");
        assert_eq!(list_bytes(&back), f64_bytes, "f64 via {hint}");
    }
}

#[test]
fn d64_and_b64_scalar_bitcasts_preserve_raw_carrier_pattern() {
    let mut types = TypeTable::new();
    let d64 = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let b64 = types.bits(BitsWidth::B64);

    let pos_bits = convert(&types, Value::Int(125_000_000), d64, b64, "").expect("d64 -> b64 pos");
    assert_eq!(pos_bits, Value::UInt(0x0000_0000_0773_5940));
    let pos_back = convert(&types, pos_bits, b64, d64, "").expect("b64 -> d64 pos");
    assert_eq!(pos_back, Value::Int(125_000_000));

    let neg_bits = convert(&types, Value::Int(-250_000_000), d64, b64, "").expect("d64 -> b64 neg");
    assert_eq!(neg_bits, Value::UInt(0xffff_ffff_f119_4d80));
    let neg_back = convert(&types, neg_bits, b64, d64, "").expect("b64 -> d64 neg");
    assert_eq!(neg_back, Value::Int(-250_000_000));

    let exact_bits =
        convert(&types, Value::Dec(125_000_000, 8), d64, b64, "").expect("exact Dec -> b64");
    assert_eq!(exact_bits, Value::UInt(0x0000_0000_0773_5940));
}
