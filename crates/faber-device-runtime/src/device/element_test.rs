//! The device element codec, no GPU: encode -> decode round trips for every
//! element shape a CPU engine reads back, and a genus pack -> unpack round
//! trip over a layout produced by the real layout law.

use super::*;
use radix::module::lexer::Interner;
use radix_mir::{MirType, MirValidationContext, resolve_struct_layout};
use radix_types::{NumericWidth, Primitive};

fn kind(scalar: ScalarKind) -> ElementKind {
    ElementKind {
        scalar,
        lanes: None,
    }
}

fn vec4_f32() -> ElementKind {
    ElementKind {
        scalar: ScalarKind::F32,
        lanes: Some(4),
    }
}

fn round_trip(kind: ElementKind, values: &[Value]) -> Vec<Value> {
    let mut bytes = Vec::new();
    kind.encode(values, &mut bytes).expect("encodes");
    assert_eq!(bytes.len(), values.len() * kind.width());
    kind.decode(&bytes).expect("decodes")
}

fn float(value: &Value) -> f64 {
    match value {
        Value::Float(v) => *v,
        other => panic!("not a float: {other:?}"),
    }
}

fn integer_lanes(values: &[Value]) -> Vec<i64> {
    let [Value::Vector(lanes)] = values else {
        panic!("expected one vector value")
    };
    lanes
        .borrow()
        .iter()
        .map(|value| match value {
            Value::Int(value) => *value,
            other => panic!("expected integer lane, got {other:?}"),
        })
        .collect()
}

#[test]
fn packed_u8_and_i8_vectors_round_trip_lanes_without_widening() {
    let packed = |scalar| ElementKind {
        scalar,
        lanes: Some(4),
    };
    let values = |lanes: Vec<Value>| vec![Value::Vector(Rc::new(RefCell::new(lanes)))];

    let u8 = packed(ScalarKind::U8);
    let u8_values = values(vec![9, 21, 31, 45].into_iter().map(Value::Int).collect());
    let mut u8_bytes = Vec::new();
    u8.encode(&u8_values, &mut u8_bytes)
        .expect("u8 lanes encode");
    assert_eq!(u8_bytes, [9, 21, 31, 45]);
    assert_eq!(
        integer_lanes(&u8.decode(&u8_bytes).expect("u8 lanes decode")),
        [9, 21, 31, 45]
    );
    assert_eq!(u8.width(), 4, "four u8 lanes occupy exactly four bytes");

    let i8 = packed(ScalarKind::I8);
    let i8_values = values(vec![-11, 22, -33, 44].into_iter().map(Value::Int).collect());
    let mut i8_bytes = Vec::new();
    i8.encode(&i8_values, &mut i8_bytes)
        .expect("i8 lanes encode");
    assert_eq!(i8_bytes, [245, 22, 223, 44]);
    assert_eq!(
        integer_lanes(&i8.decode(&i8_bytes).expect("i8 lanes decode")),
        [-11, 22, -33, 44]
    );
    assert_eq!(i8.width(), 4, "four byte lanes occupy exactly four bytes");
}

#[test]
fn f32_round_trips_nan_and_negative_zero_bit_patterns() {
    let kind = kind(ScalarKind::F32);
    let nan = f32::from_bits(0x7fc0_1234);
    let values = [
        Value::Float(1.5),
        Value::Float(f64::from(nan)),
        Value::Float(-0.0),
        Value::Float(f64::from(f32::INFINITY)),
    ];
    let mut bytes = Vec::new();
    kind.encode(&values, &mut bytes).expect("encodes");
    let back = kind.decode(&bytes).expect("decodes");
    assert_eq!(float(&back[0]), 1.5);
    assert!(float(&back[1]).is_nan());
    assert_eq!(float(&back[2]).to_bits(), (-0.0f64).to_bits());
    assert_eq!(float(&back[3]), f64::INFINITY);
    // The decoded values encode back to the identical bytes (NaN payload kept).
    let mut again = Vec::new();
    kind.encode(&back, &mut again).expect("re-encodes");
    assert_eq!(again, bytes);
}

#[test]
fn integer_kinds_round_trip_their_extremes() {
    let i32s = round_trip(
        kind(ScalarKind::I32),
        &[
            Value::Int(i64::from(i32::MIN)),
            Value::Int(i64::from(i32::MAX)),
        ],
    );
    assert!(
        matches!(i32s[..], [Value::Int(a), Value::Int(b)] if a == i64::from(i32::MIN) && b == i64::from(i32::MAX))
    );
    let u32s = round_trip(
        kind(ScalarKind::U32),
        &[Value::Int(0), Value::Int(i64::from(u32::MAX))],
    );
    assert!(matches!(u32s[..], [Value::Int(0), Value::Int(b)] if b == i64::from(u32::MAX)));
    // An out-of-range narrowing fails closed rather than wrapping.
    let mut sink = Vec::new();
    assert!(
        kind(ScalarKind::I32)
            .encode(&[Value::Int(i64::from(i32::MAX) + 1)], &mut sink)
            .is_none()
    );
}

#[test]
fn bool_scalar_slot_round_trips_through_its_u32() {
    let u32_kind = kind(ScalarKind::U32);
    for want in [false, true] {
        let bytes = encode_scalar(&Value::Bool(want), u32_kind).expect("bool encodes");
        assert_eq!(bytes, u32::from(want).to_le_bytes());
        let back = decode_scalar(&bytes, u32_kind, true).expect("bool decodes");
        assert!(matches!(back, Value::Bool(v) if v == want));
    }
    // Without the bool parameter kind the same slot stays a number.
    let bytes = encode_scalar(&Value::Bool(true), u32_kind).expect("encodes");
    assert!(matches!(
        decode_scalar(&bytes, u32_kind, false),
        Some(Value::Int(1))
    ));
    // Plain 32-bit scalars round trip, and a wrong-width slot is refused.
    let f32_kind = kind(ScalarKind::F32);
    let bytes = encode_scalar(&Value::Float(-0.0), f32_kind).expect("f32 encodes");
    let back = decode_scalar(&bytes, f32_kind, false).expect("f32 decodes");
    assert_eq!(float(&back).to_bits(), (-0.0f64).to_bits());
    assert!(decode_scalar(&bytes[..3], f32_kind, false).is_none());
    assert!(decode_scalar(&bytes, vec4_f32(), true).is_none());
}

fn lanes(values: &[f64]) -> Value {
    Value::Vector(Rc::new(RefCell::new(
        values.iter().map(|v| Value::Float(*v)).collect(),
    )))
}

#[test]
fn vector_f32x3_round_trips_with_twelve_byte_stride() {
    let kind = ElementKind {
        scalar: ScalarKind::F32,
        lanes: Some(3),
    };
    let input = [lanes(&[1.25, -0.0, 8.5]), lanes(&[-3.0, 4.25, 0.5])];
    let mut bytes = Vec::new();
    kind.encode(&input, &mut bytes).expect("vec3 encodes");
    assert_eq!(kind.width(), 12);
    assert_eq!(bytes.len(), 24);
    let back = kind.decode(&bytes).expect("decodes");
    assert_eq!(back.len(), 2);
    let [Value::Vector(first), Value::Vector(second)] = &back[..] else {
        panic!("expected two decoded vectors");
    };
    let first = first.borrow();
    assert_eq!(float(&first[0]), 1.25);
    assert_eq!(float(&first[1]).to_bits(), (-0.0f64).to_bits());
    assert_eq!(float(&first[2]), 8.5);
    let second = second.borrow();
    assert_eq!(float(&second[0]), -3.0);
}

#[test]
fn vector_f32x4_round_trips_nan_and_negative_zero() {
    let kind = vec4_f32();
    assert_eq!(kind.width(), 16);
    let nan = f64::from(f32::from_bits(0x7fa0_0001));
    let input = [
        lanes(&[1.0, -0.0, nan, -2.5]),
        lanes(&[0.0, 3.0, -0.0, 4.0]),
    ];
    let mut bytes = Vec::new();
    kind.encode(&input, &mut bytes).expect("encodes");
    assert_eq!(bytes.len(), 32);
    let back = kind.decode(&bytes).expect("decodes");
    assert_eq!(back.len(), 2);
    let Value::Vector(first) = &back[0] else {
        panic!("not a vector");
    };
    let first = first.borrow();
    assert_eq!(float(&first[0]), 1.0);
    assert_eq!(float(&first[1]).to_bits(), (-0.0f64).to_bits());
    assert!(float(&first[2]).is_nan());
    assert_eq!(float(&first[3]), -2.5);
    let mut again = Vec::new();
    kind.encode(&back, &mut again).expect("re-encodes");
    assert_eq!(again, bytes);
    // A wrong lane count fails closed.
    assert!(kind.encode(&[lanes(&[1.0])], &mut Vec::new()).is_none());
}

const GENUS: DefId = DefId(11);

/// `a f32, n int, v2 vec2<f32>, ok u32, v4 vec4<f32>, m int` resolved by the
/// real layout law (declaration order, natural alignment, tail padding).
fn real_layout() -> (Interner, [radix::module::lexer::Symbol; 6], MirStructLayout) {
    let mut types = radix::module::semantic::TypeTable::new();
    let genus = types.intern(radix::module::semantic::Type::Struct(GENUS));
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let int_ty = types.primitive(Primitive::Int);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let mut vec_ty = |width: u64| {
        let width = types.intern_index(radix_types::IndexExpr::Literal(width));
        types.intern(radix::module::semantic::Type::Vector(f32_ty, width))
    };
    let (v2_ty, v4_ty) = (vec_ty(2), vec_ty(4));
    let mut interner = Interner::new();
    let names = ["a", "n", "v2", "ok", "v4", "m"].map(|name| interner.intern(name));
    let field_types = [f32_ty, int_ty, v2_ty, u32_ty, v4_ty, int_ty];
    let mut ctx = MirValidationContext::new(&types);
    ctx.struct_fields.insert(
        GENUS,
        names
            .iter()
            .zip(field_types)
            .map(|(name, ty)| (*name, MirType::semantic(ty)))
            .collect(),
    );
    ctx.struct_field_order.insert(GENUS, names.to_vec());
    let layout = resolve_struct_layout(MirType::semantic(genus), &ctx).expect("layout resolves");
    (interner, names, layout)
}

fn struct_value(names: &[radix::module::lexer::Symbol; 6], values: Vec<Value>) -> Value {
    Value::Struct(
        GENUS,
        Rc::new(RefCell::new(names.iter().copied().zip(values).collect())),
    )
}

#[test]
fn struct_pack_then_unpack_restores_the_struct_value() {
    let (interner, names, layout) = real_layout();
    let value = struct_value(
        &names,
        vec![
            Value::Float(-0.0),
            Value::Int(-7),
            lanes(&[2.25, -3.5]),
            Value::Int(4_000_000_000),
            lanes(&[10.5, f64::from(f32::NAN), -0.0, -40.125]),
            Value::Int(i64::MIN),
        ],
    );
    let bytes = pack_genus(&value, &layout, &interner).expect("packs");
    assert_eq!(bytes.len(), layout.size as usize);
    let back = unpack_genus(&bytes, &layout, GENUS, &interner).expect("unpacks");
    let Value::Struct(def, fields) = &back else {
        panic!("not a struct");
    };
    assert_eq!(*def, GENUS);
    assert_eq!(fields.borrow().len(), 6);
    // The unpacked value packs to the identical bytes (NaN payloads included).
    assert_eq!(
        pack_genus(&back, &layout, &interner).expect("repacks"),
        bytes
    );
    let fields = fields.borrow();
    assert_eq!(float(&fields[&names[0]]).to_bits(), (-0.0f64).to_bits());
    assert!(matches!(fields[&names[1]], Value::Int(-7)));
    assert!(matches!(fields[&names[3]], Value::Int(4_000_000_000)));
    assert!(matches!(fields[&names[5]], Value::Int(i64::MIN)));
    let Value::Vector(v4) = &fields[&names[4]] else {
        panic!("v4 is not a vector");
    };
    assert!(float(&v4.borrow()[1]).is_nan());
}

#[test]
fn unpack_refuses_bytes_that_do_not_match_the_layout() {
    let (interner, _, layout) = real_layout();
    let short = vec![0u8; layout.size as usize - 1];
    assert!(unpack_genus(&short, &layout, GENUS, &interner).is_err());
}

#[test]
fn bf16_tensor_transport_preserves_two_byte_cells_and_refuses_unrounded_values() {
    let mut types = TypeTable::new();
    let bf16 = types.sized_numeric(Primitive::Float, NumericWidth::BF16);
    let element = ElementKind::of(&types, bf16).expect("BF16 tensor element admits");
    assert_eq!(element.width(), 2);
    assert_eq!(
        dense_kind_of(element),
        Some(DenseKind::BF16),
        "BF16 element maps to 2-byte DenseKind::BF16"
    );
    let bits = [0x0000_u16, 0x8000, 0x3fc0, 0xc020, 0x7f80, 0xff80, 0x7fc1];
    let values: Vec<_> = bits
        .iter()
        .map(|bits| Value::Float(f64::from(f32::from_bits(u32::from(*bits) << 16))))
        .collect();
    let expected: Vec<_> = bits.iter().flat_map(|bits| bits.to_le_bytes()).collect();
    let mut bytes = Vec::new();
    element
        .encode(&values, &mut bytes)
        .expect("BF16 slots encode");
    assert_eq!(bytes, expected);
    let decoded = element.decode(&bytes).expect("decodes");
    let mut again = Vec::new();
    element
        .encode(&decoded, &mut again)
        .expect("BF16 slots re-encode");
    assert_eq!(again, bytes);
    assert_eq!(float(&decoded[1]).to_bits(), (-0.0_f64).to_bits());
    assert!(float(&decoded[6]).is_nan());
    assert!(
        element
            .encode(&[Value::Float(1.001)], &mut Vec::new())
            .is_none()
    );
    assert!(element.encode(&[Value::Int(1)], &mut Vec::new()).is_none());
}

#[test]
fn f16_tensor_transport_preserves_two_byte_cells_and_refuses_unrounded_values() {
    let mut types = TypeTable::new();
    let f16_ty = types.sized_numeric(Primitive::Float, NumericWidth::F16);
    let element = ElementKind::of(&types, f16_ty).expect("F16 tensor element admits");
    assert_eq!(element.width(), 2);
    assert_eq!(
        dense_kind_of(element),
        Some(DenseKind::F16),
        "F16 element maps to 2-byte DenseKind::F16"
    );
    let bits = [0x0000_u16, 0x8000, 0x3e00, 0xc200, 0x7c00, 0xfc00, 0x7e00];
    let values: Vec<_> = bits
        .iter()
        .map(|bits| Value::Float(f64::from(radix_mir_values::half_to_f32(*bits))))
        .collect();
    let expected: Vec<_> = bits.iter().flat_map(|bits| bits.to_le_bytes()).collect();
    let mut bytes = Vec::new();
    element
        .encode(&values, &mut bytes)
        .expect("F16 slots encode");
    assert_eq!(bytes, expected);
    let decoded = element.decode(&bytes).expect("decodes");
    let mut again = Vec::new();
    element
        .encode(&decoded, &mut again)
        .expect("F16 slots re-encode");
    assert_eq!(again, bytes);
    assert_eq!(float(&decoded[1]).to_bits(), (-0.0_f64).to_bits());
    assert!(float(&decoded[6]).is_nan());
    assert!(
        element
            .encode(&[Value::Float(1.001)], &mut Vec::new())
            .is_none()
    );
    assert!(element.encode(&[Value::Int(1)], &mut Vec::new()).is_none());
}

/// Table guard: a not-yet element refusal carries a stable reason ending in
/// the shared suffix, while an impossible refusal carries no reason at all.
#[test]
fn not_yet_element_refusal_reasons_carry_the_suffix() {
    for (refusal, suffixed) in [
        (
            UnsupportedElement::not_yet("a gap", "element_type_unsupported"),
            true,
        ),
        (UnsupportedElement::impossible("a permanent refusal"), false),
    ] {
        let reason = refusal.reason.as_deref();
        assert_eq!(
            reason.is_some_and(|reason| {
                reason.ends_with(radix_codegen_shared::NOT_YET_ISSUE_SUFFIX)
            }),
            suffixed,
            "{reason:?}"
        );
    }
    assert_eq!(
        UnsupportedElement::not_yet("a gap", "element_type_unsupported")
            .reason
            .as_deref(),
        Some("element_type_unsupported_not_yet")
    );
}

#[test]
fn packed_resource_context_resolves_words_and_scalar_carriers() {
    let mut types = TypeTable::new();
    let records = HashMap::new();
    let u6 = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(6));
    let i40 = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(40));
    let u20 = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(20));
    let i12 = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(12));

    let tensor = ElementKind::of_resource(&types, u6, &records, true).expect("packed tensor");
    assert_eq!(
        tensor.scalar,
        ScalarKind::PackedWord {
            bits: 6,
            signed: false
        }
    );
    assert_eq!(tensor.width(), 4, "one packed cell is one 32-bit word");
    assert!(ElementKind::of(&types, u6).is_err(), "uncontexted refuses");
    assert!(
        ElementKind::of_with_records(&types, u6, &records).is_err(),
        "record path refuses"
    );
    assert_eq!(dense_kind_of(tensor), None);

    assert_eq!(
        ElementKind::of_resource(&types, u20, &records, false)
            .expect("packed u20 scalar slot")
            .scalar,
        ScalarKind::U32
    );
    assert_eq!(
        ElementKind::of_resource(&types, i40, &records, false)
            .expect("packed i40 scalar slot")
            .scalar,
        ScalarKind::I64
    );
    let refused = ElementKind::of_resource(&types, i12, &records, false).unwrap_err();
    assert_eq!(
        refused.reason.as_deref(),
        Some("packed_scalar_slot_carrier_unsupported_not_yet")
    );

    let mut bytes = Vec::new();
    assert!(tensor.encode(&[Value::Int(0)], &mut bytes).is_none());
    for refusal in [
        tensor
            .decode(&[0, 0, 0, 0])
            .expect_err("packed decode refuses"),
        tensor.zero().expect_err("packed zero refuses"),
    ] {
        assert_eq!(
            refusal.reason.as_deref(),
            Some("packed_word_element_codec_unsupported_not_yet")
        );
    }
}

#[test]
fn trapping_f32_element_resolves_to_f32_and_resource_is_tensor_distinguishes_runtime_shapes() {
    use radix_kir_lower::device_program::{
        Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion,
        DeviceResource,
    };
    use radix_mir::MirType;
    use radix_mir::abi::{MirKernelResourceAccess, RUNTIME_SHAPED_ELEMENT_COUNT};
    use radix_mir::layout::MirTensorStorageLayout;
    use radix_types::FloatPolicy;

    let mut types = TypeTable::new();
    let trapping_f32 = types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32));
    let element = ElementKind::of(&types, trapping_f32).expect("trapping<f32> admits");
    assert_eq!(element.scalar, ScalarKind::F32);
    assert_eq!(element.lanes, None);
    assert_eq!(dense_kind_of(element), Some(DenseKind::F32));

    let signed_24 = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(24));
    let make_resource = |shape: Option<Vec<u64>>, element_count: u64| DeviceResource {
        buffer: BufferIdentity {
            id: BufferId(0),
            name: "b0".to_owned(),
            role: BufferRole::Input,
            storage: MirTensorStorageLayout::DeviceHandle,
            lifetime: BufferLifetime::PerProgram,
        },
        version: BufferVersion {
            version: 1,
            element_ty: MirType::semantic(signed_24),
            element_count,
            shape,
            reduced_projection: None,
        },
        binding: Binding {
            group: 0,
            binding: 0,
        },
        access: MirKernelResourceAccess::Read,
    };

    assert!(super::resource_is_tensor(&make_resource(Some(vec![2]), 2)));
    assert!(super::resource_is_tensor(&make_resource(Some(vec![1]), 1)));
    assert!(super::resource_is_tensor(&make_resource(Some(vec![0]), 0)));
    assert!(super::resource_is_tensor(&make_resource(
        None,
        RUNTIME_SHAPED_ELEMENT_COUNT,
    )));
    assert!(!super::resource_is_tensor(&make_resource(None, 1)));
    assert!(!super::resource_is_tensor(&make_resource(Some(vec![]), 1)));
}

#[test]
fn integer_16_device_cells_preserve_extremes_and_reject_overflow() {
    for (width, scalar, values, bytes, invalid) in [
        (
            NumericWidth::I16,
            ScalarKind::I16,
            [-32768, -1, 32767],
            [0, 128, 255, 255, 255, 127],
            32768,
        ),
        (
            NumericWidth::U16,
            ScalarKind::U16,
            [0, 32768, 65535],
            [0, 0, 0, 128, 255, 255],
            65536,
        ),
    ] {
        let mut types = TypeTable::new();
        let ty = types.sized_numeric(Primitive::Int, width);
        let element = ElementKind::of(&types, ty).expect("16-bit cell");
        assert_eq!(element.scalar, scalar);
        assert_eq!(element.width(), 2);
        assert_eq!(dense_kind_of(element), None);
        let values: Vec<_> = values.into_iter().map(Value::Int).collect();
        let mut encoded = Vec::new();
        element.encode(&values, &mut encoded).expect("encode");
        assert_eq!(encoded, bytes);
        let decoded = element.decode(&encoded).expect("decode");
        let mut again = Vec::new();
        element.encode(&decoded, &mut again).expect("reencode");
        assert_eq!(again, bytes);
        assert!(
            element
                .encode(&[Value::Int(invalid)], &mut Vec::new())
                .is_none()
        );
        let below = if scalar == ScalarKind::I16 {
            -32769
        } else {
            -1
        };
        assert!(
            element
                .encode(&[Value::Int(below)], &mut Vec::new())
                .is_none()
        );
    }
}

#[test]
fn packed_float_resource_context_resolves_supported_formats_only() {
    let mut types = TypeTable::new();
    let records = HashMap::new();
    for (signed, exp, mant) in [(true, 4, 3), (false, 8, 0), (true, 2, 1)] {
        let format = radix_types::FloatFormat::new(signed, exp, mant).unwrap();
        let ty = types.sized_numeric(Primitive::Float, NumericWidth::FloatBits(format));
        assert_eq!(
            ElementKind::of_resource(&types, ty, &records, true)
                .unwrap()
                .scalar,
            ScalarKind::PackedWord {
                bits: format.total_bits(),
                signed
            }
        );
        assert!(ElementKind::of_resource(&types, ty, &records, false).is_err());
    }
    let format = radix_types::FloatFormat::new(true, 5, 2).unwrap();
    let ty = types.sized_numeric(Primitive::Float, NumericWidth::FloatBits(format));
    assert!(ElementKind::of_resource(&types, ty, &records, true).is_err());
}
