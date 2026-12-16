//! gpu-reset C4-6d: the genus argument packer, no GPU. A known struct packs to
//! the expected bytes (little endian, fields at their table offsets, padding
//! zero), and every bad argument fails before a launch could happen.

use super::*;
use crate::device::element::unpack_genus;
use radix::module::hir::DefId;
use radix::module::lexer::{Interner, Symbol};
use radix_mir::{MirDeviceVectorLayout, MirStructField};

struct Fixture {
    interner: Interner,
    layout: MirStructLayout,
    names: [Symbol; 6],
}

/// `a f32 @0, n int @8, v2 vec2<f32> @16, b f32 @24, v4 vec4<f32> @32, m int @48`:
/// the struct is 16-aligned (the vec4), so the size is 64 and the tail pad is 8.
fn fixture() -> Fixture {
    let mut interner = Interner::new();
    let names = ["a", "n", "v2", "b", "v4", "m"].map(|name| interner.intern(name));
    let scalar = |scalar| MirDeviceViewElement::Scalar(scalar);
    let vector = |width| {
        MirDeviceViewElement::Vector(MirDeviceVectorLayout {
            element: MirScalarLayout::F32,
            width,
            align: width * 4,
        })
    };
    let field = |name, offset, size, align, element| MirStructField {
        name,
        offset,
        size,
        align,
        element,
        nested_layout: None,
        nested_def: None,
    };
    let layout = MirStructLayout {
        fields: vec![
            field(names[0], 0, 4, 4, scalar(MirScalarLayout::F32)),
            field(names[1], 8, 8, 8, scalar(MirScalarLayout::I64)),
            field(names[2], 16, 8, 8, vector(2)),
            field(names[3], 24, 4, 4, scalar(MirScalarLayout::F32)),
            field(names[4], 32, 16, 16, vector(4)),
            field(names[5], 48, 8, 8, scalar(MirScalarLayout::I64)),
        ],
        size: 64,
        align: 16,
    };
    Fixture {
        interner,
        layout,
        names,
    }
}

fn vector(lanes: &[f64]) -> Value {
    Value::Vector(Rc::new(RefCell::new(
        lanes.iter().map(|lane| Value::Float(*lane)).collect(),
    )))
}

fn struct_value(fixture: &Fixture, values: Vec<Value>) -> Value {
    let fields = Rc::new(RefCell::new(Default::default()));
    let out = Value::Struct(DefId(7), Rc::clone(&fields));
    for (name, value) in fixture.names.iter().zip(values) {
        fields.borrow_mut().insert(*name, value);
    }
    out
}

fn known(fixture: &Fixture) -> Value {
    struct_value(
        fixture,
        vec![
            Value::Float(1.5),
            Value::Int(-7),
            vector(&[2.25, -3.5]),
            Value::Float(0.125),
            vector(&[10.5, -20.25, 30.75, -40.125]),
            Value::Int(40),
        ],
    )
}

fn f32s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn nested_scalar_genus_values_round_trip_with_identity_and_zero_padding() {
    let mut interner = Interner::new();
    let nested_name = interner.intern("inner");
    let leaf_name = interner.intern("value");
    let nested_layout = MirStructLayout {
        fields: vec![MirStructField {
            name: leaf_name,
            offset: 0,
            size: 4,
            align: 4,
            element: MirDeviceViewElement::Scalar(MirScalarLayout::F32),
            nested_layout: None,
            nested_def: None,
        }],
        size: 8,
        align: 8,
    };
    let layout = MirStructLayout {
        fields: vec![MirStructField {
            name: nested_name,
            offset: 0,
            size: 8,
            align: 8,
            element: MirDeviceViewElement::Record(radix_types::TypeId(8)),
            nested_layout: Some(Box::new(nested_layout)),
            nested_def: Some(DefId(8)),
        }],
        size: 8,
        align: 8,
    };
    let leaf_fields = Rc::new(RefCell::new(Default::default()));
    let nested = Value::Struct(DefId(8), Rc::clone(&leaf_fields));
    leaf_fields
        .borrow_mut()
        .insert(leaf_name, Value::Float(3.25));
    let fields = Rc::new(RefCell::new(Default::default()));
    let value = Value::Struct(DefId(7), Rc::clone(&fields));
    fields.borrow_mut().insert(nested_name, nested);

    let bytes = pack_genus(&value, &layout, &interner).expect("recursively packs");
    assert_eq!(&bytes[..4], &3.25f32.to_le_bytes());
    assert_eq!(&bytes[4..], &[0; 4]);
    let Value::Struct(DefId(7), unpacked) =
        unpack_genus(&bytes, &layout, DefId(7), &interner).expect("recursively unpacks")
    else {
        panic!("outer identity retained");
    };
    let Value::Struct(DefId(8), unpacked_inner) = unpacked
        .borrow()
        .get(&nested_name)
        .expect("nested field")
        .clone()
    else {
        panic!("nested identity retained");
    };
    assert!(matches!(unpacked_inner.borrow().get(&leaf_name), Some(Value::Float(v)) if *v == 3.25));
}

#[test]
fn a_known_struct_packs_to_the_expected_bytes_with_zero_padding() {
    let fixture = fixture();
    let bytes = pack_genus(&known(&fixture), &fixture.layout, &fixture.interner).expect("packs");
    let mut want = vec![0u8; 64];
    want[0..4].copy_from_slice(&1.5f32.to_le_bytes()); // a @0
    // 4..8 padding
    want[8..16].copy_from_slice(&(-7i64).to_le_bytes()); // n @8
    want[16..24].copy_from_slice(&f32s(&[2.25, -3.5])); // v2 @16
    want[24..28].copy_from_slice(&0.125f32.to_le_bytes()); // b @24
    // 28..32 padding
    want[32..48].copy_from_slice(&f32s(&[10.5, -20.25, 30.75, -40.125])); // v4 @32
    want[48..56].copy_from_slice(&40i64.to_le_bytes()); // m @48
    // 56..64 tail padding
    assert_eq!(bytes, want);
    for padding in [4..8, 28..32, 56..64] {
        assert!(bytes[padding].iter().all(|b| *b == 0));
    }
}

#[test]
fn a_bad_argument_is_an_error_before_any_launch() {
    let fixture = fixture();
    let pack = |value: &Value| pack_genus(value, &fixture.layout, &fixture.interner);
    // not a struct
    assert!(pack(&Value::Int(1)).is_err());
    // a missing field
    let missing = known(&fixture);
    if let Value::Struct(_, fields) = &missing {
        fields.borrow_mut().remove(&fixture.names[3]);
    }
    let error = pack(&missing).expect_err("a missing field fails");
    assert!(error.contains("no field `b`"), "{error}");
    // the wrong value kind: a vec4 field given a scalar
    let wrong = known(&fixture);
    if let Value::Struct(_, fields) = &wrong {
        fields
            .borrow_mut()
            .insert(fixture.names[4], Value::Float(1.0));
    }
    let error = pack(&wrong).expect_err("the wrong kind fails");
    assert!(error.contains("`v4`"), "{error}");
    // a vector with the wrong lane count
    let short = known(&fixture);
    if let Value::Struct(_, fields) = &short {
        fields.borrow_mut().insert(fixture.names[2], vector(&[1.0]));
    }
    assert!(pack(&short).is_err());
}

#[test]
fn a_narrowing_out_of_range_fails() {
    let mut interner = Interner::new();
    let (small, wide) = (interner.intern("small"), interner.intern("wide"));
    let layout = MirStructLayout {
        fields: vec![
            MirStructField {
                name: small,
                offset: 0,
                size: 4,
                align: 4,
                element: MirDeviceViewElement::Scalar(MirScalarLayout::I32),
                nested_layout: None,
                nested_def: None,
            },
            MirStructField {
                name: wide,
                offset: 4,
                size: 4,
                align: 4,
                element: MirDeviceViewElement::Scalar(MirScalarLayout::U32),
                nested_layout: None,
                nested_def: None,
            },
        ],
        size: 8,
        align: 4,
    };
    let build = |a: i64, b: i64| {
        let fields = Rc::new(RefCell::new(Default::default()));
        let out = Value::Struct(DefId(1), Rc::clone(&fields));
        fields.borrow_mut().insert(small, Value::Int(a));
        fields.borrow_mut().insert(wide, Value::Int(b));
        out
    };
    let bytes = pack_genus(&build(-2, 4_000_000_000), &layout, &interner).expect("in range");
    assert_eq!(
        bytes,
        [(-2i32).to_le_bytes(), 4_000_000_000u32.to_le_bytes()].concat()
    );
    assert!(pack_genus(&build(1 << 40, 0), &layout, &interner).is_err());
    assert!(pack_genus(&build(0, -1), &layout, &interner).is_err());
}

#[test]
fn an_over_cap_layout_is_refused() {
    let fixture = fixture();
    let mut layout = fixture.layout.clone();
    layout.size = MAX_STRUCT_LAYOUT_BYTES + 16;
    let error = pack_genus(&known(&fixture), &layout, &fixture.interner).expect_err("over cap");
    assert!(error.contains("inline argument cap"), "{error}");
}
