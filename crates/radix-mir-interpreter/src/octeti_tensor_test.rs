//! Runner pins for `octeti ↦ tensor<E, [shape]> via le|be`.
//!
//! Identity is asserted by `code` and `issue`, never by message text.

use super::*;
use crate::dense::{DenseKind, DenseStorage};
use crate::value::TensorValue;
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlockId, MirConstant, MirFunction, MirFunctionId, MirOperand, MirProgram, MirType,
    MirValidationContext,
};
use radix_types::{DefId, IndexExpr, NumericWidth, Primitive, RuntimeExtentId, TypeId, TypeTable};

fn tensor(value: Value) -> Rc<RefCell<TensorValue>> {
    let Value::Tensor(tensor) = value else {
        panic!("expected a tensor, got {value:?}");
    };
    tensor
}

/// A `[2, size n]` target: the second extent is a binding the type table
/// cannot resolve, so the decode reads it from the shape operand.
fn runtime_extents() -> Vec<IndexExpr> {
    vec![
        IndexExpr::Literal(2),
        IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(7))),
    ]
}

/// Run `bytes ↦ tensor via hint` then `tensor ↦ octeti via hint` in one
/// runner and return the round-tripped bytes.
fn round_trip(
    bytes: Vec<u8>,
    element: (Primitive, NumericWidth),
    dims: &[u64],
    decode_hint: &str,
    encode_hint: Option<&str>,
) -> Vec<u8> {
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(element.0, element.1);
    let dim_ids: Vec<_> = dims
        .iter()
        .map(|dim| types.intern_index(IndexExpr::Literal(*dim)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    let tensor_ty = types.tensor_with_shape(element_ty, shape);
    let mut interner = Interner::new();
    let decode_hint_sym = interner.intern(decode_hint);
    let encode_hint_params = encode_hint
        .map(|hint| vec![interner.intern(hint)])
        .unwrap_or_default();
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
        return_ty: MirType::semantic(TypeId(0)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    let mut host = crate::host::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &types, &interner, &mut host);
    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    let decoded = runner
        .convert_octeti_to_tensor(
            bytes,
            tensor_ty,
            None,
            &[decode_hint_sym],
            None,
            Span::default(),
        )
        .expect("octeti to tensor");
    let tensor = tensor(decoded);
    let encoded = runner
        .convert_tensor_to_octeti(
            &tensor.borrow(),
            tensor_ty,
            &encode_hint_params,
            Span::default(),
        )
        .expect("tensor to octeti");
    let Value::Bytes(bytes) = encoded else {
        panic!("expected octeti, got {encoded:?}");
    };
    bytes.to_vec()
}

#[test]
fn tensor_u8_bytes_without_hint() {
    for (width, bytes) in [
        (NumericWidth::U8, vec![0x00, 0x7f, 0xff]),
        (NumericWidth::I8, vec![0x01, 0xff, 0x80]),
    ] {
        let back = round_trip(bytes.clone(), (Primitive::Int, width), &[3], "le", None);
        assert_eq!(back, bytes, "{width:?}");
    }
}

#[test]
fn complex_tensor_byte_images_and_lengths() {
    for (width, le, be) in [
        (
            NumericWidth::F16,
            vec![0x00, 0x3c, 0x00, 0xc0],
            vec![0x3c, 0x00, 0xc0, 0x00],
        ),
        (
            NumericWidth::F32,
            vec![0, 0, 0x80, 0x3f, 0, 0, 0, 0xc0],
            vec![0x3f, 0x80, 0, 0, 0xc0, 0, 0, 0],
        ),
        (
            NumericWidth::F64,
            vec![0, 0, 0, 0, 0, 0, 0xf0, 0x3f, 0, 0, 0, 0, 0, 0, 0, 0xc0],
            vec![0x3f, 0xf0, 0, 0, 0, 0, 0, 0, 0xc0, 0, 0, 0, 0, 0, 0, 0],
        ),
    ] {
        let mut types = TypeTable::new();
        let component = types.sized_numeric(Primitive::Float, width);
        let element = types.intern(radix_types::Type::Complex(component));
        let dim = types.intern_index(IndexExpr::Literal(1));
        let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
        let target = types.tensor_with_shape(element, shape);
        let mut interner = Interner::new();
        let le_hint = interner.intern("le");
        let be_hint = interner.intern("be");
        let context = MirValidationContext::new(&types);
        let program = MirProgram::new();
        let mut host = crate::host::BufferHost::default();
        let mut runner = crate::Runner::new(&program, &context, &types, &interner, &mut host);
        for (input, hint, other_hint, expected) in
            [(&le, le_hint, be_hint, &be), (&be, be_hint, le_hint, &le)]
        {
            let decoded = runner
                .convert_octeti_to_tensor(
                    input.clone(),
                    target,
                    None,
                    &[hint],
                    None,
                    Span::default(),
                )
                .unwrap();
            let tensor = tensor(decoded);
            let values = tensor.borrow().logical_values().unwrap();
            assert!(
                matches!(values.as_slice(), [Value::Complex(re, im)] if *re == 1.0 && *im == -2.0)
            );
            // The decoded tensor keeps the ruled contiguous `[re, im]` backing, not boxed values.
            let data = &tensor.borrow().data;
            assert_eq!(
                data.complex_layout().map(|layout| layout.size()),
                Some(le.len()),
                "{width:?}"
            );
            assert_eq!(
                data.with_byte_slice(0..1, <[u8]>::to_vec),
                Some(le.clone()),
                "{width:?}"
            );
            let encoded = runner
                .convert_tensor_to_octeti(&tensor.borrow(), target, &[other_hint], Span::default())
                .unwrap();
            assert!(matches!(encoded, Value::Bytes(ref bytes) if bytes.as_slice() == expected));
            assert!(
                runner
                    .convert_octeti_to_tensor(
                        input[..input.len() - 1].to_vec(),
                        target,
                        None,
                        &[hint],
                        None,
                        Span::default()
                    )
                    .is_err()
            );
            assert!(
                runner
                    .convert_octeti_to_tensor(
                        input.clone(),
                        target,
                        None,
                        &[],
                        None,
                        Span::default()
                    )
                    .is_err()
            );
        }
    }
}

// --- record (fixed-layout struct) elements --------------------
//
// A neutral 34-byte record: an `f16` head and 32 `i8` slots, the same shape any
// block-quantized weight library would declare. Nothing here names a format.

mod record {
    use super::*;
    use handroll::FxHashMap;
    use radix_lexer::Symbol;
    use radix_mir::MirValidationContext;

    const GENUS: DefId = DefId(9);
    const ROW: usize = 34;
    const HEAD: Symbol = Symbol(100_000);
    const SLOTS: Symbol = Symbol(99_999);
    const ISSUE_OVERFLOW: &str = "runner_list_b8_to_tensor_record_overflow";
    const ISSUE_MISALIGNED: &str = "runner_list_b8_to_tensor_record_misaligned";
    const ISSUE_TRUNCATED: &str = "runner_list_b8_to_tensor_record_truncated";
    const ISSUE_TRAILING: &str = "runner_list_b8_to_tensor_record_trailing_bytes";

    /// The IEEE half bits of the small multiples of 0.5 the fixtures use.
    fn half_bits(value: f32) -> u16 {
        crate::f32_to_f16_rn(value)
    }

    /// Row `i`: head `(i + 1) / 2` as an `f16`, slot `j` = `7 i + j - 40`.
    fn row(i: usize) -> Vec<u8> {
        let mut bytes = half_bits((i + 1) as f32 * 0.5).to_le_bytes().to_vec();
        bytes.extend((0..32).map(|j| (7 * i as i32 + j - 40) as i8 as u8));
        bytes
    }

    fn rows(count: usize) -> Vec<u8> {
        (0..count).flat_map(row).collect()
    }

    struct Fixture {
        types: TypeTable,
        element: TypeId,
    }

    fn q_record() -> Fixture {
        let mut types = TypeTable::new();
        let element = types.intern(radix_types::Type::Struct(GENUS));
        Fixture { types, element }
    }

    /// Run `octeti ↦ tensor<record, extents> via hint` over `bytes`.
    fn convert(
        fixture: &Fixture,
        field_types: &[(Symbol, TypeId)],
        bytes: Vec<u8>,
        extents: Vec<IndexExpr>,
        shape: Option<Vec<i64>>,
        hint: &str,
        recovery: Option<&MirOperand>,
    ) -> Result<Value, RunnerError> {
        let mut types = fixture.types.clone();
        let dim_ids: Vec<_> = extents
            .into_iter()
            .map(|extent| types.intern_index(extent))
            .collect();
        let shape_index = types.intern_index(IndexExpr::Tuple(dim_ids));
        let target = types.tensor_with_shape(fixture.element, shape_index);
        let mut interner = Interner::new();
        let hint_sym = interner.intern(hint);
        let mut context = MirValidationContext::new(&types);
        let order: Vec<Symbol> = field_types.iter().map(|(name, _)| *name).collect();
        let declared: FxHashMap<Symbol, MirType> = field_types
            .iter()
            .map(|(name, ty)| (*name, MirType::semantic(*ty)))
            .collect();
        context.struct_fields.insert(GENUS, declared);
        context.struct_field_order.insert(GENUS, order);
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
        let mut runner = crate::Runner::new(&program, &context, &types, &interner, &mut host);
        let fn0 = program.functions.first().unwrap();
        runner.push_frame(fn0.id, MirBlockId(0));
        runner.convert_octeti_to_tensor(
            bytes,
            target,
            shape,
            &[hint_sym],
            recovery,
            Span::default(),
        )
    }

    fn q_fields(fixture: &mut Fixture) -> Vec<(Symbol, TypeId)> {
        let f16 = fixture
            .types
            .sized_numeric(Primitive::Float, NumericWidth::F16);
        let i8 = fixture
            .types
            .sized_numeric(Primitive::Int, NumericWidth::I8);
        let capacity = fixture.types.intern_index(IndexExpr::Literal(32));
        let slots = fixture.types.bounded_array(i8, capacity);
        vec![(HEAD, f16), (SLOTS, slots)]
    }

    fn load(
        count: u64,
        bytes: Vec<u8>,
        hint: &str,
        recovery: Option<&MirOperand>,
    ) -> Result<Value, RunnerError> {
        let mut fixture = q_record();
        let fields = q_fields(&mut fixture);
        convert(
            &fixture,
            &fields,
            bytes,
            vec![IndexExpr::Literal(count)],
            None,
            hint,
            recovery,
        )
    }

    fn field(value: &Value, name: Symbol) -> Value {
        let Value::Struct(def, fields) = value else {
            panic!("expected a struct row, got {value:?}");
        };
        assert_eq!(*def, GENUS);
        fields.borrow().get(&name).cloned().expect("field")
    }

    fn slots(value: &Value) -> Vec<i64> {
        let Value::Array(items) = field(value, SLOTS) else {
            panic!("slots are an array");
        };
        items
            .borrow()
            .iter()
            .map(|item| match item {
                Value::Int(v) => *v,
                other => panic!("slot is {other:?}"),
            })
            .collect()
    }

    #[test]
    fn record_tensor_keeps_the_input_bytes_as_typed_rows() {
        let bytes = rows(5);
        let t = tensor(load(5, bytes.clone(), "le", None).expect("record tensor"));
        let t = t.borrow();
        assert_eq!(t.shape, vec![5]);
        assert_eq!(t.data.len(), 5);
        assert_eq!(t.data.record_size(), Some(ROW));
        assert_eq!(
            t.data.kind(),
            None,
            "a record row is not a scalar dense kind"
        );
        // The host bytes are the input bytes, row for row.
        assert_eq!(t.data.as_le_bytes(0..5).expect("bytes"), bytes);
        assert_eq!(
            t.data.as_le_bytes(1..3).expect("rows 1..3"),
            bytes[ROW..3 * ROW]
        );
        // Nothing was boxed or stored element by element to get there.
        assert_eq!(t.data.boxed_elements(), 0);
        assert_eq!(t.data.element_stores(), 0);
        assert!(t.data.with_values(|_| ()).is_none(), "not boxed Values");
    }

    #[test]
    fn record_rows_read_back_as_struct_values() {
        let t = tensor(load(5, rows(5), "le", None).expect("record tensor"));
        let t = t.borrow();
        for i in 0..5 {
            let row = t.data.get(i).expect("row");
            assert_eq!(
                field(&row, HEAD),
                Value::Float((i + 1) as f64 * 0.5),
                "head {i}"
            );
            let want: Vec<i64> = (0..32).map(|j| 7 * i as i64 + j - 40).collect();
            assert_eq!(slots(&row), want, "slots {i}");
        }
        assert!(t.data.get(5).is_none(), "past the end");
    }

    #[test]
    fn record_rows_store_back_through_the_layout() {
        let t = tensor(load(3, rows(3), "le", None).expect("record tensor"));
        let t = t.borrow();
        let from = t.data.get(2).expect("row 2");
        assert!(t.data.set(0, &from));
        assert_eq!(t.data.as_le_bytes(0..1).expect("row 0"), row(2));
        // A slot outside i8 is refused and leaves the row alone.
        let Value::Struct(def, fields) = t.data.get(1).expect("row 1") else {
            panic!("struct row");
        };
        let slots_value = Value::Array(Rc::new(RefCell::new(vec![Value::Int(128); 32])));
        fields.borrow_mut().insert(SLOTS, slots_value);
        assert!(!t.data.set(1, &Value::Struct(def, fields)));
        assert_eq!(t.data.as_le_bytes(1..2).expect("row 1"), row(1));
        assert!(!t.data.set(3, &from), "out of bounds");
    }

    #[test]
    fn record_tensor_run_time_extent_reads_the_shape_operand() {
        let mut fixture = q_record();
        let fields = q_fields(&mut fixture);
        let value = convert(
            &fixture,
            &fields,
            rows(6),
            runtime_extents(),
            Some(vec![2, 3]),
            "le",
            None,
        )
        .expect("run-time extent record decode");
        let t = tensor(value);
        assert_eq!(t.borrow().shape, vec![2, 3]);
        assert_eq!(t.borrow().data.len(), 6);
    }

    #[test]
    fn record_tensor_names_truncation_misalignment_trailing_bytes_and_overflow() {
        let cases: [(&str, Vec<u8>, &str); 3] = [
            ("truncated", rows(3)[..2 * ROW].to_vec(), ISSUE_TRUNCATED),
            (
                "misaligned",
                rows(3)[..3 * ROW - 1].to_vec(),
                ISSUE_MISALIGNED,
            ),
            ("trailing", rows(4), ISSUE_TRAILING),
        ];
        for (name, bytes, issue) in cases {
            let err = load(3, bytes, "le", None).expect_err(name);
            assert_eq!(err.code, "runner_conversion", "{name}");
            assert_eq!(err.issue, issue, "{name}");
        }
        let err = load(3, Vec::new(), "le", None).expect_err("empty input");
        assert_eq!(err.issue, ISSUE_TRUNCATED);
        assert_eq!(err.arg("record_bytes"), Some("34"));
        assert_eq!(err.arg("expected"), Some("102"));
        assert_eq!(err.arg("actual"), Some("0"));

        let mut fixture = q_record();
        let fields = q_fields(&mut fixture);
        for dims in [vec![i64::MAX, 2], vec![-1]] {
            let extents = dims
                .iter()
                .map(|_| IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(7))))
                .collect();
            let err = convert(
                &fixture,
                &fields,
                rows(1),
                extents,
                Some(dims.clone()),
                "le",
                None,
            )
            .expect_err("overflow");
            assert_eq!(err.issue, ISSUE_OVERFLOW, "{dims:?}");
            assert_eq!(err.arg("expected"), Some("overflow"));
        }
    }

    #[test]
    fn record_tensor_failures_recover_with_a_default() {
        let recovery = MirOperand::Constant(MirConstant::Int(42));
        for bytes in [
            rows(2)[..ROW].to_vec(),
            rows(2)[..ROW + 1].to_vec(),
            rows(3),
        ] {
            let value = load(2, bytes, "le", Some(&recovery)).expect("recovered");
            assert_eq!(value, Value::Int(42));
        }
        let ok = load(2, rows(2), "le", Some(&recovery)).expect("ok");
        assert!(matches!(ok, Value::Tensor(_)));
    }

    #[test]
    fn record_tensor_is_little_endian_only() {
        let err = load(1, rows(1), "be", None).expect_err("be");
        assert_eq!(err.issue, "list_b8_to_tensor_record_big_endian");
    }

    #[test]
    fn record_tensor_refuses_a_genus_without_a_fixed_layout() {
        let mut fixture = q_record();
        let f64_ty = fixture
            .types
            .sized_numeric(Primitive::Float, NumericWidth::F64);
        let err = convert(
            &fixture,
            &[(HEAD, f64_ty)],
            vec![0; 8],
            vec![IndexExpr::Literal(1)],
            None,
            "le",
            None,
        )
        .expect_err("f64 field has no device layout");
        assert_eq!(err.issue, "list_b8_to_tensor_record_layout_refused");
    }
}

/// The dense decoder the device bridge shares with the conversion: byte order, element width and
/// the exact-length rule, with no runner or type table involved.
#[test]
fn the_shared_dense_decoder_reads_bytes_in_the_named_order() {
    let words = [1.5f32, -2.0, 0.25];
    let little: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let big: Vec<u8> = words.iter().flat_map(|word| word.to_be_bytes()).collect();
    let expect = |bytes, big_endian| {
        decode_dense_tensor(bytes, DenseKind::F32, big_endian, vec![3])
            .expect("decodes")
            .logical_values()
            .expect("host readable")
    };
    let wanted = vec![Value::Float(1.5), Value::Float(-2.0), Value::Float(0.25)];
    assert_eq!(expect(little.clone(), false), wanted);
    assert_eq!(expect(big, true), wanted);
    // Read against the wrong order the same bytes are different numbers.
    assert_ne!(expect(little, true), wanted);

    let ints: Vec<u8> = [-5i64, 7]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let tensor = decode_dense_tensor(ints, DenseKind::I64, false, vec![2, 1]).expect("decodes");
    assert_eq!(
        tensor.logical_values().expect("host readable"),
        vec![Value::Int(-5), Value::Int(7)]
    );
    // A byte element has no order, and keeps the allocation.
    let tensor = decode_dense_tensor(vec![9, 8], DenseKind::U8, true, vec![2]).expect("decodes");
    assert_eq!(
        tensor.logical_values().expect("host readable"),
        vec![Value::Int(9), Value::Int(8)]
    );
}

#[test]
fn the_shared_dense_decoder_requires_the_exact_byte_count() {
    let image = vec![0u8; 12];
    // A short, long, or misaligned image, a negative extent, and an overflowing count all miss.
    for (bytes, shape) in [
        (image[..8].to_vec(), vec![3]),
        (image.clone(), vec![2]),
        (image[..11].to_vec(), vec![3]),
        (image.clone(), vec![-3]),
        (image.clone(), vec![i64::MAX, 4]),
    ] {
        assert_eq!(
            decode_dense_tensor(bytes, DenseKind::F32, false, shape.clone()).map(|_| ()),
            Err(DenseDecodeError::Length),
            "{shape:?}"
        );
    }
    // A zero extent takes an empty image only.
    assert!(decode_dense_tensor(Vec::new(), DenseKind::F32, false, vec![0, 5]).is_ok());
    assert_eq!(
        decode_dense_tensor(vec![0; 4], DenseKind::F32, false, vec![0]).map(|_| ()),
        Err(DenseDecodeError::Length)
    );
}

/// A ruled component without a contiguous boundary (`float[4, 7]`) keeps ordinary boxed
/// tensor storage instead of failing construction, so fills and elemental results still work.
#[test]
fn non_byte_aligned_complex_tensor_keeps_boxed_storage() {
    use crate::runtime::tensor_value_typed;

    let mut types = TypeTable::new();
    let width = NumericWidth::float_bits(true, 4, 7).expect("float[4, 7] width");
    let component = types.sized_numeric(Primitive::Float, width);
    let complex = types.complex(component);
    let value = tensor_value_typed(
        &types,
        vec![Value::Complex(1.0, 2.0), Value::Complex(-3.0, 4.0)],
        Some(complex),
        vec![2],
        Span::default(),
    )
    .expect("a narrow complex tensor still constructs");
    let tensor = tensor(value);
    let borrowed = tensor.borrow();
    assert!(
        matches!(borrowed.data.clone_storage(), DenseStorage::Values(items) if items.len() == 2),
        "narrow components keep boxed storage: {:?}",
        borrowed.data
    );
    assert_eq!(borrowed.data.get(0), Some(Value::Complex(1.0, 2.0)));
}
