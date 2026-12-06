use super::*;
use radix_lexer::Interner;
use radix_mir::{
    MirBlockId, MirFunction, MirFunctionId, MirOperand, MirProgram, MirProjection, MirType,
    MirValidationContext, MirValueId,
};
use radix_mir_values::value::{FieldOrder, StructFieldOrder};
use radix_types::{NumericWidth, TypeTable};

#[test]
fn complex_list_decode_index_mutate_encode() {
    for (width, little, big) in [
        (
            NumericWidth::F16,
            vec![0, 0x3c, 0, 0xc0],
            vec![0x3c, 0, 0xc0, 0],
        ),
        (
            NumericWidth::F32,
            vec![0, 0, 0x80, 0x3f, 0, 0, 0, 0xc0],
            vec![0x3f, 0x80, 0, 0, 0xc0, 0, 0, 0],
        ),
    ] {
        let mut types = TypeTable::new();
        let component = types.sized_numeric(Primitive::Float, width);
        let complex = types.complex(component);
        let list = types.array(complex);
        let bits = types.bits(BitsWidth::B8);
        let bytes = types.array(bits);
        let mut interner = Interner::new();
        let le = interner.intern("le");
        let be = interner.intern("be");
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
            return_ty: MirType::semantic(list),
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        });
        let mut host = crate::host::BufferHost::default();
        let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
        runner.push_frame(MirFunctionId(0), MirBlockId(0));
        let malformed = Value::Bytes(vec![0].into());
        let error = runner
            .convert_complex(&malformed, bytes, list, &[le], None, Span::default())
            .unwrap()
            .unwrap_err();
        assert_eq!(error.code, "runner_conversion");
        assert_eq!(error.issue, "runner_bits_list_length_mismatch");
        let error = runner
            .convert_complex(
                &Value::Bytes(little.clone().into()),
                bytes,
                list,
                &[],
                None,
                Span::default(),
            )
            .unwrap()
            .unwrap_err();
        assert_eq!(
            error.issue,
            "runner_complex_byte_conversion_missing_le_be_hint"
        );
        let nan_image = match width {
            NumericWidth::F16 => vec![1, 0x7c, 0, 0x3c],
            NumericWidth::F32 => vec![1, 0, 0x80, 0x7f, 0, 0, 0x80, 0x3f],
            _ => unreachable!(),
        };
        let mut nan_big = nan_image.clone();
        let component_bytes = nan_big.len() / 2;
        for part in nan_big.chunks_exact_mut(component_bytes) {
            part.reverse();
        }
        let nan = runner
            .convert_complex(
                &Value::Bytes(nan_image.into()),
                bytes,
                list,
                &[le],
                None,
                Span::default(),
            )
            .unwrap()
            .unwrap();
        let encoded = runner
            .convert_complex(&nan, list, bytes, &[be], None, Span::default())
            .unwrap()
            .unwrap();
        let Value::Array(output) = encoded else {
            panic!("byte list")
        };
        assert_eq!(
            bytes_of_list(&output.borrow(), Span::default()).unwrap(),
            nan_big
        );
        for (image, hint, other, expected) in [(&little, le, be, &big), (&big, be, le, &little)] {
            let input = Value::Bytes(image.clone().into());
            let decoded = runner
                .convert_complex(&input, bytes, list, &[hint], None, Span::default())
                .unwrap()
                .unwrap();
            let Value::ComplexList(cell) = &decoded else {
                panic!("packed list")
            };
            assert_eq!(cell.borrow().bytes().unwrap(), little);
            assert_eq!(cell.borrow().len(), 1);
            assert_eq!(
                Runner::<crate::host::BufferHost>::collection_index(
                    decoded.clone(),
                    &Value::Int(0),
                    Span::default()
                )
                .unwrap(),
                Value::Complex(1.0, -2.0)
            );
            let order = StructFieldOrder::default();
            assert_eq!(
                decoded
                    .display(&interner, FieldOrder::new(&order, &order), Span::default())
                    .unwrap(),
                "[1.0 - 2.0i]"
            );
            runner
                .frames
                .last_mut()
                .unwrap()
                .values
                .insert(MirValueId(0), Value::Int(0));
            let projection = MirProjection::Index(MirOperand::Value(MirValueId(0)));
            let encoded = runner
                .convert_complex(&decoded, list, bytes, &[other], None, Span::default())
                .unwrap()
                .unwrap();
            let Value::Array(result) = encoded else {
                panic!("byte list")
            };
            assert_eq!(
                bytes_of_list(&result.borrow(), Span::default()).unwrap(),
                *expected
            );
            runner
                .project_write(
                    decoded.clone(),
                    &projection,
                    Value::Complex(-1.0, 2.0),
                    Span::default(),
                )
                .unwrap();
            assert_eq!(
                Runner::<crate::host::BufferHost>::collection_index(
                    decoded.clone(),
                    &Value::Int(0),
                    Span::default()
                )
                .unwrap(),
                Value::Complex(-1.0, 2.0)
            );
            let order = StructFieldOrder::default();
            assert_eq!(
                decoded
                    .display(&interner, FieldOrder::new(&order, &order), Span::default())
                    .unwrap(),
                "[-1.0 + 2.0i]"
            );
            let encoded = runner
                .convert_complex(&decoded, list, bytes, &[hint], None, Span::default())
                .unwrap()
                .unwrap();
            let Value::Array(result) = encoded else {
                panic!("byte list")
            };
            let expected_mutated = match (width, hint == le) {
                (NumericWidth::F16, true) => vec![0, 0xbc, 0, 0x40],
                (NumericWidth::F16, false) => vec![0xbc, 0, 0x40, 0],
                (NumericWidth::F32, true) => vec![0, 0, 0x80, 0xbf, 0, 0, 0, 0x40],
                (NumericWidth::F32, false) => vec![0xbf, 0x80, 0, 0, 0x40, 0, 0, 0],
                _ => unreachable!(),
            };
            assert_eq!(
                bytes_of_list(&result.borrow(), Span::default()).unwrap(),
                expected_mutated
            );
            runner
                .frames
                .last_mut()
                .unwrap()
                .values
                .insert(MirValueId(0), Value::Int(1));
            let error = runner
                .project_write(
                    decoded.clone(),
                    &projection,
                    Value::Complex(0.0, 0.0),
                    Span::default(),
                )
                .unwrap_err();
            assert_eq!(error.arg("fault_family").as_deref(), Some("IndexFault"));
            assert_eq!(
                error.arg("fault_variant").as_deref(),
                Some("ListIndexOutOfBounds")
            );
        }
    }
}

#[test]
fn complex_list_construct_packs_supported_and_preserves_non_aligned() {
    use radix_mir::{MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind};
    use radix_types::IndexExpr;
    let mut types = TypeTable::new();
    let component = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let complex = types.complex(component);
    let plain = types.array(complex);
    let alias = types.intern(Type::Alias(radix_types::DefId(42), plain));
    let capacity = types.intern_index(IndexExpr::Literal(2));
    let bounded = types.bounded_array(complex, capacity);
    let ranged = types.ranged_array(complex, 1, Some(2));
    let narrow = types.sized_numeric(
        Primitive::Float,
        NumericWidth::float_bits(true, 4, 7).unwrap(),
    );
    let narrow_complex = types.complex(narrow);
    let boxed = types.array(narrow_complex);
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
        return_ty: MirType::semantic(plain),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    let interner = Interner::new();
    let mut host = crate::host::BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), Value::Complex(1.0, -2.0));
    for (ty, packed) in [
        (plain, true),
        (alias, true),
        (bounded, true),
        (ranged, true),
        (boxed, false),
    ] {
        let aggregate = MirAggregate {
            kind: MirAggregateKind::Array,
            ty: MirType::semantic(ty),
            fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                MirOperand::Value(MirValueId(0)),
            )]),
        };
        let value = runner.eval_construct(&aggregate, Span::default()).unwrap();
        if packed {
            let Value::ComplexList(cell) = value else {
                panic!("expected packed list")
            };
            assert_eq!(
                cell.borrow().bytes().unwrap(),
                &[0, 0, 0x80, 0x3f, 0, 0, 0, 0xc0]
            );
            runner
                .frames
                .last_mut()
                .unwrap()
                .values
                .insert(MirValueId(1), Value::ComplexList(cell));
            let spread = MirAggregate {
                kind: MirAggregateKind::Array,
                ty: MirType::semantic(ty),
                fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Spread(
                    MirOperand::Value(MirValueId(1)),
                )]),
            };
            let Value::ComplexList(spread_cell) =
                runner.eval_construct(&spread, Span::default()).unwrap()
            else {
                panic!("expected packed list after spread");
            };
            assert_eq!(
                spread_cell.borrow().bytes().unwrap(),
                &[0, 0, 0x80, 0x3f, 0, 0, 0, 0xc0]
            );
        } else {
            assert!(matches!(value, Value::Array(_)));
            runner
                .frames
                .last_mut()
                .unwrap()
                .values
                .insert(MirValueId(1), value);
            let spread = MirAggregate {
                kind: MirAggregateKind::Array,
                ty: MirType::semantic(ty),
                fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Spread(
                    MirOperand::Value(MirValueId(1)),
                )]),
            };
            let Value::Array(cell) = runner.eval_construct(&spread, Span::default()).unwrap()
            else {
                panic!("expected boxed list");
            };
            assert!(matches!(
                cell.borrow().as_slice(),
                [Value::Complex(1.0, -2.0)]
            ));
        }
    }
}
