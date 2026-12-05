use super::*;
use radix_types::{Primitive, TypeTable};

#[test]
fn nested_record_translation_uses_resolved_child_layout() {
    let mut interner = radix_lexer::Interner::new();
    let outer = interner.intern("outer");
    let leaf = interner.intern("leaf");
    let types = TypeTable::new();
    // Deliberately not a record type: translation must use the resolved
    // child layout, not attempt to resolve the element's type again.
    let placeholder = types.primitive(Primitive::Void);
    let child = MirStructLayout {
        fields: vec![MirStructField {
            name: leaf,
            offset: 0,
            size: 4,
            align: 4,
            element: MirDeviceViewElement::Scalar(MirScalarLayout::F32),
            nested_layout: None,
            nested_def: None,
        }],
        size: 4,
        align: 4,
    };
    let mut layout = MirStructLayout {
        fields: vec![MirStructField {
            name: outer,
            offset: 0,
            size: 4,
            align: 4,
            element: MirDeviceViewElement::Record(placeholder),
            nested_layout: Some(Box::new(child)),
            nested_def: None,
        }],
        size: 4,
        align: 4,
    };
    let record = record_from_resolved_layout("config", &layout, &interner).unwrap();
    let Type::Record(child) = &record.fields[0].ty else {
        panic!("nested record")
    };
    assert_eq!(child.fields[0].name, "leaf");
    assert_eq!(child.fields[0].ty, Type::Scalar(ScalarType::F32));

    layout.fields[0].nested_layout = None;
    assert!(matches!(
        record_from_resolved_layout("config", &layout, &interner),
        Err(LowerError::RecordField {
            class: RefusalClass::Internal,
            ..
        })
    ));
}
