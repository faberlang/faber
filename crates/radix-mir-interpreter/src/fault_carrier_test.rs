use super::*;
use radix_runtime_contract::trap::{ConversionTrap, Trap};

#[test]
fn fault_carrier_schema_requires_exact_text_fields_and_family() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let from = interner.intern("from");
    let to = interner.intern("to");
    let extra = interner.intern("extra");
    let channel = DefId(1);
    let variant = DefId(2);
    let mut context = MirValidationContext::new(&types);
    context.enum_variants.insert(channel, vec![variant]);
    context.variant_parents.insert(variant, channel);
    context
        .display_names
        .insert(variant, "ConversioFault.Failed".into());
    let text = MirType::semantic(types.primitive(Primitive::Textus));
    context
        .variant_fields
        .insert(variant, [(from, text), (to, text)].into_iter().collect());
    let error = RunnerError::trap(
        Span::default(),
        &Trap::Conversion(ConversionTrap::Failed {
            from: "textus".into(),
            to: "numerus".into(),
        }),
    )
    .with_conversion_fault_identity(&ConversionTrap::Failed {
        from: "textus".into(),
        to: "numerus".into(),
    });
    let Some(Value::EnumVariant(actual, fields)) =
        builtin_fault_value(&context, &interner, channel, &error)
    else {
        panic!("missing carrier")
    };
    assert_eq!(actual, variant);
    let fields = fields.borrow();
    assert!(matches!(fields.get(&from), Some(Value::Str(value)) if value.to_string() == "textus"));
    assert!(matches!(fields.get(&to), Some(Value::Str(value)) if value.to_string() == "numerus"));
    drop(fields);
    context
        .variant_fields
        .get_mut(&variant)
        .unwrap()
        .remove(&to);
    assert!(builtin_fault_value(&context, &interner, channel, &error).is_none());
    context
        .variant_fields
        .get_mut(&variant)
        .unwrap()
        .insert(to, text);
    context
        .variant_fields
        .get_mut(&variant)
        .unwrap()
        .insert(extra, text);
    assert!(builtin_fault_value(&context, &interner, channel, &error).is_none());
    context
        .variant_fields
        .get_mut(&variant)
        .unwrap()
        .remove(&extra);
    context
        .variant_fields
        .get_mut(&variant)
        .unwrap()
        .insert(to, MirType::semantic(types.primitive(Primitive::Numerus)));
    assert!(builtin_fault_value(&context, &interner, channel, &error).is_none());
    context
        .variant_fields
        .get_mut(&variant)
        .unwrap()
        .insert(to, text);
    context
        .display_names
        .insert(variant, "OtherFault.Failed".into());
    assert!(builtin_fault_value(&context, &interner, channel, &error).is_none());
}

#[test]
fn fault_carrier_unit_window_and_missing_conversion_facts() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let mut context = MirValidationContext::new(&types);
    let channel = DefId(1);
    let variant = DefId(2);
    context.enum_variants.insert(channel, vec![variant]);
    context.variant_parents.insert(variant, channel);
    context
        .display_names
        .insert(variant, "IndexFault.ListWindowOutOfBounds".into());
    context.variant_fields.insert(variant, FxHashMap::default());
    let error = RunnerError::trap(
        Span::default(),
        &Trap::ListWindowOutOfBounds {
            start: 1,
            end: 2,
            len: 1,
        },
    );
    assert!(matches!(
        builtin_fault_value(&context, &interner, channel, &error),
        Some(Value::EnumVariant(_, _))
    ));
    let error = RunnerError::trap(
        Span::default(),
        &Trap::Conversion(ConversionTrap::Failed {
            from: "a".into(),
            to: "b".into(),
        }),
    );
    context
        .display_names
        .insert(variant, "ConversioFault.Failed".into());
    assert!(builtin_fault_value(&context, &interner, channel, &error).is_none());
}

#[test]
fn fault_carrier_primitive_channels_keep_existing_payloads() {
    let text = failure_channel_value(
        Primitive::Textus,
        Some(("NotFound".into(), "x".into())),
        None,
        "message".into(),
    );
    assert!(matches!(text, Value::Str(value) if value.to_string() == "message"));
    let dynamic = failure_channel_value(
        Primitive::Ignotum,
        Some(("NotFound".into(), "x".into())),
        None,
        "message".into(),
    );
    assert!(matches!(dynamic, Value::Map(_)));
    let plain = failure_channel_value(Primitive::Ignotum, None, None, "message".into());
    assert!(matches!(plain, Value::Str(value) if value.to_string() == "message"));
}
