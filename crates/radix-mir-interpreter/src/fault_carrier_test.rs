use super::*;
use radix_runtime_contract::trap::{ConversionTrap, Trap};

#[test]
fn fault_carrier_text_requires_builtin_definition_identity() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let mut context = MirValidationContext::new(&types);
    let builtin = DefId(2);
    context
        .display_names
        .insert(builtin, "IndexFault.NegativeIndex".into());
    let cell = Rc::new(RefCell::new(FxHashMap::default()));
    assert_eq!(
        fault_carrier_text(
            &context,
            &interner,
            &Value::EnumVariant(builtin, cell.clone())
        )
        .as_deref(),
        Some("expected non-negative integer index")
    );

    // A user enum may reuse the family spelling and carry its own payload;
    // identity, not the display name, keeps the ordinary field read.
    let user = DefId(radix_types::USER_DEF_ID_BASE);
    let nuntius = interner.intern("nuntius");
    let user_cell = Rc::new(RefCell::new(FxHashMap::default()));
    user_cell
        .borrow_mut()
        .insert(nuntius, Value::Str("my own message".into()));
    context
        .display_names
        .insert(user, "IndexFault.NegativeIndex".into());
    assert_eq!(
        fault_carrier_text(&context, &interner, &Value::EnumVariant(user, user_cell)),
        None
    );
}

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

/// Project `.nuntius` from one variant whose display name and payload are given.
fn project_message(display: &str, from_to: Option<(&str, &str)>) -> Result<Value, RunnerError> {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let message_field = interner.intern("nuntius");
    let variant = DefId(2);
    let mut context = MirValidationContext::new(&types);
    context.display_names.insert(variant, display.to_owned());
    let mut fields = FxHashMap::default();
    if let Some((from, to)) = from_to {
        fields.insert(interner.intern("from"), Value::Str(from.into()));
        fields.insert(interner.intern("to"), Value::Str(to.into()));
    }
    let value = Value::EnumVariant(variant, Rc::new(RefCell::new(fields)));
    let program = MirProgram::new();
    let mut host = crate::host::BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.project(value, &MirProjection::Field(message_field), Span::default())
}

fn projected_text(value: Value) -> String {
    let Value::Str(text) = value else {
        panic!("expected text projection, got {value:?}");
    };
    text.as_str().to_owned()
}

#[test]
fn fault_carrier_message_returns_the_bare_sentence() {
    let converted = project_message("ConversioFault.Failed", Some(("textus", "numerus")))
        .expect("conversion carrier projects");
    assert_eq!(
        projected_text(converted),
        "text to integer conversion failed"
    );
    let ranged = project_message("ConversioFault.OutOfRange", Some(("textus", "numerus")))
        .expect("conversion carrier projects");
    assert_eq!(
        projected_text(ranged),
        "text to integer conversion out of range"
    );
    let negative =
        project_message("IndexFault.NegativeIndex", None).expect("index carrier projects");
    assert_eq!(
        projected_text(negative),
        "expected non-negative integer index"
    );
}

#[test]
fn fault_carrier_message_window_sentences_are_detail_free() {
    let list = project_message("IndexFault.ListWindowOutOfBounds", None)
        .expect("list window carrier projects");
    assert_eq!(projected_text(list), "list window out of bounds");
    let text = project_message("IndexFault.TextWindowOutOfBounds", None)
        .expect("text window carrier projects");
    assert_eq!(projected_text(text), "text window out of bounds");
}

#[test]
fn non_fault_enum_message_field_keeps_its_payload() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let message_field = interner.intern("nuntius");
    let variant = DefId(3);
    let mut context = MirValidationContext::new(&types);
    context
        .display_names
        .insert(variant, "Eventum.Ready".to_owned());
    let mut fields = FxHashMap::default();
    fields.insert(message_field, Value::Str("custom message".into()));
    let value = Value::EnumVariant(variant, Rc::new(RefCell::new(fields)));
    let program = MirProgram::new();
    let mut host = crate::host::BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    let projected = runner
        .project(value, &MirProjection::Field(message_field), Span::default())
        .expect("ordinary enum field projects");
    assert_eq!(projected_text(projected), "custom message");
}
