use super::*;
use crate::{MirInterner, MirProgram, MirValidationContext};
use radix_lexer::Interner;
use radix_types::{Type, TypeTable};

#[test]
fn sexp_arena_document_restores_and_validates() {
    let types = TypeTable::new();
    let mut symbols = Interner::new();
    symbols.intern_raw("hello");
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&symbols);
    let mut program = super::super::tests::sample_program();
    let layout = context
        .layouts
        .layout_id_for_semantic_type(radix_types::TypeId(3))
        .unwrap();
    program.functions[0].return_ty = crate::MirType::with_layout(radix_types::TypeId(3), layout);
    program.functions[0].name = Some(radix_lexer::Symbol(0));
    program.functions[0].blocks.push(crate::MirBlock {
        id: crate::MirBlockId(0),
        statements: vec![],
        terminator: crate::MirTerminator {
            kind: crate::MirTerminatorKind::Return(Some(crate::MirOperand::Constant(
                crate::MirConstant::Bool(true),
            ))),
            span: Default::default(),
        },
        span: Default::default(),
    });
    let text = encode_arena_document(&program, &context).unwrap();
    assert_eq!(text, encode_arena_document(&program, &context).unwrap());
    let result = decode_arena_validated(&text, context).unwrap();
    assert_eq!(result.program(), &program);
    assert_eq!(result.validation().types.snapshot(), types.snapshot());
    assert_eq!(
        result
            .validation()
            .interner
            .as_interner()
            .unwrap()
            .strings(),
        symbols.strings()
    );
}

#[test]
fn sexp_arena_document_rejects_incompatible_contexts() {
    let mut types = TypeTable::new();
    types.intern(Type::Tuple(vec![]));
    let mut symbols = Interner::new();
    symbols.intern_raw("one");
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&symbols);
    let text = encode_arena_document(&MirProgram { functions: vec![] }, &context).unwrap();
    let mut other_types = TypeTable::new();
    other_types.intern(Type::Array(radix_types::TypeId(3)));
    assert_eq!(types.type_count(), other_types.type_count());
    let mut wrong_types = MirValidationContext::new(&other_types);
    wrong_types.interner = MirInterner::Borrowed(&symbols);
    assert!(
        matches!(decode_arena_validated(&text, wrong_types), Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: "incompatible context arenas".into() }))
    );
    let mut other_symbols = Interner::new();
    other_symbols.intern_raw("two");
    let mut wrong_symbols = MirValidationContext::new(&types);
    wrong_symbols.interner = MirInterner::Borrowed(&other_symbols);
    assert!(
        matches!(decode_arena_validated(&text, wrong_symbols), Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: "incompatible context arenas".into() }))
    );
    assert!(decode_arena_validated(&text, MirValidationContext::new(&types)).is_err());
}

#[test]
fn sexp_arena_document_refuses_bad_programs() {
    let types = TypeTable::new();
    let context = MirValidationContext::new(&types);
    let mut program = super::super::tests::sample_program();
    program.functions[0].return_ty = crate::MirType::semantic(radix_types::TypeId(u32::MAX));
    let text = encode_arena_document(&program, &context).unwrap();
    assert!(matches!(decode_arena_validated(&text, context),
        Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: format!("type ID 4294967295 out of range (type count {})", types.type_count()) })));
    assert!(matches!(
        decode_arena_validated(
            "(mir (schema 4) (program) (types) (layouts) (metadata) (symbols))",
            MirValidationContext::new(&types)
        ),
        Err(ValidatedDocumentError::Document(
            DocumentError::ProgramArity(0)
        ))
    ));
}

#[test]
fn sexp_arena_document_rejects_duplicate_symbols() {
    let types = TypeTable::new();
    let context = MirValidationContext::new(&types);
    let text = encode_arena_document(&MirProgram::default(), &context).unwrap();
    let Sexp::List(mut document) = radix_sexp::sexp::parse(&text).unwrap() else {
        panic!("document")
    };
    document[6] = Sexp::List(vec![
        Sexp::Symbol("symbols".into()),
        to_sexp(&Some(vec!["x", "x"])).unwrap(),
    ]);
    assert!(
        matches!(decode_arena_validated(&Sexp::List(document).to_string_pretty(), context),
        Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: "duplicate symbol string".into() }))
    );
}

#[test]
fn sexp_arena_document_preserves_supplied_typecheck_metadata() {
    use radix_types::{DefId, ResolvedGenericCall};

    let mut types = TypeTable::new();
    types.variant_parent.insert(DefId(1), DefId(2));
    types.ordering_contract = Some(DefId(3));
    types.ordering_contract_bindings.insert(DefId(4));
    types.resolved_generic_calls.push(ResolvedGenericCall {
        call_span: Default::default(),
        call_id: None,
        callee: Some(DefId(5)),
        bindings: vec![],
    });
    let context = MirValidationContext::new(&types);
    let text = encode_arena_document(&MirProgram::default(), &context).unwrap();
    let decoded = decode_arena_validated(&text, context).unwrap();
    let restored = &decoded.validation().types;
    assert_eq!(restored.variant_parent.get(&DefId(1)), Some(&DefId(2)));
    assert_eq!(restored.ordering_contract, Some(DefId(3)));
    assert!(restored.ordering_contract_bindings.contains(&DefId(4)));
    assert_eq!(
        restored.resolved_generic_calls,
        types.resolved_generic_calls
    );

    // A shared-owned context with different metadata must not replace the document's.
    let mut other = TypeTable::new();
    other.closing_contract = Some(DefId(6));
    let mut owned_context = MirValidationContext::new(&types);
    owned_context.types = crate::MirTypeTable::Owned(std::rc::Rc::new(other));
    assert!(matches!(decode_arena_validated(&text, owned_context),
        Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: "incompatible context metadata".into() })));
}

#[test]
fn sexp_arena_document_checks_supplied_metadata() {
    use radix_types::DefId;
    let types = TypeTable::new();
    let program = MirProgram::default();
    let empty = MirValidationContext::new(&types);
    let mut original = MirValidationContext::new(&types);
    original.package_product = Some("first".into());
    original.method_defs.extend([DefId(2), DefId(1)]);
    original
        .struct_contracts
        .entry(DefId(8))
        .or_default()
        .extend([DefId(4), DefId(3)]);
    let text = encode_arena_document(&program, &original).unwrap();
    let decoded = decode_arena_validated(&text, original.clone()).unwrap();
    assert_eq!(
        encode_arena_document(decoded.program(), decoded.validation()).unwrap(),
        text
    );
    let self_decoded = decode_self_contained(&text).unwrap();
    assert_eq!(
        encode_arena_document(self_decoded.program(), self_decoded.validation()).unwrap(),
        text
    );
    let reject = |text: &str, context| {
        assert!(matches!(decode_arena_validated(text, context),
        Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: "incompatible context metadata".into() })))
    };
    reject(&text, empty.clone());
    let empty_text = encode_arena_document(&program, &empty).unwrap();
    reject(&empty_text, original.clone());
    let mut conflicting = original.clone();
    conflicting.package_product = Some("second".into());
    reject(&text, conflicting);
    let mut conflicting_set = original.clone();
    conflicting_set
        .struct_contracts
        .get_mut(&DefId(8))
        .unwrap()
        .remove(&DefId(3));
    reject(&text, conflicting_set);

    // Set order in the wire representation does not change compatibility.
    let Sexp::List(mut document) = radix_sexp::sexp::parse(&text).unwrap() else {
        panic!()
    };
    let Sexp::List(field) = &mut document[5] else {
        panic!()
    };
    let Sexp::List(fields) = &mut field[1] else {
        panic!()
    };
    let Sexp::List(methods) = fields.iter_mut().find(|f| matches!(f, Sexp::List(v) if v.first() == Some(&Sexp::Symbol("method_defs".into())))).unwrap() else { panic!() };
    let Sexp::List(ids) = &mut methods[1] else {
        panic!()
    };
    ids.reverse();
    let reordered = Sexp::List(document).to_string_pretty();
    let decoded = decode_arena_validated(&reordered, original).unwrap();
    assert_eq!(
        encode_arena_document(decoded.program(), decoded.validation()).unwrap(),
        text
    );
}

#[test]
fn sexp_self_contained_restores_layouts_and_closure_metadata() {
    use crate::{
        MirCaptureMode, MirClosureCapture, MirClosureEnvironment, MirClosureEnvironmentId,
        MirFunctionId, MirLayoutKind, MirLocalId, MirPlace, MirScalarLayout, MirType,
    };
    use radix_types::{DefId, TypeId};
    let mut types = TypeTable::new();
    types.variant_parent.insert(DefId(9), DefId(8));
    types.ordering_contract = Some(DefId(11));
    types.ordering_contract_bindings.insert(DefId(12));
    types
        .resolved_generic_calls
        .push(radix_types::ResolvedGenericCall {
            call_span: Default::default(),
            call_id: None,
            callee: Some(DefId(13)),
            bindings: vec![],
        });
    let mut symbols = Interner::new();
    let name = symbols.intern_raw("capture");
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&symbols);
    let custom = context
        .layouts
        .set_type_layout(TypeId(3), MirLayoutKind::Scalar(MirScalarLayout::Bool));
    let ty = MirType::with_layout(TypeId(3), custom);
    context.closure_environments.insert(
        MirClosureEnvironmentId(0),
        MirClosureEnvironment {
            id: MirClosureEnvironmentId(0),
            function: MirFunctionId(0),
            value_ty: ty,
            environment_local: MirLocalId(0),
            captures: vec![MirClosureCapture {
                source: DefId(1),
                name,
                ty,
                source_place: MirPlace::local(MirLocalId(0)),
                mode: MirCaptureMode::Value,
            }],
        },
    );
    context.method_defs.insert(DefId(4));
    context.method_defs.insert(DefId(2));
    context
        .struct_fields
        .entry(DefId(5))
        .or_default()
        .insert(name, ty);
    context.struct_field_order.insert(DefId(5), vec![name]);
    context
        .optional_struct_fields
        .entry(DefId(5))
        .or_default()
        .insert(name);
    context.functions.insert(
        DefId(6),
        crate::MirFunctionSignature {
            params: vec![],
            return_ty: ty,
            error_ty: None,
        },
    );
    context.scalar_value_domains.insert(
        TypeId(3),
        crate::MirScalarValueDomain::IntegerRange { min: -4, max: 7 },
    );
    context.display_tokens.assign(
        MirFunctionId(7),
        &radix_runtime_contract::display_tokens::DisplayTokens::latin(),
    );
    let mut program = super::super::tests::sample_program();
    program.functions[0].return_ty =
        MirType::semantic(types.primitive(radix_types::Primitive::Void));
    program.functions[0].locals.push(crate::MirLocal {
        id: MirLocalId(0),
        name: None,
        ty,
        mutable: true,
        span: Default::default(),
    });
    program.functions[0].blocks.push(crate::MirBlock {
        id: crate::MirBlockId(0),
        statements: vec![crate::MirStatement {
            kind: crate::MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: crate::MirAggregate {
                    kind: crate::MirAggregateKind::ClosureEnvironment(MirClosureEnvironmentId(0)),
                    ty,
                    fields: crate::MirAggregateFields::Named(vec![crate::MirNamedOperand {
                        name,
                        value: crate::MirOperand::Constant(crate::MirConstant::Bool(true)),
                    }]),
                },
            },
            span: Default::default(),
        }],
        terminator: crate::MirTerminator {
            kind: crate::MirTerminatorKind::Return(None),
            span: Default::default(),
        },
        span: Default::default(),
    });
    let text = encode_arena_document(&program, &context).unwrap();
    let supplied = decode_arena_validated(&text, context.clone()).unwrap();
    assert_eq!(
        encode_arena_document(supplied.program(), supplied.validation()).unwrap(),
        text
    );
    let decoded = decode_self_contained(&text).unwrap();
    assert_eq!(decoded.program(), &program);
    assert_eq!(decoded.validation().layouts, context.layouts);
    assert_eq!(
        decoded.validation().closure_environments,
        context.closure_environments
    );
    assert_eq!(
        decoded.validation().types.variant_parent,
        types.variant_parent
    );
    assert_eq!(
        decoded.validation().types.ordering_contract,
        types.ordering_contract
    );
    assert_eq!(
        decoded.validation().types.resolved_generic_calls,
        types.resolved_generic_calls
    );
    assert_eq!(decoded.validation().functions, context.functions);
    assert_eq!(decoded.validation().struct_fields, context.struct_fields);
    assert_eq!(
        decoded.validation().optional_struct_fields,
        context.optional_struct_fields
    );
    assert_eq!(
        decoded.validation().scalar_value_domains,
        context.scalar_value_domains
    );
    assert_eq!(decoded.validation().display_tokens, context.display_tokens);
    assert_eq!(
        encode_arena_document(decoded.program(), decoded.validation()).unwrap(),
        text
    );
    let mut wrong = MirValidationContext::new(&types);
    wrong.interner = MirInterner::Borrowed(&symbols);
    assert!(
        matches!(decode_arena_validated(&text, wrong), Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: "incompatible context layouts".into() }))
    );
    let mut missing = context.clone();
    missing.closure_environments.clear();
    let missing_text = encode_arena_document(&program, &missing).unwrap();
    assert!(matches!(
        decode_self_contained(&missing_text),
        Err(ValidatedDocumentError::Validation(_))
    ));
}

#[test]
fn sexp_self_contained_rejects_bad_references_and_cycles() {
    use crate::{MirDeviceViewElement, MirDeviceViewLayout, MirLayoutKind, MirScalarLayout};
    use radix_types::{Type, TypeId};
    let types = TypeTable::new();
    let context = MirValidationContext::new(&types);
    let original = encode_arena_document(&MirProgram::default(), &context).unwrap();
    let replace = |name: &str, payload: Sexp| {
        let Sexp::List(mut fields) = radix_sexp::sexp::parse(&original).unwrap() else {
            panic!()
        };
        let field = fields.iter_mut().find(|field| matches!(field, Sexp::List(items) if items.first() == Some(&Sexp::Symbol(name.into())))).unwrap();
        *field = Sexp::List(vec![Sexp::Symbol(name.into()), payload]);
        Sexp::List(fields).to_string_pretty()
    };
    let mut cyclic = TypeTable::new();
    let id = TypeId(cyclic.type_count() as u32);
    cyclic.intern(Type::Tuple(vec![id]));
    let text = replace("types", to_sexp(&cyclic.snapshot()).unwrap());
    assert!(
        matches!(decode_self_contained(&text), Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: "cyclic type references".into() }))
    );
    let mut null_only = TypeTable::new();
    let none = null_only.primitive(radix_types::Primitive::None);
    null_only.intern(Type::Union(vec![none]));
    let text = replace("types", to_sexp(&null_only.snapshot()).unwrap());
    assert!(
        matches!(decode_self_contained(&text), Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: "nullable union has no non-null arm".into() }))
    );
    let mut normal_union = TypeTable::new();
    let none = normal_union.primitive(radix_types::Primitive::None);
    normal_union.intern(Type::Union(vec![none, TypeId(3)]));
    let text = replace("types", to_sexp(&normal_union.snapshot()).unwrap());
    assert!(decode_self_contained(&text).is_ok());
    let mut invalid = MirValidationContext::new(&types);
    let mut view = MirDeviceViewLayout::materialized_row_major(MirScalarLayout::U8, 1);
    view.element = MirDeviceViewElement::Record(TypeId(u32::MAX));
    invalid
        .layouts
        .insert_layout(MirLayoutKind::DeviceView(view));
    let text = encode_arena_document(&MirProgram::default(), &invalid).unwrap();
    assert!(
        matches!(decode_self_contained(&text), Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: "invalid layout type reference".into() }))
    );
    let mut invalid = MirValidationContext::new(&types);
    invalid
        .layouts
        .set_type_layout(TypeId(u32::MAX), MirLayoutKind::Void);
    let text = encode_arena_document(&MirProgram::default(), &invalid).unwrap();
    assert!(
        matches!(decode_self_contained(&text), Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: "invalid layout binding".into() }))
    );
    let mut invalid_program = super::super::tests::sample_program();
    invalid_program.functions[0].return_ty =
        crate::MirType::with_layout(TypeId(3), crate::MirLayoutId(u32::MAX));
    let text = encode_arena_document(&invalid_program, &context).unwrap();
    assert!(
        matches!(decode_self_contained(&text), Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: format!("layout ID 4294967295 out of range (layout count {})", context.layouts.layout_count()) }))
    );
    let mut invalid = MirValidationContext::new(&types);
    let interner = Interner::new();
    invalid.interner = MirInterner::Borrowed(&interner);
    invalid
        .struct_field_order
        .insert(radix_types::DefId(1), vec![radix_lexer::Symbol(3)]);
    let text = encode_arena_document(&MirProgram::default(), &invalid).unwrap();
    assert!(
        matches!(decode_self_contained(&text), Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: "symbol ID 3 out of range (symbol count 0)".into() }))
    );
    let mut named_program = MirProgram::default();
    let mut function = super::super::tests::sample_program().functions.remove(0);
    function.name = Some(radix_lexer::Symbol(0));
    named_program.functions.push(function);
    let text = encode_arena_document(&named_program, &context).unwrap();
    assert!(
        matches!(decode_self_contained(&text), Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: "symbol ID 0 out of range (symbol count 0)".into() }))
    );
    assert!(matches!(
        decode_self_contained("(mir (schema 4) (program) (types) (layouts) (metadata) (symbols))"),
        Err(ValidatedDocumentError::Document(
            DocumentError::ProgramArity(0)
        ))
    ));
}

#[test]
fn sexp_self_contained_rejects_duplicate_metadata_members() {
    let types = TypeTable::new();
    let mut context = MirValidationContext::new(&types);
    context.method_defs.insert(radix_types::DefId(1));
    let text = encode_arena_document(&MirProgram::default(), &context).unwrap();
    let Sexp::List(mut document) = radix_sexp::sexp::parse(&text).unwrap() else {
        panic!()
    };
    let Sexp::List(metadata_field) = &mut document[5] else {
        panic!()
    };
    let Sexp::List(fields) = &mut metadata_field[1] else {
        panic!()
    };
    let Sexp::List(methods) = fields.iter_mut().find(|f| matches!(f, Sexp::List(v) if v.first() == Some(&Sexp::Symbol("method_defs".into())))).unwrap() else { panic!() };
    let Sexp::List(ids) = &mut methods[1] else {
        panic!()
    };
    ids.push(ids[0].clone());
    assert!(
        matches!(decode_self_contained(&Sexp::List(document).to_string_pretty()), Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: "duplicate metadata set member".into() }))
    );
}

#[test]
fn sexp_self_contained_checks_generic_witness_references() {
    use radix_types::{
        DefId, GenericBindingSource, GenericWitness, ResolvedGenericBinding, ResolvedGenericCall,
        TypeId,
    };
    let mut symbols = Interner::new();
    let name = symbols.intern_raw("T");
    let mut types = TypeTable::new();
    types.resolved_generic_calls.push(ResolvedGenericCall {
        call_span: Default::default(),
        call_id: None,
        callee: Some(DefId(1)),
        bindings: vec![ResolvedGenericBinding {
            name,
            source: GenericBindingSource::Explicit,
            witness: GenericWitness::Type(TypeId(3)),
        }],
    });
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&symbols);
    let text = encode_arena_document(&MirProgram::default(), &context).unwrap();
    let decoded = decode_self_contained(&text).unwrap();
    assert_eq!(
        decoded.validation().types.resolved_generic_calls,
        types.resolved_generic_calls
    );
    assert_eq!(
        encode_arena_document(decoded.program(), decoded.validation()).unwrap(),
        text
    );
    drop(context);
    types.resolved_generic_calls[0].bindings[0].witness = GenericWitness::Type(TypeId(u32::MAX));
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&symbols);
    let text = encode_arena_document(&MirProgram::default(), &context).unwrap();
    assert!(
        matches!(decode_self_contained(&text), Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: format!("type ID 4294967295 out of range (type count {})", types.type_count()) }))
    );
}

#[test]
fn sexp_self_contained_rejects_incoherent_variant_metadata() {
    use radix_types::DefId;
    let types = TypeTable::new();
    let mut context = MirValidationContext::new(&types);
    context.enum_variants.insert(DefId(1), vec![DefId(2)]);
    context.variant_parents.insert(DefId(2), DefId(1));
    let text = encode_arena_document(&MirProgram::default(), &context).unwrap();
    let decoded = decode_self_contained(&text).unwrap();
    assert_eq!(
        decoded.validation().variant_positions.get(&DefId(2)),
        Some(&0)
    );
    assert_eq!(
        encode_arena_document(decoded.program(), decoded.validation()).unwrap(),
        text
    );
    context
        .enum_variants
        .get_mut(&DefId(1))
        .unwrap()
        .push(DefId(2));
    let text = encode_arena_document(&MirProgram::default(), &context).unwrap();
    assert!(
        matches!(decode_self_contained(&text), Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: "incoherent enum variant metadata".into() }))
    );
}
