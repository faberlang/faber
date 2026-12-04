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
            "(mir (schema 3) (program) (types) (symbols))",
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
    let Sexp::List(mut document) = handroll::sexp::parse(&text).unwrap() else {
        panic!("document")
    };
    document[4] = Sexp::List(vec![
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

    // A shared-owned context must retain its own metadata too, even when its
    // serialized arena is identical to a different table's arena.
    let mut other = TypeTable::new();
    other.closing_contract = Some(DefId(6));
    let mut owned_context = MirValidationContext::new(&types);
    owned_context.types = crate::MirTypeTable::Owned(std::rc::Rc::new(other));
    let owned = decode_arena_validated(&text, owned_context).unwrap();
    assert_eq!(owned.validation().types.closing_contract, Some(DefId(6)));
    assert!(owned.validation().types.variant_parent.is_empty());
}
