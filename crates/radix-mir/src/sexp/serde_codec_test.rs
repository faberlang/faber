use super::{
    CodecError, DocumentError, ValidatedDocumentError, decode_document, decode_validated,
    encode_document, from_sexp, to_sexp,
};
use crate::{MirFunction, MirFunctionId, MirProgram, MirType};
use radix_lexer::Span;
use radix_types::{TypeId, TypeTable};

pub(super) fn sample_program() -> MirProgram {
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(7),
            source: None,
            name: None,
            params: Vec::new(),
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: Vec::new(),
            return_ty: MirType::semantic(TypeId(3)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

#[test]
fn sexp_document_round_trips_program() {
    let program = sample_program();
    let text = encode_document(&program).unwrap();
    assert_eq!(text, encode_document(&program).unwrap());
    assert_eq!(decode_document(&text).unwrap(), program);
}

#[test]
fn sexp_document_carries_envelope_and_named_fields() {
    let text = encode_document(&sample_program()).unwrap();
    assert!(text.contains("(schema 2)"), "{text}");
    assert!(text.contains("program"), "{text}");
    assert!(text.contains("functions"), "{text}");
    assert!(text.contains("id"), "{text}");
}

#[test]
fn sexp_document_fails_closed() {
    for (input, expected) in [
        (
            "mir",
            DocumentError::Envelope(super::super::EnvelopeError::InvalidEnvelope),
        ),
        (
            "(mir (schema 1) (program (functions)))",
            DocumentError::Envelope(super::super::EnvelopeError::UnsupportedSchema(1)),
        ),
        (
            "(mir (schema 2) (program (functions)) (extra))",
            DocumentError::Fields(super::super::FieldError::UnknownField {
                name: "extra".into(),
            }),
        ),
        (
            "(mir (schema 2))",
            DocumentError::Fields(super::super::FieldError::MissingField {
                name: "program".into(),
            }),
        ),
        ("(mir (schema 2) (program))", DocumentError::ProgramArity(0)),
        (
            "(mir (schema 2) (program (functions)) (program (functions)))",
            DocumentError::Fields(super::super::FieldError::DuplicateField {
                name: "program".into(),
            }),
        ),
    ] {
        assert_eq!(decode_document(input), Err(expected), "{input}");
    }
    assert!(matches!(
        decode_document("(mir (schema 2) (program 1))"),
        Err(DocumentError::Codec(_))
    ));
    assert!(matches!(
        decode_document("(mir (schema 2) (program (functions (1))))"),
        Err(DocumentError::Codec(_))
    ));
}

#[test]
fn sexp_scalars_keep_exact_bits() {
    assert_eq!(to_sexp(&f64::NAN).unwrap().to_string_compact(), {
        format!("(f64-bits {})", f64::NAN.to_bits())
    });
    let text = to_sexp(&-0.0_f64).unwrap().to_string_compact();
    let bits: f64 = from_sexp(radix_sexp::sexp::parse(&text).unwrap()).unwrap();
    assert_eq!(bits.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(
        from_sexp::<u64>(to_sexp(&u64::MAX).unwrap()).unwrap(),
        u64::MAX
    );
    assert_eq!(
        from_sexp::<i64>(to_sexp(&i64::MIN).unwrap()).unwrap(),
        i64::MIN
    );
    assert_eq!(
        from_sexp::<Vec<u8>>(to_sexp(&vec![0_u8, 255]).unwrap()).unwrap(),
        vec![0, 255]
    );
    assert_eq!(
        from_sexp::<String>(to_sexp(&"+++ not a section".to_owned()).unwrap()).unwrap(),
        "+++ not a section"
    );
}

#[test]
fn sexp_codec_rejects_wrong_node_shapes() {
    assert_eq!(
        from_sexp::<Vec<u64>>(radix_sexp::sexp::Sexp::Uint(1)).unwrap_err(),
        CodecError {
            message: "expected list".into()
        }
    );
    assert_eq!(
        from_sexp::<u32>(radix_sexp::sexp::Sexp::Int(-1)).unwrap_err(),
        CodecError {
            message: "expected unsigned integer".into()
        }
    );
    assert_eq!(
        from_sexp::<f64>(radix_sexp::sexp::Sexp::Uint(1)).unwrap_err(),
        CodecError {
            message: "expected f64-bits node".into()
        }
    );
}

#[test]
fn sexp_document_decodes_to_a_validated_token() {
    let text = encode_document(&MirProgram::default()).unwrap();
    let types = TypeTable::new();
    let context = crate::MirValidationContext::new(&types);
    let validated = decode_validated(&text, context).unwrap();
    assert!(validated.program().functions.is_empty());

    let malformed = "(mir (schema 2) (program 1))";
    assert!(matches!(
        decode_validated(malformed, crate::MirValidationContext::new(&types)),
        Err(ValidatedDocumentError::Document(_))
    ));
}

#[test]
fn sexp_document_reports_structured_validation_errors() {
    let invalid = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: Vec::new(),
            return_ty: MirType::semantic(TypeId(0)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let text = encode_document(&invalid).unwrap();
    let types = TypeTable::new();
    let result = decode_validated(&text, crate::MirValidationContext::new(&types));
    match result {
        Err(ValidatedDocumentError::Validation(errors)) => assert!(!errors.is_empty()),
        other => panic!("expected validation errors, got {other:?}"),
    }
}

#[test]
fn sexp_document_rejects_unknown_payload_fields() {
    let input = "(mir (schema 2) (program ((functions ()) (typo 1))))";
    assert!(
        matches!(decode_document(input), Err(DocumentError::Codec(error)) if error == (CodecError { message: "unknown field typo".into() }))
    );

    let text = encode_document(&sample_program()).unwrap();
    let text = text.replacen("(is_async", "(typo 1) (is_async", 1);
    assert!(
        matches!(decode_document(&text), Err(DocumentError::Codec(error)) if error == (CodecError { message: "unknown field typo".into() }))
    );
}

#[test]
fn sexp_codec_rejects_unknown_struct_variant_field() {
    #[derive(Debug, serde::Deserialize)]
    enum Example {
        Item { value: u32 },
    }
    let node = radix_sexp::sexp::parse("(Item (struct ((value 1) (typo 2))))").unwrap();
    assert!(
        matches!(from_sexp::<Example>(node), Err(error) if error == (CodecError { message: "unknown field typo".into() }))
    );
    let node = radix_sexp::sexp::parse("(Item (struct ((value 1))))").unwrap();
    assert!(matches!(
        from_sexp::<Example>(node),
        Ok(Example::Item { value: 1 })
    ));
}

#[test]
fn sexp_document_rejects_out_of_range_type_ids() {
    let types = TypeTable::new();
    let mut program = sample_program();
    program.functions[0].return_ty = MirType::semantic(TypeId(u32::MAX));
    let text = encode_document(&program).unwrap();
    assert!(
        matches!(decode_validated(&text, crate::MirValidationContext::new(&types)),
        Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: format!("type ID 4294967295 out of range (type count {})", types.type_count()) }))
    );
    program.functions[0].return_ty = MirType::semantic(TypeId(0));
    program.functions[0].error_ty = Some(MirType::semantic(TypeId(u32::MAX)));
    let text = encode_document(&program).unwrap();
    assert!(
        matches!(decode_validated(&text, crate::MirValidationContext::new(&types)),
        Err(ValidatedDocumentError::Document(DocumentError::Codec(error))) if error == (CodecError { message: format!("type ID 4294967295 out of range (type count {})", types.type_count()) }))
    );
}

#[test]
fn sexp_codec_uses_canonical_english_variants() {
    use crate::{MirConstant, MirParamMode};
    for (mode, spelling) in [
        (MirParamMode::Ref, "Ref"),
        (MirParamMode::MutRef, "MutRef"),
        (MirParamMode::Move, "Move"),
    ] {
        let node = to_sexp(&mode).unwrap();
        assert_eq!(node.to_string_compact(), spelling);
        assert_eq!(from_sexp::<MirParamMode>(node).unwrap(), mode);
    }
    assert!(from_sexp::<MirParamMode>(radix_sexp::sexp::Sexp::Symbol("De".into())).is_err());
    let value = MirConstant::Bytes(vec![1, 2]);
    let node = to_sexp(&value).unwrap();
    assert_eq!(node.to_string_compact(), "(Bytes (newtype (1 2)))");
    assert_eq!(from_sexp::<MirConstant>(node).unwrap(), value);
}

#[test]
fn sexp_document_uses_english_parameter_modes() {
    let mut program = sample_program();
    program.functions[0].params.push(crate::MirParam {
        local: crate::MirLocalId(0),
        name: None,
        ty: MirType::semantic(TypeId(3)),
        mode: crate::MirParamMode::Ref,
        span: Span::default(),
    });
    let text = encode_document(&program).unwrap();
    assert!(text.contains("(mode Ref)"), "{text}");
    assert_eq!(decode_document(&text).unwrap(), program);
    let legacy = text.replace("(mode Ref)", "(mode De)");
    assert!(matches!(
        decode_document(&legacy),
        Err(DocumentError::Codec(_))
    ));
}

#[test]
fn sexp_validated_document_checks_program_arity() {
    let types = TypeTable::new();
    for (input, arity) in [
        ("(mir (schema 2) (program))", 0),
        ("(mir (schema 2) (program 1 2))", 2),
    ] {
        assert!(matches!(
            decode_validated(input, crate::MirValidationContext::new(&types)),
            Err(ValidatedDocumentError::Document(DocumentError::ProgramArity(n))) if n == arity
        ));
    }
}

#[test]
fn sexp_codec_variant_indices_match_mir_types() {
    use crate::{MirIntrinsic as I, MirSermoOp as C, MirVectorOp as V};
    fn check<T: serde::Serialize + serde::de::DeserializeOwned + std::fmt::Debug + PartialEq>(
        value: T,
        expected: &str,
    ) {
        let node = to_sexp(&value).unwrap();
        assert_eq!(node.to_string_compact(), expected);
        assert_eq!(from_sexp::<T>(node).unwrap(), value);
    }
    for removed in ["Print", "Debug", "Warn", "Write"] {
        let node = radix_sexp::sexp::Sexp::Symbol(removed.into());
        assert!(from_sexp::<I>(node).is_err(), "{removed}");
        let wire = format!("(Diagnostic (newtype {removed}))");
        let node = radix_sexp::sexp::parse(&wire).unwrap();
        assert!(from_sexp::<I>(node).is_err(), "{wire}");
    }
    for (value, expected) in [
        (I::ChannelOpen, "ChannelOpen"),
        (I::ChannelSetOpener, "ChannelSetOpener"),
        (I::Suspend, "Suspend"),
    ] {
        check(value, expected);
    }
    check(I::Channel(C::SendView), "(Channel (newtype SendView))");
    for (value, expected_prefix) in [
        (
            I::TensorEdgePolicy(crate::MirEdgePolicy::Builtin(
                crate::MirBuiltinEdgePolicy::Clamp,
            )),
            "(TensorEdgePolicy ",
        ),
        (
            I::ThreadReduce(crate::MirFilumReduceOp {
                virtual_domain: None,
                ordered: false,
                op: crate::MirReduceOp::Sum,
                form: crate::MirFilumForm::Declared,
                filum_binder: None,
                term_binder: crate::MirLocalId(0),
                term_binder_name: None,
                coordinates: Vec::new(),
                lane_width: 1,
                term_body: Vec::new(),
                term_captures: None,
                term_result: crate::MirLocalId(0),
                term_ty: crate::MirType::semantic(radix_types::TypeId(0)),
                group: None,
            }),
            "(ThreadReduce ",
        ),
    ] {
        let node = to_sexp(&value).unwrap();
        assert!(
            node.to_string_compact().starts_with(expected_prefix),
            "{node:?}"
        );
        assert_eq!(from_sexp::<I>(node).unwrap(), value);
    }
    for (value, expected) in [(C::SendView, "SendView"), (C::ReceiveView, "ReceiveView")] {
        check(value, expected);
    }
    check(V::Create, "Create");
    use radix_types::PredicateValue as P;
    for (value, expected) in [
        (P::Int(7), "(Int (newtype +7))"),
        (P::String("x".into()), "(String (newtype \"x\"))"),
        (P::Bool(true), "(Bool (newtype #true))"),
        (P::Instant("x".into()), "(Instant (newtype \"x\"))"),
    ] {
        check(value, expected);
    }
}

#[test]
fn sexp_codec_rejects_duplicate_map_keys() {
    use std::collections::BTreeMap;

    for input in ["((1 10) (1 20))", "((+1 10) (1 20))"] {
        let node = radix_sexp::sexp::parse(input).unwrap();
        let result: Result<BTreeMap<u32, u32>, _> = from_sexp(node);
        assert_eq!(
            result.unwrap_err(),
            CodecError {
                message: "duplicate map key".into()
            },
            "{input}"
        );
    }
    let node = radix_sexp::sexp::parse("(((+1 2) 10) ((1 2) 20))").unwrap();
    let result: Result<BTreeMap<(u32, u32), u32>, _> = from_sexp(node);
    assert_eq!(
        result.unwrap_err(),
        CodecError {
            message: "duplicate map key".into()
        }
    );

    let node = radix_sexp::sexp::parse("((1 10) (2 20))").unwrap();
    let map: BTreeMap<u32, u32> = from_sexp(node).unwrap();
    assert_eq!(map.into_iter().collect::<Vec<_>>(), vec![(1, 10), (2, 20)]);
}

#[test]
fn sexp_codec_rejects_duplicate_record_symbols() {
    use radix_types::Type;

    // A type snapshot can contain record schemas; two Symbol IDs that decode
    // identically must not silently replace one field's semantic type.
    let input = "(Record (newtype ((+1 0) (1 3))))";
    let node = radix_sexp::sexp::parse(input).unwrap();
    assert_eq!(
        from_sexp::<Type>(node).unwrap_err(),
        CodecError {
            message: "duplicate map key".into()
        }
    );

    let input = "(Record (newtype ((1 0) (2 3))))";
    let node = radix_sexp::sexp::parse(input).unwrap();
    let Type::Record(fields) = from_sexp::<Type>(node).unwrap() else {
        panic!("record")
    };
    assert_eq!(fields.len(), 2);
    assert_eq!(fields[&radix_lexer::Symbol(1)], TypeId(0));
    assert_eq!(fields[&radix_lexer::Symbol(2)], TypeId(3));
}

#[test]
fn sexp_codec_rejects_duplicate_serialized_map_keys() {
    use serde::ser::SerializeMap;
    struct Ambiguous;
    impl serde::Serialize for Ambiguous {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut map = serializer.serialize_map(Some(2))?;
            map.serialize_entry(&1_i32, &10_u32)?;
            map.serialize_entry(&1_i32, &20_u32)?;
            map.end()
        }
    }
    assert_eq!(
        to_sexp(&Ambiguous).unwrap_err(),
        CodecError {
            message: "duplicate map key".into()
        }
    );
}

#[test]
fn sexp_validated_document_rejects_invalid_layout_and_symbol_references() {
    use crate::{MirInterner, MirLayoutId};
    use radix_lexer::{Interner, Symbol};

    let types = TypeTable::new();
    let mut interner = Interner::new();
    let valid_symbol = interner.intern_raw("function");
    let mut program = sample_program();
    program.functions[0].blocks.push(crate::MirBlock {
        id: crate::MirBlockId(0),
        statements: vec![],
        terminator: crate::MirTerminator {
            kind: crate::MirTerminatorKind::Return(Some(crate::MirOperand::Constant(
                crate::MirConstant::Bool(true),
            ))),
            span: Span::default(),
        },
        span: Span::default(),
    });
    program.functions[0].return_ty = MirType::with_layout(TypeId(3), MirLayoutId(u32::MAX));
    let text = encode_document(&program).unwrap();
    let context = crate::MirValidationContext::new(&types);
    let count = context.layouts.layout_count();
    assert!(matches!(decode_validated(&text, context),
        Err(ValidatedDocumentError::Document(DocumentError::Codec(error)))
            if error == (CodecError { message: format!("layout ID 4294967295 out of range (layout count {count})") })));

    let mut context = crate::MirValidationContext::new(&types);
    let valid_layout = context
        .layouts
        .layout_id_for_semantic_type(TypeId(3))
        .unwrap();
    program.functions[0].return_ty = MirType::with_layout(TypeId(3), valid_layout);
    program.functions[0].name = Some(Symbol(u32::MAX));
    context.interner = MirInterner::Borrowed(&interner);
    let text = encode_document(&program).unwrap();
    // Without a resolver the legacy program-only document cannot check names.
    assert!(decode_validated(&text, crate::MirValidationContext::new(&types)).is_ok());
    assert!(matches!(decode_validated(&text, context),
        Err(ValidatedDocumentError::Document(DocumentError::Codec(error)))
            if error == (CodecError { message: "symbol ID 4294967295 out of range (symbol count 1)".into() })));

    program.functions[0].name = Some(valid_symbol);
    let text = encode_document(&program).unwrap();
    let mut context = crate::MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&interner);
    assert!(decode_validated(&text, context).is_ok());

    // A symbol inside an enum payload must be bounded just like a name field.
    program.functions[0].blocks[0].terminator.kind = crate::MirTerminatorKind::Return(Some(
        crate::MirOperand::Constant(crate::MirConstant::String(Symbol(u32::MAX))),
    ));
    let text = encode_document(&program).unwrap();
    let mut context = crate::MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&interner);
    assert!(matches!(decode_validated(&text, context),
        Err(ValidatedDocumentError::Document(DocumentError::Codec(error)))
            if error == (CodecError { message: "symbol ID 4294967295 out of range (symbol count 1)".into() })));
}

#[test]
fn sexp_validated_document_rejects_invalid_index_references() {
    use radix_types::{IndexExpr, IndexId};
    let mut types = TypeTable::new();
    let valid = types.intern_index(IndexExpr::Literal(3));
    let mut program = sample_program();
    program.functions[0].return_ty = MirType::semantic(TypeId(2));
    program.functions[0].blocks.push(crate::MirBlock {
        id: crate::MirBlockId(0),
        statements: vec![],
        terminator: crate::MirTerminator {
            kind: crate::MirTerminatorKind::Return(Some(crate::MirOperand::Constant(
                crate::MirConstant::ShapeSize {
                    shape: IndexId(u32::MAX),
                    axis: None,
                },
            ))),
            span: Span::default(),
        },
        span: Span::default(),
    });
    let text = encode_document(&program).unwrap();
    assert!(
        matches!(decode_validated(&text, crate::MirValidationContext::new(&types)),
        Err(ValidatedDocumentError::Document(DocumentError::Codec(error)))
            if error == (CodecError { message: "index ID 4294967295 out of range (index count 1)".into() }))
    );
    program.functions[0].blocks[0].terminator.kind = crate::MirTerminatorKind::Return(Some(
        crate::MirOperand::Constant(crate::MirConstant::ShapeSize {
            shape: valid,
            axis: None,
        }),
    ));
    let text = encode_document(&program).unwrap();
    assert!(decode_validated(&text, crate::MirValidationContext::new(&types)).is_ok());
}

#[test]
fn sexp_codec_preserves_dynamic_integer_key_kinds() {
    use serde::de::Visitor;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::BTreeMap;
    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum Key {
        Signed(i128),
        Unsigned(u64),
    }
    impl Serialize for Key {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            match self {
                Self::Signed(n) => serializer.serialize_i128(*n),
                Self::Unsigned(n) => serializer.serialize_u64(*n),
            }
        }
    }
    impl<'de> Deserialize<'de> for Key {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            struct KeyVisitor;
            impl<'de> Visitor<'de> for KeyVisitor {
                type Value = Key;
                fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.write_str("an integer key")
                }
                fn visit_i64<E: serde::de::Error>(self, value: i64) -> Result<Key, E> {
                    Ok(Key::Signed(i128::from(value)))
                }
                fn visit_i128<E: serde::de::Error>(self, value: i128) -> Result<Key, E> {
                    Ok(Key::Signed(value))
                }
                fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<Key, E> {
                    Ok(Key::Unsigned(value))
                }
            }
            deserializer.deserialize_any(KeyVisitor)
        }
    }
    let map = BTreeMap::from([(Key::Signed(1), 10_u32), (Key::Unsigned(1), 20)]);
    let wire = to_sexp(&map).unwrap().to_string_compact();
    let decoded: BTreeMap<Key, u32> = from_sexp(radix_sexp::sexp::parse(&wire).unwrap()).unwrap();
    assert_eq!(decoded, map);
}

#[test]
fn sexp_codec_rejects_dynamic_atom_aliases() {
    use serde::de::{Deserialize, Deserializer, Visitor};
    use std::collections::BTreeMap;
    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum Atom {
        Text(String),
        Bool(bool),
    }
    impl<'de> Deserialize<'de> for Atom {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            struct AtomVisitor;
            impl<'de> Visitor<'de> for AtomVisitor {
                type Value = Atom;
                fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.write_str("a text or boolean atom")
                }
                fn visit_string<E: serde::de::Error>(self, value: String) -> Result<Atom, E> {
                    Ok(Atom::Text(value))
                }
                fn visit_bool<E: serde::de::Error>(self, value: bool) -> Result<Atom, E> {
                    Ok(Atom::Bool(value))
                }
            }
            deserializer.deserialize_any(AtomVisitor)
        }
    }
    for input in ["((alpha 1) (\"alpha\" 2))", "((#t 1) (#true 2))"] {
        let node = radix_sexp::sexp::parse(input).unwrap();
        let result: Result<BTreeMap<Atom, u32>, _> = from_sexp(node);
        assert_eq!(
            result.unwrap_err(),
            CodecError {
                message: "duplicate map key".into()
            }
        );
    }
}

#[test]
fn sexp_codec_rejects_unfinished_map_serialization() {
    use serde::ser::SerializeMap;
    struct Unfinished(bool);
    impl serde::Serialize for Unfinished {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut map = serializer.serialize_map(None)?;
            map.serialize_key(&1_u32)?;
            if self.0 {
                map.serialize_key(&2_u32)?;
            }
            map.end()
        }
    }
    for repeated in [false, true] {
        assert_eq!(
            to_sexp(&Unfinished(repeated)).unwrap_err(),
            CodecError {
                message: "map key without a value".into(),
            }
        );
    }
}

#[test]
fn sexp_codec_rejects_reordered_struct_map_keys() {
    use std::collections::BTreeMap;
    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord, serde::Deserialize)]
    struct Key {
        a: u32,
        b: u32,
    }
    let duplicate = radix_sexp::sexp::parse("((((a 1) (b 2)) 10) (((b 2) (a +1)) 20))").unwrap();
    let expected = CodecError {
        message: "duplicate map key".into(),
    };
    assert_eq!(
        from_sexp::<BTreeMap<Key, u32>>(duplicate).unwrap_err(),
        expected
    );
    let distinct = radix_sexp::sexp::parse("((((a 1) (b 2)) 10) (((b 1) (a 2)) 20))").unwrap();
    assert_eq!(from_sexp::<BTreeMap<Key, u32>>(distinct).unwrap().len(), 2);
    // A sequence of pairs is ordered, unlike a struct's field list.
    let sequence =
        radix_sexp::sexp::parse(r#"(((("a" 1) ("b" 2)) 10) ((("b" 2) ("a" 1)) 20))"#).unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<Vec<(String, u32)>, u32>>(sequence)
            .unwrap()
            .len(),
        2
    );
}

#[test]
fn sexp_codec_rejects_reordered_struct_variant_map_keys() {
    use std::collections::BTreeMap;
    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord, serde::Deserialize)]
    enum Key {
        Row { a: u32, b: u32 },
        Other { a: u32, b: u32 },
    }
    let duplicate = radix_sexp::sexp::parse(
        "(((Row (struct ((a 1) (b 2)))) 10) ((Row (struct ((b 2) (a +1)))) 20))",
    )
    .unwrap();
    let expected = CodecError {
        message: "duplicate map key".into(),
    };
    assert_eq!(
        from_sexp::<BTreeMap<Key, u32>>(duplicate).unwrap_err(),
        expected
    );
    let distinct = radix_sexp::sexp::parse(
        "(((Row (struct ((a 1) (b 2)))) 10) ((Other (struct ((b 2) (a 1)))) 20))",
    )
    .unwrap();
    assert_eq!(from_sexp::<BTreeMap<Key, u32>>(distinct).unwrap().len(), 2);
}

#[test]
fn sexp_validated_document_rejects_cyclic_context_arenas() {
    use radix_hir::DefId;
    use radix_types::{IndexExpr, IndexId, Type};
    let text = encode_document(&MirProgram::default()).unwrap();
    let mut types = TypeTable::new();
    let first = IndexId(types.index_count() as u32);
    types.intern_index(IndexExpr::Add {
        lhs: IndexId(first.0 + 1),
        rhs: first,
    });
    types.intern_index(IndexExpr::Affine {
        base: first,
        offset: 1,
    });
    let result = decode_validated(&text, crate::MirValidationContext::new(&types));
    assert!(
        matches!(result, Err(ValidatedDocumentError::Document(DocumentError::Codec(CodecError { message }))) if message == "cyclic index references")
    );

    let mut types = TypeTable::new();
    let first = TypeId(types.type_count() as u32);
    types.intern(Type::Alias(DefId(1), TypeId(first.0 + 1)));
    types.intern(Type::Alias(DefId(2), first));
    let result = decode_validated(&text, crate::MirValidationContext::new(&types));
    assert!(
        matches!(result, Err(ValidatedDocumentError::Document(DocumentError::Codec(CodecError { message }))) if message == "cyclic type wrapper references")
    );

    let mut types = TypeTable::new();
    let leaf = types.intern_index(IndexExpr::Literal(1));
    types.intern_index(IndexExpr::Add {
        lhs: leaf,
        rhs: leaf,
    });
    let base = types.intern(Type::Alias(DefId(1), TypeId(0)));
    types.intern(Type::Alias(DefId(2), base));
    assert!(decode_validated(&text, crate::MirValidationContext::new(&types)).is_ok());
}

#[test]
fn sexp_validated_document_rejects_bad_context_edges() {
    use radix_types::{IndexExpr, IndexId};
    let text = encode_document(&MirProgram::default()).unwrap();
    let mut types = TypeTable::new();
    types.intern_index(IndexExpr::Tuple(vec![IndexId(9999)]));
    let result = decode_validated(&text, crate::MirValidationContext::new(&types));
    assert!(
        matches!(result, Err(ValidatedDocumentError::Document(DocumentError::Codec(CodecError { message }))) if message.starts_with("index ID 9999 out of range"))
    );
    // Envelope errors still take precedence over inspection of the companion arena.
    let result = decode_validated(
        "(mir (schema 2) (program))",
        crate::MirValidationContext::new(&types),
    );
    assert!(matches!(
        result,
        Err(ValidatedDocumentError::Document(
            DocumentError::ProgramArity(0)
        ))
    ));
}

#[test]
fn sexp_codec_rejects_equivalent_unit_struct_map_keys() {
    use std::collections::BTreeMap;
    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord, serde::Deserialize)]
    struct Key;
    let duplicate = radix_sexp::sexp::parse("((#nil 1) ((anything) 2))").unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<Key, u32>>(duplicate).unwrap_err(),
        CodecError {
            message: "duplicate map key".into()
        }
    );
    let single = radix_sexp::sexp::parse("(((anything) 2))").unwrap();
    assert_eq!(from_sexp::<BTreeMap<Key, u32>>(single).unwrap().len(), 1);
    let optional = radix_sexp::sexp::parse("((#nil 1) ((anything) 2))").unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<Option<Key>, u32>>(optional)
            .unwrap()
            .len(),
        2
    );
}

#[test]
fn sexp_codec_rejects_equivalent_unit_variant_map_keys() {
    use std::collections::BTreeMap;
    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord, serde::Deserialize)]
    enum Key {
        First,
        Second,
    }
    let duplicate = radix_sexp::sexp::parse("((First 1) ((First #nil) 2))").unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<Key, u32>>(duplicate).unwrap_err(),
        CodecError {
            message: "duplicate map key".into()
        }
    );
    let distinct = radix_sexp::sexp::parse("((First 1) ((Second #nil) 2))").unwrap();
    assert_eq!(from_sexp::<BTreeMap<Key, u32>>(distinct).unwrap().len(), 2);
}

#[test]
fn sexp_codec_rejects_reordered_map_keys() {
    use std::collections::BTreeMap;
    type Key = BTreeMap<u32, u32>;
    let duplicate = radix_sexp::sexp::parse("((((1 2) (3 4)) 10) (((3 4) (+1 2)) 20))").unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<Key, u32>>(duplicate).unwrap_err(),
        CodecError {
            message: "duplicate map key".into()
        }
    );
    let distinct = radix_sexp::sexp::parse("((((1 2) (3 4)) 10) (((3 2) (1 4)) 20))").unwrap();
    assert_eq!(from_sexp::<BTreeMap<Key, u32>>(distinct).unwrap().len(), 2);
    let sequence = radix_sexp::sexp::parse("((((1 2) (3 4)) 10) (((3 4) (1 2)) 20))").unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<Vec<(u32, u32)>, u32>>(sequence)
            .unwrap()
            .len(),
        2
    );
}

#[test]
fn sexp_validated_document_rejects_nested_type_arena_references() {
    use radix_types::{IndexId, Type};
    let text = encode_document(&MirProgram::default()).unwrap();
    for invalid in [
        Type::Tuple(vec![TypeId(9999)]),
        Type::Tensor(TypeId(0), IndexId(9999)),
    ] {
        let mut types = TypeTable::new();
        let id = types.intern(invalid);
        // Avoid deriving layouts from an intentionally malformed arena.
        let base = TypeTable::new();
        let mut context = crate::MirValidationContext::new(&base);
        context.types = crate::MirTypeTable::Borrowed(&types);
        let result = decode_validated(&text, context);
        assert!(
            matches!(result, Err(ValidatedDocumentError::Document(DocumentError::Codec(CodecError { message }))) if message == format!("snapshot type {} references an out-of-bounds TypeId or IndexId", id.0))
        );
    }
}

#[test]
fn sexp_validated_document_checks_arena_symbols() {
    use radix_lexer::{Interner, Symbol};
    use radix_types::{IndexExpr, Type};
    let text = encode_document(&MirProgram::default()).unwrap();
    let mut interner = Interner::new();
    let valid = interner.intern("known");
    for index in [false, true] {
        let mut types = TypeTable::new();
        if index {
            types.intern_index(IndexExpr::Param(Symbol(99)));
        } else {
            types.intern(Type::Param(Symbol(99)));
        }
        let mut context = crate::MirValidationContext::new(&types);
        context.interner = crate::MirInterner::Borrowed(&interner);
        assert!(
            matches!(decode_validated(&text, context), Err(ValidatedDocumentError::Document(DocumentError::Codec(CodecError { message }))) if message == "symbol ID 99 out of range (symbol count 1)")
        );
    }
    let mut types = TypeTable::new();
    types.intern(Type::Param(valid));
    types.intern_index(IndexExpr::Param(valid));
    let mut context = crate::MirValidationContext::new(&types);
    context.interner = crate::MirInterner::Borrowed(&interner);
    assert!(decode_validated(&text, context).is_ok());
}

#[test]
fn sexp_codec_rejects_equivalent_float_key_spellings() {
    use serde::Deserialize;
    use std::collections::BTreeMap;

    #[derive(Debug, Deserialize)]
    struct Key(f32);
    impl PartialEq for Key {
        fn eq(&self, other: &Self) -> bool {
            self.0.to_bits() == other.0.to_bits()
        }
    }
    impl Eq for Key {}
    impl PartialOrd for Key {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for Key {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.0.to_bits().cmp(&other.0.to_bits())
        }
    }
    #[derive(Debug, Deserialize)]
    struct WideKey(f64);
    impl PartialEq for WideKey {
        fn eq(&self, other: &Self) -> bool {
            self.0.to_bits() == other.0.to_bits()
        }
    }
    impl Eq for WideKey {}
    impl PartialOrd for WideKey {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for WideKey {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.0.to_bits().cmp(&other.0.to_bits())
        }
    }
    let bits = 1.0_f64.to_bits();
    let input = format!("((1.0 1) ((f64-bits {bits}) 2))");
    let value = radix_sexp::sexp::parse(&input).unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<Key, u32>>(value).unwrap_err(),
        CodecError {
            message: "duplicate map key".into()
        }
    );
    let value = radix_sexp::sexp::parse(&input).unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<WideKey, u32>>(value).unwrap_err(),
        CodecError {
            message: "duplicate map key".into()
        }
    );
    let wide_distinct = radix_sexp::sexp::parse("((1.0 1) (1.00000001 2))").unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<WideKey, u32>>(wide_distinct)
            .unwrap()
            .len(),
        2
    );
    let rounded = radix_sexp::sexp::parse("((1.0 1) (1.00000001 2))").unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<Key, u32>>(rounded).unwrap_err(),
        CodecError {
            message: "duplicate map key".into()
        }
    );
    let distinct = radix_sexp::sexp::parse("((1.0 1) (2.0 2))").unwrap();
    assert_eq!(from_sexp::<BTreeMap<Key, u32>>(distinct).unwrap().len(), 2);
}

#[test]
fn sexp_validated_document_rejects_layout_table_type_references() {
    use crate::{MirDeviceViewElement, MirDeviceViewLayout, MirLayoutKind, MirScalarLayout};
    let types = TypeTable::new();
    let text = encode_document(&MirProgram::default()).unwrap();
    for record in [false, true] {
        let mut context = crate::MirValidationContext::new(&types);
        if record {
            let mut view = MirDeviceViewLayout::materialized_row_major(MirScalarLayout::U8, 1);
            view.element = MirDeviceViewElement::Record(TypeId(u32::MAX));
            context
                .layouts
                .insert_layout(MirLayoutKind::DeviceView(view));
        } else {
            context
                .layouts
                .set_type_layout(TypeId(u32::MAX), MirLayoutKind::Void);
        }
        assert!(matches!(decode_validated(&text, context),
            Err(ValidatedDocumentError::Document(DocumentError::Codec(error)))
                if error == (CodecError { message: format!("layout references type ID {} out of range (type count {})", u32::MAX, types.type_count()) })));
    }
    assert!(decode_validated(&text, crate::MirValidationContext::new(&types)).is_ok());
}

#[test]
fn sexp_validated_document_checks_context_metadata_references() {
    use crate::{
        MirCaptureMode, MirClosureCapture, MirClosureEnvironment, MirClosureEnvironmentId,
        MirFunctionSignature, MirInterner, MirLayoutId, MirLocalId, MirPlace,
    };
    use radix_hir::DefId;
    use radix_lexer::{Interner, Symbol};
    let text = encode_document(&MirProgram::default()).unwrap();
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let symbol = interner.intern("capture");
    let valid = MirType::semantic(TypeId(0));
    let mut context = crate::MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&interner);
    context
        .struct_fields
        .entry(DefId(1))
        .or_default()
        .insert(symbol, valid);
    context.functions.insert(
        DefId(2),
        MirFunctionSignature {
            params: vec![],
            return_ty: valid,
            error_ty: None,
        },
    );
    context.closure_environments.insert(
        MirClosureEnvironmentId(0),
        MirClosureEnvironment {
            id: MirClosureEnvironmentId(0),
            function: MirFunctionId(0),
            value_ty: valid,
            environment_local: MirLocalId(0),
            captures: vec![MirClosureCapture {
                source: DefId(3),
                name: symbol,
                ty: valid,
                source_place: MirPlace::local(MirLocalId(0)),
                mode: MirCaptureMode::Value,
            }],
        },
    );
    assert!(decode_validated(&text, context.clone()).is_ok());

    let mut bad = context.clone();
    bad.struct_fields
        .get_mut(&DefId(1))
        .unwrap()
        .insert(symbol, MirType::semantic(TypeId(9999)));
    assert!(
        matches!(decode_validated(&text, bad), Err(ValidatedDocumentError::Document(DocumentError::Codec(CodecError { message }))) if message.starts_with("type ID 9999 out of range"))
    );
    let mut bad = context.clone();
    bad.functions.get_mut(&DefId(2)).unwrap().error_ty =
        Some(MirType::with_layout(TypeId(0), MirLayoutId(9999)));
    assert!(
        matches!(decode_validated(&text, bad), Err(ValidatedDocumentError::Document(DocumentError::Codec(CodecError { message }))) if message.starts_with("layout ID 9999 out of range"))
    );
    let mut bad = context;
    bad.closure_environments
        .get_mut(&MirClosureEnvironmentId(0))
        .unwrap()
        .captures[0]
        .name = Symbol(99);
    assert!(
        matches!(decode_validated(&text, bad), Err(ValidatedDocumentError::Document(DocumentError::Codec(CodecError { message }))) if message == "symbol ID 99 out of range (symbol count 1)")
    );
}

#[test]
fn sexp_codec_rejects_typed_integer_aliases_in_mixed_keys() {
    use serde::de::Visitor;
    use std::collections::BTreeMap;

    // `deserialize_any` keeps the wire's signedness, so these decode distinctly.
    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum Dynamic {
        Signed(i128),
        Unsigned(u64),
    }
    impl<'de> serde::Deserialize<'de> for Dynamic {
        fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            struct DynamicVisitor;
            impl<'de> Visitor<'de> for DynamicVisitor {
                type Value = Dynamic;
                fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.write_str("an integer")
                }
                fn visit_i64<E: serde::de::Error>(self, value: i64) -> Result<Dynamic, E> {
                    Ok(Dynamic::Signed(i128::from(value)))
                }
                fn visit_i128<E: serde::de::Error>(self, value: i128) -> Result<Dynamic, E> {
                    Ok(Dynamic::Signed(value))
                }
                fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<Dynamic, E> {
                    Ok(Dynamic::Unsigned(value))
                }
            }
            deserializer.deserialize_any(DynamicVisitor)
        }
    }
    fn duplicate<T: serde::de::DeserializeOwned + Ord + std::fmt::Debug>(input: &str) {
        let node = radix_sexp::sexp::parse(input).unwrap();
        assert_eq!(
            from_sexp::<BTreeMap<T, u32>>(node).unwrap_err(),
            CodecError {
                message: "duplicate map key".into()
            },
            "{input}"
        );
    }
    fn two_entries<T: serde::de::DeserializeOwned + Ord + std::fmt::Debug>(input: &str) {
        let node = radix_sexp::sexp::parse(input).unwrap();
        assert_eq!(
            from_sexp::<BTreeMap<T, u32>>(node).unwrap().len(),
            2,
            "{input}"
        );
    }

    // A typed integer still folds its signed and unsigned spellings when a
    // dynamic integer elsewhere in the same key disables key-wide normalization.
    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord, serde::Deserialize)]
    struct StructKey {
        dynamic: Dynamic,
        typed: u32,
    }
    duplicate::<StructKey>("((((dynamic +1) (typed +2)) 10) (((typed 2) (dynamic +1)) 20))");
    two_entries::<StructKey>("((((dynamic +1) (typed +2)) 10) (((dynamic 1) (typed 2)) 20))");

    duplicate::<(Dynamic, u32)>("(((+1 2) 10) ((+1 +2) 20))");
    two_entries::<(Dynamic, u32)>("(((+1 2) 10) ((1 +2) 20))");

    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord, serde::Deserialize)]
    enum VariantKey {
        Row { dynamic: Dynamic, typed: u32 },
    }
    duplicate::<VariantKey>(
        "(((Row (struct ((dynamic +1) (typed +2)))) 10) ((Row (struct ((typed 2) (dynamic +1)))) 20))",
    );
    two_entries::<VariantKey>(
        "(((Row (struct ((dynamic +1) (typed +2)))) 10) ((Row (struct ((dynamic 1) (typed 2)))) 20))",
    );

    // A nested map key keeps its own dynamic keys distinct while a typed value
    // in the same nested entry still folds its spellings.
    duplicate::<BTreeMap<Dynamic, u32>>("((((+1 10)) 100) (((+1 +10)) 200))");
    two_entries::<BTreeMap<Dynamic, u32>>("((((1 10)) 100) (((+1 10)) 200))");

    // Struct field order is normalized at nested depths too, while an outer
    // dynamic integer still keeps its signedness.
    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord, serde::Deserialize)]
    struct Inner {
        a: u32,
        b: u32,
    }
    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord, serde::Deserialize)]
    struct NestedKey {
        dynamic: Dynamic,
        inner: Inner,
    }
    duplicate::<NestedKey>(
        "((((dynamic +1) (inner ((a 1) (b 2)))) 10) (((inner ((b +2) (a 1))) (dynamic +1)) 20))",
    );
    two_entries::<NestedKey>(
        "((((dynamic +1) (inner ((a 1) (b 2)))) 10) (((inner ((b 3) (a 1))) (dynamic +1)) 20))",
    );
}

#[test]
fn sexp_codec_round_trips_and_defaults_is_arena() {
    let mut program = sample_program();
    program.functions[0].is_arena = true;
    let encoded = encode_document(&program).unwrap();
    assert!(encoded.contains("(is_arena #true)"), "{encoded}");
    let decoded = decode_document(&encoded).unwrap();
    assert!(decoded.functions[0].is_arena);

    let without_flag = encoded.replace("(is_arena #true)", "");
    let defaulted = decode_document(&without_flag).unwrap();
    assert!(!defaulted.functions[0].is_arena);
}
