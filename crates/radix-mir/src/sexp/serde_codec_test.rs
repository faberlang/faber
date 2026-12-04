use super::{
    CodecError, DocumentError, ValidatedDocumentError, decode_document, decode_validated,
    encode_document, from_sexp, to_sexp,
};
use crate::{MirFunction, MirFunctionId, MirProgram, MirType};
use radix_lexer::Span;
use radix_types::{TypeId, TypeTable};

fn sample_program() -> MirProgram {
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
    let bits: f64 = from_sexp(handroll::sexp::parse(&text).unwrap()).unwrap();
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
        from_sexp::<Vec<u64>>(handroll::sexp::Sexp::Uint(1)).unwrap_err(),
        CodecError {
            message: "expected list".into()
        }
    );
    assert_eq!(
        from_sexp::<u32>(handroll::sexp::Sexp::Int(-1)).unwrap_err(),
        CodecError {
            message: "expected unsigned integer".into()
        }
    );
    assert_eq!(
        from_sexp::<f64>(handroll::sexp::Sexp::Uint(1)).unwrap_err(),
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
    let node = handroll::sexp::parse("(Item (struct ((value 1) (typo 2))))").unwrap();
    assert!(
        matches!(from_sexp::<Example>(node), Err(error) if error == (CodecError { message: "unknown field typo".into() }))
    );
    let node = handroll::sexp::parse("(Item (struct ((value 1))))").unwrap();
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
    use crate::{MirConstant, MirDiagnosticKind, MirParamMode};
    for (mode, spelling) in [
        (MirParamMode::Ref, "Ref"),
        (MirParamMode::MutRef, "MutRef"),
        (MirParamMode::Move, "Move"),
    ] {
        let node = to_sexp(&mode).unwrap();
        assert_eq!(node.to_string_compact(), spelling);
        assert_eq!(from_sexp::<MirParamMode>(node).unwrap(), mode);
    }
    assert!(from_sexp::<MirParamMode>(handroll::sexp::Sexp::Symbol("De".into())).is_err());
    let value = MirConstant::Bytes(vec![1, 2]);
    let node = to_sexp(&value).unwrap();
    assert_eq!(node.to_string_compact(), "(Bytes (newtype (1 2)))");
    assert_eq!(from_sexp::<MirConstant>(node).unwrap(), value);
    let node = to_sexp(&MirDiagnosticKind::Print).unwrap();
    assert_eq!(node.to_string_compact(), "Print");
    assert_eq!(
        from_sexp::<MirDiagnosticKind>(node).unwrap(),
        MirDiagnosticKind::Print
    );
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
    use crate::{MirDiagnosticKind as D, MirIntrinsic as I, MirSermoOp as C, MirVectorOp as V};
    fn check<T: serde::Serialize + serde::de::DeserializeOwned + std::fmt::Debug + PartialEq>(
        value: T,
        expected: &str,
    ) {
        let node = to_sexp(&value).unwrap();
        assert_eq!(node.to_string_compact(), expected);
        assert_eq!(from_sexp::<T>(node).unwrap(), value);
    }
    for (value, expected) in [
        (D::Print, "Print"),
        (D::Debug, "Debug"),
        (D::Warn, "Warn"),
        (D::Write, "Write"),
    ] {
        check(value, expected);
    }
    for (value, expected) in [
        (I::ChannelOpen, "ChannelOpen"),
        (I::ChannelSetOpener, "ChannelSetOpener"),
        (I::Suspend, "Suspend"),
    ] {
        check(value, expected);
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
