use super::{CodecError, from_sexp};

#[test]
fn sexp_codec_rejects_nested_unit_struct_aliases() {
    use std::collections::BTreeMap;
    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord, serde::Deserialize)]
    struct Unit;
    type Key = (u32, Unit);
    let duplicate = radix_sexp::sexp::parse("(((7 #nil) 1) ((7 (Unit)) 2))").unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<Key, u32>>(duplicate).unwrap_err(),
        CodecError {
            message: "duplicate map key".into()
        }
    );
    let distinct = radix_sexp::sexp::parse("(((7 #nil) 1) ((8 (Unit)) 2))").unwrap();
    assert_eq!(from_sexp::<BTreeMap<Key, u32>>(distinct).unwrap().len(), 2);
}

#[test]
fn sexp_codec_rejects_nested_unit_variant_aliases() {
    use std::collections::BTreeMap;
    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord, serde::Deserialize)]
    enum Variant {
        First,
        Second,
    }
    type Key = (u32, Variant);
    let duplicate = radix_sexp::sexp::parse("(((7 First) 1) ((7 (First #nil)) 2))").unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<Key, u32>>(duplicate).unwrap_err(),
        CodecError {
            message: "duplicate map key".into()
        }
    );
    let distinct = radix_sexp::sexp::parse("(((7 First) 1) ((7 (Second #nil)) 2))").unwrap();
    assert_eq!(from_sexp::<BTreeMap<Key, u32>>(distinct).unwrap().len(), 2);
}

#[test]
fn sexp_codec_rejects_nested_float_aliases() {
    use std::collections::BTreeMap;
    #[derive(Debug, serde::Deserialize)]
    struct FloatKey(f32);
    impl PartialEq for FloatKey {
        fn eq(&self, other: &Self) -> bool {
            self.0.to_bits() == other.0.to_bits()
        }
    }
    impl Eq for FloatKey {}
    impl PartialOrd for FloatKey {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for FloatKey {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.0.to_bits().cmp(&other.0.to_bits())
        }
    }
    #[derive(Debug, serde::Deserialize)]
    struct WideFloatKey(f64);
    impl PartialEq for WideFloatKey {
        fn eq(&self, other: &Self) -> bool {
            self.0.to_bits() == other.0.to_bits()
        }
    }
    impl Eq for WideFloatKey {}
    impl PartialOrd for WideFloatKey {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for WideFloatKey {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.0.to_bits().cmp(&other.0.to_bits())
        }
    }
    type Key = (u32, FloatKey);
    let bits = 1.0_f64.to_bits();
    let duplicate =
        radix_sexp::sexp::parse(&format!("(((7 1.0) 1) ((7 (f64-bits {bits})) 2))")).unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<Key, u32>>(duplicate).unwrap_err(),
        CodecError {
            message: "duplicate map key".into()
        }
    );
    let duplicate =
        radix_sexp::sexp::parse(&format!("(((7 1.0) 1) ((7 (f64-bits {bits})) 2))")).unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<(u32, WideFloatKey), u32>>(duplicate).unwrap_err(),
        CodecError {
            message: "duplicate map key".into()
        }
    );
    let wide_distinct = radix_sexp::sexp::parse("(((7 1.0) 1) ((7 1.00000001) 2))").unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<(u32, WideFloatKey), u32>>(wide_distinct)
            .unwrap()
            .len(),
        2
    );
    let rounded = radix_sexp::sexp::parse("(((7 1.0) 1) ((7 1.00000001) 2))").unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<Key, u32>>(rounded).unwrap_err(),
        CodecError {
            message: "duplicate map key".into()
        }
    );
    let distinct = radix_sexp::sexp::parse("(((7 1.0) 1) ((7 2.0) 2))").unwrap();
    assert_eq!(from_sexp::<BTreeMap<Key, u32>>(distinct).unwrap().len(), 2);
    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord, serde::Deserialize)]
    struct Row {
        a: u32,
        b: FloatKey,
    }
    let duplicate = radix_sexp::sexp::parse(&format!(
        "(((((a 7) (b 1.0)) 9) 1) ((((b (f64-bits {bits})) (a +7)) 9) 2))"
    ))
    .unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<(Row, u32), u32>>(duplicate).unwrap_err(),
        CodecError {
            message: "duplicate map key".into()
        }
    );
    let distinct =
        radix_sexp::sexp::parse("(((((a 7) (b 1.0)) 9) 1) ((((b 2.0) (a +7)) 9) 2))").unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<(Row, u32), u32>>(distinct)
            .unwrap()
            .len(),
        2
    );
}

#[test]
fn sexp_validated_document_rejects_composite_type_cycles() {
    use crate::{MirProgram, MirValidationContext};
    use radix_types::{Type, TypeId, TypeTable};
    let text = super::encode_document(&MirProgram::default()).unwrap();
    let mut types = TypeTable::new();
    let first = TypeId(types.type_count() as u32);
    types.intern(Type::Tuple(vec![TypeId(first.0 + 1)]));
    types.intern(Type::Array(first));
    let result = super::decode_validated(&text, MirValidationContext::new(&types));
    assert!(
        matches!(result, Err(super::ValidatedDocumentError::Document(super::DocumentError::Codec(CodecError { message }))) if message == "cyclic type references")
    );
    let mut valid = TypeTable::new();
    let leaf = valid.intern(Type::Tuple(vec![TypeId(3)]));
    valid.intern(Type::Tuple(vec![leaf, leaf]));
    assert!(super::decode_validated(&text, MirValidationContext::new(&valid)).is_ok());
}

#[test]
fn sexp_validated_document_checks_generic_default_type_graph() {
    use crate::{MirProgram, MirValidationContext};
    use radix_lexer::Symbol;
    use radix_types::{
        FuncSig, GenericParamDescriptor, GenericParamSort, SemanticGenericParamDefault, Type,
        TypeId, TypeParamConstraint, TypeTable,
    };
    fn signature(default: TypeId) -> Type {
        Type::Func(FuncSig {
            type_params: vec![GenericParamDescriptor {
                name: Symbol(0),
                sort: GenericParamSort::Type,
                constraint: TypeParamConstraint::Any,
                default: Some(SemanticGenericParamDefault::Type(default)),
                domain: None,
            }],
            params: vec![],
            ret: TypeId(3),
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        })
    }
    let text = super::encode_document(&MirProgram::default()).unwrap();
    let mut types = TypeTable::new();
    let id = TypeId(types.type_count() as u32);
    types.intern(signature(id));
    let result = super::decode_validated(&text, MirValidationContext::new(&types));
    assert!(
        matches!(result, Err(super::ValidatedDocumentError::Document(super::DocumentError::Codec(CodecError { message }))) if message == "cyclic type references")
    );
    let mut types = TypeTable::new();
    types.intern(signature(TypeId(u32::MAX)));
    let result = super::decode_validated(&text, MirValidationContext::new(&types));
    assert!(
        matches!(result, Err(super::ValidatedDocumentError::Document(super::DocumentError::Codec(CodecError { message }))) if message.starts_with("type ID 4294967295 out of range"))
    );
    let mut types = TypeTable::new();
    types.intern(signature(TypeId(3)));
    assert!(super::decode_validated(&text, MirValidationContext::new(&types)).is_ok());
}

#[test]
fn sexp_validated_document_rejects_cyclic_applied_arguments() {
    use crate::{MirProgram, MirValidationContext};
    use radix_types::{AppliedArg, Type, TypeId, TypeTable};
    let text = super::encode_document(&MirProgram::default()).unwrap();
    let mut types = TypeTable::new();
    let id = TypeId(types.type_count() as u32);
    types.intern(Type::Applied(TypeId(3), vec![AppliedArg::Type(id)]));
    let result = super::decode_validated(&text, MirValidationContext::new(&types));
    assert!(
        matches!(result, Err(super::ValidatedDocumentError::Document(super::DocumentError::Codec(CodecError { message }))) if message == "cyclic type references")
    );
    let mut types = TypeTable::new();
    types.intern(Type::Applied(TypeId(3), vec![AppliedArg::Type(TypeId(3))]));
    assert!(super::decode_validated(&text, MirValidationContext::new(&types)).is_ok());
}

#[test]
fn sexp_codec_rejects_reordered_nested_map_keys() {
    use std::collections::BTreeMap;
    type Key = (u32, BTreeMap<u32, u32>);
    let duplicate =
        radix_sexp::sexp::parse("(((7 ((1 2) (3 4))) 10) ((7 ((3 4) (+1 2))) 20))").unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<Key, u32>>(duplicate).unwrap_err(),
        CodecError {
            message: "duplicate map key".into()
        }
    );
    let distinct =
        radix_sexp::sexp::parse("(((7 ((1 2) (3 4))) 10) ((7 ((3 2) (1 4))) 20))").unwrap();
    assert_eq!(from_sexp::<BTreeMap<Key, u32>>(distinct).unwrap().len(), 2);
    type SeqKey = (u32, Vec<(u32, u32)>);
    let sequence =
        radix_sexp::sexp::parse("(((7 ((1 2) (3 4))) 10) ((7 ((3 4) (1 2))) 20))").unwrap();
    assert_eq!(
        from_sexp::<BTreeMap<SeqKey, u32>>(sequence).unwrap().len(),
        2
    );
}
