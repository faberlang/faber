use crate::{HirArtifactError, sexp::*};
use handroll::sexp::{Sexp, parse};
use radix_lexer::Interner;
use radix_types::{
    CLOSURE_LIFT_DEF_ID_BASE, COMPANION_DEF_ID_FLAG, DefId, HIR_SYNTHETIC_DEF_ID_BASE,
    PACKAGE_MIR_SYNTHETIC_DEF_BASE, PROVIDER_DEF_ID_BASE, USER_DEF_ID_BASE,
};

fn text_roundtrip(value: Sexp) -> Sexp {
    parse(&value.to_string_compact()).unwrap()
}

#[test]
fn sexp_exact_atoms() {
    for n in [i128::MIN, -1, 0, 1, i128::MAX] {
        assert_eq!(decode_i128(&text_roundtrip(encode_i128(n))).unwrap(), n);
    }
    for n in [0, 1, u64::MAX] {
        assert_eq!(decode_u64(&text_roundtrip(encode_u64(n))).unwrap(), n);
    }
    for bits in [
        0,
        1,
        1 << 63,
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        0x7ff8_0000_0000_1234,
        u64::MAX,
    ] {
        assert_eq!(
            decode_f64(&text_roundtrip(encode_f64(f64::from_bits(bits))))
                .unwrap()
                .to_bits(),
            bits
        );
    }
    assert!(decode_i128(&Sexp::Uint(1)).is_err());
    assert!(decode_i128(&Sexp::Float(1.0)).is_err());
    assert!(decode_u64(&Sexp::Int(1)).is_err());
    for text in [
        "(f64-bits)",
        "(f64-bits 1 2)",
        "(float 1)",
        "(f64-bits 1.0)",
        "(f64-bits +1)",
    ] {
        assert!(
            matches!(
                decode_f64(&parse(text).unwrap()),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
    assert!(parse("170141183460469231731687303715884105728").is_err());
}

#[test]
fn sexp_symbol_raw_text() {
    let mut source = Interner::new();
    let sym = source.intern_raw("e\u{301}\n\"text");
    let mut destination = Interner::new();
    destination.intern_raw("other");
    let decoded = decode_symbol(
        &text_roundtrip(encode_symbol(sym, &source)),
        &mut destination,
    )
    .unwrap();
    assert_eq!(destination.resolve(decoded), "e\u{301}\n\"text");
    assert_ne!(sym, decoded);
    assert!(decode_symbol(&Sexp::Symbol("text".into()), &mut destination).is_err());
}

#[test]
fn sexp_def_id_bands_and_tampering() {
    for n in [
        1,
        USER_DEF_ID_BASE - 1,
        USER_DEF_ID_BASE,
        HIR_SYNTHETIC_DEF_ID_BASE - 1,
        HIR_SYNTHETIC_DEF_ID_BASE,
        CLOSURE_LIFT_DEF_ID_BASE - 1,
        CLOSURE_LIFT_DEF_ID_BASE,
        PACKAGE_MIR_SYNTHETIC_DEF_BASE - 1,
        PACKAGE_MIR_SYNTHETIC_DEF_BASE,
        PROVIDER_DEF_ID_BASE - 1,
        PROVIDER_DEF_ID_BASE,
        COMPANION_DEF_ID_FLAG - 1,
        COMPANION_DEF_ID_FLAG,
        u32::MAX - 1,
    ] {
        assert_eq!(
            decode_def_id(&text_roundtrip(encode_def_id(DefId(n)).unwrap())).unwrap(),
            DefId(n)
        );
    }
    assert!(encode_def_id(DefId(0)).is_err());
    assert!(encode_def_id(DefId::INVALID).is_err());
    for text in [
        "(def builtin 0)",
        "(def builtin 4096)",
        "(def user 999999)",
        "(def provider 4096)",
        "(def companion 2147483647)",
        "(def companion 18446744073709551615)",
        "(def mystery 1)",
        "(other builtin 1)",
        "(def builtin)",
        "(def builtin 1 2)",
        "(def builtin +1)",
    ] {
        assert!(
            matches!(
                decode_def_id(&parse(text).unwrap()),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
}

#[test]
fn sexp_node_and_reader_errors() {
    let value = text_roundtrip(node("example", [Sexp::Bool(true)]));
    assert_eq!(children(&value, "example", 1).unwrap(), &[Sexp::Bool(true)]);
    assert!(children(&value, "other", 1).is_err());
    assert!(children(&value, "example", 0).is_err());
    assert!(children(&Sexp::List(vec![]), "example", 0).is_err());
    for text in [
        "(",
        "1 2",
        "170141183460469231731687303715884105728",
        "1e9999",
    ] {
        assert!(
            matches!(
                parse_text(text),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
}

#[test]
fn sexp_index_variants_and_runtime_origins() {
    use radix_types::{IndexExpr as I, IndexId as Id, IndexVar, RuntimeExtentId as R};
    let mut source = Interner::new();
    let a = source.intern_raw("field\nα");
    let b = source.intern_raw("other");
    let fields = vec![a, b];
    let def = DefId(USER_DEF_ID_BASE);
    let origins = vec![
        R::ScalarBinding(def),
        R::ScalarParameter { parameter: 1 },
        R::TensorBindingAxis {
            binding: def,
            axis: 2,
        },
        R::TensorFieldAxis {
            binding: def,
            fields: fields.clone(),
            axis: 3,
        },
        R::ScalarExpression { expression: 4 },
        R::ExpressionAxis {
            expression: 5,
            axis: 6,
        },
        R::ExpressionFieldAxis {
            expression: 7,
            fields: fields.clone(),
            axis: 8,
        },
        R::CallArgumentAxis {
            argument: 9,
            axis: 10,
        },
        R::CallArgumentElementAxis {
            argument: 11,
            axis: 12,
        },
        R::CallArgumentFieldAxis {
            argument: 13,
            fields: fields.clone(),
            axis: 14,
        },
        R::FunctionParameterAxis {
            parameter: 15,
            axis: 16,
        },
        R::FunctionParameterFieldAxis {
            parameter: 17,
            fields,
            axis: 18,
        },
        R::FunctionParameterElementAxis {
            parameter: 19,
            axis: 20,
        },
        R::TensorBindingElementAxis {
            binding: def,
            axis: 21,
        },
    ];
    let mut values = vec![
        I::Literal(u64::MAX),
        I::Param(a),
        I::LengthRange {
            min: 0,
            max: None,
            inclusive: false,
        },
        I::LengthRange {
            min: 1,
            max: Some(u64::MAX),
            inclusive: true,
        },
        I::Affine {
            base: Id(2),
            offset: i128::MIN,
        },
        I::Divide {
            numerator: Id(3),
            divisor: 7,
        },
        I::Tuple(vec![]),
        I::Tuple(vec![Id(1), Id(u32::MAX)]),
        I::Infer(IndexVar(u32::MAX)),
        I::Unspecified,
        I::Add {
            lhs: Id(1),
            rhs: Id(2),
        },
        I::Subtract {
            lhs: Id(3),
            rhs: Id(4),
        },
        I::Scale {
            base: Id(5),
            factor: 9,
        },
    ];
    values.extend(origins.into_iter().map(I::Runtime));
    let mut destination = Interner::new();
    destination.intern_raw("unrelated");
    for value in values {
        let encoded = encode_index(&value, &source).unwrap();
        let decoded = decode_index(&text_roundtrip(encoded.clone()), &mut destination).unwrap();
        let mut expected = value.clone();
        let mut remap = |symbol| destination.intern_raw(source.resolve(symbol));
        match &mut expected {
            I::Param(symbol) => *symbol = remap(*symbol),
            I::Runtime(
                R::TensorFieldAxis { fields, .. }
                | R::ExpressionFieldAxis { fields, .. }
                | R::CallArgumentFieldAxis { fields, .. }
                | R::FunctionParameterFieldAxis { fields, .. },
            ) => {
                fields
                    .iter_mut()
                    .for_each(|symbol| *symbol = remap(*symbol));
            }
            _ => {}
        }
        assert_eq!(decoded, expected, "{value:?}");
    }
    assert_ne!(a, destination.intern_raw("field\nα"));
}

#[test]
fn sexp_index_rejects_tampering() {
    let mut interner = Interner::new();
    for text in [
        "(unknown)",
        "(literal)",
        "(literal 1 2)",
        "(literal +1)",
        "(param word)",
        "(affine 0 1)",
        "(affine 4294967296 +1)",
        "(length-range 0 #nil 1)",
        "(unspecified 0)",
        "(tuple +1)",
        "(runtime (unknown))",
        "(runtime (scalar-binding (def mystery 0)))",
        "(runtime (expression-field-axis 1 (fields word) 0))",
        "(runtime (expression-field-axis 1 (other \"x\") 0))",
        "(runtime (scalar-parameter 1 2))",
    ] {
        assert!(
            matches!(
                decode_index(&parse(text).unwrap(), &mut interner),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
}

#[test]
fn sexp_record_fields_canonical_and_remapped() {
    use radix_types::TypeId;
    let mut source = Interner::new();
    let z = source.intern_raw("z");
    let a = source.intern_raw("a\nα");
    let fields = [(z, TypeId(3)), (a, TypeId(u32::MAX))];
    let reversed = [(a, TypeId(u32::MAX)), (z, TypeId(3))];
    let encoded = encode_record_fields(fields.iter().map(|(a, b)| (a, b)), &source);
    assert_eq!(
        encoded,
        encode_record_fields(reversed.iter().map(|(a, b)| (a, b)), &source)
    );
    let mut dest = Interner::new();
    dest.intern_raw("unrelated");
    dest.intern_raw("another");
    let decoded = decode_record_fields(&text_roundtrip(encoded), &mut dest).unwrap();
    assert_eq!(
        decoded
            .iter()
            .map(|(s, t)| (dest.resolve(*s), *t))
            .collect::<Vec<_>>(),
        vec![("a\nα", TypeId(u32::MAX)), ("z", TypeId(3))]
    );
    assert_ne!(decoded[0].0, a);
    assert!(
        decode_record_fields(
            &text_roundtrip(encode_record_fields(
                [].iter().map(|(a, b)| (a, b)),
                &source
            )),
            &mut dest
        )
        .unwrap()
        .is_empty()
    );
}

#[test]
fn sexp_record_fields_reject_tampering() {
    let mut interner = Interner::new();
    for text in [
        "(other)",
        "(record (field \"a\" 1) (field \"a\" 2))",
        "(record (field \"a\"))",
        "(record (field \"a\" 1 2))",
        "(record (unknown \"a\" 1))",
        "(record (field a 1))",
        "(record (field \"a\" 4294967296))",
        "(record (field \"a\" +1))",
    ] {
        assert!(
            matches!(
                decode_record_fields(&parse(text).unwrap(), &mut interner),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
}

#[test]
fn sexp_alias_distinct_and_checked() {
    use radix_types::TypeId;
    let value = encode_alias(DefId(USER_DEF_ID_BASE), TypeId(u32::MAX)).unwrap();
    assert_eq!(
        decode_alias(&text_roundtrip(value)).unwrap(),
        (DefId(USER_DEF_ID_BASE), TypeId(u32::MAX))
    );
    assert!(encode_alias(DefId::INVALID, TypeId(0)).is_err());
    for text in [
        "(alias)",
        "(alias (def user 0))",
        "(alias (def user 0) 1 2)",
        "(array (def user 0) 1)",
        "(alias (def mystery 0) 1)",
        "(alias (def user 0) 4294967296)",
        "(alias (def user 0) +1)",
    ] {
        assert!(
            matches!(
                decode_alias(&parse(text).unwrap()),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
}

#[test]
fn sexp_closed_semantic_leaves() {
    macro_rules! check {
        ($encode:ident, $decode:ident, $ty:ty, [$($variant:ident => $text:literal),+ $(,)?]) => {{
            $(
                let value = <$ty>::$variant;
                let encoded = $encode(value);
                assert_eq!(encoded.to_string_compact(), $text);
                assert_eq!($decode(&text_roundtrip(encoded)).unwrap(), value);
            )+
            for bad in [Sexp::Symbol("not-a-variant".into()), Sexp::Str("owned".into()), Sexp::List(vec![])] {
                assert!(matches!($decode(&bad), Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })));
            }
        }};
    }
    use radix_types::*;
    check!(encode_primitive, decode_primitive, Primitive, [Ascii => "ascii", String => "string", Int => "int", Float => "float", Bool => "bool", None => "none", Void => "void", Never => "never", Unknown => "unknown", Bytes => "bytes", Regex => "regex", Match => "match", Json => "json", Value => "value", Instant => "instant", Char => "char", Signed => "signed", Unsigned => "unsigned", Decimal => "decimal"]);
    check!(encode_int_policy, decode_int_policy, IntPolicy, [Trapping => "trapping", Wrapping => "wrapping", Saturating => "saturating"]);
    check!(encode_float_policy, decode_float_policy, FloatPolicy, [Trapping => "trapping", Saturating => "saturating"]);
    check!(encode_instans_precision, decode_instans_precision, InstansPrecision, [Millis => "millis", Micros => "micros", Nanos => "nanos"]);
    check!(encode_semantic_mutability, decode_semantic_mutability, SemanticMutability, [Immutable => "immutable", Mutable => "mutable", Own => "own", Copy => "copy"]);
    check!(encode_marker_family, decode_marker_family, MarkerFamily, [Wrapping => "wrapping", Saturating => "saturating", Instant => "instant"]);
    check!(encode_builtin_tensor_edge_policy, decode_builtin_tensor_edge_policy, BuiltinTensorEdgePolicy, [Clamp => "clamp", Reflect => "reflect", Wrap => "wrap"]);
    check!(encode_generic_param_sort, decode_generic_param_sort, GenericParamSort, [Type => "type", Size => "size", Policy => "policy"]);
    check!(encode_semantic_param_mode, decode_semantic_param_mode, SemanticParamMode, [Owned => "owned", Ref => "ref", MutRef => "mut-ref", Move => "move"]);
}

#[test]
fn sexp_inference_variable_atoms() {
    use radix_types::{IndexVar, InferVar};
    for n in [0, 1, u32::MAX] {
        assert_eq!(
            decode_infer_var(&text_roundtrip(encode_infer_var(InferVar(n)))).unwrap(),
            InferVar(n)
        );
        assert_eq!(
            decode_index_var(&text_roundtrip(encode_index_var(IndexVar(n)))).unwrap(),
            IndexVar(n)
        );
    }
    for bad in [
        Sexp::Uint(u64::from(u32::MAX) + 1),
        Sexp::Int(1),
        Sexp::Symbol("1".into()),
    ] {
        assert!(matches!(
            decode_infer_var(&bad),
            Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
        ));
        assert!(matches!(
            decode_index_var(&bad),
            Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
        ));
    }
}
